"""MVP22: 一次記憶のイベントのセッションのファイルの受付（acm-intake import-session）の試験。"""

import io
import json

from ai_context_memory import events as ev
from ai_context_memory import intake


def session_events(folder, bodies=("一つ目の発言", "二つ目の発言", "三つ目の発言"), close=True, session_id="s1"):
    store = ev.ensure_store(folder)
    log = ev.SessionLog(folder, store, session_id, member_id="alice", project="alpha", durable=False)
    for body in bodies:
        log.append(ev.KIND_UTTERANCE, ev.CLASS_SOURCE, {"line": {"content": body}, "extract": True})
    if close:
        log.close()
    return [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]


def write(path, events, newline="\n"):
    path.write_bytes("".join(json.dumps(e, ensure_ascii=False) + newline for e in events).encode("utf-8"))
    return path


def stored_text(store):
    return "".join(p.read_text(encoding="utf-8") for p in (store / intake.SESSIONS_DIR).rglob("*.jsonl"))


def test_a_session_is_accepted_once_and_kept_as_it_is(tmp_path):
    events = session_events(tmp_path / "src")
    store = tmp_path / "intake"
    first = intake.submit_session(store, write(tmp_path / "a.jsonl", events))
    assert first["status"] == intake.STATUS_ACCEPTED and first["new"] == 5
    again = intake.submit_session(store, write(tmp_path / "b.jsonl", events, newline="\r\n"))
    assert again["status"] == intake.STATUS_DUPLICATE and again["new"] == 0
    kept, problems = intake.read_session_events(store, events[0]["origin_id"], "s1")
    assert kept == events and problems == []  # イベントそのものには何も書き足さない（受付日時は別の記録）
    assert len(list((store / intake.SESSIONS_DIR).rglob("0*.jsonl"))) == 1
    [receipt] = intake._read_receipts(store).values()
    assert receipt["received_at"]
    report = intake.verify(store)
    assert report["errors"] == [] and report["sessions"] == 1 and report["session_events"] == 5


def test_a_grown_file_adds_only_the_new_events(tmp_path):
    events = session_events(tmp_path / "src")
    store = tmp_path / "intake"
    assert intake.submit_session(store, write(tmp_path / "a.jsonl", events[:3]))["new"] == 3
    grown = intake.submit_session(store, write(tmp_path / "a.jsonl", events))
    assert grown["status"] == intake.STATUS_ACCEPTED and grown["new"] == 2
    # 短いファイル（以前の時点のファイル）をもう一度受け付けても、何も変わらない
    assert intake.submit_session(store, write(tmp_path / "a.jsonl", events[:2]))["status"] == intake.STATUS_DUPLICATE
    kept, problems = intake.read_session_events(store, events[0]["origin_id"], "s1")
    assert kept == events and problems == [] and intake.verify(store)["errors"] == []


def test_a_file_without_the_private_bodies_keeps_provenance_and_integrity(tmp_path):
    events = session_events(tmp_path / "src")
    shared = [events[0], ev.redact(events[1]), ev.redact(events[2], ev.FORM_STUB), events[3], events[4]]
    store = tmp_path / "intake"
    result = intake.submit_session(store, write(tmp_path / "shared.jsonl", shared))
    assert result["status"] == intake.STATUS_ACCEPTED
    text = stored_text(store)
    assert "一つ目の発言" not in text and "二つ目の発言" not in text and "三つ目の発言" in text
    kept, problems = intake.read_session_events(store, events[0]["origin_id"], "s1")
    assert problems == [] and [ev.form_of(e) for e in kept] == ["full", "redacted", "stub", "full", "full"]
    assert kept[1]["member_id"] == "alice" and kept[1]["event_id"] == events[1]["event_id"]
    # 後から、本文のある形を受け付けると、その分だけ増える（同じイベントであることは event_sha256 で確かめる）
    fuller = intake.submit_session(store, write(tmp_path / "full.jsonl", events))
    assert fuller["status"] == intake.STATUS_ACCEPTED and fuller["new"] == 2
    kept, problems = intake.read_session_events(store, events[0]["origin_id"], "s1")
    assert kept == events and problems == [] and intake.verify(store)["errors"] == []


def test_a_conflicting_file_is_refused_and_nothing_changes(tmp_path):
    events = session_events(tmp_path / "src")
    store = tmp_path / "intake"
    intake.submit_session(store, write(tmp_path / "a.jsonl", events))
    before = stored_text(store)
    forged = ev.build_event(origin_id=events[0]["origin_id"], session_id="s1", seq=2, prev_sha256=events[0]["event_sha256"],
                            klass=ev.CLASS_SOURCE, kind=ev.KIND_UTTERANCE, body={"line": {"content": "別の内容"}},
                            member_id="alice", project="alpha")
    result = intake.submit_session(store, write(tmp_path / "b.jsonl", [events[0], forged]))
    assert result["status"] == intake.STATUS_CONFLICT and stored_text(store) == before


def test_damaged_and_unfinished_files_are_refused(tmp_path):
    events = session_events(tmp_path / "src")
    store = tmp_path / "intake"
    missing_middle = intake.submit_session(store, write(tmp_path / "a.jsonl", [events[0], *events[2:]]))
    changed = dict(events[1], body={"line": {"content": "書き換えた本文"}})
    changed_body = intake.submit_session(store, write(tmp_path / "b.jsonl", [events[0], changed]))
    path = write(tmp_path / "c.jsonl", events[:2])
    path.write_bytes(path.read_bytes() + b'{"format": 2, "ev')
    unfinished = intake.submit_session(store, path)
    not_from_start = intake.submit_session(store, write(tmp_path / "d.jsonl", events[1:]))
    empty = intake.submit_session(store, write(tmp_path / "e.jsonl", []))
    assert {r["status"] for r in (missing_middle, changed_body, unfinished, not_from_start, empty)} == {intake.STATUS_INVALID}
    assert not (store / intake.SESSIONS_DIR).exists()
    assert intake.submit_session(store, tmp_path / "none.jsonl")["status"] == intake.STATUS_FAILED


def test_identifiers_that_cannot_be_file_names_are_refused(tmp_path):
    first = ev.build_event(origin_id="..", session_id="s1", seq=1, prev_sha256=None, klass=ev.CLASS_SOURCE,
                           kind=ev.KIND_SESSION_START, body={}, project="alpha")
    result = intake.submit_session(tmp_path / "intake", write(tmp_path / "a.jsonl", [first]))
    assert result["status"] == intake.STATUS_INVALID and not (tmp_path / "intake").exists()


def test_sessions_of_two_stores_with_the_same_session_id_are_kept_apart(tmp_path):
    a = session_events(tmp_path / "a", bodies=("A の発言",))
    b = session_events(tmp_path / "b", bodies=("B の発言",))
    store = tmp_path / "intake"
    for name, events in (("a", a), ("b", b)):
        assert intake.submit_session(store, write(tmp_path / f"{name}.jsonl", events))["status"] == intake.STATUS_ACCEPTED
    assert intake.read_session_events(store, a[0]["origin_id"], "s1")[0] == a
    assert intake.read_session_events(store, b[0]["origin_id"], "s1")[0] == b
    assert intake.verify(store)["sessions"] == 2


def test_a_missing_receipt_is_reported_and_added_at_the_next_import(tmp_path):
    events = session_events(tmp_path / "src")
    store = tmp_path / "intake"
    intake.submit_session(store, write(tmp_path / "a.jsonl", events))
    (store / intake.SESSIONS_DIR / intake.RECEIPTS_FILE).unlink()  # 置いた直後、受付の記録を書く前に止まった
    assert [e["kind"] for e in intake.verify(store)["errors"]] == ["segment_without_receipt"]
    assert intake.submit_session(store, write(tmp_path / "a.jsonl", events))["status"] == intake.STATUS_DUPLICATE
    assert intake.verify(store)["errors"] == []


def test_a_stored_segment_changed_afterwards_is_reported(tmp_path):
    events = session_events(tmp_path / "src")
    store = tmp_path / "intake"
    intake.submit_session(store, write(tmp_path / "a.jsonl", events))
    [segment] = (store / intake.SESSIONS_DIR).rglob("0*.jsonl")
    segment.write_bytes(segment.read_bytes().replace("一つ目".encode(), "1つ目".encode()))
    assert "broken_session" in {e["kind"] for e in intake.verify(store)["errors"]}
    assert intake.submit_session(store, write(tmp_path / "a.jsonl", events))["status"] == intake.STATUS_BROKEN


def test_the_command(tmp_path):
    events = session_events(tmp_path / "src")
    out = io.StringIO()
    code = intake.main(["--store", str(tmp_path / "intake"), "import-session", str(write(tmp_path / "a.jsonl", events)),
                        "--json"], out=out)
    assert code == 0 and json.loads(out.getvalue())["new"] == 5
    out = io.StringIO()
    assert intake.main(["--store", str(tmp_path / "intake"), "verify"], out=out) == 0
    assert "1 セッション・5 件" in out.getvalue()
