"""MVP20: 一次記憶の受付（intake.py）。AI を呼ばない。"""

import json
import os
import subprocess
import sys

import pytest

from ai_context_memory import intake, sources

from benchmarks import intake_eval

ENTRY = {
    "source": "cli",
    "session_id": "s1",
    "utterance_id": "s1.0001",
    "speaker": "user",
    "speaker_id": "member-a",
    "uttered_at": "2026-12-18T10:00:00+09:00",
    "content": "  ログの保存期間は90日にします。\n  ",
}


@pytest.fixture
def store(tmp_path):
    return tmp_path / "intake"


def test_accepts_once_and_keeps_the_original_text(store):
    result = intake.submit(store, ENTRY, project="alpha")
    assert result.status == intake.STATUS_ACCEPTED and result.ok
    saved = json.loads(intake.record_path(store, result.record_id).read_text(encoding="utf-8"))
    # 本文は前後の空白・改行も受け取ったまま。出典の項目と受付の日時を持つ
    assert saved["content"] == ENTRY["content"]
    assert saved["project"] == "alpha" and saved["scope"] == "project"
    assert {k: saved[k] for k in ("source", "session_id", "utterance_id", "speaker", "speaker_id", "uttered_at")} == {
        k: ENTRY[k] for k in ("source", "session_id", "utterance_id", "speaker", "speaker_id", "uttered_at")}
    assert sources.parse_time(saved["received_at"]) is not None
    assert intake.record_problems(saved, result.record_id) == []


def test_resend_is_duplicate_and_does_not_change_the_record(store):
    first = intake.submit(store, ENTRY, project="alpha")
    before = intake.record_path(store, first.record_id).read_bytes()
    again = intake.submit(store, ENTRY, project="alpha")
    assert again.status == intake.STATUS_DUPLICATE and again.ok and again.record_id == first.record_id
    assert intake.record_path(store, first.record_id).read_bytes() == before


@pytest.mark.parametrize(
    "change,difference",
    [({"content": "ログの保存期間は30日にします。"}, "content"), ({"speaker": "assistant"}, "speaker"),
     ({"uttered_at": "2026-12-18T11:00:00+09:00"}, "uttered_at")],
)
def test_same_utterance_id_with_other_content_is_a_conflict(store, change, difference):
    first = intake.submit(store, ENTRY, project="alpha")
    before = intake.record_path(store, first.record_id).read_bytes()
    result = intake.submit(store, {**ENTRY, **change}, project="alpha")
    assert result.status == intake.STATUS_CONFLICT and not result.ok
    assert result.differences == [difference]
    assert intake.record_path(store, first.record_id).read_bytes() == before


def test_resending_to_another_project_is_detected(store):
    intake.submit(store, ENTRY, project="alpha")
    assert intake.submit(store, ENTRY, project="beta").differences == ["project"]
    assert intake.submit(store, ENTRY, global_scope=True).differences == ["scope", "project"]
    assert [r["project"] for r in intake.scan(store).records] == ["alpha"]


def test_same_text_with_another_utterance_id_is_another_record(store):
    ids = {intake.submit(store, {**ENTRY, "utterance_id": f"s1.{n:04d}"}, project="alpha").record_id for n in range(3)}
    assert len(ids) == 3 and len(intake.scan(store).records) == 3


@pytest.mark.parametrize(
    "entry,kwargs,expected",
    [
        (ENTRY, {}, "プロジェクトが指定されていません"),
        ({**ENTRY, "project": "alpha"}, {"project": "beta"}, "指定されたプロジェクト 'beta' が違います"),
        ({**ENTRY, "scope": "global"}, {"project": "alpha"}, "全プロジェクト共通の記録に"),
        ({**ENTRY, "project": "alpha"}, {"global_scope": True}, "全プロジェクト共通の指定が食い違います"),
        ({**ENTRY, "scope": "project"}, {"global_scope": True}, "全プロジェクト共通の指定が食い違います"),
        ({**ENTRY, "scope": "global", "project": "alpha"}, {}, "global の記録に project"),
        (ENTRY, {"project": "alpha", "global_scope": True}, "両方が指定"),
        (ENTRY, {"project": " alpha"}, "前後に空白"),
        ({**ENTRY, "extra": 1}, {"project": "alpha"}, "知らない項目"),
        ({**ENTRY, "uttered_at": "2026-12-18T10:00:00"}, {"project": "alpha"}, "タイムゾーン"),
        ({**ENTRY, "speaker": "bot"}, {"project": "alpha"}, "speaker"),
        ({**ENTRY, "content": ""}, {"project": "alpha"}, "content"),
        ({**ENTRY, "session_id": "a\nb"}, {"project": "alpha"}, "制御文字"),
        ({**ENTRY, "utterance_id": None}, {"project": "alpha"}, "utterance_id"),
    ],
)
def test_invalid_submissions_are_rejected_without_guessing(store, entry, kwargs, expected):
    result = intake.submit(store, entry, **kwargs)
    assert result.status == intake.STATUS_INVALID
    assert any(expected in p for p in result.problems), result.problems
    assert not (store / intake.RECORDS_DIR).exists()


def test_global_scope_record(store):
    result = intake.submit(store, {**ENTRY, "scope": "global"})
    record = intake.status(store, result.record_id)["record"]
    assert record["scope"] == "global" and record["project"] is None
    assert intake.in_scope(record, "alpha") and not intake.in_scope(record, "alpha", include_global=False)


def test_failure_before_publishing_leaves_no_record_and_rerun_accepts(store):
    def fail(temporary, final):
        raise OSError("disk full")

    result = intake.submit(store, ENTRY, project="alpha", _before_publish=fail)
    assert result.status == intake.STATUS_FAILED
    assert intake.scan(store).records == [] and intake.scan(store).temporary == []
    assert intake.submit(store, ENTRY, project="alpha").status == intake.STATUS_ACCEPTED


def test_process_killed_before_publishing_leaves_only_a_temporary_file(store, tmp_path):
    entries = [{**ENTRY, "project": "alpha", "utterance_id": f"s1.{n:04d}"} for n in range(5)]
    results, _, codes = intake_eval.run_workers(store, [entries], tmp_path / "work", crash_after=3)
    assert codes == [3]  # 3件目を置く直前に os._exit
    found = intake.scan(store)
    assert len(found.records) == 2 and found.problems == [] and len(found.temporary) == 1
    assert intake.verify(store)["errors"] == []
    rerun = intake.submit_many(store, entries)
    assert [r.status for r in rerun] == ["duplicate", "duplicate", "accepted", "accepted", "accepted"]
    assert len(intake.scan(store).records) == 5


def test_concurrent_processes_create_exactly_one_record_per_utterance(store, tmp_path):
    entries = [{**ENTRY, "project": "alpha", "utterance_id": f"s1.{n:04d}"} for n in range(40)]
    # 4つのプロセスが同じ40件を同時に送る
    results, _, codes = intake_eval.run_workers(store, [entries] * 4, tmp_path / "work")
    assert codes == [0, 0, 0, 0]
    assert intake_eval.counts(results) == {"accepted": 40, "duplicate": 120}
    check = intake_eval.reconcile(store, entries)
    assert (check["records"], check["missing"], check["duplicated"], check["broken"]) == (40, 0, 0, 0)


def test_accepted_and_reflected_are_distinguished(store):
    ids = [intake.submit(store, {**ENTRY, "utterance_id": f"s1.{n:04d}"}, project="alpha").record_id for n in range(3)]
    assert intake.status(store, ids[0])["status"] == "accepted"
    with pytest.raises(intake.IntakeError):
        intake.mark_reflected(store, None, ids, "p")  # ロックを持たない書き込みは拒否
    with intake.ProcessorLock(store, "p") as lock:
        assert intake.mark_reflected(store, lock, [ids[0], "prmissing"], "p") == ([ids[0]], [], ["prmissing"], [])
        assert intake.mark_reflected(store, lock, [ids[0]], "p") == ([], [ids[0]], [], [])  # 再実行してよい
    assert intake.status(store, ids[0])["status"] == "reflected"
    assert [r["record_id"] for r in intake.pending(store)[0]] == sorted(ids[1:], key=ids.index)
    assert intake.pending(store, "beta")[0] == []
    report = intake.verify(store)
    assert (report["reflected"], report["pending"], report["errors"]) == (1, 2, [])


def test_second_processor_is_refused_and_lock_is_released_when_holder_dies(store):
    holder = intake_eval.spawn("hold-lock", store, 30)
    assert holder.stdout.readline().strip() == "locked"
    with pytest.raises(intake.ProcessorBusy):
        intake.ProcessorLock(store, "second").acquire()
    holder.kill()
    holder.communicate()
    with intake.ProcessorLock(store, "second") as lock:
        assert lock.held


def test_verify_reports_broken_and_tampered_records(store):
    ids = [intake.submit(store, {**ENTRY, "utterance_id": f"s1.{n:04d}"}, project="alpha").record_id for n in range(3)]
    intake.record_path(store, ids[0]).write_text("{", encoding="utf-8")
    tampered = json.loads(intake.record_path(store, ids[1]).read_text(encoding="utf-8"))
    tampered["content"] = "書き換えた本文"
    intake.record_path(store, ids[1]).write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
    (store / intake.REFLECTIONS_FILE).write_text('{"format": 1, "record_id": "prnone"}\n{"format": 1', encoding="utf-8")
    report = intake.verify(store)
    kinds = sorted(e["kind"] for e in report["errors"])
    assert kinds == ["broken_record", "broken_record", "broken_reflection", "reflection_without_record"]
    assert any("content_sha256" in e.get("detail", "") for e in report["errors"])
    assert any("record_sha256" in e.get("detail", "") for e in report["errors"])
    # 壊れた記録は未処理に数えない（読めない記録を「無い」とは言わず、点検で報告する）
    rows, found, _ = intake.pending(store)
    assert [r["record_id"] for r in rows] == [ids[2]] and len(found.problems) == 2


def test_arrival_and_utterance_orders_are_both_available(store):
    late = intake.submit(store, {**ENTRY, "utterance_id": "late", "uttered_at": "2026-12-18T12:00:00+09:00"}, project="alpha")
    early = intake.submit(store, {**ENTRY, "utterance_id": "early", "uttered_at": "2026-12-18T08:00:00+09:00"}, project="alpha")
    records = intake.scan(store).records
    assert [r["record_id"] for r in intake.arrival_order(records)] == [late.record_id, early.record_id]
    assert [r["record_id"] for r in intake.utterance_order(records)] == [early.record_id, late.record_id]


def test_import_conversation_takes_only_lines_with_recorded_sources(store, tmp_path):
    path = tmp_path / "conversation.jsonl"
    stamp = dict(turn=1, uttered_at="2026-12-01T10:00:00+09:00", recorded_at="2026-12-01T10:00:00+09:00")
    rows = [
        {"role": "user", "content": "古い形式の行"},
        sources.stamp({"role": "user", "content": "アルファの発言"}, session_id="s", seq=1, speaker="user", project="alpha", **stamp),
        sources.stamp({"role": "assistant", "content": "応答"}, session_id="s", seq=2, speaker="assistant", project="alpha", **stamp),
        sources.stamp({"role": "user", "content": "未指定の発言"}, session_id="t", seq=1, speaker="user", project=None, **stamp),
    ]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows) + "{broken\n", encoding="utf-8")
    entries, skipped = intake.conversation_entries(path)
    assert [e["content"] for e in entries] == ["アルファの発言", "応答"]
    assert skipped == {"壊れた行": 1, "古い形式（出典の項目なし）": 1, "プロジェクト未指定": 1}
    assert {r.status for r in intake.submit_many(store, entries)} == {"accepted"}
    # 同じ会話の再送信
    assert {r.status for r in intake.submit_many(store, intake.conversation_entries(path)[0])} == {"duplicate"}
    record = intake.scan(store).records[0]
    assert record["utterance_id"] == rows[1]["id"] or record["utterance_id"] == rows[2]["id"]


def test_cli_submit_file_reports_each_line(store, tmp_path):
    path = tmp_path / "in.jsonl"
    lines = [json.dumps({**ENTRY, "project": "alpha"}, ensure_ascii=False),
             json.dumps({**ENTRY, "utterance_id": "x2", "project": "beta"}, ensure_ascii=False),
             "{broken"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = []

    class Out:
        def write(self, text):
            out.append(text)

    code = intake.main(["--store", str(store), "submit-file", str(path), "--project", "alpha", "--json"], out=Out())
    data = json.loads("".join(out))
    assert code == 1
    assert data["counts"] == {"accepted": 1, "invalid": 2}
    assert [f["line"] for f in data["failures"]] == [2, 3]
    out.clear()
    code = intake.main(["--store", str(store), "pending", "--json"], out=Out())
    assert code == 0 and json.loads("".join(out))["pending"] == 1


def test_cli_requires_a_store(capsys):
    env = os.environ.pop("ACM_INTAKE_DIR", None)
    try:
        with pytest.raises(SystemExit):
            intake.main(["verify"])
    finally:
        if env is not None:
            os.environ["ACM_INTAKE_DIR"] = env


def test_intake_does_not_import_ai_or_chat():
    code = ("import sys, ai_context_memory.intake; "
            "print(any(m in sys.modules for m in ('ai_context_memory.llm', 'ai_context_memory.chat')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(intake_eval.ROOT / "src")})
    assert out.stdout.strip() == "False", out.stderr


# --- 独立レビュー（MVP20）で見つかった問題の回帰テスト ---


def _rewrite(store, record_id, **changes):
    path = intake.record_path(store, record_id)
    record = json.loads(path.read_text(encoding="utf-8"))
    record.update(changes)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return record


@pytest.mark.parametrize("field, value", [
    ("project", "beta"), ("speaker", "assistant"), ("speaker_id", "someone"),
    ("uttered_at", "2020-01-01T00:00:00+00:00"), ("received_at", "2020-01-01T00:00:00+00:00"),
])
def test_verify_detects_changes_to_fields_other_than_the_content(store, field, value):
    # S3: 本文のハッシュだけでは、プロジェクト・発言者・日時の書き換えを見つけられなかった
    result = intake.submit(store, ENTRY, project="alpha")
    assert intake.verify(store)["errors"] == []
    _rewrite(store, result.record_id, **{field: value})
    report = intake.verify(store)
    assert [e["kind"] for e in report["errors"]] == ["broken_record"]
    assert "record_sha256" in report["errors"][0]["detail"]
    # 書き換えられた記録を、別のプロジェクトの未処理として出さない
    assert intake.pending(store, "beta")[0] == [] and intake.pending(store, "alpha")[0] == []
    assert intake.status(store, result.record_id)["status"] == "broken"


def test_scope_change_from_project_to_global_is_detected(store):
    result = intake.submit(store, ENTRY, project="alpha")
    _rewrite(store, result.record_id, scope="global", project=None)
    assert [e["kind"] for e in intake.verify(store)["errors"]] == ["broken_record"]


def test_record_hash_is_not_a_protection_against_deliberate_rewriting(store):
    # ハッシュは破損・不用意な編集を見つけるためのもの。ハッシュも計算し直した書き換えは見つけられない（限界の記録）。
    # ただし、反映した後の書き換えは、反映の記録に控えたハッシュとの違いとして見つかる
    first = intake.submit(store, ENTRY, project="alpha")
    second = intake.submit(store, {**ENTRY, "utterance_id": "s1.0002"}, project="alpha")
    with intake.ProcessorLock(store, "p") as lock:
        intake.mark_reflected(store, lock, [first.record_id], "p")
    for record_id in (first.record_id, second.record_id):
        record = _rewrite(store, record_id, project="beta")
        _rewrite(store, record_id, record_sha256=intake.record_hash(record))
    report = intake.verify(store)
    assert [(e["kind"], e["record_id"]) for e in report["errors"]] == [("reflection_mismatch", first.record_id)]


SURROGATE = "a\ud800b"  # 対にならないサロゲート（JSON の "\\ud800" から入る。UTF-8 で表せない）


@pytest.mark.parametrize("field", ["content", "utterance_id", "session_id", "source", "speaker_id", "project"])
def test_unencodable_text_is_invalid_and_does_not_raise(store, field):
    # S4: 例外になり、submit_many・submit-file が後続の記録を受け付けずに止まっていた
    result = intake.submit(store, {**ENTRY, field: SURROGATE})
    assert result.status == intake.STATUS_INVALID and any("サロゲート" in p for p in result.problems)
    json.dumps(result.as_dict(), ensure_ascii=False).encode("utf-8")  # 結果を UTF-8 で出力できる
    assert intake.submit(store, ENTRY, project=SURROGATE).status == intake.STATUS_INVALID
    assert intake.submit(store, {**ENTRY, SURROGATE: 1}, project="alpha").status == intake.STATUS_INVALID
    assert not (store / intake.RECORDS_DIR).exists()


def test_a_bad_line_does_not_stop_the_following_lines(store, tmp_path, capsys):
    entries = [{**ENTRY, "utterance_id": "s1.0001"}, {**ENTRY, "utterance_id": "s1.0002", "content": SURROGATE},
               {**ENTRY, "utterance_id": "s1.0003"}]
    assert [r.status for r in intake.submit_many(store, entries, project="alpha")] == ["accepted", "invalid", "accepted"]
    source = tmp_path / "in.jsonl"
    lines = [json.dumps({**ENTRY, "utterance_id": "s2.0001", "project": "alpha"}, ensure_ascii=False),
             '{"source": "s", "session_id": "s2", "utterance_id": "s2.0002", "speaker": "user", "project": "alpha", '
             '"uttered_at": "2026-12-18T10:00:00+09:00", "content": "\\ud800"}',
             json.dumps({**ENTRY, "utterance_id": "s2.0003", "project": "alpha"}, ensure_ascii=False)]
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    import io
    out = io.StringIO()
    assert intake.main(["--store", str(store), "submit-file", str(source), "--json"], out=out) == 1
    data = json.loads(out.getvalue())
    assert data["counts"] == {"accepted": 2, "invalid": 1} and data["failures"][0]["line"] == 2
    out.getvalue().encode("utf-8")
    assert len(intake.scan(store).records) == 4


@pytest.mark.parametrize("damage", ["truncated", "empty", "not_json", "wrong_hash", "missing_field", "field_changed"])
def test_a_broken_existing_record_is_not_reported_as_a_duplicate(store, damage):
    # I4: 壊れた記録への再送信が duplicate（受付済み・成功）になる場合があった
    result = intake.submit(store, ENTRY, project="alpha")
    path = intake.record_path(store, result.record_id)
    raw = path.read_bytes()
    if damage == "truncated":
        path.write_bytes(raw[: len(raw) // 2])
    elif damage == "empty":
        path.write_bytes(b"")
    elif damage == "not_json":
        path.write_bytes(b"\xff\xfe")
    elif damage == "wrong_hash":
        _rewrite(store, result.record_id, content_sha256="0" * 64)
    elif damage == "missing_field":
        record = json.loads(raw)
        del record["received_at"]
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    else:
        _rewrite(store, result.record_id, received_at="2020-01-01T00:00:00+00:00")
    before = path.read_bytes()
    again = intake.submit(store, ENTRY, project="alpha")
    assert again.status == intake.STATUS_BROKEN and not again.ok
    assert "壊れています" in again.problems[0]
    assert path.read_bytes() == before  # 既存のファイルは変えない


def test_a_broken_record_cannot_be_marked_as_reflected(store):
    good = intake.submit(store, ENTRY, project="alpha").record_id
    bad = intake.submit(store, {**ENTRY, "utterance_id": "s1.0002"}, project="alpha").record_id
    intake.record_path(store, bad).write_text("{broken", encoding="utf-8")
    with intake.ProcessorLock(store, "p") as lock:
        assert intake.mark_reflected(store, lock, [good, bad], "p") == ([good], [], [], [bad])
    assert intake.read_reflections(store).by_record[good]["record_sha256"]
    assert bad not in intake.read_reflections(store).by_record


def test_same_id_with_other_content_race_leaves_one_winner(store, tmp_path):
    # 同じ発言 ID に内容の違う記録を同時に送っても、受け付けるのは1つだけで、残るのは受け付けた内容
    import threading

    results = {}

    def send(worker):
        results[worker] = [intake.submit(store, {**ENTRY, "utterance_id": f"r.{n:03d}", "content": f"内容 {worker} {n}"},
                                         project="alpha").status for n in range(40)]

    threads = [threading.Thread(target=send, args=(w,)) for w in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    for n in range(40):
        statuses = [results[w][n] for w in range(6)]
        assert statuses.count("accepted") == 1 and statuses.count("conflict") == 5
        winner = statuses.index("accepted")
        record = json.loads(intake.record_path(store, intake.record_id_for(ENTRY["source"], ENTRY["session_id"], f"r.{n:03d}")).read_text(encoding="utf-8"))
        assert record["content"] == f"内容 {winner} {n}"
    assert intake.verify(store)["errors"] == []
