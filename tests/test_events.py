"""MVP22: 一次記憶の共通イベント（events.py）の単体の試験。ID・ハッシュ・鎖・台帳・復旧・既存の記録の ID・記憶ストアの識別。"""

import io
import shutil
import json

import pytest

from ai_context_memory import events as ev


def write_session(folder, session_id="s1", bodies=("一", "二", "三"), close=True, store=None, **fields):
    store = store or ev.ensure_store(folder)
    log = ev.SessionLog(folder, store, session_id, member_id="alice", project="alpha",
                        stages=[ev.STAGE_ANSWER], durable=False, **fields)
    written = [log.append(ev.KIND_UTTERANCE, ev.CLASS_SOURCE, {"line": {"id": f"u{i}", "content": body}, "extract": True},
                          actor={"role": "user", "id": "alice"}) for i, body in enumerate(bodies)]
    if close:
        log.close()
    return store, log, written


def lines_of(path):
    return path.read_bytes().split(b"\n")[:-1]


def problems_of(folder, store):
    return ev.scan_origin(folder, store["origin_id"]).problems


# --- ID とハッシュ ---


def test_event_id_comes_from_the_place_not_from_the_content(tmp_path):
    store, _, written = write_session(tmp_path, bodies=("同じ本文", "同じ本文"))
    first, second = written
    assert first["body"]["line"]["content"] == second["body"]["line"]["content"]
    assert first["event_id"] != second["event_id"]
    assert first["event_id"] == ev.event_id_for(store["origin_id"], "s1", first["seq"])
    # メンバー ID は ID の材料にしない
    assert ev.event_id_for("o1", "s1", 1) == ev.event_id_for("o1", "s1", 1)
    assert ev.event_id_for("o1", "s1", 1) != ev.event_id_for("o2", "s1", 1)


def test_same_body_has_different_body_hashes(tmp_path):
    # 短い本文をハッシュから当てられないように、イベントごとのランダムな値（salt）を混ぜる
    _, _, (first, second) = write_session(tmp_path, bodies=("はい", "はい"))
    assert first["body_sha256"] != second["body_sha256"]


def test_two_stores_with_the_same_member_and_session_ids_do_not_collide(tmp_path):
    a, _, written_a = write_session(tmp_path / "a")
    b, _, written_b = write_session(tmp_path / "b")
    assert a["origin_id"] != b["origin_id"]
    assert not {e["event_id"] for e in written_a} & {e["event_id"] for e in written_b}


def test_newline_style_and_key_order_do_not_change_the_reading(tmp_path):
    store, log, _ = write_session(tmp_path)
    raw = log.path.read_bytes()
    reordered = b"\r\n".join(
        json.dumps(dict(reversed(list(json.loads(line).items()))), ensure_ascii=False, indent=None).encode("utf-8")
        for line in lines_of(log.path)
    ) + b"\r\n"
    assert reordered != raw
    read = ev.parse_session(reordered)
    assert read.ok and [e["event_id"] for e in read.events] == [e["event_id"] for e in ev.parse_session(raw).events]


# --- 鎖 ---


def test_a_clean_session_has_no_problems(tmp_path):
    store, log, _ = write_session(tmp_path)
    read = ev.read_session(log.path)
    assert read.ok and read.closed_by == ev.KIND_SESSION_END
    assert [e["kind"] for e in read.events] == [ev.KIND_SESSION_START, *[ev.KIND_UTTERANCE] * 3, ev.KIND_SESSION_END]
    assert problems_of(tmp_path, store) == []
    assert ev.verify(tmp_path)["errors"] == []


@pytest.mark.parametrize("damage, kinds", [
    (lambda rows: rows[:2] + rows[3:], {"sequence"}),  # 途中の1件の削除
    (lambda rows: [rows[0], rows[2], rows[1], *rows[3:]], {"sequence"}),  # 並べ替え
    (lambda rows: [rows[0], rows[1], rows[1], *rows[2:]], {"sequence"}),  # 重複
    (lambda rows: [*rows[:2], rows[2].replace("二".encode(), "弐".encode()), *rows[3:]], {"invalid_event"}),  # 本文の変更
    (lambda rows: [*rows[:2], rows[2].replace(b'"alice"', b'"bobby"'), *rows[3:]], {"invalid_event"}),  # 項目の変更
    (lambda rows: [*rows[:2], b'{"broken', *rows[3:]], {"broken_line", "sequence"}),  # 途中の行の破損
])
def test_damage_in_the_middle_is_detected(tmp_path, damage, kinds):
    store, log, _ = write_session(tmp_path)
    log.path.write_bytes(b"\n".join(damage(lines_of(log.path))) + b"\n")
    found = {p["kind"] for p in problems_of(tmp_path, store)}
    assert kinds <= found


def test_a_replaced_event_breaks_the_chain(tmp_path):
    # 同じ位置のイベントを、形として正しい別のイベントに差し替える → 次のイベントの prev_sha256 と合わない
    store, log, written = write_session(tmp_path)
    rows = lines_of(log.path)
    original = json.loads(rows[2])
    forged = ev.build_event(origin_id=original["origin_id"], session_id="s1", seq=original["seq"],
                            prev_sha256=original["prev_sha256"], klass=ev.CLASS_SOURCE, kind=ev.KIND_UTTERANCE,
                            body={"line": {"content": "差し替え"}}, member_id="alice", project="alpha")
    rows[2] = json.dumps(forged, ensure_ascii=False).encode("utf-8")
    log.path.write_bytes(b"\n".join(rows) + b"\n")
    assert "chain" in {p["kind"] for p in problems_of(tmp_path, store)}


def test_truncation_of_a_closed_session_is_detected(tmp_path):
    store, log, _ = write_session(tmp_path)
    log.path.write_bytes(b"\n".join(lines_of(log.path)[:3]) + b"\n")
    assert "truncated_or_changed" in {p["kind"] for p in problems_of(tmp_path, store)}


def test_truncation_of_an_unclosed_session_at_a_line_boundary_is_not_detected_by_the_chain(tmp_path):
    """保証の範囲の記録：終了の記録が無いセッションの末尾が、行の境界で切り詰められても、鎖と台帳だけでは分からない。

    （従来のファイルの写しが、失われたイベントを指していれば、対話の起動時の照合で見つかる。tests/test_primary_memory.py）
    """
    store, log, _ = write_session(tmp_path, close=False)
    log.path.write_bytes(b"\n".join(lines_of(log.path)[:2]) + b"\n")
    scan = ev.scan_origin(tmp_path, store["origin_id"])
    assert scan.problems == [] and scan.unclosed == ["s1"]


def test_a_lost_session_file_is_detected(tmp_path):
    store, log, _ = write_session(tmp_path)
    log.path.unlink()
    assert [p["kind"] for p in problems_of(tmp_path, store)] == ["missing_session"]


def test_an_unlisted_session_file_is_detected(tmp_path):
    store, log, _ = write_session(tmp_path)
    (log.path.parent / ev.LEDGER_FILE).unlink()
    assert "unlisted_session" in {p["kind"] for p in problems_of(tmp_path, store)}


def test_events_of_another_session_mixed_into_a_file_are_detected(tmp_path):
    store, first, _ = write_session(tmp_path, "s1")
    _, second, _ = write_session(tmp_path, "s2", store=store)
    first.path.write_bytes(first.path.read_bytes() + lines_of(second.path)[1] + b"\n")
    assert "foreign_event" in {p["kind"] for p in problems_of(tmp_path, store)}


def test_nothing_is_written_until_the_first_event(tmp_path):
    store = ev.ensure_store(tmp_path)
    log = ev.SessionLog(tmp_path, store, "s1")
    log.close()
    assert not log.path.exists() and ev.read_ledger(tmp_path, store["origin_id"])[0] == {}


# --- 本文を除いた形（共有のための構造） ---


def test_redacted_and_stub_forms_keep_the_provenance_and_the_chain(tmp_path):
    store, log, _ = write_session(tmp_path)
    full = [json.loads(line) for line in lines_of(log.path)]
    # 発言の1件は本文を除き、1件は位置とハッシュだけにする（共有しない情報を除いた、共有用のファイルを想定）
    shared = [full[0], ev.redact(full[1]), ev.redact(full[2], ev.FORM_STUB), full[3], full[4]]
    assert "body" not in shared[1] and "salt" not in shared[1] and shared[1]["member_id"] == "alice"
    assert set(shared[2]) == set(ev.STUB_KEYS)
    text = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in shared)
    assert "一" not in text and "二" not in text and "三" in text
    read = ev.parse_session(text.encode("utf-8"))
    assert read.ok, read.problems
    assert [ev.form_of(e) for e in read.events] == ["full", "redacted", "stub", "full", "full"]
    # 除いた後も、項目の書き換え・除いたイベントの取り除きは分かる
    changed = dict(shared[1], member_id="bobby")
    bad = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in [shared[0], changed, *shared[2:]])
    assert not ev.parse_session(bad.encode("utf-8")).ok
    dropped = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in [shared[0], shared[1], *shared[3:]])
    assert not ev.parse_session(dropped.encode("utf-8")).ok


def test_a_stub_cannot_be_turned_back_into_a_redacted_event(tmp_path):
    _, _, written = write_session(tmp_path)
    with pytest.raises(ev.EventError):
        ev.redact(ev.redact(written[0], ev.FORM_STUB), ev.FORM_REDACTED)


# --- 復旧（原始記録を書き換えない） ---


def test_recovery_appends_and_never_rewrites(tmp_path):
    store, log, _ = write_session(tmp_path, close=False)
    with open(log.path, "ab") as f:
        f.write('{"format": 2, "event_id": "ev12'.encode("utf-8"))  # 書き込み途中で止まった末尾
    before = log.path.read_bytes()
    read = ev.read_session(log.path)
    assert read.ok and read.tail and not read.closed_by
    event = ev.recover_session(tmp_path, store["origin_id"], "s1", read, recovered_by="s2")
    after = log.path.read_bytes()
    assert after.startswith(before)  # 既存のバイト列は、断片も含めてそのまま
    assert event["body"]["fragments"] == [read.tail]
    again = ev.read_session(log.path)
    assert again.ok and again.closed_by == ev.KIND_SESSION_RECOVERED and again.tail is None
    assert again.fragments == [read.tail] and again.last_seq == read.last_seq + 1
    assert ev.recover_session(tmp_path, store["origin_id"], "s1", again) is None
    assert log.path.read_bytes() == after


def test_an_undeclared_fragment_in_the_middle_is_a_problem(tmp_path):
    store, log, _ = write_session(tmp_path)
    rows = lines_of(log.path)
    log.path.write_bytes(b"\n".join([*rows[:2], b'{"format": 2, "eve', *rows[2:]]) + b"\n")
    assert "broken_line" in {p["kind"] for p in problems_of(tmp_path, store)}


def test_a_damaged_session_is_not_closed_automatically(tmp_path):
    store, log, _ = write_session(tmp_path, close=False)
    rows = lines_of(log.path)
    log.path.write_bytes(b"\n".join([rows[0], *rows[2:]]) + b"\n")
    with pytest.raises(ev.EventError):
        ev.recover_session(tmp_path, store["origin_id"], "s1", ev.read_session(log.path))


# --- 既存の記録（イベント ID を持たない行）の ID ---


def test_legacy_ids_distinguish_identical_lines_and_are_stable(tmp_path):
    records = [{"role": "user", "content": "はい"}, {"role": "assistant", "content": "承知しました"},
               {"role": "user", "content": "はい"}]
    ids = ev.legacy_ids("o1", "conversation", records)
    assert len(set(ids)) == 3  # 同じ内容の別の行を同じ ID にしない
    assert ids == ev.legacy_ids("o1", "conversation", [dict(reversed(list(r.items()))) for r in records])
    # 追記しても、既にある行の ID は変わらない
    assert ev.legacy_ids("o1", "conversation", [*records, {"role": "user", "content": "はい"}])[:3] == ids
    # 改行（CRLF / LF）の違いでは変わらない（解析した内容から求める）
    lf = "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
    crlf = lf.replace("\n", "\r\n")
    parse = lambda text: [json.loads(line) for line in text.splitlines()]
    assert ev.legacy_ids("o1", "conversation", parse(lf)) == ev.legacy_ids("o1", "conversation", parse(crlf)) == ids
    # 記憶ストア・ログの種類が違えば、別の ID
    assert not set(ids) & set(ev.legacy_ids("o2", "conversation", records))
    assert not set(ids) & set(ev.legacy_ids("o1", "confirmations", records))
    # イベント ID を持つ行（MVP22 以降）は、その値
    assert ev.legacy_ids("o1", "conversation", [{"event_id": "evabc", "content": "はい"}]) == ["evabc"]


# --- 記憶ストアの識別 ---


def test_the_store_identity_is_created_once(tmp_path):
    store = ev.ensure_store(tmp_path)
    assert ev.ensure_store(tmp_path) == store
    assert store["origin_id"] == store["legacy_origin_id"] and store["features"] == []


def test_an_unknown_feature_stops_the_reader(tmp_path):
    store = ev.ensure_store(tmp_path)
    path = tmp_path / ev.STORE_FILE
    path.write_text(json.dumps({**store, "features": ["future.feature"]}), encoding="utf-8")
    with pytest.raises(ev.EventError, match="知らない機能"):
        ev.load_store(tmp_path)


def test_a_broken_store_identity_is_not_recreated(tmp_path):
    (tmp_path / ev.STORE_FILE).write_text("{", encoding="utf-8")
    with pytest.raises(ev.EventError):
        ev.ensure_store(tmp_path)
    assert (tmp_path / ev.STORE_FILE).read_text(encoding="utf-8") == "{"


def test_features_are_recorded_once(tmp_path):
    ev.ensure_store(tmp_path)
    ev.add_feature(tmp_path, ev.FEATURE_DECISION_REJECT)
    assert ev.add_feature(tmp_path, ev.FEATURE_DECISION_REJECT)["features"] == [ev.FEATURE_DECISION_REJECT]
    with pytest.raises(ev.EventError):
        ev.add_feature(tmp_path, "unknown")


def test_rotating_the_origin_changes_only_new_events(tmp_path):
    """複製した記憶ストアを、別のストアとして使い始めるとき。既存のイベントと、既存の記録の ID は変わらない。"""
    store, _, before = write_session(tmp_path, "s1")
    rotated = ev.rotate_origin(tmp_path, "copied")
    assert rotated["origin_id"] != store["origin_id"] and rotated["legacy_origin_id"] == store["legacy_origin_id"]
    _, _, after = write_session(tmp_path, "s2", store=rotated)
    assert {e["origin_id"] for e in after} == {rotated["origin_id"]}
    report = ev.verify(tmp_path)
    assert report["errors"] == [] and [o["events"] for o in report["origins"]] == [5, 5]


def test_a_copied_store_without_rotation_keeps_the_same_origin(tmp_path):
    """保証の範囲の記録：複製しただけでは origin_id は同じ（別のストアとして使うなら、利用者が rotate する）。

    セッション ID が起動ごとにランダムなので、複製の両方で書いても、イベント ID は重ならない。
    """
    import shutil

    store, _, _ = write_session(tmp_path / "a", "s1")
    shutil.copytree(tmp_path / "a", tmp_path / "b")
    assert ev.load_store(tmp_path / "b")["origin_id"] == store["origin_id"]
    _, _, in_a = write_session(tmp_path / "a", "s2a", store=store)
    _, _, in_b = write_session(tmp_path / "b", "s2b", store=store)
    assert not {e["event_id"] for e in in_a} & {e["event_id"] for e in in_b}


# --- 抽出の段階（未処理の検出） ---


def stage(log, target, name, outcome):
    return log.append(ev.KIND_STAGE, ev.CLASS_PROCESS, {"target": target["event_id"], "stage": name, "outcome": outcome})


def test_unprocessed_lists_utterances_without_a_done_record(tmp_path):
    store = ev.ensure_store(tmp_path)
    log = ev.SessionLog(tmp_path, store, "s1", stages=[ev.STAGE_ANSWER, ev.STAGE_DECISIONS], durable=False)
    utter = lambda text, extract=True: log.append(ev.KIND_UTTERANCE, ev.CLASS_SOURCE,
                                                  {"line": {"id": text}, "extract": extract})
    done, failed, crashed, skipped, command_answer = utter("done"), utter("failed"), utter("crashed"), utter("skipped"), utter("no", False)
    for target in (done, failed, skipped):
        stage(log, target, ev.STAGE_ANSWER, ev.OUTCOME_DONE)
    stage(log, done, ev.STAGE_DECISIONS, ev.OUTCOME_DONE)
    stage(log, failed, ev.STAGE_DECISIONS, ev.OUTCOME_FAILED)
    stage(log, skipped, ev.STAGE_DECISIONS, ev.OUTCOME_SKIPPED)
    rows = {r["utterance_id"]: r for r in ev.unprocessed(ev.read_session(log.path).events)}
    assert set(rows) == {"failed", "crashed", "skipped"}
    assert rows["failed"]["missing"] == [ev.STAGE_DECISIONS] and rows["failed"]["failed"] == [ev.STAGE_DECISIONS]
    assert rows["crashed"]["missing"] == [ev.STAGE_ANSWER, ev.STAGE_DECISIONS] and rows["crashed"]["failed"] == []
    assert rows["skipped"]["missing"] == [ev.STAGE_DECISIONS]
    # 後から done が記録されれば、未処理ではなくなる（MVP25 の再処理が使う形）
    stage(log, failed, ev.STAGE_DECISIONS, ev.OUTCOME_DONE)
    assert "failed" not in {r["utterance_id"] for r in ev.unprocessed(ev.read_session(log.path).events)}


# --- コマンド ---


def run_main(*argv):
    out = io.StringIO()
    code = ev.main(list(argv), out=out)
    return code, out.getvalue()


def test_ack_records_the_acknowledgement_but_the_problem_stays_a_problem(tmp_path):
    """ack は、利用者が認識したことの記録。点検の結果は変わらず、検証の対象からも外れない（MVP22 のレビュー：重大1・重要2）。"""
    store, log, _ = write_session(tmp_path)
    assert run_main("--dir", str(tmp_path), "verify")[0] == 0
    before = log.path.read_bytes()
    log.path.write_bytes(b"\n".join(lines_of(log.path)[:3]) + b"\n")
    damaged = log.path.read_bytes()
    code, text = run_main("--dir", str(tmp_path), "verify")
    assert code == 1 and "truncated_or_changed" in text
    code, text = run_main("--dir", str(tmp_path), "ack", "s1", "--reason", "確認した")
    assert code == 0 and "直っていません" in text and "解除しません" in text
    assert log.path.read_bytes() == damaged != before  # 記録そのものは直さない
    scan = ev.scan_origin(tmp_path, store["origin_id"])
    assert [p["kind"] for p in scan.problems] == ["truncated_or_changed"] and scan.problems[0]["acknowledged"] is True
    assert len(list(scan.events())) == 3  # 承知したセッションのイベントも、読み取りの対象のまま
    code, text = run_main("--dir", str(tmp_path), "verify")
    assert code == 1 and "承知の記録あり" in text


def test_an_acknowledgement_is_bound_to_the_state_it_was_given_for(tmp_path):
    """承知した後に記録がさらに変わったら、承知していない不整合に戻る。"""
    store, log, _ = write_session(tmp_path)
    log.path.write_bytes(b"\n".join(lines_of(log.path)[:3]) + b"\n")
    assert run_main("--dir", str(tmp_path), "ack", "s1", "--reason", "確認した")[0] == 0
    assert ev.scan_origin(tmp_path, store["origin_id"]).problems[0].get("acknowledged") is True
    log.path.write_bytes(b"")  # さらに失われた
    problems = ev.scan_origin(tmp_path, store["origin_id"]).problems
    assert problems and not any(p.get("acknowledged") for p in problems)
    assert "承知の記録あり" not in run_main("--dir", str(tmp_path), "verify")[1]


def test_ack_refuses_unknown_sessions_and_sessions_without_problems(tmp_path):
    write_session(tmp_path)
    ledger = tmp_path / ev.load_store(tmp_path)["origin_id"] / ev.LEDGER_FILE
    before = ledger.read_bytes()
    for session_id in ("no-such-session", "s1"):
        code, text = run_main("--dir", str(tmp_path), "ack", session_id, "--reason", "x")
        assert code == 1 and "記録しませんでした" in text
    assert ledger.read_bytes() == before


# --- 復旧の途中の異常終了・終了の印の ID（MVP22 のレビュー：重要4・ID の再利用） ---


def unclosed_with_fragment(tmp_path):
    store, log, written = write_session(tmp_path, close=False)
    with open(log.path, "ab") as f:
        f.write(b'{"format": 2, "event_id": "ev12')
    return store, log, written


@pytest.mark.parametrize("stopped_at", ["after_newline", "inside_the_closing_event", "twice"])
def test_a_recovery_that_stops_halfway_can_be_recovered_again(tmp_path, stopped_at):
    """復旧が、断片の後ろに改行を足して終了の印を書く途中で止まっても、次の復旧で閉じられる（原始記録は書き換えない）。"""
    store, log, written = unclosed_with_fragment(tmp_path)
    read = ev.read_session(log.path)
    closing = json.dumps(ev.build_event(
        origin_id=store["origin_id"], session_id="s1", seq=read.last_seq + 1, prev_sha256=read.last_sha256,
        klass=ev.CLASS_SOURCE, kind=ev.KIND_SESSION_RECOVERED, body={"fragments": read.tails, "count": read.last_seq + 1},
        member_id="alice", project="alpha"), ensure_ascii=False).encode("utf-8")
    extra = {"after_newline": b"\n", "inside_the_closing_event": b"\n" + closing[:200],
             "twice": b"\n" + closing[:200] + b"\n" + closing[:90]}[stopped_at]
    with open(log.path, "ab") as f:
        f.write(extra)
    before = log.path.read_bytes()
    read = ev.read_session(log.path)
    assert read.ok and not read.closed_by and len(read.tails) == {"after_newline": 1, "inside_the_closing_event": 2, "twice": 3}[stopped_at]
    event = ev.recover_session(tmp_path, store["origin_id"], "s1", read)
    assert log.path.read_bytes().startswith(before)  # 追記だけ
    again = ev.read_session(log.path)
    assert again.ok and again.closed_by == ev.KIND_SESSION_RECOVERED and again.tails == []
    assert again.fragments == read.tails == event["body"]["fragments"]
    assert [e["event_id"] for e in again.events[:-1]] == [e["event_id"] for e in ev.read_session(log.path).events[:-1]]
    assert len(again.events) == len(written) + 2  # 開始・発言・終了の印


def test_unreadable_lines_before_an_event_or_after_the_end_are_still_problems(tmp_path):
    """末尾の断片として扱うのは、終了の記録が無いセッションの、最後のイベントより後ろだけ。"""
    store, log, _ = write_session(tmp_path)
    rows = lines_of(log.path)
    log.path.write_bytes(b"\n".join([*rows[:2], b"{broken", *rows[2:]]) + b"\n")
    assert [p["kind"] for p in ev.read_session(log.path).problems] == ["broken_line"]
    log.path.write_bytes(b"\n".join(rows) + b"\n{broken\n")
    read = ev.read_session(log.path)
    assert [p["kind"] for p in read.problems] == ["broken_line"] and read.tails == []


def test_the_closing_event_of_a_recovery_does_not_reuse_the_id_of_a_lost_event(tmp_path):
    """末尾のイベントが失われたセッションを閉じても、終了の印は、失われたイベントと同じ ID にならない。"""
    store, log, written = write_session(tmp_path, close=False)
    lost = written[-1]
    log.path.write_bytes(b"\n".join(lines_of(log.path)[:-1]) + b"\n")  # 最後の発言が失われた
    read = ev.read_session(log.path)
    event = ev.recover_session(tmp_path, store["origin_id"], "s1", read)
    assert event["seq"] == lost["seq"] and event["event_id"] != lost["event_id"]
    assert event["ext"]["id_nonce"] and ev.event_problems(event) == []
    assert ev.read_session(log.path).ok
    # 2回の復旧（別の複製で、それぞれ閉じた場合）でも、同じ ID にならない
    other = ev.build_event(origin_id=store["origin_id"], session_id="s1", seq=event["seq"], prev_sha256=event["prev_sha256"],
                           klass=ev.CLASS_SOURCE, kind=ev.KIND_SESSION_RECOVERED, body={})
    assert other["event_id"] != event["event_id"]
    # nonce を変えると、ID の検証で見つかる。本文を除いた形でも ID を確かめられる
    forged = {**event, "ext": {**event["ext"], "id_nonce": "0" * 32}}
    assert any("event_id" in p for p in ev.event_problems(forged))
    assert ev.event_problems(ev.redact(event)) == []


# --- store.json の欠落・破損・知らない origin（MVP22 のレビュー：重要5） ---


def test_a_store_with_session_records_but_no_identity_is_not_taken_for_a_new_store(tmp_path):
    store, log, _ = write_session(tmp_path)
    (tmp_path / ev.STORE_FILE).unlink()
    with pytest.raises(ev.EventError, match="新しい記憶ストアとしては始めません"):
        ev.ensure_store(tmp_path)
    assert not (tmp_path / ev.STORE_FILE).exists()
    code, text = run_main("--dir", str(tmp_path), "verify")
    assert code == 1 and "no_store" in text and "unknown_origin" in text
    # 従来のファイルがイベントを指しているだけでも、新しい記憶ストアとして始めない
    empty = tmp_path / "empty"
    with pytest.raises(ev.EventError):
        ev.ensure_store(empty, has_records=True)
    assert ev.ensure_store(empty / "fresh")["features"] == []


def test_the_identity_can_be_restored_from_the_remaining_records(tmp_path):
    store, log, _ = write_session(tmp_path)
    (tmp_path / ev.STORE_FILE).unlink()
    # 復元するフォルダを指定しなければ、候補を示すだけで、何も書かない（見つかったフォルダを、自動では取り込まない）
    code, text = run_main("--dir", str(tmp_path), "origin", "restore", "--reason", "store.json を誤って消した")
    assert code == 1 and store["origin_id"] in text and "自動では取り込みません" in text
    assert not (tmp_path / ev.STORE_FILE).exists()
    code, text = run_main("--dir", str(tmp_path), "origin", "restore", "--reason", "store.json を誤って消した",
                          "--origin", store["origin_id"])
    assert code == 0 and "戻っていません" in text
    restored = ev.load_store(tmp_path)
    assert restored["legacy_origin_id"] == store["legacy_origin_id"]  # 既存の行の ID の材料は変わらない
    assert restored["origin_id"] != store["origin_id"] and store["origin_id"] in ev.store_origins(restored)
    assert restored["features"] == []  # 却下のイベントが無い
    # 不整合は無いが、識別を作り直したことは「確かめられない点」として残る（正常とは報告しない。終了コード 2）
    code, text = run_main("--dir", str(tmp_path), "verify")
    assert code == 2 and "不整合: 0 件" in text and "restored_store" in text
    assert len(list(ev.scan_origin(tmp_path, store["origin_id"]).events())) == 5
    assert run_main("--dir", str(tmp_path), "origin", "restore", "--reason", "x")[0] == 1  # 既にあるときは作り直さない


def test_a_folder_of_an_unknown_origin_is_reported(tmp_path):
    store, _, _ = write_session(tmp_path)
    other = tmp_path / "other"
    foreign, _, _ = write_session(other)
    shutil.copytree(other / foreign["origin_id"], tmp_path / foreign["origin_id"])
    assert ev.unknown_origins(tmp_path, ev.load_store(tmp_path)) == [foreign["origin_id"]]
    code, text = run_main("--dir", str(tmp_path), "verify")
    assert code == 1 and "unknown_origin" in text


@pytest.mark.parametrize("change", [
    lambda s: {**s, "origins": [{"x": 1}]},
    lambda s: {**s, "origins": "o1"},
    lambda s: {**s, "origins": [None]},
    lambda s: {**s, "origin_id": "../x"},
    lambda s: {**s, "features": [1]},
    lambda s: {**s, "legacy_origin_id": None},
    lambda s: [s],
])
def test_a_malformed_identity_is_an_error_not_an_exception(tmp_path, change):
    store, _, _ = write_session(tmp_path)
    (tmp_path / ev.STORE_FILE).write_text(json.dumps(change(store)), encoding="utf-8")
    with pytest.raises(ev.EventError):
        ev.load_store(tmp_path)
    for command in (["verify"], ["status"], ["origin", "show"], ["ack", "s1", "--reason", "x"]):
        code, text = run_main("--dir", str(tmp_path), *command)
        assert code == 1 and "[エラー]" in text


def test_an_identity_without_the_list_of_origins_still_reads(tmp_path):
    store, _, _ = write_session(tmp_path)
    (tmp_path / ev.STORE_FILE).write_text(json.dumps({k: v for k, v in store.items() if k != "origins"}), encoding="utf-8")
    assert run_main("--dir", str(tmp_path), "verify")[0] == 0


def test_status_and_origin_commands(tmp_path):
    store, log, _ = write_session(tmp_path)
    code, text = run_main("--dir", str(tmp_path), "status", "--json")
    assert code == 0 and len(json.loads(text)["unprocessed"]) == 3
    code, text = run_main("--dir", str(tmp_path), "origin", "show")
    assert json.loads(text)["origin_id"] == store["origin_id"]
    code, text = run_main("--dir", str(tmp_path), "origin", "rotate", "--reason", "copied")
    assert code == 0 and ev.load_store(tmp_path)["origin_id"] != store["origin_id"]
    assert run_main("--dir", str(tmp_path / "none"), "verify")[0] == 1


def test_an_acknowledgement_does_not_make_an_unlisted_session_listed(tmp_path):
    """再現（修正後の評価で見つかった）：台帳が失われた記憶ストアで ack を書くと、承知の行が台帳に入り、
    「台帳に無いセッション」という不整合が消えて、確定の停止が解除された。"""
    store, log, _ = write_session(tmp_path)
    (log.path.parent / ev.LEDGER_FILE).unlink()
    assert [p["kind"] for p in problems_of(tmp_path, store)] == ["unlisted_session"]
    assert run_main("--dir", str(tmp_path), "ack", "s1", "--reason", "確認した")[0] == 0
    scan = ev.scan_origin(tmp_path, store["origin_id"])
    assert [(p["kind"], p.get("acknowledged")) for p in scan.problems] == [("unlisted_session", True)]
    assert scan.unclosed == []  # 終了の記録のあるファイルを、開始の記録の無いまま、閉じ直さない
    assert run_main("--dir", str(tmp_path), "verify")[0] == 1
