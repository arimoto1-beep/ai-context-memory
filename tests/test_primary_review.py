"""MVP22 の独立レビューで見つかった不具合の再現と、修正の回帰試験。

- 承知の記録（ack）で、不整合のある状態を基に確定を再開できた（重大1）／ack が永続で、セッション全体に効いた（重要2）
- 写しの途中の欠落の、明示的な修復（repair-mirrors）と、修復の途中の異常終了・再実行
- 復旧の途中の異常終了（重要4）
- 一次記憶のイベントに記録の無い期間の検出（重要6）
- 完了の記録だけが失われた、反映済みの発言（重要7。再処理は実装していない）
- イベントを有効にした状態での、確認・取り消しの異常終了（重要8）
"""

import io
import json
from pathlib import Path

import pytest

import test_memory_confirmation as tc
import test_memory_revert as tr
from ai_context_memory import audit, chat, cli
from ai_context_memory import decisions as dm
from ai_context_memory import events as ev
from ai_context_memory.chat import ChatSession
from ai_context_memory.confirmation import load_confirmations
from ai_context_memory.revert import load_reverts
from ai_context_memory.structured_memory import load_memory_history, load_memory_pending, load_memory_state
from test_decisions import ADD_KEEP, ADD_LEGACY, KEEP, LEGACY, FakeLLM, cand, run_cli
from test_primary_memory import (
    PATH_ORDER,
    all_events,
    conversation,
    jsonl,
    open_session,
    paths,  # noqa: F401  (fixture)
    session_file,
    verify_ok,
)

THIRD = "評価の記録はリポジトリの外に置きます。"
ADD_THIRD = cand(statement="評価の記録はリポジトリの外に置く", targets=["評価の記録"], evidence=THIRD)
FOURTH = "テストは毎回すべて実行します。"
ADD_FOURTH = cand(statement="テストは毎回すべて実行する", targets=["テスト"], evidence=FOURTH)


class Killed(BaseException):
    """書き込みの途中でプロセスが止まったことの代わり（except Exception では捕まらない）。"""


def three_decisions(paths):
    """3つのセッションで、判断を1件ずつ登録する。セッション ID のリストを返す。"""
    ids = []
    for text, candidate in ((LEGACY, ADD_LEGACY), (KEEP, ADD_KEEP), (THIRD, ADD_THIRD)):
        session = open_session(paths, FakeLLM([[candidate]]))
        run_cli(session, [text])
        ids.append(session.session_id)
    return ids


def drop_line(path, index):
    rows = Path(path).read_bytes().splitlines(keepends=True)
    removed = rows.pop(index)
    Path(path).write_bytes(b"".join(rows))
    return removed


def ack(paths, session_id):
    out = io.StringIO()
    return ev.main(["--dir", str(paths["events_dir"]), "ack", session_id, "--reason", "確認した"], out=out), out.getvalue()


def decisions_of(paths):
    return list(dm.load_state(paths["decision_path"])["decisions"])


def repair(paths, apply=True):
    """対話の CLI の repair-mirrors と同じ処理（ロックと AI の用意を除く）。(終了コード, 出力の行) を返す。"""
    lines = []
    plan = open_session(paths, read_only=True)
    if not apply:
        return cli.run_repair(plan, False, lines.append), lines
    try:
        plan_id = plan.plan_id(plan.mirror_repair_plan())  # 計画を確かめてから、その指紋で実行する
    except ev.EventError:
        plan_id = None
    session = open_session(paths)
    code = cli.run_repair(session, True, lines.append, plan_id=plan_id)
    return code, lines


# --- 承知の記録（ack）と、写しの修復 ---


def test_an_acknowledgement_does_not_resume_confirmation_on_a_log_missing_a_decision(paths):
    """再現：判断のログの途中（d002）が欠けた状態で、そのセッションを ack すると、d002 の無い現在値を基に d004 を登録できた。"""
    ids = three_decisions(paths)
    drop_line(paths["decision_path"], 1)
    assert decisions_of(paths) == ["d001", "d003"]  # 写しの現在値には d002 が無い（正本にはある）
    blocked = open_session(paths)
    assert blocked.decision_write_blocked and "repair-mirrors" in blocked.decision_write_blocked
    assert list(blocked.mirror_gaps) == ["decisions"]
    assert [e["session_id"] for e in blocked.mirror_gaps["decisions"]["missing"]] == [ids[1]]  # どのセッションの記録か
    # 一次記憶のイベントは正常なので、ack の対象になる不整合が無い（記録されない）
    for session_id in ids:
        code, text = ack(paths, session_id)
        assert code == 1 and "記録しませんでした" in text
    session = open_session(paths, FakeLLM([[ADD_FOURTH]]))
    assert session.decision_write_blocked
    before = paths["decision_path"].read_bytes()
    outputs = run_cli(session, [FOURTH])
    assert paths["decision_path"].read_bytes() == before and decisions_of(paths) == ["d001", "d003"]
    assert any("判断の記憶の書き込みを停止しています" in line for line in outputs)


def test_the_repair_shows_the_plan_first_and_changes_nothing_without_apply(paths):
    ids = three_decisions(paths)
    drop_line(paths["decision_path"], 1)
    before = {name: Path(path).read_bytes() for name, path in paths.items() if Path(path).is_file()}
    events_before = len(all_events(paths))
    code, lines = repair(paths, apply=False)
    assert code == 0
    assert any("[修復の計画] 判断の記憶" in line and "1 件" in line for line in lines)
    assert any("2 行目へ入れる" in line and ids[1] in line for line in lines)
    assert any("今回は何も変更していません" in line for line in lines)
    assert {name: Path(path).read_bytes() for name, path in paths.items() if Path(path).is_file()} == before
    assert len(all_events(paths)) == events_before  # 計画の表示だけでは、イベントも書かない
    assert not list(paths["decision_path"].parent.glob("*.before-repair.*"))


def test_the_repair_restores_the_missing_line_at_its_place_and_keeps_the_original(paths):
    ids = three_decisions(paths)
    original = paths["decision_path"].read_bytes()
    removed = drop_line(paths["decision_path"], 1)
    damaged = paths["decision_path"].read_bytes()
    code, lines = repair(paths)
    assert code == 0 and any("[修復] 判断の記憶: 1 行を補いました" in line for line in lines)
    assert paths["decision_path"].read_bytes() == original  # 既存の行は1バイトも変えず、欠けた行が元の位置に戻る
    assert json.loads(removed) == jsonl(paths["decision_path"])[1]
    [backup] = paths["decision_path"].parent.glob("decisions.jsonl.before-repair.*")
    assert backup.read_bytes() == damaged  # 修復前のファイルは、別名で残る
    # 修復したことは、一次記憶に、利用者の操作として残る
    [record] = [e for e in all_events(paths) if e["kind"] == ev.KIND_REPAIR_MIRROR]
    assert record["class"] == ev.CLASS_ACT and record["body"]["mirror"] == "decisions" and record["body"]["lines"] == [2]
    assert record["body"]["inserted"] == [jsonl(paths["decision_path"])[1]["event_id"]]
    # 修復の開始と結果は、別の記録（途中で止まった修復を、後から追える）
    [done] = [e for e in all_events(paths) if e["kind"] == ev.KIND_REPAIR_DONE]
    assert done["body"]["repair"] == record["event_id"] and done["body"]["outcome"] == "applied"
    assert record["body"]["verified"] is True  # 修復後の内容が、正常な終了の時点の内容と一致することを確かめた
    # 起動し直すと、照合は通り、確定を再開する
    session = open_session(paths, FakeLLM([[ADD_FOURTH]]))
    assert not session.decision_write_blocked and not session.write_blocked, session.startup_messages
    run_cli(session, [FOURTH])
    assert decisions_of(paths) == ["d001", "d002", "d003", "d004"]
    verify_ok(paths)
    # 再実行しても、何もしない
    code, lines = repair(paths)
    assert code == 0 and any("修復する写しの欠落はありません" in line for line in lines)
    assert len(list(paths["decision_path"].parent.glob("decisions.jsonl.before-repair.*"))) == 1


@pytest.mark.parametrize("stop", ["event", "backup", "replace"])
def test_a_repair_that_stops_halfway_leaves_the_file_whole_and_can_be_run_again(paths, monkeypatch, stop):
    """修復の途中（修復の記録の後・修復前のファイルを残す途中・置き換えの直前）で止まっても、ファイルは修復前か修復後のどちらかで、
    再実行で完了する。行は重複しない。"""
    three_decisions(paths)
    original = paths["decision_path"].read_bytes()
    drop_line(paths["decision_path"], 1)
    damaged = paths["decision_path"].read_bytes()
    real_replace = chat.os.replace
    calls = {"n": 0}

    def replace(source, target):
        calls["n"] += 1
        if (stop == "backup" and calls["n"] == 1) or (stop == "replace" and calls["n"] == 2):
            raise Killed()
        return real_replace(source, target)

    session = open_session(paths)
    plans = session.mirror_repair_plan()
    if stop == "event":
        monkeypatch.setattr(session.event_log, "append", lambda *a, **k: (_ for _ in ()).throw(Killed()))
    else:
        monkeypatch.setattr(chat.os, "replace", replace)
    with pytest.raises(Killed):
        session.repair_mirrors(plans)
    monkeypatch.setattr(chat.os, "replace", real_replace)
    assert paths["decision_path"].read_bytes() == damaged  # 置き換えの前に止まったので、修復前のまま
    assert open_session(paths).decision_write_blocked  # 直っていない間は、確定しない
    code, lines = repair(paths)
    assert code == 0, lines
    assert paths["decision_path"].read_bytes() == original
    session = open_session(paths)
    assert not session.decision_write_blocked and decisions_of(paths) == ["d001", "d002", "d003"]
    verify_ok(paths)
    backups = list(paths["decision_path"].parent.glob("decisions.jsonl.before-repair.*"))
    assert len(backups) == 1 and backups[0].read_bytes() == damaged


def test_the_repair_refuses_when_the_file_changed_after_the_plan(paths):
    three_decisions(paths)
    drop_line(paths["decision_path"], 1)
    session = open_session(paths)
    plans = session.mirror_repair_plan()
    drop_line(paths["decision_path"], 0)
    changed = paths["decision_path"].read_bytes()
    with pytest.raises(ev.EventError, match="変わっています"):
        session.repair_mirrors(plans)
    assert paths["decision_path"].read_bytes() == changed
    assert not list(paths["decision_path"].parent.glob("*.repair-tmp"))


def test_the_repair_does_not_use_damaged_events_as_its_source(paths):
    """修復の元にするのは、正常な一次記憶だけ。イベントに不整合があるとき・写しが指すイベントが無いときは、修復しない。"""
    ids = three_decisions(paths)
    drop_line(paths["decision_path"], 1)
    first = ev.session_path(paths["events_dir"], ev.load_store(paths["events_dir"])["origin_id"], ids[0])
    first.write_text(first.read_text(encoding="utf-8").replace("src/legacy_utils.py", "src/OTHER.py", 1), encoding="utf-8")
    before = paths["decision_path"].read_bytes()
    code, lines = repair(paths)
    assert code == 1 and any("不整合があるため、写しを修復できません" in line for line in lines)
    assert paths["decision_path"].read_bytes() == before
    # 承知の記録を書いても、変わらない（その後にさらに変えても、検証の対象のまま）
    assert ack(paths, ids[0])[0] == 0
    session = open_session(paths)
    assert session.decision_write_blocked and session.write_blocked
    assert repair(paths)[0] == 1
    first.write_bytes(b"")
    session = open_session(paths)
    assert session.decision_write_blocked
    assert not any(p.get("acknowledged") for p in session.event_problems)
    assert ev.main(["--dir", str(paths["events_dir"]), "verify"], out=io.StringIO()) == 1


def test_the_repair_of_the_conversation_and_of_the_confirmation_log(tmp_path, monkeypatch):
    files, events = confirmation_store(tmp_path)
    run_confirmation(files, events)
    originals = {index: files[index].read_bytes() for index in (0, 7)}
    drop_line(files[0], 1)
    drop_line(files[7], 2)
    session = ChatSession(tc.FakeLLM(), *files, events_dir=events)
    assert session.write_blocked and "確認ログ" in session.write_blocked
    assert any("[警告] 会話原文に、一次記憶のイベントにある記録が 1 件ありません" in m for m in session.startup_messages)
    lines = []
    assert cli.run_repair(session, True, lines.append, plan_id=session.plan_id(session.mirror_repair_plan())) == 0, lines
    assert {index: files[index].read_bytes() for index in (0, 7)} == originals
    again = ChatSession(tc.FakeLLM(), *files, events_dir=events)
    assert not again.write_blocked and not [m for m in again.startup_messages if "ありません" in m]
    assert ev.verify(events)["errors"] == []


def test_the_repair_command_of_the_cli(paths, monkeypatch, capsys):
    three_decisions(paths)
    original = paths["decision_path"].read_bytes()
    drop_line(paths["decision_path"], 1)
    arguments = [FakeLLM(), *[paths[k] for k in PATH_ORDER], "alpha", False, "alice", paths["events_dir"]]
    assert cli._main_session(*arguments, {"command": cli.REPAIR_COMMAND, "apply": False, "plan": None}) == 0
    shown = capsys.readouterr().out
    assert "[修復の計画] 判断の記憶" in shown and paths["decision_path"].read_bytes() != original
    plan_id = shown.split("計画の指紋: ")[1].split()[0]
    # 計画の指紋が違えば、実行しない
    assert cli._main_session(*arguments, {"command": cli.REPAIR_COMMAND, "apply": True, "plan": "0" * 12}) == 1
    assert "いまの計画と違います" in capsys.readouterr().out and paths["decision_path"].read_bytes() != original
    assert cli._main_session(*arguments, {"command": cli.REPAIR_COMMAND, "apply": True, "plan": plan_id}) == 0
    assert "修復しました" in capsys.readouterr().out and paths["decision_path"].read_bytes() == original
    assert cli.main(["unknown-command"]) == 2 and "使い方" in capsys.readouterr().out
    assert cli.main(["repair-mirrors", "--force"]) == 2
    assert cli.main(["repair-mirrors", "--apply"]) == 2  # 計画の指紋なしでは、実行しない


# --- 復旧の途中の異常終了 ---


@pytest.mark.parametrize("extra", [b"\n", b'\n{"format": 2, "kind": "session.recov'])
def test_a_startup_after_a_recovery_that_stopped_halfway_closes_the_session(paths, extra):
    """再現：断片のあるセッションの復旧が、改行を足した後・終了の印の途中で止まると、以後の起動が毎回、確定を止めた。"""
    first = open_session(paths, FakeLLM([[ADD_LEGACY]]))
    first.begin_turn()
    first.send(LEGACY)
    first.update_decisions(LEGACY)  # 終了の記録を書かずに止まった
    path = session_file(paths, first)
    with open(path, "ab") as f:
        f.write(b'{"format": 2, "event_id": "ev12' + extra)
    before = path.read_bytes()
    session = open_session(paths)
    assert not session.write_blocked and not session.decision_write_blocked, session.startup_messages
    assert any("終了の印を追記しました" in m and "断片" in m for m in session.startup_messages)
    assert path.read_bytes().startswith(before)
    verify_ok(paths)
    again = open_session(paths)
    assert not again.write_blocked and not [m for m in again.startup_messages if "終了の印" in m]
    assert decisions_of(paths) == ["d001"]


# --- 一次記憶のイベントに記録の無い期間 ---


def test_rows_written_without_events_are_counted_and_shown(paths):
    """再現：イベントなし（旧版のコードを含む）で書かれた期間の行が、警告も無く、点検でも見えなかった。"""
    run_cli(open_session(paths, FakeLLM([[ADD_LEGACY]])), [LEGACY])
    without = {name: path for name, path in paths.items() if name != "events_dir"}
    run_cli(open_session(without, FakeLLM([[ADD_KEEP]])), [KEEP])
    events_before = len(all_events(paths))
    session = open_session(paths, FakeLLM([[ADD_THIRD]]))
    assert session.unrecorded == {"conversation": 2, "decisions": 1}
    assert any("一次記憶のイベントに記録の無い行があります（会話原文 2 行・判断の記憶 1 行）" in m and "推測で補いません" in m
               for m in session.startup_messages)
    # その行自体が原始記録で、イベントは作らない。ただし、正常な終了の後の変更なので、検証済みの記憶としては扱わない
    # （2回目のレビューの後の、利用者の決定：旧版の使用と外部からの変更を区別できないときは、安全側に倒す）
    assert session.write_blocked and session.decision_write_blocked
    assert len(all_events(paths)) == events_before  # 存在しない原始記録を作らない
    run_cli(session, [THIRD])
    assert decisions_of(paths) == ["d001", "d002"]  # 確定しない
    report = audit.audit(audit.paths_in(paths["history_path"].parent))
    findings = [f for f in report["findings"] if f["check"] == "event_coverage"]
    [finding] = [f for f in findings if "'conversation': 2" in f["detail"]]
    assert finding["severity"] == audit.SEVERITY_WARNING
    # 正常な終了の後の、記録の無い追記・変更は、開始の記録にも残り、後から監査で分かる
    assert any("過去に、一次記憶のイベントに記録の無い追記・変更がありました" in f["detail"] for f in findings)
    assert any(f["check"] == "layer_integrity" and f["severity"] == audit.SEVERITY_ERROR and f["target"] == "decisions"
               for f in report["findings"])
    assert report["counts"]["events"]["unrecorded"] == {"conversation": 2, "decisions": 1}


def test_a_store_that_never_used_events_before_reports_no_unrecorded_rows(paths):
    without = {name: path for name, path in paths.items() if name != "events_dir"}
    run_cli(open_session(without, FakeLLM([[ADD_LEGACY]])), [LEGACY])
    session = open_session(paths)
    assert session.unrecorded == {} and not [m for m in session.startup_messages if "記録の無い行" in m]


# --- 完了の記録だけが失われた発言 ---


def test_a_lost_stage_record_makes_an_applied_utterance_look_unfinished(paths):
    """段階の記録（同期を待たない）だけが失われると、反映済みの発言が「完了の記録が無い発言」に現れる。

    再処理は実装していない。完了の記録が無いことは、未処理を意味するとは限らない（MVP24〜25 の前提：処理結果との対応づけ・冪等性）。
    判断は、判断のイベントの derived_from で、その発言から登録済みと分かる。
    """
    first = open_session(paths, FakeLLM([[ADD_LEGACY]]))
    first.begin_turn()
    first.send(LEGACY)
    first.update_decisions(LEGACY)
    path = session_file(paths, first)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["kind"] for r in rows][-2:] == [ev.KIND_DECISION, ev.KIND_STAGE]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[:-1]), encoding="utf-8")
    session = open_session(paths)
    assert decisions_of(paths) == ["d001"]  # 反映は済んでいる
    [row] = session.unprocessed
    assert ev.STAGE_DECISIONS in row["missing"]
    assert any("反映済みの発言を含むことがあります" in m for m in session.startup_messages)
    [decision] = [e for e in all_events(paths) if e["kind"] == ev.KIND_DECISION]
    assert decision["refs"] == [{"rel": "derived_from", "event_id": row["event_id"]}]


# --- イベントを有効にした状態での、確認・取り消しの異常終了 ---

CONFIRM_INPUTS = ["/confirm p001", tc.ANSWER, "y"]
CONFIRM_EVENTS = ["prepared", "presented", "judged", "approval", "commit", "applied"]
REVERT_EVENTS = ["prepared", "presented", "approval", "commit", "applied"]


@pytest.fixture
def clock(monkeypatch):
    import itertools

    minutes = itertools.count(1)
    monkeypatch.setattr("ai_context_memory.chat.timestamp_now", lambda: f"2026-10-17T10:{next(minutes) % 60:02d}:00+09:00")


def confirmation_store(tmp_path):
    files = tr.make_revert_paths(tmp_path)
    return files, tmp_path / "data" / "events"


def run_confirmation(files, events):
    return tc.run_cli(ChatSession(tc.FakeLLM([tc.judge("replace", tc.ANSWER)]), *files, events_dir=events), CONFIRM_INPUTS)


def snapshot(files):
    return {
        "state": [(i["key"], i["value"]) for i in load_memory_state(files[4])],
        "pending": [(p["id"], p["status"]) for p in load_memory_pending(files[6])],
        "history": [(h["operation"], h.get("old_value"), h.get("value")) for h in
                    (load_memory_history(files[5]) if files[5].exists() else [])],
    }


def kill_on(monkeypatch, function, name):
    real = getattr(chat, function)

    def wrapper(path, event):
        if event.get("event") == name:
            raise Killed()
        return real(path, event)

    monkeypatch.setattr(chat, function, wrapper)
    return real


def kill_first_append_of_the_recovery(monkeypatch, function, real):
    count = {"n": 0}

    def wrapper(path, event):
        result = real(path, event)
        count["n"] += 1
        if count["n"] == 1:
            raise Killed()
        return result

    monkeypatch.setattr(chat, function, wrapper)


def settle(files, events, monkeypatch, function, real, also_stop_the_recovery):
    """止まった後の起動（必要なら、1回目の起動も途中で止める）。最後に、2回続けて起動して、落ち着いた状態を返す。"""
    if also_stop_the_recovery:
        kill_first_append_of_the_recovery(monkeypatch, function, real)
        try:
            ChatSession(tc.FakeLLM(), *files, events_dir=events)
        except Killed:
            pass
    monkeypatch.setattr(chat, function, real)
    sessions = []
    for _ in range(2):
        session = ChatSession(tc.FakeLLM(), *files, events_dir=events)
        sessions.append(session)
        session.close()
    return sessions[-1]


@pytest.mark.parametrize("also_stop_the_recovery", [False, True])
@pytest.mark.parametrize("name", CONFIRM_EVENTS)
def test_a_confirmation_that_stops_after_the_event_and_before_the_log(tmp_path, clock, monkeypatch, name, also_stop_the_recovery):
    """確認の各記録を、一次記憶に書いた直後・確認ログへ写す前に止める。置換は、1回だけ反映されるか、まったく反映されないかのどちらか。"""
    files, events = confirmation_store(tmp_path)
    real = kill_on(monkeypatch, "append_confirmation", name)
    with pytest.raises(Killed):
        run_confirmation(files, events)
    last = settle(files, events, monkeypatch, "append_confirmation", real, also_stop_the_recovery)
    assert not last.write_blocked, last.startup_messages
    result = snapshot(files)
    applied = {"state": [("home_location", "名古屋")], "pending": [("p001", "resolved")], "history": [("replace", "川崎", "名古屋")]}
    untouched = {"state": [("home_location", "川崎")], "pending": [("p001", "unresolved")], "history": []}
    assert result == (applied if name == "applied" else untouched)
    log = [e["event"] for e in load_confirmations(files[7])]
    assert all(log.count(n) <= 1 for n in ("approval", "commit", "applied"))  # 写しに、同じ記録が2回入らない
    assert log[-1] == {"applied": "applied", "commit": "failed"}.get(name, "expired")
    # 一次記憶と確認ログが、同じ記録を同じ順で持つ
    in_events = [e for e in all_events_of(events) if e["kind"].startswith("confirmation.")]
    assert [e["event_id"] for e in in_events] == [r["event_id"] for r in load_confirmations(files[7])]
    assert ev.verify(events)["errors"] == []
    # 承認して確定の記録（commit）まで書かれていても、反映が完了したとは限らない：applied と対で判断する
    commits = [e for e in in_events if e["kind"] == "confirmation.commit"]
    assert all(e["ext"]["basis"] == ev.BASIS_HUMAN_APPROVED for e in commits)
    if name == "commit":
        assert commits and not [e for e in in_events if e["kind"] == "confirmation.applied"]


@pytest.mark.parametrize("also_stop_the_recovery", [False, True])
@pytest.mark.parametrize("name", REVERT_EVENTS)
def test_a_revert_that_stops_after_the_event_and_before_the_log(tmp_path, clock, monkeypatch, name, also_stop_the_recovery):
    """取り消しの各記録を、一次記憶に書いた直後・取り消しログへ写す前に止める。取り消しは、1回だけ反映されるか、されないか。"""
    files, events = confirmation_store(tmp_path)
    run_confirmation(files, events)
    confirmed = snapshot(files)
    assert confirmed["state"] == [("home_location", "名古屋")]
    real = kill_on(monkeypatch, "append_revert", name)
    with pytest.raises(Killed):
        tc.run_cli(ChatSession(tc.FakeLLM(), *files, events_dir=events), ["/revert c001", "y"])
    last = settle(files, events, monkeypatch, "append_revert", real, also_stop_the_recovery)
    assert not last.write_blocked, last.startup_messages
    result = snapshot(files)
    if name == "applied":
        assert result["state"] == [("home_location", "川崎")]
        assert result["pending"] == [("p001", "reverted"), ("p002", "unresolved")]  # 発言は、新しい保留として戻る
        assert [h[0] for h in result["history"]] == ["replace", "revert"]
    else:
        assert result == confirmed
    log = [e["event"] for e in load_reverts(files[8])]
    assert all(log.count(n) <= 1 for n in ("approval", "commit", "applied"))
    in_events = [e for e in all_events_of(events) if e["kind"].startswith("revert.")]
    assert [e["event_id"] for e in in_events] == [r["event_id"] for r in load_reverts(files[8])]
    assert ev.verify(events)["errors"] == []


def test_the_confirmation_and_the_revert_with_events_end_like_without_events(tmp_path, clock):
    """イベントありの確認・取り消しの結果（現在値・保留・変更履歴）は、イベントなしと同じ。"""
    results = []
    for folder, with_events in (("with", True), ("without", False)):
        files = tr.make_revert_paths(tmp_path / folder)
        events = tmp_path / folder / "data" / "events" if with_events else None
        tc.run_cli(ChatSession(tc.FakeLLM([tc.judge("replace", tc.ANSWER)]), *files, events_dir=events), CONFIRM_INPUTS)
        middle = snapshot(files)
        tc.run_cli(ChatSession(tc.FakeLLM(), *files, events_dir=events), ["/revert c001", "y"])
        results.append((middle, snapshot(files), [e["event"] for e in load_confirmations(files[7])],
                        [e["event"] for e in load_reverts(files[8])]))
    assert results[0] == results[1]
    assert results[0][2] == CONFIRM_EVENTS and results[0][3] == REVERT_EVENTS


def all_events_of(events_dir):
    store = ev.load_store(events_dir)
    events = []
    for origin_id in ev.store_origins(store):
        scan = ev.scan_origin(events_dir, origin_id)
        for session_id in scan.ledger:
            if session_id in scan.sessions:
                events += scan.sessions[session_id].events
    return events


@pytest.mark.parametrize("lost", ["ledger", "rows_of_a_session"])
def test_an_acknowledgement_does_not_resume_confirmation_after_the_ledger_is_lost(paths, lost):
    ids = three_decisions(paths)
    ledger = ev.session_dir(paths["events_dir"], ev.load_store(paths["events_dir"])["origin_id"]) / ev.LEDGER_FILE
    if lost == "ledger":
        ledger.unlink()
    else:
        rows = [row for row in ledger.read_text(encoding="utf-8").splitlines() if ids[1] not in row]
        ledger.write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert open_session(paths).decision_write_blocked
    for session_id in ids:
        ack(paths, session_id)
    session = open_session(paths, FakeLLM([[ADD_FOURTH]]))
    assert session.decision_write_blocked and session.write_blocked
    run_cli(session, [FOURTH])
    assert decisions_of(paths) == ["d001", "d002", "d003"]
    assert ev.main(["--dir", str(paths["events_dir"]), "verify"], out=io.StringIO()) == 1


def test_the_audit_reports_a_lost_events_directory_and_a_lost_identity(paths):
    import shutil

    three_decisions(paths)
    folder = paths["history_path"].parent
    (paths["events_dir"] / ev.STORE_FILE).rename(folder / "store.json.aside")
    report = audit.audit(audit.paths_in(folder))
    assert any(f["check"] == "event_integrity" and "セッションの記録のフォルダ" in f["detail"] for f in report["findings"])
    shutil.rmtree(paths["events_dir"])
    report = audit.audit(audit.paths_in(folder))
    assert report["summary"]["error"] >= 1
    assert any(f["check"] == "event_integrity" and "イベントのディレクトリの欠落" in f["detail"] for f in report["findings"])


def test_the_restored_identity_keeps_the_features_found_in_the_events(paths):
    """store.json を作り直すとき、使っている機能（旧版のコードで読めない記録）は、残っているイベントから決める。"""
    from test_primary_memory import held_end_session, pending_session

    held_end_session(paths)
    run_cli(open_session(paths), ["/reject dp001", "y"])
    assert ev.load_store(paths["events_dir"])["features"] == [ev.FEATURE_DECISION_REJECT]
    origin = ev.load_store(paths["events_dir"])["origin_id"]
    (paths["events_dir"] / ev.STORE_FILE).unlink()
    assert ev.main(["--dir", str(paths["events_dir"]), "origin", "restore", "--reason", "x", "--origin", origin],
                   out=io.StringIO()) == 0
    assert ev.load_store(paths["events_dir"])["features"] == [ev.FEATURE_DECISION_REJECT]
    session = open_session(paths)
    assert not session.decision_write_blocked and not session.write_blocked, session.startup_messages
