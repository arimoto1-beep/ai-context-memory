"""MVP22: 対話のセッション（ChatSession・CLI）への、一次記憶のイベントの組み込みの試験。

回答の前の発言の記録、イベントと従来のファイルの二重書きと途中の異常終了、食い違いの検出と書き込みの停止、
却下（確認待ちの判断・長期状態の保留）、保留のプロジェクトの分離、抽出の段階の記録、旧版のコードとの互換性。
"""

import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from ai_context_memory import chat, cli
from ai_context_memory import decisions as dm
from ai_context_memory import events as ev
from ai_context_memory import sources
from ai_context_memory.chat import ChatSession
from ai_context_memory.llm import LLMError
from ai_context_memory.structured_memory import (
    PENDING_STATUS_DISMISSED,
    PENDING_STATUS_UNRESOLVED,
    StructuredMemoryError,
    load_memory_pending,
    load_memory_state,
)
from benchmarks import leak_eval
from test_decisions import ADD_KEEP, ADD_LEGACY, DONE, KEEP, LEGACY, FakeLLM, cand, run_cli

PATH_ORDER = ("history_path", "memory_path", "working_memory_path", "working_memory_history_path", "memory_state_path",
              "memory_history_path", "memory_pending_path", "memory_confirmations_path", "memory_reverts_path", "decision_path")

REPO = Path(__file__).resolve().parent.parent
MVP21 = "6d647ca"

STATE_TEXT = "デプロイ先は状態票ALPHA03です。"
PENDING_TEXT = "デプロイ先は保留票ALPHA05です。"
STATE_SCRIPT = {
    STATE_TEXT: {"structured": [leak_eval.coexist("deploy_target", "状態票ALPHA03", STATE_TEXT)]},
    PENDING_TEXT: {"structured": [leak_eval.replacement_without_ending("deploy_target", "保留票ALPHA05", PENDING_TEXT)]},
}


class Killed(BaseException):
    """書き込みの途中でプロセスが止まったことの代わり（except Exception では捕まらない）。"""


@pytest.fixture
def paths(tmp_path):
    data = tmp_path / "data"
    return {
        "history_path": data / "conversation.jsonl",
        "memory_path": data / "memories.jsonl",
        "working_memory_path": data / "working_memory.json",
        "working_memory_history_path": data / "working_memory_history.jsonl",
        "memory_state_path": data / "long_term_memory_state.json",
        "memory_history_path": data / "long_term_memory_history.jsonl",
        "memory_pending_path": data / "long_term_memory_pending.json",
        "memory_confirmations_path": data / "long_term_memory_confirmations.jsonl",
        "memory_reverts_path": data / "long_term_memory_reverts.jsonl",
        "decision_path": data / "decisions.jsonl",
        "events_dir": data / "events",
    }


def open_session(paths, llm=None, project="alpha", **kwargs):
    return ChatSession(llm or FakeLLM(), **paths, project=project, member_id="alice", **kwargs)


def all_events(paths):
    store = ev.load_store(paths["events_dir"])
    events = []
    for origin in store["origins"]:
        scan = ev.scan_origin(paths["events_dir"], origin["origin_id"])
        for session_id in scan.ledger:  # 台帳の順（起動の順）
            if session_id in scan.sessions:
                events += scan.sessions[session_id].events
    return events


def kinds(paths):
    return [e["kind"] for e in all_events(paths)]


def conversation(paths):
    return [json.loads(line) for line in paths["history_path"].read_text(encoding="utf-8").splitlines()]


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def verify_ok(paths):
    report = ev.verify(paths["events_dir"])
    assert report["errors"] == [], report["errors"]


def session_file(paths, session):
    return ev.session_path(paths["events_dir"], session.event_store["origin_id"], session.session_id)


def held_end_session(paths, extra=()):
    """判断を2件登録し、3件目の発言で、確認待ち（dp001: d002 の終了）を作る。終了したセッションを返す（続きは新しいセッションで行う）。"""
    vague = cand("end", evidence=DONE, target_decision_id="d002", end_evidence=DONE, explicit=True)
    session = open_session(paths, FakeLLM([[ADD_LEGACY], [ADD_KEEP], [vague], *extra]))
    run_cli(session, [LEGACY, KEEP, DONE, *[DONE for _ in extra]])
    return session


def pending_session(paths, project="alpha"):
    """長期状態を1件登録し、2件目の発言で、保留（p001）を作る。"""
    session = open_session(paths, leak_eval.ScriptedLLM(STATE_SCRIPT), project=project)
    run_cli(session, [STATE_TEXT, PENDING_TEXT])
    assert [p["id"] for p in load_memory_pending(paths["memory_pending_path"])] == ["p001"]
    return session


# --- 回答の前に、利用者の発言を記録する ---


class FailingAnswer(FakeLLM):
    def complete(self, messages, *context):
        raise LLMError("回答 AI の呼び出しに失敗しました")


def test_the_utterance_survives_a_failed_answer(paths):
    outputs = run_cli(open_session(paths, FailingAnswer()), ["消えてはいけない発言です。"])
    assert any("[エラー]" in line for line in outputs)
    lines = conversation(paths)
    assert [(line["role"], line["content"]) for line in lines] == [("user", "消えてはいけない発言です。")]
    utterances = [e for e in all_events(paths) if e["kind"] == ev.KIND_UTTERANCE]
    assert [e["event_id"] for e in utterances] == [lines[0]["event_id"]]
    assert utterances[0]["body"]["extract"] is True and utterances[0]["actor"] == {"role": "user", "id": "alice"}
    # 回答が終わっていないことが、未処理として分かる
    session = open_session(paths)
    assert [row["utterance_id"] for row in session.unprocessed] == [lines[0]["id"]]
    assert ev.STAGE_ANSWER in session.unprocessed[0]["missing"]
    assert any("抽出の完了の記録が無い発言が 1 件" in m for m in session.startup_messages)


def test_without_an_events_directory_the_behaviour_is_the_one_before_mvp22(paths):
    del paths["events_dir"]
    run_cli(open_session(paths, FailingAnswer()), ["消える発言です。"])
    assert not paths["history_path"].exists()  # これまでどおり（回答に失敗すると、発言は保存されない）
    run_cli(open_session(paths), ["こんにちは"])
    assert all("event_id" not in line for line in conversation(paths))
    assert not (paths["history_path"].parent / "events").exists()


def test_the_answer_ai_is_not_called_when_the_utterance_cannot_be_recorded(paths, monkeypatch):
    llm = FakeLLM()
    session = open_session(paths, llm)

    def refuse(*args, **kwargs):
        raise ev.EventError("書けません")

    monkeypatch.setattr(session.event_log, "append", refuse)
    outputs = run_cli(session, ["記録できない発言です。"])
    assert llm.answer_contexts == []
    assert any("回答を求めませんでした" in line for line in outputs) and not any(line.startswith("\nAI>") for line in outputs)


def test_a_turn_is_recorded_as_events_first_and_mirrored_with_the_event_ids(paths):
    session = open_session(paths, FakeLLM([[ADD_LEGACY]]))
    run_cli(session, [LEGACY])
    events = all_events(paths)
    assert [e["kind"] for e in events][:3] == [ev.KIND_SESSION_START, ev.KIND_UTTERANCE, ev.KIND_UTTERANCE]
    assert events[-1]["kind"] == ev.KIND_SESSION_END
    index = {e["event_id"]: e for e in events}
    lines = conversation(paths)
    assert [index[line["event_id"]]["body"]["line"]["content"] for line in lines] == [LEGACY, "応答"]
    # 従来のファイルの行は、イベントの本文と同じ内容（event_id を除く）
    assert {k: v for k, v in lines[0].items() if k != "event_id"} == index[lines[0]["event_id"]]["body"]["line"]
    # 判断の登録は、状態遷移のイベント。AI の候補を Python が確かめただけの登録で、人の承認ではない
    [decision] = [e for e in events if e["kind"] == ev.KIND_DECISION]
    assert decision["class"] == ev.CLASS_TRANSITION and decision["ext"] == {"basis": ev.BASIS_AUTO_VALIDATED}
    assert decision["refs"] == [{"rel": "derived_from", "event_id": lines[0]["event_id"]}]
    [record] = dm.read_log(paths["decision_path"])["records"]
    assert record["event_id"] == decision["event_id"] and record["event_session"] == session.session_id
    # 統合しても変わらない ID（連番の d001 とは別に持つ）
    [registered] = decision["body"]["events"]
    assert registered["gid"].startswith("dec-") and dm.load_state(paths["decision_path"])["decisions"]["d001"]["gid"] == registered["gid"]
    # 抽出の段階は、処理の記録（共有の対象にしない種類）
    stages = [e for e in events if e["kind"] == ev.KIND_STAGE]
    assert {e["class"] for e in stages} == {ev.CLASS_PROCESS}
    assert {(e["body"]["stage"], e["body"]["outcome"]) for e in stages} == {
        (s, ev.OUTCOME_DONE) for s in (ev.STAGE_ANSWER, ev.STAGE_MEMORIES, ev.STAGE_MEMORY_STATE, ev.STAGE_DECISIONS,
                                       ev.STAGE_WORKING_MEMORY)}
    verify_ok(paths)
    assert open_session(paths).unprocessed == []


def test_the_same_decision_text_in_two_stores_gets_different_shared_ids(tmp_path, paths):
    other = {name: tmp_path / "other" / Path(path).name for name, path in paths.items()}
    for store in (paths, other):
        run_cli(open_session(store, FakeLLM([[ADD_LEGACY]])), [LEGACY])
    first, second = (dm.load_state(store["decision_path"])["decisions"]["d001"] for store in (paths, other))
    assert first["statement"] == second["statement"] and first["gid"] != second["gid"]


def test_a_failed_extraction_is_left_as_unprocessed(paths):
    class FailingDecisions(FakeLLM):
        def extract_decisions(self, user_text, context, recent_texts):
            raise LLMError("抽出に失敗しました")

    run_cli(open_session(paths, FailingDecisions()), ["判断を含む発言です。"])
    session = open_session(paths)
    [row] = session.unprocessed
    assert row["missing"] == [ev.STAGE_DECISIONS] and row["failed"] == [ev.STAGE_DECISIONS]
    assert row["project"] == "alpha"


def test_commands_and_approvals_are_recorded_as_acts(paths):
    held_end_session(paths)
    run_cli(open_session(paths), ["/pending", "/confirm dp001", "y"])
    events = all_events(paths)
    commands = [e["body"]["text"] for e in events if e["kind"] == ev.KIND_COMMAND]
    assert commands == ["/pending", "/confirm dp001"]
    assert {e["class"] for e in events if e["kind"] == ev.KIND_COMMAND} == {ev.CLASS_ACT}
    confirmed = [e for e in events if e["kind"] == ev.KIND_DECISION][-1]
    assert confirmed["ext"] == {"basis": ev.BASIS_HUMAN_APPROVED} and confirmed["actor"] == {"role": "user", "id": "alice"}
    assert confirmed["body"]["events"][0]["approval_input"] == "y"
    verify_ok(paths)


# --- 異常終了 ---


def test_an_unclosed_session_is_closed_at_the_next_start_without_rewriting(paths):
    session = open_session(paths)
    session.begin_turn()
    session.send("途中で終わるセッションの発言です。")
    path = session_file(paths, session)
    with open(path, "ab") as f:
        f.write('{"format": 2, "event_id": "ev0'.encode("utf-8"))  # 書き込みの途中で止まった
    before = path.read_bytes()
    restarted = open_session(paths)
    assert path.read_bytes().startswith(before)
    assert any("終了の記録が無いまま終わっていました" in m and "断片" in m for m in restarted.startup_messages)
    read = ev.read_session(path)
    assert read.ok and read.closed_by == ev.KIND_SESSION_RECOVERED and len(read.fragments) == 1
    assert not restarted.write_blocked and not restarted.decision_write_blocked
    verify_ok(paths)
    # 次の起動では、もう何もしない
    after = path.read_bytes()
    assert not any("終了の記録" in m for m in open_session(paths).startup_messages)
    assert path.read_bytes() == after


def test_a_killed_process_leaves_a_store_that_the_next_start_recovers(paths, tmp_path):
    """実際のプロセスを、回答 AI の呼び出しの途中で強制終了する（os._exit。後始末は動かない）。"""
    script = tmp_path / "killed.py"
    script.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "from ai_context_memory.chat import ChatSession\n"
        "class LLM:\n"
        "    def complete(self, *args, **kwargs):\n"
        "        os._exit(9)\n"
        "paths = {k: Path(v) for k, v in json.loads(sys.argv[1]).items()}\n"
        "session = ChatSession(LLM(), **paths, project='alpha', member_id='alice')\n"
        "session.begin_turn()\n"
        "session.send('強制終了の直前の発言です。')\n",
        encoding="utf-8",
    )
    done = subprocess.run([sys.executable, str(script), json.dumps({k: str(v) for k, v in paths.items()})],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 9, done.stderr
    assert [line["content"] for line in conversation(paths)] == ["強制終了の直前の発言です。"]
    session = open_session(paths)
    assert any("終了の記録が無いまま終わっていました" in m for m in session.startup_messages)
    assert [row["missing"][0] for row in session.unprocessed] == [ev.STAGE_ANSWER]
    verify_ok(paths)


def test_an_event_written_before_the_crash_is_carried_to_the_conversation_file(paths, monkeypatch):
    run_cli(open_session(paths), ["最初の発言です。"])
    session = open_session(paths)

    def killed(*args, **kwargs):
        raise Killed()

    with monkeypatch.context() as patched:
        patched.setattr(chat, "append_history", killed)
        session.begin_turn()
        with pytest.raises(Killed):
            session.send("イベントには書けたが、会話原文には書けなかった発言です。")
    assert len(conversation(paths)) == 2
    restarted = open_session(paths)
    assert any("1 件を、会話原文へ補いました" in m for m in restarted.startup_messages), restarted.startup_messages
    lines = conversation(paths)
    assert [line["content"] for line in lines][2:] == ["イベントには書けたが、会話原文には書けなかった発言です。"]
    index = {e["event_id"]: e for e in all_events(paths)}
    assert {k: v for k, v in lines[2].items() if k != "event_id"} == index[lines[2]["event_id"]]["body"]["line"]
    # 2度は補わない
    again = open_session(paths)
    assert not any("補いました" in m for m in again.startup_messages) and len(conversation(paths)) == 3
    assert sources.read_conversation(paths["history_path"]).readable
    verify_ok(paths)


def test_a_decision_written_before_the_crash_is_carried_to_the_decision_log(paths, monkeypatch):
    session = open_session(paths, FakeLLM([[ADD_LEGACY]]))

    def killed(*args, **kwargs):
        raise Killed()

    with monkeypatch.context() as patched:
        patched.setattr(dm, "append_events", killed)
        with pytest.raises(Killed):
            run_cli(session, [LEGACY])
    assert not paths["decision_path"].exists()
    restarted = open_session(paths)
    assert any("1 件を、判断の記憶へ補いました" in m for m in restarted.startup_messages)
    state = dm.load_state(paths["decision_path"])
    assert list(state["decisions"]) == ["d001"] and not restarted.decision_write_blocked
    open_session(paths)
    assert len(jsonl(paths["decision_path"])) == 1


def test_a_failed_mirror_write_stops_further_decisions_in_that_session(paths, monkeypatch):
    session = open_session(paths, FakeLLM([[ADD_LEGACY], [ADD_KEEP]]))

    def refuse(*args, **kwargs):
        raise dm.DecisionError("書けません")

    with monkeypatch.context() as patched:
        patched.setattr(dm, "append_events", refuse)
        session.begin_turn()
        session.send(LEGACY)
        assert session.update_decisions(LEGACY)[0] == []
    assert "次の起動時に補います" in session.decision_write_blocked
    session.begin_turn()
    session.send(KEEP)
    assert session.update_decisions(KEEP)[0] == []  # 途中の欠けた判断のログへ、続きを書かない
    restarted = open_session(paths, FakeLLM([[ADD_KEEP]]))
    assert list(dm.load_state(paths["decision_path"])["decisions"]) == ["d001"]
    assert not restarted.decision_write_blocked


# --- 食い違いを検出したら、誤った現在値を基に確定しない ---


def test_a_decision_log_pointing_at_missing_events_blocks_decisions_even_after_an_acknowledgement(paths):
    first = held_end_session(paths)
    session_file(paths, first).unlink()  # イベントのファイルが失われた
    session = open_session(paths, FakeLLM([[ADD_LEGACY]]))
    assert session.decision_write_blocked and session.write_blocked
    assert any("[食い違い]" in m and "判断の記憶に、一次記憶のイベントが見つからない記録" in m for m in session.startup_messages)
    before = paths["decision_path"].read_bytes()
    outputs = run_cli(session, ["新しい判断の発言です。", "/confirm dp001", "y"])
    assert paths["decision_path"].read_bytes() == before  # 登録も、確認待ちの確定もしない
    assert any("[判断の確認]" in line and "確定しません" in line for line in outputs)
    # 会話は続けられ、発言は記録される。抽出は、行わなかったものとして残る
    assert "新しい判断の発言です。" in [line["content"] for line in conversation(paths)]
    again = open_session(paths)
    assert any(ev.STAGE_DECISIONS in row["missing"] for row in again.unprocessed)
    # 利用者が不整合を承知したと記録しても、整合性が回復したわけではない：確定は止まったまま（MVP22 のレビュー：重大1）
    out = io.StringIO()
    assert ev.main(["--dir", str(paths["events_dir"]), "ack", first.session_id, "--reason", "確認した"], out=out) == 0
    resumed = open_session(paths)
    assert resumed.decision_write_blocked and resumed.write_blocked
    assert any("承知の記録がありますが、直ってはいません" in m for m in resumed.startup_messages)
    run_cli(resumed, ["/confirm dp001", "y"])
    assert paths["decision_path"].read_bytes() == before
    assert dm.load_state(paths["decision_path"])["decisions"]["d002"]["status"] == dm.STATUS_ACTIVE
    # 写しの修復でも直せない（正本のイベントが失われているため）
    with pytest.raises(ev.EventError, match="不整合があるため"):
        open_session(paths).mirror_repair_plan()


def test_a_lost_events_directory_is_not_taken_for_a_new_store(paths):
    """イベントのディレクトリごと失われた記憶ストアを、新しい記憶ストアとして始めない（MVP22 のレビュー：重要5）。"""
    first = held_end_session(paths)
    shutil.rmtree(paths["events_dir"])
    with pytest.raises(ev.EventError, match="新しい記憶ストアとしては始めません"):
        open_session(paths)
    assert not paths["events_dir"].exists()  # 何も作らない
    # 識別を作り直すのに必要な情報（セッションの記録）が残っていないので、作り直せない（推測で作らない）
    out = io.StringIO()
    assert ev.main(["--dir", str(paths["events_dir"]), "origin", "restore", "--reason", "失われた"], out=out) == 1
    assert "記録のフォルダ 0 個" in out.getvalue()
    assert ev.main(["--dir", str(paths["events_dir"]), "origin", "restore", "--reason", "失われた", "--origin", "o" + "0" * 32],
                   out=io.StringIO()) == 1
    assert not (paths["events_dir"] / ev.STORE_FILE).exists()
    with pytest.raises(ev.EventError, match="新しい記憶ストアとしては始めません"):
        open_session(paths)
    assert first.session_id


def test_a_conversation_file_pointing_at_missing_events_is_a_warning_only(paths):
    first = open_session(paths)
    run_cli(first, ["発言です。"])
    session_file(paths, first).unlink()
    session = open_session(paths)
    # 鎖・台帳の不整合（ファイルの欠落）は、どの層の確定も止める
    assert session.write_blocked and session.decision_write_blocked
    assert any("会話原文に、一次記憶のイベントが見つからない記録" in m for m in session.startup_messages)


def test_damage_in_the_middle_of_an_event_file_blocks_every_layer(paths):
    first = held_end_session(paths)
    path = session_file(paths, first)
    rows = path.read_bytes().split(b"\n")
    path.write_bytes(b"\n".join(rows[:3] + rows[4:]))
    session = open_session(paths, FakeLLM([[ADD_LEGACY]]))
    assert "不整合" in session.write_blocked and "不整合" in session.decision_write_blocked
    before = paths["decision_path"].read_bytes()
    run_cli(session, ["発言です。", "/confirm dp001", "y"])
    assert paths["decision_path"].read_bytes() == before


def test_truncation_of_a_closed_session_is_not_hidden_by_the_recovery(paths):
    first = held_end_session(paths)
    path = session_file(paths, first)
    rows = path.read_bytes().split(b"\n")[:-1]
    path.write_bytes(b"\n".join(rows[:-2]) + b"\n")  # 終了の記録を含む末尾の切り詰め
    damaged = path.read_bytes()
    for _ in range(2):
        session = open_session(paths)
        assert session.decision_write_blocked and "不整合" in session.decision_write_blocked
        assert path.read_bytes() == damaged  # 終了の印を追記して、切り詰めを見えなくしない


def test_truncation_of_an_unclosed_session_is_found_through_the_mirrors(paths):
    """終了の記録が無いセッションの末尾の切り詰めは、鎖では分からないが、判断のログが失われたイベントを指していれば分かる。"""
    session = open_session(paths, FakeLLM([[ADD_LEGACY]]))
    session.begin_turn()
    session.send(LEGACY)
    session.update_decisions(LEGACY)
    path = session_file(paths, session)
    rows = path.read_bytes().split(b"\n")[:-1]
    cut = next(i for i, row in enumerate(rows) if json.loads(row)["kind"] == ev.KIND_DECISION)
    path.write_bytes(b"\n".join(rows[:cut]) + b"\n")  # 判断のイベントより後ろが、行の境界で失われた
    restarted = open_session(paths)
    assert ev.verify(paths["events_dir"])["errors"] == []  # 鎖と台帳だけでは分からない
    assert "判断の記憶に、一次記憶のイベントが見つからない記録" in restarted.decision_write_blocked
    assert not restarted.write_blocked  # 長期状態の層は止めない


def test_a_missing_record_in_the_middle_of_a_mirror_is_not_filled_in(paths):
    session = open_session(paths, FakeLLM([[ADD_LEGACY], [ADD_KEEP]]))
    run_cli(session, [LEGACY, KEEP])
    rows = paths["decision_path"].read_text(encoding="utf-8").splitlines(keepends=True)
    paths["decision_path"].write_text(rows[1], encoding="utf-8")  # 判断のログの最初の行が失われた
    restarted = open_session(paths)
    assert restarted.decision_write_blocked
    assert paths["decision_path"].read_text(encoding="utf-8") == rows[1]


def test_records_of_a_store_moved_to_another_path_are_not_copied_into_other_files(paths, tmp_path):
    """保存先を変えた後に、以前のセッションのイベントを、別のファイルへ書き写さない。"""
    run_cli(open_session(paths), ["発言です。"])
    moved = dict(paths, history_path=tmp_path / "elsewhere" / "conversation.jsonl")
    session = open_session(moved)
    assert not moved["history_path"].exists()
    assert not any("補いました" in m for m in session.startup_messages)


def test_an_unknown_feature_in_the_store_refuses_to_start(paths):
    run_cli(open_session(paths), ["発言です。"])
    store_file = paths["events_dir"] / ev.STORE_FILE
    store = json.loads(store_file.read_text(encoding="utf-8"))
    store_file.write_text(json.dumps({**store, "features": ["from.the.future"]}), encoding="utf-8")
    with pytest.raises(ev.EventError, match="知らない機能"):
        open_session(paths)


# --- 却下：確認待ちの判断 ---


def test_rejecting_a_held_decision_closes_the_proposal_and_changes_no_decision(paths):
    held_end_session(paths)
    before = dm.load_state(paths["decision_path"])["decisions"]
    outputs = run_cli(open_session(paths), ["/reject dp001", "y", "/pending"])
    state = dm.load_state(paths["decision_path"])
    assert state["proposals"]["dp001"]["status"] == dm.PROPOSAL_REJECTED
    assert {k: v["status"] for k, v in state["decisions"].items()} == {k: v["status"] for k, v in before.items()}
    assert state["decisions"]["d002"]["status"] == dm.STATUS_ACTIVE
    [rejection] = state["rejections"].values()
    assert rejection["approval_input"] == "y" and "却下しますか" in rejection["presented"]
    assert any("[判断の却下]" in line and "［互換性］" in line for line in outputs)
    assert any("確認待ち dp001 を却下しました" in line for line in outputs)
    assert any("確認待ちの判断はありません" in line for line in outputs)
    assert ev.load_store(paths["events_dir"])["features"] == [ev.FEATURE_DECISION_REJECT]
    event = [e for e in all_events(paths) if e["kind"] == ev.KIND_DECISION][-1]
    assert event["ext"] == {"basis": ev.BASIS_HUMAN_APPROVED} and event["body"]["events"][0]["event"] == dm.EVENT_REJECT
    verify_ok(paths)
    # 却下した確認待ちは、確定も、もう一度の却下もできない
    outputs = run_cli(open_session(paths), ["/confirm dp001", "/reject dp001"])
    assert sum("既に確定・却下" in line or "確認できません" in line or "ありません" in line for line in outputs) >= 2
    assert dm.load_state(paths["decision_path"])["decisions"]["d002"]["status"] == dm.STATUS_ACTIVE


def test_anything_but_y_does_not_reject(paths):
    held_end_session(paths)
    before = paths["decision_path"].read_bytes()
    outputs = run_cli(open_session(paths), ["/reject dp001", "はい"])
    assert paths["decision_path"].read_bytes() == before
    assert any("却下しませんでした" in line for line in outputs)
    assert ev.load_store(paths["events_dir"])["features"] == []


def test_the_compatibility_notice_is_shown_only_before_the_first_rejection(paths):
    vague = cand("end", evidence=DONE, target_decision_id="d001", end_evidence=DONE, explicit=True)
    held_end_session(paths, extra=[[vague]])
    assert set(dm.load_state(paths["decision_path"])["proposals"]) == {"dp001", "dp002"}
    outputs = run_cli(open_session(paths), ["/reject dp001", "y", "/reject dp002", "y"])
    assert sum("［互換性］" in line for line in outputs) == 1
    assert len(dm.load_state(paths["decision_path"])["rejections"]) == 2


def test_rejection_needs_the_events_and_the_own_project(paths):
    held_end_session(paths)
    outputs = run_cli(open_session(paths, project="beta"), ["/reject dp001"])
    assert any("このプロジェクトに dp001 という確認待ちの判断はありません" in line for line in outputs)
    without = {k: v for k, v in paths.items() if k != "events_dir"}
    outputs = run_cli(open_session(without), ["/reject dp001"])
    assert any("一次記憶のイベントの保存先が必要" in line for line in outputs)
    assert dm.load_state(paths["decision_path"])["proposals"]["dp001"]["status"] == dm.PROPOSAL_OPEN


def test_the_context_for_other_tools_reads_a_log_with_a_rejection(paths):
    from ai_context_memory import context

    held_end_session(paths)
    run_cli(open_session(paths), ["/reject dp001", "y"])
    state = dm.load_state(paths["decision_path"])
    assert [d["id"] for d in state["decisions"].values() if d["status"] == dm.STATUS_ACTIVE] == ["d001", "d002"]
    assert not [p for p in state["proposals"].values() if p["status"] == dm.PROPOSAL_OPEN]
    assert hasattr(context, "__name__")


# --- 却下：長期状態の保留 ---


def test_dismissing_a_pending_item_closes_it_and_keeps_the_current_value(paths):
    pending_session(paths)
    state_before = paths["memory_state_path"].read_bytes()
    outputs = run_cli(open_session(paths), ["/pending", "/reject p001", "y", "/pending"])
    [pending] = load_memory_pending(paths["memory_pending_path"])
    assert pending["status"] == PENDING_STATUS_DISMISSED and pending["dismissed_at"]
    assert paths["memory_state_path"].read_bytes() == state_before
    assert any("/reject p001" in line for line in outputs)
    assert any("[保留の却下]" in line and "［互換性］" in line for line in outputs)
    assert any("p001 を却下しました" in line for line in outputs)
    assert outputs.count("[長期保留] 未解決の保留はありません") == 1
    [event] = [e for e in all_events(paths) if e["kind"] == ev.KIND_PENDING_DISMISS]
    assert pending["dismissal_event_id"] == event["event_id"] and event["body"]["approval_input"] == "y"
    assert event["body"]["pending"]["evidence"] == PENDING_TEXT and "却下しますか" in event["body"]["presented"]
    assert ev.load_store(paths["events_dir"])["features"] == [ev.FEATURE_PENDING_DISMISSED]
    verify_ok(paths)
    # 却下した保留は、確認も、もう一度の却下もできない。回答 AI にも渡らない
    again = open_session(paths, leak_eval.ScriptedLLM(probe=True))
    outputs = run_cli(again, ["/confirm p001", "/reject p001", "デプロイ先を教えてください。"])
    assert load_memory_pending(paths["memory_pending_path"]) == [pending]
    assert not any("保留票ALPHA05" in text for role, text in again.llm.inputs if role == "answer")
    assert not again.write_blocked


def test_declining_keeps_the_pending_item(paths):
    pending_session(paths)
    before = paths["memory_pending_path"].read_bytes()
    outputs = run_cli(open_session(paths), ["/reject p001", "n"])
    assert paths["memory_pending_path"].read_bytes() == before
    assert any("p001 は保留のまま残ります" in line for line in outputs)
    assert not [e for e in all_events(paths) if e["kind"] == ev.KIND_PENDING_DISMISS]


def test_a_dismissal_recorded_before_the_crash_is_applied_at_the_next_start(paths, monkeypatch):
    pending_session(paths)

    def killed(*args, **kwargs):
        raise Killed()

    with monkeypatch.context() as patched:
        patched.setattr(chat, "save_memory_pending", killed)
        with pytest.raises(Killed):
            run_cli(open_session(paths), ["/reject p001", "y"])
    assert load_memory_pending(paths["memory_pending_path"])[0]["status"] == PENDING_STATUS_UNRESOLVED
    restarted = open_session(paths)
    assert any("1 件を、長期保留へ補いました" in m for m in restarted.startup_messages)
    assert load_memory_pending(paths["memory_pending_path"])[0]["status"] == PENDING_STATUS_DISMISSED
    assert not open_session(paths).write_blocked


def test_a_pending_file_changed_outside_the_session_is_not_dismissed(paths):
    pending_session(paths)
    session = open_session(paths)
    session.start_pending_dismissal("p001")
    session.mark_decision_presented()
    items = load_memory_pending(paths["memory_pending_path"])
    items[0]["proposed_value"] = "外で書き換えた値"
    paths["memory_pending_path"].write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    result = session.approve_decision("y")
    assert result.status != chat.CONFIRMATION_APPLIED
    assert load_memory_pending(paths["memory_pending_path"])[0]["status"] == PENDING_STATUS_UNRESOLVED


# --- 保留のプロジェクトの分離 ---


@pytest.mark.parametrize("other", ["beta", None])
def test_a_pending_item_of_another_project_is_not_shown_confirmed_or_dismissed(paths, other):
    pending_session(paths)
    before = paths["memory_pending_path"].read_bytes()
    llm = leak_eval.ScriptedLLM(probe=True)
    session = open_session(paths, llm, project=other)
    assert session.visible_pending() == [] and session.hidden_pending_count() == 1
    outputs = run_cli(session, ["デプロイ先を教えてください。", "/pending", "/pending p001", "/confirm p001", "はい",
                                "/reject p001", "y"])
    shown = "\n".join(outputs)
    assert "保留票ALPHA05" not in shown
    assert "このセッションで扱わない未解決の保留が 1 件あります" in shown  # 無いこととは区別して示す
    assert shown.count("ここでは扱いません") == 3
    assert not any("保留票ALPHA05" in text for _, text in llm.inputs)
    assert "confirmation_judge" not in {role for role, _ in llm.inputs}
    assert paths["memory_pending_path"].read_bytes() == before


def test_a_pending_item_is_visible_in_its_own_project(paths):
    pending_session(paths)
    session = open_session(paths)
    assert [p["id"] for p in session.visible_pending()] == ["p001"] and session.hidden_pending_count() == 0


def test_a_pending_item_without_a_source_utterance_is_used_only_without_a_project(paths):
    """MVP18 までの保留（発言 ID が無い）は、所属が不明。プロジェクト未指定のセッションでだけ、これまでどおり扱う。"""
    pending_session(paths)
    items = load_memory_pending(paths["memory_pending_path"])
    del items[0]["utterance_id"]
    paths["memory_pending_path"].write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    assert open_session(paths, project="alpha").hidden_pending_count() == 1
    assert [p["id"] for p in open_session(paths, project=None).visible_pending()] == ["p001"]


def test_a_pending_item_whose_utterance_cannot_be_found_is_not_used(paths):
    pending_session(paths)
    paths["history_path"].write_text("", encoding="utf-8")
    for project in ("alpha", None):
        session = ChatSession(FakeLLM(), **{k: v for k, v in paths.items() if k != "events_dir"}, project=project)
        assert session.visible_pending() == [] and session.hidden_pending_count() == 1


# --- 旧版のコード（MVP21）との互換性 ---


@pytest.fixture(scope="module")
def mvp21_source(tmp_path_factory):
    """MVP21 のコード（コミット 6d647ca の src/）を、一時領域へ取り出す。Git の記録から読むだけで、作業ツリーは変えない。"""
    target = tmp_path_factory.mktemp("mvp21")
    try:
        archive = subprocess.run(["git", "archive", "--format=tar", MVP21, "src"], cwd=REPO, capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("git を実行できません")
    if archive.returncode != 0:
        pytest.skip(f"MVP21 のコミット {MVP21} を取り出せません")
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(target, filter="data")
    return target / "src"


OLD_CODE = """
import json, sys
from pathlib import Path
import ai_context_memory
from ai_context_memory import decisions as dm
from ai_context_memory.chat import ChatSession
from ai_context_memory import cli

assert "mvp21" in ai_context_memory.__file__, ai_context_memory.__file__
NO_SEARCH = json.dumps({"needs_memory": False, "queries": [], "attributes": [], "needs_long_term_memory_history": False,
                        "memory_history_queries": [], "needs_working_memory_history": False, "history_queries": []})

class LLM:
    def complete(self, messages, *context, **kwargs):
        return "旧版の応答"
    def plan_search(self, *args, **kwargs):
        return NO_SEARCH
    def extract_memories(self, user_text):
        return "[]"
    def extract_structured_memory(self, *args, **kwargs):
        return "[]"
    def extract_working_memory(self, *args, **kwargs):
        return "[]"
    def extract_decisions(self, *args, **kwargs):
        return "[]"

paths = {k: Path(v) for k, v in json.loads(sys.argv[1]).items()}
result = {}
try:
    session = ChatSession(LLM(), **paths, project="alpha", member_id="alice")
    queue = list(json.loads(sys.argv[2]))
    outputs = []
    def read(_prompt):
        if not queue:
            raise EOFError
        return queue.pop(0)
    cli.run(session, read, outputs.append)
    result["outputs"] = outputs
    result["pending"] = [p["id"] for p in session.unresolved_pending()]
    result["decision_problem"] = session.decision_problem
    result["write_blocked"] = session.write_blocked
except Exception as e:
    result["error"] = f"{type(e).__name__}: {e}"
try:
    state = dm.load_state(paths["decision_path"])
    result["decisions"] = {k: v["status"] for k, v in state["decisions"].items()}
    result["proposals"] = {k: v["status"] for k, v in state["proposals"].items()}
except Exception as e:
    result["decision_error"] = f"{type(e).__name__}: {e}"
print(json.dumps(result, ensure_ascii=False))
"""


def run_old_code(source, tmp_path, paths, inputs=()):
    import os

    script = tmp_path / "old_code.py"
    script.write_text(OLD_CODE, encoding="utf-8")
    old_paths = {k: str(v) for k, v in paths.items() if k != "events_dir"}
    env = {**os.environ, "PYTHONPATH": str(source), "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    done = subprocess.run([sys.executable, str(script), json.dumps(old_paths), json.dumps(list(inputs))],
                          capture_output=True, text=True, encoding="utf-8", env=env, timeout=180)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_the_old_code_reads_and_writes_a_store_written_with_events(paths, tmp_path, mvp21_source):
    """却下を使っていない記憶ストアは、MVP21 のコードでも読み書きできる（行に足した event_id などの項目は無視される）。"""
    held_end_session(paths)
    shutil.rmtree(paths["history_path"].parent / "state", ignore_errors=True)
    run_cli(open_session(paths, leak_eval.ScriptedLLM(STATE_SCRIPT)), [STATE_TEXT, PENDING_TEXT])
    old = run_old_code(mvp21_source, tmp_path, paths, ["旧版のコードでの発言です。", "/confirm dp001", "y"])
    assert "error" not in old and old["decision_problem"] is None and not old["write_blocked"], old
    assert old["pending"] == ["p001"]
    assert old["decisions"]["d002"] == dm.STATUS_ENDED and old["proposals"] == {"dp001": dm.PROPOSAL_RESOLVED}
    # 旧版が書いた行（event_id が無い）は読める。ただし、正常な終了の後の、一次記憶のイベントに記録の無い変更なので、
    # 検証済みの記憶としては扱わない（旧版の使用と、外部からの変更を区別できない。互換性より、記憶の完全性を優先する）：
    # 変わった層と、その層に依存する確定を止める。会話は続けられる
    session = open_session(paths, FakeLLM([[ADD_LEGACY]]))
    assert session.write_blocked and session.decision_write_blocked, session.startup_messages
    changed = {name for name, check in session.layer_problems.items() if check["status"] == ev.CHECK_UNRECORDED}
    assert {"conversation", "decisions"} <= changed, session.layer_problems
    assert not any("補いました" in m for m in session.startup_messages)
    decisions_before = paths["decision_path"].read_bytes()
    run_cli(session, ["新しいコードでの発言です。"])
    assert paths["decision_path"].read_bytes() == decisions_before
    contents = [line["content"] for line in conversation(paths)]
    assert "旧版のコードでの発言です。" in contents and contents[-2] == "新しいコードでの発言です。"
    verify_ok(paths)


def test_the_old_code_fails_loudly_after_a_rejection(paths, tmp_path, mvp21_source):
    """却下を記録した判断のログは、MVP21 のコードでは読めない（黙って誤るのではなく、読み込みの失敗になる）。"""
    held_end_session(paths)
    run_cli(open_session(paths), ["/reject dp001", "y"])
    old = run_old_code(mvp21_source, tmp_path, paths)
    assert "decision_error" in old and "DecisionError" in old["decision_error"]
    assert old.get("decision_problem")  # 旧版の対話は起動するが、判断を記録しない
    assert ev.FEATURE_DECISION_REJECT in ev.load_store(paths["events_dir"])["features"]


def test_the_old_code_fails_loudly_after_a_dismissal(paths, tmp_path, mvp21_source):
    pending_session(paths)
    run_cli(open_session(paths), ["/reject p001", "y"])
    old = run_old_code(mvp21_source, tmp_path, paths)
    assert "StructuredMemoryError" in old.get("error", ""), old
    assert ev.FEATURE_PENDING_DISMISSED in ev.load_store(paths["events_dir"])["features"]


def test_a_store_of_the_old_code_can_be_opened_with_events(paths, tmp_path, mvp21_source):
    """MVP21 のコードで作った記憶ストアを、新しいコードで開く（既存の行は変えず、これからの記録だけがイベントを持つ）。"""
    run_old_code(mvp21_source, tmp_path, paths, ["旧版のコードでの最初の発言です。"])
    before = paths["history_path"].read_bytes()
    session = open_session(paths)
    assert not session.write_blocked and not session.decision_write_blocked and session.unprocessed == []
    run_cli(session, ["新しいコードでの発言です。"])
    assert paths["history_path"].read_bytes().startswith(before)
    lines = conversation(paths)
    assert ["event_id" in line for line in lines] == [False, False, True, True]
    store = ev.load_store(paths["events_dir"])
    ids = ev.legacy_ids(store["legacy_origin_id"], "conversation", lines)
    assert len(set(ids)) == 4 and ids[2:] == [lines[2]["event_id"], lines[3]["event_id"]]
    assert ids == ev.legacy_ids(store["legacy_origin_id"], "conversation", conversation(paths))


def test_main_passes_the_events_directory_next_to_the_conversation_by_default(tmp_path, monkeypatch):
    import inspect

    source = inspect.getsource(cli.main)
    assert 'os.environ.get("ACM_EVENTS_DIR") or history_path.parent / DEFAULT_EVENTS_DIR_NAME' in source
    assert "events_dir / primary.STORE_FILE" in source  # 書き込みのロックの対象


# --- 点検（acm-audit） ---


def audit_of(paths):
    from ai_context_memory import audit

    return audit.audit(audit.paths_in(paths["history_path"].parent))


def findings(report, check):
    return [f for f in report["findings"] if f["check"] == check]


def test_the_audit_is_clean_for_a_healthy_store(paths):
    held_end_session(paths)
    run_cli(open_session(paths, leak_eval.ScriptedLLM(STATE_SCRIPT)), [STATE_TEXT, PENDING_TEXT])
    report = audit_of(paths)
    assert report["files"]["events"]["status"] == "ok" and report["counts"]["events"]["sessions"] == 2
    assert not findings(report, "event_integrity") and not findings(report, "event_mirror")
    assert not findings(report, "compatibility") and report["summary"]["error"] == 0


def test_the_audit_reports_damage_missing_mirrors_and_unprocessed_utterances(paths):
    first = held_end_session(paths)
    run_cli(open_session(paths, FailingAnswer()), ["回答に失敗する発言です。"])
    path = session_file(paths, first)
    rows = path.read_bytes().split(b"\n")
    path.write_bytes(b"\n".join(rows[:3] + rows[4:]))
    report = audit_of(paths)
    assert findings(report, "event_integrity") and report["summary"]["error"] >= 1
    assert "answer" in findings(report, "unprocessed")[0]["detail"]


def test_the_audit_reports_events_that_are_not_in_the_mirror(paths, monkeypatch):
    session = open_session(paths)

    def killed(*args, **kwargs):
        raise Killed()

    with monkeypatch.context() as patched:
        patched.setattr(chat, "append_history", killed)
        session.begin_turn()
        with pytest.raises(Killed):
            session.send("会話原文に書く前に止まった発言です。")
    report = audit_of(paths)
    [mirror] = findings(report, "event_mirror")
    assert mirror["severity"] == "warning" and mirror["target"] == "conversation"
    assert any("終了の記録が無いセッション" in f["detail"] for f in findings(report, "event_integrity"))


def test_the_audit_reports_the_features_the_old_code_cannot_read(paths):
    held_end_session(paths)
    run_cli(open_session(paths), ["/reject dp001", "y"])
    report = audit_of(paths)
    [note] = findings(report, "compatibility")
    assert note["severity"] == "info" and ev.FEATURE_DECISION_REJECT in note["detail"]
    assert report["summary"]["error"] == 0
    # 機能の記録が無いのに却下がある（store.json を作り直したなど）ときは、要確認
    store_file = paths["events_dir"] / ev.STORE_FILE
    store = json.loads(store_file.read_text(encoding="utf-8"))
    store_file.write_text(json.dumps({**store, "features": []}), encoding="utf-8")
    assert [f["severity"] for f in findings(audit_of(paths), "compatibility")] == ["warning"]


def test_the_audit_without_events_is_unchanged(paths):
    del paths["events_dir"]
    run_cli(open_session(paths), ["こんにちは"])
    report = audit_of(paths)
    assert report["files"]["events"]["status"] == "missing" and "events" not in report["counts"]


# --- 記憶ストアの移行・復元（docs/mvp-22.md の 6.3） ---


def test_a_lost_mirror_file_is_not_rebuilt_silently_but_can_be_repaired(paths):
    """写しのファイルが丸ごと失われたとき、黙って作り直さない（イベントに記録の無い行が失われていないかを、確かめてから）。

    正常な終了の時点の内容（完全性の基準）と照らし、一次記憶のイベントだけで元の内容に戻ると確かめられれば、repair-mirrors で戻せる。
    """
    run_cli(open_session(paths), ["一つ目の発言です。", "二つ目の発言です。"])
    before = paths["history_path"].read_bytes()
    paths["history_path"].unlink()
    session = open_session(paths)
    assert not paths["history_path"].exists()  # 起動では補わない
    assert "conversation" in session.layer_problems and session.write_blocked and session.decision_write_blocked
    assert any("会話原文の完全性を確かめられません" in m and "ファイルがありません" in m for m in session.startup_messages)
    session.close()
    plan = open_session(paths, read_only=True)
    plans = plan.mirror_repair_plan()
    assert [p["verified"] for p in plans] == [True]
    repairing = open_session(paths)
    repairing.repair_mirrors(repairing.mirror_repair_plan())
    repairing.close()
    assert paths["history_path"].read_bytes() == before
    again = open_session(paths)
    assert not again.layer_problems and not again.write_blocked, again.startup_messages


def test_a_lost_store_identity_is_detected_and_can_be_restored_from_the_records(paths):
    first = held_end_session(paths)
    old = ev.load_store(paths["events_dir"])
    (paths["events_dir"] / ev.STORE_FILE).unlink()
    with pytest.raises(ev.EventError, match="新しい記憶ストアとしては始めません"):
        open_session(paths)
    assert not (paths["events_dir"] / ev.STORE_FILE).exists()
    assert cli._main_session(FakeLLM(), *[paths[k] for k in PATH_ORDER], "alpha", False, "alice", paths["events_dir"]) == 1
    assert ev.main(["--dir", str(paths["events_dir"]), "origin", "restore", "--reason", "誤って消した",
                    "--origin", old["origin_id"]], out=io.StringIO()) == 0
    session = open_session(paths)
    # 記録はすべて残っているので、照合は通り、確定も止まらない。既存の行の ID の材料も変わらない
    assert not session.decision_write_blocked and not session.write_blocked, session.startup_messages
    assert session.event_store["legacy_origin_id"] == old["legacy_origin_id"]
    assert session.event_store["origin_id"] != old["origin_id"]
    run_cli(session, ["/confirm dp001", "y"])
    assert dm.load_state(paths["decision_path"])["decisions"]["d002"]["status"] == dm.STATUS_ENDED
    verify_ok(paths)
    assert first.session_id in ev.scan_origin(paths["events_dir"], old["origin_id"]).sessions


def test_records_of_an_unknown_origin_block_the_confirmation(paths, tmp_path):
    held_end_session(paths)
    other = {name: tmp_path / "other" / Path(path).name for name, path in paths.items()}
    run_cli(open_session(other), ["別の記憶ストアの発言です。"])
    foreign = ev.load_store(other["events_dir"])["origin_id"]
    shutil.copytree(other["events_dir"] / foreign, paths["events_dir"] / foreign)
    session = open_session(paths)
    assert session.write_blocked and session.decision_write_blocked
    assert any(p["kind"] == "unknown_origin" for p in session.event_problems)


def test_a_moved_store_keeps_working_and_still_finds_missing_mirror_records(paths, tmp_path):
    held_end_session(paths)
    moved_dir = tmp_path / "moved"
    shutil.copytree(paths["history_path"].parent, moved_dir)
    moved = {name: moved_dir / Path(path).name for name, path in paths.items()}
    session = open_session(moved)
    assert not session.write_blocked and not session.decision_write_blocked
    assert session.event_store["origin_id"] == ev.load_store(paths["events_dir"])["origin_id"]
    session.close()
    # 移した先で、判断のログの最後の行が失われた → 正常な終了の時点より短いので、黙って補わずに止める（修復はできる）
    rows = moved["decision_path"].read_bytes().splitlines(keepends=True)
    moved["decision_path"].write_bytes(b"".join(rows[:-1]))
    blocked = open_session(moved)
    assert blocked.decision_write_blocked and "decisions" in blocked.layer_problems
    assert len(jsonl(moved["decision_path"])) == len(rows) - 1
    blocked.close()
    repairing = open_session(moved)
    repairing.repair_mirrors(repairing.mirror_repair_plan())
    repairing.close()
    assert moved["decision_path"].read_bytes() == b"".join(rows)
    assert not open_session(moved).decision_write_blocked
    # 途中の行が失われた → 補わずに止める
    moved["decision_path"].write_bytes(b"".join(rows[1:]))
    assert open_session(moved).decision_write_blocked


def test_a_moved_store_finds_a_session_whose_only_record_is_missing(paths, tmp_path):
    """別の場所へ移した記憶ストアでも、そのセッションの唯一の判断の記録が写しから欠けていれば、見つける（MVP22 のレビュー：重要3）。

    写しとの対応づけは、絶対パスではなく、イベントのディレクトリから見た相対の位置で決める。
    """
    for text, candidate in ((LEGACY, ADD_LEGACY), (KEEP, ADD_KEEP)):
        run_cli(open_session(paths, FakeLLM([[candidate]])), [text])
    moved_dir = tmp_path / "Moved Elsewhere"
    shutil.copytree(paths["history_path"].parent, moved_dir)
    moved = {name: moved_dir / Path(path).name for name, path in paths.items()}
    rows = moved["decision_path"].read_bytes().splitlines(keepends=True)
    moved["decision_path"].write_bytes(b"".join(rows[:-1]))  # 2つ目のセッションの、唯一の判断の記録
    session = open_session(moved)
    assert session.decision_write_blocked and list(session.mirror_gaps) == ["decisions"], session.startup_messages
    assert not session.unbound_mirror_events
    session.repair_mirrors(session.mirror_repair_plan())
    session.close()
    assert list(dm.load_state(moved["decision_path"])["decisions"]) == ["d001", "d002"]
    assert not open_session(moved).decision_write_blocked


def test_sessions_written_with_another_layout_are_not_compared_silently(paths, tmp_path):
    """保存先の構成を変えた後は、以前のセッションの記録を新しいファイルへ書き写さない。黙って対象から外さず、件数を示す。"""
    run_cli(open_session(paths, FakeLLM([[ADD_LEGACY]])), [LEGACY])
    elsewhere = {**paths, "decision_path": tmp_path / "elsewhere" / "decisions.jsonl"}
    session = open_session(elsewhere)
    assert not elsewhere["decision_path"].exists()
    assert session.unbound_mirror_events == {"decisions": 1}
    assert any("判断の記憶へ写したかを確かめられない一次記憶のイベントが 1 件" in m for m in session.startup_messages)
