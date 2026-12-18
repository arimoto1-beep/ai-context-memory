"""MVP16: 判断の記憶（登録・理由と対象・指示語・終了・置き換え・訂正・保留・確認・取り消し・検索・プロジェクト・上限・失敗）。"""

import json

import pytest

from ai_context_memory import cli
from ai_context_memory import decisions as dm
from ai_context_memory.chat import ChatSession
from ai_context_memory.llm import DECISION_SYSTEM_PROMPT, SYSTEM_PROMPT, format_decision_request, format_decisions
from ai_context_memory.structured_memory import PartialWriteError

NO_SEARCH = json.dumps(
    {
        "needs_memory": False,
        "queries": [],
        "attributes": [],
        "needs_long_term_memory_history": False,
        "memory_history_queries": [],
        "needs_working_memory_history": False,
        "history_queries": [],
    }
)


def search(*queries):
    return json.dumps({**json.loads(NO_SEARCH), "needs_memory": True, "queries": list(queries)})


class FakeLLM:
    """判断の抽出の出力を順に返す。回答AIへ渡された判断のブロックと、抽出AIへの入力を記録する。"""

    def __init__(self, decisions=(), plans=()):
        self.decisions = list(decisions)
        self.plans = list(plans)
        self.answer_contexts = []
        self.extraction_inputs = []

    def complete(self, messages, *context):
        # context の最後が判断の記憶（decision_context）
        self.answer_contexts.append(context[-1] if len(context) >= 9 else None)
        return "応答"

    def plan_search(self, user_text, previous_queries=(), working_memory=None, attribute_list=None):
        return self.plans.pop(0) if self.plans else NO_SEARCH

    def extract_memories(self, user_text):
        return "[]"

    def extract_structured_memory(self, user_text, items, view=None):
        return "[]"

    def extract_working_memory(self, user_text, working_memory):
        return "[]"

    def extract_decisions(self, user_text, context, recent_texts):
        self.extraction_inputs.append(
            {"text": user_text, "recent": list(recent_texts), "prompt": format_decision_request(user_text, context, recent_texts)}
        )
        return json.dumps(self.decisions.pop(0) if self.decisions else [], ensure_ascii=False)


def cand(operation="add", **fields):
    base = {
        "operation": operation,
        "statement": None,
        "reason": None,
        "targets": [],
        "evidence": None,
        "context_evidence": None,
        "target_decision_id": None,
        "end_evidence": None,
        "change_reason": None,
        "explicit": None,
        "related_decision_ids": [],
        "effective_text": None,
    }
    base.update(fields)
    return base


LEGACY = "共通処理は src/legacy_utils.py に実装しています。"
USE_IT = "各機能から、この共通処理を利用しています。"
MOVE = "共通処理の配置を src/common/ に変更しました。"
KEEP = "移行期間中は既存機能との互換性維持のため、旧ファイルを残します。"
DELETED = "旧ファイルは削除しました。"
DONE = "旧構成からの移行が完了しました。"

ADD_LEGACY = cand(
    statement="共通処理は src/legacy_utils.py に実装している",
    targets=["共通処理", "src/legacy_utils.py"],
    evidence=LEGACY,
)
ADD_KEEP = cand(
    statement="移行期間中は既存機能との互換性維持のため、旧ファイル src/legacy_utils.py を残す",
    reason="既存機能との互換性維持のため",
    targets=["旧ファイル", "src/legacy_utils.py"],
    evidence=KEEP,
    effective_text="移行期間中は",
)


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
    }


def session_for(paths, llm, project="alpha"):
    return ChatSession(llm, **paths, project=project)


def run_cli(session, inputs):
    """CLI に入力を順に渡し、出力の行を返す。"""
    queue = list(inputs)
    outputs = []

    def input_fn(_prompt):
        if not queue:
            raise EOFError
        return queue.pop(0)

    cli.run(session, input_fn, outputs.append)
    return outputs


def state_of(paths):
    return dm.load_state(paths["decision_path"])


def decision(paths, decision_id):
    return state_of(paths)["decisions"][decision_id]


# --- 登録 ---


def test_new_decision_is_recorded_with_reason_targets_and_both_times(paths):
    llm = FakeLLM([[ADD_LEGACY], [ADD_KEEP]])
    outputs = run_cli(session_for(paths, llm), [LEGACY, KEEP])

    keep = decision(paths, "d002")
    assert keep["status"] == dm.STATUS_ACTIVE
    assert keep["project"] == "alpha"
    assert keep["statement"] == ADD_KEEP["statement"]
    assert keep["reason"] == "既存機能との互換性維持のため"
    assert keep["targets"] == ["旧ファイル", "src/legacy_utils.py"]
    assert keep["evidence"] == KEEP
    assert keep["effective_text"] == "移行期間中は"
    # 発言日時と、記録した日時を別に持つ（現実に有効になった日時は持たない）
    assert keep["uttered_at"] and keep["recorded_at"]
    assert "effective_from" not in keep
    assert any(line.startswith("[判断] d002 を登録") for line in outputs)
    assert any("理由: 既存機能との互換性維持のため" in line for line in outputs)


def test_unstated_reason_is_not_filled(paths):
    invented = cand(
        statement="共通処理は src/legacy_utils.py に実装している",
        reason="保守しやすくするため",  # 発言に無い理由
        targets=["src/legacy_utils.py", "lib/other.py"],  # 2つ目は発言に無い
        evidence=LEGACY,
    )
    session = session_for(paths, FakeLLM([[invented]]))
    session.begin_turn()
    session.messages = [{"role": "user", "content": LEGACY}]
    events, warnings = session.update_decisions(LEGACY)

    assert events[0]["reason"] is None
    assert events[0]["targets"] == ["src/legacy_utils.py"]
    assert any("保守しやすくするため" in w for w in warnings)
    assert any("lib/other.py" in w for w in warnings)


def test_reference_is_resolved_with_previous_user_utterance_only(paths):
    use_it = cand(
        statement="各機能は src/legacy_utils.py の共通処理を利用する",
        targets=["src/legacy_utils.py", "共通処理"],
        evidence=USE_IT,
        context_evidence="共通処理は src/legacy_utils.py に実装しています",
    )
    llm = FakeLLM([[ADD_LEGACY], [use_it]])
    run_cli(session_for(paths, llm), [LEGACY, USE_IT])

    second = llm.extraction_inputs[1]
    assert second["recent"] == [LEGACY]
    # AI の応答は抽出AIへ渡さない
    assert "応答" not in second["prompt"]
    assert "[recent user utterances]\n- " + LEGACY in second["prompt"]
    used = decision(paths, "d002")
    assert used["context_evidence"] == "共通処理は src/legacy_utils.py に実装しています"
    assert used["targets"] == ["src/legacy_utils.py", "共通処理"]


def test_previous_utterance_is_not_registered_again_as_a_new_decision(paths):
    # 現在の発言に無い evidence（直前の発言の引用）では登録しない
    again = cand(statement="共通処理は src/legacy_utils.py に実装している", evidence=LEGACY)
    llm = FakeLLM([[], [again]])
    outputs = run_cli(session_for(paths, llm), ["こんにちは", "了解です。"])
    assert state_of(paths)["decisions"] == {}
    assert any("evidence が現在の発言にありません" in line for line in outputs)


def test_recent_utterances_are_limited_and_truncated(paths):
    session = session_for(paths, FakeLLM([[]]))
    long_text = "あ" * (dm.MAX_UTTERANCE_CHARS + 50)
    session.messages = [
        {"role": "user", "content": "1"},
        {"role": "assistant", "content": "x"},
        {"role": "user", "content": "2"},
        {"role": "user", "content": "3"},
        {"role": "user", "content": long_text},
        {"role": "user", "content": "現在"},
    ]
    session.begin_turn()
    session.update_decisions("現在")
    recent = session.llm.extraction_inputs[0]["recent"]
    assert len(recent) == dm.MAX_RECENT_UTTERANCES
    assert recent[:2] == ["2", "3"]
    assert recent[2].endswith("（以下 50文字省略）")


def test_same_statement_is_not_registered_twice(paths):
    llm = FakeLLM([[ADD_LEGACY], [ADD_LEGACY]])
    run_cli(session_for(paths, llm), [LEGACY, LEGACY])
    assert list(state_of(paths)["decisions"]) == ["d001"]


# --- 終了・置き換え・訂正 ---


def end_keep(**fields):
    return cand("end", **{"evidence": DELETED, "target_decision_id": "d002", "end_evidence": DELETED, "explicit": True, **fields})


def test_even_an_explicit_end_waits_for_confirmation_and_reason_is_kept(paths):
    llm = FakeLLM([[ADD_LEGACY], [ADD_KEEP], [end_keep()]])
    session = session_for(paths, llm)
    outputs = run_cli(session, [LEGACY, KEEP, DELETED])

    # 文字列がそろっていても、既存の判断を無効にする操作は自動では確定しない
    assert decision(paths, "d002")["status"] == dm.STATUS_ACTIVE
    proposal = state_of(paths)["proposals"]["dp001"]
    assert proposal["hold_reason"] == dm.NO_AUTO_CHANGE
    assert any("「旧ファイル」" in check for check in proposal["checks"])
    assert any(line.startswith("[判断保留] dp001") for line in outputs)

    run_cli(session, ["/confirm dp001", "y"])
    keep = decision(paths, "d002")
    assert keep["status"] == dm.STATUS_ENDED
    assert keep["reason"] == "既存機能との互換性維持のため"  # 終了しても理由は残る
    assert keep["end"]["end_evidence"] == DELETED
    assert keep["end"]["mode"] == dm.MODE_CONFIRMED
    assert decision(paths, "d001")["status"] == dm.STATUS_ACTIVE


def test_end_without_named_target_is_held_and_target_stays_active(paths):
    # 「移行が完了しました」は、旧ファイル（対象の文字列）を名指ししていない
    vague = cand("end", evidence=DONE, target_decision_id="d002", end_evidence=DONE, explicit=True)
    llm = FakeLLM([[ADD_LEGACY], [ADD_KEEP], [vague]])
    outputs = run_cli(session_for(paths, llm), [LEGACY, KEEP, DONE])

    state = state_of(paths)
    assert state["decisions"]["d002"]["status"] == dm.STATUS_ACTIVE
    proposal = state["proposals"]["dp001"]
    assert proposal["operation"] == dm.OP_END and proposal["status"] == dm.PROPOSAL_OPEN
    assert any("名指し" in check for check in proposal["checks"])
    assert any(line.startswith("[判断保留] dp001") for line in outputs)


def test_end_not_marked_explicit_is_held(paths):
    llm = FakeLLM([[ADD_LEGACY], [ADD_KEEP], [end_keep(explicit=False)]])
    run_cli(session_for(paths, llm), [LEGACY, KEEP, DELETED])
    assert decision(paths, "d002")["status"] == dm.STATUS_ACTIVE
    assert state_of(paths)["proposals"]["dp001"]["status"] == dm.PROPOSAL_OPEN


def test_new_statement_alone_does_not_end_an_existing_decision(paths):
    # 終了を述べていない発言（終了の表現が無い）では、AI が end と言っても終了しない
    text = "旧ファイルについて話しましょう。"
    wrong = cand("end", evidence=text, target_decision_id="d002", end_evidence=text, explicit=True)
    llm = FakeLLM([[ADD_LEGACY], [ADD_KEEP], [wrong]])
    run_cli(session_for(paths, llm), [LEGACY, KEEP, text])
    assert decision(paths, "d002")["status"] == dm.STATUS_ACTIVE
    assert any("終了・変更・訂正を表す表現" in c for c in state_of(paths)["proposals"]["dp001"]["checks"])


def test_end_of_unknown_target_is_not_stored(paths):
    unknown = cand("end", evidence=DELETED, target_decision_id="d999", end_evidence=DELETED, explicit=True)
    llm = FakeLLM([[ADD_LEGACY], [unknown]])
    outputs = run_cli(session_for(paths, llm), [LEGACY, DELETED])
    state = state_of(paths)
    assert state["proposals"] == {}
    assert state["decisions"]["d001"]["status"] == dm.STATUS_ACTIVE
    assert any("d999" in line for line in outputs)


def test_replace_supersedes_the_old_decision(paths):
    move = cand(
        "replace",
        statement="共通処理は src/common/ に配置する",
        targets=["共通処理", "src/common/"],
        evidence=MOVE,
        target_decision_id="d001",
        end_evidence=MOVE,
        explicit=True,
    )
    llm = FakeLLM([[ADD_LEGACY], [move]])
    session = session_for(paths, llm)
    run_cli(session, [LEGACY, MOVE])
    # 置き換えも確認待ち。新しい判断は確認待ち、古い判断は有効のまま
    assert decision(paths, "d001")["status"] == dm.STATUS_ACTIVE
    assert decision(paths, "d002")["status"] == dm.STATUS_PENDING
    run_cli(session, ["/confirm dp001", "y"])

    old, new = decision(paths, "d001"), decision(paths, "d002")
    assert old["status"] == dm.STATUS_SUPERSEDED and old["superseded_by"] == "d002"
    assert new["status"] == dm.STATUS_ACTIVE and new["supersedes"] == "d001"
    assert old["statement"] == ADD_LEGACY["statement"]  # 以前の判断は失わない


def test_correction_by_quoting_the_previous_utterance(paths):
    rule = "新規開発で旧ファイルを使用してはいけません。"
    fix = "先ほどの方針は間違いで、新規開発でも旧ファイルを使ってよいです。"
    add_rule = cand(statement="新規開発では旧ファイルを使用しない", targets=["旧ファイル"], evidence=rule)
    correct = cand(
        "correct",
        statement="新規開発でも旧ファイルを使ってよい",
        targets=["旧ファイル"],
        evidence=fix,
        context_evidence="新規開発で旧ファイルを使用してはいけません",
        target_decision_id="d001",
        end_evidence="先ほどの方針は間違いで",
        explicit=True,
    )
    llm = FakeLLM([[add_rule], [correct]])
    session = session_for(paths, llm)
    run_cli(session, [rule, fix])
    assert decision(paths, "d001")["status"] == dm.STATUS_ACTIVE
    assert any("直前の発言の引用" in c for c in state_of(paths)["proposals"]["dp001"]["checks"])
    run_cli(session, ["/confirm dp001", "y"])

    assert decision(paths, "d001")["status"] == dm.STATUS_CORRECTED
    assert decision(paths, "d002")["supersedes"] == "d001"


def test_contradicting_replace_that_cannot_be_verified_keeps_new_decision_pending(paths):
    text = "共通処理は src/shared/ に置くことにします。"
    replace = cand(
        "replace",
        statement="共通処理は src/shared/ に置く",
        targets=["src/shared/"],
        evidence=text,
        target_decision_id="d001",
        end_evidence=text,  # 終了・変更の表現が無い
        explicit=True,
    )
    llm = FakeLLM([[ADD_LEGACY], [replace]])
    run_cli(session_for(paths, llm), [LEGACY, text])

    state = state_of(paths)
    assert state["decisions"]["d001"]["status"] == dm.STATUS_ACTIVE
    assert state["decisions"]["d002"]["status"] == dm.STATUS_PENDING
    assert state["proposals"]["dp001"]["new_decision_id"] == "d002"


# --- 確認と取り消し ---


def held_end_session(paths, extra=()):
    vague = cand("end", evidence=DONE, target_decision_id="d002", end_evidence=DONE, explicit=True)
    llm = FakeLLM([[ADD_LEGACY], [ADD_KEEP], [vague], *extra])
    session = session_for(paths, llm)
    run_cli(session, [LEGACY, KEEP, DONE])
    return session


def test_confirm_applies_the_held_end(paths):
    session = held_end_session(paths)
    outputs = run_cli(session, ["/confirm dp001", "y"])

    keep = decision(paths, "d002")
    assert keep["status"] == dm.STATUS_ENDED
    assert keep["end"]["mode"] == dm.MODE_CONFIRMED
    assert state_of(paths)["proposals"]["dp001"]["status"] == dm.PROPOSAL_RESOLVED
    assert any("d002「" in line and "終了します" in line for line in outputs)
    change = state_of(paths)["changes"]["dc003"]
    assert change["approval_input"] == "y" and "実行しますか" in change["presented"]
    # 表示した文面と入力は会話原文にも残る
    conversation = paths["history_path"].read_text(encoding="utf-8")
    assert '"decision_operation": "confirm"' in conversation


def test_anything_but_y_declines(paths):
    session = held_end_session(paths)
    outputs = run_cli(session, ["/confirm dp001", "/pending"])
    assert decision(paths, "d002")["status"] == dm.STATUS_ACTIVE
    assert any("実行しませんでした" in line for line in outputs)


def test_confirm_is_rejected_when_decisions_changed_after_presenting(paths):
    session = held_end_session(paths)
    session.begin_turn()
    started = session.start_decision_confirmation("dp001")
    assert started["prompt"].endswith("（y/N）")
    session.mark_decision_presented()
    # 表示の後に、別のセッションが同じファイルへ追記した
    dm.append_events(
        paths["decision_path"],
        [{"event": "add", "change_id": "dc099", "decision_id": "d099", "status": "active", "statement": "x", "project": "alpha"}],
    )
    result = session.approve_decision("y")
    assert result.status == "rejected"
    assert decision(paths, "d002")["status"] == dm.STATUS_ACTIVE


def test_confirm_replace_makes_new_decision_active(paths):
    text = "共通処理は src/shared/ に置くことにします。"
    replace = cand(
        "replace", statement="共通処理は src/shared/ に置く", targets=["src/shared/"], evidence=text,
        target_decision_id="d001", end_evidence=text, explicit=True,
    )
    session = session_for(paths, FakeLLM([[ADD_LEGACY], [replace]]))
    run_cli(session, [LEGACY, text, "/confirm dp001", "y"])
    assert decision(paths, "d001")["status"] == dm.STATUS_SUPERSEDED
    assert decision(paths, "d002")["status"] == dm.STATUS_ACTIVE


def test_revert_of_a_confirmation_reopens_the_proposal(paths):
    session = held_end_session(paths)
    run_cli(session, ["/confirm dp001", "y"])
    outputs = run_cli(session, ["/revert", "/revert dc003", "y"])

    state = state_of(paths)
    assert state["decisions"]["d002"]["status"] == dm.STATUS_ACTIVE
    assert state["decisions"]["d002"]["end"] is None
    assert state["proposals"]["dp001"]["status"] == dm.PROPOSAL_OPEN
    assert state["changes"]["dc003"]["reverted_by"] == "dr001"
    assert any("dc003" in line and "/revert dc003 で取り消せます" in line for line in outputs)
    # もう一度確認できる
    run_cli(session, ["/confirm dp001", "y"])
    assert decision(paths, "d002")["status"] == dm.STATUS_ENDED


def test_revert_of_confirmed_replace_returns_new_decision_to_pending(paths):
    text = "共通処理は src/shared/ に置くことにします。"
    replace = cand(
        "replace", statement="共通処理は src/shared/ に置く", targets=["src/shared/"], evidence=text,
        target_decision_id="d001", end_evidence=text, explicit=True,
    )
    session = session_for(paths, FakeLLM([[ADD_LEGACY], [replace]]))
    run_cli(session, [LEGACY, text, "/confirm dp001", "y", "/revert dc003", "y"])
    assert decision(paths, "d001")["status"] == dm.STATUS_ACTIVE
    assert decision(paths, "d002")["status"] == dm.STATUS_PENDING


def test_revert_is_refused_after_a_later_change(paths):
    session = session_for(paths, FakeLLM([[ADD_LEGACY], [ADD_KEEP], [end_keep()]]))
    run_cli(session, [LEGACY, KEEP, DELETED, "/confirm dp001", "y"])
    # d002 の登録（dc002）は、その後の終了（dc003）で変わっている
    outputs = run_cli(session, ["/revert dc002"])
    assert any("取り消せません" in line and "dc003" in line for line in outputs)
    assert session.awaiting_decision is None


def test_revert_of_registration(paths):
    session = session_for(paths, FakeLLM([[ADD_LEGACY]]))
    run_cli(session, [LEGACY, "/revert dc001", "y"])
    assert decision(paths, "d001")["status"] == dm.STATUS_REVERTED
    context = session.decision_context()
    assert context["active"] == [] and context["past"] == []


# --- 検索と回答AIへ渡すもの ---


def test_only_active_decisions_are_current_and_ended_ones_are_past(paths):
    llm = FakeLLM([[ADD_LEGACY], [ADD_KEEP], [end_keep()]])
    session = session_for(paths, llm)
    run_cli(session, [LEGACY, KEEP, DELETED, "/confirm dp001", "y", "なぜ旧ファイルを残していた？"])

    context = llm.answer_contexts[-1]
    assert [d["id"] for d in context["active"]] == ["d001"]
    assert [d["id"] for d in context["past"]] == ["d002"]
    block = format_decisions(context)
    active_part, past_part = block.split("past decisions")
    assert "旧ファイル src/legacy_utils.py を残す" not in active_part
    assert "d002 (ended)" in past_part
    assert "reason: 既存機能との互換性維持のため" in past_part
    assert "end_evidence: 旧ファイルは削除しました。" in past_part


def test_past_decisions_are_found_by_search_queries(paths):
    session = session_for(paths, FakeLLM())
    events = []
    for i in range(1, 14):
        events.append({"event": "add", "change_id": f"dc{i:03d}", "decision_id": f"d{i:03d}", "status": "active",
                       "statement": f"方針{i}" + (" 旧ファイル" if i == 1 else ""), "project": "alpha", "timestamp": f"2026-11-25T10:{i:02d}:00+09:00"})
    for i in range(1, 14):
        events.append({"event": "change", "change_id": f"dc{100 + i}", "operation": "end", "target_decision_id": f"d{i:03d}",
                       "mode": "auto", "project": "alpha", "timestamp": f"2026-11-25T11:{i:02d}:00+09:00"})
    dm.append_events(paths["decision_path"], events)

    without = session.decision_context()
    assert "d001" not in [d["id"] for d in without["past"]]  # 古いので上限で省かれる
    assert without["past_total"] == 13 and len(without["past"]) == dm.MAX_PAST_DECISIONS
    found = session.decision_context(["旧ファイル"])
    assert "d001" in [d["id"] for d in found["past"]]
    assert "(3 not shown)" in format_decisions(found)


def test_active_decisions_over_the_limit_are_reported_as_omitted(paths):
    events = [
        {"event": "add", "change_id": f"dc{i:03d}", "decision_id": f"d{i:03d}", "status": "active",
         "statement": f"方針{i}", "project": "alpha", "timestamp": f"2026-11-25T10:{i:02d}:00+09:00"}
        for i in range(1, 26)
    ]
    dm.append_events(paths["decision_path"], events)
    context = session_for(paths, FakeLLM()).decision_context()
    assert len(context["active"]) == dm.MAX_ACTIVE_DECISIONS and context["active_total"] == 25
    block = format_decisions(context)
    assert "active decisions: 20 of 25 (5 not shown)" in block
    assert "方針25" in block and "方針1\n" not in block  # 新しく更新されたものを残す
    assert "渡した判断だけで方針がすべてそろっているとは言わないでください" in SYSTEM_PROMPT


def test_decisions_reach_the_answer_even_when_search_is_not_needed(paths):
    llm = FakeLLM([[ADD_LEGACY]])
    session = session_for(paths, llm)
    run_cli(session, [LEGACY])
    restarted = session_for(paths, FakeLLM(plans=[NO_SEARCH]))
    run_cli(restarted, ["共通処理はどこに実装すればよい？"])
    assert [d["id"] for d in restarted.llm.answer_contexts[-1]["active"]] == ["d001"]


# --- プロジェクト ---


def test_projects_are_separated(paths):
    run_cli(session_for(paths, FakeLLM([[ADD_LEGACY]]), project="alpha"), [LEGACY])

    beta = session_for(paths, FakeLLM(), project="beta")
    assert beta.decision_context()["active"] == []
    unset = session_for(paths, FakeLLM(), project=None)
    assert unset.decision_context()["active"] == []
    # 別のプロジェクトの判断は、終了の対象にもできない
    llm = FakeLLM([[cand("end", evidence=DELETED, target_decision_id="d001", end_evidence=DELETED, explicit=True)]])
    outputs = run_cli(session_for(paths, llm, project="beta"), [DELETED])
    assert decision(paths, "d001")["status"] == dm.STATUS_ACTIVE
    assert any("このプロジェクトの有効な判断にありません" in line for line in outputs)
    # 別のプロジェクトの確認待ち・取り消しも扱わない
    assert "alpha" in format_decisions(session_for(paths, FakeLLM()).decision_context())
    assert "project: not set" in format_decisions(unset.decision_context())


def test_project_name_comes_from_the_environment_value():
    assert dm.project_from_env(None) is None
    assert dm.project_from_env("  ") is None
    assert dm.project_from_env(" shop-tools ") == "shop-tools"
    with pytest.raises(dm.DecisionError):
        dm.project_from_env("a\nb")


def test_decisions_survive_a_restart(paths):
    run_cli(session_for(paths, FakeLLM([[ADD_LEGACY], [ADD_KEEP], [end_keep()]])), [LEGACY, KEEP, DELETED, "/confirm dp001", "y"])
    restarted = session_for(paths, FakeLLM())
    context = restarted.decision_context()
    assert [d["id"] for d in context["active"]] == ["d001"]
    assert context["past"][0]["reason"] == "既存機能との互換性維持のため"


# --- 失敗 ---


def test_unreadable_decision_file_is_reported_and_not_overwritten(paths):
    paths["decision_path"].parent.mkdir(parents=True)
    paths["decision_path"].write_text('{"event": "add", broken\n', encoding="utf-8")
    llm = FakeLLM([[ADD_LEGACY]])
    session = session_for(paths, llm)  # 起動は止めない
    assert session.decision_problem

    outputs = run_cli(session, [LEGACY])
    context = llm.answer_contexts[-1]
    assert context["status"] == "unavailable"
    assert "status: unavailable" in format_decisions(context)
    assert llm.extraction_inputs == []  # 読めない間は判断を抽出しない
    assert paths["decision_path"].read_text(encoding="utf-8") == '{"event": "add", broken\n'
    assert any("判断の記憶を読み込めない" in line for line in outputs)
    assert "方針が無いとは言わず" in SYSTEM_PROMPT


def test_inconsistent_log_is_unavailable(paths):
    dm.append_events(
        paths["decision_path"],
        [{"event": "change", "change_id": "dc001", "operation": "end", "target_decision_id": "d001", "project": "alpha"}],
    )
    assert session_for(paths, FakeLLM()).decision_context()["status"] == "unavailable"


def test_partial_write_blocks_further_decision_writes(paths, monkeypatch):
    session = session_for(paths, FakeLLM([[ADD_LEGACY], [ADD_KEEP]]))

    def broken(path, text):
        raise PartialWriteError("末尾が壊れている可能性があります")

    monkeypatch.setattr(dm, "append_text", broken)
    outputs = run_cli(session, [LEGACY])
    assert session.decision_write_blocked
    assert any("保存できませんでした" in line for line in outputs)
    monkeypatch.undo()
    outputs = run_cli(session, [KEEP])
    assert any("書き込みを停止しています" in line for line in outputs)
    assert not paths["decision_path"].exists()


def test_extraction_failure_does_not_stop_the_turn(paths):
    class Broken(FakeLLM):
        def extract_decisions(self, user_text, context, recent_texts):
            return "判断はありません"

    outputs = run_cli(session_for(paths, Broken()), [LEGACY])
    assert any("判断を抽出できませんでした" in line for line in outputs)
    assert any(line.startswith("\nAI> ") for line in outputs)


# --- 既存の形式との互換性 ---


def test_session_without_decision_path_is_unchanged(paths):
    without = {k: v for k, v in paths.items() if k != "decision_path"}

    class NoDecisions(FakeLLM):
        def extract_decisions(self, *args):
            raise AssertionError("判断の記憶を使わないセッションでは呼ばない")

    llm = NoDecisions()
    session = ChatSession(llm, **without)
    outputs = run_cli(session, [LEGACY, "/pending", "/revert", "/decisions"])
    assert llm.answer_contexts == [None]
    assert not paths["decision_path"].exists()
    assert "[長期保留] 未解決の保留はありません" in outputs
    assert "[判断] 判断の記憶は使われていません" in outputs
    assert not any(line.startswith("[判断保留]") for line in outputs)


def test_existing_pending_confirmation_still_works_next_to_decisions(paths):
    # 長期記憶の保留の ID（p…）は、これまでどおり属性の確認として扱う
    session = session_for(paths, FakeLLM())
    outputs = run_cli(session, ["/confirm p001"])
    assert any("p001" in line for line in outputs)
    assert session.awaiting_decision is None


def test_one_operation_is_one_line(paths):
    move = cand(
        "replace", statement="共通処理は src/common/ に配置する", targets=["src/common/"], evidence=MOVE,
        target_decision_id="d001", end_evidence=MOVE, explicit=True,
    )
    run_cli(session_for(paths, FakeLLM([[ADD_LEGACY], [move]])), [LEGACY, MOVE])
    lines = paths["decision_path"].read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    # 置き換えの発言（新しい判断の登録と確認待ち）は、1行にまとめて書く
    assert [e["event"] for e in json.loads(lines[1])["events"]] == ["add", "propose"]
    assert all(json.loads(line)["format"] == dm.LOG_FORMAT for line in lines)


def test_prompts_describe_the_rules():
    assert "AIの提案" in DECISION_SYSTEM_PROMPT
    assert "推測して書かないでください" in DECISION_SYSTEM_PROMPT
    assert "別のプロジェクトの判断は含めていません" in SYSTEM_PROMPT
    assert "現在の方針として扱ったり、守るよう勧めたりしないでください" in SYSTEM_PROMPT


# --- 最終確認（MVP16）: AI が誤って「明示的な終了」と判断しても、既存の判断を無効にしない ---

UNSAFE_UTTERANCES = [
    "旧ファイルはまだ削除していません。",
    "旧ファイルを削除する予定です。",
    "旧ファイルを削除したら移行完了になります。",
    "旧ファイルは削除しましたか？",
    "旧ファイルを削除したという話は間違いです。",
    "別のプロジェクトでは旧ファイルを削除しました。",
    "担当者は「旧ファイルを削除しました」と言っていますが、確認できていません。",
]


@pytest.mark.parametrize("text", UNSAFE_UTTERANCES)
def test_wrong_explicit_end_from_the_ai_is_never_applied(paths, text):
    # AI が誤った候補（明示的な終了）を返す。文字列の確認（対象の語・終了の表現・原文）はすべて満たしてしまう
    wrong = cand("end", evidence=text, target_decision_id="d002", end_evidence=text, explicit=True)
    session = session_for(paths, FakeLLM([[ADD_LEGACY], [ADD_KEEP], [wrong]]))
    outputs = run_cli(session, [LEGACY, KEEP, text])

    state = state_of(paths)
    assert state["decisions"]["d002"]["status"] == dm.STATUS_ACTIVE
    assert [c["event"] for c in state["changes"].values()] == ["add", "add"]
    assert state["proposals"]["dp001"]["status"] == dm.PROPOSAL_OPEN
    # 確認では、抜き出しではなく発言の全文を表示する（否定・伝聞などの文脈を利用者が見られる）
    outputs = run_cli(session, ["/confirm dp001", "n"])
    assert any(line == f"[判断の確認] 発言（全文）: {text}" for line in outputs)
    assert decision(paths, "d002")["status"] == dm.STATUS_ACTIVE


@pytest.mark.parametrize("text", UNSAFE_UTTERANCES)
@pytest.mark.parametrize("operation", [dm.OP_REPLACE, dm.OP_CORRECT])
def test_wrong_replace_or_correction_from_the_ai_is_never_applied(paths, text, operation):
    wrong = cand(
        operation, statement="旧ファイル src/legacy_utils.py は残さない", targets=["旧ファイル"], evidence=text,
        target_decision_id="d002", end_evidence=text, explicit=True,
    )
    run_cli(session_for(paths, FakeLLM([[ADD_LEGACY], [ADD_KEEP], [wrong]])), [LEGACY, KEEP, text])
    state = state_of(paths)
    assert state["decisions"]["d002"]["status"] == dm.STATUS_ACTIVE
    assert state["decisions"]["d003"]["status"] == dm.STATUS_PENDING  # 新しい判断は確定しない
    assert state["proposals"]["dp001"]["operation"] == operation


# --- 終了の範囲 ---

USE_NEW = "今後の新規開発では新構成の src/common/ を使用します。"
NO_OLD = "新規開発では旧ファイルを使用しません。"
ADD_USE_NEW = cand(statement="新規開発では src/common/ を使用する", targets=["src/common/"], evidence=USE_NEW)
ADD_NO_OLD = cand(statement="新規開発では旧ファイル src/legacy_utils.py を使用しない", targets=["旧ファイル", "src/legacy_utils.py"], evidence=NO_OLD)


def test_ending_the_temporary_decision_keeps_the_continuing_ones(paths):
    # d002（旧ファイルを残す）と d004（旧ファイルを使わない）は同じ対象「旧ファイル」を持つ。終わらせるのは d002 だけ
    session = session_for(paths, FakeLLM([[ADD_LEGACY], [ADD_KEEP], [ADD_USE_NEW], [ADD_NO_OLD], [end_keep()]]))
    run_cli(session, [LEGACY, KEEP, USE_NEW, NO_OLD, DELETED, "/confirm dp001", "y"])

    state = state_of(paths)["decisions"]
    assert state["d002"]["status"] == dm.STATUS_ENDED
    assert {i: state[i]["status"] for i in ("d001", "d003", "d004")} == {i: dm.STATUS_ACTIVE for i in ("d001", "d003", "d004")}
    assert state["d002"]["end"]["evidence"] == DELETED
    assert state["d002"]["end"]["utterance"] == DELETED  # 終了の根拠の発言（全文）
    assert state["d002"]["end"]["proposal_id"] == "dp001"
    assert state["d002"]["reason"] == "既存機能との互換性維持のため"

    # 終了の取り消しで、以前の状態（有効、終了の記録なし）に戻る。ほかの判断は変わらない
    run_cli(session, ["/revert dc005", "y"])
    state = state_of(paths)["decisions"]
    assert state["d002"]["status"] == dm.STATUS_ACTIVE and state["d002"]["end"] is None
    assert all(state[i]["status"] == dm.STATUS_ACTIVE for i in ("d001", "d003", "d004"))


def test_ending_two_decisions_from_one_utterance_needs_two_confirmations(paths):
    ends = [end_keep(), cand("end", evidence=DELETED, target_decision_id="d003", end_evidence=DELETED, explicit=True)]
    session = session_for(paths, FakeLLM([[ADD_LEGACY], [ADD_KEEP], [ADD_NO_OLD], ends]))
    run_cli(session, [LEGACY, KEEP, NO_OLD, DELETED, "/confirm dp001", "y", "/confirm dp002", "n"])
    state = state_of(paths)
    assert state["decisions"]["d002"]["status"] == dm.STATUS_ENDED
    assert state["decisions"]["d003"]["status"] == dm.STATUS_ACTIVE
    assert state["proposals"]["dp002"]["status"] == dm.PROPOSAL_OPEN


def test_declining_is_not_rejecting(paths):
    session = held_end_session(paths)
    outputs = run_cli(session, ["/confirm dp001", "n", "/pending"])
    assert any("確認待ちのまま残ります（却下ではありません）" in line for line in outputs)
    assert any(line.startswith("[判断保留] dp001") for line in outputs)


# --- ほかの記憶領域との矛盾 ---


def ended_keep_with_stale_working_memory(paths):
    # プロジェクトを指定したセッションは、プロジェクトごとの作業記憶のファイルを使う（MVP21）
    from ai_context_memory.working_memory import project_working_memory_paths

    working_path, _ = project_working_memory_paths(paths["working_memory_path"], None, "alpha")
    working_path.parent.mkdir(parents=True, exist_ok=True)
    working_path.write_text(
        json.dumps(
            {"project": "alpha", "mission": [], "scope": [],
             "acceptance_criteria": [{"text": "移行期間中は旧ファイルを残す", "evidence": KEEP}]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    llm = FakeLLM([[ADD_LEGACY], [ADD_KEEP], [end_keep()]])
    session = session_for(paths, llm)
    run_cli(session, [LEGACY, KEEP, DELETED, "/confirm dp001", "y"])
    return session, llm


def test_stale_working_memory_item_is_marked_as_not_current(paths):
    session, llm = ended_keep_with_stale_working_memory(paths)
    run_cli(session, ["旧ファイルを残す方針は今も有効？"])

    context = llm.answer_contexts[-1]
    assert [(r["source"], r["decision_id"], r["status"]) for r in context["stale_records"]] == [("working memory", "d002", "ended")]
    block = format_decisions(context)
    assert "- [working memory (acceptance_criteria)] 移行期間中は旧ファイルを残す (from the same statement as d002, ended; not current)" in block
    # 作業記憶の項目は消さない（過去の経緯を削除しない）
    assert session.working_memory["acceptance_criteria"][0]["text"] == "移行期間中は旧ファイルを残す"
    assert "[project decisions] の状態を、[working memory] と [retrieved memories] より優先してください" in SYSTEM_PROMPT


def test_record_is_not_marked_while_the_decision_is_still_active(paths):
    session, llm = ended_keep_with_stale_working_memory(paths)
    run_cli(session, ["/revert dc003", "y", "旧ファイルを残す方針は今も有効？"])
    assert llm.answer_contexts[-1]["stale_records"] == []


def test_record_shared_with_an_active_decision_is_not_marked(paths):
    both = "旧ファイルは残しますが、新規開発では旧ファイルを使用しません。"
    keep = cand(statement="旧ファイルを残す", targets=["旧ファイル"], evidence=both)
    no_old = cand(statement="新規開発では旧ファイルを使用しない", targets=["旧ファイル"], evidence=both)
    end = cand("end", evidence=DELETED, target_decision_id="d001", end_evidence=DELETED, explicit=True)
    session = session_for(paths, FakeLLM([[keep, no_old], [end]]))
    run_cli(session, [both, DELETED, "/confirm dp001", "y"])
    others = [{"source": "retrieved memories", "text": "旧ファイルは残すが新規では使わない", "evidence": both}]
    # 同じ発言が有効な d002 にも当てはまるので、どちらの記録か決めずに結び付けない
    assert session.decision_context((), others)["stale_records"] == []


def test_stale_retrieved_memory_is_marked(paths):
    session, _ = ended_keep_with_stale_working_memory(paths)
    others = [{"source": "retrieved memories", "text": "ユーザーは旧ファイルを残す方針", "evidence": KEEP}]
    records = session.decision_context((), others)["stale_records"]
    assert [(r["source"], r["decision_id"]) for r in records] == [("retrieved memories", "d002")]


# --- イベントログの安全性 ---


def test_incomplete_tail_is_not_applied_and_is_moved_aside_on_restart(paths):
    move = cand(
        "replace", statement="共通処理は src/common/ に配置する", targets=["src/common/"], evidence=MOVE,
        target_decision_id="d001", end_evidence=MOVE, explicit=True,
    )
    run_cli(session_for(paths, FakeLLM([[ADD_LEGACY]])), [LEGACY])
    complete = paths["decision_path"].read_bytes()
    # 2つのイベント（登録と確認待ち）からなる操作の行を、書き込みの途中で止まった形にする
    events, _ = dm.plan_extraction(state_of(paths), "alpha", [move], MOVE, [], "u", "t")
    line = (json.dumps({"format": dm.LOG_FORMAT, "events": events}, ensure_ascii=False) + "\n").encode("utf-8")
    paths["decision_path"].write_bytes(complete + line[: len(line) // 2])

    # 起動前でも、読み込みは完了した行だけ（途中の操作のどのイベントも適用しない）
    assert list(state_of(paths)["decisions"]) == ["d001"]
    session = session_for(paths, FakeLLM())
    assert any("退避しました" in m for m in session.startup_messages)
    assert paths["decision_path"].read_bytes() == complete
    asides = list(paths["decision_path"].parent.glob("decisions.jsonl.incomplete-*"))
    assert len(asides) == 1 and asides[0].read_bytes() == line[: len(line) // 2]
    assert session.decision_context()["status"] == "available"


def test_incomplete_tail_during_a_session_blocks_writes(paths):
    session = session_for(paths, FakeLLM([[ADD_LEGACY], [ADD_KEEP]]))
    run_cli(session, [LEGACY])
    with open(paths["decision_path"], "ab") as f:
        f.write(b'{"format": 1, "events": [{"event": "ad')
    outputs = run_cli(session, [KEEP])
    assert any("書き込みが完了していない記録" in line for line in outputs)
    assert list(state_of(paths)["decisions"]) == ["d001"]
    assert paths["decision_path"].read_bytes().endswith(b'"event": "ad')  # 追記で壊さない


def test_corrupted_middle_line_makes_decisions_unavailable_not_empty(paths):
    run_cli(session_for(paths, FakeLLM([[ADD_LEGACY], [ADD_KEEP]])), [LEGACY, KEEP])
    lines = paths["decision_path"].read_text(encoding="utf-8").splitlines(keepends=True)
    broken = lines[0][:10] + "\n" + lines[1]
    paths["decision_path"].write_text(broken, encoding="utf-8")
    llm = FakeLLM()
    session = session_for(paths, llm)
    run_cli(session, ["共通処理はどこ？"])
    assert llm.answer_contexts[-1]["status"] == "unavailable"
    assert paths["decision_path"].read_text(encoding="utf-8") == broken
    assert session.decision_context()["status"] == "unavailable"


@pytest.mark.parametrize(
    "duplicate",
    [
        [{"event": "add", "change_id": "dc002", "decision_id": "d001", "status": "active", "statement": "y", "project": "alpha"}],
        [{"event": "add", "change_id": "dc001", "decision_id": "d002", "status": "active", "statement": "y", "project": "alpha"}],
    ],
)
def test_duplicate_ids_make_the_log_unavailable(paths, duplicate):
    dm.append_events(
        paths["decision_path"],
        [{"event": "add", "change_id": "dc001", "decision_id": "d001", "status": "active", "statement": "x", "project": "alpha"}],
    )
    dm.append_events(paths["decision_path"], duplicate)
    assert session_for(paths, FakeLLM()).decision_context()["status"] == "unavailable"


def test_duplicate_proposal_and_revert_ids_are_rejected():
    add = {"event": "add", "change_id": "dc001", "decision_id": "d001", "status": "active", "statement": "x"}
    propose = {"event": "propose", "proposal_id": "dp001", "operation": "end", "target_decision_id": "d001"}
    with pytest.raises(dm.DecisionError):
        dm.replay([add, propose, propose])
    change = {"event": "change", "change_id": "dc002", "operation": "end", "target_decision_id": "d001", "proposal_id": "dp001"}
    add2 = {"event": "add", "change_id": "dc003", "decision_id": "d002", "status": "active", "statement": "y"}
    revert1 = {"event": "revert", "revert_id": "dr001", "change_id": "dc002", "before": {"d001": {"status": "active"}}}
    revert2 = {"event": "revert", "revert_id": "dr001", "change_id": "dc003", "before": {}}
    with pytest.raises(dm.DecisionError):
        dm.replay([add, propose, change, add2, revert1, revert2])


# --- 判断の対象と根拠 ---


def test_sources_of_targets_and_reference_are_recorded(paths):
    use_it = cand(
        statement="各機能は src/legacy_utils.py の共通処理を利用する",
        targets=["src/legacy_utils.py", "各機能"],
        evidence=USE_IT,
        context_evidence="共通処理は src/legacy_utils.py に実装しています",
    )
    session = session_for(paths, FakeLLM([[ADD_LEGACY], [use_it]]))
    run_cli(session, [LEGACY, USE_IT])
    used = decision(paths, "d002")
    assert used["utterance"] == USE_IT
    assert used["context_source"] == {"source": "recent_utterance", "quote": LEGACY}
    assert used["target_sources"] == [
        {"target": "src/legacy_utils.py", "source": "recent_utterance", "quote": LEGACY},
        {"target": "各機能", "source": "utterance"},
    ]
    outputs = run_cli(session, ["/decisions d002"])
    assert any("対象「src/legacy_utils.py」の出典: 直前の発言" in line for line in outputs)


def test_reference_resolved_through_a_recorded_decision_cites_its_id(paths):
    keep_old = cand(
        statement="旧ファイル src/legacy_utils.py を残す", targets=["旧ファイル", "src/legacy_utils.py"],
        evidence="旧ファイルは残します。", context_evidence="共通処理は src/legacy_utils.py に実装している",
    )
    run_cli(session_for(paths, FakeLLM([[ADD_LEGACY]])), [LEGACY])
    run_cli(session_for(paths, FakeLLM([[keep_old]])), ["旧ファイルは残します。"])  # 別のセッション
    kept = decision(paths, "d002")
    assert kept["context_source"] == {"source": "decision", "decision_id": "d001"}
    assert {"target": "src/legacy_utils.py", "source": "decision", "decision_id": "d001"} in kept["target_sources"]


def test_other_projects_decisions_are_not_used_to_resolve_references(paths):
    run_cli(session_for(paths, FakeLLM([[ADD_LEGACY]]), project="alpha"), [LEGACY])
    keep_old = cand(
        statement="旧ファイル src/legacy_utils.py を残す", targets=["旧ファイル", "src/legacy_utils.py"],
        evidence="旧ファイルは残します。", context_evidence="共通処理は src/legacy_utils.py に実装している",
    )
    outputs = run_cli(session_for(paths, FakeLLM([[keep_old]]), project="beta"), ["旧ファイルは残します。"])
    # alpha の判断にしか無いファイル名は、beta の判断の内容・対象・引用に使えない
    assert "d002" not in state_of(paths)["decisions"]
    assert any("発言・判断の記録に無い名前" in line for line in outputs)


def test_assistant_suggestion_is_not_recorded_as_the_users_decision(paths):
    agree = "それでお願いします。"
    # AI の応答（「src/helpers/ に置きましょう」）を、ユーザーが承認した判断として記録しようとする候補
    from_assistant = cand(statement="共通処理は src/helpers/ に置く", targets=["src/helpers/"], evidence=agree)
    session = session_for(paths, FakeLLM([[], [from_assistant]]))
    session.messages = [{"role": "assistant", "content": "共通処理は src/helpers/ に置きましょう。"}]
    outputs = run_cli(session, ["共通処理の置き場所を相談したいです。", agree])
    assert state_of(paths)["decisions"] == {}
    assert any("発言・判断の記録に無い名前があります: src/helpers/" in line for line in outputs)
    assert all("src/helpers" not in i["prompt"] for i in session.llm.extraction_inputs)


def test_unavailable_and_omitted_are_reported_differently(paths):
    events = [
        {"event": "add", "change_id": f"dc{i:03d}", "decision_id": f"d{i:03d}", "status": "active",
         "statement": f"方針{i}", "project": "alpha", "timestamp": f"2026-11-25T10:{i:02d}:00+09:00"}
        for i in range(1, 23)
    ]
    dm.append_events(paths["decision_path"], events)
    omitted = format_decisions(session_for(paths, FakeLLM()).decision_context())
    assert "(2 not shown)" in omitted and "unavailable" not in omitted
    paths["decision_path"].write_text("not json\n", encoding="utf-8")
    unavailable = format_decisions(session_for(paths, FakeLLM()).decision_context())
    assert "status: unavailable" in unavailable and "not shown" not in unavailable
