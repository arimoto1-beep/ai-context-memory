"""MVP21: 予定・一時的な状況・過去のことを、新しい属性の現在値として確定しない。

MVP20 の再評価で、予定の発言（「来月、大阪支社へ転勤する予定です。」）を、AI は temporal_scope: future と判断しながら、
属性名 work_location の新しい属性として返し、Python がそれを現在値として確定していた（置き換えには時期の確認があったが、
新しい属性の追加には無かった）。予定が事実になるかどうかが、モデルの属性名の付け方に左右されていた。
"""

import json

import pytest

from ai_context_memory.chat import ChatSession
from ai_context_memory.structured_memory import (
    OP_ADD,
    OP_PENDING,
    apply_candidates,
    coexist_hold_reason,
    load_memory_pending,
    load_memory_state,
)

PLAN = "来月、大阪支社へ転勤する予定です。"


def coexist(key, value, evidence, scope):
    return {"decision": "coexist", "subject": "user", "target_key": None, "proposed_key": key, "proposed_value": value,
            "evidence": evidence, "old_value_status": None, "old_value_evidence": None, "temporal_scope": scope,
            "reason": "新しい属性です。", "confirmation_question": None}


@pytest.mark.parametrize("scope, held", [
    ("current", False), ("future", True), ("temporary", True), ("past", True), (None, True), ("someday", True),
])
def test_only_current_statements_become_new_current_values(scope, held):
    items, changes, warnings = apply_candidates([], [coexist("work_location", "大阪支社", PLAN, scope)], PLAN, "2026-12-18T10:00:00+09:00")
    assert warnings == []
    assert [c["operation"] for c in changes] == [OP_PENDING if held else OP_ADD]
    assert (items == []) is held
    assert (coexist_hold_reason(coexist("k", "v", PLAN, scope)) is not None) is held
    if held:
        assert "現在の値としては追加しません" in changes[0]["hold_reason"]
        assert changes[0]["proposed_key"] == "work_location" and changes[0]["proposed_value"] == "大阪支社"


def test_the_same_value_already_current_is_left_alone():
    # 既存の同じ値は、時期の判断に関係なく何もしない（保留を増やさない）
    current = [{"subject": "user", "key": "hobby", "value": "登山", "evidence": "趣味は登山です。", "updated_at": "t"}]
    items, changes, _ = apply_candidates(current, [coexist("hobby", "登山", "趣味は登山です。", "past")], "趣味は登山です。", "t2")
    assert items == current and changes == []


class PlanLLM:
    """MVP20 の再評価で別のモデルが返した形：予定を future と判断しながら、予定を示さない属性名にする。"""

    def complete(self, messages, *context):
        return "承知しました。"

    def extract_structured_memory(self, user_text, items, view=None):
        return json.dumps([coexist("work_location", "大阪支社", PLAN, "future")], ensure_ascii=False)


def test_a_plan_is_held_for_confirmation_instead_of_becoming_a_fact(tmp_path):
    files = {"history_path": tmp_path / "conversation.jsonl", "memory_state_path": tmp_path / "state.json",
             "memory_history_path": tmp_path / "history.jsonl", "memory_pending_path": tmp_path / "pending.json"}
    session = ChatSession(PlanLLM(), project="alpha", **files)
    session.begin_turn()
    session.send(PLAN)
    changes, warnings = session.update_memory_state(PLAN)
    assert warnings == []
    assert load_memory_state(files["memory_state_path"]) == []
    [pending] = load_memory_pending(files["memory_pending_path"])
    assert (pending["proposed_key"], pending["proposed_value"], pending["status"]) == ("work_location", "大阪支社", "unresolved")
    assert "これからの予定" in pending["hold_reason"]
    assert pending["utterance_id"]  # 根拠の発言をたどれる


# --- 確認で予定を現在値にしない（最終レビューで見つけた経路） ---


def test_a_held_plan_on_an_existing_attribute_records_its_scope_and_cannot_be_confirmed():
    """既存の属性への予定（置き換え・併存）は保留になり、その保留は /confirm で現在値にできない。"""
    from ai_context_memory.confirmation import resolution_problem
    from ai_context_memory.structured_memory import add_pending, apply_candidates

    items = [{"subject": "user", "key": "home_location", "value": "横浜", "evidence": "横浜に住んでいます",
              "updated_at": "2026-12-01T10:00:00+09:00"}]
    text = "来月、大阪に引っ越す予定です。"
    candidate = {"decision": "replace", "subject": "user", "target_key": "home_location", "proposed_key": None,
                 "proposed_value": "大阪", "evidence": text, "old_value_status": "continues", "old_value_evidence": None,
                 "temporal_scope": "future", "reason": "予定", "confirmation_question": "今も横浜に住んでいますか？"}
    updated, changes, _ = apply_candidates(items, [candidate], text, "2026-12-19T10:00:00+09:00")
    assert updated == items
    [held] = changes
    assert held["operation"] == "pending" and held["temporal_scope"] == "future"
    pending, [added] = add_pending([], changes, "2026-12-19T10:00:00+09:00")
    assert added["temporal_scope"] == "future"
    problem = resolution_problem(added, items)
    assert problem and "これからの予定" in problem and "確定できません" in problem
    # 時期の記録が無い保留（MVP20 まで）と、現在と判断された保留は、これまでどおり確認できる
    assert resolution_problem({**added, "temporal_scope": None}, items) is None
    assert resolution_problem({**added, "temporal_scope": "current"}, items) is None


def test_the_scope_survives_saving_loading_and_is_shown(tmp_path):
    from ai_context_memory.cli import format_memory_pending_changes
    from ai_context_memory.structured_memory import load_memory_pending, save_memory_pending

    item = {"id": "p001", "subject": "user", "target_key": "home_location", "target_value": "横浜",
            "target_updated_at": None, "proposed_key": None, "proposed_value": "大阪", "evidence": "来月、大阪に引っ越す予定です。",
            "decision": "replace", "hold_reason": "理由", "reason": None, "confirmation_question": "今も横浜ですか？",
            "status": "unresolved", "created_at": "2026-12-19T10:00:00+09:00", "temporal_scope": "future"}
    path = tmp_path / "pending.json"
    save_memory_pending(path, [item])
    [loaded] = load_memory_pending(path)
    assert loaded["temporal_scope"] == "future"
    lines = format_memory_pending_changes([{**item, "operation": "pending"}])
    assert any("/confirm では確定できません" in line for line in lines)
    assert not any("/confirm p001 で確認できます" in line for line in lines)
