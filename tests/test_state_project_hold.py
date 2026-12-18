"""MVP20（独立レビュー S2）: 別のプロジェクトのセッションで登録した長期状態の値を、確認なしに置き換えない（暫定の安全策）。

長期状態にはプロジェクトの欄が無い。現在値を登録したセッションのプロジェクトは、変更履歴の発言 ID から会話原文でたどる。
"""

import json

import pytest

from ai_context_memory.chat import ChatSession
from ai_context_memory.structured_memory import load_memory_pending, load_memory_state

from test_structured_memory import replacement

ADD_TEXT = "ログの保存期間は90日です。"
REPLACE_TEXT = "ログの保存期間は90日をやめて30日にします。"
ADD = {"decision": "coexist", "subject": "user", "target_key": None, "proposed_key": "log_retention", "proposed_value": "90日",
       "evidence": ADD_TEXT, "old_value_status": None, "old_value_evidence": None, "temporal_scope": "current",
       "reason": "新しい属性です。", "confirmation_question": None}
REPLACE = replacement("log_retention", "30日", REPLACE_TEXT, REPLACE_TEXT)


class StateLLM:
    def __init__(self, *candidates):
        self.outputs = [json.dumps([c], ensure_ascii=False) for c in candidates]

    def complete(self, messages, *context):
        return "はい"

    def extract_structured_memory(self, user_text, items, view=None):
        return self.outputs.pop(0)


@pytest.fixture
def files(tmp_path):
    return {"history_path": tmp_path / "conversation.jsonl", "memory_state_path": tmp_path / "state.json",
            "memory_history_path": tmp_path / "history.jsonl", "memory_pending_path": tmp_path / "pending.json"}


def say(files, project, text, candidate):
    """1ターン（会話原文への保存 → 長期状態の抽出）。(変更, 警告)。"""
    session = ChatSession(StateLLM(candidate), project=project, **files)
    session.begin_turn()
    session.send(text)
    return session.update_memory_state(text)


def value(files):
    return load_memory_state(files["memory_state_path"])[0]["value"]


@pytest.mark.parametrize("registered, replacing, replaced", [
    ("alpha", "alpha", True),  # 同じプロジェクト：従来どおり
    (None, None, True),  # 未指定どうし：従来どおり
    ("alpha", "beta", False),  # 別のプロジェクト：保留
    ("alpha", None, False),  # プロジェクトの値を、未指定のセッションから：保留
    (None, "beta", False),  # 未指定の値を、プロジェクトのセッションから：保留
])
def test_replace_across_projects_is_held(files, registered, replacing, replaced):
    changes, _ = say(files, registered, ADD_TEXT, ADD)
    assert [c["operation"] for c in changes] == ["add"]
    changes, _ = say(files, replacing, REPLACE_TEXT, REPLACE)
    if replaced:
        assert [c["operation"] for c in changes] == ["replace"] and value(files) == "30日"
        return
    assert [c["operation"] for c in changes] == ["pending"] and value(files) == "90日"
    pending = load_memory_pending(files["memory_pending_path"])
    assert len(pending) == 1 and "自動では置き換えません" in pending[0]["hold_reason"]
    where = "プロジェクト未指定" if registered is None else f"プロジェクト「{registered}」"
    assert where in pending[0]["hold_reason"]
    # 変更履歴に置き換えのイベントは無い
    events = [json.loads(line) for line in files["memory_history_path"].read_text(encoding="utf-8").splitlines()]
    assert [e["operation"] for e in events] == ["add"]


def legacy_state(files):
    """MVP18 までの値：変更履歴に発言 ID が無く、登録したセッションのプロジェクトをたどれない。"""
    files["memory_state_path"].write_text(json.dumps({"items": [
        {"subject": "user", "key": "log_retention", "value": "90日", "evidence": ADD_TEXT, "updated_at": "2026-10-01T10:00:00+09:00"}
    ]}, ensure_ascii=False), encoding="utf-8")
    files["memory_history_path"].write_text(json.dumps(
        {"timestamp": "2026-10-01T10:00:00+09:00", "operation": "add", "subject": "user", "key": "log_retention",
         "value": "90日", "evidence": ADD_TEXT}, ensure_ascii=False) + "\n", encoding="utf-8")


def test_untraceable_value_is_held_in_a_project_session(files):
    legacy_state(files)
    changes, _ = say(files, "beta", REPLACE_TEXT, REPLACE)
    assert [c["operation"] for c in changes] == ["pending"] and value(files) == "90日"
    assert "確かめられない" in load_memory_pending(files["memory_pending_path"])[0]["hold_reason"]


def test_untraceable_value_is_replaced_in_an_unspecified_session_as_before(files):
    # プロジェクトを使わない既存の利用者の動作は変えない（残る限界：MVP18 までにプロジェクトを指定して登録した値も置き換えられる）
    legacy_state(files)
    changes, _ = say(files, None, REPLACE_TEXT, REPLACE)
    assert [c["operation"] for c in changes] == ["replace"] and value(files) == "30日"


@pytest.mark.parametrize("damage", ["conversation_missing", "conversation_unreadable", "history_unreadable"])
def test_unreadable_sources_hold_the_replace_in_a_project_session(files, damage):
    say(files, "alpha", ADD_TEXT, ADD)
    if damage == "conversation_missing":
        files["history_path"].unlink()
    elif damage == "conversation_unreadable":
        files["history_path"].write_bytes(b"\xff\xfe")
    else:
        files["memory_history_path"].write_text("{broken\n", encoding="utf-8")
    session = ChatSession(StateLLM(REPLACE), project="alpha", **{**files, "history_path": None})
    session.begin_turn()
    changes, _ = session.update_memory_state(REPLACE_TEXT)
    assert [c["operation"] for c in changes] == ["pending"] and value(files) == "90日"


def test_value_registered_in_this_session_can_be_replaced(files):
    session = ChatSession(StateLLM(ADD, REPLACE), project="alpha", **files)
    for text in (ADD_TEXT, REPLACE_TEXT):
        session.begin_turn()
        session.send(text)
        changes, _ = session.update_memory_state(text)
    assert [c["operation"] for c in changes] == ["replace"] and value(files) == "30日"
