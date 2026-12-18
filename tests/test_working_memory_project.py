"""MVP21: 作業記憶のプロジェクトごとの保存。別のプロジェクトのセッションの作業記憶を、どの AI の入力にも渡さない。

MVP20 の評価で、beta のセッションの回答 AI・検索プランナー・作業記憶の抽出 AI に、alpha のセッションで登録した作業記憶
（「検証環境だけ」）が渡り、実 AI の beta の回答の多くがそれに触れていた。作業記憶はプロジェクトに属するものとして、
プロジェクトを指定したセッションは、プロジェクトごとのファイルを読み書きする。所属の記録が無い作業記憶（MVP20 までの
working_memory.json）は、プロジェクトを指定したセッションでは使わない。
"""

import json

import pytest

from ai_context_memory import audit, cli
from ai_context_memory.chat import ChatSession
from ai_context_memory.working_memory import (
    WorkingMemoryError,
    load_working_memory,
    project_file_key,
    project_working_memory_paths,
)

ALPHA_TEXT = "今回の作業では、検証環境だけを対象にします。"
BETA_TEXT = "今回の作業では、本番環境の移行を対象にします。"
NO_SEARCH = json.dumps({"needs_memory": False, "queries": [], "attributes": [], "needs_long_term_memory_history": False,
                        "memory_history_queries": [], "needs_working_memory_history": False, "history_queries": []})


class CapturingLLM:
    """すべての AI の役割の入力を記録する偽物。作業記憶の抽出は、発言に応じた候補を返す。"""

    def __init__(self, working=None):
        self.working = working or {}
        self.inputs = []  # (役割, 入力の文字列)

    def _seen(self, role, *values):
        self.inputs.append((role, json.dumps(values, ensure_ascii=False, default=str)))

    def plan_search(self, user_text, previous_queries=(), working_memory=None, attribute_list=None):
        self._seen("planner", user_text, previous_queries, working_memory, attribute_list)
        return NO_SEARCH

    def complete(self, messages, *context, **kwargs):
        self._seen("answer", messages, context, kwargs)
        return "承知しました。"

    def extract_memories(self, user_text):
        self._seen("memory_extractor", user_text)
        return "[]"

    def extract_working_memory(self, user_text, working_memory):
        self._seen("working_memory_extractor", user_text, working_memory)
        return json.dumps(self.working.get(user_text, []), ensure_ascii=False)

    def extract_structured_memory(self, user_text, items, view=None):
        self._seen("state_extractor", user_text, items, view)
        return "[]"

    def extract_decisions(self, user_text, context, recent_texts):
        self._seen("decision_extractor", user_text, context, recent_texts)
        return "[]"


def add(field, text, evidence):
    return {"operation": "add", "field": field, "text": text, "evidence": evidence}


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
        "decision_path": data / "decisions.jsonl",
    }


def talk(paths, project, text, llm):
    session = ChatSession(llm, **paths, project=project)
    out = []
    cli.normal_turn(session, text, out.append)
    return session, out


def test_project_file_names_keep_projects_apart():
    # 大文字と小文字を区別しないファイルシステムでも、別のプロジェクトは別のファイル（判断 d009：名前をそのまま使う）
    assert project_file_key("Alpha") != project_file_key("alpha")
    assert project_file_key("alpha") == project_file_key("alpha")
    assert project_file_key("プロジェクト甲").startswith("project.")  # 英数字の無い名前も、ハッシュで区別する
    assert project_file_key("プロジェクト甲") != project_file_key("プロジェクト乙")
    current, history = project_working_memory_paths("data/working_memory.json", "data/working_memory_history.jsonl", "alpha")
    assert current.name.startswith("working_memory.project.alpha.") and current.suffix == ".json"
    assert history.name.startswith("working_memory_history.project.alpha.") and history.suffix == ".jsonl"
    assert current.parent == history.parent  # 同じディレクトリ（書き込みのロックも同じ）


def test_working_memory_of_one_project_is_not_given_to_any_ai_role_of_another(paths):
    talk(paths, "alpha", ALPHA_TEXT, CapturingLLM({ALPHA_TEXT: [add("scope", "検証環境だけ", "検証環境だけを対象にします。")]}))
    alpha_file, alpha_history = project_working_memory_paths(paths["working_memory_path"], paths["working_memory_history_path"], "alpha")
    assert load_working_memory(alpha_file, project="alpha")["scope"][0]["text"] == "検証環境だけ"
    assert json.loads(alpha_history.read_text(encoding="utf-8").splitlines()[0])["project"] == "alpha"
    # 所属の記録が無いファイルには書かない
    assert not paths["working_memory_path"].exists() and not paths["working_memory_history_path"].exists()

    # 検索プランナーが呼ばれるよう、beta の記憶を1件置く（検索の対象が無いと、プランナーは呼ばれない）
    with open(paths["memory_path"], "a", encoding="utf-8") as f:
        f.write(json.dumps({"text": "ユーザーは移行の担当", "origin": "user", "evidence": "移行の担当です。", "project": "beta"},
                           ensure_ascii=False) + "\n")
    llm = CapturingLLM({BETA_TEXT: [add("scope", "本番環境の移行", "本番環境の移行を対象にします。")]})
    session, _ = talk(paths, "beta", BETA_TEXT, llm)
    roles = {role for role, _ in llm.inputs}
    assert {"planner", "answer", "working_memory_extractor"} <= roles
    assert not [role for role, text in llm.inputs if "検証環境" in text]
    assert session.working_memory["scope"] == [{"text": "本番環境の移行", "evidence": "本番環境の移行を対象にします。"}]

    # alpha に戻ると、alpha の作業記憶だけがある
    llm = CapturingLLM()
    session, _ = talk(paths, "alpha", "続けます。", llm)
    assert [i["text"] for i in session.working_memory["scope"]] == ["検証環境だけ"]
    assert not [role for role, text in llm.inputs if "本番環境の移行" in text]


def test_unscoped_working_memory_is_not_used_in_project_sessions_but_still_in_unspecified_ones(paths):
    paths["working_memory_path"].parent.mkdir(parents=True)
    legacy = {"mission": [], "scope": [{"text": "以前の作業の範囲", "evidence": "以前の作業の範囲です。"}], "acceptance_criteria": []}
    paths["working_memory_path"].write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")
    before = paths["working_memory_path"].read_bytes()

    llm = CapturingLLM()
    session, _ = talk(paths, "alpha", "こんにちは。", llm)
    assert session.unscoped_working_memory_count == 1
    assert not [role for role, text in llm.inputs if "以前の作業の範囲" in text]
    assert cli.working_memory_scope_lines(session)[0].startswith("  対象外: 所属の記録が無い作業記憶 1 項目")

    # プロジェクト未指定のセッションは、これまでどおり使う（MVP20 までと同じ）
    llm = CapturingLLM()
    session, _ = talk(paths, None, "こんにちは。", llm)
    assert session.working_memory["scope"][0]["text"] == "以前の作業の範囲"
    assert any("以前の作業の範囲" in text for role, text in llm.inputs if role == "answer")
    assert cli.working_memory_scope_lines(session) == []
    assert paths["working_memory_path"].read_bytes() == before  # 既存のファイルは書き換えない


def test_a_project_file_holding_another_project_is_refused(paths):
    alpha_file, _ = project_working_memory_paths(paths["working_memory_path"], None, "alpha")
    alpha_file.parent.mkdir(parents=True)
    alpha_file.write_text(json.dumps({"project": "beta", "mission": [], "scope": [], "acceptance_criteria": []}), encoding="utf-8")
    with pytest.raises(WorkingMemoryError, match="プロジェクトが一致しません"):
        ChatSession(CapturingLLM(), **paths, project="alpha")
    # プロジェクトの項目の無いファイルも、プロジェクトのファイルとしては読まない
    alpha_file.write_text(json.dumps({"mission": [], "scope": [], "acceptance_criteria": []}), encoding="utf-8")
    with pytest.raises(WorkingMemoryError):
        load_working_memory(alpha_file, project="alpha")
    # 逆に、プロジェクトのファイルを、所属の記録が無い作業記憶としては読まない
    alpha_file.write_text(json.dumps({"project": "alpha", "mission": [], "scope": [], "acceptance_criteria": []}), encoding="utf-8")
    with pytest.raises(WorkingMemoryError):
        load_working_memory(alpha_file)


def test_unreadable_unscoped_working_memory_is_reported_and_not_used(paths):
    paths["working_memory_path"].parent.mkdir(parents=True)
    paths["working_memory_path"].write_text("{壊れた", encoding="utf-8")
    session = ChatSession(CapturingLLM(), **paths, project="alpha")
    assert session.unscoped_working_memory_count is None
    assert "[警告]" in cli.working_memory_scope_lines(session)[0]


def test_audit_checks_project_working_memory_files(paths):
    talk(paths, "alpha", ALPHA_TEXT, CapturingLLM({ALPHA_TEXT: [add("scope", "検証環境だけ", "検証環境だけを対象にします。")]}))
    store = paths["working_memory_path"].parent
    report = audit.audit(audit.paths_in(store))
    assert report["summary"]["error"] == 0
    assert report["links"]["working_memory"] == {audit.LINK_VERIFIED: 1}
    assert report["links"]["working_memory_history"] == {audit.LINK_VERIFIED: 1}
    # ファイル名のプロジェクトと、中のプロジェクトが食い違うファイル（置き違い）は、不整合として報告する
    alpha_file, _ = project_working_memory_paths(paths["working_memory_path"], None, "alpha")
    misplaced, _ = project_working_memory_paths(paths["working_memory_path"], None, "beta")
    misplaced.write_bytes(alpha_file.read_bytes())
    report = audit.audit(audit.paths_in(store))
    assert any(f["check"] == "project" and f["severity"] == audit.SEVERITY_ERROR for f in report["findings"])
