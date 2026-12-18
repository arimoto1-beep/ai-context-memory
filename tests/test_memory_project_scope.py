"""MVP20: 従来の記憶（memories.jsonl）のプロジェクトの範囲。

検索の対象は、このセッションのプロジェクトの記憶・全プロジェクト共通として明示された記憶・プロジェクトを確かめられない記憶
（MVP18 までの記憶）。別のプロジェクトの記憶は Python が検索の対象から外す。プロジェクトは推測しない。
"""

import json

import pytest

from ai_context_memory import sources
from ai_context_memory.chat import ChatSession
from ai_context_memory.llm import SYSTEM_PROMPT, format_prompt, format_retrieval_status
from ai_context_memory.memory import (
    SCOPE_GLOBAL,
    SCOPE_INVALID,
    SCOPE_PROJECT,
    SCOPE_UNKNOWN,
    SCOPE_UNSPECIFIED,
    SCOPE_UNVERIFIED,
    load_memories,
    memory_scope,
)

from test_memory import FakeLLM, extraction

LOG_ALPHA = {"text": "ログの保存期間は90日", "origin": "user", "evidence": "ログの保存期間は90日にします。"}
LOG_BETA = {"text": "ログの保存期間は30日", "origin": "user", "evidence": "ログの保存期間は30日にします。"}
PLAN = json.dumps({"needs_memory": True, "queries": ["ログ"]}, ensure_ascii=False)


@pytest.fixture
def paths(tmp_path):
    return tmp_path / "data" / "conversation.jsonl", tmp_path / "data" / "memories.jsonl"


def write_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def utterance(session_id, seq, text, project, speaker="user", with_project=True):
    line = sources.stamp({"role": "user" if speaker == "user" else "assistant", "content": text}, session_id=session_id,
                         seq=seq, turn=seq, speaker=speaker, uttered_at="2026-12-01T10:00:00+09:00",
                         recorded_at="2026-12-01T10:00:00+09:00", project=project)
    if not with_project:
        del line["project"]
    return line


def retrieve(conversation, memory, project, **options):
    session = ChatSession(FakeLLM([], plans=[PLAN]), conversation, memory, project=project, **options)
    return session, session.retrieve("ログは何日保存しますか？")


def texts(result):
    return [m["text"] for m in result.memories]


def test_remember_writes_the_session_project_on_new_lines(paths):
    conversation, memory = paths
    for project in ("alpha", None):
        session = ChatSession(FakeLLM(["はい"], extractions=[extraction(
            {"text": LOG_ALPHA["text"], "evidence": LOG_ALPHA["evidence"]})]), conversation, memory, project=project)
        session.begin_turn()
        session.send(LOG_ALPHA["evidence"])
        session.remember(LOG_ALPHA["evidence"])
    rows = [json.loads(line) for line in memory.read_text(encoding="utf-8").splitlines()]
    assert [r["project"] for r in rows] == ["alpha", None]
    assert all(r["utterance_id"] for r in rows)
    # 読み込みは従来どおり3項目（出典の項目は with_source のときだけ）
    assert load_memories(memory) == [LOG_ALPHA, LOG_ALPHA]
    assert [memory_scope(r) for r in load_memories(memory, with_source=True)] == [
        (SCOPE_PROJECT, "alpha"), (SCOPE_UNSPECIFIED, None)]


def test_other_project_memories_are_not_searched(paths):
    conversation, memory = paths
    write_lines(memory, [{**LOG_ALPHA, "project": "alpha"}, {**LOG_BETA, "project": "beta"}])
    session, alpha = retrieve(conversation, memory, "alpha")
    assert texts(alpha) == [LOG_ALPHA["text"]]
    assert alpha.memory_scope == {"project": "alpha", "searched": 1, "other_projects": 1, "unknown": 0, "shared": 0,
                                  "excluded_unknown": 0, "unverified": 0, "invalid": 0}
    _, beta = retrieve(conversation, memory, "beta")
    assert texts(beta) == [LOG_BETA["text"]]
    # 未指定のセッションは、未指定で作った記憶だけ（どちらのプロジェクトの記憶も検索しない）
    _, unspecified = retrieve(conversation, memory, None)
    assert texts(unspecified) == []
    assert unspecified.status["scopes"][-1] == ("memories", {"result": "none_stored"})


def test_global_memory_is_shared_and_labelled(paths):
    conversation, memory = paths
    shared = {"text": "ログの形式はJSON", "origin": "user", "evidence": "ログの形式はJSONです。", "scope": "global"}
    write_lines(memory, [{**LOG_BETA, "project": "beta"}, shared])
    for project in ("alpha", "beta", None):
        _, result = retrieve(conversation, memory, project)
        assert "ログの形式はJSON" in texts(result)
        assert next(m for m in result.memories if m["text"] == "ログの形式はJSON")["scope"] == "shared"
    prompt = format_prompt([{"role": "user", "content": "q"}], [{**LOG_ALPHA}, {**shared, "scope": "shared"}])
    assert f"- {LOG_ALPHA['text']} (origin: user, evidence: {LOG_ALPHA['evidence']})\n" in prompt
    assert "(origin: user, evidence: ログの形式はJSONです。, scope: shared)" in prompt


def test_legacy_memory_without_project_is_kept_but_not_classified(paths):
    conversation, memory = paths
    write_lines(memory, [LOG_ALPHA])  # MVP18 までの記憶（出典もプロジェクトも無い）
    # I2: プロジェクトを指定したセッションでは、不明の記憶を検索の対象にしない（全プロジェクト共通のように渡さない）
    _, alpha = retrieve(conversation, memory, "alpha")
    assert alpha.memories == []
    assert (alpha.memory_scope["excluded_unknown"], alpha.memory_scope["unknown"], alpha.memory_scope["searched"]) == (1, 0, 0)
    # 対象外にした件数を回答 AI へ示す（記憶が無いことと区別する。判断 d005）
    assert alpha.status["memories_not_searched"] == 1
    assert "memories not searched: 1 (project could not be confirmed)" in format_retrieval_status(alpha.status)
    # 利用者が明示したときだけ対象にし、プロジェクトの記憶と断定しないよう「不明」と示す
    _, asked = retrieve(conversation, memory, "alpha", include_unknown_memories=True)
    assert asked.memories == [{**LOG_ALPHA, "scope": "unknown"}]
    assert (asked.memory_scope["unknown"], asked.memory_scope["excluded_unknown"]) == (1, 0)
    assert "memories_not_searched" not in asked.status
    # 未指定のセッションでは、MVP19 までと同じく検索し、印を付けない（プロジェクトを使わない既存の利用者の互換性）
    _, unspecified = retrieve(conversation, memory, None)
    assert unspecified.memories == [LOG_ALPHA]
    assert "scope: unknown" in SYSTEM_PROMPT and "別のプロジェクトで記録した記憶は検索していません" in SYSTEM_PROMPT
    assert "memories not searched" in SYSTEM_PROMPT


def test_unknown_is_not_treated_as_shared(paths):
    # 「不明」と「全プロジェクト共通」は別の範囲。共通はどのセッションでも検索し、不明はプロジェクトを指定したセッションでは検索しない
    conversation, memory = paths
    shared = {"text": "ログの形式はJSON", "origin": "user", "evidence": "ログの形式はJSONです。", "scope": "global"}
    write_lines(memory, [LOG_ALPHA, shared])
    _, alpha = retrieve(conversation, memory, "alpha")
    assert [(m["text"], m.get("scope")) for m in alpha.memories] == [("ログの形式はJSON", "shared")]
    assert (alpha.memory_scope["shared"], alpha.memory_scope["excluded_unknown"]) == (1, 1)


def test_mvp19_memory_uses_the_recorded_project_of_its_source_utterance(paths):
    conversation, memory = paths
    alpha_line = utterance("s-alpha", 1, LOG_ALPHA["evidence"], "alpha")
    beta_line = utterance("s-beta", 1, LOG_BETA["evidence"], "beta")
    write_lines(conversation, [alpha_line, beta_line])
    write_lines(memory, [{**LOG_ALPHA, "utterance_id": alpha_line["id"]}, {**LOG_BETA, "utterance_id": beta_line["id"]}])
    _, alpha = retrieve(conversation, memory, "alpha")
    assert texts(alpha) == [LOG_ALPHA["text"]] and alpha.memories[0].get("scope") is None
    _, beta = retrieve(conversation, memory, "beta")
    assert texts(beta) == [LOG_BETA["text"]]


@pytest.mark.parametrize(
    "case",
    ["missing_conversation", "unreadable_conversation", "dangling", "assistant_line", "evidence_not_in_source",
     "duplicate_id", "project_field_absent"],
)
@pytest.mark.parametrize("project", ["alpha", "beta", None])
def test_memory_whose_source_cannot_be_verified_is_not_searched(paths, case, project):
    # I2: 出典をたどれない記憶（会話原文を読めない場合を含む）が「不明」になり、どのプロジェクトのセッションからも検索されていた
    conversation, memory = paths
    line = utterance("s-beta", 1, LOG_BETA["evidence"], "beta")
    rows = [line]
    if case == "assistant_line":
        rows = [utterance("s-beta", 1, LOG_BETA["evidence"], "beta", speaker="assistant")]
    elif case == "evidence_not_in_source":
        rows = [utterance("s-beta", 1, "別の発言です。", "beta")]
    elif case == "duplicate_id":
        rows = [line, line]
    elif case == "project_field_absent":
        rows = [utterance("s-beta", 1, LOG_BETA["evidence"], "beta", with_project=False)]
    if case == "unreadable_conversation":
        conversation.parent.mkdir(parents=True, exist_ok=True)
        conversation.write_bytes(b"\xff\xfe broken")
    elif case != "missing_conversation":
        write_lines(conversation, rows)
    uid = "nowhere.0001" if case == "dangling" else rows[0]["id"]
    write_lines(memory, [{**LOG_BETA, "utterance_id": uid}])
    # 推測でどれかのプロジェクトに分類せず、全プロジェクト共通のようにも渡さない。明示しても対象にしない
    session, result = retrieve(conversation, memory, project, include_unknown_memories=True)
    assert result.memories == []
    assert result.memory_scope["unverified"] == 1 and result.status["memories_not_searched"] == 1
    assert session.memory_scopes == [(SCOPE_UNVERIFIED, None)]
    assert bool(session.memory_source_problem) == (case in ("missing_conversation", "unreadable_conversation"))


def test_scope_values_are_classified_without_guessing():
    # 受付（intake）の記録と同じ形（scope: project ＋ project）は、そのプロジェクトの記憶
    assert memory_scope({"scope": "project", "project": "alpha"}) == (SCOPE_PROJECT, "alpha")
    assert memory_scope({"scope": "global"}) == (SCOPE_GLOBAL, None)
    assert memory_scope({"scope": "global", "project": None}) == (SCOPE_GLOBAL, None)
    assert memory_scope({"scope": None, "project": "alpha"}) == (SCOPE_PROJECT, "alpha")
    assert memory_scope({}) == (SCOPE_UNKNOWN, None)
    assert memory_scope({"utterance_id": "s.0001"}) == (SCOPE_UNVERIFIED, None)
    # 形が不正な値は、読み替えず「不正」にする（不明や共通にしない）
    for row in ({"scope": "team"}, {"scope": "shared"}, {"project": 3}, {"project": ""}, {"project": " alpha"},
                {"scope": "project"}, {"scope": "project", "project": None}, {"scope": "global", "project": "alpha"}):
        assert memory_scope(row) == (SCOPE_INVALID, None), row


@pytest.mark.parametrize("project", ["alpha", "beta", None])
def test_invalid_scope_is_searched_nowhere(paths, project):
    # I2: 形が不正な行が「不明」になり、どのプロジェクトのセッションからも検索されていた
    conversation, memory = paths
    write_lines(memory, [{**LOG_ALPHA, "scope": "team", "project": "alpha"}, {**LOG_BETA, "project": ""}])
    _, result = retrieve(conversation, memory, project, include_unknown_memories=True)
    assert result.memories == [] and result.memory_scope["invalid"] == 2


def test_intake_shaped_line_stays_in_its_project(paths):
    conversation, memory = paths
    write_lines(memory, [{**LOG_ALPHA, "scope": "project", "project": "alpha"}])
    assert texts(retrieve(conversation, memory, "alpha")[1]) == [LOG_ALPHA["text"]]
    assert texts(retrieve(conversation, memory, "beta")[1]) == []


def test_same_text_in_another_project_is_still_saved(paths):
    conversation, memory = paths
    write_lines(memory, [{**LOG_ALPHA, "project": "alpha"}])
    session = ChatSession(FakeLLM(["はい"], extractions=[extraction(
        {"text": LOG_ALPHA["text"], "evidence": LOG_ALPHA["evidence"]})]), conversation, memory, project="beta")
    session.begin_turn()
    session.send(LOG_ALPHA["evidence"])
    saved, _ = session.remember(LOG_ALPHA["evidence"])
    # MVP19 までは本文だけで重複とし、別のプロジェクトにある同じ本文の記憶を保存しなかった
    assert saved == [LOG_ALPHA]
    session2 = ChatSession(FakeLLM(["はい"], extractions=[extraction(
        {"text": LOG_ALPHA["text"], "evidence": LOG_ALPHA["evidence"]})]), conversation, memory, project="beta")
    session2.begin_turn()
    session2.send(LOG_ALPHA["evidence"])
    assert session2.remember(LOG_ALPHA["evidence"])[0] == []  # 同じプロジェクトでは従来どおり重複


def test_memory_saved_in_this_session_is_searched_with_its_project(paths):
    conversation, memory = paths
    write_lines(memory, [{**LOG_BETA, "project": "beta"}])
    session = ChatSession(FakeLLM(["はい"], extractions=[extraction(
        {"text": LOG_ALPHA["text"], "evidence": LOG_ALPHA["evidence"]})], plans=[PLAN]), conversation, memory, project="alpha")
    session.begin_turn()
    session.send(LOG_ALPHA["evidence"])
    session.remember(LOG_ALPHA["evidence"])
    assert texts(session.retrieve("ログは？")) == [LOG_ALPHA["text"]]
