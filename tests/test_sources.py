"""MVP19: 会話原文の出典の項目（sources.py）と、記憶からの参照。"""

import json

from ai_context_memory import cli, sources
from ai_context_memory.chat import ChatSession
from ai_context_memory.decisions import load_state
from ai_context_memory.history import append_history, load_history
from ai_context_memory.memory import load_memories
from ai_context_memory.structured_memory import load_memory_history, load_memory_pending
from ai_context_memory.working_memory import project_working_memory_paths

import pytest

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

PEAR_TEXT = "私の好きな果物は梨です。今回は商用環境だけを対象にします。"
APPLE_TEXT = "今はりんごが好きです。"


def structured(decision, evidence, **fields):
    return {
        "decision": decision,
        "subject": "user",
        "target_key": None,
        "proposed_key": None,
        "proposed_value": None,
        "evidence": evidence,
        "old_value_status": None,
        "old_value_evidence": None,
        "temporal_scope": "current",
        "reason": "理由",
        "confirmation_question": None,
        **fields,
    }


def decision_candidate(**fields):
    base = {
        "operation": "add",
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


class FakeLLM:
    """各層の抽出の出力を、ターンごとに順に返す。"""

    def __init__(self, turns):
        self.turns = list(turns)
        self.current = {}

    def complete(self, messages, *context):
        self.current = self.turns.pop(0) if self.turns else {}
        return "応答です"

    def plan_search(self, *args, **kwargs):
        return NO_SEARCH

    def extract_memories(self, user_text):
        return json.dumps(self.current.get("memories", []), ensure_ascii=False)

    def extract_structured_memory(self, user_text, items, view=None):
        return json.dumps(self.current.get("structured", []), ensure_ascii=False)

    def extract_working_memory(self, user_text, working_memory):
        return json.dumps(self.current.get("working", []), ensure_ascii=False)

    def extract_decisions(self, user_text, context, recent_texts):
        return json.dumps(self.current.get("decisions", []), ensure_ascii=False)


TURNS = [
    {
        "memories": [{"text": "ユーザーの好きな果物は梨", "evidence": "私の好きな果物は梨です。"}],
        "structured": [structured("coexist", "私の好きな果物は梨です。", proposed_key="favorite_fruit", proposed_value="梨")],
        "working": [{"operation": "add", "field": "scope", "text": "商用環境", "evidence": "商用環境だけを対象にします"}],
        "decisions": [
            decision_candidate(
                statement="今回は商用環境だけを対象にする",
                evidence="今回は商用環境だけを対象にします。",
                targets=["商用環境"],
                effective_text="今回は",
            )
        ],
    },
    {
        # 既存の値の終了を述べていない置き換え → 保留になる
        "structured": [
            structured(
                "replace",
                APPLE_TEXT,
                target_key="favorite_fruit",
                proposed_value="りんご",
                old_value_status="ended",
                old_value_evidence="今は",
                confirmation_question="梨は今も好きですか？",
            )
        ],
    },
]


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


def run_cli(session, inputs):
    queue = list(inputs)
    outputs = []

    def input_fn(_prompt):
        if not queue:
            raise EOFError
        return queue.pop(0)

    cli.run(session, input_fn, outputs.append)
    return outputs


def raw_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def talk(paths, project="alpha", turns=TURNS, texts=(PEAR_TEXT, APPLE_TEXT)):
    session = ChatSession(FakeLLM(turns), **paths, project=project)
    run_cli(session, [*texts, "exit"])
    return session


# --- 会話原文の出典の項目 ---


def test_new_lines_carry_source_metadata(paths):
    session = talk(paths)
    lines = raw_lines(paths["history_path"])
    assert [(l["role"], l["speaker"], l["turn"], l["seq"]) for l in lines] == [
        ("user", "user", 1, 1),
        ("assistant", "assistant", 1, 2),
        ("user", "user", 2, 3),
        ("assistant", "assistant", 2, 4),
    ]
    for line in lines:
        assert line["session_id"] == session.session_id
        assert line["id"] == f"{session.session_id}.{line['seq']:04d}"
        assert line["project"] == "alpha"
        assert line["source"] == "cli"
        assert line["record_format"] == 2
        # 発言日時と記録日時はどちらもタイムゾーンつき（出来事の時期の項目は持たない）
        assert sources.parse_time(line["uttered_at"]) and sources.parse_time(line["recorded_at"])
        assert "event_time" not in line
    # 回答 AI へ渡すメッセージには出典の項目を入れない
    assert session.messages[0] == {"role": "user", "content": PEAR_TEXT}


def test_unspecified_project_is_recorded_as_null_not_guessed(paths):
    talk(paths, project=None)
    assert {l["project"] for l in raw_lines(paths["history_path"])} == {None}


def test_session_ids_differ_between_sessions(paths):
    first = talk(paths, turns=[{}], texts=("こんにちは",))
    second = talk(paths, turns=[{}], texts=("こんにちは",))
    assert first.session_id != second.session_id
    ids = [l["id"] for l in raw_lines(paths["history_path"])]
    assert len(ids) == len(set(ids)) == 4


def test_old_and_new_lines_are_both_read(paths):
    path = paths["history_path"]
    path.parent.mkdir(parents=True)
    path.write_text('{"role": "user", "content": "古い発言"}\n{"role": "assistant", "content": "古い応答"}\n', encoding="utf-8")
    talk(paths, turns=[{}], texts=("新しい発言",))
    # 回答 AI 向けの読み込みは従来どおり role / content だけ
    assert [m["content"] for m in load_history(path)] == ["古い発言", "古い応答", "新しい発言", "応答です"]
    log = sources.read_conversation(path)
    old, new = log.records[0], log.records[2]
    assert old.record_format == 1
    # 古い行の出典は不明のまま（推測で補わない）
    assert (old.id, old.session_id, old.turn, old.uttered_at, old.recorded_at, old.project, old.source) == (None,) * 7
    assert old.project_known is False
    assert old.effective_speaker == "user" and log.records[1].effective_speaker is None
    assert new.record_format == 2 and new.id and new.project == "alpha" and new.project_known
    # 既存の行は書き換えない
    assert path.read_text(encoding="utf-8").startswith('{"role": "user", "content": "古い発言"}\n{"role": "assistant", "content": "古い応答"}\n')


def test_reader_reports_problems_without_stopping(tmp_path):
    path = tmp_path / "c.jsonl"
    good = sources.stamp(
        {"role": "user", "content": "a"},
        session_id="s",
        seq=1,
        turn=1,
        speaker="user",
        uttered_at="2026-12-01T10:00:00+09:00",
        recorded_at="2026-12-01T10:00:01+09:00",
        project=None,
    )
    naive = {**good, "id": "s.0002", "seq": 2, "uttered_at": "2026-12-01T10:00:00"}
    path.write_text(
        json.dumps(good) + "\n{broken\n" + json.dumps(naive) + '\n{"role": "x"}\n{"role": "user", "content": "末尾"}',
        encoding="utf-8",
    )
    log = sources.read_conversation(path)
    assert [r.content for r in log.records] == ["a", "a", "末尾"]
    assert {p["kind"] for p in log.problems} == {"broken_json", "invalid_metadata", "invalid_record"}
    # タイムゾーンの無い日時は使わない（推測で補わない）
    assert log.records[1].uttered_at is None
    assert log.incomplete_tail is True
    assert sources.read_conversation(tmp_path / "none.jsonl").exists is False


def test_find_candidates_distinguishes_ambiguous_matches():
    def rec(line, content, role="user", session=None):
        return sources.ConversationRecord(line=line, role=role, content=content, record_format=1, session_id=session)

    records = [
        rec(1, "梨が好きです。"),
        rec(2, "梨が好きです。", session="b"),
        rec(3, "以前は梨が好きです。と言いました"),
        rec(4, "りんごが好きです。"),
        rec(5, "りんごが好きです。", role="assistant"),
    ]
    assert sources.find_candidates(records, "みかん")[0] == sources.MATCH_NONE
    kind, found = sources.find_candidates(records, "りんごが好き")
    assert kind == sources.MATCH_UNIQUE and [r.line for r in found] == [4]  # assistant の行は根拠にしない
    assert sources.find_candidates(records[:2], "梨が好き")[0] == sources.MATCH_SAME_TEXT
    assert sources.find_candidates(records, "梨が好き")[0] == sources.MATCH_MULTIPLE
    assert sources.find_candidates(records, "  ")[0] == sources.MATCH_NONE


# --- 記憶からの参照 ---


def test_memories_of_a_turn_refer_to_the_saved_utterance(paths):
    talk(paths)
    lines = raw_lines(paths["history_path"])
    first, second = lines[0]["id"], lines[2]["id"]
    assert raw_lines(paths["memory_path"])[0]["utterance_id"] == first
    assert load_memories(paths["memory_path"]) == [
        {"text": "ユーザーの好きな果物は梨", "origin": "user", "evidence": "私の好きな果物は梨です。"}
    ]
    assert load_memory_history(paths["memory_history_path"])[0]["utterance_id"] == first
    # プロジェクトを指定したセッションの作業記憶は、プロジェクトごとのファイル（MVP21）
    working_path, working_history_path = project_working_memory_paths(
        paths["working_memory_path"], paths["working_memory_history_path"], "alpha"
    )
    assert raw_lines(working_history_path)[0]["utterance_id"] == first
    assert raw_lines(working_history_path)[0]["project"] == "alpha"
    assert not paths["working_memory_history_path"].exists() and not paths["working_memory_path"].exists()
    [pending] = load_memory_pending(paths["memory_pending_path"])
    assert pending["utterance_id"] == second
    [decision] = load_state(paths["decision_path"])["decisions"].values()
    assert decision["utterance_id"] == first
    # 現在値・作業記憶の現在のファイルの形式は変えない（根拠は変更履歴からたどる）
    state = json.loads(paths["memory_state_path"].read_text(encoding="utf-8"))
    assert "utterance_id" not in state["items"][0]
    working = json.loads(working_path.read_text(encoding="utf-8"))
    assert "utterance_id" not in working["scope"][0] and working["project"] == "alpha"


def test_no_reference_when_the_utterance_was_not_saved(paths):
    """会話原文へ保存しない設定では、存在しない発言を参照しない。"""
    no_history = {**paths, "history_path": None}
    talk(no_history, turns=TURNS[:1], texts=(PEAR_TEXT,))
    assert "utterance_id" not in raw_lines(paths["memory_path"])[0]
    assert "utterance_id" not in load_memory_history(paths["memory_history_path"])[0]
    [decision] = load_state(paths["decision_path"])["decisions"].values()
    assert decision["utterance_id"] is None


def test_failed_conversation_write_does_not_create_memories(paths, monkeypatch):
    """会話原文へ書けなかった発言からは、記憶を作らない（根拠の無い記憶を作らないため）。"""
    from ai_context_memory import chat as chat_module
    from ai_context_memory.history import HistoryError

    def fail(path, messages):
        raise HistoryError("書けません")

    monkeypatch.setattr(chat_module, "append_history", fail)
    talk(paths, turns=TURNS[:1], texts=(PEAR_TEXT,))
    assert not paths["memory_path"].exists()
    assert not paths["decision_path"].exists() or load_state(paths["decision_path"])["decisions"] == {}


def test_legacy_lines_without_metadata_are_still_appendable(tmp_path):
    """append_history は渡された行をそのまま書く（出典の項目を付けるのは ChatSession）。"""
    path = tmp_path / "c.jsonl"
    append_history(path, [{"role": "user", "content": "x"}])
    assert raw_lines(path) == [{"role": "user", "content": "x"}]


def test_reopened_pending_keeps_the_source_utterance_id():
    # 確定の取り消しで作り直す保留は同じ発言のものなので、発言 ID を引き継ぐ。元に無ければ付けない
    from ai_context_memory.revert import _reopened_pending

    revert = {"target_confirmation_id": "c001", "revert_id": "r001"}
    original = {"id": "p001", "subject": "user", "evidence": "毎朝コーヒーを飲んでいます。", "created_at": "2026-12-16T10:00:00+09:00",
                "utterance_id": "20261216T100000-aaaaaaaaaaaa.0001"}
    reopened = _reopened_pending(revert, original, None, 2, "2026-12-16T11:00:00+09:00")
    assert reopened["id"] == "p002" and reopened["utterance_id"] == original["utterance_id"]
    legacy = {k: v for k, v in original.items() if k != "utterance_id"}
    assert "utterance_id" not in _reopened_pending(revert, legacy, None, 2, "2026-12-16T11:00:00+09:00")
