"""MVP21: メンバー ID（記憶の所属の基盤）。誰の記録かを、専用の設定（ACM_MEMBER_ID）だけから決めて会話原文に残す。

Git のユーザー情報などから推測しない。MVP20 までの行には項目が無く、「不明」として「未設定（null）」と区別する。
記憶（従来の記憶・長期状態・作業記憶・判断）は根拠の発言 ID を持つので、メンバーは発言 ID からたどれる。
"""

import json

import pytest

from ai_context_memory import cli, intake, sources
from ai_context_memory.chat import ChatSession


class EchoLLM:
    def complete(self, messages, *context, **kwargs):
        return "はい"


@pytest.mark.parametrize("value, expected", [
    (None, None), ("", None), ("   ", None), ("alice", "alice"), (" bob.k-2_x ", "bob.k-2_x"), ("A" * 64, "A" * 64),
])
def test_member_id_setting_is_validated_and_never_guessed(value, expected):
    assert sources.member_id_from_env(value) == expected


@pytest.mark.parametrize("value", ["-alice", "a b", "アリス", "a/b", "alice@example.com", "A" * 65, "a\tb"])
def test_invalid_member_ids_are_refused(value):
    with pytest.raises(sources.MemberIdError):
        sources.member_id_from_env(value)


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_new_conversation_lines_record_the_member(tmp_path):
    path = tmp_path / "conversation.jsonl"
    ChatSession(EchoLLM(), history_path=path, project="alpha", member_id="alice").send("こんにちは")
    ChatSession(EchoLLM(), history_path=path, project="alpha").send("こんばんは")
    rows = lines(path)
    assert [(r["speaker"], r["member_id"]) for r in rows] == [("user", "alice"), ("assistant", "alice"), ("user", None), ("assistant", None)]
    records = sources.read_conversation(path).records
    assert [(r.member_id, r.member_known, r.problems) for r in records] == [
        ("alice", True, []), ("alice", True, []), (None, True, []), (None, True, []),
    ]


def test_older_lines_without_the_member_are_unknown_not_unset(tmp_path):
    path = tmp_path / "conversation.jsonl"
    old = sources.stamp({"role": "user", "content": "以前の発言"}, session_id="s", seq=1, turn=1, speaker="user",
                        uttered_at="2026-12-01T10:00:00+09:00", recorded_at="2026-12-01T10:00:00+09:00", project="alpha")
    del old["member_id"]  # MVP20 までの形式 2 の行
    broken = {**old, "id": "s.0002", "seq": 2, "member_id": "a b"}
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in (old, broken)), encoding="utf-8")
    log = sources.read_conversation(path)
    first, second = log.records
    assert (first.member_id, first.member_known, first.problems) == (None, False, [])
    assert (second.member_id, second.member_known) == (None, False)
    assert any("member_id" in p for p in second.problems)


def test_imported_user_lines_carry_the_member_as_speaker_id(tmp_path):
    path = tmp_path / "conversation.jsonl"
    ChatSession(EchoLLM(), history_path=path, project="alpha", member_id="alice").send("こんにちは")
    entries, _ = intake.conversation_entries(path)
    assert [(e["speaker"], e.get("speaker_id")) for e in entries] == [("user", "alice"), ("assistant", None)]
    store = tmp_path / "intake"
    assert all(intake.submit(store, entry).ok for entry in entries)
    assert intake.verify(store)["errors"] == []
