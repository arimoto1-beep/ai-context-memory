import io
import os
from pathlib import Path

import pytest

from ai_context_memory.chat import ChatSession
from ai_context_memory import cli
from ai_context_memory.cli import run
from ai_context_memory.history import load_history
from ai_context_memory.llm import LLMError


class EchoLLM:
    def complete(self, messages, memories=(), working_memory=None, history_events=(), *context):
        return f"echo: {messages[-1]['content']}"


class FailingLLM:
    def complete(self, messages, memories=(), working_memory=None, history_events=(), *context):
        raise LLMError("接続できません")


def run_cli(llm, inputs, history_path=None):
    """inputsを順に入力として与え、(出力行のリスト, セッション) を返す。"""
    it = iter(inputs)

    def input_fn(prompt):
        value = next(it)
        if isinstance(value, BaseException):
            raise value
        return value

    outputs = []
    session = ChatSession(llm, history_path)
    run(session, input_fn=input_fn, output_fn=outputs.append)
    return outputs, session


@pytest.mark.parametrize("command", ["exit", "quit", "EXIT", "  quit  "])
def test_exit_commands_end_the_loop_without_calling_llm(command):
    outputs, session = run_cli(EchoLLM(), [command])

    assert session.messages == []
    assert outputs[-1] == "終了します。"


def test_reply_is_printed():
    outputs, _ = run_cli(EchoLLM(), ["こんにちは", "exit"])

    assert "\nAI> echo: こんにちは" in outputs


def test_empty_input_is_skipped():
    _, session = run_cli(EchoLLM(), ["", "   ", "exit"])

    assert session.messages == []


@pytest.mark.parametrize("interrupt", [EOFError(), KeyboardInterrupt()])
def test_eof_and_ctrl_c_at_prompt_end_the_loop(interrupt):
    outputs, _ = run_cli(EchoLLM(), [interrupt])

    assert outputs[-1] == "終了します。"


def test_llm_error_is_shown_and_loop_continues():
    outputs, session = run_cli(FailingLLM(), ["こんにちは", "もう一度", "exit"])

    assert outputs.count("[エラー] 接続できません") == 2
    assert session.messages == []


def test_exit_command_is_not_saved_to_history(tmp_path):
    path = tmp_path / "conversation.jsonl"

    run_cli(EchoLLM(), ["こんにちは", "exit"], path)

    assert load_history(path) == [
        {"role": "user", "content": "こんにちは"},
        {"role": "assistant", "content": "echo: こんにちは"},
    ]


def test_restart_starts_a_new_conversation_and_keeps_saved_history(tmp_path):
    path = tmp_path / "conversation.jsonl"
    run_cli(EchoLLM(), ["私の名前はテスト太郎です", "exit"], path)

    _, session = run_cli(EchoLLM(), ["前回私が名乗った名前は？", "exit"], path)

    # 再起動前の会話は現在の会話履歴へ戻さない（MVP3）
    assert [m["content"] for m in session.messages] == [
        "前回私が名乗った名前は？",
        "echo: 前回私が名乗った名前は？",
    ]
    # 原文は証拠としてすべて残る
    assert [m["content"] for m in load_history(path)] == [
        "私の名前はテスト太郎です",
        "echo: 私の名前はテスト太郎です",
        "前回私が名乗った名前は？",
        "echo: 前回私が名乗った名前は？",
    ]


def test_save_failure_shows_reply_and_error_and_loop_continues(tmp_path):
    # 親が通常ファイルなのでディレクトリを作れず、保存に失敗する
    blocker = tmp_path / "data"
    blocker.write_text("", encoding="utf-8")

    outputs, session = run_cli(
        EchoLLM(), ["こんにちは", "exit"], blocker / "conversation.jsonl"
    )

    assert "\nAI> echo: こんにちは" in outputs
    assert any(o.startswith("[エラー] 会話履歴を保存できませんでした") for o in outputs)
    assert outputs[-1] == "終了します。"
    assert len(session.messages) == 2


class FakeStdin(io.StringIO):
    def reconfigure(self, **kwargs):
        pass


@pytest.fixture
def main_env(tmp_path, monkeypatch):
    """main() を実データ領域にも実際の claude にも触れさせずに動かす。"""
    path = tmp_path / "memories.jsonl"
    monkeypatch.setenv("ACM_HISTORY_FILE", str(tmp_path / "conversation.jsonl"))
    monkeypatch.setenv("ACM_MEMORY_FILE", str(path))
    monkeypatch.setenv("ACM_WORKING_MEMORY_FILE", str(tmp_path / "working_memory.json"))
    monkeypatch.setenv("ACM_LONG_TERM_MEMORY_STATE_FILE", str(tmp_path / "long_term_memory_state.json"))
    monkeypatch.setenv(
        "ACM_LONG_TERM_MEMORY_HISTORY_FILE", str(tmp_path / "long_term_memory_history.jsonl")
    )
    monkeypatch.setenv("ACM_LONG_TERM_MEMORY_PENDING_FILE", str(tmp_path / "long_term_memory_pending.json"))
    monkeypatch.setenv(
        "ACM_LONG_TERM_MEMORY_CONFIRMATIONS_FILE", str(tmp_path / "long_term_memory_confirmations.jsonl")
    )
    monkeypatch.setenv("ACM_LONG_TERM_MEMORY_REVERTS_FILE", str(tmp_path / "long_term_memory_reverts.jsonl"))
    # 設定していない保存先が既定の data/（実データ領域）を指さないよう、残りの保存先と作業ディレクトリも一時領域にする
    # （main() は起動時に、書き込むファイルのあるディレクトリへロックファイルを作る。MVP20）
    monkeypatch.setenv("ACM_WORKING_MEMORY_HISTORY_FILE", str(tmp_path / "working_memory_history.jsonl"))
    monkeypatch.setenv("ACM_DECISIONS_FILE", str(tmp_path / "decisions.jsonl"))
    monkeypatch.setenv("ACM_AI_CALL_LOG_FILE", str(tmp_path / "ai_calls.jsonl"))
    monkeypatch.delenv("ACM_PROJECT", raising=False)
    monkeypatch.delenv("ACM_INCLUDE_UNKNOWN_MEMORIES", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "ClaudeCLI", EchoLLM)
    monkeypatch.setattr(cli.sys, "stdin", FakeStdin("exit\n"))
    monkeypatch.setattr(cli.sys.stdout, "reconfigure", lambda **kwargs: None, raising=False)
    return path


def test_main_reports_loaded_memories(main_env, capsys):
    main_env.write_text(
        '{"text": "ユーザーの名前はテスト太郎", "origin": "user", '
        '"evidence": "私の名前はテスト太郎です"}\n',
        encoding="utf-8",
    )

    assert cli.main() == 0
    assert "長期記憶を読み込みました（1 件）" in capsys.readouterr().out


def test_main_does_not_read_back_saved_conversation(main_env, capsys):
    # 原文ファイルは読み戻さないので、壊れていても起動できる
    (main_env.parent / "conversation.jsonl").write_text("壊れた行\n", encoding="utf-8")

    assert cli.main() == 0
    assert "チャットを開始します" in capsys.readouterr().out


def test_main_exits_with_error_on_broken_memory_file(main_env, capsys):
    main_env.write_text("壊れた行\n", encoding="utf-8")

    assert cli.main() == 1
    out = capsys.readouterr().out
    assert "[エラー]" in out
    assert "1 行目" in out
    assert "チャットを開始します" not in out


def test_main_reports_loaded_working_memory(main_env, capsys):
    (main_env.parent / "working_memory.json").write_text(
        '{"scope": [{"text": "商用環境", "evidence": "商用環境"}, '
        '{"text": "検証環境", "evidence": "検証環境"}], '
        '"acceptance_criteria": [{"text": "全環境で動けば完了", "evidence": "全環境で動けば完了"}]}',
        encoding="utf-8",
    )

    assert cli.main() == 0
    assert "作業記憶を読み込みました（3項目）" in capsys.readouterr().out


def test_main_exits_with_error_on_broken_working_memory_file(main_env, capsys):
    (main_env.parent / "working_memory.json").write_text("壊れた内容", encoding="utf-8")

    assert cli.main() == 1
    out = capsys.readouterr().out
    assert "[エラー] 作業記憶ファイル" in out
    assert "チャットを開始します" not in out


def test_main_reports_the_memory_search_scope(main_env, capsys, monkeypatch):
    # MVP20: 従来の記憶は、このセッションのプロジェクトの範囲だけを検索する。対象外・不明の件数を起動時に示す
    monkeypatch.setenv("ACM_DECISIONS_FILE", str(main_env.parent / "decisions.jsonl"))
    monkeypatch.setenv("ACM_PROJECT", "alpha")
    main_env.write_text(
        '{"text": "a", "origin": "user", "evidence": "a", "project": "alpha"}\n'
        '{"text": "b", "origin": "user", "evidence": "b", "project": "beta"}\n'
        '{"text": "c", "origin": "user", "evidence": "c"}\n',
        encoding="utf-8",
    )

    assert cli.main() == 0
    out = capsys.readouterr().out
    assert "長期記憶を読み込みました（3 件）" in out
    assert "検索の対象 1 件。" in out
    assert "対象外: 別のプロジェクト・未指定のセッションの記憶 1 件" in out
    # プロジェクトの記録が無い以前の記憶は、プロジェクトを指定したセッションでは検索の対象にしない（全プロジェクト共通と扱わない）
    assert "対象外: プロジェクトの記録が無い以前の記憶 1 件" in out and "ACM_INCLUDE_UNKNOWN_MEMORIES=1" in out


def test_main_includes_unknown_memories_only_when_asked(main_env, capsys, monkeypatch):
    monkeypatch.setenv("ACM_PROJECT", "alpha")
    monkeypatch.setenv("ACM_INCLUDE_UNKNOWN_MEMORIES", "1")
    main_env.write_text('{"text": "c", "origin": "user", "evidence": "c"}\n', encoding="utf-8")

    assert cli.main() == 0
    out = capsys.readouterr().out
    assert "検索の対象 1 件。" in out and "1 件を、指定により検索の対象に含めています" in out


def test_main_warns_about_memories_whose_source_cannot_be_read(main_env, capsys, monkeypatch):
    # 会話原文が無いと、発言 ID だけの記憶（MVP19）のプロジェクトを確かめられない。対象外にし、記憶が無いとは言わない
    monkeypatch.setenv("ACM_PROJECT", "beta")
    main_env.write_text('{"text": "c", "origin": "user", "evidence": "c", "utterance_id": "s.0001"}\n', encoding="utf-8")

    assert cli.main() == 0
    out = capsys.readouterr().out
    assert "[警告] 対象外: 出典を確かめられない記憶 1 件（会話原文を読めません" in out and "記憶が無いのではありません" in out


def test_second_chat_on_the_same_files_does_not_start(main_env, capsys):
    # S1: 同じ記憶のファイルへ書き込む対話を同時に2つ起動させない（同時に書くと会話原文の行が黙って失われる）
    from ai_context_memory.locking import WriterLock

    with WriterLock([main_env]):
        assert cli.main() == 1
        out = capsys.readouterr().out
        assert "別の対話" in out and "起動しません" in out and "チャットを開始します" not in out
    # ロックは終了時に外れ、次の起動はできる（ロックファイルは残ってよい）
    assert cli.main() == 0
    assert cli.main() == 0
    assert "チャットを開始します" in capsys.readouterr().out


def test_main_creates_nothing_outside_the_configured_directories(main_env, tmp_path):
    assert cli.main() == 0
    assert not (tmp_path / "data").exists()
    assert (tmp_path / ".acm-writer.lock").exists()


# --- テストの安全策（tests/conftest.py）の確認 ---


def test_every_storage_setting_of_main_is_redirected_by_the_test_safety_net():
    # cli.main が読む保存先の環境変数（*_FILE）が、すべて conftest の一覧にある。
    # 保存先を足して一覧に入れ忘れると、その保存先だけが既定の data/（実データ領域）を指す
    import inspect
    import re

    from conftest import STORAGE_ENV

    names = set(re.findall(r'os\.environ\.get\("(ACM_[A-Z_]+_(?:FILE|DIR))"\)', inspect.getsource(cli.main)))
    assert len(names) == 12
    assert names == set(STORAGE_ENV)


def test_storage_settings_point_outside_the_real_data_directory_by_default(tmp_path):
    # 保存先を自分で設定しないテストでも、すべての保存先が一時領域にある（分離）。ロックファイルの場所も同じ
    from conftest import REPO_DATA, STORAGE_ENV

    from ai_context_memory.locking import writer_lock_files

    paths = [Path(os.environ[name]) for name in STORAGE_ENV]
    for path in [*paths, *writer_lock_files(paths)]:
        assert REPO_DATA.resolve() not in path.resolve().parents


def test_writing_into_the_real_data_directory_is_refused_during_tests():
    # 防止：テストのプロセスは、実データ領域の下に書き込み用のファイルを開けない・ディレクトリを作れない
    from conftest import REPO_DATA

    target = REPO_DATA / "written-by-a-test.tmp"
    with pytest.raises(PermissionError):
        open(target, "w", encoding="utf-8")
    with pytest.raises(PermissionError):
        open(target, "a+b")
    with pytest.raises(PermissionError):
        (REPO_DATA / "made-by-a-test").mkdir()
    assert not target.exists() and not (REPO_DATA / "made-by-a-test").exists()


# --- メンバー ID（MVP21） ---


def test_main_shows_the_member_and_refuses_an_invalid_one(main_env, monkeypatch, capsys):
    assert cli.main() == 0
    assert "メンバー: 未設定（ACM_MEMBER_ID で設定できます）" in capsys.readouterr().out
    monkeypatch.setenv("ACM_MEMBER_ID", "alice")
    monkeypatch.setattr(cli.sys, "stdin", FakeStdin("exit\n"))
    assert cli.main() == 0
    assert "メンバー: alice" in capsys.readouterr().out
    monkeypatch.setenv("ACM_MEMBER_ID", "alice smith")
    monkeypatch.setattr(cli.sys, "stdin", FakeStdin("exit\n"))
    assert cli.main() == 1
    assert "[エラー] メンバー ID が不正です" in capsys.readouterr().out
