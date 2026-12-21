"""MVP20: 書き込みの排他（locking.py）。同じ記憶のファイルへ書き込むコマンドを、同時に2つ動かさない（判断 d007）。"""

import subprocess
import sys
from pathlib import Path

import pytest

from ai_context_memory.locking import WRITER_LOCK_FILE, FileLock, LockBusy, WriterLock, writer_lock_files

HOLD = (
    "import sys, time\n"
    "from ai_context_memory.locking import WriterLock\n"
    "lock = WriterLock(sys.argv[1:]).acquire()\n"
    "print('locked', flush=True)\n"
    "time.sleep(60)\n"
)


def hold(*paths):
    process = subprocess.Popen([sys.executable, "-c", HOLD, *map(str, paths)], stdout=subprocess.PIPE, text=True)
    assert process.stdout.readline().strip() == "locked"
    return process


def test_one_lock_file_per_directory(tmp_path):
    files = writer_lock_files([tmp_path / "data" / "a.jsonl", tmp_path / "data" / "b.json", tmp_path / "other" / "c.jsonl", None,
                               tmp_path / "data" / ".." / "data" / "d.jsonl"])
    assert files == sorted([(tmp_path / "data" / WRITER_LOCK_FILE).resolve(), (tmp_path / "other" / WRITER_LOCK_FILE).resolve()])


def test_second_writer_in_the_same_process_is_refused(tmp_path):
    with WriterLock([tmp_path / "data" / "a.jsonl"]) as first:
        assert first.held
        with pytest.raises(LockBusy):
            WriterLock([tmp_path / "data" / "b.jsonl"]).acquire()  # 別のファイルでも、同じディレクトリなら取れない
        with WriterLock([tmp_path / "elsewhere" / "a.jsonl"]) as other:  # 別のディレクトリは別のロック
            assert other.held
    with WriterLock([tmp_path / "data" / "b.jsonl"]) as again:  # 外した後は取れる
        assert again.held


def test_partial_acquisition_is_rolled_back(tmp_path):
    with WriterLock([tmp_path / "b" / "x"]):
        both = WriterLock([tmp_path / "a" / "x", tmp_path / "b" / "x"])
        with pytest.raises(LockBusy):
            both.acquire()
        assert not both.held
        with WriterLock([tmp_path / "a" / "y"]) as only_a:  # 取れなかったとき、先に取った a のロックを持ったままにしない
            assert only_a.held


def test_another_process_is_refused_and_the_lock_is_released_when_the_holder_dies(tmp_path):
    target = tmp_path / "data" / "conversation.jsonl"
    holder = hold(target)
    try:
        with pytest.raises(LockBusy):
            WriterLock([tmp_path / "data" / "memories.jsonl"]).acquire()
    finally:
        holder.kill()  # 異常終了。ロックファイルは残るが、OS がロックを外す
        holder.communicate()
    assert (tmp_path / "data" / WRITER_LOCK_FILE).exists()
    with WriterLock([target]) as lock:
        assert lock.held


def test_lock_file_that_cannot_be_opened_is_reported_as_busy(tmp_path):
    (tmp_path / "blocked").write_text("x", encoding="utf-8")  # ディレクトリを作れない場所
    with pytest.raises(LockBusy):
        FileLock(tmp_path / "blocked" / "x.lock").acquire()


CHAT = (
    "import os, sys\n"
    "from ai_context_memory import cli\n"
    "class Echo:\n"
    "    call_log_path = None\n"
    "    def complete(self, messages, *context): return 'ok'\n"
    "    def plan_search(self, *a, **k): return '{\"needs_memory\": false, \"queries\": []}'\n"
    "    def extract_memories(self, t): return '[]'\n"
    "    def extract_working_memory(self, t, w): return '[]'\n"
    "    def extract_structured_memory(self, t, items, view=None): return '[]'\n"
    "    def extract_decisions(self, t, c, r): return '[]'\n"
    "cli.ClaudeCLI = Echo\n"
    "sys.exit(cli.main())\n"
)


def default_storage_env():
    """保存先の環境変数を設定していない環境（既定の、作業ディレクトリの data/ を使う）。"""
    import os

    return {name: value for name, value in os.environ.items() if not (name.startswith("ACM_") and name.endswith("_FILE"))}


def test_two_chat_processes_cannot_share_a_data_directory(tmp_path):
    # S1 の再現の形：2つの対話のプロセスを同じ作業ディレクトリ（既定の data/）で起動する。2つ目は起動しない。
    # 作業ディレクトリは一時領域（既定の保存先は、作業ディレクトリからの相対パス）
    env = default_storage_env()
    env_holder = hold(tmp_path / "data" / "conversation.jsonl")
    try:
        result = subprocess.run([sys.executable, "-c", CHAT], cwd=tmp_path, env=env, input="こんにちは\nexit\n",
                                capture_output=True, text=True, encoding="utf-8", timeout=60)
    finally:
        env_holder.kill()
        env_holder.communicate()
    assert result.returncode == 1 and "起動しません" in result.stdout
    assert not (tmp_path / "data" / "conversation.jsonl").exists()  # 何も書いていない
    # 保持していたプロセスが終わった後は起動でき、会話原文に書ける
    result = subprocess.run([sys.executable, "-c", CHAT], cwd=tmp_path, env=env, input="こんにちは\nexit\n",
                            capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len((tmp_path / "data" / "conversation.jsonl").read_text(encoding="utf-8").splitlines()) == 2


# --- 保存先を環境変数で個別に指定したとき ---

STORAGE = {
    "ACM_HISTORY_FILE": "conversation.jsonl",
    "ACM_MEMORY_FILE": "memories.jsonl",
    "ACM_WORKING_MEMORY_FILE": "working_memory.json",
    "ACM_WORKING_MEMORY_HISTORY_FILE": "working_memory_history.jsonl",
    "ACM_LONG_TERM_MEMORY_STATE_FILE": "long_term_memory_state.json",
    "ACM_LONG_TERM_MEMORY_HISTORY_FILE": "long_term_memory_history.jsonl",
    "ACM_LONG_TERM_MEMORY_PENDING_FILE": "long_term_memory_pending.json",
    "ACM_LONG_TERM_MEMORY_CONFIRMATIONS_FILE": "long_term_memory_confirmations.jsonl",
    "ACM_LONG_TERM_MEMORY_REVERTS_FILE": "long_term_memory_reverts.jsonl",
    "ACM_DECISIONS_FILE": "decisions.jsonl",
    "ACM_AI_CALL_LOG_FILE": "ai_calls.jsonl",
}

WAITING_CHAT = CHAT.replace("sys.exit(cli.main())", "print('starting', flush=True)\nsys.exit(cli.main())")


def storage_env(folder, **overrides):
    """すべての保存先を folder の下に置いた環境変数。overrides で、一部の保存先だけを別の場所にする。"""
    import os

    env = dict(os.environ)
    env.pop("ACM_PROJECT", None)
    for name, file_name in STORAGE.items():
        env[name] = str(folder / file_name)
    env["ACM_EVENTS_DIR"] = str(folder / "events")  # MVP22: 一次記憶のイベントの保存先
    env.update({name: str(path) for name, path in overrides.items()})
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def start_chat(cwd, env):
    """対話のプロセスを起動し、入力待ちのまま（ロックを持ったまま）にする。"""
    process = subprocess.Popen([sys.executable, "-c", WAITING_CHAT], cwd=cwd, env=env, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    assert process.stdout.readline().strip() == "starting"
    for _ in range(200):  # 入力待ちになるまでの表示を読む
        line = process.stdout.readline()
        if not line or "チャットを開始します" in line or "起動しません" in line:
            break
    return process


def finish_chat(process):
    try:
        out, _ = process.communicate("exit\n", timeout=60)
    except subprocess.TimeoutExpired:
        process.kill()
        out, _ = process.communicate()
    return process.returncode, out


@pytest.mark.parametrize("shared", sorted(STORAGE))
def test_chats_that_share_one_individually_configured_file_cannot_run_together(tmp_path, shared):
    # 2つの対話が、環境変数で別々の保存先を指定している。ただし1つのファイルだけは同じ場所（別のディレクトリ）を指している。
    # どの保存先が重なっても、2つ目は起動しない（ロックは既定の data/ だけでなく、指定された保存先のディレクトリに取る）
    common = tmp_path / "common" / STORAGE[shared]
    (tmp_path / "work").mkdir()
    first = start_chat(tmp_path / "work", storage_env(tmp_path / "a", **{shared: common}))
    try:
        second = subprocess.run([sys.executable, "-c", CHAT], cwd=tmp_path / "work",
                                env=storage_env(tmp_path / "b", **{shared: common}), input="こんにちは\nexit\n",
                                capture_output=True, text=True, encoding="utf-8", timeout=60)
    finally:
        code, _ = finish_chat(first)
    assert code == 0
    assert second.returncode == 1 and "起動しません" in second.stdout
    assert not (tmp_path / "b" / "conversation.jsonl").exists()  # 2つ目は何も書いていない
    assert not (tmp_path / "work" / "data").exists()  # 既定の保存先には何も作らない
    assert (tmp_path / "common" / WRITER_LOCK_FILE).exists()


def test_chats_with_fully_separate_storage_can_run_together(tmp_path):
    # ファイルを1つも共有していない2つの対話は、同じ作業ディレクトリからでも同時に動かせる
    (tmp_path / "work").mkdir()
    first = start_chat(tmp_path / "work", storage_env(tmp_path / "a"))
    try:
        second = subprocess.run([sys.executable, "-c", CHAT], cwd=tmp_path / "work", env=storage_env(tmp_path / "b"),
                                input="こんにちは\nexit\n", capture_output=True, text=True, encoding="utf-8", timeout=60)
    finally:
        code, _ = finish_chat(first)
    assert code == 0 and second.returncode == 0, second.stdout + second.stderr
    assert len((tmp_path / "b" / "conversation.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert not (tmp_path / "work" / "data").exists()


def test_the_same_directory_written_in_different_ways_is_one_lock(tmp_path):
    # 相対パス・「..」を含むパス・大文字と小文字の違い（Windows）は、同じディレクトリとして1つのロックになる
    import os

    (tmp_path / "store").mkdir()
    (tmp_path / "other").mkdir()
    spellings = [tmp_path / "store" / "a.jsonl", tmp_path / "other" / ".." / "store" / "b.jsonl"]
    if os.name == "nt":
        spellings.append(Path(str(tmp_path / "store").upper()) / "c.jsonl")
    assert len(writer_lock_files(spellings)) == 1
    with WriterLock([spellings[0]]):
        for other in spellings[1:]:
            with pytest.raises(LockBusy):
                WriterLock([other]).acquire()
