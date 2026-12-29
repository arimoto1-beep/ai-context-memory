"""テスト全体の安全策（MVP20）。テストが実データ領域（リポジトリの data/）へ書き込まないようにする。3段で守る。

1. 分離：対話の CLI（cli.main）の保存先の環境変数を、テストごとに、すべて一時領域へ向ける（STORAGE_ENV）。
   保存先を一部しか設定しないテストでも、残りが既定の data/ を指さない。テストが自分で設定した値は、そちらが使われる
   （この fixture は autouse で、テスト自身の fixture より先に動く）。子プロセスも環境変数を引き継ぐ
2. 防止：このテストのプロセスが data/ の下へ書き込もうとしたら、その場で例外にする（監査フック）。
   ファイルを書き込み用に開く・作る・消す・改名する・ディレクトリを作る、を止める。読み取りは止めない。
   子プロセスには効かない（子プロセスは 1 と、テスト自身の作業ディレクトリの指定で守る）
3. 事後検知：テストの前後で data/ のファイルの一覧が変わったら、そのテストを失敗にする（子プロセスの書き込みも見つける）

対話の CLI は、起動時に、書き込むファイルのあるディレクトリへロックファイルを作る。保存先を1つでも既定のままにすると、
リポジトリの直下で動かしたテストが data/ にロックファイルを作る（MVP20 の作業中に実際に起きた）。
"""

import os
import sys
from pathlib import Path

import pytest

REPO_DATA = Path(__file__).resolve().parent.parent / "data"

# cli.main が読む保存先の環境変数のすべて（増やしたときは tests/test_cli.py の確認が失敗して知らせる）
STORAGE_ENV = (
    "ACM_HISTORY_FILE",
    "ACM_MEMORY_FILE",
    "ACM_WORKING_MEMORY_FILE",
    "ACM_WORKING_MEMORY_HISTORY_FILE",
    "ACM_LONG_TERM_MEMORY_STATE_FILE",
    "ACM_LONG_TERM_MEMORY_HISTORY_FILE",
    "ACM_LONG_TERM_MEMORY_PENDING_FILE",
    "ACM_LONG_TERM_MEMORY_CONFIRMATIONS_FILE",
    "ACM_LONG_TERM_MEMORY_REVERTS_FILE",
    "ACM_DECISIONS_FILE",
    "ACM_AI_CALL_LOG_FILE",
    "ACM_EVENTS_DIR",
    "ACM_CANDIDATES_DIR",
    "ACM_DEVLOG_DIR",
)

_PROTECTED = os.path.normcase(str(REPO_DATA))
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_PATH_EVENTS = {"os.remove": 1, "os.rename": 2, "os.mkdir": 1, "os.rmdir": 1, "os.link": 2, "os.symlink": 2,
                "os.truncate": 1, "os.chmod": 1, "os.utime": 1, "shutil.rmtree": 1, "shutil.move": 2,
                "shutil.copyfile": 2}


def _inside_real_data(path):
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    if not isinstance(path, (str, os.PathLike)):
        return False  # ファイル記述子など
    try:
        full = os.path.normcase(os.path.abspath(os.fspath(path)))
    except (TypeError, ValueError):
        return False
    return full == _PROTECTED or full.startswith(_PROTECTED + os.sep)


def _refuse_writes_to_real_data(event, args):
    if event == "open":
        path, _mode, flags = args
        if isinstance(flags, int) and flags & _WRITE_FLAGS and _inside_real_data(path):
            raise PermissionError(f"テストが実データ領域へ書き込もうとしました: {path}")
    elif event in _PATH_EVENTS:
        for path in args[:_PATH_EVENTS[event]]:
            if _inside_real_data(path):
                raise PermissionError(f"テストが実データ領域を変えようとしました（{event}）: {path}")


sys.addaudithook(_refuse_writes_to_real_data)


def _listing():
    try:
        return sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in REPO_DATA.iterdir())
    except OSError:
        return None


@pytest.fixture(autouse=True)
def keep_out_of_the_real_data_directory(tmp_path_factory, monkeypatch):
    spare = tmp_path_factory.mktemp("unset-paths")
    for name in STORAGE_ENV:
        monkeypatch.setenv(name, str(spare / name.lower()))
    monkeypatch.delenv("ACM_INCLUDE_UNKNOWN_MEMORIES", raising=False)
    monkeypatch.delenv("ACM_MEMBER_ID", raising=False)
    before = _listing()
    yield
    assert _listing() == before, "テストが実データ領域（data/）のファイルを変えました"


@pytest.fixture(autouse=True)
def _no_test_runner_arguments(monkeypatch):
    """対話の CLI（cli.main）は、引数を渡さなければコマンドラインの引数（sys.argv）を読む。テストの実行時の引数（pytest の
    オプションやファイル名）を、対話の CLI のコマンドとして読ませない。引数を試すテストは、main に直接渡すか、自分で設定する。"""
    monkeypatch.setattr(sys, "argv", ["ai-context-memory"])
