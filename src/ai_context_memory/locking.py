"""プロセス間の排他（OS のファイルロック）。MVP20。

- FileLock: 1つのロックファイルを、待たずに取る。取れなければ LockBusy。OS のロックなので、持っているプロセスが
  異常終了すると OS が外す（ロックファイルは残るが、次のプロセスが取れる）
- WriterLock: 対話の CLI など、記憶のファイルへ書き込むコマンドが起動時に取る。書き込むファイルのあるディレクトリごとに
  1つのロックファイル（WRITER_LOCK_FILE）を取る。同じディレクトリのファイルへ書く2つ目のコマンドは起動できない

これは、同じマシンの上で、このロックを取る約束を守るプロセスどうしの排他（協調的なロック）。
ロックを取らずにファイルを直接書き換えるプログラムやエディタは止められない。アクセス制御でもない。
ネットワーク上の共有フォルダでは、OS のロックが効かないことがある（確かめていない）。
POSIX では、持っている間にロックファイルを削除・改名されると、別のプロセスが新しいファイルでロックを取れてしまう
（Windows では、開いているロックファイルの削除・改名は拒否される）。ロックファイルを消さないこと。
"""

import os
from pathlib import Path

WRITER_LOCK_FILE = ".acm-writer.lock"


class LockBusy(Exception):
    """別のプロセスがロックを持っている。メッセージはそのままユーザーに表示できる。"""


class FileLock:
    """1つのロックファイルの排他。with FileLock(path): ... で使う。待たない。"""

    def __init__(self, path):
        self.path = Path(path)
        self.handle = None

    @property
    def held(self):
        return self.handle is not None

    def acquire(self):
        if self.handle is not None:
            return self
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle = open(self.path, "a+b")
        except OSError as e:
            raise LockBusy(f"ロックファイルを開けません: {self.path} ({e})") from e
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            handle.close()
            raise LockBusy(f"別のプロセスがロックを持っています: {self.path}") from e
        self.handle = handle
        return self

    def release(self):
        if self.handle is None:
            return
        try:
            self.handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        finally:
            self.handle.close()
            self.handle = None

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()


def writer_lock_files(paths):
    """書き込むファイルのリストから、取るロックファイルのリスト（ディレクトリごとに1つ。重複なし・並び順は一定）を返す。"""
    directories = {Path(os.path.abspath(p)).parent.resolve() for p in paths if p is not None}
    return sorted(directory / WRITER_LOCK_FILE for directory in directories)


class WriterLock:
    """記憶のファイルへ書き込むコマンドの排他。paths は、そのコマンドが書き込むファイル。

    with WriterLock(paths): ... で使う。どれか1つでも取れなければ、取った分を外して LockBusy。
    """

    def __init__(self, paths):
        self.locks = [FileLock(path) for path in writer_lock_files(paths)]

    @property
    def held(self):
        return bool(self.locks) and all(lock.held for lock in self.locks)

    def acquire(self):
        taken = []
        try:
            for lock in self.locks:
                lock.acquire()
                taken.append(lock)
        except LockBusy:
            for lock in taken:
                lock.release()
            raise
        return self

    def release(self):
        for lock in self.locks:
            lock.release()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()
