"""本物の端末でプログラムを動かす、試験の道具（Windows の ConPTY。Windows Terminal や VS Code の端末と同じ仕組み。窓は出ない）。

標準入力も標準出力も、プログラムからは端末に見える。打つこと（貼り付けも）と、画面に出た文字を読むことができる。
"""

import ctypes
import msvcrt
import os
import re
import subprocess
import threading
import time
from ctypes import wintypes

WIDTH, HEIGHT = 400, 500  # 折り返しと、画面の送りが起きにくい大きさ
CODES = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-?]*[ -/]*[@-~]|\x1b[@-_]")  # 端末への指示（色・位置など）


class Startup(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("reserved", wintypes.LPWSTR), ("desktop", wintypes.LPWSTR), ("title", wintypes.LPWSTR),
                *((name, wintypes.DWORD) for name in ("x", "y", "width", "height", "columns", "rows", "fill", "flags")),
                ("show", wintypes.WORD), ("reserved2", wintypes.WORD), ("reserved3", ctypes.c_void_p),
                ("stdin", wintypes.HANDLE), ("stdout", wintypes.HANDLE), ("stderr", wintypes.HANDLE), ("attributes", ctypes.c_void_p)]


class Process(ctypes.Structure):
    _fields_ = [("process", wintypes.HANDLE), ("thread", wintypes.HANDLE), ("pid", wintypes.DWORD), ("tid", wintypes.DWORD)]


class Size(ctypes.Structure):
    _fields_ = [("x", ctypes.c_short), ("y", ctypes.c_short)]


api = ctypes.WinDLL("kernel32", use_last_error=True)
api.CreatePseudoConsole.argtypes = [Size, wintypes.HANDLE, wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)]
api.ClosePseudoConsole.argtypes = [ctypes.c_void_p]
api.UpdateProcThreadAttribute.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]


def checked(result):
    if not result:
        raise ctypes.WinError(ctypes.get_last_error())
    return result


class Console:
    """command は、引数のリストか、そのまま渡す1つの文字列（cmd に渡すとき）。"""

    def __init__(self, command, env, cwd):
        ends = [wintypes.HANDLE() for _ in range(4)]  # 入力の読む側・書く側、出力の読む側・書く側
        for a, b in (ends[:2], ends[2:]):
            checked(api.CreatePipe(ctypes.byref(a), ctypes.byref(b), None, 0))
        self.console, size = ctypes.c_void_p(), ctypes.c_size_t()
        result = api.CreatePseudoConsole(Size(WIDTH, HEIGHT), ends[0], ends[3], 0, ctypes.byref(self.console))
        if result:
            raise ctypes.WinError(result)
        api.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
        attributes = ctypes.create_string_buffer(size.value)
        checked(api.InitializeProcThreadAttributeList(attributes, 1, 0, ctypes.byref(size)))
        checked(api.UpdateProcThreadAttribute(attributes, 0, 0x20016, self.console, ctypes.sizeof(self.console), None, None))
        # 標準の入出力は空を渡す（渡さないと、呼び出し元のつなぎ先を引き継いで、端末にならないことがある）
        start = Startup(cb=ctypes.sizeof(Startup), flags=0x100, attributes=ctypes.addressof(attributes))
        block = ctypes.create_unicode_buffer("".join(f"{k}={v}\0" for k, v in env.items()) + "\0")
        self.made, line = Process(), ctypes.create_unicode_buffer(command if isinstance(command, str) else subprocess.list2cmdline(command))
        checked(api.CreateProcessW(None, line, None, None, False, 0x80400, block, str(cwd), ctypes.byref(start), ctypes.byref(self.made)))
        for handle in (ends[0], ends[3], self.made.thread):
            api.CloseHandle(handle)
        self.typed, self.seen = msvcrt.open_osfhandle(ends[1].value, 0), msvcrt.open_osfhandle(ends[2].value, os.O_RDONLY)
        self.raw, self.answered = b"", False
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        while True:
            try:
                got = os.read(self.seen, 65536)
            except OSError:
                return
            if not got:
                return
            self.raw += got
            if not self.answered and b"\x1b[c" in self.raw:  # 端末の種類の問い合わせ。答えないと、始まりが数秒遅れる
                self.answered = True
                self.send("\x1b[?1;0c")

    @property
    def text(self):
        return CODES.sub("", self.raw.decode("utf-8", "replace"))

    def send(self, text):
        os.write(self.typed, text.encode("utf-8"))

    def wait(self, words, count=1, seconds=60):
        """画面に、その言葉が count 回出るまで待つ。"""
        until = time.monotonic() + seconds
        while self.text.count(words) < count:
            if time.monotonic() > until:
                raise TimeoutError(f"「{words}」が {count} 回出ません:\n{self.text[-3000:]}")
            time.sleep(0.01)

    def close(self, seconds=60):
        """終わるのを待って、終了コードを返す。終わらなければ止めて、None。"""
        ended = api.WaitForSingleObject(self.made.process, int(seconds * 1000)) == 0
        if not ended:
            api.TerminateProcess(self.made.process, 99)
        code = wintypes.DWORD()
        api.GetExitCodeProcess(self.made.process, ctypes.byref(code))
        api.ClosePseudoConsole(self.console)
        self.reader.join(5)
        api.CloseHandle(self.made.process)
        os.close(self.typed)
        os.close(self.seen)
        return code.value if ended else None
