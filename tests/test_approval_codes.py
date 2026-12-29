"""承認の確認コード（confirmation.Codes）の試験。

端末は、プログラムが読む前に打たれた文字を溜めておき、次の読み取りに渡すので、文面を見せる前の入力が、答えとして届くことがある。画面の代わりを使う
試験だけでは、貼り付けの届き方の違いに気づけないので、Windows では、本物の端末（ConPTY）でも動かす。
会話・記憶・判断のログは、すべて合成したもの。AI は呼ばない。確認専用の画面での試験は、test_approval.py にもある。
"""

import os
import sys
import time
from pathlib import Path

import pytest

from ai_context_memory import candidates as cand
from ai_context_memory import cli, confirmation
from ai_context_memory.chat import ChatSession
from ai_context_memory.confirmation import Codes, approves, load_confirmations, retry_notes, with_code
from ai_context_memory.revert import load_reverts
from ai_context_memory.structured_memory import load_memory_pending, load_memory_state
from test_approval import NINETY, OK, STAY, codes, environment, made, room  # noqa: F401
from test_candidates import no_real_ai  # noqa: F401（この試験でも使う）
from test_devlog import tmp_path  # noqa: F401（リポジトリの外）
from test_memory_confirmation import FakeLLM, judge
from test_memory_revert import clock, make_revert_paths  # noqa: F401

SRC = str(Path(cand.__file__).resolve().parents[1])
real_terminal = pytest.mark.skipif(os.name != "nt", reason="本物の端末での試験は、Windows の ConPTY を使う")


# --- コードそのもの ---


def test_a_code_never_comes_twice_in_one_run():
    given = Codes()
    found = [given.new() for _ in range(9000)]
    assert len(set(found)) == 9000 and all(len(code) == 4 and code.isascii() and code.isdigit() and code[0] != "0" for code in found)
    assert given.new() in found  # 使い切ったら、また出す（止まらない）


def test_a_code_cannot_be_told_beforehand(monkeypatch):
    runs = [[given.new() for _ in range(20)] for given in (Codes(), Codes(), Codes())]
    assert len({tuple(run) for run in runs}) == 3 and all(run != sorted(run) for run in runs)  # 起動ごとに違い、順番にも出ない
    asked = []
    monkeypatch.setattr(confirmation.secrets, "randbelow", lambda n: asked.append(n) or 0)
    assert Codes().new() and asked == [9000]  # 予想できない乱数から、9,000 個のどれかを選ぶ


@pytest.mark.parametrize("typed, answer", [
    ("4827", True), (" 4827 ", True), ("４８２７", True), ("　4827\r", True), ("4828", False), ("482", False), ("48270", False), ("4827 4827", False), ("4827y", False), ("y4827", False),
    ("4 8 2 7", False), ("4,827", False), ("+4827", False), ("4827.0", False), ("y", False), ("Y", False), ("ｙ", False), ("n", False), ("", False), ("None", False)])
def test_only_the_shown_code_approves(typed, answer):
    assert approves(typed, "4827") is answer


def test_without_a_code_only_y_approves():
    assert [approves(typed, None) for typed in ("y", "Y", " y ", "ｙ", "yes", "n", "", "4827", "None")] == [True, True, True, False, False, False, False, False, False]


def test_the_way_to_try_again_is_told_only_when_an_approval_seems_to_be_meant():
    assert all(retry_notes(typed, "4827") == [confirmation.RETRY] for typed in ("y", "Y", "ｙ", "4828", "１２", " y ", "y4827", "コード 4827"))
    assert all(retry_notes(typed, "4827") == [] for typed in ("n", "", "/list", "/show 3", "やめる", "exit")) and retry_notes("4827", None) == retry_notes("n", None) == []


def test_only_the_question_at_the_end_is_replaced():
    text = "「（y/N）で尋ねる。」を登録します\n登録しますか？（y/N）"
    assert with_code(text, None) == text
    assert with_code(text, "4827") == "「（y/N）で尋ねる。」を登録します\n登録しますか？ 実行するなら、確認コード 4827 を入力してください（ほかの入力では、何も変わりません）"


# --- ふつうの対話：長期状態の置換・取り消し・保留の却下 ---


def talk(paths, *inputs, events=None, judged=(), at_terminal=True, given=None):
    """ふつうの対話を動かして、表示を返す。OK は、画面に最後に出た確認コード。given は、コードを出すもの（前のコードを二度と出さないように、使い続けるとき）。"""
    session, shown, inputs = ChatSession(FakeLLM(judged), *paths, events_dir=events), [], iter(inputs)
    session.codes = (given or Codes()) if at_terminal else None

    def type_(prompt):
        typed = next(inputs, None)
        if typed is None:
            raise EOFError
        return codes("\n".join(shown))[-1] if typed == OK else typed
    cli.run(session, type_, shown.append)
    return "\n".join(shown)


def test_a_replacement_and_its_revert_ask_for_the_code_at_a_terminal(tmp_path, clock):  # noqa: F811
    paths, answer, given = make_revert_paths(tmp_path), "いいえ、もうありません。", Codes()

    def value():
        return [item["value"] for item in load_memory_state(paths[4])]
    for typed in ("y", "n", "1234567"):
        shown = talk(paths, "/confirm p001", answer, typed, judged=[judge("replace", answer)], given=given)
        assert value() == ["川崎"] and len(codes(shown)) == 1 and "（y/N）" not in shown and (confirmation.RETRY in shown) == (typed != "n")
    shown = talk(paths, "/confirm p001", answer, OK, judged=[judge("replace", answer)], given=given)
    asked = [e for e in load_confirmations(paths[7]) if e["event"] == "approval"]
    assert value() == ["名古屋"] and [e["approved"] for e in asked] == [False, False, False, True]
    assert codes(shown) == codes(asked[-1]["prompt"]) == [asked[-1]["input"]]  # 見せたコードと、打ったコードの両方が残る
    name = asked[-1]["confirmation_id"]
    for typed in ("y", "n", codes(shown)[0]):  # 前の承認に使ったコードも、使えない
        again = talk(paths, f"/revert {name}", typed, given=given)
        assert value() == ["名古屋"] and len(codes(again)) == 1 and "取り消しませんでした" in again and (confirmation.RETRY in again) == (typed != "n")
    shown = talk(paths, f"/revert {name}", OK, given=given)
    asked = [e for e in load_reverts(paths[8]) if e["event"] == "approval"]
    assert value() == ["川崎"] and codes(shown) == codes(asked[-1]["prompt"]) == [asked[-1]["input"]]


def test_a_revert_is_not_made_when_the_state_changed_after_the_code_was_shown(tmp_path, clock, monkeypatch):  # noqa: F811
    paths, answer = make_revert_paths(tmp_path), "いいえ、もうありません。"
    talk(paths, "/confirm p001", answer, OK, judged=[judge("replace", answer)])
    from ai_context_memory import chat
    real, made_ = chat.revert_prompt, []
    monkeypatch.setattr(chat, "revert_prompt", lambda plan: made_.append(1) or real(plan).replace("川崎", "川崎" * len(made_)))  # 2回目に作った文面は、見せたものと違う
    shown = talk(paths, "/revert c001", OK)
    assert "変更内容を表示した後に状態が変わったため" in shown and [item["value"] for item in load_memory_state(paths[4])] == ["名古屋"]


def test_dismissing_a_pending_item_asks_for_the_code_at_a_terminal(tmp_path, clock):  # noqa: F811
    paths, events = make_revert_paths(tmp_path), tmp_path / "events"

    def status():
        return [p["status"] for p in load_memory_pending(paths[6])]
    shown = talk(paths, "/reject p001", "y", events=events)
    assert status() == ["unresolved"] and len(codes(shown)) == 1 and f"[警告] {confirmation.RETRY}" in shown
    talk(paths, "/reject p001", OK, events=events)
    assert status() == ["dismissed"]


def test_a_chat_that_is_not_at_a_terminal_is_still_answered_with_y(tmp_path, clock):  # noqa: F811
    paths, answer = make_revert_paths(tmp_path), "いいえ、もうありません。"
    shown = talk(paths, "/confirm p001", answer, "y", "/revert c001", "y", judged=[judge("replace", answer)], at_terminal=False)
    assert shown.count("（y/N）") == 2 and codes(shown) == [] and [item["value"] for item in load_memory_state(paths[4])] == ["川崎"]
    assert [e["approved"] for e in (*load_confirmations(paths[7]), *load_reverts(paths[8])) if e["event"] == "approval"] == [True, True]


@pytest.mark.parametrize("at_terminal", [True, False])
def test_only_a_chat_at_a_terminal_uses_codes(monkeypatch, room, at_terminal):  # noqa: F811
    passed = []
    monkeypatch.setattr(cli, "run", lambda session: passed.append(type(session.codes)))
    stdin = type("Stdin", (), {"reconfigure": lambda self, **how: None, "isatty": lambda self: at_terminal})()
    for name, value in environment(room).items():
        monkeypatch.setenv(name, value)
    monkeypatch.chdir(room.folder)
    monkeypatch.setattr(cli.sys, "stdin", stdin)
    assert cli.main([]) == 0 and passed == [Codes if at_terminal else type(None)]


# --- 本物の端末 ---


def console(room, *command):  # noqa: F811
    """本物の端末で起動する。AI は、呼ぼうとしても見つからない。"""
    from pseudo_console import Console
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ACM_", "ANTHROPIC_")) and k.upper() != "PATH"}
    env |= {**environment(room), "PATH": str(Path(os.environ["SystemRoot"], "System32")), "PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"}
    return Console(command[0] if len(command) == 1 else [*command], env, room.folder)


REVIEW = (sys.executable, "-B", "-m", "ai_context_memory", "review")
LONG = "/edit 2 理由 " + "しばらくは短くする。" * 60 + "\r/approve 2 replace d001\ry\r"


@real_terminal
@pytest.mark.parametrize("pieces, pause, times", [
    (["/approve 2 replace d001\ry\r/approve 2 replace d001\ry\r"], 0, 2), ([LONG[i:i + 50] for i in range(0, len(LONG), 50)], 0.005, 1),
    (["/approve 2 replace d001\r", "y", "\r", "y\r"], 0.3, 1), (["/approve 2 replace d001\r", "y\r"], 1.5, 1)], ids=["at-once", "in-pieces", "slowly", "after-a-gap"])
def test_pasted_lines_do_not_approve_at_a_real_terminal(room, pieces, pause, times):  # noqa: F811
    """いくつもの行をまとめて貼り付けても、どれだけ遅れて届いても、登録されない。画面に出たコードを打てば、登録される。"""
    screen, before = console(room, *REVIEW), room.log()
    screen.wait("確認>")
    for piece in pieces:
        screen.send(piece)
        time.sleep(pause)
    screen.wait("実行しませんでした。何も変わっていません", times)
    assert room.log() == before and len(codes(screen.text)) == times
    screen.send("/approve 2 replace d001\r")
    screen.wait("を入力してください（ほかの入力では", times + 1)
    screen.send(f"{codes(screen.text)[-1]}\r")
    screen.wait("d001 を置き換えました")
    screen.send("exit\r")
    assert screen.close() == 0 and room.status()["d001"] == "superseded" and room.verdicts() == {NINETY: cand.APPROVED}


@real_terminal
def test_the_ordinary_chat_asks_for_the_code_at_a_real_terminal(room):  # noqa: F811
    room.type(f"/approve {room.key(STAY)} end d002", OK, "/revert dc003", OK)  # 確認待ち dp001 を作る
    screen, before = console(room, sys.executable, "-B", "-m", "ai_context_memory"), room.log()
    screen.wait("あなた>")
    screen.send("/confirm dp001\ry\r/confirm dp001\r")
    screen.wait("を入力してください（ほかの入力では", 2)
    assert room.log() == before and "は確認待ちのまま残ります" in screen.text
    screen.send(f"{codes(screen.text)[-1]}\r")
    screen.wait("dp001 を確定")
    screen.send("exit\r")
    assert screen.close() == 0 and room.status()["d002"] == "ended" and not (room.decisions.parent / "ai_calls.jsonl").exists()


@real_terminal
def test_the_text_must_be_shown_at_the_terminal_to_be_answered(room):  # noqa: F811
    """標準出力をファイルへ流すと、文面もコードも画面に出ないので、確認専用の起動を始めない。"""
    before = room.log()
    screen = console(room, f'cmd /d /s /c ""{sys.executable}" -B -m ai_context_memory review > shown.txt"')
    assert screen.close() == 1 and room.log() == before
    assert "[エラー] 確認専用の起動は、端末から直接使ってください" in (room.folder / "shown.txt").read_text(encoding="utf-8")
