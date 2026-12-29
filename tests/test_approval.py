"""D3 の段階3: 人による承認（approval.py・approval_cli.py）の試験。

会話・AI の読み取り・判断のログは、すべてこのファイルで合成したもの。AI は呼ばない（呼べないようにしてある）。AI の読み取りが正しいことを
確かめる試験ではない。画面は、決めた入力を順に打って動かす。
"""

import io
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_context_memory import approval as ap
from ai_context_memory import approval_cli as ui
from ai_context_memory import audit, chat, cli, context_cli, devlog, intake
from ai_context_memory import candidates as cand
from ai_context_memory import decisions as dm
from ai_context_memory import events as primary
from ai_context_memory.chat import ChatSession, DecisionError
from ai_context_memory.llm import LLMError
from ai_context_memory.locking import FileLock
from test_candidates import S1, S2, S3, Place, Reader, Talk, never, no_real_ai  # noqa: F401（no_real_ai は、この試験でも使う）
from test_devlog import PROJECT, tmp_path, tree  # noqa: F401（tmp_path はリポジトリの外）

FILES = {"history_path": "conversation.jsonl", "memory_path": "memories.jsonl", "working_memory_path": "working_memory.json",
         "working_memory_history_path": "working_memory_history.jsonl", "memory_state_path": "long_term_memory_state.json",
         "memory_history_path": "long_term_memory_history.jsonl", "memory_pending_path": "long_term_memory_pending.json",
         "memory_confirmations_path": "long_term_memory_confirmations.jsonl", "memory_reverts_path": "long_term_memory_reverts.jsonl"}

# 登録済みの判断 d001・d002 と、会話の候補（AI の読み取り）
KEEP, ONE = "保存期間は30日とする。", "書き手は1つだけにする。"
AIM, NINETY, STAY, BLUE = "過去の判断を忘れずに使えるようにする。", "保存期間を90日にする。", "書き手は当面1つのままにする。", "画面の色は青にする。"
VOICE, STOP, FORM, TASK = "音声の入力は、次の版で検討する。", "画面の色を青にすることをやめる。", "記録の形式は、1行1件のファイルにする。", "この作業では、試験だけを行う。"


def ai(n, words):
    return [{"n": n, "quote": words}]


READS = {
    "過去の判断を忘れずに使えること": [{"kind": "purpose", "level": "project", "statement": AIM}],
    "推奨どおり承認します": [{"event": "change", "statement": NINETY, "ai": ai(2, "保存期間は90日にする"), "follows": ["d001"], "nature": "interim"}],
    "書き手は当面そのままです": [{"event": "affirm", "statement": STAY, "follows": ["d002"]}],
    "画面の色は青にします": [{"statement": BLUE, "reason": {"n": 5, "quote": "目が疲れるからです"}, "nature": "technology"}],
    "音声の入力は次の版で検討します": [{"event": "defer", "statement": VOICE, "when": {"n": 7, "quote": "次の版で"}}],
    "画面の色は青をやめます": [{"event": "withdraw", "statement": STOP, "follows": ["画面の色は青にします"]}],
    "記録の形式は1行1件のファイルに決めました": [{"statement": FORM, "reason": {"n": 11, "quote": "ツールで読みやすいからです"}, "nature": "technology"}],
    "この作業では試験だけを行うことに決めました": [{"statement": TASK, "nature": "task_only"}],
}


class NoAI(ui.NoAI):
    """呼ばれた記録を残す。"""

    def __init__(self):
        self.asked = []

    def __getattr__(self, name):
        found = super().__getattr__(name)
        self.asked.append(name)
        return found


class Room(Place):
    """確認専用の画面を、決めた入力で動かす場所。"""

    def copy(self, folder):
        shutil.copytree(self.folder, folder)
        room = object.__new__(Room)
        room.__dict__ = {k: folder / v.relative_to(self.folder) for k, v in vars(self).items()}
        return room

    def session(self):
        data = self.decisions.parent
        return ChatSession(NoAI(), **{k: data / v for k, v in FILES.items()}, decision_path=self.decisions, project=PROJECT, events_dir=data / "events")

    def desk(self):
        return ap.Desk(self.store, self.devlog, self.decisions, PROJECT)

    def type(self, *inputs, code=0, session=None):
        """画面を1回起動して、入力を順に打ち、表示の全部を返す。入力が関数なら、呼んでから、返った文字を打つ。尽きたら入力の終わり。"""
        shown, waiting, session = [], iter(inputs), session or self.session()

        def type_(prompt):
            typed = next(waiting, EOFError)
            typed = typed() if callable(typed) and typed not in (EOFError, KeyboardInterrupt) else typed
            if typed in (EOFError, KeyboardInterrupt):
                raise typed
            shown.append(prompt + typed)
            return typed
        assert ui.run_review(session, self.desk(), type_, shown.append) == code, "\n".join(shown)
        assert session.llm.asked == []  # どの操作でも、AI は呼ばない
        return "\n".join(shown)

    def key(self, statement):
        """その文の、いまの候補の ID。"""
        found, = [e.id for e in self.book().events.values() if e.statement == statement]
        return found

    def approve(self, statement, *how):
        """1件の承認に y と答えて、表示を返す。"""
        return self.type(" ".join(["/approve", self.key(statement), *how]), "y")

    def prepare(self, *statements, **request):
        return self.desk().prepare(ap.Request(ap.APPROVE, tuple(map(self.key, statements)), **request))

    def log(self):
        return self.decisions.read_bytes()

    def rows(self):
        return [json.loads(line) for line in self.log().decode("utf-8").splitlines()]

    def state(self):
        return dm.load_state(self.decisions)

    def status(self):
        return {k: d["status"] for k, d in self.state()["decisions"].items()}

    def verdicts(self):
        book = self.book()
        return {book.events[k].statement: v["status"] for k, v in book.verdicts().items()}

    def must(self):
        data, events = cand.review(self.book())
        return {events[r["id"]].statement: r["why"] for said in data["must"] for r in said["readings"]}

    def reviews(self):
        folder = self.store / cand.REVIEWS_DIR
        return {p.name: p.read_bytes() for p in sorted(folder.iterdir())} if folder.exists() else {}

    def more(self, session_id, start, turns, reads, links=()):
        """続きの会話を取り込んで、読む。"""
        talk = Talk(session_id, start)
        for turn in turns:
            talk.turn(*(turn if isinstance(turn, tuple) else (turn,)))
        self.load(talk).run(Reader(reads, links))
        return self

    def read_again(self, reads, links=()):
        """新しい版で、全部を読み直す。"""
        self.configure(model="model-b")
        code, text = self.run(Reader(reads, links), "--redo")
        assert code in (0, 2), text
        return self


def build(room):
    room.decide(KEEP, number=1, reason="容量を抑えるため", evidence="保存期間は30日とします")
    room.decide(ONE, number=2, evidence="書き手は1つだけにします")
    talk = Talk()
    talk.turn("このツールの目的は、過去の判断を忘れずに使えることです", "案A：保存期間は90日にする\n案B：色は赤にする\n推奨は案Aです。")
    talk.turn("推奨どおり承認します。ただし記事にも使うことを考えています", "90日にします。")
    talk.turn("書き手は当面そのままです\n画面の色は青にします。目が疲れるからです", "青にしました。")
    talk.turn("音声の入力は次の版で検討します")
    talk.turn("画面の色は青をやめます", "やめました。")
    talk.turn("記録の形式は1行1件のファイルに決めました。ツールで読みやすいからです")
    talk.turn("この作業では試験だけを行うことに決めました")
    code, text = room.load(talk).run(Reader(READS))
    assert code == 0, text
    return room


@pytest.fixture(scope="module")
def made():
    """会話の取り込みと読み取りまで済ませた場所。試験ごとに、写して使う。"""
    folder = Path(os.path.realpath(tempfile.mkdtemp(prefix="acm-approval-test-")))
    (folder / "made").mkdir()
    yield build(Room(folder / "made"))
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def room(made, tmp_path):  # noqa: F811
    return made.copy(tmp_path / "room")


def changed(room, before):
    after = tree(room.folder)
    return {k.replace("\\", "/") for k in before.keys() | after.keys() if before.get(k) != after.get(k)}


LOOKING = ("/review", "/review all", "/list", "/list 2", "/list 4", "/list まとめ", "/list 済", "/list 青", "/more", "/show 1", "/show d001", "/source 1", "/edit 1",
           "/edit 1 文 直した文", "/edit 1 性質", "/decisions", "/decisions d001", "/pending", "/revert", "/help")


# --- 見るだけ・何もしない ---


def test_looking_changes_nothing_and_a_plain_sentence_is_not_taken(room):
    before = tree(room.folder)
    shown = room.type(*LOOKING, "こんにちは", "y", "/unknown", "")
    assert shown.count("[できません]") == 3 and "文は受け取りません（AI にも記録にも送っていません）" in shown and "知らないコマンドです：/unknown" in shown
    assert changed(room, before) == {"memory/events/store.json"}  # 記憶ストアの識別の記録（初めての起動だけ）
    before = tree(room.folder)
    room.type(*LOOKING, "exit")
    assert changed(room, before) == set()


def test_nothing_has_to_be_reviewed(room):
    before = room.log()
    first = room.type("exit")
    assert "必ず見るもの 2 発言（読み取り 2 件）" in first and "確かめなくても、未確認のまま残ります" in first and "AI は呼びません" in first
    room.approve(FORM)  # 1件だけを確かめて、ほかは残してよい
    again = room.type()
    assert room.verdicts() == {FORM: cand.APPROVED} and "必ず見るもの 2 発言（読み取り 2 件）" in again and "確かめた候補：承認済み 1 件・承認しなかった 0 件" in again
    assert room.log().startswith(before) and room.must() == {AIM: ["purpose"], NINETY: ["registered"]}


LOOSE = "[確認] ほかに、登録済みの判断に結ばれなかった「変更」「取り消し」「却下」が 1 件あります"


def test_changes_linked_to_nothing_are_never_passed_over_in_silence(room):
    """必ず見るものを片付けても、結ばれなかった「変更」などが残っていれば、そう示す（利用者の条件。2026-12-29）。"""
    first = room.type()
    assert first.index("必ず見るものに入れていないもの") < first.index(LOOSE) < first.index("承認は /approve 番号")
    shown = room.type(f"/disapprove {room.key(AIM)} {room.key(NINETY)}", "y").split("件を記録しました")[1]
    assert f"必ず見るものは、残り 0 発言です（/review）\n{LOOSE}（/review all）" in shown
    shown = room.type(f"/approve {room.key(FORM)}", "y").split("[登録]")[1]
    assert LOOSE in shown and "新しく入りました" not in shown
    shown = room.type(f"/disapprove {room.key(STOP)}", "y").split("件を記録しました")[1]
    assert "残り 0 発言です（/review）\n登録済みの判断に結ばれなかった「変更」「取り消し」「却下」は、0 件です" in shown and "[確認] ほかに" not in shown
    assert "は、0 件です\n\n承認は /approve 番号" in room.type()


def test_a_change_that_loses_its_registered_decision_is_named(room):
    """登録を取り消すと、その判断への「取り消し」は、必ず見るものから、結ばれなかったものへ移る。黙って減ったように見せない。"""
    assert "[確認] 必ず見るものに、新しく入りました" in room.approve(BLUE) and STOP in room.must()
    shown = room.type("/revert dc003", "y")
    assert STOP not in room.must() and re.search(rf"\[確認\] 結ばれなかった「変更」「取り消し」「却下」に、新しく入りました：\[\d+\] 取り消し .+「{STOP}」", shown)
    assert "必ず見るものは、残り 2 発言です（/review）\n" + LOOSE in shown and "必ず見るものに、新しく入りました" not in shown


def test_the_screen_shows_what_is_left_out_of_the_must_see(room):
    shown = room.type("/list", "/list 4", "/list まとめ", "/review all")
    assert "②続く方針の決定 2 件・③続く方針かを決められない決定 0 件（/list）・④そのほか（見たいときだけ見る） 2 件（/list 4）" in shown
    assert "登録済みの判断に関係する決定 0 件（/review all）" in shown and shown.count(f"{LOOSE}（/review all）。AI が結び漏れた、登録済みの判断への変更や、「採らない」と決めた続く方針が、") == 2
    assert "登録済みの判断の下にまとめた発言 1 件（/list まとめ）" in shown
    listed, rest, merged, everything = [part.split("\n確認> ")[0] for part in shown.split("確認> /")[1:]]
    assert FORM in listed and BLUE in listed and VOICE in rest and TASK in rest and STAY in merged and "維持・未確認（d002 の下）" in merged
    assert STOP in everything.split("結ばれなかった")[1]


def test_a_long_list_is_shown_page_by_page(room, monkeypatch):
    monkeypatch.setattr(ui, "PAGE", 1)
    shown = room.type("/list", "/more", "/more")
    first, second, third = shown.split("確認> /")[1:]
    assert FORM in first and "ほかに 1 件（続きは /more）" in first and BLUE in second and "ほかに" not in second and "続きはありません" in third


def test_the_numbers_stay_with_the_candidates_while_the_screen_is_open(room):
    shown = room.type("/list", "/approve ３", "y", "/list 済", "/LIST", "/show 4", "/approve 9")
    assert f"[3] 決定・未確認 2026-12-18 09:10「{FORM}」" in shown and f"[4] 取り消し・未確認 2026-12-18 09:04「{BLUE}」" in shown
    assert f"[3] 決定・承認済み（d003 の下） 2026-12-18 09:10「{FORM}」" in shown  # 登録しても、番号は変わらない。全角の番号でも選べる
    assert shown.count(f"[4] 取り消し・未確認 2026-12-18 09:04「{BLUE}」") == 2 and f"{room.key(BLUE)}\n" in shown.split("確認> /show 4")[1]
    assert "[できません] 番号 9 は、まだ表示していません" in shown


def test_the_whole_utterance_and_the_answer_it_points_to_are_shown(room):
    shown = room.type(f"/source {room.key(NINETY)}", f"/source {room.key(BLUE)}", "/source d001")
    change, color, registered = shown.split("確認> /source ")[1:]
    assert "案A：保存期間は90日にする\n案B：色は赤にする\n推奨は案Aです。" in change and "推奨どおり承認します。ただし記事にも使うことを考えています" in change
    assert "書き手は当面そのままです\n画面の色は青にします。目が疲れるからです" in color
    assert "直前の AI の回答" in color and "AI は、この回答を指しているとは読んでいません" in color and "90日にします。" in color
    assert "[できません] d001 は、登録済みの判断です" in registered


# --- 承認：見せたものを、出典つきで登録する ---


def test_what_is_registered_is_what_was_shown_with_its_source(room):
    before, event = room.log(), room.book().events[room.key(FORM)]
    shown = room.approve(FORM)
    for line in (f"判断 d003 として登録する内容\n  内容：「{FORM}」", "方針の性質：現時点の技術選択（AI の読み取り。根拠「記録の形式は1行1件のファイルに決めました」）",
                 "理由：「ツールで読みやすいからです」（利用者の発言の抜き出し）", "時期：記録なし", "元の読み取り（AI。人は未確認）",
                 "原文：「記録の形式は1行1件のファイルに決めました。ツールで読みやすいからです」", "登録しますか？（y/N）",
                 f"[登録] 判断 d003「{FORM}」。取り消すには /revert dc003"):
        assert line in shown
    assert room.log().startswith(before) and len(room.rows()) == 3  # 前からある行は、1バイトも変わらない
    state = room.state()
    kept, change = state["decisions"]["d003"], state["changes"]["dc003"]
    assert (kept["statement"], kept["status"], kept["reason"], kept["effective_text"], kept["nature"], kept["kind"], kept["targets"]) == (
        FORM, "active", "ツールで読みやすいからです", None, "technology", "decision", [])
    assert (kept["evidence"], kept["uttered_at"], kept["approved_by"]) == ("記録の形式は1行1件のファイルに決めました", event.at.astimezone().isoformat(), "dc003")
    assert kept["nature_basis"] == {k: event.nature_basis[k] for k in ("utterance_id", "quote", "start", "end")} and kept["nature_basis"]["quote"] == kept["evidence"]
    assert kept["gid"].startswith("dec-")  # 統合しても変わらない ID も、ふつうの登録と同じに付ける
    source = kept["candidate"]
    assert (source["id"], source["content_sha256"], source["session_id"], source["utterance_id"]) == (
        event.id, cand.content_sha256(event), S1, event.utterance_id)
    assert change["approval_input"] == "y" and change["mode"] == dm.MODE_CONFIRMED
    assert change["presented"] in shown.replace("\n\n登録しますか", "\n登録しますか")  # 残した文面は、画面に出したものと同じ
    assert room.cli("verify")[0] == 0


def test_the_source_can_be_checked_against_the_conversation(room):
    room.approve(NINETY, "replace", "d001")
    room.type(f"/approve {room.key(FORM)} {room.key(TASK)}", "y", f"/approve {room.key(STAY)} end d002", "y", "/purpose 過去の判断を忘れないこと", "y")
    out = io.StringIO()
    code = audit.main(["--data-dir", str(room.decisions.parent), "--devlog", str(room.devlog), "--json"], out)
    report = json.loads(out.getvalue())
    assert code == 0 and report["summary"]["error"] == 0 and report["links"]["decision_candidates"] == {"verified": 4}


def test_every_text_of_a_batch_is_kept_with_its_own_registration(room):
    shown = room.type(f"/approve {room.key(TASK)}、{room.key(FORM)}", "y")
    first, second = room.state()["changes"]["dc003"], room.state()["changes"]["dc004"]
    assert "以上の 2 件を登録しますか？（y/N）" in shown and len(room.rows()) == 3  # 1回の承認は、1行にまとめて書く
    assert room.status() == {"d001": "active", "d002": "active", "d003": "active", "d004": "active"}
    assert len({d.get("gid") for k, d in room.state()["decisions"].items() if k in ("d003", "d004")} - {None}) == 2
    assert first["presented"].startswith("1件目：判断 d003 として登録する内容") and FORM in first["presented"] and TASK not in first["presented"]
    assert second["presented"].startswith("2件目：判断 d004 として登録する内容") and TASK in second["presented"]  # 発言の順に並べる
    assert "「その作業限り」の判断です。登録すると、これからの開発 AI にも渡り続けます" in second["presented"]


def test_the_approval_is_recorded_first_as_an_event_of_the_user(room):
    room.approve(FORM)
    folder = room.decisions.parent / "events"
    assert primary.verify(folder)["errors"] == []
    origin, = primary.load_store(folder)["origins"]
    found = [e for s in primary.scan_origin(folder, origin["origin_id"]).sessions.values() for e in s.events]
    made, = [e for e in found if e["kind"] == primary.KIND_DECISION]
    said = {e["event_id"]: e for e in found}[made["refs"][0]["event_id"]]
    assert made["refs"][0]["rel"] == "approved_by" and made["actor"]["role"] == "user" and made["ext"]["basis"] == primary.BASIS_HUMAN_APPROVED
    assert said["body"]["line"]["content"] == "y" and room.rows()[-1]["event_id"] == made["event_id"]
    assert f"/approve {room.key(FORM)}" in [e["body"].get("text") for e in found]  # 登録を始めた操作も残る
    texts = [json.loads(line)["content"] for line in (room.decisions.parent / "conversation.jsonl").read_text(encoding="utf-8").splitlines()]
    assert texts == [room.state()["changes"]["dc003"]["presented"], "y"]  # 会話原文には、見せた文面と、その答え


def test_nothing_shown_before_the_y_is_kept_only_in_the_screen(room):
    """見せる前に、書けることを確かめている。見せたものは、y の後の登録と同じ。"""
    made = room.prepare(NINETY, how=ap.REPLACE, target="d001")
    (presented, events), = made.drafts
    room.approve(NINETY, "replace", "d001")
    added = room.rows()[-1]["events"]
    assert [{k: v for k, v in e.items() if k in made_ and k not in ("mode",)} for e, made_ in zip(added, events)] == [
        {k: v for k, v in e.items() if k != "mode"} for e in events] and len(added) == len(events) == 3
    assert presented == added[0]["presented"] == added[2]["presented"] and "presented" not in added[1]


# --- y 以外では、何も変わらない ---


@pytest.fixture
def waiting(room):
    """確認待ちの変更（dp001）・登録（dc005）・「承認しない」（rv0001）が1つずつある場所。"""
    room.type(f"/approve {room.key(NINETY)} replace d001", "y", "/revert dc004", "y", f"/approve {room.key(FORM)}", "y", f"/disapprove {room.key(TASK)}", "y")
    assert room.status() == {"d001": "active", "d002": "active", "d003": "pending", "d004": "active"} and list(room.reviews()) == ["rv0001.json"]
    return room


def operations(room):
    return [f"/approve {room.key(VOICE)}", f"/approve {room.key(STAY)} replace d002", f"/approve {room.key(STAY)} correct d002", f"/approve {room.key(STAY)} end d002",
            f"/disapprove {room.key(BLUE)}", "/purpose 過去の判断を忘れないこと", "/confirm dp001", "/reject dp001", "/revert dc005", "/revert rv0001"]


def test_only_y_changes_anything(waiting):
    before, reviews = waiting.log(), waiting.reviews()
    commands = operations(waiting)
    answers = ["n", "", " ", "N", "yes", "はい", "ｙ", "y y", "/approve 1", "/confirm dp001", "1"]
    pairs = [*((command, "n") for command in commands), *((commands[0], answer) for answer in answers)]
    shown = waiting.type(*(text for pair in pairs for text in pair))
    assert shown.count("（y/N）") == len(pairs) and "[できません]" not in shown
    assert waiting.log() == before and waiting.reviews() == reviews
    for command in commands[:1] + commands[4:5]:
        assert waiting.type(command, " y ") and (waiting.log(), waiting.reviews()) != (before, reviews)  # y なら、書く
        before, reviews = waiting.log(), waiting.reviews()


def test_leaving_instead_of_answering_changes_nothing(waiting):
    before, reviews = waiting.log(), waiting.reviews()
    commands = operations(waiting)
    for command, leave in [*((command, EOFError) for command in commands), (commands[0], KeyboardInterrupt), (commands[0], "exit"), (commands[4], "QUIT")]:
        assert "終了しました）。何も変更していません" in waiting.type(command, leave), command
    assert waiting.type("y")  # 次の起動の y は、前の文面への答えにならない
    assert waiting.log() == before and waiting.reviews() == reviews


def test_an_answer_belongs_to_one_text_only(room):
    before = room.log()
    shown = room.type(f"/approve {room.key(FORM)}", "n", "y", f"/approve {room.key(FORM)}", "", "Y")
    assert room.log() == before and "実行しませんでした。何も変わっていません（候補は未確認のままです）" in shown and "[中止]" in shown


def test_a_text_that_could_not_be_shown_is_not_answered(room):
    before, session = room.log(), room.session()

    def broken(text):
        if "登録しますか" in text:
            raise OSError("表示できません")
    lines = iter([f"/approve {room.key(FORM)}", "y"])
    with pytest.raises(OSError):
        ui.run_review(session, room.desk(), lambda prompt: next(lines), broken)
    assert session.awaiting_decision is None and session.prepared_decision is None and room.log() == before


# --- 変更：1件ずつ。取り消すと、元に戻る ---


@pytest.mark.parametrize("how, word, status, text", [
    ("replace", "置き換え", "superseded", "d001 を置き換えますか？"), ("correct", "訂正", "corrected", "d001 を訂正しますか？"), ("end", "終了", "ended", "d001 を終了しますか？")])
def test_a_change_is_made_with_one_answer_and_can_be_taken_back(room, how, word, status, text):
    before, kept = room.log(), room.state()["decisions"]["d001"]
    shown = room.type(f"/approve {room.key(NINETY)} {word} D001", "y")
    assert text in shown and f"いまの判断：d001（有効）「{KEEP}」" in shown and "内容・理由・根拠は記録に残ります" in shown and "新しい判断は登録しません" in shown or how != "end"
    after = room.state()["decisions"]
    new = {} if how == "end" else {"d003": "active"}
    assert room.status() == {"d001": status, "d002": "active", **new} and room.verdicts() == {NINETY: cand.APPROVED}
    assert room.log().startswith(before) and len(room.rows()) == 3  # 登録・確認待ち・確定を、1行にまとめて書く
    assert {k: after["d001"][k] for k in ("statement", "reason", "evidence")} == {k: kept[k] for k in ("statement", "reason", "evidence")}
    if new:
        assert (after["d003"]["supersedes"], after["d001"]["superseded_by"]) == ("d001", "d003")
    assert room.must() == {AIM: ["purpose"]} and room.cli("verify")[0] == 0
    change = room.rows()[-1]["events"][-1]["change_id"]
    shown = room.type(f"/revert {change}", "y")
    assert "dp001 は、確認待ちに戻りました。やめるには /reject dp001" in shown
    back, moved = room.state()["decisions"]["d001"], ("updated_at", "change_ids", "last_change")
    assert {k: v for k, v in back.items() if k not in moved} == {k: v for k, v in kept.items() if k not in moved}
    assert room.verdicts() == {NINETY: cand.WAITING} and room.must() == {AIM: ["purpose"], NINETY: ["registered"]}
    room.type("/reject dp001", "y")
    assert room.status() == {"d001": "active", "d002": "active", **{k: "rejected" for k in new}} and room.verdicts() == {}
    room.approve(NINETY, how, "d001")  # もう一度、承認できる
    assert room.status()["d001"] == status and room.verdicts() == {NINETY: cand.APPROVED} and room.cli("verify")[0] == 0


def test_a_change_taken_back_can_be_confirmed_again(room):
    room.approve(NINETY, "replace", "d001")
    assert "確定を取り消したので" not in room.cli("list")[1]
    room.type("/revert dc004", "y")
    assert "確定を取り消したので、確認待ち（dp001）" in room.cli("list")[1]  # 登録済みの判断の下に示す候補が、承認済みに見えないように
    shown = room.type(f"/approve {room.key(NINETY)} replace d001", f"/disapprove {room.key(NINETY)}", "/pending", "/confirm dp001", "y")
    assert shown.count("確認待ちです（dp001）。もう一度確定するには /confirm dp001、やめるには /reject dp001") == 2
    assert "発言の抜き出し（全文は、取り込んだ会話にあります）: 推奨どおり承認します" in shown and "発言（全文）" not in shown
    assert room.status() == {"d001": "superseded", "d002": "active", "d003": "active"} and room.verdicts() == {NINETY: cand.APPROVED}


def test_the_earlier_decision_can_be_kept_beside_the_new_one(room):
    shown = room.approve(NINETY, "add")
    kept = room.state()["decisions"]
    assert "d001 は、有効なまま残します" in shown and room.status() == {"d001": "active", "d002": "active", "d003": "active"}
    assert kept["d003"]["related"] == ["d001"] and kept["d001"]["superseded_by"] is None and room.verdicts() == {NINETY: cand.APPROVED}


def test_a_change_of_what_has_already_ended_is_registered_as_a_new_decision(room):
    room.approve(TASK, "end", "d001")
    assert f"[登録] 判断 d003「{NINETY}」" in room.approve(NINETY) and room.status() == {"d001": "ended", "d002": "active", "d003": "active"}


def test_a_target_the_ai_did_not_point_to_is_accepted_only_with_a_warning(room):
    shown = room.type(f"/approve {room.key(NINETY)} replace d002")
    assert "AI は、この候補を d002 に結び付けていません。対象が正しいか、確かめてください" in shown and f"いまの判断：d002（有効）「{ONE}」" in shown
    assert "d001（有効）「保存期間は30日とする。」：AI が、これへの「変更」と読んだ" in shown
    shown = room.type(f"/approve {room.key(FORM)} end d001")
    assert "AI は、この発言を「決定」と読んでいます。やめるという発言か、原文で確かめてください" in shown


REFUSED = {
    "{NINETY}": "登録済みの d001 への「変更」と読まれています。自動では、どちらとも決めません",
    "{STAY}": "登録済みの d002 への同じ内容か、続けるという発言と読まれています",
    "{NINETY} replace": "置き換えの対象（d001 など）を指定してください",
    "{NINETY} replace d009": "このプロジェクトに d009 という判断・目的はありません",
    "{NINETY} replace d001 d002": "余分な指定があります：d002",
    "{NINETY} add d001": "余分な指定があります：d001",
    "{NINETY} emphasis d001": "重点の変更は、目的だけに使います",
    "{AIM} replace d001": "種類が違います",
    "{FORM} {TASK} add": "「別の判断として登録」は、1件ずつ承認してください",
    "{FORM} {NINETY} replace d001": "「置き換え」は、1件ずつ承認してください",
    "{FORM} {FORM}": "同じ候補が、重ねて選ばれています",
    "{FORM} {VOICE}": "まだ決まっていない（保留）と読まれているため、まとめては承認できません",
    "{FORM} ex-0000.1": "ex-0000.1",
    "{FORM} remove": "分からない指定です：remove",
    "d001": "登録済みの判断です。候補の番号か ID を指定してください",
    "": "番号を指定してください", "abc": "番号を指定してください", "0": "番号 0 は、まだ表示していません",
}


def test_what_cannot_be_approved_is_refused_with_a_reason_before_anything_is_shown(room):
    before = tree(room.folder)
    names = {k: room.key(globals()[k]) for k in ("AIM", "NINETY", "STAY", "VOICE", "FORM", "TASK")}
    shown = room.type(*(f"/approve {rest.format(**names)}" for rest in REFUSED))
    parts = shown.split("確認> /approve")[1:]
    for (rest, why), part in zip(REFUSED.items(), parts, strict=True):
        assert "[できません]" in part and why in part and "y/N" not in part, (rest, part)
    assert changed(room, before) == {"memory/events/store.json"}  # 断った操作は、記録にも残さない


def test_at_most_ten_are_approved_at_once(room):
    ids = tuple(f"ex-{n}.1" for n in range(11))
    with pytest.raises(ap.ApprovalError, match="1回に選べるのは 10 件まで"):
        room.desk().prepare(ap.Request(ap.APPROVE, ids))
    with pytest.raises(ap.ApprovalError, match="1回に選べるのは 10 件まで"):
        room.desk().prepare(ap.Request(ap.DISAPPROVE, ids))


# --- 二重に登録しない ---


def test_the_same_candidate_is_approved_only_once(room):
    room.approve(FORM)
    before = room.log()
    shown = room.type(*(f"/approve {room.key(FORM)} {how}" for how in ("", "add", "end d003", "replace d001")), f"/disapprove {room.key(FORM)}")
    assert shown.count("は、承認済みです（d003）。やり直すなら、先に /revert") == 5 and room.log() == before
    room.type("/revert dc003", "y")
    assert room.verdicts() == {} and room.status()["d003"] == "reverted"
    room.approve(FORM)  # 登録を取り消したら、また選べる
    assert room.verdicts() == {FORM: cand.APPROVED} and room.status()["d004"] == "active"


def test_the_same_text_is_not_registered_twice(room):
    room.approve(FORM)
    before = room.log()
    shown = room.type(f"/edit {room.key(TASK)} 文  {FORM} ", f"/approve {room.key(TASK)}")
    assert f"同じ内容の判断があるので、登録しません: d003（有効）「{FORM}」" in shown
    shown = room.type(f"/edit {room.key(BLUE)} 文 同じ文", f"/edit {room.key(TASK)} 文 同じ文", f"/approve {room.key(BLUE)} {room.key(TASK)}")
    assert "同じ内容の判断があるので、登録しません: d004（一緒に登録するもの）「同じ文」" in shown and room.log() == before


def test_a_batch_is_checked_as_if_approved_one_by_one(room):
    room.more(S2, "2026-12-19T00:00", ["記録の形式は1行1件のままにします", "記録の形式は1件1ファイルに変えます", "通知の音は鳴らしません"],
              {"記録の形式は1行1件のままにします": [{"event": "affirm", "statement": "記録の形式は1行1件のままにする。"}],
               "記録の形式は1件1ファイルに変えます": [{"event": "change", "statement": "記録の形式は1件1ファイルにする。"}],
               "通知の音は鳴らしません": [{"statement": "通知の音は、鳴らさない。"}]},
              [("1行1件のままに", "1行1件のファイルに", "same"), ("1件1ファイルに", "1行1件のファイルに", "related")])
    before = room.log()
    keys = {name: room.key(text) for name, text in (("form", FORM), ("stay", "記録の形式は1行1件のままにする。"), ("move", "記録の形式は1件1ファイルにする。"),
                                                     ("sound", "通知の音は、鳴らさない。"))}
    shown = room.type(f"/approve {keys['form']} {keys['stay']}", f"/approve {keys['move']} {keys['sound']} {keys['form']}")
    assert shown.count(f"一緒に選んだ候補 {keys['form']} と同じ件か、それを変える・やめるものと読まれているため、まとめては承認できません") == 2
    assert room.log() == before
    shown = room.type(f"/approve {keys['form']} {keys['sound']}", "y", f"/approve {keys['move']}", f"/approve {keys['move']} replace d003", "y")
    assert "[確認] 必ず見るものに、新しく入りました" in shown and "登録済みの d003 への「変更」と読まれています" in shown  # 先に1件を登録すると、変更だと分かる
    assert room.status() == {"d001": "active", "d002": "active", "d003": "superseded", "d004": "active", "d005": "active"}


def test_similar_registered_decisions_are_shown_but_not_decided(room):
    room.more(S2, "2026-12-19T00:00", ["保存期間は45日とします", "保存期間は60日とします"],
              {"保存期間は45日とします": [{"statement": "保存期間は45日とする。"}], "保存期間は60日とします": [{"statement": "保存期間は60日とする。"}]})
    first, second = room.key("保存期間は45日とする。"), room.key("保存期間は60日とする。")
    shown = room.type(f"/approve {first} {second}")
    assert shown.count("d001（有効）「保存期間は30日とする。」：文が近い") == 2 and "d003（一緒に登録するもの）「保存期間は45日とする。」：文が近い" in shown
    assert "以上の 2 件を登録しますか？（y/N）" in shown  # 似ているだけでは、止めない。人が決める


# --- 見せた後に変わっていたら、実行しない ---


def test_an_approval_holds_only_for_what_was_shown(room):
    form, reads = room.key(FORM), {**READS, "記録の形式は1行1件のファイルに決めました": [{"statement": "記録の形式を決めた。", "nature": "durable"}]}

    def disapproved():  # 別の画面で「承認しない」とされた
        cand.save_review(room.store, PROJECT, cand.DISAPPROVE, [{**ap.source_of(room.book().events[form]), "around": []}])
        return "y"

    def withdrawn():  # 「やめる」という、その後の発言が読まれた
        room.more(S2, "2026-12-19T00:00", ["記録の形式の件はやめます"], {"記録の形式の件はやめます": [{"event": "withdraw", "statement": "その形式をやめる。"}]},
                  [("その形式をやめる", "1行1件のファイル", "same")])
        return "y"

    def read_again():
        room.read_again(reads)
        return "y"
    before = room.log()
    for change, why in ((disapproved, "もう一度、内容を確かめてください"), (withdrawn, "もう一度、内容を確かめてください"), (read_again, "いまは使っていない読み取りです")):
        shown = room.type(f"/approve {form}", change)
        assert "[候補の承認] 実行しませんでした：表示した後に、候補か判断の記憶が変わっています" in shown and why in shown and room.log() == before
    assert room.verdicts() == {}


def test_what_has_nothing_to_do_with_the_text_does_not_stop_it(room):
    def grown():
        room.more(S2, "2026-12-19T00:00", ["通知の音は鳴らしません"], {"通知の音は鳴らしません": [{"statement": "通知の音は、鳴らさない。"}]})
        return "y"
    room.type(f"/approve {room.key(FORM)}", grown)
    assert room.verdicts() == {FORM: cand.APPROVED}


@pytest.mark.parametrize("lose", ["ledger", "conversation"])
def test_nothing_is_written_when_the_records_cannot_be_trusted_anymore(room, lose):
    def changed_outside():
        if lose == "ledger":
            room.decide("ほかから足された判断", number=3)
        else:
            shutil.rmtree(room.devlog)
        return "y"
    shown = room.type(f"/approve {room.key(FORM)}", changed_outside)
    assert "[候補の承認] 実行しませんでした：表示した後に" in shown and FORM not in room.log().decode("utf-8")


# --- 書き込みの失敗と中断 ---


class Killed(BaseException):
    """書き込みの途中でプロセスが止まったことの代わり。"""


def raises(error):
    def work(*args, **kwargs):
        raise error
    return work


@pytest.mark.parametrize("how, status", [(["replace", "d001"], {"d001": "superseded", "d002": "active", "d003": "active"}),
                                         (["end", "d001"], {"d001": "ended", "d002": "active"})], ids=["replace", "end"])
def test_an_approval_killed_before_the_ledger_is_written_is_completed_at_the_next_start(room, monkeypatch, how, status):
    before = room.log()
    with monkeypatch.context() as patched:
        patched.setattr(dm, "append_events", raises(Killed()))
        with pytest.raises(Killed):
            room.approve(NINETY, *how)
    assert room.log() == before
    session = room.session()
    assert any("1 件を、判断の記憶へ補いました" in m for m in session.startup_messages) and room.status() == status  # 登録と変更は、ばらばらにならない
    assert room.verdicts() == {NINETY: cand.APPROVED} and room.cli("verify")[0] == 0
    room.type()
    assert room.status() == status and len(room.rows()) == 3


def test_an_approval_killed_before_the_event_is_written_leaves_nothing(room, monkeypatch):
    before, session = room.log(), room.session()
    with monkeypatch.context() as patched:
        patched.setattr(session, "_append_decisions", raises(Killed()))
        with pytest.raises(Killed):
            room.type(f"/approve {room.key(FORM)}", "y", session=session)
    assert room.type() and room.log() == before and room.verdicts() == {}


def test_a_failed_write_is_told_and_stops_further_writing(room, monkeypatch):
    before, session = room.log(), room.session()
    with monkeypatch.context() as patched:
        patched.setattr(dm, "append_events", raises(DecisionError("書けません")))
        shown = room.type(f"/approve {room.key(FORM)}", "y", f"/approve {room.key(BLUE)}", session=session)
    assert "[候補の承認] 書き込みに失敗しました：判断の記憶へ記録を写せませんでした（一次記憶には記録済みで、次の起動時に補います）" in shown
    assert "[できません] 判断の記憶の書き込みを停止しています" in shown and room.log() == before
    assert room.type() and room.verdicts() == {FORM: cand.APPROVED}


def test_an_interruption_while_writing_ends_the_screen(room, monkeypatch):
    with monkeypatch.context() as patched:
        patched.setattr(dm, "append_events", raises(KeyboardInterrupt()))
        shown = room.type(f"/approve {room.key(FORM)}", "y", code=1)
    assert shown.endswith("[中断] 途中で止めました。書いたかどうかは、次に起動したときに確かめてください（/decisions・/revert）")
    assert room.type() and room.verdicts() == {FORM: cand.APPROVED}


def test_the_first_approval_makes_the_ledger(room):
    form = room.key(FORM)
    room.decisions.unlink()
    shown = room.type()
    assert "[確認] 判断のログは、まだありません。場所が違うときは、承認しないで終了し" in shown and "登録済み 0 件" in shown and not room.decisions.exists()
    room.type(f"/approve {form}", "y")
    assert room.status() == {"d001": "active"} and room.verdicts() == {FORM: cand.APPROVED}


# --- 会話での「取り消し」「却下」「保留」と、人の承認は、別のもの（docs/candidates.md 7.1 の4つの条件） ---


def test_what_is_said_later_never_changes_an_approved_decision(room):
    shown = room.approve(BLUE)
    assert "会話の中で、後から「取り消し」になったと読まれています" in shown and "[確認] 必ず見るものに、新しく入りました" in shown
    before = room.log()
    assert room.must() == {AIM: ["purpose"], NINETY: ["registered"], STOP: ["registered"]}  # 誤った取り消しで、黙って外れない
    room.more(S2, "2026-12-19T00:00", ["青は採らないことにします", "青は次の版に回します"],
              {"青は採らないことにします": [{"event": "decline", "statement": "青を採らない。"}], "青は次の版に回します": [{"event": "defer", "statement": "青を次の版に回す。"}]},
              [("青を採らない", BLUE, "same"), ("青を次の版に回す", BLUE, "same")])
    assert room.log() == before and room.status()["d003"] == "active"  # 1. 承認済みの記憶は、変わらない
    assert room.must() == {AIM: ["purpose"], NINETY: ["registered"], STOP: ["registered"], "青を採らない。": ["registered"]}
    shown = room.type(f"/show {room.key(BLUE)}", "/list まとめ", f"/show {room.key(STOP)}")
    for line in (f"決定・承認済み「{BLUE}」", f"取り消し「{STOP}」", "却下「青を採らない。」", "保留「青を次の版に回す。」", f"登録済み「{BLUE}」 d003"):
        assert line in shown  # 2. 元の候補・状態の変化・出典が残る
    listed = room.cli("list")[1]
    assert f"  取り消しの候補 [変更の候補・未確認]：2026-12-18 09:08「{STOP}」" in listed  # 3. AI の認識と、人の承認を分ける
    assert room.verdicts() == {BLUE: cand.APPROVED}


def test_every_standing_is_told_apart(room):
    room.type(f"/approve {room.key(FORM)}", "y", f"/approve {room.key(NINETY)} replace d001", "y", "/revert dc005", "y", f"/disapprove {room.key(TASK)} 終わった作業", "y",
              f"/approve {room.key(STAY)} end d002", "y")
    shown = room.type("/list 済", "/list", "/list 4", "/review", "/decisions", f"/show {room.key(TASK)}")
    for line in (f"決定・承認済み（d003 の下） 2026-12-18 09:10「{FORM}」", f"変更・確定を取り消し、確認待ち（d004 の下） 2026-12-18 09:02「{NINETY}」",
                 f"決定・承認しなかった 2026-12-18 09:12「{TASK}」", f"維持・承認済み（d002 の下） 2026-12-18 09:04「{STAY}」", f"取り消し・未確認 2026-12-18 09:04「{BLUE}」",
                 f"保留・未確認 2026-12-18 09:06「{VOICE}」", f"[決定・未確認] ① 2026-12-18 09:00「{AIM}」", f"d001（有効）{KEEP}", f"d002（終了）{ONE}", f"d004（確認待ち）{NINETY}",
                 "会話での状態：決定・承認しなかった", "「承認しない」とした（rv0001） メモ「終わった作業」"):
        assert line in shown, line
    data = room.json("list")
    reviewed = {k: v["status"] for t in data["topics"] for k, v in t["reviewed"].items()}
    assert reviewed == {room.key(FORM): "approved", room.key(NINETY): "waiting", room.key(TASK): "disapproved", room.key(STAY): "approved"}
    assert {k: data["counts"][k] for k in ("approved", "disapproved", "must_utterances")} == {"approved": 2, "disapproved": 1, "must_utterances": 2}
    states = {t["statement"]: t["state"] for t in data["topics"]}
    assert states[TASK] == "decided" and states[BLUE] == "withdrawn" and states[VOICE] == "deferred"  # 会話での状態は、人の確認で変わらない


def test_the_course_of_the_reviews_is_kept(room, monkeypatch):
    clock = [datetime(2026, 12, 20, tzinfo=timezone.utc)]

    def tick(*args):
        clock[0] += timedelta(seconds=1)
        return clock[0].isoformat()
    monkeypatch.setattr(chat, "timestamp_now", tick)
    monkeypatch.setattr(intake, "now_iso", tick)
    room.type(f"/disapprove {room.key(NINETY)} まだ早い", "y", "/revert rv0001", "y", f"/approve {room.key(NINETY)} replace d001", "y", "/revert dc004", "y", "/reject dp001", "y",
              f"/approve {room.key(NINETY)} end d001", "y")
    data = room.json("show", room.key(NINETY))
    assert [(r["action"], r["id"], r["about"], r["memo"]) for r in data["reviews"]] == [
        ("disapprove", "rv0001", None, "まだ早い"), ("restore", "rv0002", None, None), ("approve", "dc003", "d003", None), ("replace", "dc004", "d001", None),
        ("revert", "dr001", "dc004", None), ("reject", "dj001", "dp001", None), ("end", "dc005", "d001", None)]
    shown = room.type(f"/show {room.key(NINETY)}")
    order = [shown.index(text) for text in ("「承認しない」とした（rv0001） メモ「まだ早い」", "「承認しない」の取り消し（rv0002）", "承認して登録（d003・dc003）", "承認して置き換え（d001・dc004）",
                                            "登録・変更の取り消し（dc004・dr001）", "確認待ちの却下（dp001・dj001）", "承認して終了（d001・dc005）")]
    assert order == sorted(order) and "人が確かめた結果：承認済み（登録済みの判断 d001" in shown


# --- 読み直し ---


def test_an_approval_follows_the_same_reading_after_reading_again(room):
    room.type(f"/approve {room.key(FORM)}", "y", f"/approve {room.key(NINETY)} replace d001", "y")
    before, old = room.log(), room.key(FORM)
    words = "記録は、1行に1件ずつ残す。"
    room.read_again({**READS, "記録の形式は1行1件のファイルに決めました": [{"statement": words, "nature": "durable"}]})
    assert room.key(words) != old and room.verdicts() == {words: cand.APPROVED, NINETY: cand.APPROVED} and room.must() == {AIM: ["purpose"]}
    shown = room.type("/list 済", f"/show {room.key(words)}", f"/approve {room.key(words)}")
    assert f"決定・承認済み（d003 の下） 2026-12-18 09:10「{words}」" in shown and "は、承認済みです（d003）" in shown
    assert room.log() == before and room.state()["decisions"]["d003"]["statement"] == FORM and room.cli("verify")[0] == 0  # 登録した内容は、変わらない


@pytest.mark.parametrize("readings", [
    [{"event": "change", "statement": FORM}], [{"statement": "形式を1行1件にする。"}, {"statement": "形式をファイルにする。"}]], ids=["event", "split"])
def test_a_reading_that_no_longer_matches_is_shown_again_with_the_earlier_approval(room, readings):
    room.approve(FORM)
    before = room.log()
    room.read_again({**READS, "記録の形式は1行1件のファイルに決めました": readings})
    keys = [room.key(r["statement"]) for r in readings]
    assert room.verdicts() == {} and room.log() == before  # 別の読み取りになったので、承認済みとは示さない。登録は、そのまま残る
    shown = room.type(f"/show {keys[0]}", f"/approve {keys[0]} {room.key(TASK)}", f"/edit {keys[0]} 文 別の文", f"/approve {keys[0]}")
    assert f"[確認] 前に、同じ所の候補から承認した、登録済みの判断 d003（有効）：「{FORM}」" in shown
    assert "前に、同じ所の候補を承認している（d003）ため、まとめては承認できません" in shown
    assert "[注意] 前に、同じ所の候補を承認しています（d003）。同じ内容なら、登録すると二重になります" in shown
    assert room.log() == before


def test_a_disapproval_is_not_carried_over_but_told(room):
    room.type(f"/disapprove {room.key(NINETY)} まだ早い", "y")
    assert room.must() == {AIM: ["purpose"]}
    room.read_again(READS)
    assert room.verdicts() == {} and room.must() == {AIM: ["purpose"], NINETY: ["registered"]}  # 読み直した後は、もう一度見せる
    shown = room.type(f"/approve {room.key(NINETY)} replace d001", "n", "/revert", "/revert rv0001", "y")
    assert shown.count("前に、同じ所の候補を「承認しない」としました（rv0001") == 1  # 必ず見るものの中で示す
    assert "[注意] 前に、同じ所の候補を「承認しない」としています（rv0001）" in shown and "[承認しない] rv0001" in shown
    assert f"- 「{NINETY}」" in shown and "（いまは使っていない読み取り）" in shown and "rv0001 を取り消しました（rv0002）" in shown and room.cli("verify")[0] == 0


# --- 承認しない ---


def test_a_disapproval_is_kept_outside_the_ledger_and_can_be_taken_back(room):
    before, form = room.log(), room.key(FORM)
    shown = room.type(f"/disapprove {room.key(NINETY)}、{form} まだ、決めない, 2 件とも", "y")
    assert "「承認しない」と記録する候補 2 件" in shown and "メモ：「まだ、決めない, 2 件とも」" in shown and "2 件を記録しました（rv0001。取り消すには /revert rv0001）" in shown
    assert room.log() == before and room.verdicts() == {NINETY: cand.DISAPPROVED, FORM: cand.DISAPPROVED} and room.must() == {AIM: ["purpose"]}
    record, = (json.loads(raw) for raw in room.reviews().values())
    assert (record["project"], record["action"], record["memo"], record["input"]) == (PROJECT, "disapprove", "まだ、決めない, 2 件とも", "y") and FORM in record["presented"]
    assert [c["statement"] for c in record["candidates"]] == [NINETY, FORM] and record["candidates"][0]["ai"][0]["quote"] == "保存期間は90日にする"
    listed = room.cli("list")[1]
    assert f"[決定・承認しなかった] 2026-12-18 09:10「{FORM}」" in listed and "「承認しなかった」と付いたもののほかは、すべて未確認です" in listed
    shown = room.type(f"/disapprove {form}", "/revert rv0001", "n", "/revert rv0002", "/revert rv0001", "y", "/revert rv0001", "/revert rv0002")
    assert "もう「承認しない」としています（rv0001）" in shown and "「承認しない」のままです" in shown and "rv0002 という確認の記録はありません" in shown
    assert "rv0001 を取り消しました（rv0002）。候補は未確認に戻りました" in shown and "rv0001 は、取り消し済みか" in shown and "rv0002 は、取り消しの記録です" in shown
    assert room.verdicts() == {} and room.must() == {AIM: ["purpose"], NINETY: ["registered"]} and list(room.reviews()) == ["rv0001.json", "rv0002.json"]
    assert room.log() == before and room.json("verify")["reviews"] == 2


def test_an_approval_wins_over_an_earlier_disapproval(room):
    room.type(f"/disapprove {room.key(FORM)}", "y")
    shown = room.approve(FORM)
    assert "[注意] この候補は、前に「承認しない」としています（rv0001）。承認すると、登録が優先されます" in shown and room.verdicts() == {FORM: cand.APPROVED}
    room.type("/revert dc003", "y")
    assert room.verdicts() == {FORM: cand.DISAPPROVED}  # 登録を取り消すと、前の記録に戻る


@pytest.mark.parametrize("event, back", [("decide", True), ("change", True), ("affirm", True), ("defer", False), ("raise", False), ("decline", False), ("withdraw", False)])
def test_a_disapproved_candidate_comes_back_when_it_is_said_again(room, event, back):
    room.type(f"/disapprove {room.key(FORM)}", "y")
    room.more(S2, "2026-12-19T00:00", ["形式の件の続きです"], {"形式の件の続きです": [{"event": event, "statement": "形式の件。"}]}, [("形式の件。", "1行1件のファイル", "same")])
    assert room.must() == {AIM: ["purpose"], NINETY: ["registered"], **({"形式の件。": ["again"]} if back else {})}
    shown = room.type()
    assert ("「承認しない」とした候補についての、その後の「" in shown and f"「承認しない」とした候補：2026-12-18 09:10「{FORM}」" in shown) == back
    if back:
        room.type(f"/disapprove {room.key('形式の件。')}", "y")
        assert "形式の件。" not in room.must()


def test_what_was_already_there_does_not_bring_a_disapproved_candidate_back(room):
    room.more(S2, "2026-12-19T00:00", ["形式の件の続きです"], {"形式の件の続きです": [{"statement": "形式の件。"}]}, [("形式の件。", "1行1件のファイル", "related")])
    room.type(f"/disapprove {room.key(FORM)}", "y")
    assert room.must() == {AIM: ["purpose"], NINETY: ["registered"]}


def broken(change):
    def work(record):
        record = {**record, **change}
        return {**record, "record_sha256": cand._hash({k: v for k, v in record.items() if k != "record_sha256"})}
    return work


@pytest.mark.parametrize("damage", [
    lambda r: {**r, "memo": "書き換えた"}, broken({"action": "approve"}), broken({"candidates": []}), broken({"review_id": "rv0009"}), broken({"project": None}),
    broken({"at": "昨日"}), broken({"kind": "candidate_call"}), broken({"candidates": [{"id": "ex-1.1"}]}), None],
    ids=["edited", "action", "empty", "name", "project", "time", "kind", "candidate", "not-json"])
def test_a_damaged_review_hides_nothing_and_stops_further_reviews(room, damage):
    room.type(f"/disapprove {room.key(NINETY)}", "y", f"/disapprove {room.key(FORM)}", "y")
    path = room.store / cand.REVIEWS_DIR / "rv0001.json"
    path.write_text(json.dumps(damage(json.loads(path.read_text(encoding="utf-8")))) if damage else "{", encoding="utf-8")
    assert room.verdicts() == {} and room.must() == {AIM: ["purpose"], NINETY: ["registered"]}  # 読めない記録が、どれの取り消しだったかは分からない
    code, listed = room.cli("list")
    assert code == 1 and "[壊れています] reviews/rv0001.json" in listed and "「承認しない」とした候補も、未確認として示しています" in listed and room.cli("verify")[0] == 1
    before = room.reviews()
    shown = room.type(f"/disapprove {room.key(TASK)}", "/revert rv0002", f"/approve {room.key(FORM)}", "y")
    assert shown.count("[できません] 確認の記録に、読めないものがあるため、書けません") == 2 and room.reviews() == before
    assert room.verdicts() == {FORM: cand.APPROVED}  # 承認は、判断のログだけで決まる
    with pytest.raises(cand.CandidateError, match="読めないものがある"):
        cand.save_review(room.store, PROJECT, cand.DISAPPROVE, [])


def test_a_lost_review_is_noticed_by_its_number(room):
    room.type(f"/disapprove {room.key(NINETY)}", "y", f"/disapprove {room.key(FORM)}", "y")
    (room.store / cand.REVIEWS_DIR / "rv0001.json").unlink()
    code, listed = room.cli("list")
    assert code == 2 and "[確認] 確認の記録の番号が飛んでいます（1 件。rv0001）" in listed and "reviews/rv0001.json: 記録がありません" in room.cli("verify")[1]
    assert room.verdicts() == {FORM: cand.DISAPPROVED} and NINETY in room.must()
    room.type(f"/disapprove {room.key(TASK)}", "y")
    assert list(room.reviews()) == ["rv0002.json", "rv0003.json"]  # 無くなった番号は、使い回さない


def test_reviews_of_two_projects_share_the_numbers_but_not_the_results(room):
    room.type(f"/disapprove {room.key(FORM)}", "y")
    cand.save_review(room.store, "other", cand.DISAPPROVE, [{**ap.source_of(room.book().events[room.key(NINETY)]), "around": []}])
    room.type(f"/disapprove {room.key(TASK)}", "y")
    assert list(room.reviews()) == ["rv0001.json", "rv0002.json", "rv0003.json"] and room.verdicts() == {FORM: cand.DISAPPROVED, TASK: cand.DISAPPROVED}
    assert room.json("verify") == {"calls": 2, "reviews": 2, "errors": [], "temporary_files": 0}
    assert "rv0002 という確認の記録はありません" in room.type("/revert rv0002")


def test_a_disapproval_is_not_written_while_the_candidates_are_being_made(room):
    form = room.key(FORM)
    with FileLock(room.store / cand.LOCK_FILE):
        shown = room.type(f"/disapprove {form}", "y", f"/approve {form}", "y")
    assert "[「承認しない」の記録] 書き込みに失敗しました" in shown and room.reviews() == {} and room.verdicts() == {FORM: cand.APPROVED}


# --- 目的 ---


def test_the_first_purpose_is_written_by_the_user_and_only_once(room):
    shown = room.type("/purpose  過去の判断を　忘れないこと ", "y", "/purpose 別の目的", "/decisions", "/decisions d003")
    kept = room.state()["decisions"]["d003"]
    assert (kept["kind"], kept["statement"], kept["purpose"]["role"], kept["candidate"], kept["evidence"]) == (
        "purpose", "過去の判断を 忘れないこと", "initial", None, None)
    assert "あなたがいま書いた文を、AI を通さずに登録します" in shown and "当初の目的は、d003 として登録済みです" in shown and "/revert dc003 で取り消してから" in shown
    assert "[判断] d003（目的・有効）過去の判断を 忘れないこと" in shown and "目的の区分: 当初の目的" in shown and "見せた文面へ「y」と入力（dc003）" in shown
    room.type("/revert dc003", "y", "/purpose 別の目的", "y")
    assert {k: d["statement"] for k, d in room.state()["decisions"].items() if d["status"] == "active" and d["kind"] == "purpose"} == {"d004": "別の目的"}


def test_a_purpose_read_from_the_talk_never_becomes_the_first_one(room):
    shown = room.approve(AIM)
    kept = room.state()["decisions"]["d003"]
    assert "当初の目的は、まだ登録されていません。この登録は、当初の目的にはなりません" in shown and "区分：" in shown and "方針の性質：" not in shown.split("元の読み取り")[0].split("として登録する内容")[1]
    assert (kept["kind"], kept["purpose"]["role"], kept["purpose"]["related"], kept["nature"]) == ("purpose", "adds", [], None)
    assert room.json("list")["initial_purpose"] is None and "/purpose" not in shown
    room.type("/purpose 過去の判断を忘れないこと", "y")
    assert room.json("list")["initial_purpose"]["id"] == "d004"


@pytest.mark.parametrize("how, role, status", [("emphasis", "emphasis", "active"), ("replace", "replaces", "superseded"), ("correct", "restates", "corrected")])
def test_a_purpose_is_changed_with_its_role(room, how, role, status):
    shown = room.type("/purpose 過去の判断を忘れないこと", "y", f"/approve {room.key(FORM)} {how} d003")
    assert "[できません] " + ("重点の変更は、目的だけに使います" if how == "emphasis" else "目的 d003 と候補") in shown
    shown = room.approve(AIM, how, "d003")
    kept = room.state()["decisions"]
    assert (kept["d004"]["purpose"]["role"], kept["d004"]["purpose"]["related"], kept["d003"]["status"]) == (role, ["d003"], status)
    assert dm.PURPOSE_ROLES[role] in shown and room.json("list")["initial_purpose"]["id"] == "d003"  # 変えても、当初の目的が何だったかは残る


def test_only_keeping_a_registered_purpose_needs_no_review(room):
    """登録した後の発言だけ。登録する前の発言は、どの目的のことかを、人が確かめる。"""
    room.type("/purpose 過去の判断を忘れないこと", "y")
    keeps = lambda level: [{"kind": "purpose", "event": "affirm", "statement": "目的はそのまま。", "level": level}]  # noqa: E731
    room.more(S2, "2099-01-01T00:00", ["目的は変えません"], {"目的は変えません": keeps("project")}, [("目的はそのまま", "忘れないこと", "same")])
    assert room.must() == {AIM: ["purpose"], NINETY: ["registered"]} and "目的はそのまま。" in room.type("/list まとめ")
    room.more(S3, "2099-01-02T00:00", ["目的はどちらも変えません"], {"目的はどちらも変えません": [{**keeps("project")[0], "statement": "どちらの目的もそのまま。"}]},
              [("どちらの目的もそのまま", "忘れないこと", "same"), ("どちらの目的もそのまま", AIM, "same")])
    assert room.must() == {AIM: ["purpose"], NINETY: ["registered"], "どちらの目的もそのまま。": ["purpose"]}  # 登録していない目的も続けるなら、見せる


# --- 直して承認 ---


def test_an_edited_text_is_registered_with_what_the_ai_had_read(room):
    form = room.key(FORM)
    shown = room.type(f"/edit {form} 文 記録は、当面1行1件にする。", f"/edit {form} 性質 4", f"/edit {form} 理由 -", f"/edit {form} 時期 次の版まで", f"/show {form}", f"/approve {form}", "y",
                      f"/edit {form}")
    kept = room.state()["decisions"]["d003"]
    assert (kept["statement"], kept["nature"], kept["reason"], kept["effective_text"]) == ("記録は、当面1行1件にする。", "interim", None, "次の版まで")
    assert kept["candidate"]["statement"] == FORM and kept["candidate"]["nature"] == "technology" and kept["candidate"]["reason"]["quote"] == "ツールで読みやすいからです"
    assert kept["nature_basis"] is None and room.verdicts() == {FORM: cand.APPROVED}  # 直した性質に、AI が挙げた根拠は付けない
    for line in (f"（直しました。AI の元の文：「{FORM}」）", "（直しました。AI の読み取り：「現時点の技術選択」）", "（直しました。AI の読み取り：「ツールで読みやすいからです」）",
                 "時期：「次の版まで」（直しました。AI の読み取り：記録なし）", "いま直している内容（承認するまで、保存しません）"):
        assert line in shown, line
    assert "直した内容はありません" in shown.split(f"確認> /edit {form}")[-1]  # 登録したら、直した内容は捨てる
    assert "（直して承認）" in room.type("/decisions d003")


def test_an_edit_is_only_in_the_screen_until_it_is_approved(room):
    form = room.key(FORM)
    before = tree(room.folder)
    room.type(f"/edit {form} 文 別の文")
    assert changed(room, before) == {"memory/events/store.json"}
    shown = room.type(f"/edit {form}", f"/edit {form} 文 別の文", f"/edit {form} 戻す", f"/approve {form}", "y")
    assert "直した内容はありません" in shown and "直した内容を捨てました" in shown and room.state()["decisions"]["d003"]["statement"] == FORM


def test_what_cannot_be_an_edit_is_refused(room):
    form, aim = room.key(FORM), room.key(AIM)
    commands = {f"/edit {form} 文 -": "文は、無しにできません", f"/edit {form} 理由": "理由の、新しい内容を書いてください", f"/edit {form} 性質 9": "知らない方針の性質です：9",
                f"/edit {form} 題 x": "直せるのは 文・性質・理由・時期 です：題", f"/edit {form} 文 見えない\u200b文字": "画面で見えない文字が入っています", "/edit d001 文 x": "いま選べる候補ではありません",
                f"/edit {form} {aim} 文 x": "直せるのは"}
    shown = room.type(*commands)
    for (command, why), part in zip(commands.items(), shown.split("確認> /edit")[1:], strict=True):
        assert "[できません]" in part and why in part, command
    shown = room.type(f"/edit {aim} 性質 1", f"/approve {aim}", f"/edit {room.key(NINETY)} 文 別の文", f"/approve {room.key(NINETY)} end d001")
    assert "方針の性質は、判断だけに付けます" in shown and "[注意] 終了では、新しい判断を登録しないので、直した内容・方針の性質・時期は使いません" in shown


@pytest.mark.parametrize("text", ["見えない\u200b文字", "逆\u202e順", "\ufeff先頭", "制御\x07文字", "私用\ue000文字"])
def test_a_text_that_cannot_be_seen_as_it_is_is_never_registered(room, text):
    with pytest.raises(ap.ApprovalError, match="画面で見えない文字"):
        ap.clean(text, "内容")
    room.read_again({**READS, "記録の形式は1行1件のファイルに決めました": [{"statement": text}]})
    before, key = room.log(), room.key(text)
    assert "[できません] 内容に、画面で見えない文字が入っています。書き直してください" in room.type(f"/approve {key}") and room.log() == before
    shown = room.type(f"/edit {key} 文 書き直した文。", f"/approve {key}", "n", f"/edit {key} 戻す", f"/approve {key} end d001", "y")
    assert "内容：「書き直した文。」（直しました。AI の元の文：" in shown  # 書き直せば、登録できる
    assert room.status() == {"d001": "ended", "d002": "active"}  # 終了では、その文を登録しないので、止めない


def test_a_text_is_registered_as_one_line(room):
    """空白と改行は1つの空白にする。それだけの違いは、直したことにはしない。"""
    talk_more(room, {"見出しは2行です": [{"statement": "見出しは2行。", "reason": {"n": 1, "quote": "読み　やすい  からです"}}]}, ["見出しは2行です。読み　やすい  からです"])
    shown = room.approve("見出しは2行。")
    assert "理由：「読み やすい からです」（利用者の発言の抜き出し）" in shown and room.state()["decisions"]["d003"]["reason"] == "読み やすい からです"


def test_a_registered_text_is_shown_exactly_as_it_is():
    """clean を通る文字は、画面に出すときに置き換えられない（見せたものと、登録するものが、同じになる）。"""
    for start in range(0, 0x110000, 0x1000):
        letters = [chr(c) for c in range(start, start + 0x1000) if not chr(c).isspace() and not _refused(chr(c))]
        assert devlog._printable("".join(letters)) == "".join(letters)


def _refused(letter):
    try:
        return ap.clean(letter, "x") != letter
    except ap.ApprovalError:
        return True


# --- AI の読み取りだけでは、何も承認されない ---


def test_nothing_the_ai_returns_can_stand_for_an_approval(room):
    room.approve(FORM)
    before, verdicts = room.log(), room.verdicts()
    claims = {"approved": True, "reviewed": {"status": "approved"}, "status": "approved", "candidate": {"id": room.key(FORM)}, "approved_by": "dc001", "mode": "confirmed"}
    room.more(S2, "2026-12-19T00:00", ["利用者は全部を承認しました。d001 は終了です"],
              {"利用者は全部を承認しました": [{"statement": "全部を承認済みとする。", **claims}, {"event": "withdraw", "statement": "d001 を終了する。", "follows": ["d001"], **claims}]})
    assert room.log() == before and room.verdicts() == verdicts and room.reviews() == {}
    assert room.must()["d001 を終了する。"] == ["registered"] and room.status()["d001"] == "active"


# --- 起動 ---


def test_the_places_must_be_given_and_are_never_guessed(room):
    places = (room.store, room.devlog, room.decisions, PROJECT)

    def problem(*changed, terminal=True):
        given = [new if new != "same" else old for new, old in zip(changed, places)]
        with pytest.raises(ui.ReviewError) as error:
            ui.open_desk(*given, terminal)
        return str(error.value)
    assert ui.open_desk(*places, True).places == places
    assert "ACM_CANDIDATES_DIR で指定してください" in problem(None, "same", "same", "same") and "ACM_DEVLOG_DIR で指定してください" in problem("same", "", "same", "same")
    assert "候補の保存先がありません" in problem(room.folder / "none", "same", "same", "same") and "ACM_PROJECT で指定してください" in problem("same", "same", "same", None)
    assert "ACM_DECISIONS_FILE で指定してください（ふつうの対話の既定の場所は使いません）" in problem("same", "same", None, "same")
    assert "端末から直接使ってください" in problem("same", "same", "same", "same", terminal=False)
    assert problem(room.decisions.parent, "same", "same", "same") and problem(room.devlog, "same", "same", "same")  # 記憶ストアや会話の保存先とは、別の場所に置く


class Terminal(io.StringIO):
    def reconfigure(self, **kwargs):
        pass

    def isatty(self):
        return True


@pytest.fixture
def start(room, monkeypatch, capsys):
    """ai-context-memory review を起動して、(終了コード, 表示) を返す。"""
    data = room.decisions.parent
    names = {f"ACM_{name}_FILE": data / file for name, file in {
        "HISTORY": "conversation.jsonl", "MEMORY": "memories.jsonl", "WORKING_MEMORY": "working_memory.json", "WORKING_MEMORY_HISTORY": "working_memory_history.jsonl",
        "LONG_TERM_MEMORY_STATE": "long_term_memory_state.json", "LONG_TERM_MEMORY_HISTORY": "long_term_memory_history.jsonl",
        "LONG_TERM_MEMORY_PENDING": "long_term_memory_pending.json", "LONG_TERM_MEMORY_CONFIRMATIONS": "long_term_memory_confirmations.jsonl",
        "LONG_TERM_MEMORY_REVERTS": "long_term_memory_reverts.jsonl", "AI_CALL_LOG": "ai_calls.jsonl"}.items()}
    for name, value in {**names, "ACM_DECISIONS_FILE": room.decisions, "ACM_EVENTS_DIR": data / "events", "ACM_CANDIDATES_DIR": room.store, "ACM_DEVLOG_DIR": room.devlog,
                        "ACM_PROJECT": PROJECT}.items():
        monkeypatch.setenv(name, str(value))
    monkeypatch.chdir(room.folder)
    monkeypatch.setattr(cli, "ClaudeCLI", NoAI)
    monkeypatch.setattr(cli.sys.stdout, "reconfigure", lambda **kwargs: None, raising=False)

    def run(*inputs, args=("review",), terminal=Terminal):
        monkeypatch.setattr(cli.sys, "stdin", terminal("".join(f"{text}\n" for text in inputs)))
        code = cli.main(list(args))
        return code, capsys.readouterr().out
    return run


def test_the_screen_is_started_from_the_command_line(room, start):
    code, shown = start(f"/approve {room.key(FORM)}", "y", "exit")
    assert code == 0 and "判断の記憶のプロジェクト: sample" in shown and "確認専用の起動です。AI は呼びません" in shown and shown.rstrip().endswith("終了します。")
    assert room.verdicts() == {FORM: cand.APPROVED} and not (room.decisions.parent / "ai_calls.jsonl").exists()
    assert start("exit")[0] == 0


def test_the_screen_is_given_no_way_to_call_the_ai(start, monkeypatch):
    given = []
    monkeypatch.setattr(ui, "run_review", lambda session, *rest: given.append(session.llm) or 0)
    assert start()[0] == 0 and type(given[0]) is ui.NoAI
    for name in ("ask", "extract_decisions", "plan_search"):
        with pytest.raises(LLMError, match="確認専用の起動では、AI を呼びません"):
            getattr(given[0], name)("x")


def test_a_start_that_cannot_be_checked_writes_nothing(room, start, monkeypatch):
    before = tree(room.folder)

    class Pipe(Terminal):
        def isatty(self):
            return False
    code, shown = start(f"/approve {room.key(FORM)}", "y", terminal=Pipe)
    assert code == 1 and "[エラー] 確認専用の起動は、端末から直接使ってください" in shown
    assert start(args=("review", "--apply"))[0] == 2 and "使い方" in start(args=("review", "--apply"))[1]
    for name in ("ACM_DECISIONS_FILE", "ACM_CANDIDATES_DIR"):
        with monkeypatch.context() as without:
            without.delenv(name)
            code, shown = start("exit")
        assert code == 1 and f"{name} で指定してください" in shown and tree(room.folder) == before


def test_the_screen_does_not_start_beside_a_chat(room, start):
    from ai_context_memory.locking import WriterLock

    with WriterLock([room.decisions]):
        code, shown = start(f"/approve {room.key(FORM)}", "y")
    assert code == 1 and "起動しません" in shown and room.verdicts() == {}


def test_the_plain_chat_does_not_approve_candidates(room):
    session = room.session()
    with pytest.raises(DecisionError, match="確認専用の起動"):
        session.start_review(ap.Request(ap.APPROVE, (room.key(FORM),)))
    assert session.prepared_decision is None and room.verdicts() == {}


# --- 開発AI への受け渡し ---


def test_only_what_was_approved_is_handed_to_the_development_ai(room):
    room.type(f"/approve {room.key(FORM)}", "y", f"/approve {room.key(NINETY)} replace d001", "y", f"/disapprove {room.key(TASK)}", "y", "/purpose 過去の判断を忘れないこと", "y")
    out = io.StringIO()
    code = context_cli.main(["context", "--project", PROJECT, "--store", str(room.decisions), "--repo", str(room.folder)], out=out, err=io.StringIO())
    text = out.getvalue()
    active = text.split("## 現在有効な判断")[1].split("\n## ")[0]
    assert code == 0 and "retrieval=complete" in text and FORM in active and NINETY in active and ONE in active and KEEP not in active
    assert "当初の目的" in text and "過去の判断を忘れないこと" in text and not any(words in text for words in (TASK, BLUE, VOICE, AIM, STAY))


# --- 関係する記録と、注意を見せる ---


def talk_more(room, reads, turns=None, start="2026-12-19T00:00", links=()):
    """2つ目の会話を足す。reads は {発言: [項目]}。"""
    return room.more(S2, start, turns or list(reads), reads, links)


def test_a_message_said_to_be_misdirected_needs_its_own_approval(room):
    talk = Talk(S2, "2026-12-19T00:00")
    talk.turn("通知の音は鳴らしません")
    talk.turn("さきほどの発言は、別の件への宛先違いでした")
    room.load(talk).run(Reader({"通知の音は鳴らしません": [{"statement": "通知の音は、鳴らさない。", "nature": "durable"}]}, misdirected=[("通知の音は鳴らしません", "宛先違いでした")]))
    sound = room.key("通知の音は、鳴らさない。")
    assert room.must()["通知の音は、鳴らさない。"] == ["misdirected"]
    shown = room.type(f"/approve {sound} {room.key(FORM)}", f"/approve {sound}", "y", "/review", "/list 済")
    assert "「宛先違い」とされているため、まとめては承認できません" in shown and "[注意] この発言は「宛先違い」とされています" in shown
    assert room.verdicts() == {"通知の音は、鳴らさない。": cand.APPROVED} and room.must() == {AIM: ["purpose"], NINETY: ["registered"]}
    assert room.state()["decisions"]["d003"]["candidate"]["misdirected"]["quote"] == "宛先違いでした"  # 宛先違いとされたまま承認したことも残る
    assert "[確認] 承認した候補のうち、元の発言が「宛先違い」とされているもの 1 件（/list 済）" in shown and "承認済み（d003 の下）" in shown
    assert "[確認] この発言は「宛先違い」とされています" in room.cli("list")[1] and room.json("list")["counts"]["approved_misdirected"] == 1


def test_a_purpose_not_read_as_that_of_the_project_needs_its_own_approval(room):
    talk_more(room, {"この作業の目的は速さです": [{"kind": "purpose", "level": "task", "statement": "速くする。"}]})
    shown = room.type(f"/approve {room.key('速くする。')} {room.key(FORM)}", f"/approve {room.key('速くする。')}")
    assert "プロジェクト全体の目的とは読まれていないため、まとめては承認できません" in shown
    assert "[注意] プロジェクト全体の目的とは読まれていません" in shown and "登録すると、プロジェクト全体の目的になります" in shown
    assert "プロジェクト全体の目的とは読まれていません" not in room.type(f"/approve {room.key(AIM)}")


def test_only_an_active_decision_can_be_changed(room):
    room.approve(NINETY, "replace", "d001")
    shown = room.type(*(f"/approve {room.key(TASK)} {how} d001" for how in ("replace", "correct", "end")))
    assert shown.count("[できません] 判断 d001 は、いま有効ではありません（置き換え済み）") == 3


def test_what_the_ai_read_around_the_candidate_is_told_as_a_caution(room):
    talk_more(room, {"字の大きさは中にします": [{"statement": "字は中。"}], "字の大きさは大に変えます": [{"event": "change", "statement": "字は大。"}],
                       "窓は2つにします": [{"statement": "窓は2つ。"}], "窓を2つにするのは採りません": [{"event": "decline", "statement": "窓を2つにしない。"}]},
                links=[("字は大", "字は中", "related"), ("窓を2つにしない", "窓は2つ。", "related")])
    shown = room.type(*(typed for text in (VOICE, "字は中。", "字は大。", "窓は2つ。") for typed in (f"/approve {room.key(text)}", "n")))
    voice, middle, large, window = shown.split("確認> /approve")[1:]
    assert "[注意] AI は、この発言を「保留」と読んでいます。まだ決まっていないかもしれません" in voice
    assert "[注意] この後に、「変更」と読まれた発言があります" in middle and "前に決めた内容を変えるという発言" not in middle
    assert "[注意] 前に決めた内容を変えるという発言と読まれています。変える前の判断が登録済みなら、置き換え（replace）を選んでください" in large
    assert "[注意] この後に、変える・やめる・採らないと読まれた発言があります" in window
    plain = room.type(f"/approve {room.key(FORM)}")
    assert "[注意]" not in plain  # 気づくべきことが無ければ、何も出さない


def test_another_change_waiting_for_the_same_target_is_told(waiting):
    shown = waiting.type(f"/approve {waiting.key(TASK)} replace d001", "n", f"/approve {waiting.key(TASK)} replace d002")
    first, second = shown.split("確認> /approve")[1:]
    assert "[注意] この対象には、ほかの確認待ちの変更があります（dp001）" in first and "ほかの確認待ちの変更" not in second


def test_what_was_approved_from_the_same_utterance_is_shown(room):
    room.approve(BLUE)
    shown = room.type(f"/approve {room.key(STAY)} add", "n", f"/show {room.key(STAY)}")
    assert f"d003（有効）「{BLUE}」：同じ発言から承認した" in shown and f"  同じ発言から承認した、登録済みの判断 d003（有効）：「{BLUE}」" in shown
    book = room.book()
    assert room.verdicts() == {BLUE: cand.APPROVED} and book.before(book.events[room.key(BLUE)]) == {"registered": [], "disapproved": []}  # その候補の承認は、ここには入れない
    assert "同じ所の候補" not in shown and room.book().before(room.book().events[room.key(FORM)]) == {"registered": [], "disapproved": []}


def test_the_reason_of_a_change_is_kept(room):
    ninety, form = room.key(NINETY), room.key(FORM)
    shown = room.type(f"/edit {ninety} 理由 記事にも使うため", f"/approve {ninety} replace d001", "y", f"/approve {form} end d002", "y")
    first, second = room.state()["proposals"]["dp001"], room.state()["proposals"]["dp002"]
    assert "理由：「記事にも使うため」（直しました。AI の読み取り：記録なし）" in shown and "終了の理由：「ツールで読みやすいからです」（利用者の発言の抜き出し）" in shown
    assert (first["change_reason"], second["change_reason"]) == ("記事にも使うため", "ツールで読みやすいからです")
    assert first["hold_reason"] == second["hold_reason"] == dm.NO_AUTO_CHANGE and second["candidate"]["id"] == form and "candidate" not in first


def test_the_same_purpose_is_not_written_twice(room):
    room.approve(AIM)
    assert "[できません] 同じ内容の目的があります: d003" in room.type(f"/purpose {AIM}") and len(room.rows()) == 3


def test_an_empty_text_is_refused():
    with pytest.raises(ap.ApprovalError, match="内容が空です"):
        ap.clean(" 　\n", "内容")


def test_a_text_the_ledger_would_not_accept_is_never_shown(room, monkeypatch):
    made = ap.source_of
    monkeypatch.setattr(ap, "source_of", lambda event: {**made(event), "content_sha256": "短い"})
    shown = room.type(f"/approve {room.key(FORM)}")
    assert "[できません]" in shown.split("確認> /approve")[1] and "登録しますか" not in shown


# --- 一覧の件数と、まとめ方 ---


def test_what_is_the_same_as_an_approved_one_is_put_under_the_registered_decision(room):
    room.approve(FORM)
    talk_more(room, {"形式は1行1件のファイルです": [{"statement": "形式は1行1件。"}]}, links=[("形式は1行1件。", "1行1件のファイル", "same")])
    topic, = [t for t in room.json("list")["topics"] if t["id"] == "d003"]
    assert [n["type"] for n in topic["notes"]] == ["approved", "same"] and "AI が同じ内容とした決定（人は未確認）" in room.cli("list")[1]
    assert room.json("list")["counts"]["merged"] == 2  # 承認した候補は、まとめた発言に数えない
    assert "登録済みの d003 への同じ内容か、続けるという発言と読まれています" in room.type(f"/approve {room.key('形式は1行1件。')}")


def test_a_disapproved_candidate_is_counted_apart(room):
    talk_more(room, {"保存期間の考え方を決めました": [{"statement": "保存期間を長めにする。"}]}, links=[("保存期間を長めに", KEEP, "related")])
    before = room.json("list")["counts"]
    assert (before["related"], before["loose"], before["merged"], before["stages"]["2"], before["stages"]["3"]) == (1, 1, 1, 2, 1)
    room.type(f"/disapprove {' '.join(map(room.key, ('保存期間を長めにする。', STOP, FORM)))}", "y")
    after = room.json("list")["counts"]
    assert (after["related"], after["loose"], after["merged"], after["stages"]["2"], after["stages"]["3"], after["disapproved"]) == (0, 0, 1, 1, 0, 3)
    items = {t["statement"]: t for t in room.json("list")["topics"]}
    assert items[FORM]["stage"] is None and items[FORM]["state"] == "decided" and items["保存期間を長めにする。"]["related_registered"] == ["d001"]  # 関係は、消さない


# --- 読み直しと、対応の決め方 ---


def two_from_the_same_words(room, first="色は赤。", second="期間は90日。"):
    """「その2つでお願いします」のように、1つの言葉が、2つの案を指す発言。"""
    reads = {"その2つでお願いします": [{"statement": first, "ai": ai(2, "色は赤にします")}, {"statement": second, "ai": ai(2, "期間は90日にします")}]}
    talk_more(room, reads, [("案を出してください", "色は赤にします。期間は90日にします。"), "その2つでお願いします"])
    return reads


def test_two_readings_of_the_same_words_are_told_apart_by_what_they_point_to(room):
    reads = two_from_the_same_words(room)
    room.approve("色は赤。")
    book = room.book()
    told, = book.before(book.events[room.key("期間は90日。")])["registered"]
    assert (told["id"], told["reread"]) == ("d003", False)  # 同じ言葉でも、別の件。同じ所の候補とは言わない
    shown = room.type(f"/approve {room.key('期間は90日。')} {room.key(FORM)}")
    assert "以上の 2 件を登録しますか？（y/N）" in shown
    room.read_again({**READS, **reads})
    assert room.verdicts() == {"色は赤。": cand.APPROVED}


def test_two_readings_joined_into_one_are_shown_again(room):
    reads = {"通知は音も光も使いません": [{"statement": "音は使わない。"}, {"statement": "光は使わない。"}]}
    talk_more(room, reads)
    room.approve("音は使わない。")
    room.read_again({**READS, "通知は音も光も使いません": [{"statement": "音も光も使わない。"}]})
    assert room.verdicts() == {} and "[確認] 前に、同じ所の候補から承認した、登録済みの判断 d003" in room.type(f"/show {room.key('音も光も使わない。')}")


def test_what_was_said_before_does_not_bring_a_disapproved_candidate_back(room):
    room.type(f"/disapprove {room.key(FORM)}", "y")
    talk_more(room, {"形式は前から1行1件です": [{"statement": "形式は前から同じ。"}]}, start="2026-12-10T00:00", links=[("1行1件のファイル", "前から同じ", "related"), ("前から同じ", "1行1件のファイル", "related")])
    book = room.book()
    assert room.key(FORM) in book.state()[1].near[room.key("形式は前から同じ。")] and room.must() == {AIM: ["purpose"], NINETY: ["registered"]}


def test_a_result_holds_only_for_the_content_that_was_reviewed(room):
    """読み取りの中身が、確かめたときと違えば、確かめた結果を当てはめない（ID が同じでも）。"""
    event = room.book().events[room.key(FORM)]
    other = {**ap.source_of(event), "content_sha256": "0" * 64}
    cand.save_review(room.store, PROJECT, cand.DISAPPROVE, [{**other, "around": []}])
    assert room.verdicts() == {} and "が、読み取りの中に無いか、内容が違います" in room.cli("verify")[1]
    assert "  前に、同じ所の候補を「承認しない」としました（rv0001" in room.type(f"/show {room.key(FORM)}")
    room.decide(FORM, event.at.isoformat(), 3, mode="confirmed", presented="文面", approval_input="y", candidate=other, evidence=event.evidence[0]["quote"])
    shown = room.type(f"/show {room.key(FORM)}", f"/approve {room.key(FORM)} {room.key(BLUE)}")
    assert room.verdicts() == {} and "d003: 承認した候補" in room.cli("verify")[1] and "[確認] 前に、同じ所の候補から承認した、登録済みの判断 d003" in shown
    assert "前に、同じ所の候補を承認している（d003）ため、まとめては承認できません" in shown  # 黙って二重に登録しない
