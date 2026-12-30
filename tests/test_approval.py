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
from ai_context_memory import audit, chat, cli, confirmation, context_cli, devlog, intake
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


OK = "（画面に出た確認コード）"  # Room.type に渡すと、人がするように、画面に最後に出た確認コードを読んで打つ


def codes(text):
    """画面に出た、確認コードの全部。"""
    return re.findall(r"実行するなら、確認コード (\d{4}) を入力してください（ほかの入力では、何も変わりません）", text)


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
        """画面を1回起動して、入力を順に打ち、表示の全部を返す。入力が関数なら、呼んでから、返った文字を打つ。尽きたら入力の終わり。

        OK のほかは、画面を見ずに打つものなので、先に打った文字や、まとめて貼り付けた行と、同じ届き方になる。
        """
        shown, waiting, session = [], iter(inputs), session or self.session()

        def type_(prompt):
            typed = next(waiting, EOFError)
            typed = typed() if callable(typed) and typed not in (EOFError, KeyboardInterrupt) else typed
            if typed in (EOFError, KeyboardInterrupt):
                raise typed
            typed = codes("\n".join(shown))[-1] if typed == OK else typed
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
        """1件を承認して、表示を返す。"""
        return self.type(" ".join(["/approve", self.key(statement), *how]), OK)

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
        self.configure(model=f"model-{len(self.records())}")
        reader = Reader(reads, links)
        code, text = self.run(reader, "--redo")
        assert code in (0, 2) and reader.count(cand.EXTRACT), text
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
    shown = room.type(f"/disapprove {room.key(AIM)} {room.key(NINETY)}", OK).split("件を記録しました")[1]
    assert f"必ず見るものは、残り 0 発言です（/review）\n{LOOSE}（/review all）" in shown
    shown = room.type(f"/approve {room.key(FORM)}", OK).split("[登録]")[1]
    assert LOOSE in shown and "新しく入りました" not in shown
    shown = room.type(f"/disapprove {room.key(STOP)}", OK).split("件を記録しました")[1]
    assert "残り 0 発言です（/review）\n登録済みの判断に結ばれなかった「変更」「取り消し」「却下」は、0 件です" in shown and "[確認] ほかに" not in shown
    assert "は、0 件です\n\n承認は /approve 番号" in room.type()


def test_a_change_that_loses_its_registered_decision_is_named(room):
    """登録を取り消すと、その判断への「取り消し」は、必ず見るものから、結ばれなかったものへ移る。黙って減ったように見せない。"""
    assert "[確認] 必ず見るものに、新しく入りました" in room.approve(BLUE) and STOP in room.must()
    shown = room.type("/revert dc003", OK)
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
    shown = room.type("/list", "/approve ３", OK, "/list 済", "/LIST", "/show 4", "/approve 9")
    assert f"[3] 決定・未確認 2026-12-18 09:10「{FORM}」" in shown and f"[4] 取り消し・未確認 2026-12-18 09:04「{BLUE}」" in shown
    assert f"[3] 決定・承認済み（d003 として登録） 2026-12-18 09:10「{FORM}」" in shown  # 登録しても、番号は変わらない。全角の番号でも選べる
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
                 "原文：「記録の形式は1行1件のファイルに決めました。ツールで読みやすいからです」", "登録しますか？ 実行するなら、確認コード",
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
    assert codes(change["presented"]) == [change["approval_input"]] and change["mode"] == dm.MODE_CONFIRMED  # 見せたコードと、打ったコードの両方が残る
    assert change["presented"] in shown.replace("\n\n登録しますか", "\n登録しますか")  # 残した文面は、画面に出したものと同じ
    assert room.cli("verify")[0] == 0


def test_the_source_can_be_checked_against_the_conversation(room):
    room.approve(NINETY, "replace", "d001")
    room.type(f"/approve {room.key(FORM)} {room.key(TASK)}", OK, f"/approve {room.key(STAY)} end d002", OK, "/purpose 過去の判断を忘れないこと", OK)
    out = io.StringIO()
    code = audit.main(["--data-dir", str(room.decisions.parent), "--devlog", str(room.devlog), "--json"], out)
    report = json.loads(out.getvalue())
    assert code == 0 and report["summary"]["error"] == 0 and report["links"]["decision_candidates"] == {"verified": 4}


def test_every_text_of_a_batch_is_kept_with_its_own_registration(room):
    shown = room.type(f"/approve {room.key(TASK)}、{room.key(FORM)}", OK)
    first, second = room.state()["changes"]["dc003"], room.state()["changes"]["dc004"]
    assert "以上の 2 件を登録しますか？ 実行するなら、確認コード" in shown and len(room.rows()) == 3 and len(codes(shown)) == 1  # 1回の承認は、1行にまとめて書く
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
    presented = room.state()["changes"]["dc003"]["presented"]
    assert [said["body"]["line"]["content"]] == codes(presented) and room.rows()[-1]["event_id"] == made["event_id"]
    assert f"/approve {room.key(FORM)}" in [e["body"].get("text") for e in found]  # 登録を始めた操作も残る
    texts = [json.loads(line)["content"] for line in (room.decisions.parent / "conversation.jsonl").read_text(encoding="utf-8").splitlines()]
    assert texts == [presented, *codes(presented)]  # 会話原文には、見せた文面と、その答え


def test_what_was_shown_is_what_is_written(room):
    """見せる前に、書けることを確かめている。見せたものは、承認の後の登録と同じ。残す文面には、見せた確認コードも入る。"""
    made = room.prepare(NINETY, how=ap.REPLACE, target="d001")
    shown = room.approve(NINETY, "replace", "d001")
    added = room.rows()[-1]["events"]
    (presented, events), = made.with_code(*codes(shown)).drafts
    assert [{k: v for k, v in e.items() if k in made_ and k not in ("mode",)} for e, made_ in zip(added, events)] == [
        {k: v for k, v in e.items() if k != "mode"} for e in events] and len(added) == len(events) == 3
    assert presented == added[0]["presented"] == added[2]["presented"] and "presented" not in added[1]


# --- 画面に出た確認コード以外では、何も変わらない ---


@pytest.fixture
def waiting(room):
    """確認待ちの変更（dp001）・登録（dc005）・「承認しない」（rv0001）が1つずつある場所。"""
    room.type(f"/approve {room.key(NINETY)} replace d001", OK, "/revert dc004", OK, f"/approve {room.key(FORM)}", OK, f"/disapprove {room.key(TASK)}", OK)
    assert room.status() == {"d001": "active", "d002": "active", "d003": "pending", "d004": "active"} and list(room.reviews()) == ["rv0001.json"]
    return room


def operations(room):
    return [f"/approve {room.key(VOICE)}", f"/approve {room.key(STAY)} replace d002", f"/approve {room.key(STAY)} correct d002", f"/approve {room.key(STAY)} end d002",
            f"/disapprove {room.key(BLUE)}", "/purpose 過去の判断を忘れないこと", "/confirm dp001", "/reject dp001", "/revert dc005", "/revert rv0001"]


@pytest.fixture
def known(monkeypatch):
    """出す確認コードを、決めたものにする。{コード: 何番目に出したか}"""
    given = {}

    def new(self):
        given[str(4001 + len(given))] = len(given)
        return str(4000 + len(given))
    monkeypatch.setattr(confirmation.Codes, "new", new)
    return given


def test_only_the_code_changes_anything(waiting, known):
    before, reviews = waiting.log(), waiting.reviews()
    commands = operations(waiting)
    answers = ["n", "", " ", "N", "y", "Y", "ｙ", "yes", "はい", "y y", "/approve 1", "/confirm dp001", "1", "9999", "400", "４", "確認コード"]
    pairs = [*((command, answer) for command in commands for answer in ("n", "y")), *((commands[0], answer) for answer in answers)]
    pairs += [(commands[0], lambda form=form: form.format(list(known)[-1])) for form in ("y {0}", "{0}0", "{0} {0}", "確認コード {0}", "-{0}", "{0}.")]  # 正しいコードを含むだけの文字
    pairs += [(commands[0], lambda: list(known)[-1][:3])]
    shown = waiting.type(*(text for pair in pairs for text in pair))
    assert len(codes(shown)) == len(pairs) == len(known) and "（y/N）" not in shown and "[できません]" not in shown
    assert waiting.log() == before and waiting.reviews() == reviews
    for number, command in enumerate(commands[:1] + commands[4:5]):
        typed = (lambda: f"  {list(known)[-1]} ", lambda: list(known)[-1].translate({ord("0") + i: ord("０") + i for i in range(10)}))[number]  # 前後の空白と、全角の数字は、同じとみなす
        assert waiting.type(command, typed) and (waiting.log(), waiting.reviews()) != (before, reviews)
        before, reviews = waiting.log(), waiting.reviews()


def test_leaving_instead_of_answering_changes_nothing(waiting):
    before, reviews = waiting.log(), waiting.reviews()
    commands = operations(waiting)
    for command, leave in [*((command, EOFError) for command in commands), (commands[0], KeyboardInterrupt), (commands[0], "exit"), (commands[4], "QUIT")]:
        shown = waiting.type(command, leave)
        assert "終了しました）。何も変更していません" in shown, command
        assert "この起動では、文は受け取りません" in waiting.type(codes(shown)[-1])  # 次の起動に、前の文面のコードを打っても、答えにならない
    assert waiting.log() == before and waiting.reviews() == reviews


def test_a_code_belongs_to_one_text_only(room, known):
    """答えた後のコードは、合っていても違っていても、もう使えない。同じ操作をやり直しても、別のコードになる。"""
    before, command = room.log(), f"/approve {room.key(FORM)}"
    shown = room.type(command, "n", "4001", command, "4001", command, "", "4003", command, "y", "4004", "4001")
    assert codes(shown) == ["4001", "4002", "4003", "4004"] and room.log() == before
    assert shown.count("実行しませんでした。何も変わっていません（候補は未確認のままです）") == 3 and "[中止]" in shown
    assert shown.count("この起動では、文は受け取りません") == 4  # 答え待ちでないときの数字は、ただの文
    shown = room.type(command, "4005", command.replace(room.key(FORM), room.key(BLUE)), "4005")
    assert room.verdicts() == {FORM: cand.APPROVED} and codes(shown) == ["4005", "4006"]  # 承認に使ったコードも、次の文面には使えない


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
    shown = room.type(f"/approve {room.key(NINETY)} {word} D001", OK)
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
    shown = room.type(f"/revert {change}", OK)
    assert "dp001 は、確認待ちに戻りました。やめるには /reject dp001" in shown
    back, moved = room.state()["decisions"]["d001"], ("updated_at", "change_ids", "last_change")
    assert {k: v for k, v in back.items() if k not in moved} == {k: v for k, v in kept.items() if k not in moved}
    assert room.verdicts() == {NINETY: cand.WAITING} and room.must() == {AIM: ["purpose"], NINETY: ["registered"]}
    room.type("/reject dp001", OK)
    assert room.status() == {"d001": "active", "d002": "active", **{k: "rejected" for k in new}} and room.verdicts() == {}
    room.approve(NINETY, how, "d001")  # もう一度、承認できる
    assert room.status()["d001"] == status and room.verdicts() == {NINETY: cand.APPROVED} and room.cli("verify")[0] == 0


def test_a_change_taken_back_can_be_confirmed_again(room):
    room.approve(NINETY, "replace", "d001")
    assert "確定を取り消したので" not in room.cli("list")[1]
    room.type("/revert dc004", OK)
    assert "確定を取り消したので、確認待ち（dp001）" in room.cli("list")[1]  # 登録済みの判断の下に示す候補が、承認済みに見えないように
    shown = room.type(f"/approve {room.key(NINETY)} replace d001", f"/disapprove {room.key(NINETY)}", "/pending", "/confirm dp001", OK)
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
        assert "[できません]" in part and why in part and not codes(part), (rest, part)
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
    assert shown.count("は、承認済みです（d003 として登録）。やり直すなら、先に /revert") == 5 and room.log() == before
    room.type("/revert dc003", OK)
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
    shown = room.type(f"/approve {keys['form']} {keys['sound']}", OK, f"/approve {keys['move']}", f"/approve {keys['move']} replace d003", OK)
    assert "[確認] 必ず見るものに、新しく入りました" in shown and "登録済みの d003 への「変更」と読まれています" in shown  # 先に1件を登録すると、変更だと分かる
    assert room.status() == {"d001": "active", "d002": "active", "d003": "superseded", "d004": "active", "d005": "active"}


def test_similar_registered_decisions_are_shown_but_not_decided(room):
    room.more(S2, "2026-12-19T00:00", ["保存期間は45日とします", "保存期間は60日とします"],
              {"保存期間は45日とします": [{"statement": "保存期間は45日とする。"}], "保存期間は60日とします": [{"statement": "保存期間は60日とする。"}]})
    first, second = room.key("保存期間は45日とする。"), room.key("保存期間は60日とする。")
    shown = room.type(f"/approve {first} {second}")
    assert shown.count("d001（有効）「保存期間は30日とする。」：文が近い") == 2 and "d003（一緒に登録するもの）「保存期間は45日とする。」：文が近い" in shown
    assert "以上の 2 件を登録しますか？ 実行するなら、確認コード" in shown  # 似ているだけでは、止めない。人が決める


# --- 見せた後に変わっていたら、実行しない ---


def test_an_approval_holds_only_for_what_was_shown(room):
    form, reads = room.key(FORM), {**READS, "記録の形式は1行1件のファイルに決めました": [{"statement": "記録の形式を決めた。", "nature": "durable"}]}

    def disapproved():  # 別の画面で「承認しない」とされた
        cand.save_review(room.store, PROJECT, cand.DISAPPROVE, [{**ap.source_of(room.book().events[form]), "around": []}])
        return OK

    def withdrawn():  # 「やめる」という、その後の発言が読まれた
        room.more(S2, "2026-12-19T00:00", ["記録の形式の件はやめます"], {"記録の形式の件はやめます": [{"event": "withdraw", "statement": "その形式をやめる。"}]},
                  [("その形式をやめる", "1行1件のファイル", "same")])
        return OK

    def read_again():
        room.read_again(reads)
        return OK
    before = room.log()
    for change, why in ((disapproved, "もう一度、内容を確かめてください"), (withdrawn, "もう一度、内容を確かめてください"), (read_again, "いまは使っていない読み取りです")):
        shown = room.type(f"/approve {form}", change)
        assert "[候補の承認] 実行しませんでした：表示した後に、候補か判断の記憶が変わっています" in shown and why in shown and room.log() == before
    assert room.verdicts() == {}


def test_what_has_nothing_to_do_with_the_text_does_not_stop_it(room):
    def grown():
        room.more(S2, "2026-12-19T00:00", ["通知の音は鳴らしません"], {"通知の音は鳴らしません": [{"statement": "通知の音は、鳴らさない。"}]})
        return OK
    room.type(f"/approve {room.key(FORM)}", grown)
    assert room.verdicts() == {FORM: cand.APPROVED}


@pytest.mark.parametrize("lose", ["ledger", "conversation"])
def test_nothing_is_written_when_the_records_cannot_be_trusted_anymore(room, lose):
    def changed_outside():
        if lose == "ledger":
            room.decide("ほかから足された判断", number=3)
        else:
            shutil.rmtree(room.devlog)
        return OK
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
            room.type(f"/approve {room.key(FORM)}", OK, session=session)
    assert room.type() and room.log() == before and room.verdicts() == {}


def test_a_failed_write_is_told_and_stops_further_writing(room, monkeypatch):
    before, session = room.log(), room.session()
    with monkeypatch.context() as patched:
        patched.setattr(dm, "append_events", raises(DecisionError("書けません")))
        shown = room.type(f"/approve {room.key(FORM)}", OK, f"/approve {room.key(BLUE)}", session=session)
    assert "[候補の承認] 書き込みに失敗しました：判断の記憶へ記録を写せませんでした（一次記憶には記録済みで、次の起動時に補います）" in shown
    assert "[できません] 判断の記憶の書き込みを停止しています" in shown and room.log() == before
    assert room.type() and room.verdicts() == {FORM: cand.APPROVED}


def test_an_interruption_while_writing_ends_the_screen(room, monkeypatch):
    with monkeypatch.context() as patched:
        patched.setattr(dm, "append_events", raises(KeyboardInterrupt()))
        shown = room.type(f"/approve {room.key(FORM)}", OK, code=1)
    assert shown.endswith("[中断] 途中で止めました。書いたかどうかは、次に起動したときに確かめてください（/decisions・/revert）")
    assert room.type() and room.verdicts() == {FORM: cand.APPROVED}


def test_the_first_approval_makes_the_ledger(room):
    form = room.key(FORM)
    room.decisions.unlink()
    shown = room.type()
    assert "[確認] 判断のログは、まだありません。場所が違うときは、承認しないで終了し" in shown and "登録済み 0 件" in shown and not room.decisions.exists()
    room.type(f"/approve {form}", OK)
    assert room.status() == {"d001": "active"} and room.verdicts() == {FORM: cand.APPROVED}


# --- 文面が出る前に用意された入力 ---


ASKED = ["/approve {ninety} replace d001", "/approve {form}", "/disapprove {form}", "/purpose 過去の判断を忘れないこと", "/confirm dp001", "/reject dp001", "/revert dc001", "/revert rv0001"]


@pytest.mark.parametrize("command", ASKED)
def test_nothing_prepared_before_the_text_is_an_answer(room, command):
    """先に打っておいた文字や、まとめて貼り付けた行では、承認にならない。画面に出た確認コードを見て打ったときだけ、書く。"""
    room.type(f"/approve {room.key(STAY)} end d002", OK, "/revert dc003", OK, f"/disapprove {room.key(TASK)}", OK)  # dp001 と rv0001 を作る
    command = command.format(ninety=room.key(NINETY), form=room.key(FORM))
    before, kept = room.log(), room.reviews()
    for prepared in (["y"], ["Y", "y"], [" y "], ["", "y"], ["はい", "y", "exit"], ["1", "2", "3"]):
        shown = room.type(command, *prepared, command, *prepared)
        assert room.log() == before and room.reviews() == kept, prepared
        assert len(codes(shown)) == (1 if "exit" in prepared else 2)
    shown = room.type(command, "y")
    assert f"[確認] {confirmation.RETRY}" in shown or f"[警告] {confirmation.RETRY}" in shown  # y では承認にならないことと、やり直し方を示す
    assert confirmation.RETRY not in room.type(command, "n", command, "")
    assert room.log() == before and room.reviews() == kept
    room.type(command, OK)
    assert (room.log(), room.reviews()) != (before, kept)


def test_the_code_comes_last_after_the_whole_text(room):
    """文面の全部を出した後の、最後の行にコードがあり、そのすぐ後で答えを待つ。"""
    shown = room.type(f"/approve {room.key(NINETY)} replace d001", "n")
    text, answer = shown.split("\n\n確認> n\n")
    assert text.split("\n")[-1] == f"d001 を置き換えますか？ 実行するなら、確認コード {codes(shown)[0]} を入力してください（ほかの入力では、何も変わりません）"
    assert "実行しませんでした" in answer and "確認コード" not in answer


@pytest.mark.parametrize("command", ["/confirm dp001", "/reject dp001", "/revert dc001"])
def test_the_ordinary_chat_at_a_terminal_asks_for_the_code_too(room, command):
    room.type(f"/approve {room.key(STAY)} end d002", OK, "/revert dc003", OK)
    before = room.log()

    def talk(*inputs, at_terminal=True):
        shown, inputs, session = [], iter(inputs), room.session()

        def type_(prompt):
            typed = next(inputs, None)
            if typed is None:
                raise EOFError
            return codes("\n".join(shown))[-1] if typed == OK else typed
        session.codes = confirmation.Codes() if at_terminal else None
        cli.run(session, type_, shown.append)
        assert session.llm.asked == []
        return "\n".join(shown)
    shown = talk(command, "y")
    assert room.log() == before and len(codes(shown)) == 1 and "（y/N）" not in shown and f"[警告] {confirmation.RETRY}" in shown
    shown = talk(command, "n", at_terminal=False)
    assert room.log() == before and codes(shown) == [] and "（y/N）" in shown
    shown = talk(command, OK)
    change = room.rows()[-1]["events"][-1] if "events" in room.rows()[-1] else room.rows()[-1]
    assert room.log() != before and codes(change["presented"]) == codes(shown) == [change["approval_input"]]


def test_a_chat_that_is_not_at_a_terminal_is_answered_with_y(room):
    """パイプなどで渡した入力（決まった操作を順に流す使い方）は、これまでどおり。"""
    room.type(f"/approve {room.key(STAY)} end d002", OK, "/revert dc003", OK)
    before, shown, inputs = room.log(), [], iter(["/confirm dp001", "y", "exit"])
    cli.run(room.session(), lambda prompt: next(inputs), shown.append)
    assert room.log() != before and "（y/N）" in "\n".join(shown) and codes("\n".join(shown)) == []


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
    room.type(f"/approve {room.key(FORM)}", OK, f"/approve {room.key(NINETY)} replace d001", OK, "/revert dc005", OK, f"/disapprove {room.key(TASK)} 終わった作業", OK,
              f"/approve {room.key(STAY)} end d002", OK)
    shown = room.type("/list 済", "/list", "/list 4", "/review", "/decisions", f"/show {room.key(TASK)}")
    for line in (f"決定・承認済み（d003 として登録） 2026-12-18 09:10「{FORM}」", f"変更・確定を取り消し、確認待ち（d001 の置き換え → d004） 2026-12-18 09:02「{NINETY}」",
                 f"決定・承認しなかった 2026-12-18 09:12「{TASK}」", f"維持・承認済み（d002 の終了） 2026-12-18 09:04「{STAY}」", f"取り消し・未確認 2026-12-18 09:04「{BLUE}」",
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
    room.type(f"/disapprove {room.key(NINETY)} まだ早い", OK, "/revert rv0001", OK, f"/approve {room.key(NINETY)} replace d001", OK, "/revert dc004", OK, "/reject dp001", OK,
              f"/approve {room.key(NINETY)} end d001", OK)
    data = room.json("show", room.key(NINETY))
    assert [(r["action"], r["id"], r["about"], r["memo"]) for r in data["reviews"]] == [
        ("disapprove", "rv0001", None, "まだ早い"), ("restore", "rv0002", None, None), ("approve", "dc003", "d003", None), ("replace", "dc004", "d001", None),
        ("revert", "dr001", "dc004", None), ("reject", "dj001", "dp001", None), ("end", "dc005", "d001", None)]
    shown = room.type(f"/show {room.key(NINETY)}")
    order = [shown.index(text) for text in ("「承認しない」とした（rv0001） メモ「まだ早い」", "「承認しない」の取り消し（rv0002）", "承認して登録（d003・dc003）", "承認して置き換え（d001・dc004）",
                                            "登録・変更の取り消し（dc004・dr001）", "確認待ちの却下（dp001・dj001）", "承認して終了（d001・dc005）")]
    assert order == sorted(order) and f"人が確かめた結果：承認済み（登録済みの判断 d001「{KEEP}」。承認したのは、d001 の終了）" in shown


# --- 読み直し ---


def test_an_approval_follows_the_same_reading_after_reading_again(room):
    room.type(f"/approve {room.key(FORM)}", OK, f"/approve {room.key(NINETY)} replace d001", OK)
    before, old = room.log(), room.key(FORM)
    room.read_again(READS)
    assert room.key(FORM) != old and room.verdicts() == {FORM: cand.APPROVED, NINETY: cand.APPROVED} and room.must() == {AIM: ["purpose"]}
    shown = room.type("/list 済", f"/show {room.key(NINETY)}", f"/approve {room.key(FORM)}", f"/approve {room.key(NINETY)} replace d001", "/list 読み直し")
    assert f"決定・承認済み（d003 として登録） 2026-12-18 09:10「{FORM}」" in shown and "は、承認済みです（d003 として登録）" in shown
    assert f"変更・承認済み（d001 の置き換え → d004） 2026-12-18 09:02「{NINETY}」" in shown and "は、承認済みです（d001 の置き換え → d004）" in shown
    assert f"人が確かめた結果：承認済み（登録済みの判断 d004「{NINETY}」。承認したのは、d001 の置き換え → d004）" in shown and "承認済みとしていないもの 0 件（新しい順）" in shown
    assert room.log() == before and room.cli("verify")[0] == 0  # 登録した内容は、変わらない


def ninety(statement=NINETY, event="change", follows=("d001",), **changes):
    """「推奨どおり承認します」の、別の読み取り方。はじめの読み取りは、d001 への「変更」。"""
    return {**READS, "推奨どおり承認します": [{"event": event, "statement": statement, "ai": ai(2, "保存期間は90日にする"), "follows": list(follows), "nature": "interim", **changes}]}


WIDER = NINETY + "書き手も2つにする。"
NOT_APPROVED = "いまの読み取りは、承認したものではありません。そのときと違う所："


@pytest.mark.parametrize("words, reads, why, must", [
    (NINETY, ninety(follows=["d002"]), "相手（d002 が加わった、d001 が外れた）", True),
    (NINETY, ninety(follows=["d001", "d002"]), "相手（d002 が加わった）", True),
    (NINETY, ninety(follows=[]), "相手（d001 が外れた）", False),
    (WIDER, ninety(WIDER), f"文（そのときの AI の文は「{NINETY}」）", True),
    (WIDER, ninety(WIDER, follows=["d001", "d002"]), f"文（そのときの AI の文は「{NINETY}」）・相手（d002 が加わった）", True),
    (NINETY, ninety(nature="durable"), "方針の性質", True),
    (NINETY, ninety(when={"n": 3, "quote": "記事にも使う"}), "時期", True),
    (NINETY, ninety(event="decline"), "起きたこと（変更 → 却下）", True),
    (NINETY, ninety(ai=ai(2, "色は赤にする")), "どの読み取りに当たるか、決められない", True),
], ids=["another", "added", "gone", "words", "words-added", "nature", "when", "event", "proposal"])
def test_an_approval_does_not_cover_another_content_or_target(room, words, reads, why, must):
    """読み直しで、人が見ていない内容か相手になったら、承認が無かったときと同じ所に、前の承認を添えて、もう一度出す。"""
    room.approve(NINETY, "replace", "d001")
    before, status = room.log(), room.status()
    room.read_again(reads)
    key = room.key(words)
    assert room.verdicts() == {} and (words in room.must()) == must
    assert room.json("list")["counts"]["loose"] == (1 if must else 2)  # どの判断にも結ばれなくなったものは、結ばれなかった「変更」の件数に入る
    shown = room.type("/review", "/list 読み直し", f"/show {key}", "/list 済")
    review, lapsed, one, done = shown.split("確認> ")[1:]
    assert "未確認（前の承認とは違う）" in one and f"{NOT_APPROVED}{why}\n" in one and f"前に承認したもの：d003「{NINETY}」" in lapsed
    assert f"登録済みの判断 d003（有効）：「{NINETY}」（d001 の置き換えとして承認）" in one and "確かめた候補 0 件" in done
    assert (f"{NOT_APPROVED}{why}\n" in review) == must and "承認済みとしていないもの 1 件（/list 読み直し）。前の登録は変わっていません" in review
    code, listed = room.cli("list")
    assert "未確認（前の承認とは違う）" in listed and room.json("list")["counts"]["lapsed"] == 1 and room.json("list")["counts"]["approved"] == 0
    assert "承認済みとしていないもの 1 件（list の「未確認（前の承認とは違う）」。前の登録は変わっていません）" in listed
    assert room.log() == before and room.status() == status and room.cli("verify")[0] == 0  # 前の承認の記録も、登録した内容も、変えない


def test_an_approval_of_the_end_does_not_cover_another_target(room):
    room.approve(BLUE)
    room.approve(STOP, "end", "d003")
    assert room.verdicts() == {BLUE: cand.APPROVED, STOP: cand.APPROVED}
    shown = room.type("/list 済")
    assert f"取り消し・承認済み（d003 の終了） 2026-12-18 09:08「{STOP}」。この文は登録していません" in shown and "d003 として登録" in shown
    room.read_again({**READS, "画面の色は青をやめます": [{"event": "withdraw", "statement": STOP, "follows": ["d002"]}]})
    assert room.verdicts() == {BLUE: cand.APPROVED} and room.must()[STOP] == ["registered"]
    assert f"{NOT_APPROVED}相手（d002 が加わった、d003 が外れた）" in room.type("/review") and room.status()["d002"] == "active"


def relink(room, *links):
    """つなぎだけを、新しい設定で、全部やり直す。候補の ID も内容も変わらない。"""
    room.configure(link={"model": f"model-{len(room.records())}"})
    reader = Reader(READS, links)
    code, text = room.run(reader, "--redo")
    assert code in (0, 2) and not reader.count(cand.EXTRACT), text


def test_an_approval_does_not_cover_a_target_added_by_linking_only(room):
    room.approve(NINETY, "replace", "d001")
    key = room.key(NINETY)
    relink(room, (NINETY, "d002", "related"))
    assert room.key(NINETY) == key and room.verdicts() == {} and room.must()[NINETY] == ["registered"]
    assert f"{NOT_APPROVED}相手（d002 が加わった）" in room.type("/review")
    relink(room)
    assert room.verdicts() == {NINETY: cand.APPROVED} and NINETY not in room.must()  # 元の相手に戻れば、承認も当てはまる


def test_an_approval_does_not_cover_a_target_lost_by_linking_only(room):
    sixty = "保存期間を60日に変える。"
    room.more(S2, "2026-12-19T00:00", ["保存期間は60日に変えます"], {"保存期間は60日に変えます": [{"event": "change", "statement": sixty}]}, [(sixty, "d001", "related")])
    room.approve(sixty, "replace", "d001")
    # 変えた対象か、承認で登録した判断（d003）に結ばれていれば当てはまる。ほかの判断だけに結ばれるか、どれにも結ばれなくなれば、当てはまらない
    for target, kept in (("d001", True), ("d003", True), ("d002", False), (None, False)):
        relink(room, *[(sixty, target, "related")] * bool(target))
        assert (room.verdicts() == {sixty: cand.APPROVED}) == kept, target
    assert "[確認] 前に承認したが、いまの読み取りは内容か相手が違うため、承認済みとしていないもの 1 件" in room.type("/review")


@pytest.mark.parametrize("words, kept", [(NINETY, True), ("保存期間は、当面90日とする。", True), ("保存期間は90日とする。", False)], ids=["ai", "approved", "neither"])
def test_an_edited_approval_covers_the_words_the_person_saw(room, words, kept):
    """承認のときに直した文は、AI の元の文と一緒に、人が見ている。どちらとも違う文は、見ていない。"""
    room.type(f"/edit {room.key(NINETY)} 文 保存期間は、当面90日とする。", f"/approve {room.key(NINETY)} replace d001", OK)
    room.read_again(ninety(words))
    assert room.verdicts() == ({words: cand.APPROVED} if kept else {}) and (words in room.must()) != kept
    shown = room.type("/list 済", "/list 読み直し")
    # 一覧の「」は AI の文なので、承認した文と違えば、承認した文も並べる
    assert (f"2026-12-18 09:02「{NINETY}」。承認した文「保存期間は、当面90日とする。」" in shown) == (words == NINETY)
    assert (f"2026-12-18 09:02「{words}」。前に承認したもの：d003「保存期間は、当面90日とする。」" in shown) != kept


def test_a_relation_to_what_was_registered_later_keeps_the_approval(room):
    """ただの関係は、確かめたときに登録済みだった判断に、新しく結ばれたときだけ、もう一度見せる。"""
    room.approve(FORM)
    room.approve(BLUE)  # FORM より前の発言。FORM を承認した後に登録した
    relink(room, (FORM, "d004", "related"))
    assert room.verdicts() == {FORM: cand.APPROVED, BLUE: cand.APPROVED}
    relink(room, (FORM, "d001", "related"))
    assert room.verdicts() == {BLUE: cand.APPROVED} and FORM not in room.must()  # 必ず見るものの種類ではないので、関係する決定に並ぶ
    data = room.json("review")
    assert [r["registered"] for r in data["related"]] == ["d001"] and "相手（d001 が加わった）" in room.type(f"/show {room.key(FORM)}")


def test_a_change_to_what_was_registered_later_is_shown_again(room):
    """前に承認した「変更」が、後から登録した判断を変えるものと分かったら、必ず見るものに出す。"""
    room.more(S2, "2026-12-17T00:00", ["窓は2つにします"], {"窓は2つにします": [{"statement": "窓は2つ。"}]})
    room.more(S3, "2026-12-19T00:00", ["窓は3つに変えます"], {"窓は3つに変えます": [{"event": "change", "statement": "窓は3つ。"}]}, [("窓は3つ。", "窓は2つ。", "related")])
    room.approve("窓は3つ。")
    assert room.verdicts() == {"窓は3つ。": cand.APPROVED} and "窓は3つ。" not in room.must()
    shown = room.approve("窓は2つ。")
    assert "[確認] 必ず見るものに、新しく入りました：" in shown and room.must()["窓は3つ。"] == ["registered"] and room.verdicts() == {"窓は2つ。": cand.APPROVED}
    shown = room.type(f"/approve {room.key('窓は3つ。')} replace d004", f"/approve {room.key('窓は3つ。')} end d004", OK, "/list 済")
    assert "同じ内容の判断があるので、登録しません: d003" in shown and "対象をやめるだけなら end を選んでください" in shown
    assert room.status()["d004"] == "ended" and "窓は3つ。" not in room.must() and "変更・承認済み（d003 として登録・d004 の終了）" in shown


@pytest.mark.parametrize("before, after", [("project", "task"), ("project", None), ("task", "project")])
def test_an_approval_of_a_purpose_does_not_cover_another_range(room, before, after):
    """個別の作業の目的として確かめたものが、読み直しで全体の目的になったら、もう一度見せる。逆も、承認したものとは違うと示す。"""
    def reads(level):
        return {**READS, "過去の判断を忘れずに使えること": [{"kind": "purpose", "level": level, "statement": AIM}]}
    room.read_again(reads(before))
    room.approve(AIM)
    assert room.verdicts() == {AIM: cand.APPROVED} and AIM not in room.must()
    room.read_again(reads(after))
    assert room.verdicts() == {} and (AIM in room.must()) == (after != "task")
    assert f"{NOT_APPROVED}目的の範囲\n" in room.type(f"/show {room.key(AIM)}") and room.status()["d003"] == "active"


def test_a_purpose_read_as_replacing_a_later_one_is_shown_again(room):
    """前に承認した目的が、後から登録した目的を置き換えるものと読まれているとき。どちらも有効なまま、黙って並べない。"""
    keep = "判断を残せるようにする。"
    room.more(S2, "2026-12-17T00:00", ["このツールの目的は判断を残すことです"], {"このツールの目的は判断を残すことです": [{"kind": "purpose", "level": "project", "statement": keep}]})
    relink(room, (AIM, keep, "replaces"))
    room.approve(AIM)
    assert room.verdicts() == {AIM: cand.APPROVED}
    room.approve(keep)
    assert room.verdicts() == {keep: cand.APPROVED} and room.must()[AIM] == ["purpose"] and "相手（d004 が加わった）" in room.type("/review")
    relink(room, (AIM, keep, "related"))  # ただの関係なら、後から登録したものに結ばれていても、そのまま
    assert room.verdicts() == {AIM: cand.APPROVED, keep: cand.APPROVED}


def test_a_relation_is_compared_with_the_last_review(room, monkeypatch):
    """「承認しない」とした後に登録された判断は、その後の承認のときには登録済みだった。結ばれたら、もう一度見せる。"""
    clock = [datetime(2026, 12, 20, tzinfo=timezone.utc)]

    def tick(*args):
        clock[0] += timedelta(seconds=1)
        return clock[0].isoformat()
    monkeypatch.setattr(chat, "timestamp_now", tick)
    monkeypatch.setattr(intake, "now_iso", tick)
    room.type(f"/disapprove {room.key(FORM)}", OK, f"/approve {room.key(BLUE)}", OK, f"/approve {room.key(FORM)}", OK)
    relink(room, (FORM, "d003", "related"))
    assert room.verdicts() == {BLUE: cand.APPROVED} and "相手（d003 が加わった）" in room.type(f"/show {room.key(FORM)}")


def test_only_the_reading_of_the_same_matter_is_named_as_the_earlier_approval(room):
    """同じ発言から、別の種類や、別の案についての読み取りも出ているとき。前の承認と並べるのは、同じ件だけ。"""
    room.approve(FORM)
    room.read_again({**READS, "記録の形式は1行1件のファイルに決めました": [{"statement": "形式は1行1件。"}, {"kind": "purpose", "level": "task", "statement": "記録を読めるようにする。"}]})
    shown = room.type("/list 読み直し")
    assert "承認済みとしていないもの 1 件" in shown and f"「形式は1行1件。」。前に承認したもの：d003「{FORM}」" in shown and "記録を読めるようにする。" not in shown


def test_only_the_reading_of_the_same_proposal_is_named_as_the_earlier_approval(room):
    two_from_the_same_words(room)
    room.approve("色は赤。")
    room.read_again({**READS, "その2つでお願いします": [{"statement": "赤で決める。", "ai": ai(2, "色は赤にします")}, {"statement": "90日で決める。", "ai": ai(2, "期間は90日にします")}]})
    shown = room.type("/list 読み直し")
    assert "承認済みとしていないもの 1 件" in shown and "「赤で決める。」。前に承認したもの：d003「色は赤。」" in shown and "90日で決める。" not in shown


def test_what_followed_stays_in_sight_beside_a_misdirected_message(room):
    """「宛先違い」とされた発言が、ほかにあるときも（必ず見るものは、その報告が誤りだったとみなした計算から決める）。"""
    room.approve(BLUE)
    room.read_again({**READS, "画面の色は青にします": [{"statement": BLUE + "字は白にする。", "nature": "technology"}]})
    talk = Talk(S2, "2026-12-19T00:00")
    talk.turn("通知の音は鳴らしません")
    talk.turn("さきほどの発言は、別の件への宛先違いでした")
    room.load(talk).run(Reader({"通知の音は鳴らしません": [{"statement": "音は鳴らさない。", "nature": "durable"}]}, misdirected=[("通知の音は鳴らしません", "宛先違いでした")]))
    assert room.must()["音は鳴らさない。"] == ["misdirected"] and room.must()[STOP] == ["registered"]


def test_what_followed_an_approved_reading_stays_in_sight(room):
    """承認が当てはまらなくなっても、それを受けた後の「取り消し」が、登録した判断へのものだったことは、見落とさない。"""
    room.approve(BLUE)
    assert room.must()[STOP] == ["registered"]
    deep = BLUE + "字は白にする。"
    room.read_again({**READS, "画面の色は青にします": [{"statement": deep, "nature": "technology"}]})
    assert room.verdicts() == {} and room.must()[STOP] == ["registered"] and deep not in room.must()
    listed, shown = room.cli("list")[1], room.type("/review", f"/show {room.key(deep)}")
    assert f"内容か相手が違うので、承認済みではない [取り消し・未確認（前の承認とは違う）]：2026-12-18 09:04「{deep}」" in listed.split(f"d003「{BLUE}」")[1]
    assert f"登録済みの判断 d003（有効）：「{BLUE}」" in shown and f"登録済み「{BLUE}」 d003" in shown.split("経緯（")[1]
    room.approve(STOP, "end", "d003")
    assert room.verdicts() == {STOP: cand.APPROVED} and STOP not in room.must() and room.status()["d003"] == "ended"
    assert room.json("list")["counts"]["lapsed"] == 1  # 決定のほうは、前の承認とは違うまま


def test_a_reading_whose_target_moved_can_be_settled(room):
    """前の登録を残したまま片付けるなら「承認しない」。新しい相手も変えるなら、もう1つの操作として承認する。"""
    room.approve(NINETY, "replace", "d001")
    relink(room, (NINETY, "d002", "related"))
    key, before = room.key(NINETY), room.log()
    shown = room.type(f"/disapprove {key}", OK, "/list 済", f"/show {key}")
    assert "AI が結んでいる登録済みの判断：d001・d002（この記録では、どれも変わりません）" in shown and "前に、同じ所の候補から承認した d003 も、そのままです" in shown
    assert "変更・承認済み（d001 の置き換え → d003。後から「承認しない」とも記録 rv0001）" in shown and NINETY not in room.must() and room.log() == before
    assert "・d001 の置き換え → d003。後から「承認しない」とも記録（rv0001）：" in room.cli("list")[1] and room.json("list")["counts"]["lapsed"] == 0
    relink(room)
    relink(room, (NINETY, "d002", "related"))
    assert room.verdicts() == {NINETY: cand.APPROVED}  # 片付けたことは、つなぎをやり直しても残る
    room.type("/revert rv0001", OK)
    assert room.verdicts() == {} and room.must()[NINETY] == ["registered"]
    shown = room.type(f"/approve {key} end d002", OK, "/list 済", f"/approve {key} end d003", "/revert dc005", OK, f"/approve {key} add", "/reject dp002", OK)
    assert "変更・承認済み（d001 の置き換え → d003・d002 の終了）" in shown and "は、承認済みです（d001 の置き換え → d003・d002 の終了）" in shown
    assert "確認待ちです（dp002）" in shown  # 2つ目の確定だけを取り消したとき
    assert room.status() == {"d001": "superseded", "d002": "active", "d003": "active"} and room.verdicts() == {} and room.must()[NINETY] == ["registered"]


@pytest.mark.parametrize("follows", [["d002"], []], ids=["another", "none"])
def test_a_reading_that_lost_its_target_can_be_put_away(room, follows):
    room.approve(NINETY, "replace", "d001")
    room.read_again(ninety(follows=follows))
    assert room.verdicts() == {}
    room.type(f"/disapprove {room.key(NINETY)}", OK)
    assert room.verdicts() == {NINETY: cand.APPROVED} and NINETY not in room.must() and room.json("list")["counts"]["lapsed"] == 0
    assert "d001 の置き換え → d003。後から「承認しない」とも記録 rv0001" in room.type("/list 済")


def test_a_disapproval_stays_when_what_it_spoke_of_is_registered_later(room):
    """「やめる」を承認しないとしたとき、その相手の発言も見ている。相手を後から登録しても、もう一度は見せない。"""
    room.type(f"/disapprove {room.key(STOP)}", OK)
    shown = room.approve(BLUE)
    assert "会話の中で、後から「取り消し」になったと読まれています" in shown  # 登録するときに、そのことは伝える
    assert room.verdicts() == {STOP: cand.DISAPPROVED, BLUE: cand.APPROVED} and STOP not in room.must()


def test_what_is_reached_through_another_reading_is_shown_and_counted_as_seen(room):
    """登録済みの判断について出された案を通して、その判断に関係する発言。文面で見せて、見たものとして扱う。"""
    talk_more(room, {"期間は45日でどうでしょう": [{"event": "raise", "statement": "45日にする案。", "follows": ["d001"]}], "ではそう変えます": [
        {"event": "change", "statement": "45日に変える。", "follows": ["期間は45日でどうでしょう"]}], "それで決めます": [{"statement": "45日に決める。", "follows": ["期間は45日でどうでしょう"]}]})
    assert room.must()["45日に変える。"] == ["registered"]
    shown = room.type(f"/disapprove {room.key('45日に変える。')}", OK, f"/approve {room.key('45日に決める。')}", OK)
    assert "AI が結んでいる登録済みの判断：d001（この記録では" in shown and f"d001（有効）「{KEEP}」：AI が、ほかの発言を通して結んだ" in shown
    assert room.verdicts() == {"45日に変える。": cand.DISAPPROVED, "45日に決める。": cand.APPROVED} and "45日に変える。" not in room.must()


def test_a_disapproval_does_not_cover_a_target_added_later(room):
    room.type(f"/disapprove {room.key(NINETY)}", OK)
    relink(room, (NINETY, "d002", "related"))
    assert room.verdicts() == {} and room.must()[NINETY] == ["registered"]
    assert "前に、同じ所の候補を「承認しない」としました（rv0001" in room.type("/review")
    relink(room)
    assert room.verdicts() == {NINETY: cand.DISAPPROVED}


def test_the_targets_that_were_shown_are_kept_with_the_approval(room):
    """AI が2つの判断に結んだ変更を、1つだけに使うとき。もう1つは変えないことも、承認する文面に出て、記録に残る。"""
    room.read_again(ninety(follows=["d001", "d002"]))
    shown = room.approve(NINETY, "replace", "d001")
    assert "  d002 は、変えません（AI は、この発言を、d002 への「変更」とも読んでいます）" in shown.split("元の読み取り")[0]
    kept = room.state()["decisions"]["d003"]["candidate"]
    assert kept["about"] == ["d001", "d002"] and room.verdicts() == {NINETY: cand.APPROVED} and NINETY not in room.must()
    room.type(f"/disapprove {room.key(STAY)}", OK)
    assert json.loads(room.reviews()["rv0001.json"])["candidates"][0]["about"] == ["d002"]
    approval, = room.json("show", room.key(NINETY))["reviewed"]["approvals"]
    assert [approval[k] for k in ("operation", "target", "decision", "about", "statement")] == ["replace", "d001", "d003", ["d001", "d002"], NINETY]
    room.read_again(ninety(follows=["d002"]))  # 変えた対象から外れ、変えないとした判断だけに結ばれた
    assert NINETY not in room.verdicts() and f"{NOT_APPROVED}相手（d001 が外れた）" in room.type("/review")


def test_an_approval_without_the_recorded_targets_covers_only_its_own(room):
    """相手の記録（about）が無かったころの行も読める。その承認は、変えた対象と、登録した判断だけに当てはまる。"""
    room.approve(NINETY, "replace", "d001")
    rows = room.rows()
    assert rows[-1]["events"][0]["candidate"].pop("about") == ["d001"]
    room.decisions.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert room.verdicts() == {NINETY: cand.APPROVED}
    relink(room, (NINETY, "d002", "related"))
    assert room.verdicts() == {} and room.must()[NINETY] == ["registered"]
    room.read_again(ninety(follows=[]))
    assert room.verdicts() == {} and "相手（d001 が外れた）" in room.type(f"/show {room.key(NINETY)}")


def test_an_approval_without_the_recorded_targets_covers_what_was_kept_beside_it(room):
    room.approve(STAY, "add")
    rows = room.rows()
    assert rows[-1]["events"][0]["related"] == ["d002"] and rows[-1]["events"][0]["candidate"].pop("about") == ["d002"]
    room.decisions.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert room.verdicts() == {STAY: cand.APPROVED}


@pytest.mark.parametrize("about", ["d001", [1], [""], None, {"d001": 1}])
def test_the_recorded_targets_are_checked(room, about):
    room.approve(FORM)
    event, = room.rows()[-1]["events"]
    assert dm.replay([event])["decisions"]["d003"]["candidate"]["about"] == []
    event["candidate"]["about"] = about
    with pytest.raises(dm.DecisionError, match="候補の出典"):
        dm.replay([event])


HOWS = [(), ("add",), *((how, target) for how in ("replace", "correct", "end") for target in ("d001", "d002"))]


@pytest.mark.parametrize("how", HOWS, ids="-".join)
def test_an_approval_covers_the_reading_that_was_just_approved(room, how):
    """どの候補を、どのしかたで承認しても、承認した直後に「前の承認とは違う」にはならない。"""
    room.more(S2, "2026-12-19T00:00", ["保存期間と書き手を変えます"], {"保存期間と書き手を変えます": [{"event": "change", "statement": "両方を変える。", "follows": ["d001"]}]},
              [("両方を変える。", "d002", "related"), ("両方を変える。", NINETY, "same"), ("両方を変える。", BLUE, "related")])
    book = room.book()
    for event in book.events.values():
        try:
            made = room.desk().prepare(ap.Request(ap.APPROVE, (event.id,), *how))
        except ap.ApprovalError:
            continue
        view = ap._View(book, made.events("y", intake.now_iso()))
        verdict = view.state.reviewed[event.id]
        assert verdict["status"] == cand.APPROVED and not view.state.lapsed and event.id not in view.state.must, event.statement


@pytest.mark.parametrize("readings", [
    [{"event": "change", "statement": FORM}], [{"statement": "形式を1行1件にする。"}, {"statement": "形式をファイルにする。"}],
    [READS["記録の形式は1行1件のファイルに決めました"][0], {"statement": "形式をファイルにする。"}]], ids=["event", "split", "beside-the-same"])
def test_a_reading_that_no_longer_matches_is_shown_again_with_the_earlier_approval(room, readings):
    room.approve(FORM)
    before = room.log()
    room.read_again({**READS, "記録の形式は1行1件のファイルに決めました": readings})
    keys = [room.key(r["statement"]) for r in readings]
    assert room.verdicts() == {} and room.log() == before  # 別の読み取りになったので、承認済みとは示さない。登録は、そのまま残る
    shown = room.type(f"/show {keys[0]}", f"/approve {keys[0]} {room.key(TASK)}", f"/edit {keys[0]} 文 別の文", f"/approve {keys[0]}")
    assert f"[確認] 前に、同じ所の候補から承認した、登録済みの判断 d003（有効）：「{FORM}」" in shown
    assert "前に、同じ所の候補を承認している（d003）ため、まとめては承認できません" in shown
    assert "[注意] 前に、同じ所の候補を承認しています（d003）。いまの読み取りは、そのとき承認したものと違います。同じ内容なら、登録すると二重になります" in shown
    assert room.log() == before


def test_a_disapproval_is_not_carried_over_but_told(room):
    room.type(f"/disapprove {room.key(NINETY)} まだ早い", OK)
    assert room.must() == {AIM: ["purpose"]}
    room.read_again(READS)
    assert room.verdicts() == {} and room.must() == {AIM: ["purpose"], NINETY: ["registered"]}  # 読み直した後は、もう一度見せる
    shown = room.type(f"/approve {room.key(NINETY)} replace d001", "n", "/revert", "/revert rv0001", OK)
    assert shown.count("前に、同じ所の候補を「承認しない」としました（rv0001") == 1  # 必ず見るものの中で示す
    assert "[注意] 前に、同じ所の候補を「承認しない」としています（rv0001）" in shown and "[承認しない] rv0001" in shown
    assert f"- 「{NINETY}」" in shown and "（いまは使っていない読み取り）" in shown and "rv0001 を取り消しました（rv0002）" in shown and room.cli("verify")[0] == 0


# --- 承認しない ---


def test_a_disapproval_is_kept_outside_the_ledger_and_can_be_taken_back(room):
    before, form = room.log(), room.key(FORM)
    shown = room.type(f"/disapprove {room.key(NINETY)}、{form} まだ、決めない, 2 件とも", OK)
    assert "「承認しない」と記録する候補 2 件" in shown and "メモ：「まだ、決めない, 2 件とも」" in shown and "2 件を記録しました（rv0001。取り消すには /revert rv0001）" in shown
    assert room.log() == before and room.verdicts() == {NINETY: cand.DISAPPROVED, FORM: cand.DISAPPROVED} and room.must() == {AIM: ["purpose"]}
    record, = (json.loads(raw) for raw in room.reviews().values())
    assert (record["project"], record["action"], record["memo"], record["input"]) == (PROJECT, "disapprove", "まだ、決めない, 2 件とも", *codes(shown)) and FORM in record["presented"]
    assert codes(record["presented"]) == [record["input"]]  # 見せたコードと、打ったコードの両方が残る
    assert [c["statement"] for c in record["candidates"]] == [NINETY, FORM] and record["candidates"][0]["ai"][0]["quote"] == "保存期間は90日にする"
    listed = room.cli("list")[1]
    assert f"[決定・承認しなかった] 2026-12-18 09:10「{FORM}」" in listed and "「承認しなかった」と付いたもののほかは、すべて未確認です" in listed
    shown = room.type(f"/disapprove {form}", "/revert rv0001", "n", "/revert rv0002", "/revert rv0001", OK, "/revert rv0001", "/revert rv0002")
    assert "もう「承認しない」としています（rv0001）" in shown and "「承認しない」のままです" in shown and "rv0002 という確認の記録はありません" in shown
    assert "rv0001 を取り消しました（rv0002）。候補は未確認に戻りました" in shown and "rv0001 は、取り消し済みか" in shown and "rv0002 は、取り消しの記録です" in shown
    assert room.verdicts() == {} and room.must() == {AIM: ["purpose"], NINETY: ["registered"]} and list(room.reviews()) == ["rv0001.json", "rv0002.json"]
    assert room.log() == before and room.json("verify")["reviews"] == 2


def test_an_approval_wins_over_an_earlier_disapproval(room):
    room.type(f"/disapprove {room.key(FORM)}", OK)
    shown = room.approve(FORM)
    assert "[注意] この候補は、前に「承認しない」としています（rv0001）。承認すると、登録が優先されます" in shown and room.verdicts() == {FORM: cand.APPROVED}
    room.type("/revert dc003", OK)
    assert room.verdicts() == {FORM: cand.DISAPPROVED}  # 登録を取り消すと、前の記録に戻る


@pytest.mark.parametrize("event, back", [("decide", True), ("change", True), ("affirm", True), ("defer", False), ("raise", False), ("decline", False), ("withdraw", False)])
def test_a_disapproved_candidate_comes_back_when_it_is_said_again(room, event, back):
    room.type(f"/disapprove {room.key(FORM)}", OK)
    room.more(S2, "2026-12-19T00:00", ["形式の件の続きです"], {"形式の件の続きです": [{"event": event, "statement": "形式の件。"}]}, [("形式の件。", "1行1件のファイル", "same")])
    assert room.must() == {AIM: ["purpose"], NINETY: ["registered"], **({"形式の件。": ["again"]} if back else {})}
    shown = room.type()
    assert ("「承認しない」とした候補についての、その後の「" in shown and f"「承認しない」とした候補：2026-12-18 09:10「{FORM}」" in shown) == back
    if back:
        room.type(f"/disapprove {room.key('形式の件。')}", OK)
        assert "形式の件。" not in room.must()


def test_what_was_already_there_does_not_bring_a_disapproved_candidate_back(room):
    room.more(S2, "2026-12-19T00:00", ["形式の件の続きです"], {"形式の件の続きです": [{"statement": "形式の件。"}]}, [("形式の件。", "1行1件のファイル", "related")])
    room.type(f"/disapprove {room.key(FORM)}", OK)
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
    room.type(f"/disapprove {room.key(NINETY)}", OK, f"/disapprove {room.key(FORM)}", OK)
    path = room.store / cand.REVIEWS_DIR / "rv0001.json"
    path.write_text(json.dumps(damage(json.loads(path.read_text(encoding="utf-8")))) if damage else "{", encoding="utf-8")
    assert room.verdicts() == {} and room.must() == {AIM: ["purpose"], NINETY: ["registered"]}  # 読めない記録が、どれの取り消しだったかは分からない
    code, listed = room.cli("list")
    assert code == 1 and "[壊れています] reviews/rv0001.json" in listed and "「承認しない」とした候補も、未確認として示しています" in listed and room.cli("verify")[0] == 1
    before = room.reviews()
    shown = room.type(f"/disapprove {room.key(TASK)}", "/revert rv0002", f"/approve {room.key(FORM)}", OK)
    assert shown.count("[できません] 確認の記録に、読めないものがあるため、書けません") == 2 and room.reviews() == before
    assert room.verdicts() == {FORM: cand.APPROVED}  # 承認は、判断のログだけで決まる
    with pytest.raises(cand.CandidateError, match="読めないものがある"):
        cand.save_review(room.store, PROJECT, cand.DISAPPROVE, [])


def test_a_lost_review_is_noticed_by_its_number(room):
    room.type(f"/disapprove {room.key(NINETY)}", OK, f"/disapprove {room.key(FORM)}", OK)
    (room.store / cand.REVIEWS_DIR / "rv0001.json").unlink()
    code, listed = room.cli("list")
    assert code == 2 and "[確認] 確認の記録の番号が飛んでいます（1 件。rv0001）" in listed and "reviews/rv0001.json: 記録がありません" in room.cli("verify")[1]
    assert room.verdicts() == {FORM: cand.DISAPPROVED} and NINETY in room.must()
    room.type(f"/disapprove {room.key(TASK)}", OK)
    assert list(room.reviews()) == ["rv0002.json", "rv0003.json"]  # 無くなった番号は、使い回さない


def test_reviews_of_two_projects_share_the_numbers_but_not_the_results(room):
    room.type(f"/disapprove {room.key(FORM)}", OK)
    cand.save_review(room.store, "other", cand.DISAPPROVE, [{**ap.source_of(room.book().events[room.key(NINETY)]), "around": []}])
    room.type(f"/disapprove {room.key(TASK)}", OK)
    assert list(room.reviews()) == ["rv0001.json", "rv0002.json", "rv0003.json"] and room.verdicts() == {FORM: cand.DISAPPROVED, TASK: cand.DISAPPROVED}
    assert room.json("verify") == {"calls": 2, "reviews": 2, "errors": [], "temporary_files": 0}
    assert "rv0002 という確認の記録はありません" in room.type("/revert rv0002")


def test_a_disapproval_is_not_written_while_the_candidates_are_being_made(room):
    form = room.key(FORM)
    with FileLock(room.store / cand.LOCK_FILE):
        shown = room.type(f"/disapprove {form}", OK, f"/approve {form}", OK)
    assert "[「承認しない」の記録] 書き込みに失敗しました" in shown and room.reviews() == {} and room.verdicts() == {FORM: cand.APPROVED}


# --- 目的 ---


def test_the_first_purpose_is_written_by_the_user_and_only_once(room):
    shown = room.type("/purpose  過去の判断を　忘れないこと ", OK, "/purpose 別の目的", "/decisions", "/decisions d003")
    kept = room.state()["decisions"]["d003"]
    assert (kept["kind"], kept["statement"], kept["purpose"]["role"], kept["candidate"], kept["evidence"]) == (
        "purpose", "過去の判断を 忘れないこと", "initial", None, None)
    assert "あなたがいま書いた文を、AI を通さずに登録します" in shown and "当初の目的は、d003 として登録済みです" in shown and "/revert dc003 で取り消してから" in shown
    assert "[判断] d003（目的・有効）過去の判断を 忘れないこと" in shown and "目的の区分: 当初の目的" in shown and f"見せた文面へ「{codes(shown)[0]}」と入力（dc003）" in shown
    room.type("/revert dc003", OK, "/purpose 別の目的", OK)
    assert {k: d["statement"] for k, d in room.state()["decisions"].items() if d["status"] == "active" and d["kind"] == "purpose"} == {"d004": "別の目的"}


def test_a_purpose_read_from_the_talk_never_becomes_the_first_one(room):
    shown = room.approve(AIM)
    kept = room.state()["decisions"]["d003"]
    assert "当初の目的は、まだ登録されていません。この登録は、当初の目的にはなりません" in shown and "区分：" in shown and "方針の性質：" not in shown.split("元の読み取り")[0].split("として登録する内容")[1]
    assert (kept["kind"], kept["purpose"]["role"], kept["purpose"]["related"], kept["nature"]) == ("purpose", "adds", [], None)
    assert room.json("list")["initial_purpose"] is None and "/purpose" not in shown
    room.type("/purpose 過去の判断を忘れないこと", OK)
    assert room.json("list")["initial_purpose"]["id"] == "d004"


@pytest.mark.parametrize("how, role, status", [("emphasis", "emphasis", "active"), ("replace", "replaces", "superseded"), ("correct", "restates", "corrected")])
def test_a_purpose_is_changed_with_its_role(room, how, role, status):
    shown = room.type("/purpose 過去の判断を忘れないこと", OK, f"/approve {room.key(FORM)} {how} d003")
    assert "[できません] " + ("重点の変更は、目的だけに使います" if how == "emphasis" else "目的 d003 と候補") in shown
    shown = room.approve(AIM, how, "d003")
    kept = room.state()["decisions"]
    assert (kept["d004"]["purpose"]["role"], kept["d004"]["purpose"]["related"], kept["d003"]["status"]) == (role, ["d003"], status)
    assert dm.PURPOSE_ROLES[role] in shown and room.json("list")["initial_purpose"]["id"] == "d003"  # 変えても、当初の目的が何だったかは残る


def test_only_keeping_a_registered_purpose_needs_no_review(room):
    """登録した後の発言だけ。登録する前の発言は、どの目的のことかを、人が確かめる。"""
    room.type("/purpose 過去の判断を忘れないこと", OK)
    keeps = lambda level: [{"kind": "purpose", "event": "affirm", "statement": "目的はそのまま。", "level": level}]  # noqa: E731
    room.more(S2, "2099-01-01T00:00", ["目的は変えません"], {"目的は変えません": keeps("project")}, [("目的はそのまま", "忘れないこと", "same")])
    assert room.must() == {AIM: ["purpose"], NINETY: ["registered"]} and "目的はそのまま。" in room.type("/list まとめ")
    room.more(S3, "2099-01-02T00:00", ["目的はどちらも変えません"], {"目的はどちらも変えません": [{**keeps("project")[0], "statement": "どちらの目的もそのまま。"}]},
              [("どちらの目的もそのまま", "忘れないこと", "same"), ("どちらの目的もそのまま", AIM, "same")])
    assert room.must() == {AIM: ["purpose"], NINETY: ["registered"], "どちらの目的もそのまま。": ["purpose"]}  # 登録していない目的も続けるなら、見せる


# --- 直して承認 ---


def test_an_edited_text_is_registered_with_what_the_ai_had_read(room):
    form = room.key(FORM)
    shown = room.type(f"/edit {form} 文 記録は、当面1行1件にする。", f"/edit {form} 性質 4", f"/edit {form} 理由 -", f"/edit {form} 時期 次の版まで", f"/show {form}", f"/approve {form}", OK,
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
    shown = room.type(f"/edit {form}", f"/edit {form} 文 別の文", f"/edit {form} 戻す", f"/approve {form}", OK)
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
    shown = room.type(f"/edit {key} 文 書き直した文。", f"/approve {key}", "n", f"/edit {key} 戻す", f"/approve {key} end d001", OK)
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


def environment(room):
    """保存先を指定する環境変数。"""
    data = room.decisions.parent
    names = {f"ACM_{name}_FILE": data / file for name, file in {
        "HISTORY": "conversation.jsonl", "MEMORY": "memories.jsonl", "WORKING_MEMORY": "working_memory.json", "WORKING_MEMORY_HISTORY": "working_memory_history.jsonl",
        "LONG_TERM_MEMORY_STATE": "long_term_memory_state.json", "LONG_TERM_MEMORY_HISTORY": "long_term_memory_history.jsonl",
        "LONG_TERM_MEMORY_PENDING": "long_term_memory_pending.json", "LONG_TERM_MEMORY_CONFIRMATIONS": "long_term_memory_confirmations.jsonl",
        "LONG_TERM_MEMORY_REVERTS": "long_term_memory_reverts.jsonl", "AI_CALL_LOG": "ai_calls.jsonl"}.items()}
    return {k: str(v) for k, v in {**names, "ACM_DECISIONS_FILE": room.decisions, "ACM_EVENTS_DIR": data / "events", "ACM_CANDIDATES_DIR": room.store,
                                   "ACM_DEVLOG_DIR": room.devlog, "ACM_PROJECT": PROJECT}.items()}


@pytest.fixture
def start(room, monkeypatch, capsys):
    """ai-context-memory review を起動して、(終了コード, 表示) を返す。入力は、端末の代わりに、はじめから全部入っている（確認コードは、いつも 4827）。"""
    monkeypatch.setattr(confirmation.Codes, "new", lambda self: "4827")
    for name, value in environment(room).items():
        monkeypatch.setenv(name, value)
    monkeypatch.chdir(room.folder)
    monkeypatch.setattr(cli, "ClaudeCLI", NoAI)

    def run(*inputs, args=("review",), terminal=Terminal, seen=True):
        """seen は、標準出力が端末か（文面が画面に出るか）。"""
        monkeypatch.setattr(cli.sys, "stdin", terminal("".join(f"{text}\n" for text in inputs)))
        monkeypatch.setattr(cli.sys.stdout, "reconfigure", lambda **kwargs: None, raising=False)
        monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: seen, raising=False)
        code = cli.main(list(args))
        return code, capsys.readouterr().out
    return run


def test_the_screen_is_started_from_the_command_line(room, start):
    code, shown = start(f"/approve {room.key(FORM)}", "4827", "exit")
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
    for place in ({"terminal": Pipe}, {"seen": False}):  # 入力が端末でないとき。文面が画面に出ないとき
        code, shown = start(f"/approve {room.key(FORM)}", "4827", **place)
        assert code == 1 and "[エラー] 確認専用の起動は、端末から直接使ってください" in shown and tree(room.folder) == before
    assert start(args=("review", "--apply"))[0] == 2 and "使い方" in start(args=("review", "--apply"))[1]
    for name in ("ACM_DECISIONS_FILE", "ACM_CANDIDATES_DIR"):
        with monkeypatch.context() as without:
            without.delenv(name)
            code, shown = start("exit")
        assert code == 1 and f"{name} で指定してください" in shown and tree(room.folder) == before


def test_the_screen_does_not_start_beside_a_chat(room, start):
    from ai_context_memory.locking import WriterLock

    with WriterLock([room.decisions]):
        code, shown = start(f"/approve {room.key(FORM)}", "4827")
    assert code == 1 and "起動しません" in shown and room.verdicts() == {}


def test_the_plain_chat_does_not_approve_candidates(room):
    session = room.session()
    with pytest.raises(DecisionError, match="確認専用の起動"):
        session.start_review(ap.Request(ap.APPROVE, (room.key(FORM),)))
    assert session.prepared_decision is None and room.verdicts() == {}


# --- 開発AI への受け渡し ---


def test_only_what_was_approved_is_handed_to_the_development_ai(room):
    room.type(f"/approve {room.key(FORM)}", OK, f"/approve {room.key(NINETY)} replace d001", OK, f"/disapprove {room.key(TASK)}", OK, "/purpose 過去の判断を忘れないこと", OK)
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
    shown = room.type(f"/approve {sound} {room.key(FORM)}", f"/approve {sound}", OK, "/review", "/list 済")
    assert "「宛先違い」とされているため、まとめては承認できません" in shown and "[注意] この発言は「宛先違い」とされています" in shown
    assert room.verdicts() == {"通知の音は、鳴らさない。": cand.APPROVED} and room.must() == {AIM: ["purpose"], NINETY: ["registered"]}
    assert room.state()["decisions"]["d003"]["candidate"]["misdirected"]["quote"] == "宛先違いでした"  # 宛先違いとされたまま承認したことも残る
    assert "[確認] 承認した候補のうち、元の発言が「宛先違い」とされているもの 1 件（/list 済）" in shown and "承認済み（d003 として登録）" in shown
    assert "[確認] この発言は「宛先違い」とされています" in room.cli("list")[1] and room.json("list")["counts"]["approved_misdirected"] == 1


@pytest.mark.parametrize("event", ["change", "withdraw", "decline", "decide", "affirm"])
def test_the_screen_opens_when_an_approved_message_is_later_called_misdirected(room, event):
    """承認した発言が、読み直しで文も変わり、「宛先違い」ともされたとき。登録した判断に触れているのは、それを受けた後の発言だけになる。"""
    said, later, wrong = "印の形は丸にします", "印の形について、もう1つあります", "さきほどの、印の形の発言は、別の件への宛先違いでした"

    def reads(shape):
        return {**READS, said: [{"statement": shape}], later: [{"event": event, "statement": "印の形の、その後。", "follows": [said]}]}
    talk = Talk(S2, "2026-12-19T00:00")
    for line in (said, later, wrong):
        talk.turn(line)
    room.load(talk).run(Reader(reads("印は丸。")))
    room.approve("印は丸。")
    room.configure(model="model-second")
    assert room.run(Reader(reads("印は丸と四角。"), misdirected=[(said, "宛先違いでした")]), "--redo")[0] == 0
    before, shown = room.log(), room.type("/review all", "exit")
    if event in cand.ENDING:
        assert room.must()["印の形の、その後。"] == ["registered"] and shown.count("  登録済みの判断 d003（有効）：「印は丸。」\n") == 2  # 始めたときと、/review all
    else:
        assert "印の形の、その後。" not in room.must() and "\nd003（有効）「印は丸。」\n" in shown.split("## 登録済みの判断に関係する決定 1 件")[1]
    assert room.cli("review")[0] == 0 and room.log() == before


def test_the_screen_goes_on_when_only_a_misdirected_message_is_left(room):
    """画面での取り消しと却下で、判断に触れているのが「宛先違い」とされた発言だけになったとき。書いた直後の案内も、次の起動も、止まらない。"""
    room.decide("印の数は3つにする。", number=3)
    talk_more(room, {"印の数の決まりは、もう使いません": [{"event": "withdraw", "statement": "印の数を決めない。"}]})
    done = room.approve("印の数を決めない。", "end", "d003")
    talk = Talk(S3, "2026-12-20T00:00")
    talk.turn("印の数は5つに変えます")
    talk.turn("さきほどの、印の数の発言は、別の件への宛先違いでした")
    room.load(talk).run(Reader({"印の数は5つに変えます": [{"event": "change", "statement": "印の数は5つ。", "follows": ["d003"]}]}, misdirected=[("印の数は5つに変えます", "宛先違いでした")]))
    shown = room.type(f"/revert {re.search(r'/revert (dc[0-9]+)', done)[1]}", OK, "/reject dp001", OK)
    assert room.status()["d003"] == "active" and room.verdicts() == {} and room.must()["印の数は5つ。"] == ["misdirected", "registered"]
    assert shown.count("必ず見るものは、残り 3 発言です（/review）") == 2 and "  登録済みの判断 d003（有効）：「印の数は3つにする。」\n" in room.type("exit")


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
    shown = room.type(f"/edit {ninety} 理由 記事にも使うため", f"/approve {ninety} replace d001", OK, f"/approve {form} end d002", OK)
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
    room.type(f"/disapprove {' '.join(map(room.key, ('保存期間を長めにする。', STOP, FORM)))}", OK)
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
    assert "以上の 2 件を登録しますか？ 実行するなら、確認コード" in shown
    room.read_again({**READS, **reads})
    assert room.verdicts() == {"色は赤。": cand.APPROVED}


@pytest.mark.parametrize("joined", ["音も光も使わない。", "音は使わない。"])
def test_two_readings_joined_into_one_are_shown_again(room, joined):
    reads = {"通知は音も光も使いません": [{"statement": "音は使わない。"}, {"statement": "光は使わない。"}]}
    talk_more(room, reads)
    room.approve("音は使わない。")
    room.read_again({**READS, "通知は音も光も使いません": [{"statement": joined}]})
    assert room.verdicts() == {} and "[確認] 前に、同じ所の候補から承認した、登録済みの判断 d003" in room.type(f"/show {room.key(joined)}")


def test_what_was_said_before_does_not_bring_a_disapproved_candidate_back(room):
    room.type(f"/disapprove {room.key(FORM)}", OK)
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
