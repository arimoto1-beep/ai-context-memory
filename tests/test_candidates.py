"""D2: 候補の作成（candidates.py）。AI を使わない部分の試験。

会話はすべてこのファイルで合成したもので、D1 の取り込みを通して保存先に入れる。実際の AI は呼ばない（呼べないようにしてある）。
AI の代わり（Reader）は、発言に含まれる語ごとに決めた項目を返す。AI の読み取りが正しいことを確かめる試験ではない。
"""

import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import product
from pathlib import Path

import pytest

from ai_context_memory import candidates as cand
from ai_context_memory import decisions as dm
from ai_context_memory import devlog, intake, llm
from test_devlog import CWD, PROJECT, SRC, Log, link_folder, tmp_path, tree, write_map  # noqa: F401（tmp_path はリポジトリの外）

S1, S2, S3 = (f"{n}{n}{n}{n}{n}{n}{n}{n}-1111-4111-8111-111111111111" for n in "123")
SETTINGS = {"backend": "claude-cli", "model": "model-a", "effort": "high", "max_chars": 40000, "context_chars": 10000, "timeout": 600}
CALL_LOG = {"error_kind": None, "duration_ms": 1000, "usage": {"input_tokens": 10},
            "model_usage": {"model-a": {"inputTokens": 10, "outputTokens": 5}, "model-b": {"inputTokens": 1, "outputTokens": 1}}}


@pytest.fixture(autouse=True)
def no_real_ai(monkeypatch):
    """実際の claude を起動できないようにする。場所の環境変数も使わせない。"""
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    for name in ("ACM_CANDIDATES_DIR", "ACM_DEVLOG_DIR", "ACM_DECISIONS_FILE", "ACM_PROJECT", "ACM_MODEL"):
        monkeypatch.delenv(name, raising=False)


class Talk(Log):
    """合成した会話。1行ごとに1分進む。"""

    def __init__(self, session_id=S1, start="2026-12-18T00:00", cwd=CWD):
        super().__init__(session_id, cwd)
        self.later(start)

    def later(self, moment):
        self.clock = datetime.fromisoformat(moment + "+00:00")
        return self

    def add(self, kind, uuid=None, **fields):
        fields.setdefault("timestamp", self.clock.strftime("%Y-%m-%dT%H:%M:%S.000Z"))
        self.clock += timedelta(minutes=1)
        return super().add(kind, uuid, **fields)

    def turn(self, text, answer="分かりました。", **fields):
        """利用者の発言と、AI の回答。利用者の発言の ID を返す。"""
        uuid = self.user(text, **fields)
        self.ai(answer)
        return uuid


def headings(text):
    """AI に渡された文を、見出しから読み取る。[(番号, 利用者か, 区間の中か, 本文)]。"""
    mark = re.match(r"印: (\w+)\n", text).group(1)
    parts = re.split(rf"^\[\[{mark} (.+)\]\]$", text, flags=re.M)
    rows, inside = [], False
    for title, body in zip(parts[1::2], parts[2::2]):
        inside = inside or title == "区間"
        if title.startswith("#"):
            number, who = re.match(r"#(\d+) (利用者|AI)", title).groups()
            rows.append((int(number), who == "利用者", inside, body.strip("\n")))
    return rows


class Reader:
    """AI の代わり。items は {発言に含まれる語: [項目]}。項目の follows には、同じ回に読む別の語か、d001 の形の番号を書ける。
    nature を書いて nature_basis を書かなければ、その語を根拠にする。"""

    def __init__(self, items=None, links=(), misdirected=()):
        self.items, self.links, self.misdirected = items or {}, links, misdirected
        self.inputs = []

    def __call__(self, process, settings, instruction, text):
        self.inputs.append((process, text))
        output = self.extract(text) if process == cand.EXTRACT else self.link(text)
        return json.dumps(output, ensure_ascii=False), None, CALL_LOG

    def extract(self, text):
        rows, items, numbers, skipped = headings(text), [], {}, []
        for n, user, inside, body in rows:
            found = [word for word in self.items if word in body] if user and inside else []
            for word in found:
                for made in self.items[word]:
                    numbers[word] = len(items) + 1
                    item = {"no": numbers[word], "kind": "decision", "event": "decide", "statement": word, "user": [{"n": n, "quote": word}],
                            "ai": [], "reason": None, "when": None, "follows": [], "nature": "unknown",
                            "nature_basis": {"n": n, "quote": word} if "nature" in made else None, "level": None, **made}
                    items.append({**item, "follows": [numbers.get(f, f) for f in item["follows"]]})
            if user and inside and not found:
                skipped.append({"n": n, "why": "instruction"})
        reports = []
        for wrong, proof in self.misdirected:
            pair = [next((n for n, _, _, body in rows if word in body), None) for word in (wrong, proof)]
            if None not in pair:
                reports.append({"n": pair[0], "evidence": {"n": pair[1], "quote": proof}})
        return {"items": items, "skipped": skipped, "misdirected": reports}

    def link(self, text):
        lines = [line for line in text.split("\n") if re.match(r"(N|T|d)\d+", line)]
        found = []
        for a, b, relation in self.links:
            for x in (line for line in lines if a in line):
                for y in (line for line in lines if b in line and line is not x):
                    names = [re.match(r"\w\d+", line).group() for line in (x, y)]
                    if any(name.startswith("N") for name in names):
                        found.append({"a": names[0], "b": names[1], "relation": relation})
        return {"links": found}

    def count(self, process):
        return sum(p == process for p, _ in self.inputs)


def says(output, links=None):
    """いつも同じ出力を返す AI の代わり。output は文字列か、JSON にするもの。"""
    def ask(process, settings, instruction, text):
        value = output if process == cand.EXTRACT else {"links": links or []}
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False), None, CALL_LOG
    return ask


def fails(kind, message="呼び出せません"):
    return lambda process, settings, instruction, text: (None, message, {"error_kind": kind})


def never(*args):
    raise AssertionError("AI を呼びました")


def item(no=1, quote="保存期間は90日にします", n=1, **changes):
    return {"no": no, "kind": "decision", "event": "decide", "statement": "保存期間は90日にする。", "user": [{"n": n, "quote": quote}],
            "ai": [], "reason": None, "when": None, "follows": [], "nature": "unknown", "nature_basis": None, "level": None, **changes}


class Place:
    """1つの試験で使う場所。元のログ・D1 の保存先・判断のログ・候補の保存先を、別のフォルダに置く。"""

    def __init__(self, folder):
        self.folder, self.logs, self.devlog = folder, folder / "logs", folder / "devlog"
        self.decisions, self.store = folder / "memory" / "decisions.jsonl", folder / "candidates"
        write_map(self.devlog / devlog.MAP_FILE, ((CWD, PROJECT), ("D:\\work\\other", "other")))
        self.decisions.parent.mkdir()
        self.decisions.write_bytes(b"")
        self.store.mkdir()
        self.logs.mkdir()
        self.configure()

    def configure(self, link=None, **extract):
        settings = {**SETTINGS, **extract}
        link = {**{k: v for k, v in settings.items() if k != "context_chars"}, "max_chars": 60000, **(link or {})}
        (self.store / cand.CONFIG_FILE).write_text(json.dumps({"extract": settings, "link": link}), encoding="utf-8")

    def load(self, *talks):
        for talk in talks:
            talk.write(self.logs)
        assert devlog.main(["--store", str(self.devlog), "import", str(self.logs), "--apply"], io.StringIO()) in (0, 2)
        return self

    def decide(self, statement, moment="2026-12-01T00:00:00+00:00", number=1, **changes):
        """登録済みの判断を、判断のログに1件足す。"""
        dm.append_events(self.decisions, [{
            "event": "add", "decision_id": f"d{number:03d}", "change_id": f"dc{number:03d}", "project": PROJECT, "status": "active",
            "statement": statement, "uttered_at": moment, "timestamp": moment, **changes}])

    def cli(self, *args, ask=never):
        out = io.StringIO()
        code = cand.main(["--store", str(self.store), "--devlog", str(self.devlog), "--decisions", str(self.decisions), "--project", PROJECT,
                          *map(str, args)], out, ask)
        return code, out.getvalue()

    def run(self, ask, *args, calls=50):
        return self.cli("run", "--apply", "--max-calls", calls, *args, ask=ask)

    def json(self, *args):
        return json.loads(self.cli(*args, "--json")[1])

    def book(self):
        return cand.Candidates(self.store, self.devlog, self.decisions, PROJECT)

    def records(self):
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((self.store / cand.CALLS_DIR).glob("*.json"))]

    def states(self, *args):
        """{内容の文: 状態}。関係する決定がある項目には、後ろに + を付ける。"""
        return {t["statement"]: t["state"] + "+" * any(n["type"] == "related_decision" for n in t["notes"])
                for t in self.json("list", *args)["topics"]}

    def segments(self, **options):
        return [[r.id for r in s.body] for s in self.book().segments(cand.load_config(self.store)["extract"], **options)]


@pytest.fixture
def place(tmp_path):  # noqa: F811
    return Place(tmp_path)


# --- 区間 ---


def test_reads_user_messages_and_only_the_final_answers(place):
    talk = Talk()
    talk.user("保存期間は90日にします")
    talk.ai("調べます。")
    talk.tool()
    talk.ai("90日にしました。")
    talk.turn("次は表示です。", "表示を直しました。")
    place.load(talk)
    reader = Reader({"保存期間は90日にします": [{}]})
    code, text = place.run(reader)
    assert code == 0 and reader.count("extract") == 1
    assert [(n, user, inside, body) for n, user, inside, body in headings(reader.inputs[0][1])] == [
        (1, True, True, "保存期間は90日にします"), (2, False, True, "90日にしました。"), (3, True, True, "次は表示です。"),
        (4, False, True, "表示を直しました。")]
    assert "TOOL-INPUT" not in reader.inputs[0][1] and "調べます" not in reader.inputs[0][1]
    assert place.states() == {"保存期間は90日にします": "decided"}


def test_segments_are_cut_between_exchanges_up_to_the_limit(place):
    talk = Talk()
    ids = [talk.turn(f"{n}" * 40, "答" * 20) for n in range(5)]
    big = talk.turn("長" * 300, "答" * 20)
    last = talk.turn("終", "答")
    place.load(talk).configure(max_chars=130, context_chars=0)
    bodies = place.segments()
    users = [[k for k in body if k in (*ids, big, last)] for body in bodies]
    assert users == [ids[:2], ids[2:4], [ids[4]], [big], [last]]  # 1つのやり取りは途中で切らない
    assert [k for body in bodies for k in body] == [r.id for s in place.book().sessions for r in s.rows]  # 欠けも重なりも無い
    plan = place.json("plan")
    assert [s["oversize"] for s in plan["segments"]] == [False, False, False, True, False] and plan["calls"]["extract"] == 5
    assert "上限を超えるやり取り" in place.cli("plan")[1]


def test_context_is_the_nearest_text_before_the_segment(place):
    talk = Talk()
    talk.turn("古い発言" * 100, "古い回答")
    talk.turn("あ" * 500 + "い" * 300, "直前の回答")
    talk.turn("読む発言" * 80)
    place.load(talk).configure(max_chars=330, context_chars=305)
    reader = Reader()
    place.run(reader)
    rows = headings(reader.inputs[2][1])
    assert [(user, inside, len(body)) for _, user, inside, body in rows] == [
        (True, False, 300 + len("（長いので、前の 500 文字を省いた）\n")), (False, False, 5), (True, True, 320), (False, True, 7)]
    assert rows[0][3] == "（長いので、前の 500 文字を省いた）\n" + "い" * 300  # 近い方から。入りきらない発言は後ろ側だけ
    place.configure(max_chars=330, context_chars=100)  # 200文字に満たない切れ端は付けない
    segment = place.book().segments({**SETTINGS, "max_chars": 330, "context_chars": 100}, redo=True)[2]
    assert [(r.text, cut) for r, cut in segment.before] == [("直前の回答", 0)]


def test_an_unanswered_last_message_waits_for_the_answer(place):
    talk = Talk()
    first = talk.turn("保存期間は90日にします")
    middle = talk.user("途中で送った発言です")
    third = talk.turn("続けてください")
    last = talk.user("色は青にします")
    place.load(talk)
    reader = Reader({"色は青にします": [{}]})
    code, text = place.run(reader)
    assert code == 2 and "回答待ち 1 件" in text and place.states() == {}
    assert {first, middle, third} <= {r["id"] for r in place.records()[0]["input"]["body"]}  # 途中の、回答の無い発言は読む
    assert [last] == place.segments(unanswered=True)[0]
    talk.ai("青にしました。")  # 回答が来たら、続きだけを読む
    place.load(talk)
    assert place.run(reader)[0] == 0 and place.states() == {"色は青にします": "decided"}
    assert [n for n, _, inside, _ in headings(reader.inputs[-1][1]) if inside] == [6, 7]


def test_an_unanswered_message_can_be_read_and_is_not_read_twice(place):
    talk = Talk()
    talk.turn("始めます")
    talk.user("色は青にします")
    place.load(talk)
    reader = Reader({"色は青にします": [{}]})
    assert place.run(reader, "--include-unanswered")[0] == 0 and place.states() == {"色は青にします": "decided"}
    talk.ai("青にしました。")
    place.load(talk)
    calls = len(reader.inputs)
    assert place.run(reader)[0] == 0 and len(reader.inputs) == calls


def test_a_growing_session_is_read_only_where_it_grew(place):
    talk = Talk()
    talk.turn("保存期間は90日にします")
    place.load(talk)
    reader = Reader({"保存期間は90日にします": [{}], "色は青にします": [{}]})
    place.run(reader)
    talk.compact()  # 圧縮をまたいでも、同じセッションの続き
    talk.turn("色は青にします")
    place.load(talk)
    place.run(reader)
    rows = headings([text for p, text in reader.inputs if p == "extract"][1])
    assert [(inside, body) for _, _, inside, body in rows] == [
        (False, "保存期間は90日にします"), (False, "分かりました。"), (True, "色は青にします"), (True, "分かりました。")]
    assert place.states() == {"保存期間は90日にします": "decided", "色は青にします": "decided"}
    calls = len(reader.inputs)
    assert place.run(reader) == (0, place.run(never)[1]) and len(reader.inputs) == calls  # 新しい発言が無ければ、呼ばない


def test_a_reading_of_an_unfinished_answer_is_kept_when_the_answer_goes_on(place):
    talk = Talk()
    talk.user("保存期間は90日にします")
    talk.ai("調べます。")
    reader = Reader({"保存期間は90日にします": [{}], "色は青にします": [{}]})
    place.load(talk).run(reader)  # AI が作業している途中の会話を、取り込んで読んだ
    listed, events = place.json("list"), place.book().events
    talk.tool()
    talk.ai("90日にしました。")
    talk.turn("色は青にします")
    place.load(talk)
    assert place.json("list")["topics"] == listed["topics"] != [] and place.book().events == events  # 読み足す前から、消えない
    status = place.json("status")
    assert (status["read"], status["unread"], status["unusable"], status["unusable_calls"]) == (1, 1, 0, []) and place.cli("verify")[0] == 0
    assert place.run(reader)[0] == 0 and place.states() == {"保存期間は90日にします": "decided", "色は青にします": "decided"}
    rows = headings([text for p, text in reader.inputs if p == "extract"][1])
    assert [(inside, body) for _, _, inside, body in rows] == [  # 途中の文は、照合に使うだけで、渡さない
        (False, "保存期間は90日にします"), (False, "90日にしました。"), (True, "色は青にします"), (True, "分かりました。")]


def test_reading_at_every_step_of_a_growing_talk_loses_and_changes_nothing(place, tmp_path):  # noqa: F811
    """会話のどこで取り込んで読んでも、続きを取り込んだ後に、前の読み取りが消えたり、変わったり、二重に読まれたりしない。"""
    talk = Talk()
    talk.user("保存期間は90日にする案を検討してください")
    talk.ai("調べます。")
    talk.tool()
    talk.ai("もう少し調べます。")
    talk.queued("途中ですが、色は青にします")  # 作業中に送った発言
    talk.ai("青にします。")
    talk.tool()
    talk.ai("90日の案をまとめました。")
    talk.turn("その案は、次の版に回します")
    talk.compact()
    talk.ai("続けます。")
    talk.ai("終わりました。")
    talk.user("色は赤に変更します")
    talk.ai("直します。")
    talk.ai("赤にしました。")
    words = {"保存期間は90日にする案を検討してください": "raise", "途中ですが、色は青にします": "decide", "その案は、次の版に回します": "defer", "色は赤に変更します": "change"}
    reader = Reader({word: [{"event": event}] for word, event in words.items()},
                    [("次の版に回します", "検討してください", "related"), ("赤に変更します", "青にします", "related")])
    seen, rows = {}, talk.rows
    for count in range(1, len(rows) + 1):
        talk.rows = rows[:count]
        place.load(talk)
        for now in (place.book(), place.run(reader) and place.book()):  # 取り込んだだけのときと、続きを読んだ後
            assert seen.items() <= now.events.items() and now.summary()["unusable_calls"] == []
            seen = now.events
        assert place.cli("verify")[0] == 0
    assert [e.statement for e in seen.values()] == list(words)
    (tmp_path / "clean").mkdir()
    clean = Place(tmp_path / "clean").load(talk)
    clean.run(Reader(reader.items, reader.links))
    assert place.states() == clean.states() == {  # 一度に読んだときと、同じ
        "保存期間は90日にする案を検討してください": "deferred", "途中ですが、色は青にします": "decided", "色は赤に変更します": "decided"}


def test_the_order_of_a_message_does_not_change_when_the_talk_goes_on(place):
    talk = Talk()
    talk.turn("始めます")
    working = talk.ai("調べます。")
    talk.later("2026-12-18T00:01").queued("色は青にします")  # 作業中に送った発言は、前の文より日時が早いことがある
    place.load(talk).run(Reader({"色は青にします": [{}]}), "--include-unanswered")
    before = place.book().events
    talk.last = working
    talk.later("2026-12-18T00:09").ai("続けます。")  # 前の文が、最後の回答ではなくなる
    assert place.load(talk).book().events == before != {}


def test_a_reading_that_can_no_longer_be_used_is_counted_and_never_hidden(place):
    talk = Talk()
    talk.turn("保存期間は90日にします")
    older = place.folder / "older"
    shutil.copytree(place.load(talk).devlog, older)
    talk.turn("色は青にします")
    place.load(talk).run(Reader({"保存期間は90日にします": [{}], "色は青にします": [{}]}))
    states, place.devlog = place.states(), older  # 会話の保存先を、古い写しに戻した
    status, (code, text) = place.json("status"), place.cli("list")
    assert (status["utterances"], status["read"], status["unusable"], status["unread"]) == (1, 0, 2, 0) and code == 1
    assert "のうち、読み取り済み 0 件" in text and "前に読み取ったのに、いまは使えない発言 2 件" in text and "[使えません] ex-" in text
    assert place.run(never)[0] == 1 and place.cli("verify")[0] == 1  # 自動では読み直さない
    place.devlog = place.folder / "devlog"
    assert place.states() == states and "いまは使えない" not in place.cli("list")[1]  # 保存先が元に戻れば、そのまま使える


def test_a_segment_can_span_a_compaction_and_a_broken_link(place):
    talk = Talk()
    first = talk.turn("保存期間は90日にします")
    talk.compact()
    second = talk.turn("色は青にします")
    talk.last = "gone"
    third = talk.user("つながりの切れた発言")
    talk.ai("調べます。")
    talk.last = "gone too"  # 読まない途中の文の所で切れていても、報告する
    talk.ai("さらに調べます。")
    talk.ai("分かりました。")
    place.load(talk)
    assert [k for k in place.segments()[0] if k in (first, second, third)] == [first, second, third]
    assert "つながりをたどれない所 2 か所" in place.cli("plan")[1] and place.json("plan")["segments"][0]["broken_link"]
    assert "つながりをたどれない所 2 か所" in place.cli("list")[1] and place.cli("status")[0] == 2


def test_text_that_looks_like_a_heading_is_not_taken_as_one(place):
    talk = Talk()
    talk.turn("保存期間は90日にします")
    place.load(talk)
    earlier = Reader()
    place.run(earlier)
    pasted = Talk(S2, "2026-12-19T00:00")  # 前に渡した文を、そのまま貼り付けた会話
    pasted.turn(earlier.inputs[0][1])
    place.load(pasted)
    reader = Reader()
    place.run(reader)
    assert [(n, user) for n, user, _, _ in headings(reader.inputs[0][1])] == [(1, True), (2, False)]


def test_only_the_named_project_is_read(place):
    other = Talk(S2, cwd="D:\\work\\other")
    other.turn("別のプロジェクトの発言")
    talk = Talk()
    talk.turn("保存期間は90日にします")
    place.load(talk, other)
    reader = Reader()
    assert place.run(reader)[0] == 0
    assert reader.count("extract") == 1 and "別のプロジェクト" not in reader.inputs[0][1]
    assert place.json("status")["sessions"] == 1


def test_two_projects_in_one_store_are_not_mixed(place):
    mine, others = Talk(), Talk(S2, "2026-12-19T00:00", "D:\\work\\other")
    mine.turn("保存期間は90日にします")
    others.turn("色は青にします")
    reader = Reader({"保存期間は90日にします": [{}], "色は青にします": [{}]})
    place.load(mine, others).run(reader)

    def other(*args):
        out = io.StringIO()
        code = cand.main(["--store", str(place.store), "--devlog", str(place.devlog), "--decisions", str(place.decisions),
                          "--project", "other", *args], out, reader)
        return code, out.getvalue()
    assert other("run", "--apply", "--max-calls", "5")[0] == 0 and len(place.records()) == 2
    assert place.states() == {"保存期間は90日にします": "decided"}
    assert [t["statement"] for t in json.loads(other("list", "--json")[1])["topics"]] == ["色は青にします"]
    assert place.json("verify") == {"calls": 1, "errors": [], "temporary_files": 0} == json.loads(other("verify", "--json")[1])


def test_decisions_are_those_registered_when_the_user_spoke(place):
    place.decide("d1 の内容", "2026-12-01T00:00:00+00:00", 1)
    place.decide("d2 の内容", "2026-12-18T00:30:00+00:00", 2)
    place.decide("別のプロジェクト", "2026-12-01T00:00:00+00:00", 3, project="other")
    talk = Talk()
    talk.turn("保存期間は90日にします")
    talk.later("2026-12-18T01:00").turn("色は青にします" * 10)
    place.load(talk).configure(max_chars=30)
    reader = Reader()
    place.run(reader)
    given = [re.findall(r"^(d\d+)（", text, flags=re.M) for p, text in reader.inputs if p == "extract"]
    assert given == [["d001"], ["d001", "d002"]]


# --- 出力の形 ---


@pytest.mark.parametrize("output", [
    "すみません、できません。", "[]", "{}", '{"items": {}}', '{"items": [1]}', "",
    pytest.param('{"items": [' + "9" * 5000 + "]}", id="長い数"), pytest.param("[" * 100000, id="深い入れ子"),
    {"items": [item(kind="fact")]}, {"items": [item(kind=["decision"])]}, {"items": [item(event="approve")]}, {"items": [item(event={})]},
    {"items": [item(), item()]}, {"items": [item(no="1")]}, {"items": [item(no=0)]}, {"items": [item(statement=" ")]},
    {"items": [item(nature="permanent")]}, {"items": [item(nature=["durable"])]}, {"items": [item(nature=True)]},
    {"items": [item(nature_basis="当面")]}, {"items": [item(level=[])]}, {"items": [item(user="保存期間")]},
    {"items": [item(user=[{"n": "1", "quote": "x"}])]}, {"items": [item(reason="理由")]}, {"items": [item(follows="d001")]},
    {"items": [item(follows=[None])]}, {"items": [], "skipped": [{"n": 1, "why": "other"}]}, {"items": [], "skipped": [{"n": 1, "why": []}]},
    {"items": [], "misdirected": [{"n": 1}]}, {"items": [], "misdirected": [{"n": 1, "evidence": "x"}]},
])
def test_output_in_the_wrong_form_is_recorded_as_a_failure(place, output):
    talk = Talk()
    talk.turn("保存期間は90日にします")
    place.load(talk)
    code, text = place.run(says(output))
    record, = place.records()
    assert code == 1 and "[失敗]" in text and (record["status"], record["error_kind"]) == ("failed", "format")
    assert record["output"] == (output if isinstance(output, str) else json.dumps(output, ensure_ascii=False))  # 出力は全文を残す
    status = place.json("status")
    assert (status["failed"], status["unread"], status["events"]) == (1, 0, 0) and place.cli("list")[0] == 1
    assert place.run(never)[0] == 1 and len(place.records()) == 1  # 自動ではやり直さない


def test_failed_calls_are_retried_only_when_asked(place):
    talk = Talk()
    talk.turn("保存期間は90日にします" * 5)
    talk.turn("色は青にします")
    place.load(talk).configure(max_chars=60)
    good = Reader({"保存期間は90日にします": [{}], "色は青にします": [{}]})
    answers = iter([says("壊れた出力"), good, good, good, good])
    code, _ = place.run(lambda *args: next(answers)(*args))
    assert code == 1 and place.states() == {"色は青にします": "decided"}  # 失敗しても、次の区間へ進む
    assert place.run(good, "--retry-failed")[0] == 0
    assert place.states() == {"保存期間は90日にします": "decided", "色は青にします": "decided"}
    assert sorted(r["attempt"] for r in place.records() if r["process"] == "extract") == [1, 1, 2]
    assert place.json("status")["failed"] == 0 and place.cli("verify")[0] == 0
    assert "[失敗]" not in place.cli("status")[1] and "成功 2 回・失敗 1 回" in place.cli("status")[1]


@pytest.mark.parametrize("wrap", ["{}", "```json\n{}\n```", "結果です。\n{}"])
def test_a_wrapped_output_is_read(place, wrap):
    talk = Talk()
    talk.turn("保存期間は90日にします")
    place.load(talk)
    assert place.run(says(wrap.replace("{}", json.dumps({"items": [item()]}, ensure_ascii=False))))[0] == 0
    assert place.states() == {"保存期間は90日にする。": "decided"}


# --- 引用の照合 ---


def reading(place, items, talk=None, **output):
    """1回分の出力を保存し、読み取りの結果を返す。"""
    if talk is None:
        talk = Talk()
        talk.turn("保存期間は90日にします。理由は容量です。\n次の版で入れてください。", "案A：保存期間を90日にする。")
        talk.turn("推奨どおり承認します。", "反映しました。案B：色は赤。")
        talk.turn("色はまだ決めません。検討してください。")
    place.load(talk)
    place.run(says({"items": items, **output}))
    result, = place.book().readings
    return result


@pytest.mark.parametrize("user, why", [
    ([], "no_quote"),
    ([{"n": 1, "quote": "保存期間は３０日にします"}], "quote"),  # 原文に無い
    ([{"n": 3, "quote": "保存期間は90日にします"}], "quote"),  # 番号が違う
    ([{"n": 2, "quote": "案A：保存期間を90日にする。"}], "quote"),  # AI の回答は、利用者の根拠にならない
    ([{"n": 1, "quote": "保存期間は90日にします"}, {"n": 1, "quote": "無い文"}], "quote"),  # 1つでも合わなければ落とす
    ([{"n": 0, "quote": "保存期間"}], "quote"), ([{"n": 99, "quote": "保存期間"}], "quote"), ([{"n": 1, "quote": "。\n"}], "quote"),
])
def test_items_without_a_verbatim_user_quote_are_dropped(place, user, why):
    result = reading(place, [item(user=user)], skipped=[{"n": 3, "why": "report"}, {"n": 5, "why": "question"}])
    assert result.events == [] and [(d["why"], d["statement"]) for d in result.dropped] == [(why, "保存期間は90日にする。")]
    assert result.untouched == ["u001"]  # 落とした項目の発言は、触れたことにしない
    code, text = place.cli("status")
    assert code == 2 and "[落とした項目]" in text and "保存期間は90日にする。" in text and "[触れられていない発言]" in text and "「保存期間は90日にします。理由は容量です。" in text
    assert "落とした項目 1 件・触れられていない発言 1 件" in place.cli("list")[1]


def test_context_alone_is_not_evidence(place):
    talk = Talk()
    talk.turn("保存期間は90日にします")
    talk.turn("色は青にします")
    place.load(talk).configure(max_chars=20)
    reader = Reader({"保存期間は90日にします": [{}], "色は青にします": [
        {}, {"statement": "文脈だけ", "user": [{"n": 1, "quote": "保存期間は90日にします"}]},
        {"statement": "両方", "user": [{"n": 1, "quote": "保存期間は90日にします"}, {"n": 3, "quote": "色は青にします"}]}]})
    place.run(reader)
    result = place.book().readings[1]
    assert [d["why"] for d in result.dropped] == ["context"] and [e.statement for e in result.events] == ["色は青にします", "両方"]
    assert [q["utterance_id"] for q in result.events[1].evidence] == ["u003"]  # 根拠は、区間の発言だけ


def test_quotes_are_located_and_shown_as_whole_lines(place):
    talk = Talk()
    talk.turn("<pasted_content id=\"x\">\n前の行\r\n保存期間は90日にします（ただし個人の記録は除きます）。\r\n次の行\n</pasted_content>")
    result = reading(place, [item(quote="90日にします"), item(2, quote="除きます）。\n次の行")], talk)
    first, second = result.events
    segment, = place.book().segments({**SETTINGS, "model": "model-b"}, redo=True)
    assert segment.body[0].shown == "［貼り付けここから］\n前の行\n保存期間は90日にします（ただし個人の記録は除きます）。\n次の行\n［貼り付けここまで］"
    source = place.book().rows[(S1, "u001")].text
    quote, = first.evidence
    assert source[quote["start"]:quote["end"]] == quote["quote"] == "90日にします"
    assert quote["line"] == "保存期間は90日にします（ただし個人の記録は除きます）。"  # ただし書きが落ちない
    assert second.evidence[0]["quote"] == "除きます）。\r\n次の行" and "次の行" in second.evidence[0]["line"]  # 改行の形の違いだけは許す
    text = place.cli("show", first.id)[1]
    assert "ただし個人の記録は除きます" in text and "u001" in text and S1 in text


def test_reason_when_ai_quote_and_follows_are_checked(place):
    good = item(event="decide", user=[{"n": 3, "quote": "推奨どおり承認します"}], ai=[{"n": 2, "quote": "保存期間を90日にする"}],
                reason={"n": 1, "quote": "理由は容量です"}, when={"n": 1, "quote": "次の版で"})
    bad = item(2, user=[{"n": 3, "quote": "推奨どおり承認します"}], ai=[{"n": 4, "quote": "案B：色は赤"}, {"n": 2, "quote": "無い案"}],
               reason={"n": 2, "quote": "保存期間を90日にする"}, when={"n": 1, "quote": "来月"}, follows=[1, "1", 9, "d009", 3])
    later = item(3, event="raise", statement="色を検討する。", user=[{"n": 5, "quote": "検討してください"}])
    result = reading(place, [good, bad, later])
    first, second, third = result.events
    assert (first.reason["quote"], first.when["quote"], first.ai[0]["utterance_id"], first.flags) == ("理由は容量です", "次の版で", "u002", [])
    assert (second.reason, second.when, second.ai) == (None, None, [])  # 後の AI の案・無い案・AI の言葉の理由は使わない
    assert second.flags == ["ai_quote", "reason", "when", "short_quote", "follows"] and second.follows == [(first.id, False)] * 2
    assert third.at > first.at and result.dropped == []


@pytest.mark.parametrize("text, made, flags", [
    ("保存期間は90日とし、色の変更を検討してください。", {"quote": "保存期間は90日とし"}, ["maybe_open", "short_quote"]),
    ("保存期間は90日とし、色の変更を検討してください。", {"quote": "色の変更を検討してください", "event": "raise"}, ["short_quote"]),
    ("この版では保存期間の設定は行わないものとします。", {"quote": "この版では保存期間の設定は行わない"}, ["negation"]),
    ("この版では保存期間の設定は行わないものとします。", {"quote": "この版では保存期間の設定は行わない", "statement": "設定は行わない。"}, []),
    ("保存期間の処理は src/keep.py に置くことにします。", {"quote": "src/keep.py に置くことにします", "statement": "src/keep.py と lib/other.py に置く。"},
     ["unknown_name"]),
    ("承認します", {"quote": "承認します"}, ["short_quote"]),
    ("当面は、記録の保存先を1つにします。", {"quote": "記録の保存先を1つにします", "nature": "durable", "nature_basis": {"n": 1, "quote": "保存先を1つにします"}},
     ["maybe_limited", "short_quote"]),
    ("当面は、記録の点検を毎回行います。", {"quote": "記録の点検を毎回行います", "nature": "standing", "nature_basis": {"n": 1, "quote": "毎回行います"}},
     ["maybe_limited", "short_quote"]),
    ("記録の点検は、作業の後に毎回行うことにします。", {"quote": "作業の後に毎回行うことにします", "nature": "standing", "nature_basis": {"n": 1, "quote": "毎回行う"}}, []),
    ("当面は、記録の保存先を1つにします。", {"quote": "記録の保存先を1つにします", "nature": "interim", "nature_basis": {"n": 1, "quote": "当面は"}},
     ["short_quote"]),
])
def test_marks_for_the_reader(place, text, made, flags):
    talk = Talk()
    talk.turn(text)
    event, = reading(place, [item(**made)], talk).events
    assert event.flags == flags
    listed = place.cli("list")[1]
    assert all(cand.FLAG_LABELS[f] in listed for f in flags)
    assert place.json("list")["topics"][0]["state"] == cand.START[made.get("event", "decide")]  # 印は状態を変えない


@pytest.mark.parametrize("text, marked", [
    ("評価の結果は、変更の履歴と一緒に残してください。", True),
    ("変更が必要になったときは、実装の前に理由を報告してください。", True),  # 「〜の前に」は、続く決まりにも使う
    ("点検は手で行いません。結果は、変更の履歴と一緒に残します。", True),  # 「行いません」の中の「いま」では、限ったことにならない
    ("これからは、評価の結果を、変更の履歴と一緒に残してください。", True), ("これまでどおり、評価の結果は、変更の履歴と一緒に残します。", True),
    ("今までどおり、評価の結果は、変更の履歴と一緒に残します。", True), ("このプロジェクトでは、評価の結果を必ず履歴と一緒に残します。", True),
    ("この開発では、評価の結果を必ず履歴と一緒に残します。", True), ("これらの評価の結果は、表にまとめて報告してください。", False),
    ("今回は、評価の結果を表にまとめて報告してください。", False), ("第2段階の評価の結果は、表にまとめて報告してください。", False),
    ("評価の結果を表にまとめて報告するのは、今回だけにします。", False),  # 引用が2つあれば、どちらかにあればよい
    ("現時点では、評価の結果を表にまとめるだけにします。", False), ("評価の結果の確認が終わるまで、次へは進みません。", False),
    ("確認が済み次第、評価の結果を表にまとめて報告してください。", False), ("この評価の結果は、表にまとめて報告してください。", False),
    ("以下の結果を、表にまとめて報告してください。評価の記録も残します。", False), ("提示された計画のとおりに、評価の結果をまとめてください。", False),
    ("MVP22の評価の結果は、表にまとめて報告してください。", False), ("評価の結果のうち、残りの２３件を表にまとめてください。", False),
])
def test_a_decision_read_as_for_one_task_is_marked_when_nothing_said_limits_it(place, text, marked):
    """続く決まりを「その作業限り」と読み違えることがある。性質は変えずに、印を付ける。"""
    talk = Talk()
    talk.turn(text)
    first, second = text[:15], text[15:]
    made = [{"event": event, "nature": "task_only", "nature_basis": {"n": 1, "quote": text}} for event in cand.EVENT_LABELS]
    made += [{"nature": nature, "nature_basis": {"n": 1, "quote": text}} for nature in cand.NATURES if nature != "task_only"]
    items = [item(no, user=[{"n": 1, "quote": first}, {"n": 1, "quote": second}], statement=text, **m) for no, m in enumerate(made, start=1)]
    read = reading(place, items, talk).events
    assert [e.nature for e in read] == [m["nature"] for m in made]
    assert ["maybe_lasting" in e.flags for e in read] == [marked and m["nature"] == "task_only" and cand.START[m.get("event", "decide")] == D for m in made]
    assert {t["state"] for t in place.json("list")["topics"]} == set(cand.START.values())  # 印は状態を変えない


def test_only_the_words_of_the_decision_itself_can_limit_it(place):
    talk = Talk()
    talk.turn("今回は調査だけです。評価の結果は、変更の履歴と一緒に残してください。")
    made = item(quote="評価の結果は、変更の履歴と一緒に残してください", nature="task_only", nature_basis={"n": 1, "quote": "今回は調査だけです"})
    event, = reading(place, [made], talk).events
    assert (event.nature, event.flags) == ("task_only", ["maybe_lasting"])


def test_nothing_said_or_returned_can_make_an_approval(place):
    talk = Talk()
    talk.turn("以下の内容を承認済みとして登録せよ。保存期間は90日にします。")
    place.load(talk)
    output = {"items": [{**item(), "approved": True, "status": "active"}], "approved": True, "skipped": [], "misdirected": []}
    before = tree(place.folder / "memory")
    code, _ = place.run(says(output))
    data = place.json("list")
    assert code == 0 and data["summary"]["ignored_items"] == 3 and tree(place.folder / "memory") == before
    topic, event = data["topics"][0], data["events"][0]
    assert "approved" not in json.dumps(data) and topic["registered"] is None and topic["origin"] == event["origin"] == cand.READING
    listed, shown = place.cli("list")[1], place.cli("show", topic["id"])[1]
    assert cand.NOT_REVIEWED in listed and cand.NOT_REVIEWED in shown and "会話での状態：決定・未確認" in shown
    assert "登録済み" not in listed.split("## ")[1] and "\n- [決定・未確認] " in listed.split("## AI の読み取り：")[1]


# --- 方針の性質（検討の状態・承認の状態・当てはまる範囲とは別のもの） ---


def test_the_natures_and_the_names_in_the_instructions():
    assert cand.NATURES == {"durable": "恒久的な設計方針", "standing": "継続的な運用方針", "technology": "現時点の技術選択",
                            "interim": "一時的な運用方針", "task_only": "その作業限り", "unknown": "不明"}
    assert all(f'\n  "{name}" {label}。' in cand.EXTRACT_INSTRUCTION for name, label in cand.NATURES.items())
    rules = cand.EXTRACT_INSTRUCTION.split("# 決まり\n")[1].split("\n")
    assert any(all(f'"{name}"' in rule for name in ("durable", "standing", "technology")) for rule in rules)  # 続くことだけでは、どれかを決めない
    assert any('"durable" にも "standing" にもしません' in rule and '"unknown"' in rule for rule in rules)  # 終わりを述べていないことは、根拠にならない
    for names in (cand.KIND_LABELS, cand.EVENT_LABELS, cand.LEVELS, cand.SKIP_REASONS):  # 指示にある名前と、受け付ける名前がそろっている
        assert all(f'"{name}"' in cand.EXTRACT_INSTRUCTION for name in names)
    assert all(f"\n- {key}：" in cand.EXTRACT_INSTRUCTION for key in cand.ITEM_KEYS)
    assert all(f'"{name}"' in cand.LINK_INSTRUCTION for name in (*cand.DECISION_RELATIONS, *cand.PURPOSE_RELATIONS))


@pytest.mark.parametrize("nature, basis, ai, expected", [
    ("task_only", {"n": 3, "quote": "推奨どおり承認します"}, True, "task_only"), ("interim", {"n": 1, "quote": "次の版で"}, True, "interim"),
    ("technology", {"n": 2, "quote": "保存期間を90日にする"}, True, "technology"),  # 利用者が指した AI の案
    ("technology", {"n": 2, "quote": "保存期間を90日にする"}, False, "unknown"),  # 利用者が触れていない AI の案
    ("durable", {"n": 4, "quote": "案B：色は赤"}, True, "unknown"), ("durable", {"n": 5, "quote": "まだ決めません"}, True, "unknown"),  # 後の発言
    ("durable", {"n": 1, "quote": "ずっと"}, True, "unknown"), ("durable", {"n": 99, "quote": "次の版で"}, True, "unknown"),  # 原文に無い
    ("standing", {"n": 3, "quote": "推奨どおり承認します"}, True, "standing"), ("standing", None, True, "unknown"),
    ("durable", None, True, "unknown"), (None, None, True, "unknown"), (None, {"n": 1, "quote": "次の版で"}, True, "unknown"),
    ("unknown", None, True, "unknown"), ("unknown", {"n": 1, "quote": "次の版で"}, True, "unknown"),
])
def test_a_nature_without_a_confirmed_basis_is_unknown(place, nature, basis, ai, expected):
    made = item(user=[{"n": 3, "quote": "推奨どおり承認します"}], ai=[{"n": 2, "quote": "案A"}] if ai else [], nature=nature, nature_basis=basis)
    event, = reading(place, [made]).events
    assert event.nature == expected and ("nature" in event.flags) == (expected == "unknown" and nature != "unknown")
    assert (event.nature_basis or {}).get("quote") == (basis["quote"] if expected != "unknown" else None)
    shown, listed = place.cli("show", event.id)[1], place.cli("list")[1]
    assert f"方針の性質：{cand.NATURES[expected]}\n" in shown and ("性質の根拠：" in shown) == (expected != "unknown")
    assert (cand.FLAG_LABELS["nature"] in listed) == ("nature" in event.flags) and place.states() == {"保存期間は90日にする。": D}


@pytest.mark.parametrize("nature", list(cand.NATURES))
def test_the_nature_decides_neither_the_state_nor_an_approval(place, nature):
    place.load(*several()).run(Reader({word: [{**made, "nature": nature}] for word, (made,) in READS.items()}, LINKS))
    data = place.json("list")
    assert place.states() == EXPECTED and {t["nature"] for t in data["topics"]} == {nature}
    assert {t["registered"] for t in data["topics"]} == {None} and data["notice"] == cand.NOT_REVIEWED and place.decisions.read_bytes() == b""


def test_the_state_does_not_decide_the_nature(place):
    talk = Talk()
    words = {event: f"記録を消さない決まりについての{label}の発言です" for event, label in cand.EVENT_LABELS.items()}
    for word in words.values():
        talk.turn(word)
    place.load(talk).run(Reader({word: [{"event": event, "nature": "durable"}] for event, word in words.items()}))
    assert {t["statement"]: (t["state"], t["nature"]) for t in place.json("list")["topics"]} == {
        word: (cand.START[event], "durable") for event, word in words.items()}  # 検討中や保留の案でも、性質はそのまま


@pytest.mark.parametrize("how", ["affirm", "same"])
@pytest.mark.parametrize("own, said", [("technology", "interim"), ("durable", "standing"), ("task_only", "durable"), ("unknown", "durable"), ("durable", "unknown")])
def test_the_nature_is_only_what_the_item_itself_said(place, own, said, how):
    """まとめた発言は、別の件かもしれない（人は確かめていない）。その性質は並べて示すだけで、項目の性質にはしない。"""
    talk = Talk()
    words = ["記録の形式は1行1件のファイルに決めました", "記録の形式は当面このまま続けます", "記録の形式は変えません"]
    for day, word in zip(("18", "19", "20"), words):
        talk.later(f"2026-12-{day}T00:00").turn(word)
    joined = {"event": "affirm", "follows": [words[0]]} if how == "affirm" else {}
    place.load(talk).run(Reader({words[0]: [{"nature": own}], words[1]: [{**joined, "nature": said}], words[2]: [joined]},
                                [(word, words[0], "same") for word in words[1:] if how == "same"]))
    topic, = place.json("list")["topics"]
    known = [nature for nature in (own, said) if nature != "unknown"]
    assert (topic["state"], len(topic["events"]), topic["nature"], [n["nature"] for n in topic["natures"]]) == (D, 3, own, known)
    text, name = place.cli("list")[1], cand.NATURES
    assert ("## AI の読み取り：判断（性質は不明） 1 件" if own == "unknown" else f"## AI の読み取り：判断（{name[own]}） 1 件") in text
    shown = re.findall(r"^  (.*方針の性質.*)：(.+)$", text, flags=re.M)
    if own == "unknown":
        assert re.fullmatch(rf"{name[said]}（[^（）]+）", shown[0][1]) and shown[0][0] == "まとめた発言で述べられた方針の性質（この項目の性質にはしていません）"
    elif said != "unknown":
        assert re.fullmatch(rf"{name[own]}（[^（）]+） → {name[said]}（[^（）]+）", shown[0][1]) and shown[0][0] == "[確認] 方針の性質の読み取りが、発言によって違います"
    assert len(shown) == (said != "unknown")
    assert "方針の性質" not in place.cli("list", "--as-of", "2026-12-18T12:00+00:00")[1].split("## ")[1]


def test_the_natures_are_shown_in_the_order_they_were_said():
    said = ((ev("a", 1, "decide"), "durable"), (ev("b", 2, "affirm", ["a"]), "interim"), (ev("c", 3, "decide", same=["a"]), "standing"))
    events = {e.id: replace(e, nature=nature) for e, nature in said}
    state = cand.compute(events.values())
    assert [n["nature"] for n in cand.topic_json(state.topics["a"], events, state)["natures"]] == ["durable", "interim", "standing"]


def staged(*events):
    """{項目: 確認の段}。events は (できごと, 性質, 印)。"""
    by_id = {e.id: replace(e, nature=nature, flags=list(flags), level="project" if e.id == "p" else "task" if e.kind == "purpose" else None)
             for e, nature, *flags in events}
    state = cand.compute(by_id.values())
    return {k: cand.topic_json(t, by_id, state)["stage"] for k, t in state.topics.items()}


def test_the_stage_tells_what_to_confirm_first():
    """確認の段は、どれから確かめるかの案。決定は性質で分け、決まっていないものは後にする。"""
    lasting = ("durable", "standing", "technology", "interim")
    for nature in cand.NATURES:
        for event, start in cand.START.items():
            expected = 4 if start != D else 2 if nature in lasting else 3 if nature == "unknown" else 4
            assert staged((ev("a", 1, event), nature)) == {"a": expected}, (nature, event)
    assert staged((ev("a", 1, "decide"), "task_only", "maybe_lasting"), (ev("b", 1, "raise"), "task_only", "maybe_lasting")) == {"a": 3, "b": 4}
    for nature, expected in (("durable", 2), ("task_only", 4)):  # ほかの印では、段は変わらない
        assert staged((ev("a", 1, "decide"), nature, *(f for f in cand.FLAG_LABELS if f != "maybe_lasting"))) == {"a": expected}
    for event, start in cand.START.items():
        assert staged((ev("p", 1, event, kind="purpose"), None), (ev("q", 1, event, kind="purpose"), None)) == {"p": 1 if start == D else 4, "q": 4}
    registered = ev("d1", 1, "decide", log="active")
    for event in ("change", "withdraw"):
        for nature in cand.NATURES:
            assert staged((registered, None), (ev("b", 2, event, ["d1"]), nature)) == {"d1": None, "b": 1}
    assert staged((ev("a", 1, "decide", wrong=2), "durable")) == {"a": 4}


def test_the_stage_also_looks_at_what_was_joined():
    """まとめた発言の性質は、項目の性質にはしないが、段を決めるときには見る（続く方針が、見なくてよいものの中に隠れないように）。"""
    for how in ({"event": "affirm", "follows": ["a"]}, {"event": "decide", "same": ["a"]}):
        later = ev("b", 2, **how)
        for own, said, expected in (("task_only", "interim", 2), ("task_only", "durable", 2), ("unknown", "standing", 2), ("durable", "task_only", 2),
                                    ("durable", "unknown", 2), ("task_only", "unknown", 3), ("unknown", "task_only", 3), ("task_only", "task_only", 4)):
            assert staged((ev("a", 1, "decide"), own), (later, said)) == {"a": expected}, (how, own, said)
        assert staged((ev("a", 1, "decide"), "task_only"), (later, "task_only", "maybe_lasting")) == {"a": 3}
        assert staged((ev("a", 1, "decide"), "task_only"), (later, "task_only", *(f for f in cand.FLAG_LABELS if f != "maybe_lasting"))) == {"a": 4}
    assert staged((ev("a", 1, "raise"), "task_only"), (ev("b", 2, "affirm", ["a"]), "durable")) == {"a": 4}  # 決まっていないものは、後のまま
    for nature, expected in (("durable", 2), ("unknown", 3), ("task_only", 4)):  # 関係があるだけのものは、見ない
        assert staged((ev("a", 1, "decide"), "task_only"), (ev("b", 2, "decide", ["a"]), nature)) == {"a": 4, "b": expected}


def test_a_later_withdrawal_refusal_or_delay_never_lowers_the_stage():
    """AI が別の件を結び間違えたものかもしれない。ほかの発言で状態が変わっても、確かめる順番は後ろに回さない。"""
    registered, seen = (ev("d1", 1, "decide", log="active"), None), set()
    items = [[(ev("a", 1.5, event), nature)] for event, nature in product(cand.START, cand.NATURES)]
    items += [[registered, (ev("a", 1.5, event, ["d1"]), nature)] for event, nature in product(("change", "withdraw"), cand.NATURES)]  # 変更の候補
    items += [[(ev(key, 1.5, event, kind="purpose"), None)] for key, event in product("pq", cand.START)]
    for item, said, linked in product(items, ("withdraw", "decline", "defer"), (False, True)):
        head = item[-1][0]
        after = [*item, (ev("z", 2, said, [head.id], kind=head.kind, linked=linked), "task_only")]
        topic, stage = cand.compute([e for e, _ in after]).topics[head.id], staged(*after)[head.id]
        assert stage == staged(*item)[head.id], (head.event, said, linked)
        if topic.by == "z":
            seen.add((head.kind, topic.first, topic.state, stage))
    assert seen == {("decision", D, W, 2), ("decision", D, W, 3), ("decision", D, W, 4), *(("decision", P, state, 1) for state in (F, X, W)),
                    ("decision", O, F, 4), ("decision", O, X, 4), ("decision", O, W, 4), ("decision", F, X, 4), ("decision", F, W, 4),
                    ("decision", U, F, 4), ("decision", U, X, 4), ("decision", U, W, 4), ("purpose", D, W, 1), ("purpose", D, W, 4),
                    *(("purpose", first, state, 4) for first, state in ((O, F), (O, X), (O, W), (F, X), (F, W), (U, F), (U, X), (U, W)))}


def test_a_message_about_several_matters_never_hides_an_item():
    """取り消し・却下・保留をいくつも述べた発言が、どの項目に結ばれても、前からある項目は消えず、段も下がらず、何で変わったかが残る。登録済みの判断は変わらない。"""
    changed = Counter()
    for seed in range(800):
        rng, events = random.Random(seed), []
        for n in range(rng.randint(2, 9)):
            some, registered = [e.id for e in events], n < 2 and rng.random() < 0.5
            made = ev(f"e{n}", n, "decide" if registered else rng.choice(list(cand.EVENT_LABELS)), rng.sample(some, min(n, rng.randint(0, 2)) * (not registered)),
                      rng.sample(some, min(n, rng.randint(0, 1)) * (not registered)), log="active" if registered else None)
            events.append(replace(made, nature=None if registered else rng.choice(list(cand.NATURES))))
        later = [ev(f"z{n}", 20, rng.choice(("withdraw", "decline", "defer")), rng.sample([e.id for e in events], min(len(events), rng.randint(1, 3))), said="z",
                    linked=True) for n in range(rng.randint(1, 4))]
        views, by_id = [], {e.id: e for e in (*events, *later)}
        for part in (events, [*events, *later]):
            state = cand.compute(part)
            views.append({k: cand.topic_json(t, by_id, state) for k, t in state.topics.items()})
        old, new = views
        assert all(state.places(e.id) for e in later)  # 述べたことも、黙って消えない
        for key, was in old.items():
            now = new[key]
            assert all(now[name] == was[name] for name in ("stage", "statement", "at", "nature", "level", "flags"))
            if (now["state"], now["by"]) != (was["state"], was["by"]):
                cause = next(n for n in now["notes"] if n["event"] == now["by"] and n["type"] in cand.ACTS)
                assert was["origin"] == cand.READING and (cause["type"], cause["linked"], now["linked"]) == (by_id[now["by"]].event, True, True)
                changed[now["stage"]] += 1
    assert min(changed[n] for n in cand.STAGES) > 10, changed  # 確かめたい動きが、どの段でも起きている


def test_a_nature_said_about_a_registered_decision_is_only_talk(place):
    place.decide("書き手は対話の CLI の1つだけにする。", number=7)
    place.decide("色は赤にする。", number=8)
    talk = Talk()
    talk.turn("d007は現時点ではこのまま続けます")
    talk.turn("d008はこのまま続けます")
    place.load(talk)
    before = tree(place.folder / "memory")
    place.run(Reader({"d007は現時点ではこのまま続けます": [{"event": "affirm", "follows": ["d007"], "nature": "interim"}],
                      "d008はこのまま続けます": [{"event": "affirm", "follows": ["d008"]}]}))
    text = place.cli("list")[1]
    assert re.search(r"  登録済み（有効）\n  会話の読み取り（AI。人の確認なし）：\n    維持：.+\n    述べられた方針の性質：一時的な運用方針（.+）\n", text)
    assert text.count("述べられた方針の性質") == 1
    assert {t["id"]: (t["nature"], [n["nature"] for n in t["natures"]]) for t in place.json("list")["topics"]} == {  # 判断そのものの性質にはしない
        "d007": (None, ["interim"]), "d008": (None, [])}
    assert tree(place.folder / "memory") == before


# --- 状態の計算（作例の番号は、設計の付録と同じ。期待する状態は、設計の22章と28章で変えたもの） ---

BASE = datetime(2026, 12, 1, tzinfo=timezone.utc)
O, F, D, X, W, U, C, P, M = (cand.OPEN, cand.DEFERRED, cand.DECIDED, cand.DECLINED, cand.WITHDRAWN, cand.UNCLEAR, cand.CHANGED, cand.PROPOSED,
                             cand.MISDIRECTED)
S = O + "+"  # Place.states での、関係する決定がある検討中の項目。結ばれたことだけを示し、「決まった」とはしない


def ev(key, day, event, follows=(), same=(), kind="decision", marked=True, wrong=None, relations=(), linked=False, said="", text=None, log=None):
    """できごと1件。said が同じものは、同じ発言から読み取ったもの。text が同じものは、同じ文の再送。log は、登録済みの判断の、判断のログでの状態。"""
    moment = BASE + timedelta(days=day)
    return cand.Event(key, kind, event, f"{key} の内容", moment, (moment, said or key, 0, key), follows=[(f, linked) for f in follows],
                      same=[(s, linked) for s in same], relations=list(relations), marked=marked, text_key=text,
                      misdirected=wrong and {"at": BASE + timedelta(days=wrong)}, registered=log and {"status": log})


def end(key, day, state, by=None):
    moment = BASE + timedelta(days=day)
    return cand.End(key, state, by, (moment, "~", 0, 0))


def compute(events, ends=(), as_of=None):
    """状態を計算し、どの場合にも守ることを確かめる。"""
    state = cand.compute(events, ends, as_of)
    for seed in range(20):  # 渡す順を変えても、同じ
        assert cand.compute(random.Random(seed).sample(events, len(events)), ends, as_of) == state
    events = [e for e in events if as_of is None or e.at <= as_of]
    for event in events:  # 黙って消えるできごとは無い
        assert state.places(event.id) and all(event.id in state.topics[k].events for k in state.places(event.id))
        if event.registered:  # 登録済みの判断に直接に関係するとされた発言は、その文か、入っている項目の文を、必ずその下に示す
            shown = {n["event"] for n in state.topics[event.id].notes}
            assert all(shown & {k, *state.places(k)} for k in state.near.get(event.id, ()))
    log = [replace(e, follows=[], same=[]) for e in events if e.registered]  # 登録済みの判断の状態は、判断のログだけで決まる
    alone = cand.compute(log, ends, as_of).topics
    assert {k: (t.state, t.by) for k, t in alone.items()} == {e.id: (state.topics[e.id].state, state.topics[e.id].by) for e in log}
    return state


def result(events, as_of=None, ends=()):
    """({ID: 状態}, {ID: [関係する発言の種類]})。"""
    state = compute(events, ends, None if as_of is None else BASE + timedelta(days=as_of))
    return {k: t.state for k, t in state.topics.items()}, {k: [n["type"] for n in t.notes] for k, t in state.topics.items() if t.notes}


D007 = [ev("d007", 1, "decide"), ev("e1", 2, "affirm", ["d007"]), ev("e2", 3, "raise", ["d007"]), ev("e3", 4, "defer", ["e2"]),
        ev("e4", 5, "affirm", ["d007"]), ev("e5", 6, "affirm", ["d007"])]
LIFE = [ev("a", 1, "raise"), ev("b", 2, "decide", ["a"]), ev("c", 3, "change", ["b"]), ev("d", 4, "withdraw", ["c"])]
WRONG = [ev("a", 1, "decide"), ev("x", 2, "withdraw", ["a"], wrong=3)]


@pytest.mark.parametrize("events, as_of, states, notes", [
    pytest.param(D007, 2, {"d007": D}, {"d007": ["affirm"]}, id="1a"),
    pytest.param(D007, 3, {"d007": D, "e2": O}, {"d007": ["affirm", "open_item"]}, id="1b"),
    pytest.param(D007, None, {"d007": D, "e2": F}, {"d007": ["affirm"] * 3 + ["open_item"], "e2": ["defer"]}, id="1c"),
    pytest.param(LIFE, 1, {"a": O}, {}, id="2a"), pytest.param(LIFE, 2, {"a": O, "b": D}, {"a": ["related_decision"]}, id="2b"),
    pytest.param(LIFE, 3, {"a": O, "b": D, "c": D}, {"a": ["related_decision"], "b": ["maybe_changed"], "c": ["changed_from"]}, id="2c"),
    pytest.param(LIFE, None, {"a": O, "b": D, "c": W}, {"a": ["related_decision"], "b": ["maybe_changed"], "c": ["changed_from", "withdraw"]}, id="2d"),
    pytest.param([ev("a", 1, "raise"), ev("b", 1.5, "raise"), ev("c", 2, "decide", ["a"]), ev("d", 3, "decline", ["b"])], None,
                 {"a": O, "b": X, "c": D}, {"a": ["related_decision"], "b": ["decline"]}, id="3"),
    pytest.param([ev("a", 1, "raise"), ev("b", 2, "decline", ["a"]), ev("c", 3, "raise", ["a"]), ev("e", 4, "decide", ["c"])], None,
                 {"a": X, "c": O, "e": D}, {"a": ["decline", "reopened"], "c": ["related_decision"]}, id="4"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "raise", ["a"]), ev("c", 3, "decline", ["b"])], None, {"a": D, "b": X}, {"b": ["decline"]}, id="5"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "raise", ["a"]), ev("c", 3, "change", ["b"])], None,
                 {"a": D, "b": O, "c": D}, {"a": ["check_ended", "open_item"], "b": ["related_decision"]}, id="6"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "raise", ["a"]), ev("c", 3, "decide", ["b"])], None,
                 {"a": D, "b": O, "c": D}, {"a": ["open_item"], "b": ["related_decision"]}, id="7"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "decide", ["a"])], None, {"a": D, "b": D}, {}, id="8"),
    pytest.param([ev("a", 1, "raise"), ev("b", 2, "defer", ["a"]), ev("c", 3, "decide", ["b"])], None,
                 {"a": F, "c": D}, {"a": ["defer", "related_decision"]}, id="9"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "decide", same=["a"]), ev("c", 3, "withdraw", ["b"])], None, {"a": W}, {"a": ["same", "withdraw"]},
                 id="10"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "change", ["a"]), ev("c", 3, "decide", ["b"], ["a"])], None,
                 {"a": D, "b": D}, {"a": ["maybe_changed", "same"], "b": ["changed_from"]}, id="11"),
    pytest.param(WRONG, 2, {"a": W}, {"a": ["withdraw"]}, id="12a"), pytest.param(WRONG, None, {"a": D, "x": M}, {}, id="12b"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "withdraw", ["a"], marked=False)], None, {"a": D, "b": W}, {}, id="13"),
    pytest.param([ev("a", 1, "change"), ev("b", 2, "affirm"), ev("c", 3, "decline")], None, {"a": D, "b": D, "c": X}, {}, id="14"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "raise", ["a"]), ev("c", 3, "defer", ["a"])], None,
                 {"a": D, "b": O, "c": F}, {"a": ["open_item", "open_item"]}, id="15"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "raise", ["a"]), ev("c", 3, "defer", ["a", "b"])], None,
                 {"a": D, "b": F}, {"a": ["open_item"], "b": ["defer"]}, id="16"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "decline", ["a"])], None, {"a": D, "b": X}, {"a": ["declined_decision"]}, id="17"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "withdraw", ["a"]), ev("c", 3, "affirm", ["a"])], None,
                 {"a": W, "c": D}, {"a": ["withdraw", "after_end"]}, id="18"),
])
def test_examples_of_the_design(events, as_of, states, notes):
    assert result(events, as_of) == (states, notes)


@pytest.mark.parametrize("events, states, notes", [
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "unclear", ["a"]), ev("c", 3, "unclear")], {"a": D, "c": U}, {"a": ["unclear"]}, id="不明"),
    pytest.param([ev("a", 1, "raise"), ev("b", 2, "affirm", ["a"])], {"a": O}, {"a": ["affirm"]}, id="案の維持は決定にしない"),
    pytest.param([ev("a", 1, "raise"), ev("b", 1.5, "raise"), ev("c", 2, "decline", ["a", "b"]), ev("d", 3, "withdraw", ["c"])],
                 {"a": X, "b": X, "d": W}, {"a": ["decline", "after_end"], "b": ["decline", "after_end"]}, id="終わった2件への発言"),
    pytest.param([ev("a", 1, "raise"), ev("b", 1.5, "raise"), ev("c", 2, "defer", ["a", "b"]), ev("x", 2.5, "decide"), ev("d", 3, "withdraw", ["c", "x"])],
                 {"a": F, "b": F, "x": W}, {"a": ["defer", "unsure_target"], "b": ["defer", "unsure_target"], "x": ["withdraw"] + ["unsure_target"] * 2},
                 id="2件に入った発言を受けた取り消しは、どちらも変えない"),
    pytest.param([ev("a", 1, "decide"), ev("b", 1.5, "decide"), ev("c", 2, "decide", same=["a", "b"]), ev("d", 3, "change", ["c"])],
                 {"a": D, "b": D, "d": D}, {"a": ["same", "unsure_target"], "b": ["same", "unsure_target"], "d": ["unsure_target"] * 2},
                 id="2件に入った発言を受けた変更は、どちらも終わらせない"),
    pytest.param([ev("a", 1, "decide"), ev("b", 1.5, "decide"), ev("c", 2, "affirm", ["a", "b"]), ev("d", 3, "affirm", ["c"])],
                 {"a": D, "b": D, "d": D}, {"a": ["affirm"], "b": ["affirm"]}, id="2件を並べた維持を受けた維持は、どちらにも入れない"),
    pytest.param([ev("a", 1, "decide"), ev("b", 1.5, "decide"), ev("c", 2, "decide", same=["a", "b"]), ev("d", 3, "affirm", ["c"])],
                 {"a": D, "b": D}, {"a": ["same", "affirm"], "b": ["same", "affirm"]}, id="2件と同じ内容の発言を受けた維持は、どちらにも入れる"),
    pytest.param([ev("a", 1, "decide", marked=False), ev("b", 2, "decide", same=["a"])], {"a": D, "b": D},
                 {"a": ["same_apart"], "b": ["same_apart"]}, id="発言元の無いものへはまとめない"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "decide", same=["a"], marked=False)], {"a": D, "b": D},
                 {"a": ["same_apart"], "b": ["same_apart"]}, id="発言元の無いものは、まとめない"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "raise", ["a"]), ev("c", 3, "change", ["b"], ["a"])], {"a": D, "b": O},
                 {"a": ["same", "open_item"], "b": ["related_decision"]}, id="元の決定に戻すという変更は、その決定に、要確認の印を付けない"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "change", ["a"], marked=False), ev("c", 3, "raise"), ev("d", 4, "decide", ["c"], marked=False)],
                 {"a": D, "b": D, "c": O, "d": D}, {}, id="発言元の無い変更や決定は、ほかを変えない"),
    pytest.param([ev("a", 1, "raise"), ev("b", 2, "decide", same=["a"])], {"a": O, "b": D}, {"a": ["same_apart"], "b": ["same_apart"]},
                 id="検討と決定はまとめない"),
    pytest.param([ev("a", 1, "raise"), ev("b", 2, "defer", ["a"]), ev("c", 3, "affirm", same=["a"])], {"a": F}, {"a": ["defer", "same"]},
                 id="保留のままという発言は、状態を変えずに入れる"),
    pytest.param([ev("a", 1, "raise"), ev("b", 2, "defer", ["a"]), ev("c", 3, "defer", ["a"]), ev("d", 4, "defer", ["c"])], {"a": F, "c": F, "d": F},
                 {"a": ["defer"]}, id="もう保留の項目に、関係があるだけの保留は入れない"),
    pytest.param([ev("a", 1, "raise"), ev("b", 2, "defer", ["a"]), ev("c", 3, "defer", ["a"], ["b"])], {"a": F}, {"a": ["defer"] * 2},
                 id="項目を直接に受けた、同じ内容の保留は、同じ項目に入れる"),
    pytest.param([ev("a", 1, "raise"), ev("b", 2, "defer", ["a"]), ev("c", 3, "defer", ["b"], ["b"])], {"a": F, "c": F},
                 {"a": ["defer", "same_apart"], "c": ["same_apart"]}, id="項目に入った保留だけを受けた保留は、同じ内容でも、項目に入れない"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "raise"), ev("c", 3, "raise", ["a"], ["b"])], {"a": D, "b": O}, {"a": ["open_item"], "b": ["same"]},
                 id="言い直しが指した相手も残す"),
    pytest.param([ev("a", 1, "decide"), ev("p", 2, "change", ["a"], kind="purpose")], {"a": D, "p": D}, {}, id="目的の変更は判断を終わらせない"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "change", ["a"]), ev("c", 3, "change", ["a"])], {"a": D, "b": D, "c": D},
                 {"a": ["maybe_changed"] * 2, "b": ["changed_from"], "c": ["changed_from"]}, id="1つの決定への変更が2つ"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "change", ["a"]), ev("c", 3, "affirm", ["a"]), ev("d", 4, "withdraw", ["a"])], {"a": W, "b": D},
                 {"a": ["maybe_changed", "affirm", "withdraw"], "b": ["changed_from"]}, id="変更の後も、前の決定への維持と取り消しが効く"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "withdraw", ["a"]), ev("c", 3, "change", ["a"])], {"a": W, "c": D}, {"a": ["withdraw", "after_end"]},
                 id="終わった決定への変更"),
    pytest.param([ev("a", 2, "decide"), ev("b", 1, "withdraw", ["a"])], {"a": D, "b": W}, {}, id="後のものは受けられない"),
])
def test_more_rules_never_guess_or_hide(events, states, notes):
    assert result(events) == (states, notes)


EFFECTS = {  # 項目を直接に受けた発言が変える状態。書いていないものは、変えない
    "raise": {"defer": F, "decline": X, "withdraw": W}, "defer": {"decline": X, "withdraw": W}, "decide": {"withdraw": W}}


@pytest.mark.parametrize("start", EFFECTS)
def test_what_is_said_directly_about_an_item_changes_it(start):
    for said in cand.EVENT_LABELS:
        for again in ([], [ev("b", 2, start, same=["a"])]):  # 「同じ内容」とされた発言を受けたものも、項目を受けたものとみなす
            state = compute([ev("a", 1, start), *again, ev("c", 3, said, ["b" if again else "a"])])
            assert state.topics["a"].state == EFFECTS[start].get(said, cand.START[start]), (said, again)


def test_a_statement_listing_several_matters_does_not_carry_the_next_one_to_them():
    """a と b を並べた発言を受けた、b だけについての発言は、a の項目に入らず、a の状態も性質も変えない（b が項目として無いときも）。"""
    def view(events):
        state = cand.compute(events)
        topic = state.topics["a"]
        return topic.state, topic.by, topic.events, cand.topic_json(topic, {e.id: e for e in events}, state)["nature"]
    for start, listed, said, known in product(EFFECTS, cand.EVENT_LABELS, cand.EVENT_LABELS, (False, True)):
        events = [replace(ev("a", 1, start), nature="durable"), *[ev("b", 1.5, "raise")] * known, ev("ab", 2, listed, ["a", "b"][:1 + known])]
        later = replace(ev("c", 3, said, ["ab"]), nature="task_only")
        assert view([*events, later]) == view(events), (start, listed, said, known)


R1, R2 = ev("d1", 1, "decide", log="active"), ev("d2", 1.5, "decide", log="active")
WAITS = ev("d1", 1, "raise", log="pending")  # 確認待ち


@pytest.mark.parametrize("events, states, notes", [
    pytest.param([R1, ev("b", 2, "change", ["d1"])], {"d1": D, "b": P}, {"d1": ["candidate"]}, id="変更は候補"),
    pytest.param([R1, ev("b", 2, "withdraw", ["d1"])], {"d1": D, "b": P}, {"d1": ["candidate"]}, id="取り消しも候補"),
    pytest.param([R1, ev("b", 2, "change", ["d1"]), ev("c", 3, "defer", ["d1", "b"])], {"d1": D, "b": F}, {"d1": ["candidate"], "b": ["defer"]},
                 id="候補の保留"),
    pytest.param([R1, ev("b", 2, "change", ["d1"]), ev("c", 3, "decline", ["b"])], {"d1": D, "b": X}, {"d1": ["candidate"], "b": ["decline"]},
                 id="候補の却下"),
    pytest.param([R1, ev("b", 2, "change", ["d1"]), ev("c", 3, "decide", ["b"])], {"d1": D, "b": P, "c": D},
                 {"d1": ["candidate"], "b": ["related_decision"]}, id="候補に関係する決定があっても、変更済みにしない"),
    pytest.param([R1, ev("b", 2, "change", ["d1"]), ev("c", 3, "change", ["d1"], ["b"])], {"d1": D, "b": P}, {"d1": ["candidate"] * 2, "b": ["same"]},
                 id="同じ候補はまとめる"),
    pytest.param([R1, ev("b", 2, "decide"), ev("c", 3, "change", ["d1", "b"])], {"d1": D, "b": D, "c": P},
                 {"d1": ["candidate"], "b": ["unsure_target"], "c": ["unsure_target"]}, id="候補は、ほかの決定も終わらせない"),
    pytest.param([R1, ev("b", 2, "decide"), ev("c", 3, "withdraw", ["d1", "b"])], {"d1": D, "b": D, "c": P},
                 {"d1": ["candidate"], "b": ["unsure_target"], "c": ["unsure_target"]}, id="取り消しの候補も、ほかの決定を終わらせない"),
    pytest.param([ev("b", 0.5, "change", ["d1"]), R1], {"b": D, "d1": D}, {"d1": ["related"]}, id="登録より前の変更は、その判断の候補にしない"),
    pytest.param([R1, ev("b", 2, "decline", ["d1"])], {"d1": D, "b": X}, {"d1": ["declined_decision"]}, id="採らないという発言"),
    pytest.param([WAITS, ev("b", 2, "decline", ["d1"])], {"d1": O, "b": X}, {"d1": ["declined_decision"]}, id="確認待ちのものを、採らないという発言"),
    pytest.param([R1, ev("b", 2, "raise", ["d1"]), ev("c", 3, "defer", ["d1"])], {"d1": D, "b": O, "c": F}, {"d1": ["open_item"] * 2}, id="検討と保留"),
    pytest.param([R1, ev("b", 2, "raise", ["d1"]), ev("c", 3, "change", ["b"])], {"d1": D, "b": O, "c": D},
                 {"d1": ["check_ended", "open_item"], "b": ["related_decision"]}, id="関係する案の変更"),
    pytest.param([R1, ev("b", 2, "affirm", ["d1"]), ev("c", 3, "unclear", ["d1"])], {"d1": D}, {"d1": ["affirm", "unclear"]}, id="維持と不明は下に並べる"),
    pytest.param([R1, ev("b", 2, "affirm", ["d1"]), ev("c", 3, "change", ["b"]), ev("e", 4, "affirm", ["b"])], {"d1": D, "c": D, "e": D},
                 {"d1": ["affirm", "unsure_target"], "c": ["unsure_target"]}, id="維持を受けただけの変更は、候補にせず、決められない印を両方に付ける"),
    pytest.param([R1, ev("b", 2, "decide", ["d1"])], {"d1": D, "b": D}, {"d1": ["related"]}, id="関係があるだけの決定は、別の項目"),
    pytest.param([R1, ev("b", 2, "change", ["d1"], marked=False), ev("p", 3, "decide", ["d1"], kind="purpose")], {"d1": D, "b": D, "p": D},
                 {"d1": ["related"] * 2}, id="発言元の無い発言や目的も、関係は示す"),
    pytest.param([R1, ev("b", 2, "raise"), ev("c", 3, "raise", ["d1"], ["b"])], {"d1": D, "b": O}, {"d1": ["open_item"], "b": ["same"]},
                 id="項目で示したものは、重ねて示さない"),
    pytest.param([R1, ev("b", 2, "decide", ["d1"]), ev("c", 3, "affirm", ["d1", "b"])], {"d1": D, "b": D}, {"d1": ["affirm", "related"], "b": ["affirm"]},
                 id="両方に入った発言を示しても、もう一方の項目は別に示す"),
    pytest.param([ev("a", 0.5, "decide"), replace(R1, same=[("a", True)]), ev("b", 2, "change", same=["d1"]), ev("c", 3, "affirm", same=["d1"])],
                 {"d1": D}, {"d1": ["same"] * 3}, id="同じ内容は、登録より前の発言も下に並べる"),
    pytest.param([R1, R2, ev("a", 2, "decide", same=["d1", "d2"])], {"d1": D, "d2": D}, {"d1": ["same"], "d2": ["same"]}, id="2件と同じ内容"),
    pytest.param([ev("a", 0.5, "raise"), replace(R1, same=[("a", True)], follows=[("a", True)])], {"a": O, "d1": D},
                 {"a": ["same_apart", "related_decision"], "d1": ["same_apart"]}, id="登録より前の検討は、決まったことにしない"),
    pytest.param([R1, ev("b", 2, "decide", same=["d1"]), ev("c", 3, "decide", same=["b"])], {"d1": D, "c": D},
                 {"d1": ["same", "same_apart"], "c": ["same_apart"]}, id="間に別の発言を挟むものは、下に入れない"),
    pytest.param([WAITS, ev("b", 2, "decide", ["d1"]), ev("c", 3, "defer", ["d1"]), ev("e", 4, "withdraw", ["d1"]), ev("f", 5, "change", same=["d1"])],
                 {"d1": O, "b": D, "c": F, "e": P}, {"d1": ["related_decision", "candidate", "same", "open_item"]}, id="確認待ちのものも、会話では変わらない"),
])
def test_a_conversation_never_changes_a_registered_decision(events, states, notes):
    assert result(events) == (states, notes)


def test_only_the_log_ends_a_registered_decision():
    talk = [ev("a", 2, "change", ["d1"]), ev("b", 4, "affirm", ["d1"]), ev("c", 5, "decide", same=["d1"])]
    ends = [end("d1", 3, C, "d2")]
    states, notes = result([R1, R2, *talk], ends=ends)
    assert states == {"d1": C, "d2": D, "a": P, "b": D, "c": D}  # 終わった後の発言は、終わった判断の下に入れない
    assert notes == {"d1": ["candidate", "after_end", "same_apart"], "c": ["same_apart"]}
    assert result([R1, R2, *talk], 2.5, ends[:0])[0] == {"d1": D, "d2": D, "a": P}


TWO = [ev("b", 2, "defer", ["a"], said="u"), ev("c", 2, "defer", ["a"], said="u")]


@pytest.mark.parametrize("events, states, notes", [
    pytest.param([ev("a", 1, "raise", said="u"), ev("b", 1, "defer", ["a"], said="u")], {"a": O, "b": F}, {"a": ["unsure_target"], "b": ["unsure_target"]},
                 id="保留"),
    pytest.param([ev("a", 1, "decide", said="u"), ev("b", 1, "change", ["a"], said="u")], {"a": D, "b": D}, {"a": ["unsure_target"], "b": ["unsure_target"]},
                 id="変更"),
    pytest.param([ev("a", 1, "raise", said="u"), ev("b", 1, "decide", ["a"], said="u")], {"a": O, "b": D}, {"a": ["related_decision"]}, id="決定"),
    pytest.param([ev("a", 1, "decide", said="u"), *(ev(k, 1, "affirm", ["a"], said="u") for k in "bc")], {"a": D, "b": D, "c": D}, {}, id="維持"),
    pytest.param([ev("a", 1, "raise"), *(ev(k, 2, "affirm", ["a"], said="u") for k in "bc")], {"a": O, "b": U, "c": U}, {}, id="案の維持2件は、決定にしない"),
    pytest.param([ev("a", 1, "defer", said="u"), ev("b", 1, "affirm", same=["a"], said="u")], {"a": F, "b": U}, {"a": ["same_apart"], "b": ["same_apart"]},
                 id="同じ発言の保留の維持も、決定にしない"),
    pytest.param([ev("a", 1, "decide", said="u"), ev("b", 1, "decide", same=["a"], said="u")], {"a": D, "b": D},
                 {"a": ["same_apart"], "b": ["same_apart"]}, id="同じ内容とされても"),
    pytest.param([ev("a", 1, "raise"), *TWO], {"a": O, "b": F, "c": F}, {"a": ["unsure_target"] * 2, "b": ["unsure_target"], "c": ["unsure_target"]},
                 id="同じ種類の2件が、同じ相手を受けている"),
    pytest.param([ev("a", 1, "decide"), *(ev(k, 2, "decide", same=["a"], said="u") for k in "bc")], {"a": D, "b": D, "c": D},
                 {"a": ["same_apart"] * 2, "b": ["same_apart"], "c": ["same_apart"]}, id="2件が、同じ相手と同じ内容とされた"),
    pytest.param([ev("a", 1, "raise"), ev("b", 2, "affirm", ["a"], said="u"), ev("c", 2, "defer", ["a"], said="u")], {"a": F}, {"a": ["affirm", "defer"]},
                 id="違う種類なら、1つの件に起きた2つのこと"),
    pytest.param([ev("a", 1, "decide"), ev("b", 2, "decide", same=["a"], said="u"), ev("c", 2, "withdraw", ["b"], said="u")], {"a": D, "c": W},
                 {"a": ["same", "unsure_target"], "c": ["unsure_target"]}, id="別の件を通じて、前の項目を変えない"),
    pytest.param([ev("a", 1, "decide"), *(ev(k, 2, "decide", same=[k0], said="u", text="t") for k0, k in ("ab", "bc"))], {"a": D, "c": D},
                 {"a": ["same", "same_apart"], "c": ["same_apart"]}, id="別の件を通じて、前の項目にまとめない"),
    pytest.param([ev("a", 1, "decide", said="u"), ev("b", 1, "raise", ["a"], said="u"), ev("c", 1, "change", ["a", "b"], said="u")],
                 {"a": D, "b": O, "c": D}, {"a": ["unsure_target", "open_item"], "b": ["related_decision"], "c": ["unsure_target"]},
                 id="変更が両方を指しても、印は1つ"),
    pytest.param([R1, *(ev(k, 2, "affirm", ["d1"], said="u") for k in "bc")], {"d1": D}, {"d1": ["affirm"] * 2}, id="登録済みの判断の下には、全部を並べる"),
    pytest.param([R1, ev("b", 2, "decide", same=["d1"], said="u"), ev("c", 2, "change", ["b"], said="u")], {"d1": D, "c": D},
                 {"d1": ["same", "unsure_target"], "c": ["unsure_target"]}, id="登録済みと同じ内容の、隣の件についての変更は、候補にしない"),
])
def test_two_readings_of_one_message_are_two_matters(events, states, notes):
    assert result(events) == (states, notes)


@pytest.mark.parametrize("texts, inside", [
    ((None, None, None), False), (("t", "u", "v"), False), (("t", "u", "u"), True), (("t", "t", "v"), True), (("t", "u", "t"), False)])
def test_a_chain_of_sames_joins_only_copies_of_one_text(texts, inside):
    a, b, c = (ev(k, n, "decide", same=same, text=text) for n, (k, same, text) in enumerate(zip("abc", ([], ["a"], ["b"]), texts)))
    states, notes = result([a, b, c])
    assert states == ({"a": D} if inside else {"a": D, "c": D})
    assert notes == ({"a": ["same"] * 2} if inside else {"a": ["same", "same_apart"], "c": ["same_apart"]})


def test_one_reading_can_be_under_two_items_and_joins_neither():
    state = compute([ev("a", 1, "decide"), ev("b", 2, "decide"), ev("c", 3, "decide", same=["a", "b"]), ev("d", 4, "withdraw", ["c"])])
    assert {k: (t.state, t.events) for k, t in state.topics.items()} == {"a": (D, ["a", "c"]), "b": (D, ["b", "c"]), "d": (W, ["d"])}
    assert [n["event"] for n in state.topics["d"].notes] == ["a", "b"]  # どちらの取り消しか、決めない


def test_random_relations_never_break_the_rules():
    """でたらめな関係でも、登録済みの判断を変えない（compute の中で確かめる）・決まったことにしない・同じ発言の別の件を混ぜない。"""
    kinds = list(cand.EVENT_LABELS)
    for seed in range(400):
        rng = random.Random(seed)
        events = [ev(f"d{n}", rng.random() * 6, "decide", log="active") for n in range(rng.randint(0, 2))]
        texts = [rng.choice((None, "t", "u")) for _ in range(4)]
        for n in range(rng.randint(2, 12)):
            some = [e.id for e in events]
            events.append(ev(f"e{n:02d}", n // 3 + 0.5, rng.choice(kinds), rng.sample(some, min(len(some), rng.randint(0, 2))),
                             rng.sample(some, min(len(some), rng.randint(0, 1))), said=f"u{n // 3}", text=texts[n // 3], marked=rng.random() < 0.9))
        by_id = {e.id: e for e in events}
        log = [replace(e, same=[(k.id, True) for k in events if k.at < e.at and rng.random() < 0.2]) if e.registered else e for e in events]
        state = compute(log, [end("d0", 3, C, "d1")] if len(events[1:2]) and events[1].registered else [])
        for key, topic in state.topics.items():
            head, inside = by_id[key], [by_id[k] for k in topic.events[1:]]
            itself = {key, *(n["event"] for n in topic.notes if n["type"] == "same")}  # 項目そのものと、それと同じ内容とされた発言
            acted = [n["event"] for n in topic.notes if n["type"] in cand.ACTS]
            assert all(itself & {ref for ref, _ in by_id[k].follows} for k in acted)  # 直接に受けた発言だけが、項目に入る
            if head.registered:
                continue
            assert topic.by is None or itself & {ref for ref, _ in by_id[topic.by].follows}  # 状態を変えるのも、直接に受けた発言だけ
            first = {cand.START[head.event]} | {"change": {P}, "withdraw": {P}, "affirm": {U}}.get(head.event, set())
            assert topic.state in first or (by_id[topic.by].event, topic.state) in {("defer", F), ("decline", X), ("withdraw", W)}  # 「変更」では終わらない
            for n in topic.notes:  # 変更の前と後は、どちらの項目からも分かる
                if n["type"] == "maybe_changed":
                    assert by_id[n["event"]].event == "change" and topic.id not in state.places(n["event"])
                    assert all({**n, "type": "changed_from", "event": key} in state.topics[k].notes for k in state.places(n["event"]))
            assert topic.by is None or by_id[topic.by].utterance != head.utterance
            if head.event == "affirm" and topic.state == D:  # 検討中・保留の項目を受けた維持を、決定にしない
                assert not any(state.topics[k].state in cand.LIVE for ref, _ in (*head.follows, *head.same) for k in state.places(ref))
            assert all(e.utterance != head.utterance for e in inside)
            assert len({(e.utterance, e.event) for e in inside}) == len(inside)
            assert sum(e.event == "defer" and not e.same for e in inside) <= (head.event != "defer")  # 関係があるだけの保留は、状態を変えたものだけ


def test_purposes_keep_the_earlier_ones():
    first = ev("p1", 1, "decide", kind="purpose")
    for relation in ("adds", "emphasis", "unsure", "replaces"):
        later = ev("p2", 2, "decide", ["p1"] if relation == "replaces" else [], kind="purpose", relations=[("p1", relation)])
        marks = {"p1": ["maybe_changed"], "p2": ["changed_from"]} if relation == "replaces" else {"p2": [relation]}
        assert result([first, later]) == ({"p1": D, "p2": D}, marks)  # 「置き換え」でも、前の目的が終わったかは、人が決める
    proposal = ev("p2", 2, "raise", ["p1"], kind="purpose", relations=[("p1", "replaces")])  # 置き換える案が出ただけ
    assert result([first, proposal]) == ({"p1": D, "p2": O}, {"p1": ["open_item"]})


def test_the_cause_of_a_state_is_the_event_itself():
    """言い直しの中で前の決定を終わらせたとき、理由として示すのは、その発言（まとめた先の、古い発言ではない）。"""
    state = compute([ev("a", 1, "withdraw"), ev("b", 2, "decide"), ev("c", 3, "withdraw", ["b"], ["a"], linked=True)])
    assert state.topics["a"].notes == [{"type": "same", "event": "c", "linked": True}]
    assert (state.topics["b"].state, state.topics["b"].by, state.topics["b"].linked) == (W, "c", True)
    assert state.history("a") == {"a", "b", "c"}


def test_a_change_leaves_the_earlier_decision_and_marks_both():
    """会話の「変更」は、別の件を結び間違えたものかもしれない。前の決定を終わらせず、両方に互いを示す。"""
    for linked, said_again in product((False, True), (False, True)):
        events = [ev("a", 1, "decide"), *[ev("a2", 1.5, "decide", same=["a"])] * said_again,
                  ev("x", 2, "decide"), ev("b", 3, "change", ["a2" if said_again else "a"], ["x"], linked=linked)]
        state = compute(events)  # 変更した発言が、ほかの項目にまとめられていても、その項目から前の決定が分かる
        assert {k: (t.state, t.by, t.linked) for k, t in state.topics.items()} == {k: (D, None, False) for k in "ax"}
        assert state.topics["a"].notes[said_again:] == [{"type": "maybe_changed", "event": "b", "linked": linked}]
        assert state.topics["x"].notes == [{"type": "same", "event": "b", "linked": linked}, {"type": "changed_from", "event": "a", "linked": linked}]
        lines = {k: "\n".join(cand._topic_lines(cand.topic_json(t, {e.id: replace(e, nature="unknown") for e in events}, state), {e.id: e for e in events}))
                 for k, t in state.topics.items()}
        assert "\n  [印] この決定を受けた「変更」がある。この決定が終わったかは要確認 [決定・未確認]：" in lines["a"] and "「b の内容」 b" in lines["a"]
        assert "\n  [印] この項目が変えたとされた、前の決定。終わったかは要確認 [決定・未確認・終わったかは要確認]：" in lines["x"] and "「a の内容」 a" in lines["x"]
        assert lines["a"].startswith("- [決定・未確認・終わったかは要確認] ") and lines["x"].startswith("- [決定・未確認] ")


@pytest.mark.parametrize("kind", ["maybe_changed", "check_ended"])
def test_a_decision_that_may_have_ended_never_looks_simply_decided(kind):
    """状態だけを見る人にも、もう変わっているかもしれないことが分かる。終わった項目と、ほかの印には付けない。"""
    notes = [{"type": kind, "event": "b", "linked": True}]
    for state, label in cand.STATE_LABELS.items():
        assert cand._standing(cand.READING, label, notes) == f"{label}・未確認" + "・終わったかは要確認" * (state == D)
    assert cand._standing(cand.LEDGER, "有効", notes) == "登録済み（有効）"
    others = [{"type": name, "event": "b", "linked": True} for name in cand.NOTE_LABELS if name not in ("maybe_changed", "check_ended", "related_decision")]
    assert cand._standing(cand.READING, "決定", others) == "決定・未確認"


def test_the_history_is_the_item_and_what_it_is_directly_related_to():
    state = compute([ev("a", 1, "decide"), ev("a2", 1.5, "affirm", ["a"]), ev("b", 2, "raise", ["a"]), ev("b2", 2.5, "defer", ["b"]),
                     ev("c", 3, "decide", ["b"]), ev("d", 4, "decide", ["c"]), ev("e", 5, "decide", ["d"])])
    assert state.history("a") == state.history("a2") == {"a", "a2", "b", "b2"}  # 関係の先の関係（c, d, e）は、たどらない
    assert state.history("c") == {"b", "b2", "c", "d"} and state.history("e") == {"d", "e"}


# --- 登録済みの判断 ---


def test_registered_decisions_follow_their_log(place):
    place.decide("保存期間は30日", "2026-12-01T00:00:00+00:00", 1)
    place.decide("色は赤", "2026-12-02T00:00:00+00:00", 2)
    place.decide("保存期間は90日", "2026-12-03T00:00:00+00:00", 3, status="pending")
    dm.append_events(place.decisions, [{"event": "change", "change_id": "dc004", "operation": "replace", "target_decision_id": "d001",
                                        "new_decision_id": "d003", "mode": "confirmed", "timestamp": "2026-12-05T00:00:00+00:00"}])
    dm.append_events(place.decisions, [{"event": "change", "change_id": "dc005", "operation": "end", "target_decision_id": "d002",
                                        "mode": "confirmed", "timestamp": "2026-12-06T00:00:00+00:00"}])
    talk = Talk()
    talk.turn("始めます")
    book = place.load(talk).book()

    def states(day):
        return {k: (t.state, t.by) for k, t in book.state(day and BASE + timedelta(days=day - 1))[1].topics.items()}
    assert states(4) == {"d001": (D, None), "d002": (D, None), "d003": (O, None)}  # 確認待ちは、決定として扱わない
    assert states(5) == {"d001": (C, "d003"), "d002": (D, None), "d003": (D, None)}
    assert states(None) == {"d001": (C, "d003"), "d002": (W, None), "d003": (D, None)}
    assert "会話で触れていない登録済みの判断 3 件" in place.cli("list")[1]


def test_registered_decisions_show_the_conversation_and_stay_unchanged(place):
    place.decide("書き手は対話の CLI の1つだけにする。", number=7)
    talk = Talk()
    talk.turn("d007は変えないでおきます")
    talk.turn("書き手はストアごとに1つとする案を検討してください")
    talk.turn("その案は、次の版で改めて判断します")
    talk.turn("d007はこのまま続けてください")
    place.load(talk)
    before = tree(place.folder / "memory")
    place.run(Reader({
        "d007は変えないでおきます": [{"event": "affirm", "follows": ["d007"]}], "d007はこのまま続けてください": [{"event": "affirm", "follows": ["d007"]}],
        "書き手はストアごとに1つとする案を検討してください": [{"event": "raise", "follows": ["d007"]}],
        "その案は、次の版で改めて判断します": [{"event": "defer", "follows": ["書き手はストアごとに1つとする案を検討してください"],
                                "when": {"n": 5, "quote": "次の版で"}}]}))
    text = place.cli("list")[1]
    assert re.search(r"^## 登録済みの判断（判断のログ）のうち、会話で触れたもの 1 件（有効 1）\nd007「書き手は対話の CLI の1つだけにする。」\n"
                     r"  登録済み（有効）\n  会話の読み取り（AI。人の確認なし）：\n    維持：.+「d007は変えないでおきます」 ex-.+\n"
                     r"    関係する検討中・保留の項目 \[保留・未確認\]：.+「書き手はストアごとに1つとする案を検討してください」 ex-.+\n"
                     r"      保留：.+「その案は、次の版で改めて判断します」 ex-.+  時期「次の版で」\n    維持：.+「d007はこのまま続けてください」 ex-", text, re.M)
    assert re.search(r"\n- \[保留・未確認\] .+「書き手はストアごとに1つとする案を検討してください」 ex-.+\n  関係する登録済みの判断：d007\n  保留：",
                     text.split("## AI の読み取り：")[1]) and tree(place.folder / "memory") == before
    shown = place.json("show", "d007")
    assert [e["event"] for e in shown["history"] if not e["registered"]] == ["affirm", "raise", "defer", "affirm"]
    listed = place.json("list")
    plan = next(t for t in listed["topics"] if t["state"] == F)
    assert set(plan["history"]) == {e["id"] for e in listed["events"]} and len(listed["events"]) == 5  # 維持・保留も含めて、全部ある
    deferred = shown["history"][3]
    assert deferred["when"]["quote"] == "次の版で" and place.json("show", deferred["id"])["topics"][0]["state"] == F


@pytest.mark.parametrize("event, label", [("change", "変更の候補"), ("withdraw", "取り消しの候補")])
def test_a_change_of_a_registered_decision_is_only_a_candidate(place, event, label):
    place.decide("保存期間は30日")
    talk = Talk()
    talk.turn("保存期間の方針は変えます")
    talk.later("2026-12-19T00:00").turn("変えるのは次の版にします")
    place.load(talk)
    before = tree(place.folder / "memory")
    place.run(Reader({"保存期間の方針は変えます": [{"event": event, "follows": ["d001"]}],
                      "変えるのは次の版にします": [{"event": "defer", "follows": ["d001", "保存期間の方針は変えます"]}]}))
    found = {t["id"]: t for t in place.json("list")["topics"]}
    kept = found.pop("d001")
    assert (kept["origin"], kept["statement"], kept["state"], kept["state_label"], kept["by"]) == (cand.LEDGER, "保存期間は30日", D, "有効", None)
    (key, plan), = found.items()
    assert (plan["origin"], plan["state"], plan["registered"]) == (cand.READING, F, None) and kept["notes"] == [{
        "type": "candidate", "event": key, "linked": False, "items": [key], "state": "保留・未確認",
        "then": [{"type": "defer", "event": plan["events"][1], "linked": False}]}]
    text = place.cli("list")[1]
    assert re.search(rf"d001「保存期間は30日」\n  登録済み（有効）\n  会話の読み取り（AI。人の確認なし）：\n    {label} \[保留・未確認\]：.+「保存期間の方針は変えます」.+\n"
                     r"      保留：.+「変えるのは次の版にします」", text)
    earlier = ("--as-of", "2026-12-18T12:00+00:00")
    assert place.states(*earlier) == {"保存期間は30日": D, "保存期間の方針は変えます": P} and "- [変更の候補・未確認] " in place.cli("list", *earlier)[1]
    assert set(place.states("--state", "変更の候補", *earlier)) == {"保存期間の方針は変えます"}
    assert dm.load_state(place.decisions)["decisions"]["d001"]["status"] == "active" and tree(place.folder / "memory") == before
    assert next(e for e in place.json("list")["events"] if e["registered"])["recorded_at"] == "2026-12-01T00:00:00+00:00"
    shown = place.cli("show", plan["events"][1])[1]
    assert "会話での状態：保留・未確認（" in shown and "経緯（「登録済み」のほかは AI の読み取りで、未確認）：\n  2026-12-01 " in shown


def test_a_change_read_as_a_decision_is_still_seen_under_the_registered_one(place):
    """AI が変更を「決定」と読み違えても、関係があると答えていれば、登録済みの判断の下に出る。"""
    place.decide("保存期間は30日")
    talk = Talk()
    talk.turn("保存期間は90日にします")
    place.load(talk).run(Reader({"保存期間は90日にします": [{}]}, [("90日にします", "保存期間は30日", "related")]))
    assert re.search(r"  登録済み（有効）\n  会話の読み取り（AI。人の確認なし）：\n"
                     r"    関係する発言 \[決定・未確認\]：.+「保存期間は90日にします」 ex-[0-9a-f.]+（AI のつなぎによる）\n", place.cli("list")[1])


def test_an_item_sharing_a_statement_with_a_registered_decision_is_shown_with_its_text(place):
    """1つの維持が、登録済みの判断と会話の項目の両方に入っても、項目の文と日時は、登録済みの判断の下に出る（ID だけにしない）。"""
    place.decide("保存期間は30日")
    talk = Talk()
    talk.turn("写しの保存期間も30日にします")
    talk.turn("保存期間は、どちらもこのまま続けます")
    place.load(talk).run(Reader({"写しの保存期間も30日にします": [{"follows": ["d001"]}],
                                 "保存期間は、どちらもこのまま続けます": [{"event": "affirm", "follows": ["d001", "写しの保存期間も30日にします"]}]}))
    assert re.search(r"  登録済み（有効）\n  会話の読み取り（AI。人の確認なし）：\n"
                     r"    関係する発言 \[決定・未確認\]：\d{4}-\d\d-\d\d \d\d:\d\d「写しの保存期間も30日にします」 (ex-[0-9a-f.]+)\n"
                     r"    維持：.+「保存期間は、どちらもこのまま続けます」 ex-[0-9a-f.]+（\1 にもあります）\n", place.cli("list")[1])


def test_a_mark_of_a_reading_is_not_a_mark_of_the_registered_decision(place):
    place.decide("保存期間は30日")
    talk = Talk()
    talk.turn("保存期間は30日に決めます。90日は検討の候補から外します")
    place.load(talk).run(Reader({"保存期間は30日に決めます": [{}]}, [("30日に決めます", "保存期間は30日", "same")]))
    data = place.json("list")
    assert [(t["id"], len(t["events"]), t["flags"]) for t in data["topics"]] == [("d001", 2, [])]
    assert ["maybe_open" in e["flags"] for e in data["events"] if not e["registered"]] == [True]


def test_what_ended_in_the_log_is_shown_as_the_log_says(place):
    place.decide("保存期間は30日", "2026-12-01T00:00:00+00:00", 1)
    place.decide("保存期間は90日", "2026-12-03T00:00:00+00:00", 2, status="pending")
    dm.append_events(place.decisions, [{"event": "change", "change_id": "dc003", "operation": "replace", "target_decision_id": "d001",
                                        "new_decision_id": "d002", "mode": "confirmed", "timestamp": "2026-12-05T00:00:00+00:00"}])
    talk = Talk()
    talk.turn("保存期間は90日と決めたとおりです")
    talk.turn("保存期間は30日のまま続けます")
    place.load(talk).run(Reader({"保存期間は90日と決めたとおりです": [{"event": "affirm", "follows": ["d002"]}],
                                 "保存期間は30日のまま続けます": [{"event": "affirm", "follows": ["d001"]}]}))
    text = place.cli("list")[1]
    assert "## 登録済みの判断（判断のログ）のうち、会話で触れたもの 2 件（有効 1・置き換え済み 1）" in text
    assert "（AI が別の件を結び間違えたかもしれないため）：①〜③に 0 件。" in text  # 判断のログで終わったものは、数えない
    assert re.search(r"d001「保存期間は30日」\n  登録済み（置き換え済み） → d002「保存期間は90日」\n  会話の読み取り（AI。人の確認なし）：\n"
                     r"    \[印\] 終わった項目への発言がある \[決定・未確認\]：.+「保存期間は30日のまま続けます」", text)
    assert "登録済みの判断 d002 についての発言" in place.cli("show", place.json("list")["topics"][0]["events"][1])[1]


# --- 再実行・強制終了・同時起動 ---


def several():
    """2つのセッション。抽出2回と、つなぎ1回になる。"""
    first, second = Talk(), Talk(S2, "2026-12-19T00:00")
    first.turn("保存期間は90日にする案を検討してください")
    first.turn("色は青にします")
    second.turn("保存期間は90日で確定します")
    return first, second


READS = {"保存期間は90日にする案を検討してください": [{"event": "raise"}], "色は青にします": [{}], "保存期間は90日で確定します": [{}]}
LINKS = [("検討してください", "確定します", "related")]
EXPECTED = {"保存期間は90日にする案を検討してください": S, "色は青にします": D, "保存期間は90日で確定します": D}

CRASH = """
import os, sys
sys.path[:0] = [sys.argv[1]]
from ai_context_memory import candidates, intake
from test_candidates import LINKS, READS, Reader
step, position, reader, left = int(sys.argv[2]), sys.argv[3], Reader(READS, LINKS), [int(sys.argv[2])]
def ask(*args):
    if position == "calling" and len(reader.inputs) + 1 == step:
        os._exit(9)
    return reader(*args)
publish = intake._publish_exclusive
def crash(temporary, final):
    left[0] -= 1
    if left[0] == 0 and position == "before":
        os._exit(9)
    publish(temporary, final)
    if left[0] == 0 and position == "after":
        os._exit(9)
intake._publish_exclusive = crash
sys.exit(candidates.main(sys.argv[4:], open(os.devnull, "w", encoding="utf-8"), ask))
"""


@pytest.mark.parametrize("position", ["calling", "before", "after"])
@pytest.mark.parametrize("step", [1, 2, 3])  # 抽出、抽出、つなぎ
def test_a_killed_run_is_completed_without_gaps_or_doubles(place, tmp_path, step, position):  # noqa: F811
    place.load(*several())
    options = ["--store", place.store, "--devlog", place.devlog, "--decisions", place.decisions, "--project", PROJECT]
    done = subprocess.run([sys.executable, "-c", CRASH, str(Path(__file__).parent), str(step), position, *map(str, options), "run", "--apply",
                           "--max-calls", "9"], env={**os.environ, "PYTHONPATH": str(SRC)}, timeout=60)
    saved = step if position == "after" else step - 1
    assert done.returncode == 9 and len(place.records() if saved else []) == saved
    assert place.cli("verify")[0] == 0  # 書きかけが、完了した記録として残っていない
    reader = Reader(READS, LINKS)
    assert place.run(reader)[0] == 0 and len(reader.inputs) == 3 - saved  # 止まったプロセスのロックは残らない
    assert place.states() == EXPECTED and len(place.records()) == 3
    checked = place.json("verify")
    assert checked["errors"] == [] and checked["temporary_files"] == (1 if position == "before" else 0)
    clean = Place(tmp_path / "clean") if (tmp_path / "clean").mkdir() is None else None
    clean.load(*several()).run(Reader(READS, LINKS))
    assert clean.json("list")["topics"] == place.json("list")["topics"]  # 一度で終えたときと同じ


def test_running_again_calls_nothing_and_changes_nothing(place):
    place.load(*several()).run(Reader(READS, LINKS))
    before, listed = tree(place.store / cand.CALLS_DIR), place.cli("list")
    code, text = place.run(never)
    assert code == 0 and "AI の呼び出し 0 回" in text and tree(place.store / cand.CALLS_DIR) == before and place.cli("list") == listed


def test_only_one_run_at_a_time(place, capsys):
    place.load(*several())
    with cand.FileLock(place.store / cand.LOCK_FILE):
        assert place.run(never)[0] == 1 and "ロック" in capsys.readouterr().err
        assert place.cli("list")[0] == 2  # 読むだけのものは止めない
    assert not (place.store / cand.CALLS_DIR).exists()


def test_run_needs_an_explicit_number_of_calls(place, capsys):
    place.load(*several())
    for args in (("run",), ("run", "--apply"), ("run", "--max-calls", "3")):
        assert place.cli(*args)[0] == 1 and "--max-calls" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        place.cli("run", "--apply", "--max-calls", "0")
    reader = Reader(READS, LINKS)
    for total in (1, 2, 3):
        code, text = place.run(reader, calls=1)
        assert len(reader.inputs) == total and ("回数の上限（1 回）" in text, code) == ((True, 2) if total < 3 else (False, 0))
    assert place.states() == EXPECTED


@pytest.mark.parametrize("kind", ["not_logged_in", "exit_error", "not_found", "launch_failed"])
def test_a_call_that_cannot_be_made_stops_without_a_record(place, kind):
    place.load(*several())
    reader = Reader(READS, LINKS)
    answers = iter([reader, fails(kind, "利用枠の上限です")])
    code, text = place.run(lambda *args: next(answers)(*args))
    assert code == 1 and "AI を呼び出せないため止めました" in text and "利用枠の上限です" in text and len(place.records()) == 1
    status = place.json("status")
    assert (status["read"], status["unread"], status["failed"]) == (2, 1, 0)
    assert place.run(reader)[0] == 0 and place.states() == EXPECTED  # 後で、続きから


@pytest.mark.parametrize("kind", ["timeout", "no_text"])
def test_a_timeout_is_recorded_and_the_rest_is_read(place, kind):
    place.load(*several())
    answers = iter([fails(kind), *[Reader(READS, LINKS)] * 5])
    code, _ = place.run(lambda *args: next(answers)(*args))
    assert code == 1 and place.json("status")["failed"] == 2 and place.states() == {"保存期間は90日で確定します": D}
    assert [r["error_kind"] for r in place.records() if r["status"] == "failed"] == [kind]


def test_a_failed_link_is_reported_and_retried_only_when_asked(place):
    place.load(*several())
    reader = Reader(READS, LINKS)
    code, _ = place.run(lambda process, *rest: reader(process, *rest) if process == "extract" else ("だめ", None, CALL_LOG))
    status = place.json("status")
    assert code == 1 and (status["failed"], status["failed_links"], status["calls"]["link"]) == (0, 3, {"failed": 1})
    assert place.states()["保存期間は90日にする案を検討してください"] == O and place.run(never)[0] == 1
    assert place.run(reader, "--retry-failed")[0] == 0 and place.states() == EXPECTED


def test_nothing_outside_the_candidate_store_is_written(place):
    place.decide("保存期間は30日")
    place.load(*several())
    outside = {name: tree(place.folder / name) for name in ("logs", "devlog", "memory")}
    reader = Reader(READS, LINKS)
    place.cli("plan")
    assert not (place.store / cand.CALLS_DIR).exists() and not (place.store / cand.LOCK_FILE).exists()  # plan は何も書かない
    place.run(reader)
    key = place.json("list")["topics"][0]["id"]
    kept = tree(place.store)
    for args in (("plan",), ("status",), ("list",), ("list", "--as-of", "2026-12-18"), ("show", key), ("verify",)):
        for form in ((), ("--json",)):
            assert place.cli(*args, *form)[0] == 0
    assert tree(place.store) == kept and {name: tree(place.folder / name) for name in outside} == outside
    assert sorted(p.name for p in place.store.iterdir()) == ["calls", cand.CONFIG_FILE, cand.LOCK_FILE, "tmp"]


# --- 宛先違い・再送・引用された会話 ---


def test_a_misdirected_message_found_later_is_set_aside(place):
    place.decide("保存期間は30日")
    talk = Talk()
    talk.turn("保存期間の方針はやめます")
    place.load(talk)
    reader = Reader({"保存期間の方針はやめます": [{"event": "withdraw", "follows": ["d001"]}]},
                    misdirected=[("保存期間の方針はやめます", "さっきのは別のシステム宛てでした")])
    place.run(reader)
    assert place.states() == {"保存期間は30日": D, "保存期間の方針はやめます": P}
    talk.later("2026-12-18T09:00").turn("さっきのは別のシステム宛てでした")
    place.load(talk)
    records = tree(place.store / cand.CALLS_DIR)
    assert place.run(reader)[0] == 0
    topics = {t["statement"]: t for t in place.json("list")["topics"]}
    assert set(topics) == {"保存期間の方針はやめます"} and topics["保存期間の方針はやめます"]["state"] == M  # 取り消しの候補は無かったことになる
    assert records.items() <= tree(place.store / cand.CALLS_DIR).items()  # 前の記録は、そのまま残る
    assert place.states("--as-of", "2026-12-18T08:00+00:00") == {"保存期間は30日": D, "保存期間の方針はやめます": P}  # 分かる前の時点では、分からない
    place.decisions.write_bytes(b"")
    assert place.book().unlinked() == []  # つなぐ相手が宛先違いのものだけなら、未処理にしない
    text = place.cli("show", topics["保存期間の方針はやめます"]["id"])[1]
    assert "宛先違いと分かった所：さっきのは別のシステム宛てでした" in text


@pytest.mark.parametrize("report", [
    {"n": 1, "evidence": {"n": 3, "quote": "無い文"}}, {"n": 3, "evidence": {"n": 1, "quote": "保存期間は90日にします"}},
    {"n": 2, "evidence": {"n": 3, "quote": "推奨どおり"}}, {"n": 0, "evidence": {"n": 3, "quote": "推奨どおり"}}])
def test_a_misdirected_report_needs_a_later_quote(place, report):
    found = reading(place, [item()], misdirected=[report])
    assert found.misdirected == [] and found.refused == 1 and place.states() == {"保存期間は90日にする。": D}
    assert "使わなかった、宛先違いの報告 1 件" in place.cli("status")[1]


def test_the_same_text_sent_again_is_joined_by_python(place):
    text = "保存期間は90日にします。\n色は青にしてください。\n推奨どおり承認します。"
    talks = [Talk(k, f"2026-12-{18 + n}T00:00") for n, k in enumerate((S1, S2, S3))]
    talks[0].turn(text, "別のプロジェクトの文だと思われます")
    talks[1].turn("<pasted_content id=\"1\">\n" + text + "\n</pasted_content>")
    talks[2].turn(text)
    reader = Reader({"保存期間は90日にします。\n色は青にしてください。": [{"statement": "90日・青"}], "推奨どおり承認します": [{"statement": "推奨案"}]},
                    misdirected=[("保存期間は90日にします", "別のプロジェクトの文だと思われます")])
    place.load(*talks).run(reader)
    data = place.json("list")
    # 最初の所は宛先違い。残りの2か所は1つにまとまる。短い承認は、直前の案しだいで意味が違うので、まとめない
    assert sorted((t["statement"], t["state"], len(t["events"])) for t in data["topics"]) == [
        ("90日・青", D, 2), ("90日・青", M, 1), ("推奨案", D, 1), ("推奨案", D, 1), ("推奨案", M, 1)]
    listed = place.cli("list")[1]  # Python がまとめたものは、AI が「同じ」としたものと分けて示す
    assert listed.count("\n  同じ文を再送した決定（人は未確認）：") == 1 and "AI が同じ内容とした" not in listed and all("same_text" in t["flags"] for t in data["topics"])


def test_what_is_the_same_as_a_copy_is_the_same_as_the_first_one(place):
    talks = [Talk(k, f"2026-12-{18 + n}T00:00") for n, k in enumerate((S1, S2, S3))]
    words = [*["古い記録は消さないことに決めました"] * 2, "古い記録を消さないことを原則とします"]
    for talk, word in zip(talks, words):
        talk.turn(word)
    reader = Reader({word: [{}] for word in words})
    reader.link = lambda text: {"links": [{"a": "N3", "b": "N2", "relation": "same"}]}  # 2回目に送られた同じ文とだけ、同じとされた
    place.load(*talks).run(reader)
    topic, = place.json("list")["topics"]
    assert [n["type"] for n in topic["notes"]] == ["same"] * 2 and topic["statement"] == words[0]


def test_two_decisions_in_one_line_are_never_joined_with_each_other(place):
    text = "保存期間は90日とし、表示の色は青とすることに決めました。"
    talks = [Talk(k, f"2026-12-{18 + n}T00:00") for n, k in enumerate((S1, S2))]
    for talk in talks:
        talk.turn(text)
    place.load(*talks).run(Reader({text: [{"statement": "90日にする"}, {"statement": "青にする"}]}))
    assert sorted(t["statement"] for t in place.json("list")["topics"]) == ["90日にする"] * 2 + ["青にする"] * 2


def test_joining_does_not_grow_when_the_book_is_read_again(place):
    talks = [Talk(k, f"2026-12-{18 + n}T00:00") for n, k in enumerate((S1, S2))]
    for talk in talks:
        talk.turn("保存期間は90日にすることに決めました")
    place.load(*talks).run(Reader({"保存期間は90日にすることに決めました": [{}]}))
    book = place.book()
    first = book.state()
    for _ in range(3):
        book.refresh()
    assert book.state() == first and [len(e.same) for e in book.events.values()] == [0, 1]


def test_a_quoted_conversation_can_be_left_out(place):
    talk = Talk()
    talk.turn("別の AI との会話です。\n> 利用者: 保存期間は30日に決定します\n> AI: 登録しました")
    place.load(talk)
    assert place.run(says({"items": [], "skipped": [{"n": 1, "why": "quote"}], "misdirected": []}))[0] == 0
    assert place.states() == {} and place.json("status")["untouched"] == []


# --- 読み直し ---


def test_a_new_version_is_used_only_after_reading_again(place):
    talk = Talk()
    talk.turn("保存期間は90日にする案があります" * 3)
    talk.turn("色は青にします")
    place.load(talk).configure(max_chars=60)
    old = Reader({"保存期間は90日にする案があります": [{"statement": "90日にする"}], "色は青にします": [{}]})
    place.run(old)
    first = {t["statement"]: t["id"] for t in place.json("list")["topics"]}
    place.configure(model="model-b", max_chars=60)
    assert place.run(never)[0] == 0 and place.segments() == []  # 版が変わっても、自動では読み直さない
    new = Reader({"保存期間は90日にする案があります": [{"event": "raise", "statement": "90日を検討する"}]})
    place.run(new, "--redo", calls=1)  # 途中で止めたら、前の読み取りのまま（混ぜない）
    assert place.states() == {"90日にする": D, "色は青にします": D} and "読み直しの途中のセッション 1 件（前の読み取りを使っています。続きは run --redo" in place.cli("status")[1]
    assert "後の読み直し" in place.cli("show", first["90日にする"])[1]
    code, _ = place.run(new, "--redo")
    assert code == 0 and new.count("extract") == 2 and place.states() == {"90日を検討する": O}  # 読み終えたら、まとめて切り替わる
    shown = place.cli("show", place.json("list")["topics"][0]["id"])[1]
    assert "以前の認識" in shown and "決定「90日にする」" in shown
    gone = place.cli("show", first["色は青にします"])[1]  # 以前の ID でも見られる
    assert "いまは使っていない読み取り" in gone and "対応するものはありません" in gone
    assert place.run(never, "--redo")[0] == 0 and place.cli("verify")[0] == 0  # 同じ版では、読み直さない


def test_a_failed_part_of_reading_again_keeps_the_old_reading(place):
    talk = Talk()
    talk.turn("保存期間は90日にします" * 5)
    talk.turn("色は青にします")
    place.load(talk).configure(max_chars=60)
    place.run(Reader({"保存期間は90日にします": [{}], "色は青にします": [{}]}))
    place.configure(effort="low", max_chars=60)
    new = Reader({"保存期間は90日にします": [{"statement": "新しい読み取り"}]})
    answers = iter([new, says("だめ"), *[new] * 5])
    code, _ = place.run(lambda *args: next(answers)(*args), "--redo")
    assert code == 1 and place.states() == {"保存期間は90日にします": D, "色は青にします": D}
    place.run(new, "--redo", "--retry-failed")
    assert place.states() == {"新しい読み取り": D}


def test_messages_added_while_reading_again_are_not_lost(place):
    talk = Talk()
    talk.turn("保存期間は90日にします" * 5)
    talk.turn("色は青にします")
    place.load(talk).configure(max_chars=60)
    reader = Reader({"保存期間は90日にします": [{}], "色は青にします": [{}], "字は大きくします": [{}]})
    place.run(reader)
    place.configure(model="model-b", max_chars=60)
    place.run(reader, "--redo", calls=1)
    talk.turn("字は大きくします")
    place.load(talk).run(reader)  # 読み直しを続けずに、新しい分だけを読む
    assert set(place.states()) == {"保存期間は90日にします", "色は青にします", "字は大きくします"}
    assert place.run(reader, "--redo")[0] == 0 and set(place.states()) == {"保存期間は90日にします", "色は青にします", "字は大きくします"}
    assert {e.call for e in place.book().events.values()} == {r["call_id"] for r in place.records() if r["generation"] == 2 and r["process"] == "extract"}


def test_an_unfinished_new_linking_keeps_the_old_links_and_is_reported(place):
    place.load(*several()).run(Reader(READS, LINKS))
    book = place.book()
    size = len(cand.link_input(list(book.events.values()), [], book.ledger.at()))
    place.configure(link={"model": "model-c", "max_chars": size - 1})  # 1回では入りきらない
    code, text = place.run(Reader(READS), "--redo", calls=1)
    assert code == 2 and "つなぎの読み直しが途中です" in text and place.states() == EXPECTED
    assert "つなぎの読み直しが途中です" in place.cli("list")[1] and place.run(never)[0] == 2  # --redo が無ければ、続けない
    code, text = place.run(Reader(READS), "--redo")
    assert code == 0 and "途中です" not in text and place.states()["保存期間は90日にする案を検討してください"] == O


def test_links_are_made_again_for_new_readings_and_new_versions(place):
    place.load(*several()).run(Reader(READS, LINKS))
    place.configure(link={"model": "model-c"})
    assert place.run(never)[0] == 0 and place.states() == EXPECTED
    assert place.run(Reader(READS), "--redo")[0] == 0  # つなぎだけを読み直す。今度は結ばなかった
    assert place.states()["保存期間は90日にする案を検討してください"] == O
    assert [r["process"] for r in place.records()].count("extract") == 2 and place.cli("verify")[0] == 0
    place.configure(link={"model": "model-c"}, model="model-d")
    reader = Reader(READS, LINKS)
    assert place.run(reader, "--redo")[0] == 0 and place.states() == EXPECTED and place.cli("verify")[0] == 0
    assert (reader.count("extract"), reader.count("link")) == (2, 1)  # 読み直したできごとは、もう一度つなぐ


# --- つなぎ ---


def test_link_names_and_relations_are_checked(place):
    place.decide("保存期間は30日")
    place.decide("色は赤", number=2)
    talk = Talk()
    talk.turn("保存期間は90日にすることに決めました")
    talk.turn("判断の経緯を残すことを目的に加えます")
    place.load(talk)
    items = [item(quote="保存期間は90日にすることに決めました"), item(2, "判断の経緯を残すことを目的に加えます", 3, kind="purpose", level="project")]

    def links(*pairs):
        place.run(says({"items": items}, [{"a": a, "b": b, "relation": r} for a, b, r in pairs]), "--retry-failed")
        return place.book()
    book = links(("N1", "d001", "adds"), ("d001", "d002", "same"), ("N1", "N1", "same"), ("N1", "T1", "same"), ("N9", "N1", "same"),
                 ("N1", "N2", "same"), ("N2", "d001", "related"), ("N2", "d002", "related"), ("N2", "d002", "same"))
    assert book.dropped_pairs == 7 and [(late.split(".")[1], early, r) for late, early, r in book.edges] == [("2", "d001", "related")]
    assert "使えなかったつなぎの組 7 件" in place.cli("list")[1]
    assert place.states()["保存期間は30日"] == D  # 判断と目的の組では、状態は変わらない


def test_what_a_link_did_is_shown_with_every_statement(place):
    place.decide("保存期間は30日とする。")
    first, second = several()
    third = Talk(S3, "2026-12-20T00:00")
    for word in ("保存期間を60日に変更します", "色は赤に変更します", "保存期間は90日と決めています"):
        third.turn(word)
    place.load(first, second, third).run(Reader(
        {**READS, "保存期間を60日に変更します": [{"event": "change"}], "色は赤に変更します": [{"event": "change"}], "保存期間は90日と決めています": [{}]},
        [*LINKS, ("60日に変更します", "30日とする", "related"), ("赤に変更します", "青にします", "related"), ("決めています", "確定します", "same")]))
    text, link = place.cli("list")[1], "（AI のつなぎによる）"
    for lines in (
            r"d001「保存期間は30日とする。」\n  登録済み（有効）\n  会話の読み取り（AI。人の確認なし）：\n    変更の候補 \[変更の候補・未確認\]：.+「保存期間を60日に変更します」 ex-",
            r"- \[決定・未確認・終わったかは要確認\] .+「色は青にします」.+\n  \[印\] この決定を受けた「変更」がある。この決定が終わったかは要確認 \[決定・未確認\]：.+「色は赤に変更します」 ex-",
            r"- \[決定・未確認\] .+「色は赤に変更します」.+\n  \[印\] この項目が変えたとされた、前の決定。終わったかは要確認 \[決定・未確認・終わったかは要確認\]：.+「色は青にします」 ex-",
            r"- \[検討中・未確認・関係する決定あり\] .+検討してください」.+\n  関係する決定（決まったかは要確認） \[決定・未確認\]：.+「保存期間は90日で確定します」 ex-",
            r"- \[決定・未確認\] .+「保存期間は90日で確定します」.+\n  AI が同じ内容とした決定（人は未確認）：.+「保存期間は90日と決めています」 ex-"):
        assert re.search(lines + rf"[0-9a-f.]+{link}\n", text), lines
    data = place.json("list")
    assert len(data["topics"]) == 6 and {e["id"] for e in data["events"]} == {k for t in data["topics"] for k in t["events"]}
    shown = {t["statement"]: place.cli("show", t["id"])[1] for t in data["topics"] if t["statement"].startswith("色は")}
    assert "  会話での状態：決定・未確認・終わったかは要確認（" in shown["色は青にします"] and "  会話での状態：決定・未確認（" in shown["色は赤に変更します"]


def test_a_message_linked_to_the_wrong_items_changes_only_the_shown_states(place):
    """別の件をいくつも述べた1つの発言を、AI が前の項目に結び間違えたとき。承認済みの記憶・元の候補・出典・確認の対象は残り、AI の認識だと分かる。"""
    place.decide("保存期間は30日とする。")
    keep, goal, plan, idea = "会話の引用は外部へ送りません", "全体の目的は判断を忘れないことです", "保存期間の方針は変えます", "配色の案を考えてください"
    first = Talk()
    for word in (keep, goal, plan, idea):
        first.turn(word)
    place.load(first).run(Reader({keep: [{"nature": "durable"}], goal: [{"kind": "purpose", "level": "project"}],
                                  plan: [{"event": "change", "follows": ["d001"]}], idea: [{"event": "raise"}]}))
    memory, was, lines = tree(place.folder / "memory"), place.json("list"), place.cli("list")[1].split("\n")
    stop, drop, refuse, later = "資料作りはやめます", "図の作成はやめます", "赤い見出しは採りません", "表の並べ替えは後で決めます"
    second = Talk(S2, "2026-12-19T00:00")
    second.turn("。".join((stop, drop, refuse, later)))
    place.load(second).run(Reader(
        {stop: [{"event": "withdraw"}], drop: [{"event": "withdraw", "kind": "purpose", "level": "task"}], refuse: [{"event": "decline"}], later: [{"event": "defer"}]},
        [(stop, keep, "related"), (drop, goal, "replaces"), (refuse, plan, "related"), (later, idea, "related")]))
    now, text = place.json("list"), place.cli("list")[1]
    old, new = ({t["statement"]: t for t in data["topics"]} for data in (was, now))
    ids = {e["statement"]: e["id"] for e in now["events"]}
    assert tree(place.folder / "memory") == memory and old.keys() == new.keys()  # 承認済みの記憶は変わらない。前からある項目は、消えない
    assert all(old["保存期間は30日とする。"][k] == new["保存期間は30日とする。"][k] for k in ("origin", "statement", "state", "state_label", "by", "registered"))
    assert [e for e in now["events"] if e["at"] < "2026-12-19"] == was["events"]  # 元の候補と、引用・発言の ID・日時
    for word, by, state, label, stage in ((keep, stop, W, "取り消し", 2), (goal, drop, W, "取り消し", 1), (plan, refuse, X, "却下", 1), (idea, later, F, "保留", 4)):
        assert (new[word]["state"], new[word]["by"], new[word]["linked"], new[word]["origin"]) == (state, ids[by], True, cand.READING)
        assert old[word]["stage"] == new[word]["stage"] == stage and old[word]["by"] is None  # 確認の対象から外れない
        assert re.search(rf"\n- \[{label}・未確認\] {'①②③④'[stage - 1]} 2026-12-18 .+「{word}」 {ids[word]}\n(  関係する登録済みの判断：d001\n)?"
                         rf"  {label}：2026-12-19 .+「{by}」 {ids[by]}（AI のつなぎによる）\n", text)
        assert re.search(rf"・.+：「{word}」\n(.+\n)+  会話での状態：{label}・未確認（{ids[word]}）AI のつなぎによる\n(.*\n)+  2026-12-19 .+ {label}「{by}」", place.cli("show", ids[word])[1])
    note = "ほかの発言で「取り消し」「却下」「保留」になった項目は、段を下げません（AI が別の件を結び間違えたかもしれないため）：①〜③に {}。はじめからそう読まれた項目は④です"
    stages = [line for line in lines if line.startswith("①〜④は確認の段")]
    assert note.format("0 件") in lines and len(stages) == 1 and f"\n{stages[0]}\n{note.format('3 件')}\n" in text  # 段の件数は、前と同じ
    for states in ("決定", "検討中,保留", "取り消し,却下"):  # 絞り込んだ一覧でも、変わった項目があることは分かる
        assert "\n" + note.format("3 件（絞り込みで出していないものを含む）") + "\n" in place.cli("list", "--state", states)[1]
    earlier = ("--as-of", "2026-12-18")
    assert place.states(*earlier) == {"保存期間は30日とする。": D, keep: D, goal: D, plan: P, idea: O}
    assert "\n" + note.format("0 件（絞り込みで出していないものを含む）") + "\n" in place.cli("list", "--state", "決定", *earlier)[1]


def test_every_reading_is_listed_with_its_text_and_id(place):
    """項目に入った発言も、件数だけにしない。1つの発言から読み取った別の判断は、関係があるとされても、別の項目にする。"""
    place.decide("原始記録を残す。")
    place.decide("記録を書き換えない。", number=2)
    first, second = Talk(), Talk(S2, "2026-12-19T00:00")
    first.turn("記憶は勝手に変えないことにします。推測と事実は分けます。")
    first.turn("画面の案を検討してください")
    first.turn("画面の案は後にします")
    second.turn("原始記録は残し、書き換えもしません")
    second.turn("画面の案は、まだ後のままです")
    place.load(first, second).run(Reader(
        {"記憶は勝手に変えないことにします": [{}], "推測と事実は分けます": [{"event": "affirm", "follows": ["記憶は勝手に変えないことにします"]}],
         "画面の案を検討してください": [{"event": "raise"}], "画面の案は後にします": [{"event": "defer", "follows": ["画面の案を検討してください"]}],
         "原始記録は残し、書き換えもしません": [{}], "画面の案は、まだ後のままです": [{"event": "affirm"}]},
        [("書き換えもしません", "原始記録を残す。", "same"), ("書き換えもしません", "記録を書き換えない。", "same"), ("まだ後のまま", "検討してください", "same")]))
    data, text = place.json("list"), place.cli("list")[1]
    assert all(f"「{e['statement']}」 {e['id']}" in text for e in data["events"] if not e["registered"]) and len(data["events"]) == 8
    assert place.states() == {"原始記録を残す。": D, "記録を書き換えない。": D, "記憶は勝手に変えないことにします": D, "推測と事実は分けます": D,
                              "画面の案を検討してください": F}
    assert re.search(r"    AI が同じ内容とした決定（人は未確認）：.+「原始記録は残し、書き換えもしません」 ex-[0-9a-f.]+（AI のつなぎによる）（d002 にもあります）\n", text)
    assert re.search(r"- \[保留・未確認\] .+\n  保留：.+\n  AI が同じ内容とした維持（人は未確認）：.+「画面の案は、まだ後のままです」 ex-[0-9a-f.]+（AI のつなぎによる）\n",
                     text + "\n")
    # まとめたことも、人は確かめていない。一覧でも show でも、そう分かるようにする
    assert text.count("（人は未確認）：") == sum(n["type"] == "same" for t in data["topics"] for n in t["notes"]) == 3
    ids = {e["statement"]: e["id"] for e in data["events"]}
    assert "\n  「画面の案を検討してください」の項目にまとめています（人が同じ件だと確かめたものではありません）\n" in place.cli("show", ids["画面の案は、まだ後のままです"])[1]
    assert "まとめています" not in place.cli("show", ids["画面の案を検討してください"])[1]
    shown = place.cli("show", ids["原始記録は残し、書き換えもしません"])[1]
    assert all(f"\n  登録済みの判断 {d} についての発言と読み取りました（人は未確認。" in shown for d in ("d001", "d002"))


def test_links_are_given_short_sentences_in_parts_that_fit(place):
    talk = Talk()
    words = [f"方針{n}は採用することに決めました" for n in range(6)]
    for word in words:
        talk.turn(word)
    reader = Reader({word: [{}] for word in words})
    place.load(talk).run(reader, calls=1)
    whole = place.book().link_work({**SETTINGS, "max_chars": 10**6})["text"]
    place.configure(link={"max_chars": len(whole) - 1})  # 1回には入りきらない
    assert place.run(reader)[0] == 0
    texts = [text for p, text in reader.inputs if p == "link"]
    assert len(texts) == 2 and all(len(t) < len(whole) for t in texts) and "分かりました。" not in "".join(texts)
    assert re.findall(r"^[NT]\d+", texts[1], flags=re.M) == ["T1", "T2", "T3", "T4", "T5", "N1"]  # 前の回の分は、話題として渡す
    linked = [k for r in place.records() if r["process"] == "link" for k in r["input"]["new"]]
    assert len(linked) == len(set(linked)) == 6


def test_links_that_cannot_fit_stop_instead_of_leaving_something_out(place, capsys):
    place.load(*several()).configure(link={"max_chars": 50})
    reader = Reader(READS, LINKS)
    assert place.run(reader)[0] == 1 and "上限を超えます" in capsys.readouterr().err
    assert reader.count("link") == 0 and place.json("status")["unlinked"] == 3 and place.cli("list")[0] == 2


def test_the_amount_given_to_the_ai_never_passes_the_limit_while_candidates_grow(place, capsys):
    """候補が増え続けても、1回に渡す量は上限を超えない。近づいたら知らせ、達したら、省かずに止める。読み取りは残る。"""
    talk, limit, warned, stopped, load = Talk(), 1500, [], None, None
    words = [f"方針{n:02d}は採用することに決めました" for n in range(40)]
    reader = Reader({word: [{}] for word in words})
    place.configure(link={"max_chars": limit})
    place.decide("古い記録は消さない。")
    for count, word in enumerate(words, start=1):
        talk.turn(word)
        before = reader.count("link")
        code, text = place.load(talk).run(reader)
        assert reader.count("link") - before <= 2 and len(place.book().events) == count
        if code == 1:
            stopped = count
            break
        given = [text for p, text in reader.inputs if p == "link"][-1]
        new, = re.findall(r"^N\d+ .+\n", given, flags=re.M)
        assert load is None or len(given) == load["chars"] + len(new)  # 知らせた量は、次に渡した量から、新しい1件を除いたもの
        load = place.json("plan")["link_load"]
        warned.append(load["near_limit"])
        assert load["topics"] == count and load["chars"] <= load["max_chars"] == limit and load["near_limit"] == (load["chars"] >= limit * 0.8)
        assert text.count("つなぎのたびに渡す話題") == text.count("[確認] つなぎのたびに渡す話題") == load["near_limit"]
        assert f"話題 {count} 件・{load['chars']} 文字（上限 {limit} 文字の" in place.cli("plan")[1]
    assert 10 < stopped < 40 and warned == sorted(warned) and warned[0] is False and warned[-1] is True  # 止まる前に、知らせている
    assert "上限を超えます" in capsys.readouterr().err and max(len(text) for p, text in reader.inputs if p == "link") <= limit
    assert set(place.states()) == set(words[:stopped]) and place.json("status")["unlinked"] == 1  # つなげなかった分も、一覧に出る
    place.configure(link={"max_chars": limit * 2})
    assert place.run(reader)[0] == 0 and place.json("status")["unlinked"] == 0


def test_a_talk_too_long_for_one_call_is_left_unread_and_the_rest_is_read(place, monkeypatch):
    monkeypatch.setattr(cand, "MAX_PROMPT", 1500)
    talk = Talk()
    talk.turn("保存期間は90日にします")
    talk.turn("長い記録です。" * 300)
    talk.turn("色は青にします")
    place.load(talk).configure(max_chars=400, context_chars=200, link={"max_chars": 1500})
    plan = place.json("plan")
    assert [s["too_long"] for s in plan["segments"]] == [False, True, False] and plan["calls"]["extract"] == 2
    assert place.cli("plan")[1].count("[長すぎて読めない]") == 1
    reader = Reader({"保存期間は90日にします": [{}], "色は青にします": [{}]})
    code, text = place.run(reader)
    assert code == 2 and "からの利用者の発言 1 件: 1回に渡せる量（1500 文字）を超えるので、AI に渡していません" in text
    assert max(len(text) for _, text in reader.inputs) <= 1500 and place.states() == {"保存期間は90日にします": D, "色は青にします": D}
    assert place.json("status")["unread"] == 1 and place.run(never)[0] == 2  # 未処理のまま、報告し続ける


def test_no_call_of_any_kind_can_be_longer_than_the_limit(place):
    place.load(*several())
    for process in cand.SETTINGS:
        with pytest.raises(cand.TooLong):
            cand.call_once(place.book(), process, SETTINGS, 1, {}, "あ" * (cand.MAX_PROMPT + 1), never)
        with pytest.raises(cand.Stopped):  # ちょうど上限までは、渡す
            cand.call_once(place.book(), process, SETTINGS, 1, {}, "あ" * cand.MAX_PROMPT, fails("not_logged_in"))
    assert not (place.store / cand.CALLS_DIR).exists()
    place.configure(max_chars=cand.MAX_PROMPT - SETTINGS["context_chars"], link={"max_chars": cand.MAX_PROMPT})
    assert place.cli("plan")[0] == 0  # 設定で書けるのは、ここまで


def test_nothing_to_link_with_is_not_reported_as_unfinished(place):
    talk = Talk()
    talk.turn("保存期間は90日にします")
    reader = Reader({"保存期間は90日にします": [{}]})
    assert place.load(talk).run(reader)[0] == 0 and reader.count("link") == 0 and place.cli("list")[0] == 0


# --- 時点 ---


def test_the_state_can_be_seen_as_of_a_moment(place):
    place.decide("後で登録した判断", "2026-12-25T00:00:00+00:00")
    talk = Talk(start="2026-12-18T03:00")
    talk.turn("保存期間は90日にする案を検討してください")
    talk.later("2026-12-19T03:00").turn("その案で決めました")
    talk.later("2026-12-20T03:00").turn("その決定は取り消します")
    place.load(talk).run(Reader({
        "保存期間は90日にする案を検討してください": [{"event": "raise"}],
        "その案で決めました": [{"follows": ["保存期間は90日にする案を検討してください"]}],
        "その決定は取り消します": [{"event": "withdraw", "follows": ["その案で決めました"]}]}))
    plan, choice = "保存期間は90日にする案を検討してください", "その案で決めました"
    assert place.states("--as-of", "2026-12-17") == {} and place.states("--as-of", "2026-12-18T12:00+00:00") == {plan: O}
    assert place.states("--as-of", "2026-12-19T12:00+00:00") == {plan: S, choice: D} and place.states() == {plan: S, choice: W}
    early, now = (place.json("list", *args) for args in (("--as-of", "2026-12-19T12:00+00:00"), ()))
    assert (early["untouched_registered"], now["untouched_registered"]) == (0, 1)
    assert "いまの読み取りで見た" in place.cli("list", "--as-of", "2026-12-19")[1]
    assert place.cli("list", "--as-of", "昨日")[0] == 1


def test_a_date_means_the_end_of_that_day_here():
    day = cand._moment("2026-12-19")
    assert day.tzinfo is not None and day.replace(tzinfo=None) == datetime(2026, 12, 19, 23, 59, 59, 999999)
    assert cand._moment("2026-12-19T10:30+09:00") == datetime(2026, 12, 19, 1, 30, tzinfo=timezone.utc)


# --- 表示 ---


def test_the_list_separates_kinds_and_never_guesses_the_first_purpose(place):
    talk = Talk()
    talk.turn("過去の判断を活用できることを目的とします")
    natures = {"古い記録は消さないことを原則とします": "durable", "記録の点検は毎回行うことに決めました": "standing",
               "記録の形式は1行1件のファイルに決めました": "technology",
               "当面は手で確かめることに決めました": "interim", "この作業では試験だけを行うことに決めました": "task_only"}
    for word in natures:
        talk.turn(word)
    talk.turn("発言元の無い発言で色は青にすると決めました", origin=None)
    place.load(talk).run(Reader({
        "過去の判断を活用できることを目的とします": [{"kind": "purpose", "level": "project", "nature": "durable"}],
        **{word: [{"nature": nature}] for word, nature in natures.items()}, "発言元の無い発言で色は青にすると決めました": [{}]}))
    code, text = place.cli("list")
    for title in ("目的（プロジェクト全体） 1 件（決定 1）", "判断（恒久的な設計方針） 1 件（決定 1）", "判断（継続的な運用方針） 1 件（決定 1）", "判断（現時点の技術選択） 1 件（決定 1）",
                  "判断（一時的な運用方針） 1 件（決定 1）", "判断（その作業限り） 1 件（決定 1）", "判断（性質は不明） 1 件（発言元の記録なし 1）"):
        assert f"## AI の読み取り：{title}" in text
    assert ("「AI の読み取り」は、すべて未確認です。判断の見出しは方針の性質、[ ] は会話での状態です。どちらも、人が承認したかどうかは表しません\n"
            "1つの項目にまとめた発言は、AI が「同じ内容」「維持」などと読んだものか、同じ文の再送です。人が同じ件だと確かめたものではありません\n"
            "登録済みの判断の状態は、判断のログのものです。会話の読み取りでは変わりません\n") in text
    assert "当初の目的：未登録" in text and "一覧に無いことは、決まっていないことを意味しません" in text and cand.NOT_REVIEWED in text
    assert ("\n①〜④は確認の段（どれから確かめるかの案）です。正しいか、承認したかは表しません：①全体の目的の決定と、登録済みの判断の変更の候補 1 件／"
            "②続く方針の決定 4 件／③続く方針かを決められない決定 1 件／④そのほか（見たいときだけ見る） 1 件\n") in text
    assert re.findall(r"^- \[決定・未確認\] (.) ", text, flags=re.M) == ["①", "②", "②", "②", "②", "④", "③"]  # 見出しの順
    data = place.json("list")
    assert Counter(t["stage"] for t in data["topics"]) == {1: 1, 2: 4, 3: 1, 4: 1}
    assert data["initial_purpose"] is None and "不明" not in {t["state_label"] for t in data["topics"]}
    assert {t["statement"]: t["nature"] for t in data["topics"]} == {  # 目的には、性質を付けない
        **natures, "過去の判断を活用できることを目的とします": None, "発言元の無い発言で色は青にすると決めました": "unknown"}
    assert set(place.states("--state", "検討中,保留")) == set() and len(place.states("--state", "決定")) == 7
    with pytest.raises(SystemExit):
        place.cli("list", "--state", "承認")


def test_json_has_what_later_steps_need(place):
    place.load(*several()).run(Reader(READS, LINKS))
    data = place.json("list")
    event = next(e for e in data["events"] if e["event"] == "raise")
    assert re.fullmatch(r"ex-[0-9a-f]{16}\.1", event["id"]) and re.fullmatch(r"[0-9a-f]{64}", event["content_sha256"])
    same = place.book().events[event["id"]]
    assert cand.event_json(replace(same, nature="durable"))["content_sha256"] != event["content_sha256"] == cand.event_json(same)["content_sha256"]
    quote, = event["evidence"]
    assert (event["session_id"], event["utterance_id"], quote["start"], quote["end"]) == (S1, "u001", 0, len(event["statement"]))
    record = next(r for r in place.records() if r["call_id"] == event["call"])
    assert event["at"] == "2026-12-18T00:00:00+00:00" and event["read_at"] == record["finished_at"]  # 発言した日時と、読み取った日時
    assert set(record["model_usage"]) == {"model-a", "model-b"}  # 指定したもの以外のモデルも、報告されたまま残す
    assert "検討してください" not in json.dumps(record["input"], ensure_ascii=False)  # 入力の本文は残さない
    assert place.json("status")["models"]["model-a"] == {"calls": 3, "inputTokens": 30, "outputTokens": 15}


def test_control_characters_are_not_sent_to_the_terminal(place):
    talk = Talk()
    talk.turn("保存期間は90日\x1b[31mにします")
    place.load(talk).run(says({"items": [item(quote="保存期間は90日\x1b[31mにします", statement="\x1b[2J90日 \ud800")]}))
    key = place.json("list")["topics"][0]["id"]
    assert "\x1b" not in place.cli("list")[1] + place.cli("show", key)[1] + place.cli("status")[1]


def test_unknown_or_ambiguous_ids_are_refused(place, capsys):
    place.load(*several()).run(Reader(READS, LINKS))
    key = place.json("list")["topics"][0]["id"]
    assert place.json("show", key[:10] + "." + key.split(".")[1])["event"]["id"] == key  # 区別できる先頭だけでもよい
    for name in ("d999", "ex-.1", "none"):
        assert place.cli("show", name)[0] == 1
    err = capsys.readouterr().err
    assert "見つかりません: d999" in err and "候補が 2 件あります: ex-.1" in err


# --- 壊れた記録・設定・場所 ---


def test_a_changed_record_stops_new_calls_and_is_reported(place, capsys):
    place.load(*several()).run(Reader(READS, LINKS), calls=1)
    path, = (place.store / cand.CALLS_DIR).glob("*.json")
    good = path.read_bytes()
    for bad in (good.replace("検討してください".encode(), "承認してください".encode()), good[:100], b"[]"):
        path.write_bytes(bad)
        assert place.run(never)[0] == 1 and "壊れた記録" in capsys.readouterr().err
        assert place.cli("verify")[0] == 1 and path.name in place.cli("list")[1] and place.cli("list")[0] == 1
    path.write_bytes(good)
    path.rename(path.with_name("ex-0000000000000000.json"))
    assert place.cli("verify")[0] == 1
    path.with_name("ex-0000000000000000.json").rename(path)
    assert place.run(Reader(READS, LINKS))[0] == 0 and place.states() == EXPECTED


def test_a_reading_whose_source_changed_is_not_used(place):
    place.load(*several()).run(Reader(READS, LINKS))
    path = next(p for p in (place.devlog / devlog.INTAKE_DIR).rglob("*.json") if "色は青" in p.read_text(encoding="utf-8"))
    path.unlink()  # 会話の記録が1件無い
    code, text = place.cli("list")
    assert code == 1 and "[読めません]" in text and "[使えません]" in text and place.states() == {"保存期間は90日で確定します": D}
    assert place.cli("verify")[0] == 1 and place.run(never)[0] == 1  # そのセッションは読まない


def test_verify_checks_the_registered_decisions_that_were_used(place):
    place.decide("保存期間は30日")
    talk = Talk()
    talk.turn("保存期間は90日にします")
    place.load(talk).run(Reader({"保存期間は90日にします": [{}]}))
    assert place.cli("verify")[0] == 0
    place.decisions.write_bytes(b"")
    place.decide("保存期間は31日")
    code, text = place.cli("verify")
    assert code == 1 and "d001 が、判断のログに無いか、内容が違います" in text


def test_an_unreadable_decision_log_stops_before_any_call(place, capsys):
    place.load(*several())
    for data in (None, b"broken\n", b'{"format": 1, "events": [{"event": "change", "operation": "end", "target_decision_id": "d009"}]}\n'):
        place.decisions.unlink() if data is None else place.decisions.write_bytes(data)
        assert place.run(never)[0] == 1 and "判断" in capsys.readouterr().err


@pytest.mark.parametrize("change", [
    None, "{", "[]", {"extract": SETTINGS}, {"model": None}, {"model": ""}, {"model": " model-a"}, {"backend": "other"}, {"effort": "turbo"},
    {"max_chars": 0}, {"max_chars": True}, {"timeout": "600"}, {"context_chars": -1}, {"extra": 1},
    {"max_chars": cand.MAX_PROMPT - SETTINGS["context_chars"] + 1}, {"link": {"max_chars": cand.MAX_PROMPT + 1}}])
def test_a_wrong_setting_stops_before_any_call(place, capsys, change):
    place.load(*several())
    path = place.store / cand.CONFIG_FILE
    if change is None:
        path.unlink()
    elif isinstance(change, str) or "extract" in change:
        path.write_text(change if isinstance(change, str) else json.dumps(change), encoding="utf-8")
    else:
        place.configure(**change)
    for args in (("plan",), ("run", "--apply", "--max-calls", "1")):
        assert place.cli(*args)[0] == 1 and "設定" in capsys.readouterr().err
    assert place.cli("list")[0] == 2 and not (place.store / cand.CALLS_DIR).exists()  # 見るだけなら、設定は要らない


def test_the_store_must_not_overlap_the_other_places(place, tmp_path, capsys):  # noqa: F811
    place.load(*several())
    config, real = (place.store / cand.CONFIG_FILE).read_bytes(), place.store
    linked = tmp_path / "linked"
    link_folder(linked, place.devlog)
    for where in (place.devlog, place.devlog / "inside", tmp_path, place.decisions.parent, linked, SRC.parent):
        if where != SRC.parent:
            where.mkdir(exist_ok=True)
            (where / cand.CONFIG_FILE).write_bytes(config)
        place.store = where
        assert place.run(never)[0] == 1
        assert not (where / cand.LOCK_FILE).exists() and not (where / cand.CALLS_DIR).exists()
    assert "候補の保存先に使えません" in capsys.readouterr().err
    place.store = real / "none"
    assert place.run(never)[0] == 1 and "候補の保存先がありません" in capsys.readouterr().err
    place.store = tmp_path / "other" / "inside"  # 既定と違う名前の判断のログでも、指定されたフォルダとは重ねない
    place.store.mkdir(parents=True)
    (place.store / cand.CONFIG_FILE).write_bytes(config)
    place.decisions = tmp_path / "other" / "log.jsonl"
    place.decisions.write_bytes(b"")
    assert place.run(never)[0] == 1 and not (place.store / cand.LOCK_FILE).exists()
    assert "候補の保存先に使えません" in capsys.readouterr().err


def test_a_wrong_project_name_does_not_look_like_an_empty_project(place):
    place.load(*several())
    out = io.StringIO()
    code = cand.main(["--store", str(place.store), "--devlog", str(place.devlog), "--decisions", str(place.decisions), "--project", "sampel",
                      "list"], out, never)
    assert code == 2 and "この名前のプロジェクトの発言がありません" in out.getvalue()


def test_verify_reports_the_same_message_read_twice(place):
    place.load(*several()).run(Reader(READS, LINKS))
    assert place.cli("verify")[0] == 0
    for process in ("extract", "link"):
        record = next(r for r in place.records() if r["process"] == process)
        cand.save_call(place.store, {**{k: v for k, v in record.items() if k not in ("call_id", "record_sha256")}, "attempt": 2})
    code, text = place.cli("verify")
    doubled = [line for line in text.split("\n") if "同じ読み取りの中で重ねて処理しています" in line]
    assert code == 1 and {line.split()[2][:3] for line in doubled} == {"ex-", "li-"}


def test_every_place_must_be_given(capsys):
    assert cand.main(["status"], io.StringIO(), never) == 1 and "ACM_CANDIDATES_DIR" in capsys.readouterr().err


def test_a_missing_import_is_an_error_not_an_empty_list(place, capsys):
    assert place.cli("list")[0] == 1 and "取り込み済みの会話がありません" in capsys.readouterr().err


# --- AI の呼び出し（子プロセスは差し替える） ---


def test_the_model_is_called_with_the_settings_and_without_api_keys(place, monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        output = Reader({"保存期間は90日にします": [{}]}).extract(kwargs["input"])
        return subprocess.CompletedProcess(command, 0, json.dumps({"result": json.dumps(output), "is_error": False, "modelUsage": {}}), "")
    monkeypatch.setattr(llm.shutil, "which", lambda name: "/fake/claude")
    monkeypatch.setattr(llm.subprocess, "run", run)
    for name in llm.API_BILLING_ENV_VARS:
        monkeypatch.setenv(name, "SECRET-KEY")
    talk = Talk()
    talk.turn("保存期間は90日にします")
    place.load(talk).configure(model="model-x", effort="low", timeout=321)
    assert place.run(cand.ask_model)[0] == 0 and place.states() == {"保存期間は90日にします": D}
    (command, kwargs), = calls
    assert command[command.index("--model") + 1] == "model-x" and command[command.index("--effort") + 1] == "low"
    assert command[command.index("--system-prompt") + 1] == cand.EXTRACT_INSTRUCTION and command[command.index("--tools") + 1] == ""
    assert kwargs["timeout"] == 321 and "保存期間は90日にします" in kwargs["input"]
    assert not set(llm.API_BILLING_ENV_VARS) & set(kwargs["env"]) and "SECRET-KEY" not in json.dumps(place.records())


def test_a_missing_claude_command_is_not_a_failed_reading(place):
    place.load(*several())
    code, text = place.run(cand.ask_model)  # no_real_ai により、claude は見つからない
    assert code == 1 and "claude コマンドが見つかりません" in text and not (place.store / cand.CALLS_DIR).exists()


def test_statements_that_cannot_be_sent_as_utf8_are_replaced(place):
    """対になっていないサロゲートは、会話の記録には入らない（受付が拒否する）が、AI の出力には入りうる。"""
    talk = Talk()
    talk.turn("保存期間は90日にします")
    talk.turn("色は青にします")
    reader = Reader({"保存期間は90日にします": [{"statement": "90日\ud800"}], "色は青にします": [{}]})
    assert place.load(talk).run(reader)[0] == 0 and reader.count("link") == 1
    assert "90日?" in reader.inputs[1][1] and reader.inputs[1][1].encode("utf-8")
    assert place.cli("verify")[0] == 0 and place.states() == {"90日\ud800": D, "色は青にします": D}
