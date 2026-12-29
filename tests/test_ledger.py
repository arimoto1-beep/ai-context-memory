"""MVP23 の D3 の段階2：判断のログ（台帳）に足した項目と、開発AI への受け渡し・履歴の試験。AI は呼ばない。

台帳はすべて、このファイルで合成したもの。足した項目のある行は、承認の操作が書く形で作る（docs/ledger.md の 1）。
"""

import io
import json
import os
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path

import pytest

from ai_context_memory import context as ctx
from ai_context_memory import context_cli as cc
from ai_context_memory import decisions as dm
from test_context import tree
from test_context_cli import PAYLOADS, assert_structure_intact, run, structural_lines
from test_decisions import FakeLLM, cand, paths, run_cli, session_for  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "notes"
CONFIRMED = {"mode": "confirmed", "presented": "見せた文面", "approval_input": "y"}


def at(day, clock="10:00"):
    return f"2026-12-{day:02d}T{clock}:00+09:00"


def quote(utterance_id, words, start=0):
    return {"utterance_id": utterance_id, "quote": words, "start": start, "end": start + len(words)}


def source(n, said="それでお願いします", ai=(), **more):
    """AI が読み取った候補の出典。"""
    return {"id": f"ex-0123456789abcdef.{n}", "content_sha256": "0" * 64, "session_id": "s1", "utterance_id": f"u{n}", "kind": "decision",
            "event": "decide", "statement": "AI が書いた元の文", "evidence": [quote(f"u{n}", said)], "ai": [quote(f"a{n}", x, 3) for x in ai], **more}


def add(n, statement, day=1, **more):
    """登録のイベント。more が無ければ、これまでの形（対話での利用者の発言から登録したもの）。"""
    return {"event": "add", "change_id": f"dc{n:03d}", "decision_id": f"d{n:03d}", "status": "active", "statement": statement, "reason": None,
            "targets": [], "project": PROJECT, "timestamp": at(day), "uttered_at": at(day, "09:00"), "evidence": f"{statement}ことにします", **more}


def approved(n, statement, day=1, said="それでお願いします", ai=(), **more):
    """会話の候補を、利用者が文面を見て承認した登録。"""
    return add(n, statement, day, **{**CONFIRMED, "evidence": said, "candidate": source(n, said, ai), **more})


def purpose(role, *related, about=None):
    return {"kind": "purpose", "purpose": {"role": role, "related": list(related), "about_time": about}}


def initial(n, statement, day=1, **more):
    """当初の目的。利用者が自分で書いて登録するので、発言の引用も候補も無い。"""
    return add(n, statement, day, **{**CONFIRMED, **purpose("initial"), "evidence": None, "uttered_at": None, **more})


def propose(n, operation, target, new=None, day=1, **more):
    said = f"{target} を変えます"
    return {"event": "propose", "proposal_id": f"dp{n:03d}", "operation": operation, "target_decision_id": target, "new_decision_id": new,
            "evidence": said, "end_evidence": said, "utterance": f"{said}。", "change_reason": "事情が変わったため", "project": PROJECT,
            "timestamp": at(day), "uttered_at": at(day, "09:00"), **more}


class Book:
    """合成の台帳。確認・却下・取り消しのイベントは、対話の CLI と同じ関数で作る。"""

    def __init__(self, path):
        self.path = Path(path)

    def add(self, *events):
        dm.append_events(self.path, events)
        return self

    @property
    def state(self):
        return dm.load_state(self.path)

    def confirm(self, proposal_id="dp001", day=2):
        return self.add(dm.plan_confirmation(self.state, proposal_id, "y", "見せた文面", at(day)))

    def reject(self, proposal_id="dp001", day=2):
        return self.add(dm.plan_rejection(self.state, proposal_id, "y", "見せた文面", at(day)))

    def revert(self, change_id, day=3):
        assert dm.change_revert_problem(self.state, change_id) is None
        return self.add(dm.plan_revert(self.state, change_id, dm._next_id("dr", list(self.state["reverts"])), at(day)))

    def status(self):
        return {k: d["status"] for k, d in self.state["decisions"].items()}

    def load(self):
        return ctx.load_context(self.path, PROJECT)

    def text(self, budget=cc.MAX_TEXT_CHARS):
        return cc.render_context(self.load(), "C:/store/decisions.jsonl", None, budget=budget)

    def run(self, *argv):
        code, out, err = run(*argv, "--project", PROJECT, "--store", self.path)
        assert err == "", err
        return code, out


@pytest.fixture
def book(tmp_path):
    return Book(tmp_path / "mem" / "decisions.jsonl")


# --- 足した項目の形 ---


def test_a_row_without_the_added_items_is_read_as_before():
    d = dm.replay([add(1, "ログは残す")])["decisions"]["d001"]
    assert d["kind"] == dm.KIND_DECISION
    assert [d[k] for k in ("nature", "nature_basis", "purpose", "candidate", "mode", "presented", "approval_input", "approved_by")] == [None] * 8


def test_the_approval_the_nature_and_the_source_are_read_back():
    event = approved(1, "保存は JSONL にする", ai=["JSONL を推奨します"], nature="technology", nature_basis=quote("u1", "いまは"))
    d = dm.replay([event])["decisions"]["d001"]
    assert d["approved_by"] == "dc001"
    assert all(d[k] == event[k] for k in ("mode", "presented", "approval_input", "nature", "nature_basis", "candidate"))
    more = {**event["candidate"], "level": None, "flags": ["short_quote"]}  # 候補の、ほかの項目を残してもよい
    assert dm.replay([{**event, "candidate": more}])["decisions"]["d001"]["candidate"] == more


@pytest.mark.parametrize("wrong", [
    {"mode": "approved"}, {"mode": None}, {"mode": "auto"}, {"mode": ["confirmed"]},
    {"presented": None}, {"presented": " "}, {"presented": ["見せた文面"]}, {"approval_input": None}, {"approval_input": ""},
    {"kind": "goal"}, {"kind": ["decision"]},
    {"nature": "forever"}, {"nature": ["durable"]}, {"nature": None},  # 根拠だけがあって、性質が無い
    {"nature_basis": "当面"}, {"nature_basis": {**quote("u1", "当面"), "end": 3}}, {"nature_basis": quote("u1", "当面", -1)},
    {"nature_basis": {"utterance_id": "u1", "quote": "当", "start": False, "end": 1}}, {"nature_basis": quote("", "当面")},
    {"candidate": None},  # 性質の根拠が、どの会話のものか分からない
    {"candidate": "ex-1"}, *({"candidate": {**source(1), k: None}} for k in source(1)),
    {"candidate": source(1, content_sha256="0" * 63)}, {"candidate": source(1, kind="goal")}, {"candidate": source(1, evidence=[])},
    {"candidate": source(1, evidence=quote("u1", "それでお願いします"))}, {"candidate": source(1, ai=[quote("a1", "")])},
    {"candidate": source(1, evidence=[]), "evidence": ""},  # 引用が無い
    {"evidence": "そうします"},  # 引用と違う、根拠の発言
    purpose("adds"),  # 目的には、性質を付けない
], ids=lambda x: json.dumps(x, ensure_ascii=False)[:60])
def test_a_row_with_a_wrong_item_is_refused(wrong):
    good = approved(1, "方針", nature="interim", nature_basis=quote("u1", "当面"))
    dm.replay([good])
    with pytest.raises(dm.DecisionError):
        dm.replay([{**good, **wrong}])


@pytest.mark.parametrize("wrong", [{"mode": "approved"}, {"mode": ["auto"]}, {"kind": "goal"}, {"presented": "見せた文面"}, {"approval_input": "y"},
                                   {"nature": "forever"}, {"mode": "confirmed"}])
def test_a_plain_row_with_a_wrong_item_is_refused(wrong):
    with pytest.raises(dm.DecisionError):
        dm.replay([add(1, "方針", **wrong)])
    dm.replay([add(1, "方針", mode="auto", kind="decision", nature="unknown")])


def test_what_the_ai_read_is_never_a_registered_record_without_an_approval():
    """候補の出典や目的があるのに、人の承認が無い行は、正しい記録として読まない。"""
    bare = {"mode": None, "presented": None, "approval_input": None}
    for event in (approved(1, "方針"), approved(1, "目的", **purpose("adds")), initial(1, "目的")):
        dm.replay([event])
        for mode in (bare, {**bare, "mode": "auto"}):
            with pytest.raises(dm.DecisionError, match="人の承認"):
                dm.replay([{**event, **mode}])


def test_the_source_of_an_ending_is_kept_in_the_proposal(book):
    said = {"candidate": source(9, "ログの方針は終わりです", ["終わりにする案です"], event="withdraw"), "evidence": "ログの方針は終わりです"}
    book.add(add(1, "ログは残す"), propose(1, "end", "d001", **said)).confirm()
    assert book.status() == {"d001": "ended"}
    assert book.state["proposals"]["dp001"]["candidate"] == said["candidate"]
    assert "その発言が指していた AI の案: 「終わりにする案です」" in book.run("history")[1]
    for wrong in ({"candidate": source(9, "ログの方針は終わりです", content_sha256="x")}, {"evidence": "別の発言"}):
        with pytest.raises(dm.DecisionError, match="候補"):
            dm.replay([add(1, "ログは残す"), propose(1, "end", "d001", **{**said, **wrong})])


# --- 目的 ---


def aims(role="replaces", operation="replace"):
    """当初の目的 d001 と、それを置き換える（言い直す）確認待ちの目的 d002。"""
    return [initial(1, "自分の開発で、判断を忘れない"), approved(2, "チームの開発でも、判断を忘れない", status="pending", **purpose(role, "d001")),
            propose(1, operation, "d001", "d002")]


def test_every_role_of_a_purpose_is_read():
    state = dm.replay([*aims(), approved(3, "壁打ちにも使う", **purpose("adds", "d001", about="来年から")),
                       approved(4, "まず自分で使う", **purpose("emphasis"))])
    found = {k: (d["kind"], d["purpose"]["role"], d["status"]) for k, d in state["decisions"].items()}
    assert found == {"d001": ("purpose", "initial", "active"), "d002": ("purpose", "replaces", "pending"),
                     "d003": ("purpose", "adds", "active"), "d004": ("purpose", "emphasis", "active")}
    assert set(dm.PURPOSE_ROLES) == {"initial", "adds", "emphasis", "replaces", "restates"}


@pytest.mark.parametrize("wrong", [
    {"purpose": None}, {"purpose": "adds"}, {"kind": None}, {"kind": "decision"},
    purpose("goal"), purpose(None), purpose("adds", about=" "), purpose("adds", "d009"), purpose("adds", 1),
    purpose("adds", "d002"), purpose("adds", "d003"),  # 判断と、別のプロジェクトの目的
    {"purpose": {"role": "adds", "related": "d001"}}, {"purpose": {"role": "adds"}},
    {**purpose("replaces"), "status": "pending"}, {**purpose("restates"), "status": "pending"},  # 前の目的が無い
    purpose("replaces", "d001"), purpose("restates", "d001"),  # 前の目的を終わらせるのに、確認待ちではない
    {"status": "pending"},  # 追加なのに、確認待ち
    purpose("initial"), {**purpose("initial"), "candidate": None},  # AI の読み取りからの当初の目的と、2つ目の当初の目的
], ids=lambda x: json.dumps(x, ensure_ascii=False)[:60])
def test_a_purpose_with_a_wrong_item_is_refused(wrong):
    before = [initial(1, "目的"), add(2, "判断"), initial(3, "別の目的", project="other")]
    good = approved(4, "目的を足す", **purpose("adds", "d001"))
    dm.replay([*before, good])
    with pytest.raises(dm.DecisionError):
        dm.replay([*before, {**good, **wrong}])


@pytest.mark.parametrize("wrong", [{**purpose("initial", "d002")}, {"status": "pending"}, {"candidate": source(1), "evidence": "それでお願いします"}])
def test_the_initial_purpose_is_only_what_the_user_wrote(wrong):
    before = [approved(2, "目的", **purpose("adds"))]
    dm.replay([*before, initial(1, "当初の目的")])
    with pytest.raises(dm.DecisionError):
        dm.replay([*before, initial(1, "当初の目的", **wrong)])


@pytest.mark.parametrize("role, operation, status", [("replaces", "replace", "superseded"), ("restates", "correct", "corrected")])
def test_the_initial_purpose_stays_the_initial_one_after_it_is_changed(book, role, operation, status):
    book.add(*aims(role, operation))
    assert book.status() == {"d001": "active", "d002": "pending"}  # 確認するまで、前の目的が有効
    book.confirm()
    assert book.status() == {"d001": status, "d002": "active"}
    assert book.state["decisions"]["d002"]["approved_by"] == "dc002"  # 文面を見て承認したのは、登録のとき
    first = dm.initial_purpose(book.state["decisions"], PROJECT)
    assert first["id"] == "d001" and first["superseded_by"] == "d002" and first["statement"] == "自分の開発で、判断を忘れない"
    with pytest.raises(dm.DecisionError, match="当初の目的が重複"):
        dm.replay([*dm.load_events(book.path), initial(3, "別の当初の目的")])
    book.revert("dc003")  # 取り消すと、元に戻る
    assert book.status() == {"d001": "active", "d002": "pending"}


def test_another_initial_purpose_is_accepted_only_after_the_first_is_taken_back(book):
    book.add(initial(1, "書き間違えた目的")).revert("dc001")
    assert dm.initial_purpose(book.state["decisions"], PROJECT) is None
    book.add(initial(2, "書き直した目的"))
    assert dm.initial_purpose(book.state["decisions"], PROJECT)["id"] == "d002"
    assert dm.initial_purpose(book.state["decisions"], "other") is None


@pytest.mark.parametrize("operation, target", [("correct", "d001"), ("replace", "d003")])
def test_a_purpose_replaces_only_the_purpose_it_names(operation, target):
    """区分と違う操作、関係する目的に書いていない目的の置き換えは、正しい記録として読まない。"""
    events = [*aims()[:2], approved(3, "足した目的", **purpose("adds")), propose(1, operation, target, "d002")]
    change = {**propose(1, operation, target, "d002"), "event": "change", "change_id": "dc009", **CONFIRMED}
    with pytest.raises(dm.DecisionError, match="目的の区分と、変更の操作・対象"):
        dm.replay([*events, change])


def test_a_decision_does_not_replace_a_purpose(book):
    """書く側で止める。種類を知らない前の版が書いた記録は、読めなくせず、そのまま読む。"""
    events = [initial(1, "目的"), add(2, "判断", status="pending"), propose(1, "replace", "d001", "d002")]
    state = book.add(*events).state
    assert "種類が違います" in dm.proposal_problem(state, state["proposals"]["dp001"])
    with pytest.raises(dm.DecisionError, match="種類が違います"):
        book.confirm()
    change = {**propose(1, "replace", "d001", "d002"), "event": "change", "change_id": "dc003", **CONFIRMED}
    assert dm.replay([*events, change])["decisions"]["d001"]["status"] == "superseded"


# --- 人の承認の操作と、対話からの登録の区別 ---


def test_the_approval_is_the_operation_that_showed_the_text(book):
    def approvals():
        return {k: d["approved_by"] for k, d in book.state["decisions"].items()}
    book.add(add(1, "古い方針"), add(2, "新しい方針", status="pending"), propose(1, "replace", "d001", "d002"), approved(3, "候補からの方針"))
    assert approvals() == {"d001": None, "d002": None, "d003": "dc003"}
    book.confirm()
    assert approvals() == {"d001": None, "d002": "dc004", "d003": "dc003"}  # 確認の文面には、新しい判断の内容も出ている
    book.revert("dc004")
    assert approvals()["d002"] is None and book.status()["d002"] == "pending"
    book.confirm(day=4)
    assert approvals()["d002"] == "dc005"
    old = {**propose(1, "replace", "d001", "d002"), "event": "change", "change_id": "dc003", "mode": "auto", "proposal_id": None}
    state = dm.replay([add(1, "古い方針"), add(2, "新しい方針"), old])
    assert state["decisions"]["d002"]["approved_by"] is None  # 確認の無かった頃の変更


# --- 対話の CLI で、目的のある台帳を使うとき ---


def test_the_chat_never_registers_a_decision_in_place_of_a_purpose(book):
    state = book.add(initial(1, "判断を忘れない")).state
    said = "目的は、記事を書くことに変えます"
    for operation, count in (("replace", 0), ("correct", 0), ("end", 1)):
        found = cand(operation, statement=None if operation == "end" else "記事を書く", evidence=said, target_decision_id="d001", end_evidence=said,
                     explicit=True)
        events, warnings = dm.plan_extraction(state, PROJECT, [found], said, [], at(2), at(2))
        assert [e["event"] for e in events] == ["propose"] * count  # 終了は、確認待ちにできる
        assert count or "目的 d001" in warnings[0], warnings


def test_a_purpose_is_confirmed_rejected_and_taken_back_in_the_chat(paths):  # noqa: F811
    chat = Book(paths["decision_path"]).add(*aims())
    shown = "\n".join(run_cli(session_for(paths, FakeLLM(), PROJECT), ["/confirm dp001", "y"]))
    assert "目的 d001「自分の開発で、判断を忘れない」を、d002「チームの開発でも、判断を忘れない」で置き換えます" in shown
    assert chat.status() == {"d001": "superseded", "d002": "active"}
    shown = "\n".join(run_cli(session_for(paths, FakeLLM(), PROJECT), ["/revert dc003", "y"]))
    assert "目的 d001「自分の開発で、判断を忘れない」の置き換えを取り消し、有効に戻します" in shown and "新しい目的 d002" in shown
    assert chat.status() == {"d001": "active", "d002": "pending"}
    assert "目的 d001" in dm.describe_rejection(chat.state, chat.state["proposals"]["dp001"])[-1]
    assert chat.reject().status() == {"d001": "active", "d002": "rejected"}


# --- 開発AI への受け渡し：件数で省かない ---


PART = "記憶の取得に失敗したことや一部を省いたことを、方針が無いことと同じに扱わない決まりとして続け、開発でも守る"


def words(n, size):
    return (f"{n:04d}番の方針。" + PART * 4)[:size]


def many(count, natures=(None,), start=1, size=75):
    return [add(n, words(n, size), reason=words(n, 38), evidence=words(n, 90), nature=natures[n % len(natures)])
            for n in range(start, start + count)]


def forms(out):
    """判断の ID → 示し方（3 全文・2 内容だけ・1 見出し・0 番号だけ）。"""
    lines, found = out.split("## 現在有効な判断", 1)[1].split("\n## ", 1)[0].split("\n"), {}
    for n, line in enumerate(lines):
        if line.startswith("- d"):
            found[line[2:].split(" ", 1)[0]] = 3 if lines[n + 1].startswith("  理由: ") else 1 if "…」" in line else 2
        elif line.startswith("- ほかに") and "）: " in line:
            found.update(dict.fromkeys(line.split("）: ", 1)[1].split("・"), 0))
    return found


@pytest.mark.parametrize("count", [21, 100, 125])
def test_every_active_decision_has_its_own_line(book, count):
    """20件の上限は無い。100件でも、すべての判断が最低1行で出る。"""
    result = book.add(*many(count)).load()
    assert [d["id"] for d in result["active"]] == [f"d{n:03d}" for n in range(1, count + 1)] and result["omitted"]["active"] == 0
    out = book.text()
    found = forms(out)
    assert cc.output_length(out) <= cc.MAX_TEXT_CHARS and len(found) == count and min(found.values()) >= 1
    assert f"## 現在有効な判断（{count} 件中 {count} 件）" in out
    cut = sum(form == 1 for form in found.values())
    assert ("retrieval=partial" in out) == bool(cut) == (count > 80)
    if cut:
        assert f"見出しだけ {cut} 件・番号か件数だけ 0 件" in out and "結びが落ちていることがあります" in out and "show <ID>" in out


def test_decisions_that_do_not_fit_are_named_and_counted(book):
    out = book.add(*many(300)).text()
    found = forms(out)
    assert cc.output_length(out) <= cc.MAX_TEXT_CHARS and set(found) == {f"d{n:03d}" for n in range(1, 301)}
    hidden = sum(form == 0 for form in found.values())
    assert 0 < hidden < 300 and f"- ほかに {hidden} 件の有効な判断があります" in out and f"（300 件中 {300 - hidden} 件）" in out
    assert "outcome=obtained retrieval=partial" in out and f"番号か件数だけ {hidden} 件" in out and "どれも守るべき方針です" in out
    assert "すべて示します" not in out


def test_even_the_numbers_may_not_fit_but_the_count_is_always_shown(book):
    out = book.add(*many(2500)).text()
    assert cc.output_length(out) <= cc.MAX_TEXT_CHARS and "（2500 件中 0 件）" in out
    assert "- ほかに 2500 件の有効な判断があります" in out and 0 < len(forms(out)) < 2500 and "retrieval=partial" in out


def test_only_what_was_really_cut_makes_it_partial(book):
    """1行に縮めても、内容がすべて出ているなら、一部を省いた形ではない。見出しの長さに収まる判断は、切れたものとして数えない。"""
    out = book.add(*many(100, size=35)).text()
    assert "retrieval=complete" in out and set(forms(out).values()) == {2, 3} and "・見出しだけ 0 件" in out and "すべて示します" in out
    book.path.unlink()
    out = book.add(*many(35), *many(100, start=36, size=35)).text()  # 短い判断（新しい方）を見出しの形にしてから、長い判断を切る
    cut = sum(form == 1 for form in forms(out).values())
    assert 0 < cut < 35 and f"見出しだけ {cut} 件・番号か件数だけ 0 件" in out and f"内容だけ {135 - cut} 件・見出しだけ {cut} 件" in out


def test_whatever_is_left_out_makes_it_partial(book):
    """確認待ちだけを省いたとき、目的だけを切ったときも、complete とは示さない。"""
    book.add(*many(8, size=39), *(propose(n, "end", f"d{n:03d}") for n in range(1, 9)))
    seen = set()
    for budget in range(4500, 1900, -100):
        out = book.text(budget)
        rows, waiting = min(forms(out).values(), default=0), "件の確認待ちがあります" in out
        assert 1 not in forms(out).values()  # 短い判断なので、見出しに切れるものは無い
        assert ("retrieval=partial" in out) == ("retrieval=complete" not in out) == (rows == 0 or waiting), budget
        seen.add((rows == 0, waiting))
    assert (False, True) in seen and (False, False) in seen
    book.path.unlink()
    book.add(*many(60, size=39))  # 確認待ちは無く、見出しに切れるものも無い
    seen = set()
    for budget in range(6000, 1900, -100):
        out = book.text(budget)
        rows = min(forms(out).values(), default=0)
        assert ("retrieval=partial" in out) == ("retrieval=complete" not in out) == (rows == 0), budget
        seen.add((rows, len(forms(out))))
    assert {(2, 60), (0, 60), (0, 0)} <= seen  # 内容がすべて出ている・番号だけがある・件数だけ
    book.path.unlink()
    assert "retrieval=none_active" in book.add(initial(1, "目的")).text()
    out = book.add(approved(2, "とても長い目的。" * 1200, **purpose("adds"))).text()
    assert "outcome=obtained retrieval=partial" in out and "目的 1 件は途中まで" in out


def test_older_and_lasting_decisions_keep_their_detail_longest(book):
    """縮めるのは、技術の選択・一時的・作業限り・不明から。同じ組の中では、新しく登録したものから。"""
    natures = (None, "durable", "standing", "technology", "interim", "task_only", "unknown")
    book.add(*many(70, natures))
    kinds = {d["id"]: d["nature"] for d in book.state["decisions"].values()}
    assert set(cc.SHORTEN_FIRST) == {"technology", "interim", "task_only", "unknown"} and set(cc.NATURE_MARKS) == set(dm.NATURES)
    before, seen = None, set()
    for budget in range(20000, 2400, -400):
        out = book.text(budget)
        found = forms(out)
        assert cc.output_length(out) <= budget and len(found) == 70
        lasting, others = ([found[k] for k in found if (kinds[k] in cc.SHORTEN_FIRST) == weak] for weak in (False, True))
        assert lasting == sorted(lasting, reverse=True) and others == sorted(others, reverse=True)  # 登録の古い順に並んでいる
        assert min(lasting) >= max(others), budget  # 恒久・継続・記録なしが、ほかより短くなることはない
        assert before is None or all(found[k] <= before[k] for k in found)  # 上限が小さいほど、短い
        before = found
        seen |= set(found.values())
    assert seen == {0, 1, 2, 3}


def test_changes_waiting_for_a_confirmation_are_left_out_before_the_text_of_a_decision(book):
    """確認待ちの行を省くのは、判断をどれも見出しにした後。判断を番号だけにするのは、確認待ちの行を省いた後。"""
    book.add(*many(40), *(propose(n, "end", f"d{n:03d}") for n in range(1, 6)))
    seen = set()
    for budget in range(9000, 2300, -100):
        out = book.text(budget)
        longest, shortest, waiting = (*(pick(forms(out).values(), default=0) for pick in (max, min)), "件の確認待ちがあります" in out)
        assert not waiting or longest <= 1, budget
        assert waiting or shortest >= 1, budget
        seen.add((longest, shortest, waiting))
    assert {(2, 1, False), (1, 1, True), (1, 0, True)} <= seen


def test_the_least_shortening_that_fits_is_used(book):
    """入りきる中で、最も詳しい形にする。内容が欠けると説明の文が増えるので、欠けない形で入るときに、欠ける形を選ばないことも確かめる。"""
    result = book.add(initial(500, "目的"), *many(30), *(propose(n, "end", f"d{n:03d}") for n in range(1, 7))).load()
    items = {"purposes": cc.shown_purposes(result), "active": result["active"], "pending": result["pending"], "replaced": [], "repo": []}
    steps = cc.shrink_steps(items)
    texts = [cc.assemble(result, "s", None, items, {(a, b): c for a, b, c in steps[:n]}, 5000) for n in range(len(steps) + 1)]
    lengths = [cc.output_length(text) for text in texts]
    partial = [f"retrieval={ctx.PARTIAL}" in text for text in texts]
    assert partial == sorted(partial) and any(b > a for a, b in zip(lengths, lengths[1:]))  # 欠け始める所で、いったん長くなる
    for budget in {length + more for length in lengths for more in (-1, 0, 1)}:
        used = texts.index(cc.render_obtained(result, "s", None, budget=budget).replace(f"（{budget}文字）", "（5000文字）"))
        fitting = [n for n, length in enumerate(lengths) if length <= budget]
        assert used == min(fitting, default=len(steps)) or abs(used - min(fitting)) <= 2 and partial[used] == partial[min(fitting)], budget
    levels = {}
    for section, n, level in steps:  # どの項目も、だんだん短くなるだけ
        assert levels.get((section, n), cc.FULL) < level
        levels[section, n] = level
    assert all(levels["active", n] == cc.COUNT for n in range(30)) and levels["purposes", 0] == cc.CONTENT


def test_the_lines_of_decisions_registered_before_are_not_changed(book):
    """これまでに登録した判断の行は、1文字も変わらない。"""
    book.add(add(1, "ログは残す", reason="確かめるため", effective_text="当面"), *(add(n, f"方針{n}") for n in range(2, 11)))
    lines = book.text().split("\n")
    at_ = lines.index("## 現在有効な判断（10 件中 10 件）")
    assert lines[at_ + 1:at_ + 3] == ["- d001 「ログは残す」", "  理由: 「確かめるため」 / 時期の表現: 「当面」 / 根拠の発言: 「ログは残すことにします」"]
    assert lines[at_ + 3:at_ + 21] == [x for n in range(2, 11) for x in (f"- d{n:03d} 「方針{n}」",
                                                                       f"  理由: 記録なし / 根拠の発言: 「方針{n}ことにします」")]
    assert ("登録のしかた: 対話での利用者の発言から登録 10 件（承認の操作の記録が、判断のログに無い形です。未承認という意味ではありません）。"
            in lines)  # 「承認 0 件」とは書かない


# --- 開発AI への受け渡し：承認・目的 ---


def test_the_kind_of_registration_is_always_told_apart(book):
    book.add(add(1, "対話からの方針"), approved(2, "候補からの方針", day=5, ai=["この案を推奨します"], nature="standing"))
    out = book.text()
    assert "登録のしかた: 利用者が文面を見て承認 1 件、対話での利用者の発言から登録 1 件（承認の操作の記録が、判断のログに無い形です。" in out
    assert cc.CANDIDATES_LINE in out and "未確認の候補" in cc.CANDIDATES_LINE
    assert ("  理由: 記録なし / 性質: 継続的な運用方針 / 承認: 2026-12-05 / 根拠の発言: 「それでお願いします」"
            " / 利用者が承認した AI の案: 「この案を推奨します」") in out
    assert out.count("承認: 2026") == 1
    for name, text in (("d001", "未承認という意味ではありません"), ("d002", f"利用者が文面を見て承認（dc002、{at(5)}）")):
        assert f"  登録のしかた: " in book.run("show", name)[1] and text in book.run("show", name)[1]
    data = json.loads(book.run("context", "--format", "json")[1])
    assert [d["approved"] for d in data["active"]] == [None, {"id": "dc002", "at": at(5)}] and data["approved_total"] == 1


def test_the_line_of_the_registration_does_not_show_a_zero(book):
    assert "\n登録のしかた: 利用者が文面を見て承認 2 件。\n" in book.add(approved(1, "方針1"), approved(2, "方針2")).text()
    assert "登録のしかた" not in book.add(*(propose(n, "end", f"d00{n}") for n in (1, 2))).confirm("dp001").confirm("dp002").text()


def test_an_unregistered_initial_purpose_is_stated(book):
    out = book.add(add(1, "方針")).text()
    assert "## このプロジェクトの目的（有効 0 件）\n- 当初の目的: 未登録" in out
    assert "## 目的（0 件）\n- 当初の目的: 未登録" in book.run("history")[1]
    out = book.add(approved(2, "壁打ちにも使う", **purpose("adds"))).text()  # ほかの目的があっても、当初の目的の代わりにはしない
    assert "## このプロジェクトの目的（有効 1 件）\n- 当初の目的: 未登録" in out and "- d002 目的の追加「壁打ちにも使う」" in out


def test_purposes_come_first_and_the_initial_one_is_shown_after_it_is_replaced(book):
    out = book.add(*aims(), add(3, "方針")).confirm().text()
    first, second, decisions = (out.index(x) for x in ("- d001 当初の目的（置き換え済み。その後の目的は d002）「自分の開発で、判断を忘れない」",
                                                       "- d002 目的の置き換え「チームの開発でも、判断を忘れない」", "## 現在有効な判断（1 件中 1 件）"))
    assert first < second < decisions and "## このプロジェクトの目的（有効 1 件）" in out
    assert f"登録: {at(1)}（利用者がこの日時に書いたもの。開発の初めの発言ではありません）" in out
    assert "以前の目的が" not in out  # 当初の目的は、もう示している
    book.add(approved(5, "記事も書く", status="pending", **purpose("restates", "d002")), propose(2, "correct", "d002", "d005"))
    assert "dp002 correct（目的 d002「チームの開発でも、判断を忘れない」） → 確認待ちの新しい目的 d005「記事も書く」" in book.text()
    out = book.confirm("dp002").text()
    assert "- ほかに、以前の目的が 1 件あります" in out and "- d005 目的の言い直し「記事も書く」" in out and "d002" in book.run("history")[1]


def test_purposes_are_whole_until_nothing_else_can_be_shortened(book):
    long = "目的の説明。" * 120  # 720 文字
    out = book.add(initial(1, long), approved(2, long + "その2", **purpose("adds", "d001")), *many(400, start=3)).text()
    assert f"「{long}」" in out and f"「{long}その2」" in out and cc.output_length(out) <= cc.MAX_TEXT_CHARS
    assert out.count("- d001 当初の目的") == 1  # 有効な当初の目的を、2回示さない
    huge = book.add(approved(500, "とても長い目的。" * 1200, day=7, **purpose("adds", "d001"))).text()
    assert cc.output_length(huge) <= cc.MAX_TEXT_CHARS and "retrieval=partial" in huge and "目的 1 件は途中まで" in huge
    assert f"「{long}」" in huge and "とても長い目的。…」" in huge and f"  登録: {at(7)} / 前の目的: d001\n" in huge  # 登録の日時は、必ず示す
    assert [d["id"] for d in book.load()["purposes"]["active"]] == ["d001", "d002", "d500"]


def test_a_project_with_only_purposes_has_no_active_decision(book):
    book.add(initial(1, "目的"))
    result = book.load()
    assert result["retrieval"] == ctx.NONE_ACTIVE and "目的の記録はあります" in result["message"] and result["active"] == []
    assert "登録のしかた" not in book.text() and "- d001 当初の目的「目的」" in book.text()


# --- 履歴 ---


def test_the_history_shows_what_was_changed_when_and_why(book):
    book.add(*aims()).confirm(day=5)
    code, out = book.run("history")
    assert code == cc.EXIT_OK and "目的と判断の記録は 2 件です。" in out and out.index("## 目的（2 件）") < out.index("## 判断（0 件）")
    assert "- d001（置き換え済み・当初の目的）「自分の開発で、判断を忘れない」" in out and "利用者が自分で書き、文面を見て承認（dc001" in out
    assert f"  {at(5)} dc003 置き換え。新しいものは d002「チームの開発でも、判断を忘れない」（利用者が確認して確定） / 理由: 「事情が変わったため」" in out
    assert f"  {at(5)} dc003 d001「自分の開発で、判断を忘れない」の置き換えとして、有効になった（利用者が確認して確定）" in out
    assert f"発言: 「d001 を変えます」（{at(1, '09:00')}）" in out and cc.CANDIDATES_LINE in out
    found = book.run("search", "判断を忘れない")[1]
    assert "- d001 当初の目的（置き換え済み。その後の目的は d002）「自分の開発で、判断を忘れない」（superseded）" in found
    assert "- d002 目的の置き換え「チームの開発でも、判断を忘れない」（active）" in found


def test_rejected_and_reverted_changes_stay_in_the_history(book):
    book.add(add(1, "方針A"), add(2, "方針B", status="pending"), propose(1, "replace", "d001", "d002"), add(3, "方針C"),
             propose(2, "end", "d003")).reject().confirm("dp002").revert("dc004").revert("dc001", day=4)
    out = book.run("history")[1]
    assert "- d001（登録取り消し）「方針A」" in out and "- d002（却下）「方針B」" in out
    assert out.count(f"  {at(2)} dj001 確認待ちの置き換えを却下した") == 2  # 前の判断と、有効にならなかった新しい判断の、両方に出る
    assert f"  {at(3)} dr001 終了（dc004）を取り消した" in out and f"  {at(4)} dr002 登録（dc001）を取り消した" in out
    assert "dp002 終了（確認待ち。確定していない）" in out and "- d003（有効）「方針C」" in out


def test_the_history_as_of_a_day_is_what_the_ledger_said_then(book):
    book.add(initial(1, "当初の目的", day=2)).add(add(2, "方針", day=3), approved(3, "新しい目的", day=3, status="pending", **purpose("replaces", "d001")),
                                                propose(1, "replace", "d001", "d003", day=3)).confirm(day=5)
    book.add(add(900, "ほかのプロジェクトの方針", day=6, project="other"))
    data = {day: json.loads(book.run("history", "--at", f"2026-12-{day:02d}", "--format", "json")[1]) for day in (1, 2, 4, 5)}
    assert [d["status"] for d in data[4]["items"]] == ["active", "active", "pending"] and data[4]["later"] == 1
    assert [d["status"] for d in data[5]["items"]] == ["superseded", "active", "active"] and data[5]["later"] == 0
    assert [d["id"] for d in data[2]["items"]] == ["d001"] and data[2]["later"] == 4 and data[2]["initial_purpose"] == "d001"
    assert data[1]["items"] == [] and data[1]["initial_purpose"] is None and "その後の記録は 5 件あります" in data[1]["message"]
    text = book.run("history", "--at", "2026-12-03T10:00:00+09:00")[1]  # 境目の時刻は、含める
    assert "時点: 2026-12-03T10:00:00+09:00 まで" in text and "- d003（確認待ち・目的の置き換え）" in text and " 1 件は、含めていません" in text


def test_the_history_is_complete_and_of_the_project_only(book):
    book.add(*many(150), add(900, "ほかの方針", project="other"), add(901, "長い方針。" * 100, reason="長い理由。" * 100))
    data = json.loads(book.run("history", "--format", "json")[1])
    assert len(data["items"]) == 151  # 件数・文字数の上限は無い
    assert (data["items"][-1]["statement"], data["items"][-1]["reason"]) == ("長い方針。" * 100, "長い理由。" * 100)
    assert all(d["events"][0]["event"] == "add" for d in data["items"])
    out = book.run("history")[1]
    assert "ほかの方針" not in out and all(f"- d{n:03d}（有効）" in out for n in range(1, 151))
    other = run("history", "--project", "someone", "--store", book.path)[1]
    assert "someone の記録はありません" in other and ctx.NOT_ABSENCE in other


@pytest.mark.parametrize("argv", [["history", "d001"], ["history", "--at", "12月3日"], ["history", "--at", ""], ["context", "--at", "2026-12-03"],
                                  ["show", "d001", "--at", "2026-12-03"]])
def test_wrong_arguments_of_the_history(book, argv):
    book.add(add(1, "方針"))
    code, out, err = run(*argv, "--project", PROJECT, "--store", book.path)
    assert code == cc.EXIT_USAGE and out == "" and "引数の誤り" in err


def test_the_history_of_an_unreadable_ledger_is_a_failure(book):
    missing = run("history", "--project", PROJECT, "--store", book.path)
    assert missing[0] == cc.EXIT_UNAVAILABLE and ctx.NOT_ABSENCE in missing[1]
    book.add(add(1, "方針")).path.write_bytes(book.path.read_bytes() + b"{broken\n")
    for later in (None, add(1, "同じ番号の方針", day=9)):  # 時点より後の行が壊れていても、矛盾していても、読めたことにしない
        if later:
            book.path.unlink()
            book.add(add(1, "方針")).add(later)
        code, out, _ = run("history", "--at", "2026-12-03", "--project", PROJECT, "--store", book.path)
        assert code == cc.EXIT_UNAVAILABLE and "[unavailable]" in out and "方針" not in out.split("）。", 1)[0]


def test_events_until_stops_at_the_first_later_record():
    """時計が戻った記録があっても、後の記録だけを先に適用しない（途中を抜くと、矛盾した状態になる）。"""
    events = [add(1, "a", day=1), add(2, "b", day=5), add(3, "c", day=2), {**add(4, "d"), "timestamp": None}]
    assert dm.events_until(events, None) == events
    assert [e["decision_id"] for e in dm.events_until(events, datetime.fromisoformat(at(3)))] == ["d001"]
    assert dm.events_until(events, datetime.fromisoformat(at(5))) == events  # 日時の無い記録は、前の記録と同じ所にあるとみなす


# --- 記録の内容による偽装と、読み取りだけであること ---


def poisoned(bad):
    """足した項目のすべての文字列に、偽装の文字列を入れた台帳（形の検証は通る）。"""
    said = {"said": bad, "ai": [bad], "statement": bad}
    swap = {"evidence": bad, "end_evidence": bad, "utterance": bad, "change_reason": bad, "uttered_at": bad}
    texts = {"presented": bad, "approval_input": bad, "timestamp": bad, "uttered_at": bad}
    return [initial(1, bad, **texts, **purpose("initial", about=bad)),
            approved(2, day=1, **said, **texts, status="pending", **purpose("replaces", "d001", about=bad)), propose(1, "replace", "d001", "d002", **swap),
            approved(3, day=1, **said, **texts, nature="durable", nature_basis=quote(bad, bad), reason=bad, effective_text=bad),
            approved(4, day=1, **said, **texts, status="pending", **purpose("restates", "d001")), propose(2, "correct", "d001", "d004", **swap),
            propose(3, "end", "d003", **{**swap, "candidate": source(3, bad, [bad])})]


@pytest.mark.parametrize("bad", PAYLOADS)
def test_the_added_items_cannot_forge_the_structure(book, bad):
    confirm = {**CONFIRMED, "presented": bad, "approval_input": bad, "timestamp": bad}

    def outputs(events, day):
        book.path.unlink(missing_ok=True)
        change = {**propose(1, "replace", "d001", "d002"), "event": "change", "change_id": "dc009", **(confirm if day is None else CONFIRMED)}
        book.add(*events, change)
        assert ctx.load_context(book.path, PROJECT)["outcome"] == "obtained"
        return [book.run(*argv)[1] for argv in (["context"], ["history"], ["show", "d001"], ["show", "d003"], ["search", "a"], ["pending"])]
    clean, forged = outputs(poisoned("a"), 1), outputs(poisoned("a" + bad), None)
    for n, (before, after) in enumerate(zip(clean, forged)):
        assert_structure_intact(after, 0 if n else 2)
        assert [x for x in structural_lines(after) if not x.startswith("<<<")] == [x for x in structural_lines(before) if not x.startswith("<<<")]


@pytest.mark.parametrize("bad", PAYLOADS)
def test_the_shortened_forms_cannot_forge_the_structure(book, bad):
    """1行・見出し・番号だけに縮めた形でも、記録の内容が、出力の印や見出しにならない。"""
    natures = tuple(dm.NATURES)
    book.add(approved(1, bad * 60, said=bad, **purpose("adds", about=bad)), *(add(n, bad + words(n, 75), nature=natures[n % 6]) for n in range(2, 90)))
    seen = set()
    for budget in range(26000, 2600, -1200):
        out = book.text(budget)
        assert_structure_intact(out, 2)
        assert [x for x in structural_lines(out) if x.startswith("#")] == [
            "# 忘れないAI：このプロジェクトの判断の記録（読み取り専用）", "## このプロジェクトの目的（有効 1 件）",
            f"## 現在有効な判断（88 件中 {sum(form > 0 for form in forms(out).values())} 件）", "## 確認待ちの変更（0 件中 0 件）— 確定していません",
            "## 有効な判断が置き換えた以前の判断（現在の方針ではありません。終了・置き換え・訂正済みは全部で 0 件）", "## この記録の使い方"]
        seen |= set(forms(out).values())
    assert seen >= {0, 1, 2}


def test_reading_never_changes_the_ledger(book):
    book.add(*aims(), *many(150, start=3)).confirm()
    before = tree(book.path.parent)
    for argv in (["context"], ["context", "--hook"], ["history"], ["history", "--at", "2026-12-01"], ["show", "d001"], ["search", "方針"], ["pending"]):
        for fmt in ("text", "json"):
            run(*argv, "--format", fmt, "--project", PROJECT, "--store", book.path)
    assert tree(book.path.parent) == before


# --- 前の版のコード ---

OLD_CODE = """
import json, sys
from pathlib import Path
import ai_context_memory
from ai_context_memory import context, decisions as dm
path = Path(sys.argv[1])
state, given = dm.load_state(path), context.load_context(path, sys.argv[2])
print(json.dumps({"code": ai_context_memory.__file__, "status": {k: d["status"] for k, d in state["decisions"].items()},
                  "statement": {k: d["statement"] for k, d in state["decisions"].items()},
                  "outcome": given["outcome"], "active": [d["id"] for d in given["active"]]}))
"""


@pytest.mark.parametrize("commit", ["6d647ca", "8219f6b", "c842e61"], ids=["MVP21", "D2", "D3-1"])
def test_an_older_version_reads_the_added_items(book, tmp_path, commit):
    """足した項目のある台帳は、前の版のコードでも読める（項目は無視され、目的は判断の1つに見える）。"""
    book.add(*aims(), approved(3, "候補からの方針", nature="durable"), add(4, "これまでの方針")).confirm().revert("dc005").confirm(day=4)
    try:
        archive = subprocess.run(["git", "archive", "--format=tar", commit, "src"], cwd=ROOT, capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("git を実行できません")
    if archive.returncode != 0:
        pytest.skip(f"コミット {commit} を取り出せません")
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(tmp_path / commit, filter="data")
    done = subprocess.run([sys.executable, "-X", "utf8", "-c", OLD_CODE, str(book.path), PROJECT], capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONPATH": str(tmp_path / commit / "src")}, timeout=60)
    assert done.returncode == 0, done.stderr
    old = json.loads(done.stdout)
    assert commit in old["code"]
    assert old["status"] == book.status() == {"d001": "superseded", "d002": "active", "d003": "active", "d004": "active"}
    assert old["statement"] == {k: d["statement"] for k, d in book.state["decisions"].items()}
    assert old["outcome"] == "obtained" and old["active"] == ["d002", "d003", "d004"]
