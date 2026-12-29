"""人による承認（MVP23 の D3 の段階3）。会話の候補を、人が確かめて判断のログへ登録するときの「見せるもの」と「書くもの」。

画面からも、書き込みからも切り離してある（同じものを、別の画面からも使えるようにするため）。AI は呼ばない。ファイルへ書くのは、
Desk.record（「承認しない」の記録）だけで、判断のログへ書くのは、これまでどおり対話の CLI の ChatSession だけ（判断 d007）。

    Request   人が選んだこと（どの候補を、どうするか）
    prepare   → Prepared（見せる文面 lines・prompt と、書くもの drafts）
    承認      → 見せた確認コードが入力されたら、保存先から読み直して、もう一度 prepare する。前と少しでも違えば、書かない

決まり（docs/approval.md）:
- AI の読み取りや結び付けだけでは、登録も変更もしない。書くのは、人が候補を選び、見せた文面の確認コードを入力したものだけ
- 登録済みの判断を変えるのは、1件ずつ。どの判断を、どう変えるかは、人が選ぶ（AI が結んだ相手を、自動で対象にしない）
- まだ決まっていないもの、「宛先違い」とされたもの、個別の作業の目的は、まとめて承認できない（1件ずつなら、注意を見たうえで承認できる）
- 登録する文面・理由・時期は、見せたものと同じ文字列だけを書く。直したときは、AI の元の文も残す
- 承認は、見せた内容と、見せた相手（関係する登録済みの判断）にだけ効く。相手も出典に残し（about）、後の読み取りで加わった相手を、承認済みとしない
"""

import math
import unicodedata
from copy import copy
from dataclasses import dataclass, field, replace

from . import candidates as cand
from . import decisions as dm
from . import devlog, intake
from .confirmation import with_code
from .locking import LockBusy

MAX_AT_ONCE = 10  # 1回の y で扱う候補の数
NEAR_STATEMENT = 0.3  # 文が近いとみなす境目（続いた2文字の組の重なり）。並べて見せるためだけに使い、登録してよいかは決めない
MAX_NEAR = 5  # 文が近いものとして見せる、登録済みの判断の数

# 操作の種類（Request.kind）。会話での「却下」、判断のログの「却下」（/reject）と、「承認しない」は、別のもの
APPROVE, DISAPPROVE, RESTORE, PURPOSE = "approve", cand.DISAPPROVE, cand.RESTORE, "purpose"
KIND_LABELS = {APPROVE: "承認", DISAPPROVE: "承認しない", RESTORE: "「承認しない」の取り消し", PURPOSE: "当初の目的の登録"}

# 承認のしかた（Request.how）。NEW と ADD は、いまある判断を変えない。ADD は、AI が登録済みの判断に結んだ候補を、別の判断として登録する
NEW, ADD, EMPHASIS, REPLACE, CORRECT, END = "new", "add", "emphasis", dm.OP_REPLACE, dm.OP_CORRECT, dm.OP_END
CHANGES = (REPLACE, CORRECT, END)
TARGETED = (*CHANGES, EMPHASIS)  # 対象（登録済みの判断・目的）を、人が指定するもの
HOW_LABELS = {NEW: "登録", ADD: "別の判断として登録", EMPHASIS: "重点の変更として登録", REPLACE: "置き換え", CORRECT: "訂正", END: "終了"}
VERBS = {REPLACE: "置き換え", CORRECT: "訂正し", END: "終了し"}  # 「ます」「ますか」「ました」が続く形
# 目的の区分。目的では、承認のしかたがそのまま区分になる
ROLES = {NEW: dm.ROLE_ADDS, ADD: dm.ROLE_ADDS, EMPHASIS: dm.ROLE_EMPHASIS, REPLACE: dm.ROLE_REPLACES, CORRECT: dm.ROLE_RESTATES}

STATEMENT, NATURE, REASON, WHEN = "statement", "nature", "reason", "when"
FIELD_LABELS = {STATEMENT: "内容", NATURE: "方針の性質", REASON: "理由", WHEN: "時期"}
UNSETTLED = ("raise", "defer", "unclear")  # まだ決まっていないと読まれたもの
LIVING = (dm.STATUS_ACTIVE, dm.STATUS_PENDING)
KEPT = "内容・理由・根拠は記録に残ります。ほかの判断は変えません"


class ApprovalError(dm.DecisionError):
    """見せられない・書けない理由。メッセージはそのままユーザーに表示できる。"""


@dataclass(frozen=True)
class Request:
    """人が選んだこと。edits は {候補の ID: {直す項目: 内容}} で、承認するまでは、どこにも保存しない。"""

    kind: str
    ids: tuple = ()  # 候補の ID。RESTORE では、取り消す確認の記録の ID
    how: str = NEW
    target: str = None
    edits: dict = field(default_factory=dict)
    text: str = None  # PURPOSE の文、DISAPPROVE のメモ


@dataclass
class Prepared:
    """見せるものと、承認されたときに書くもの。同じ値なら、見せたときと内容が変わっていない。"""

    kind: str
    name: str  # 記録に残す、対象の名前
    lines: list
    prompt: str
    transactions: int  # 見たときの、判断のログの行数
    drafts: list = field(default_factory=list)  # 判断のログに書くもの [(1件分の見せた文面, イベント)]
    listed: list = field(default_factory=list)  # 確認の記録に書く候補
    memo: str = None

    @property
    def presented(self):
        return "\n".join([*self.lines, self.prompt])

    def with_code(self, code):
        """（y/N）の代わりに、確認コードで答える文面にしたもの。記録に残す文面も、見せるものと同じにする。"""
        return replace(self, prompt=with_code(self.prompt, code), drafts=[(with_code(shown, code), events) for shown, events in self.drafts])

    def events(self, approval_input, timestamp):
        """判断のログに書くイベント。承認した登録と変更に、見せた文面と入力を付ける。"""
        made = []
        for presented, events in self.drafts:
            signed = {"mode": dm.MODE_CONFIRMED, "presented": presented, "approval_input": approval_input}
            made += [{**e, **(signed if e["event"] != dm.EVENT_PROPOSE else {}), "timestamp": timestamp} for e in events]
        return made


class Desk:
    """候補・会話・判断のログの場所。毎回、保存先から読み直す（前に読んだ内容を基に書かないため）。"""

    def __init__(self, store, devlog_store, decisions_path, project):
        self.places = (store, devlog_store, decisions_path, project)

    def book(self):
        return self._read(lambda: cand.Candidates(*self.places, missing_ok=True))

    def prepare(self, request):
        return self._read(lambda: prepare(self.book(), request))

    def record(self, prepared, approval_input):
        """「承認しない」か、その取り消しを、候補の保存先に記録する。判断のログには書かない。"""
        store, _, _, project = self.places
        return self._read(lambda: cand.save_review(store, project, prepared.kind, prepared.listed, memo=prepared.memo,
                                                   presented=prepared.presented, input=approval_input))

    @staticmethod
    def _read(work):
        try:
            return work()
        except (cand.CandidateError, devlog.DevlogError, intake.IntakeError, LockBusy, OSError) as e:
            raise ApprovalError(str(e)) from e


def prepare(book, request):
    """人が選んだことから、見せるものと書くものを作る。できないときは、理由を付けて ApprovalError。何も書かない。"""
    _need(request.kind in KIND_LABELS, f"知らない操作です: {request.kind}")
    made = {APPROVE: _approve, DISAPPROVE: _disapprove, RESTORE: _restore, PURPOSE: _purpose}[request.kind](book, request)
    made.lines = [devlog._printable(line) for line in made.lines]
    if made.drafts:
        made.drafts = [(devlog._printable(shown), events) for shown, events in made.drafts]
        dm.replay([*book.ledger.events, *made.events("y", intake.now_iso())])  # 見せる前に、書けることを確かめる
    return made


def _need(condition, message):
    if not condition:
        raise ApprovalError(message)


def clean(text, name):
    """人が書いた文を1行にして返す。画面で見えない文字があれば断る（見せたものと、登録するものを、同じにするため）。"""
    line = " ".join(text.split())
    _need(line, f"{name}が空です")
    _need(not any(unicodedata.category(c) in ("Cc", "Cf", "Cs", "Co") for c in line), f"{name}に、画面で見えない文字が入っています。書き直してください")
    return line


# --- 候補を選ぶ ---


class _View:
    """候補の状態。1件分の準備の中で使い回す。

    ahead は、同じ y で先に登録するイベント。もう登録したものとして計算するので、まとめて承認するときも、1件ずつ承認するときと同じ確認になる。
    """

    def __init__(self, book, ahead=()):
        if ahead:
            book = copy(book)
            book.ledger = copy(book.ledger)
            book.ledger.events = [*book.ledger.events, *ahead]
        self.book = book
        self.ahead = {e["decision_id"]: e["candidate"]["id"] for e in ahead if e["event"] == dm.EVENT_ADD}
        self.events, self.state = book.state()
        self.old = {e.id for r in book.earlier for e in r.events}
        self.ledger = dm.replay(book.ledger.events)
        self.registered = {k: e.registered for k, e in self.events.items() if e.registered}

    def candidate(self, key):
        event = self.events.get(key)
        _need(event is not None, f"{key} は、いまは使っていない読み取りです（読み直しで置き換わりました）。いまの候補から選び直してください"
              if key in self.old else f"候補が見つかりません: {key}")
        _need(not event.registered, f"{key} は、登録済みの{dm.KIND_LABELS[event.kind]}です。候補の番号か ID を指定してください")
        return event

    def choose(self, ids, what):
        _need(ids, f"{what}候補を選んでください")
        _need(len(ids) <= MAX_AT_ONCE, f"1回に選べるのは {MAX_AT_ONCE} 件までです（{len(ids)} 件が選ばれています）")
        _need(len(set(ids)) == len(ids), "同じ候補が、重ねて選ばれています")
        return sorted((self.candidate(k) for k in ids), key=lambda e: e.order)

    def about(self, event):
        """AI の読み取りで、この候補が受けている登録済みの判断。(その下にまとめられているもの, 変える・やめる・採らないと読まれたもの, 結ばれているもの全部)。"""
        inside = {k for k in self.state.places(event.id) if k in self.registered}
        ending = cand.aims(event, self.events, self.state)[1]
        linked = {k for ref, *_ in (*event.follows, *event.same, *event.relations) for k in self.state.places(ref) if k in self.registered}
        return inside, ending, inside | ending | linked

    def reach(self, event):
        """AI が、直接か、ほかの発言を通して結んでいる、登録済みの判断の全部。文面で見せる（出典に残す相手は、この中に入る）。"""
        topic = self.topic(event)
        related = cand.topic_json(topic, self.events, self.state)["related_registered"] if topic else ()
        return {*self.about(event)[2], *cand.aims(event, self.events, self.state)[0], *related}

    def source(self, event):
        """AI が結んでいる相手（about）も付けた出典。後の読み取りで相手が変わったとき、この確認が当てはまらないと分かるように（candidates.shifted）。"""
        return {**source_of(event), "about": self.order(cand.aims(event, self.events, self.state)[0])}

    def reading_lines(self, event):
        """元の読み取り。引用のある行の全体・AI の案・会話での状態・後の発言・印。"""
        topics = {k: cand.topic_json(self.state.topics[k], self.events, self.state) for k in self.state.places(event.id)}
        return cand._reading_lines(event.id, list(topics), topics, self.events)

    def topic(self, event):
        return self.state.topics.get(event.id)

    def before(self, event):
        return self.book.before(event, self.events, self.state)

    def reread(self, event):
        """前に、同じ所の候補から承認した、登録済みの判断（いまの読み取りは、承認したものと違う）。同じ件を、二重に登録しないため。"""
        return list(dict.fromkeys(d["id"] for d in self.before(event)["registered"] if d["reread"]))

    def label(self, key):
        """登録済みの判断の1行。"""
        d = self.registered[key]
        return f"{key}（{'一緒に登録するもの' if key in self.ahead else cand._registered_label(d)}）「{cand._one_line(d['statement'])}」"

    def order(self, keys):
        return sorted(keys, key=lambda k: self.events[k].order)


def source_of(event):
    """候補の出典。判断のログ（candidate）と、確認の記録の両方に、同じ形で書く。"""
    def place(q):
        return q and {k: q[k] for k in ("utterance_id", "quote", "start", "end")}
    found = {"id": event.id, "content_sha256": cand.content_sha256(event), "session_id": event.session_id, "utterance_id": event.utterance_id,
             "kind": event.kind, "event": event.event, "statement": event.statement, "evidence": [place(q) for q in event.evidence],
             "ai": [place(q) for q in event.ai], "nature": event.nature, "level": event.level, "flags": list(event.flags), "read_at": event.read_at}
    # 直したときに、AI が何を抜き出していたかが分かるように残す。「宛先違い」とされたまま承認したことも残す
    extra = {"reason": event.reason, "when": event.when, "misdirected": event.misdirected}
    return {**found, **{k: place(q) for k, q in extra.items() if q}}


# --- 承認 ---


def _approve(book, request):
    view, how = _View(book), request.how
    _need(how in HOW_LABELS, f"知らない承認のしかたです: {how}")
    chosen = view.choose(request.ids, "承認する")
    _need(len(chosen) == 1 or how == NEW, f"「{HOW_LABELS[how]}」は、1件ずつ承認してください")
    prompt = (f"以上の {len(chosen)} 件を登録しますか？（y/N）" if len(chosen) > 1 else
              f"{request.target} を{VERBS[how]}ますか？（y/N）" if how in CHANGES else "登録しますか？（y/N）")
    made, blocks = Prepared(APPROVE, "・".join(e.id for e in chosen), [], prompt, book.ledger.transactions), []
    for number, event in enumerate(chosen, start=1):
        if made.drafts:
            view = _View(book, made.events("y", intake.now_iso()))
        _check_open(view, event)
        target, edits = _target(view, event, request) if how in TARGETED else None, request.edits.get(event.id) or {}
        if how == NEW:
            _check_new(view, event, len(chosen))
        values = _values(event, edits, how)
        if how != END:
            same = next((k for k, d in view.registered.items() if d["kind"] == event.kind and d["status"] in LIVING
                         and dm._same_statement(d["statement"], values[STATEMENT])), None)
            _need(same is None, f"同じ内容の{dm.KIND_LABELS[event.kind]}があるので、登録しません: {same and view.label(same)}（候補 {event.id}）"
                                + "。新しく登録せずに、対象をやめるだけなら end を選んでください" * (how in CHANGES))
        events = _draft(view, event, values, how, target, book.project)
        block = _block(view, event, values, how, target, events)
        if how == END and edits.keys() - {REASON}:
            block.append("[注意] 終了では、新しい判断を登録しないので、直した内容・方針の性質・時期は使いません")
        blocks.append([f"{number}件目：" + block[0], *block[1:]] if len(chosen) > 1 else block)
        made.drafts.append(("\n".join([*blocks[-1], prompt]), events))
    made.lines = [line for block in blocks for line in (*block, "")][:-1]
    return made


def _check_open(view, event):
    """もう承認したものを、重ねて登録しない。"""
    verdict = view.state.reviewed.get(event.id)
    if verdict and verdict["status"] == cand.APPROVED:
        done = "・".join(cand._approved_as(a) for a in verdict["approvals"])
        raise ApprovalError(f"候補 {event.id} は、承認済みです（{done}）。やり直すなら、先に /revert で登録か変更を取り消してください")
    if verdict and verdict["status"] == cand.WAITING:
        proposal = next(a["proposal"] for a in verdict["approvals"] if a["proposal"])
        raise ApprovalError(f"候補 {event.id} は、前に承認した変更の確定を取り消し、確認待ちです（{proposal}）。"
                            f"もう一度確定するには /confirm {proposal}、やめるには /reject {proposal}")


def _check_new(view, event, count):
    """新しく登録するだけの承認で、登録済みの判断に関わるものや、まとめて承認すると見落としやすいものを止める。"""
    inside, ending, _ = view.about(event)
    alive = {k for k in inside | ending if view.registered[k]["status"] in LIVING}
    beside = [view.ahead[k] for k in view.order(alive) if k in view.ahead]
    _need(not beside, f"候補 {event.id} は、一緒に選んだ候補 {'・'.join(beside)} と同じ件か、それを変える・やめるものと読まれているため、"
                      "まとめては承認できません。1件ずつ承認してください")
    if alive:
        names = "・".join(view.order(alive))
        what = f"「{cand.EVENT_LABELS[event.event]}」" if ending & alive else "同じ内容か、続けるという発言"
        role = "追加" if event.kind == cand.PURPOSE else "別の判断"
        raise ApprovalError(
            f"候補 {event.id} は、登録済みの {names} への{what}と読まれています。自動では、どちらとも決めません。次のどれかを選んで、1件だけで承認してください："
            f"置き換え（replace）・訂正（correct）・終了（end）は、対象の番号も付けます。いまある{dm.KIND_LABELS[event.kind]}を残し、{role}として登録するなら add です")
    alone = [(event.event in UNSETTLED, f"まだ決まっていない（{cand.EVENT_LABELS[event.event]}）と読まれている"),
             (event.misdirected, "「宛先違い」とされている"), (event.kind == cand.PURPOSE and event.level != "project", "プロジェクト全体の目的とは読まれていない"),
             (view.reread(event), f"前に、同じ所の候補を承認している（{'・'.join(view.reread(event))}）")]
    why = [text for found, text in alone if found]
    _need(count == 1 or not why, f"候補 {event.id} は、{'、'.join(why)}ため、まとめては承認できません。1件だけで承認してください")


def _target(view, event, request):
    """人が指定した対象。有効で、種類が同じものに限る。"""
    how, key = request.how, request.target
    _need(key, f"{HOW_LABELS[how]}の対象（d001 など）を指定してください")
    target = view.registered.get(key)
    _need(target is not None, f"このプロジェクトに {key} という判断・目的はありません")
    _need(target["status"] == dm.STATUS_ACTIVE, f"{dm.name_of(target)} は、いま有効ではありません（{dm.STATUS_LABELS[target['status']]}）")
    _need(how != EMPHASIS or event.kind == cand.PURPOSE, "重点の変更は、目的だけに使います")
    _need(target["kind"] == event.kind, f"{dm.name_of(target)} と候補 {event.id}（{cand.KIND_LABELS[event.kind]}）は、種類が違います")
    return target


def _given(event):
    """AI の読み取りのままの値 {項目: 値}（理由と時期は、発言の抜き出し）。"""
    return {STATEMENT: event.statement, NATURE: event.nature, REASON: event.reason and event.reason["quote"], WHEN: event.when and event.when["quote"]}


def _values(event, edits, how):
    """登録する値 {項目: 値}。直していない項目は、AI の読み取り。"""
    values = _given(event)
    for name, value in edits.items():
        _need(name in FIELD_LABELS, f"直せない項目です: {name}")
        _need(name != NATURE or event.kind == cand.DECISION, "方針の性質は、判断だけに付けます")
        _need(name != NATURE or value in dm.NATURES, f"知らない方針の性質です: {value}")
        values[name] = value
    return {k: v if v is None or k == NATURE else clean(v, FIELD_LABELS[k]) for k, v in values.items() if how != END or k == REASON}


def _draft(view, event, values, how, target, project):
    """判断のログに書くイベント（日時・見せた文面・入力は、承認のときに付ける）。"""
    ids = {"d": list(view.ledger["decisions"]), "dc": list(view.ledger["changes"]), "dp": list(view.ledger["proposals"])}

    def new_id(prefix):
        ids[prefix].append(dm._next_id(prefix, ids[prefix]))
        return ids[prefix][-1]
    common = {"project": project, "evidence": "\n".join(q["quote"] for q in event.evidence), "uttered_at": event.at.astimezone().isoformat()}
    source, events, made = view.source(event), [], None
    if how != END:
        inside, ending, _ = view.about(event)
        beside = view.order(k for k in inside | ending if view.registered[k]["status"] == dm.STATUS_ACTIVE) if how == ADD else []
        purpose = event.kind == cand.PURPOSE
        made = {"event": dm.EVENT_ADD, "change_id": new_id("dc"), "decision_id": new_id("d"),
                "status": dm.STATUS_PENDING if how in CHANGES else dm.STATUS_ACTIVE, "kind": event.kind, "statement": values[STATEMENT],
                "reason": values[REASON], "targets": [], "effective_text": None if purpose else values[WHEN], "related": [] if purpose else beside,
                "candidate": source, **common}
        if purpose:
            related = [k for k in ([target["id"]] if target else beside) if view.registered[k]["kind"] == cand.PURPOSE]
            made["purpose"] = {"role": ROLES[how], "related": related, "about_time": values[WHEN]}
        elif values[NATURE]:
            made["nature"] = values[NATURE]
            if event.nature_basis and values[NATURE] == event.nature:
                made["nature_basis"] = {k: event.nature_basis[k] for k in ("utterance_id", "quote", "start", "end")}
        events.append(made)
    if how in CHANGES:
        events.append({"event": dm.EVENT_PROPOSE, "proposal_id": new_id("dp"), "operation": how, "target_decision_id": target["id"],
                       "new_decision_id": made and made["decision_id"], "end_evidence": common["evidence"], "change_reason": values[REASON],
                       "checks": [], "hold_reason": dm.NO_AUTO_CHANGE, **({} if made else {"candidate": source}), **common})
        signed = {"mode": dm.MODE_CONFIRMED, "presented": "-", "approval_input": "-"}  # 確定のイベントの形を作るためだけの、仮の値
        waiting = dm.replay([*view.book.ledger.events, *({**e, **signed} if e["event"] == dm.EVENT_ADD else e for e in events)])
        change = dm.plan_confirmation(waiting, events[-1]["proposal_id"], None, None, None)
        new_id("dc")
        events.append({k: v for k, v in change.items() if k not in ("presented", "approval_input", "timestamp")})
    return events


# --- 承認で見せるもの ---


def _block(view, event, values, how, target, events):
    """1件分の文面。登録する内容、元の読み取り、関係しそうな登録済みの判断、注意の順。"""
    kind, changed = cand.KIND_LABELS[event.kind], events[0].get("decision_id")
    if how == END:
        lines = [f"{dm.name_of(target)} を終了します（新しい{kind}は登録しません）",
                 f"  いまの{kind}：{view.label(target['id'])}",
                 f"  終了の理由：{_quoted(values[REASON])}{_edited(event, values, REASON)}", f"  {target['id']} の{KEPT}", *_untouched(view, event, target)]
    else:
        lines = [f"{kind} {changed} として登録する内容" + (f"（{target['id']} を{VERBS[how]}ます）" if how in CHANGES else "")]
        lines += [f"  いまの{kind}：{view.label(target['id'])}"] if target else []
        lines.append(f"  {FIELD_LABELS[STATEMENT]}：「{values[STATEMENT]}」{_edited(event, values, STATEMENT)}")
        if event.kind == cand.PURPOSE:
            lines.append(f"  区分：{dm.PURPOSE_ROLES[ROLES[how]]}（プロジェクト全体の目的として登録します）")
        else:
            lines.append(f"  方針の性質：{dm.NATURES.get(values[NATURE], '記録なし')}{_edited(event, values, NATURE)}")
        lines += [f"  {FIELD_LABELS[k]}：{_quoted(values[k])}{_edited(event, values, k)}" for k in (REASON, WHEN)]
        if how in CHANGES:
            state = dm.STATUS_LABELS[dm.RESULT_STATUS[how]]
            lines += [f"  {target['id']} は「{state}」になります。{KEPT}", *_untouched(view, event, target)]
        elif how != NEW:
            beside = events[0]["related"] or (events[0].get("purpose") or {}).get("related") or []
            lines.append(f"  {'・'.join(beside) or 'いまある判断'} は、有効なまま残します")
    lines += ["元の読み取り（AI。人は未確認）", *("  " + line.removeprefix("- ") if number == 0 else line
                                      for number, line in enumerate(view.reading_lines(event)))]
    near, title = _near(view, event, target), "関係しそうな、登録済みのほかの判断" if target else "関係しそうな登録済みの判断"
    lines += [f"{title}（AI の結び付け・同じ発言・文の近さで探したもの。漏れがあります）" if near else
              f"{title}：見つかりませんでした（AI の結び付け・同じ発言・文の近さで探しました。無いとは限りません）"]
    lines += [f"  {view.label(k)}：{'・'.join(why)}" for k, why in near.items()]
    return lines + [f"[注意] {text}" for text in _cautions(view, event, values, how, target)]


def _untouched(view, event, target):
    """AI は変えると読んでいるのに、この承認では変えない判断。変えないことも、承認する内容なので、名指しで見せる。"""
    rest = [k for k in view.order(view.about(event)[1]) if k != target["id"] and view.registered[k]["status"] in LIVING]
    return [f"  {k} は、変えません（AI は、この発言を、{k} への「{cand.EVENT_LABELS[event.event]}」とも読んでいます）" for k in rest]


def _quoted(text):
    return f"「{text}」" if text else "記録なし"


def _edited(event, values, name):
    """直した項目の、AI の元の読み取り。直していなければ、性質の根拠だけを示す。"""
    given = _given(event)[name]
    if values[name] == (given and " ".join(given.split())):  # 登録する文は1行にするので、空白だけの違いは、直したことにしない
        if name == NATURE and event.nature_basis:
            return f"（AI の読み取り。根拠「{cand._one_line(event.nature_basis['quote'])}」）"
        return "（AI の読み取り）" if name == NATURE and given else "（利用者の発言の抜き出し）" if name in (REASON, WHEN) and given else ""
    was = dm.NATURES.get(given, "記録なし") if name == NATURE else given
    return f"（直しました。AI の{'元の文' if name == STATEMENT else '読み取り'}：{_quoted(was)}）"


def _near(view, event, target):
    """関係しそうな登録済みの判断 {ID: [見つけた理由]}。見せるだけで、登録してよいかも、対象も、ここでは決めない。"""
    found, (inside, ending, linked) = {}, view.about(event)
    grams = {k: cand._grams(d["statement"]) for k, d in view.registered.items() if d["kind"] == event.kind}
    mine = cand._grams(event.statement)
    likeness = {k: len(mine & g) / (math.sqrt(len(mine) * len(g)) or 1) for k, g in grams.items()}
    close = [k for k in sorted(likeness, key=likeness.get, reverse=True) if likeness[k] >= NEAR_STATEMENT][:MAX_NEAR]
    before = list(dict.fromkeys(d["id"] for d in view.before(event)["registered"]))
    for keys, why in ((inside, "AI が、この下にまとめた"), (ending, f"AI が、これへの「{cand.EVENT_LABELS[event.event]}」と読んだ"), (linked - inside - ending, "AI が結んだ"),
                      (view.reach(event) - linked, "AI が、ほかの発言を通して結んだ"), (before, "同じ発言から承認した"), (close, "文が近い")):
        for key in keys:
            if target is None or key != target["id"]:
                found.setdefault(key, []).append(why)
    return {k: found[k] for k in view.order(found)}


def _cautions(view, event, values, how, target):
    """承認する前に、人が気づくべきこと。"""
    verdict, topic, label = view.state.reviewed.get(event.id), view.topic(event), cand.EVENT_LABELS[event.event]
    notes = {n["type"] for n in topic.notes} if topic else set()
    before, again = view.before(event)["disapproved"], view.reread(event)
    linked = {*view.about(event)[2], *again}
    waiting = [p["proposal_id"] for p in dm.open_proposals(view.ledger, view.book.project) if target and target["id"] == p["target_decision_id"]]
    purpose, nature = event.kind == cand.PURPOSE, values.get(NATURE)
    checks = [
        (event.event in UNSETTLED, f"AI は、この発言を「{label}」と読んでいます。まだ決まっていないかもしれません"),
        (how == END and event.event not in cand.ENDING, f"AI は、この発言を「{label}」と読んでいます。やめるという発言か、原文で確かめてください"),
        (event.misdirected, "この発言は「宛先違い」とされています。このプロジェクトの判断か、原文で確かめてください"),
        (how == NEW and event.event == "change", "前に決めた内容を変えるという発言と読まれています。変える前の判断が登録済みなら、置き換え（replace）を選んでください"),
        (topic and topic.by and topic.state in (cand.WITHDRAWN, cand.DECLINED, cand.DEFERRED),
         f"会話の中で、後から「{cand.STATE_LABELS[topic.state] if topic else ''}」になったと読まれています。元の読み取りの、後の発言を確かめてください"),
        (notes & {"maybe_changed", "check_ended"}, "この後に、「変更」と読まれた発言があります。いまも有効な内容か、確かめてください"),
        ("candidate" in notes or "declined_decision" in notes, "この後に、変える・やめる・採らないと読まれた発言があります。いまも有効な内容か、確かめてください"),
        (how != END and nature == dm.NATURE_TASK_ONLY, "「その作業限り」の判断です。登録すると、これからの開発 AI にも渡り続けます"),
        (how != END and purpose and event.level != "project",
         f"プロジェクト全体の目的とは読まれていません（{cand.LEVELS.get(event.level, '範囲は不明')}）。登録すると、プロジェクト全体の目的になります"),
        (how != END and purpose and dm.initial_purpose(view.ledger["decisions"], view.book.project) is None,
         "当初の目的は、まだ登録されていません。この登録は、当初の目的にはなりません"),
        (target and target["id"] not in linked, f"AI は、この候補を {target['id'] if target else ''} に結び付けていません。対象が正しいか、確かめてください"),
        (waiting, f"この対象には、ほかの確認待ちの変更があります（{'・'.join(waiting)}）。この変更を確定すると、そちらは確定できなくなります"),
        (verdict, f"この候補は、前に「承認しない」としています（{(verdict or {}).get('review')}）。承認すると、登録が優先されます"),
        (before, f"前に、同じ所の候補を「承認しない」としています（{'・'.join(d['review'] for d in before)}）"),
        (again, f"前に、同じ所の候補を承認しています（{'・'.join(again)}）。いまの読み取りは、そのとき承認したものと違います"
                + "。同じ内容なら、登録すると二重になります" * (how in (NEW, ADD, EMPHASIS)))]
    return [text for found, text in checks if found]


# --- 承認しない・その取り消し ---

NOT_DELETED = "候補と発言は消えません。判断のログには書きません"


def _disapprove(book, request):
    _readable(book)
    view = _View(book)
    chosen = view.choose(request.ids, "「承認しない」とする")
    for event in chosen:
        _check_open(view, event)
        verdict = view.state.reviewed.get(event.id)
        _need(not verdict, f"候補 {event.id} は、もう「承認しない」としています（{(verdict or {}).get('review')}）")
    memo = clean(request.text, "メモ") if request.text else None
    lines = [f"「承認しない」と記録する候補 {len(chosen)} 件"]
    for event in chosen:
        lines += [*view.reading_lines(event), f"  AI が結んでいる登録済みの判断：{'・'.join(view.order(view.reach(event))) or 'なし'}（この記録では、どれも変わりません）"]
        lines += [f"  前に、同じ所の候補から承認した {'・'.join(view.reread(event))} も、そのままです"] * bool(view.reread(event))
    lines += [f"メモ：{_quoted(memo)}", f"{NOT_DELETED}。一覧に「{cand.VERDICT_LABELS[cand.DISAPPROVED]}」と示し、必ず見るものからは外します。後から取り消せます"]
    # 見せたときに関係していたできごとも残す。後から新しく結ばれた「決定」「変更」「維持」を、もう一度見せるため
    listed = [{**view.source(e), "around": sorted(view.state.near.get(e.id, ()))} for e in chosen]
    return Prepared(DISAPPROVE, "・".join(e.id for e in chosen), lines, "「承認しない」と記録しますか？（y/N）", book.ledger.transactions, listed=listed, memo=memo)


def _readable(book):
    _need(not book.broken_reviews, "確認の記録に、読めないものがあるため、書けません。acm-candidates verify で確かめてください: "
          + "、".join(b["path"] for b in book.broken_reviews[:3]))


def _restore(book, request):
    _readable(book)
    _need(len(request.ids) == 1, "取り消す確認の記録（rv0001 など）を、1つ指定してください")
    name, view = request.ids[0], _View(book)
    record = next((r for r in book.reviews if r["review_id"] == name), None)
    _need(record is not None, f"このプロジェクトに {name} という確認の記録はありません")
    _need(record["action"] == DISAPPROVE, f"{name} は、取り消しの記録です")
    listed = [c for r, c in book._disapproved() if r is record]
    _need(listed, f"{name} は、取り消し済みか、新しい記録で置き換わっています")
    lines = [f"{name} の「承認しない」を取り消す候補 {len(listed)} 件（未確認に戻ります）"]
    for c in listed:
        lines += view.reading_lines(view.events[c["id"]]) if book._is_current(c) else [f"- 「{c['statement']}」 {c['id']}（いまは使っていない読み取り）"]
    return Prepared(RESTORE, name, [*lines, f"{NOT_DELETED}。前の「承認しない」の記録も残ります"], "取り消しますか？（y/N）", book.ledger.transactions, listed=listed)


# --- 当初の目的 ---


def _purpose(book, request):
    """利用者が自分で書いた、当初の目的の登録。AI の読み取りは、どこにも使わない。"""
    ledger, text = dm.replay(book.ledger.events), clean(request.text or "", "目的の文")
    first = dm.initial_purpose(ledger["decisions"], book.project)
    _need(first is None, f"当初の目的は、{first['id'] if first else ''} として登録済みです（1つのプロジェクトに1つ）。登録そのものをやり直すなら、"
                         f"/revert {first['change_ids'][0] if first else ''} で取り消してから登録してください")
    same = next((d["id"] for d in dm.project_decisions(ledger, book.project)
                 if d["kind"] == cand.PURPOSE and d["status"] in LIVING and dm._same_statement(d["statement"], text)), None)
    _need(same is None, f"同じ内容の目的があります: {same}")
    name = dm._next_id("d", list(ledger["decisions"]))
    event = {"event": dm.EVENT_ADD, "change_id": dm._next_id("dc", list(ledger["changes"])), "decision_id": name, "status": dm.STATUS_ACTIVE,
             "kind": cand.PURPOSE, "statement": text, "reason": None, "targets": [], "effective_text": None, "related": [],
             "purpose": {"role": dm.ROLE_INITIAL, "related": [], "about_time": None}, "project": book.project, "evidence": None, "uttered_at": None}
    lines = [f"目的 {name} として登録する内容", f"  {FIELD_LABELS[STATEMENT]}：「{text}」", f"  区分：{dm.PURPOSE_ROLES[dm.ROLE_INITIAL]}（1つのプロジェクトに1つ）",
             "  あなたがいま書いた文を、AI を通さずに登録します。会話の候補から選んだものではありません",
             "  後から書いたものなので、開発の初めの発言とは扱わず、いつも登録した日時を添えて示します"]
    prompt = "当初の目的として登録しますか？（y/N）"
    return Prepared(PURPOSE, name, lines, prompt, book.ledger.transactions, drafts=[("\n".join([*lines, prompt]), [event])])
