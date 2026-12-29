"""確認専用の起動（ai-context-memory review）の画面。MVP23 の D3 の段階3。

会話の候補を人が見て、承認する・承認しない・何もしない、のどれかを選ぶ。どの候補も、確かめなくてよい（未確認のまま残る）。

- AI は呼ばない（NoAI）。ふつうの文を打っても、AI にも記録にも送らない。会話からの自動の登録も起きない
- 見せる内容と書く内容は approval.py にある。書き込みは、対話の CLI と同じ ChatSession だけが行う（起動時の点検・ロック・
  一次記憶への先書き・承認の入力の確かめ・取り消しを、そのまま使う）
- 登録も変更も、見せた文面の最後にある確認コード（毎回変わる。confirmation.Codes）を入力したときだけ。ほかの入力・空の入力・中断では、
  何も変えない。文面を見せる前に打たれていた文字や、まとめて貼り付けた行では、承認にならない
- 見るだけの操作（/list など）は、記録に残さない
"""

import re
import unicodedata
from pathlib import Path

from . import approval as ap
from . import candidates as cand
from . import cli, devlog, sources
from . import decisions as dm
from .chat import CONFIRMATION_APPLIED, CONFIRMATION_DECLINED, CONFIRMATION_FAILED, DECISION_KIND_LABELS, REVIEW_KINDS
from .confirmation import Codes
from .llm import LLMError

PLACES = {"候補の保存先": "ACM_CANDIDATES_DIR", "取り込み済みの会話の保存先": "ACM_DEVLOG_DIR"}
PAGE = 20  # /list の1回に示す件数
LAST_CHARS = 3000  # /source で、直前の AI の回答を示す長さ

HOW_WORDS = {ap.REPLACE: ("replace", "置き換え"), ap.CORRECT: ("correct", "訂正"), ap.END: ("end", "終了"), ap.ADD: ("add", "追加", "別"),
             ap.EMPHASIS: ("emphasis", "重点")}
HOW = {word: how for how, words in HOW_WORDS.items() for word in words}
FIELDS = {"文": ap.STATEMENT, "内容": ap.STATEMENT, "性質": ap.NATURE, "理由": ap.REASON, "時期": ap.WHEN}
CANDIDATE_ID = re.compile(r"ex-[0-9a-f]+\.\d+")  # 候補の ID（呼び出しの ID は、先頭だけでもよい）
NONE_WORDS = ("-", "なし")
RESET_WORDS = ("reset", "戻す")
NEXT_WORD = re.compile(r"[\s、,]*([^\s、,]+)")  # 番号の並びの、次の1つ
REVIEWED_WORDS, MERGED_WORDS, LAPSED_WORDS = ("済", "確認済み"), ("まとめ",), ("読み直し",)

HELP = """\
見る（何も残りません）
  /review            必ず見るもの（/review all なら、関係する決定と、結ばれなかった「変更」なども）
  /list              そのほかの、続く方針の決定など（新しい順。続きは /more）
  /list 4            残りの候補。/list まとめ は、登録済みの判断の下にまとめた発言、/list 済 は、確かめた候補
  /list 読み直し     前に承認したが、いまの読み取りは内容か相手が違うもの。/list 言葉 は、その言葉のある読み取り
  /show 番号         1件の経緯・根拠（/show d001 で、登録済みの判断）
  /source 番号       元の発言の全文と、指していた AI の回答
  /decisions [d001]  登録済みの判断と目的。/pending は、確認待ちの変更
承認する（文面の最後に出る確認コードを入力すると、登録。ほかの入力では、何も変わりません）
  /approve 1 3 5              新しい判断・目的の追加として登録（10 件まで）
  /approve 2 add              登録済みの判断に結ばれた候補を、いまの判断を残して、別の判断として登録
  /approve 2 replace d001     d001 を、この候補で置き換える（correct なら訂正、end なら終了。どれも1件ずつ）
  /approve 2 emphasis d011    目的 d011 を残して、重点の変更として登録
  /edit 2 文 新しい文         承認する前に直す（文・性質・理由・時期。「-」で無しに、/edit 2 戻す で元に）
  /purpose 目的の文           当初の目的を、自分で書いて登録（1つのプロジェクトに1つ）
承認しない・取り消す
  /disapprove 4 6 メモ        「承認しない」と記録する（候補は消えません。メモは省けます）
  /revert                     取り消せるものの一覧。/revert dc011 や /revert rv0001 で取り消す
  /confirm dp001              確認待ちの変更を確定する。/reject dp001 で却下する
終わる
  exit"""


class NoAI:
    """確認専用の起動での、AI の代わり。どの呼び出しも失敗にする（この起動では、会話も抽出も検索の計画も行わない）。"""

    turn = model = call_log_path = None

    def __getattr__(self, name):
        def refuse(*args, **kwargs):
            raise LLMError("確認専用の起動では、AI を呼びません")
        if name.startswith("__"):
            raise AttributeError(name)
        return refuse


class ReviewError(Exception):
    """始められない・受け付けられない理由。メッセージはそのままユーザーに表示できる。"""


def open_desk(store, devlog_store, decisions_path, project, at_terminal):
    """確認専用の起動の、場所を確かめる。どれも推測しない。確かめられなければ ReviewError。"""
    for (label, option), value in zip(PLACES.items(), (store, devlog_store)):
        if not value:
            raise ReviewError(f"{label}を、環境変数 {option} で指定してください")
        if not Path(value).is_dir():
            raise ReviewError(f"{label}がありません: {value}")
    if not decisions_path:
        raise ReviewError("判断のログのファイルを、環境変数 ACM_DECISIONS_FILE で指定してください（ふつうの対話の既定の場所は使いません）")
    if project is None:
        raise ReviewError("プロジェクトを、環境変数 ACM_PROJECT で指定してください（推測しません）")
    if not at_terminal:
        # 誤って別のプログラムの出力などを流し込まないため。文面が画面に出ないまま、答えを受け取らないため。人が承認したことを保証する仕組みではない
        raise ReviewError("確認専用の起動は、端末から直接使ってください（標準入力か標準出力が、端末ではありません）")
    try:
        place = cand.safe_store(store, devlog_store, decisions_path)
    except cand.CandidateError as e:
        raise ReviewError(str(e)) from e
    return ap.Desk(place, devlog_store, decisions_path, project)


def run_review(session, desk, input_fn=input, output_fn=print):
    """確認専用の対話。終了コードを返す。承認は、いつも確認コードで答える。"""
    session.desk, session.codes = desk, Codes()
    screen, code = Screen(session, desk, output_fn), 0
    try:
        screen.start()
        screen.loop(input_fn)
    except dm.DecisionError as e:
        output_fn(f"[エラー] {e}")
        code = 1
    except KeyboardInterrupt:
        # 書いている途中かもしれないので、終了の記録も書かない。次の起動で、一次記憶のイベントと照らし、足りない写しを補う
        output_fn("[中断] 途中で止めました。書いたかどうかは、次に起動したときに確かめてください（/decisions・/revert）")
        return 1
    for warning in session.close():
        output_fn(f"[警告] {warning}")
    output_fn("終了します。")
    return code


class Screen:
    def __init__(self, session, desk, output_fn):
        self.session, self.desk, self.output = session, desk, output_fn
        self.numbers = {}  # 候補の ID → 番号。この起動の間は、同じ候補に同じ番号を使う
        self.edits = {}  # 候補の ID → 直した項目。承認するまで、保存しない
        self.rest = []  # /list の続き
        self.watched = {}  # 前に示したとき、見落とすと困る欄に入っていたもの

    # 表示

    def say(self, *lines):
        for line in lines:
            self.output(devlog._printable(line))

    def number(self, key):
        return self.numbers.setdefault(key, len(self.numbers) + 1)

    def start(self):
        book, path = self.desk.book(), self.desk.places[2]
        waiting = len(dm.open_proposals(dm.replay(book.ledger.events), book.project))
        self.say("確認専用の起動です。AI は呼びません。ふつうの文を打っても、AI にも記録にも送りません。",
                 f"判断のログ：{path}（登録済み {len(book.ledger.at())} 件" + f"・確認待ちの変更 {waiting} 件。/pending" * bool(waiting) + "）",
                 f"候補の保存先：{book.store}")
        if not Path(path).exists():
            self.say("[確認] 判断のログは、まだありません。場所が違うときは、承認しないで終了し、ACM_DECISIONS_FILE を確かめてください")
        problem = self.session._decision_write_problem()
        if problem:
            self.say(f"[警告] いまは、見るだけです。登録も取り消しもできません：{problem}")
        self.say("")
        self.review()

    def loop(self, input_fn):
        while True:
            for warning in self.session.event_interruption_warnings():
                self.say(f"[警告] {warning}")
            try:
                text = input_fn("\n確認> ").strip()
            except (EOFError, KeyboardInterrupt):
                self.say("", *(f"[警告] {w}" for w in self.session.cancel_decision("入力が終了しました")))
                return
            waiting = self.session.awaiting_decision
            if text.lower() in cli.EXIT_COMMANDS:
                self.say(*(f"[警告] {w}" for w in self.session.cancel_decision("終了しました")))
                return
            if waiting and not text:
                self.say(*(f"[中止] {w}" for w in self.session.cancel_decision("何も入力されませんでした")))
            elif waiting:
                # 確認コードのほかの入力（コマンドを含む）は、すべて「実行しない」
                self.session.begin_turn()
                self.report(waiting, self.session.approve_decision(text))
            elif text:
                try:
                    self.command(text)
                except (ReviewError, dm.DecisionError, cand.CandidateError) as e:
                    self.say(f"[できません] {e}")
                except KeyboardInterrupt:  # 見ている途中の中断。まだ何も書いていない
                    self.session.abandon_prepared_decision()
                    self.say("", "[中断] 表示を止めました")

    # コマンド

    def command(self, text):
        name, rest = _cut(text)
        name = _word(name)
        action = {"/review": self.review, "/list": self.list, "/more": self.more, "/show": self.show, "/source": self.source, "/approve": self.approve,
                  "/edit": self.edit, "/disapprove": self.disapprove, "/purpose": self.purpose, "/decisions": self.decisions, "/pending": self.pending,
                  "/confirm": self.confirm, "/reject": self.reject, "/revert": self.revert, "/help": self.help}.get(name)
        if action is None:
            what = f"知らないコマンドです：{name}" if name.startswith("/") else "この起動では、文は受け取りません（AI にも記録にも送っていません）"
            raise ReviewError(f"{what}。使い方は /help")
        self.typed = text
        action(rest)

    def help(self, rest=""):
        self.say(*HELP.split("\n"))

    def review(self, rest=""):
        data, events = cand.review(self.desk.book())
        self.watched = _watched(data)
        self.say(data["notice"], *cand._summary_lines(data["summary"]), cand._purpose_line(data["initial_purpose"]), "",
                 *cand._must_lines(data, events, self.number))
        if _word(rest) in ("all", "全部"):
            self.say("", *cand._other_lines(data, events, self.number))
        self.say("", *_rest_lines(data), "", "承認は /approve 番号、承認しないなら /disapprove 番号、使い方は /help、終わるには exit")

    def list(self, rest):
        """そのほかの候補。新しい順に、1件1行で示す。"""
        word = _word(rest)
        book = self.desk.book()
        items, _, events = cand.list_topics(book)
        by_event = {k: i for i in items for k in i["events"]}
        if word in REVIEWED_WORDS:
            title, keys = "確かめた候補", {k for i in items for k in i["reviewed"]}
        elif word in LAPSED_WORDS:
            title, keys = cand.LAPSED_NOTE, {k for i in items for k in i["lapsed"]}
        elif word in MERGED_WORDS:
            title = "登録済みの判断の下にまとめた発言"
            keys = {k for i in items if i["origin"] == cand.LEDGER for k in i["events"][1:] if k not in i["must"] and k not in i["reviewed"]}
        elif word in ("", "2", "3", "4"):
            stages = (int(word),) if word else (2, 3)
            title, keys = "・".join(cand.STAGES[n] for n in stages), {i["id"] for i in items if i["stage"] in stages}
        else:
            found = [e for e in events.values() if not e.registered and word in _word(" ".join([e.statement, *(q["line"] for q in (*e.evidence, *e.ai))]))]
            title, keys = f"「{rest}」のある読み取り", {e.id for e in found}
        chosen = sorted((events[k] for k in keys), key=lambda e: e.order, reverse=True)
        self.say(f"## {title} {len(chosen)} 件（新しい順）")
        self.rest = [self._row(e, by_event[e.id], events) for e in chosen]
        self.more()

    def _row(self, event, item, events):
        """1件の行。承認済みなら、何を承認したか（どの判断を、どう変えたか）と、AI の文と違うときは、承認した文も示す。「」の中の文は、AI の読み取り。"""
        verdict, lapsed = item["reviewed"].get(event.id), item["lapsed"].get(event.id, ())
        state = cand._standing(cand.READING, item["state_label"], (), verdict, bool(lapsed)) if item["id"] == event.id else \
            f"{cand.EVENT_LABELS[event.event]}・{cand._checked(verdict, bool(lapsed))}"
        done = verdict["approvals"] if verdict else ()
        later = f"。後から「承認しない」とも記録 {verdict['review']}" if done and cand.closed_later(verdict) else ""
        inside = (f"（{'・'.join(map(cand._approved_as, done))}{later}）" if done else
                  f"（{item['id']} の下）" if item["id"] != event.id and item["origin"] == cand.LEDGER else "")
        kind = "目的・" * (event.kind == cand.PURPOSE)
        rest = [f"。承認した文「{a['statement']}」" for a in done if a["statement"] and a["statement"] != " ".join(event.statement.split())]
        rest += ["。この文は登録していません"] * bool(done and not any(a["statement"] for a in done))  # 終了だけを承認したもの
        rest += [f"。前に承認したもの：{k}「{events[k].statement}」" for k in lapsed]
        return event.id, f"{kind}{state}{inside} {cand._local(event.at)}「{event.statement}」{''.join(rest)}"

    def more(self, rest=""):
        if not self.rest:
            self.say("続きはありません")
            return
        page, self.rest = self.rest[:PAGE], self.rest[PAGE:]
        self.say(*(f"[{self.number(key)}] {line}" for key, line in page))
        if self.rest:
            self.say(f"ほかに {len(self.rest)} 件（続きは /more）")

    def show(self, rest):
        key = self.one(rest)
        self.say(*cand._show_lines(cand.show(self.desk.book(), key), self.number))
        if self.edits.get(key):
            self.say("いま直している内容（承認するまで、保存しません）：", *_edit_lines(self.edits[key]))

    def source(self, rest):
        """元の発言の全文と、利用者が指していた AI の回答の全文。引用だけでは分からない前後を確かめるため。"""
        book, key = self.desk.book(), self.one(rest)
        event, _ = cand.find_event(book, key)
        if event.registered:
            raise ReviewError(f"{key} は、登録済みの判断です。/decisions {key} で確かめてください")
        pointed = list(dict.fromkeys(q["utterance_id"] for q in event.ai))
        session = next(s for s in book.sessions if s.id == event.session_id)
        rows = [book.rows[(event.session_id, k)] for k in pointed]
        for row in rows:
            self.say(f"## AI の回答（{cand._local(row.moment)}・発言 {row.id}）", *row.shown.split("\n"), "")
        ids = [r.id for r in session.rows]
        before = session.rows[ids.index(event.utterance_id) - 1] if event.utterance_id in ids[1:] else None
        if not rows and before is not None and not before.user:
            cut = max(0, len(before.shown) - LAST_CHARS)
            self.say(f"## 直前の AI の回答（{cand._local(before.moment)}・発言 {before.id}。AI は、この回答を指しているとは読んでいません）",
                     *([f"（前の {cut} 文字を省いています）"] if cut else []), *before.shown[cut:].split("\n"), "")
        for utterance in dict.fromkeys(q["utterance_id"] for q in event.evidence):
            row = book.rows[(event.session_id, utterance)]
            self.say(f"## 利用者の発言（{cand._local(row.moment)}・発言 {row.id}）", *row.shown.split("\n"), "")
        self.say(f"セッション {event.session_id}")

    def approve(self, rest):
        keys, left = self.several(rest)
        words, how, target = left.replace("、", " ").replace(",", " ").split(), ap.NEW, None
        if words:
            how = HOW.get(_word(words[0]))
            if how is None:
                raise ReviewError(f"分からない指定です：{words[0]}（{'・'.join(w[0] for w in HOW_WORDS.values())} のどれか）")
            target = _word(words[1]) if len(words) > 1 else None
            if len(words) > 2 or (target and how not in ap.TARGETED):
                raise ReviewError(f"余分な指定があります：{' '.join(words[1:] if how not in ap.TARGETED else words[2:])}")
        edits = {k: dict(self.edits[k]) for k in keys if k in self.edits}
        self.ask(lambda: self.session.start_review(ap.Request(ap.APPROVE, tuple(keys), how, target, edits)), "候補の承認")

    def disapprove(self, rest):
        keys, memo = self.several(rest)
        self.ask(lambda: self.session.start_review(ap.Request(ap.DISAPPROVE, tuple(keys), text=memo or None)), "承認しない")

    def purpose(self, rest):
        if not rest:
            raise ReviewError("当初の目的の文を書いてください（例: /purpose 過去の判断を、次の開発で使えるようにする）")
        self.ask(lambda: self.session.start_review(ap.Request(ap.PURPOSE, text=rest)), "当初の目的の登録")

    def edit(self, rest):
        """承認する前に、文・性質・理由・時期を直す。画面の中だけに持ち、承認したときに、AI の元の内容と一緒に残る。"""
        first, rest = _cut(rest)
        key = self.one(first)
        event, current = cand.find_event(self.desk.book(), key)
        if event.registered or not current:
            raise ReviewError(f"{key} は、いま選べる候補ではありません")
        name, value = _cut(rest)
        if _word(name) in RESET_WORDS:
            self.edits.pop(key, None)
            self.say(f"[{self.number(key)}] 直した内容を捨てました。AI の元の内容に戻ります")
            return
        if name and name not in FIELDS:
            raise ReviewError(f"直せるのは {'・'.join(k for k in FIELDS if k != '内容')} です：{name}")
        if name and not (value or name == "性質"):
            raise ReviewError(f"{name}の、新しい内容を書いてください（無しにするには -）")
        if name == "性質" and not value:
            self.say("方針の性質（番号か名前で選びます）：", *(f"  {n} {label}" for n, label in enumerate(dm.NATURES.values(), start=1)))
            return
        if name:
            self.edits.setdefault(key, {})[FIELDS[name]] = _value(FIELDS[name], value)
        if self.edits.get(key):
            self.say(f"[{self.number(key)}] 直した内容（承認するまで、保存しません。/edit {self.number(key)} 戻す で捨てます）：", *_edit_lines(self.edits[key]))
        else:
            self.say(f"[{self.number(key)}] 直した内容はありません")

    def decisions(self, rest):
        self.say(*cli.format_decisions_overview(self.session, _word(rest) or None))

    def pending(self, rest=""):
        self.say(*cli.format_decision_proposals(self.session))

    def confirm(self, rest):
        self.operate("confirm", rest, dm.PROPOSAL_ID_PATTERN, "確認待ちの変更の ID（dp001 など。一覧は /pending）")

    def reject(self, rest):
        self.operate("reject", rest, dm.PROPOSAL_ID_PATTERN, "確認待ちの変更の ID（dp001 など。一覧は /pending）")

    def revert(self, rest):
        key = _word(rest)
        if cand.REVIEW_ID.fullmatch(key):
            self.ask(lambda: self.session.start_review(ap.Request(ap.RESTORE, (key,))), "「承認しない」の取り消し")
        elif key:
            self.operate("revert", rest, dm.CHANGE_ID_PATTERN, "取り消すもの（dc001 か rv0001 など。一覧は /revert）")
        else:
            kept = {}
            for record, c in self.desk.book()._disapproved():
                kept.setdefault((record["review_id"], record["at"]), []).append(c["statement"])
            self.say(*(cli.format_decision_revert_overview(self.session) or ["取り消せる登録・変更はありません"]),
                     *(f"[承認しない] {name}（{cand._local(sources.parse_time(at))}）：{'／'.join(f'「{s}」' for s in said)}。/revert {name} で取り消せます"
                       for (name, at), said in kept.items()))

    def operate(self, kind, rest, pattern, what):
        """対話の CLI と同じ操作（確認待ちの確定・却下、登録・変更の取り消し）。"""
        key = _word(rest)
        if not pattern.fullmatch(key):
            raise ReviewError(f"{what}を指定してください")
        self.record()
        cli.run_decision_operation(self.session, kind, key, self.say)

    # 選ぶ・尋ねる・結果

    def one(self, text):
        keys, left = self.several(text)
        if len(keys) != 1 or left:
            raise ReviewError("番号を1つ指定してください（番号は /review か /list で出ます）")
        return keys[0]

    def several(self, text):
        """先頭に並んだ番号（か、候補・登録済みの判断の ID）と、残りの文（書いたまま）。"""
        keys, left, by_number = [], "", {n: k for k, n in self.numbers.items()}
        while found := NEXT_WORD.match(text):
            word = _word(found[1])
            if word.isascii() and word.isdigit():
                if int(word) not in by_number:
                    raise ReviewError(f"番号 {word} は、まだ表示していません（番号は /review か /list で出ます）")
                keys.append(by_number[int(word)])
            elif CANDIDATE_ID.fullmatch(word):
                keys.append(cand.find_event(self.desk.book(), word)[0].id)
            elif not keys and dm.DECISION_ID_PATTERN.fullmatch(word):
                keys.append(word)
            else:
                left = text[found.start(1):].strip()
                break
            text = text[found.end():]
        if not keys:
            raise ReviewError("番号を指定してください（番号は /review か /list で出ます）")
        return keys, left

    def record(self):
        """登録・変更・取り消しを始めるコマンドを、利用者の操作として一次記憶に残す。見るだけのコマンドは残さない。"""
        self.session.begin_turn()
        self.say(*(f"[警告] {w}" for w in self.session.record_command(self.typed)))

    def ask(self, start, label):
        """文面と確認コードを見せて、答えを待つ。見せられないときは、理由を示して、何も待たない。"""
        started = start()
        self.record()
        try:
            self.say(f"[{label}]", *started["lines"], "", started["prompt"])
        except BaseException:
            self.session.abandon_prepared_decision()
            raise
        self.session.mark_decision_presented()

    def report(self, waiting, result):
        """承認の入力の結果。"""
        label = DECISION_KIND_LABELS[result.kind]
        if result.kind not in REVIEW_KINDS:
            cli.report_decision(result, self.say)
            if result.status != CONFIRMATION_APPLIED:
                return
            if result.kind == "revert":
                self._after_revert(result.event)
        elif result.status == CONFIRMATION_DECLINED:
            self.say(*(f"[確認] {w}" for w in result.warnings))
            self.say(f"[{label}] 実行しませんでした。何も変わっていません（候補は未確認のままです）" if result.kind != "restore" else
                     f"[{label}] 実行しませんでした。「承認しない」のままです")
            return
        elif result.status != CONFIRMATION_APPLIED:
            self.say(f"[{label}] {'書き込みに失敗しました' if result.status == CONFIRMATION_FAILED else '実行しませんでした'}：{result.reason}")
            return
        elif result.kind == "disapprove":
            self.say(f"[{label}] {len(result.event['candidates'])} 件を記録しました（{result.event['review_id']}。取り消すには /revert {result.event['review_id']}）")
        elif result.kind == "restore":
            self.say(f"[{label}] {result.target_id} を取り消しました（{result.event['review_id']}）。候補は未確認に戻りました")
        else:
            self.say(*_applied_lines(result.events))
            for key in waiting["request"].ids:
                self.edits.pop(key, None)
        try:
            data, events = cand.review(self.desk.book())
        except dm.DecisionError as e:
            self.say(f"[警告] 書いた後の状態を読めません：{e}")
            return
        # 登録した判断を、会話の中で後から変えていた・やめていたときは、その発言が必ず見るものに入る。登録を取り消すと、結ばれなかったものへ移ることがある
        before, self.watched = self.watched, _watched(data)
        for name, keys in self.watched.items():
            self.say(*(f"[確認] {name}に、新しく入りました：[{self.number(k)}] {cand.EVENT_LABELS[events[k].event]} {cand._said(events[k])}"
                       for k in sorted(keys - before[name], key=lambda k: events[k].order)))
        self.say(f"必ず見るものは、残り {data['counts']['must_utterances']} 発言です（/review）", _loose_line(data["counts"]))

    def _after_revert(self, event):
        """変更の確定を取り消した後に残る、確認待ちの案内。"""
        state = dm.load_state(self.session.decision_path)
        proposal = state["changes"][event["change_id"]].get("proposal_id")
        if proposal and state["proposals"][proposal]["status"] == dm.PROPOSAL_OPEN:
            self.say(f"[判断] {proposal} は、確認待ちに戻りました。やめるには /reject {proposal}、もう一度確定するには /confirm {proposal}")


def _watched(data):
    """見落とすと困る2つの欄に、いま入っているもの {欄の名前: 読み取りの ID}。"""
    return {"必ず見るもの": {r["id"] for said in data["must"] for r in said["readings"]},
            "結ばれなかった「変更」「取り消し」「却下」": {r["id"] for r in data["loose"]}}


def _loose_line(counts):
    """結ばれなかった「変更」などの件数。必ず見るものには入れないので、見終わったように見えないように、いつも独立した1行で示す。"""
    name = "登録済みの判断に結ばれなかった「変更」「取り消し」「却下」"
    if not counts["loose"]:
        return f"{name}は、0 件です"
    return (f"[確認] ほかに、{name}が {counts['loose']} 件あります（/review all）。"
            "AI が結び漏れた、登録済みの判断への変更や、「採らない」と決めた続く方針が、入っていることがあります")


def _rest_lines(data):
    """必ず見るものに入れていないものの件数と、見る方法（絞ったために、無いように見えないように）。"""
    counts, wrong = data["counts"], data["summary"]["misdirected"]
    stages = [f"{cand.STAGES[n]} {counts['stages'][n]} 件" for n in (2, 3, 4)]
    lines = ["必ず見るものに入れていないもの（確かめなくても、未確認のまま残ります）：", f"  {stages[0]}・{stages[1]}（/list）・{stages[2]}（/list 4）",
             f"  登録済みの判断に関係する決定 {counts['related']} 件（/review all）",
             f"  登録済みの判断の下にまとめた発言 {counts['merged']} 件（/list まとめ）・「宛先違い」とされた発言 {len(wrong)} 件"
             f"（うち、何も読み取っていないもの {sum(not m['read'] for m in wrong)} 件は acm-candidates status）"]
    if counts["approved"] or counts["disapproved"]:
        lines.append(f"確かめた候補：承認済み {counts['approved']} 件・承認しなかった {counts['disapproved']} 件（/list 済）")
    if counts["approved_misdirected"]:
        lines.append(f"[確認] 承認した候補のうち、元の発言が「宛先違い」とされているもの {counts['approved_misdirected']} 件（/list 済）")
    if counts["lapsed"]:
        lines.append(f"[確認] {cand.LAPSED_NOTE} {counts['lapsed']} 件（/list 読み直し）。前の登録は変わっていません")
    return [*lines, _loose_line(counts)]


def _word(text):
    """コマンド・番号・指定の言葉。全角でも大文字でも、同じものとして読む（登録する文には使わない）。"""
    return unicodedata.normalize("NFKC", text).strip().casefold()


def _cut(text):
    """最初の言葉と、残り。"""
    first, *rest = text.strip().split(maxsplit=1) or [""]
    return first, rest[0].strip() if rest else ""


def _value(name, text):
    """直した内容。性質は、番号・名前・表示の名前のどれでも選べる。"""
    if name != ap.NATURE:
        if text in NONE_WORDS:
            if name == ap.STATEMENT:
                raise ReviewError("文は、無しにできません")
            return None
        return ap.clean(text, ap.FIELD_LABELS[name])
    names = {**{str(n): key for n, key in enumerate(dm.NATURES, start=1)}, **{key: key for key in dm.NATURES}, **{label: key for key, label in dm.NATURES.items()}}
    chosen = names.get(_word(text)) or names.get(text)
    if chosen is None:
        raise ReviewError(f"知らない方針の性質です：{text}（/edit 番号 性質 で、選べるものを示します）")
    return chosen


def _edit_lines(edits):
    return [f"  {ap.FIELD_LABELS[k]}：{dm.NATURES[v] if k == ap.NATURE else v or '記録なし'}" for k, v in edits.items()]


def _applied_lines(events):
    """登録・変更した内容と、取り消し方。"""
    lines = []
    for event in events:
        if event["event"] == dm.EVENT_ADD:
            state = "" if event["status"] == dm.STATUS_ACTIVE else "（下の変更で有効になります）"
            lines.append(f"[登録] {dm.KIND_LABELS[event['kind']]} {event['decision_id']}「{event['statement']}」{state}"
                         + (f"。取り消すには /revert {event['change_id']}" if not state else ""))
        elif event["event"] == dm.EVENT_CHANGE:
            new = f"。{event['new_decision_id']} が有効になりました" if event["new_decision_id"] else ""
            lines.append(f"[変更] {event['target_decision_id']} を{ap.VERBS[event['operation']]}ました{new}。取り消すには /revert {event['change_id']}")
    return lines
