"""判断の記憶（MVP16）。プロジェクトの判断・方針を、理由・対象・状態とともに保持する。

ユーザーの属性（structured_memory の Current / Pending / History）とは別のレイヤーで、そちらの形式は変えない。

保存は追記だけのイベントログ（decisions.jsonl）1つで、現在の状態はイベントを古い順に適用して求める（replay）。
現在の状態と変更履歴が別のファイルにないので、両者が食い違うことはない。
1つの発言・操作から生じるイベントは、1行の JSON（{"format": 1, "events": [...]}）にまとめて書き、
**行末の改行まで書けた行だけを完了した操作として扱う**。改行の無い末尾（書き込み途中の異常終了）は適用せず、
起動時に別のファイルへ退避して取り除く（repair_incomplete_tail）。途中の行が読めないときは、ログ全体を「読めない」として扱い、
判断が無いとは扱わない。保証の範囲と前提（単一プロセス、OS が追記したバイトを順に永続化すること）は docs/mvp-16.md の 7。

役割分担:
- AI（判断の抽出）: 発言が判断の追加・終了・置き換え・訂正のどれに当たるか、どの判断が対象か、指示語が何を指すかを提案する
- Python（ここ）: 提案の根拠（evidence・理由・対象）が発言の原文にあるかを確かめる。
  新しい判断の追加だけを自動で記録し、既存の判断を無効にする操作（終了・置き換え・訂正）は**自動では確定しない**。
  否定（まだ削除していない）・予定・条件・疑問・撤回・別のプロジェクトの話・伝聞を文字列の確認では区別できないため、
  すべて確認待ち（proposal）にし、利用者が /confirm で y/N を答えたときだけ実行する
- プロジェクトは Python が決める（起動時の設定）。AI にプロジェクトを推測させない

出典（MVP19）:
- utterance_id: 根拠にした発言の、会話原文の発言 ID（sources.py）。会話原文に保存できた発言のときだけ記録する。
  MVP18 までの記録には無い（発言の本文 utterance と照合はできるが、ID を推測して補わない）

日時の区別:
- uttered_at: ユーザーが発言した日時（入力を受け付けた時刻）
- recorded_at / updated_at / イベントの timestamp: この記憶に登録・変更した日時
- effective_text: 判断が現実に有効になる時期について、発言にあった表現（「来月から」など）。正規化はしない。
  発言に無ければ null。発言日時や登録日時を、現実に判断が有効になった日時として扱わない

登録に足した項目（MVP23 の D3。形と意味は docs/ledger.md）:
- mode・presented・approval_input: 人が、見せた文面（presented）に入力（approval_input）で承認した登録。無ければ、これまでどおり、
  対話での利用者の発言から登録した判断（承認の操作の記録が無いだけで、未承認という意味ではない）
- kind: 判断か、目的か。目的も同じログに置く（取り消し・置き換え・過去の時点の復元を、そのまま使うため）
- nature・nature_basis: 方針の性質（恒久的な設計方針・現時点の技術選択など）と、その根拠の引用
- purpose: 目的の区分・関係する目的・対象の時期の表現
- candidate: 会話から AI が読み取った候補を、人が承認したときの出典（候補の ID・引用・AI の元の文）。新しい判断の無い変更（終了）では、
  確認待ち（propose）のイベントに、同じ形で書く
**どの項目も無い行は、これまでの記録のまま読む**（書き換えない）。足した項目のある行は、前の版のコードでも読める（項目は無視され、
目的は判断の1つに見える）。AI の読み取りだけで、目的や候補が登録されることはない（人の承認の無い行は、矛盾として読まない）
"""

import hashlib
import json
import os
import re
from pathlib import Path

from . import sources
from .memory import strip_code_fence
from .search import normalize
from .structured_memory import PartialWriteError, StructuredMemoryError, _recover_json, append_text

# 判断の状態
STATUS_ACTIVE = "active"  # 現在有効
STATUS_PENDING = "pending"  # 確認待ち（既存の判断を置き換える・訂正する新しい判断で、置き換えがまだ確認されていない）
STATUS_ENDED = "ended"  # 終了した
STATUS_SUPERSEDED = "superseded"  # 別の判断に置き換えられた
STATUS_CORRECTED = "corrected"  # 誤りだったと訂正された
STATUS_REVERTED = "reverted"  # 登録そのものが /revert で取り消された
# MVP22: 置き換え・訂正の確認待ちが却下された（/reject）。確認待ちだった新しい判断は、有効にならないまま閉じる
STATUS_REJECTED = "rejected"
STATUSES = (STATUS_ACTIVE, STATUS_PENDING, STATUS_ENDED, STATUS_SUPERSEDED, STATUS_CORRECTED, STATUS_REVERTED,
            STATUS_REJECTED)
PAST_STATUSES = (STATUS_ENDED, STATUS_SUPERSEDED, STATUS_CORRECTED)
STATUS_LABELS = {
    STATUS_ACTIVE: "有効",
    STATUS_PENDING: "確認待ち",
    STATUS_ENDED: "終了",
    STATUS_SUPERSEDED: "置き換え済み",
    STATUS_CORRECTED: "訂正済み",
    STATUS_REVERTED: "登録取り消し",
    STATUS_REJECTED: "却下",
}

# AI が提案する操作
OP_ADD = "add"  # 新しい判断
OP_END = "end"  # 既存の判断の終了（代わりの判断は無い）
OP_REPLACE = "replace"  # 既存の判断を新しい判断で置き換える（方針の変更）
OP_CORRECT = "correct"  # 既存の判断が誤りだった（言い間違い・記憶違い）として、正しい判断にする
OPERATIONS = (OP_ADD, OP_END, OP_REPLACE, OP_CORRECT)
CHANGE_OPERATIONS = (OP_END, OP_REPLACE, OP_CORRECT)
# 確定したときに、対象の判断がなる状態
RESULT_STATUS = {OP_END: STATUS_ENDED, OP_REPLACE: STATUS_SUPERSEDED, OP_CORRECT: STATUS_CORRECTED}
OPERATION_LABELS = {OP_END: "終了", OP_REPLACE: "置き換え", OP_CORRECT: "訂正"}

# イベントの種類
EVENT_ADD = "add"  # 判断の登録（status は active か pending）
EVENT_CHANGE = "change"  # 終了・置き換え・訂正の実行（mode が auto なら自動、confirmed なら確認で実行）
EVENT_PROPOSE = "propose"  # 終了・置き換え・訂正の確認待ちを作った
EVENT_REVERT = "revert"  # 登録・変更の取り消し
# MVP22: 確認待ち（終了・置き換え・訂正の提案）の却下。利用者が /reject で承認したときだけ書く。
# **このイベントのあるログは、MVP21 以前のコードでは読めない**（知らない種類のイベントは、ログ全体を読めないものにする）
EVENT_REJECT = "reject"
EVENTS = (EVENT_ADD, EVENT_CHANGE, EVENT_PROPOSE, EVENT_REVERT, EVENT_REJECT)
LEGACY_EVENTS = (EVENT_ADD, EVENT_CHANGE, EVENT_PROPOSE, EVENT_REVERT)  # MVP21 以前のコードが読める種類
MODE_AUTO = "auto"
MODE_CONFIRMED = "confirmed"

# 登録したものの種類（add の kind）。無ければ判断
KIND_DECISION = "decision"
KIND_PURPOSE = "purpose"
KIND_LABELS = {KIND_DECISION: "判断", KIND_PURPOSE: "目的"}
# 方針の性質（add の nature）。無ければ「記録なし」で、unknown（決められなかった）とは別のもの
NATURE_DURABLE, NATURE_STANDING, NATURE_TECHNOLOGY = "durable", "standing", "technology"
NATURE_INTERIM, NATURE_TASK_ONLY, NATURE_UNKNOWN = "interim", "task_only", "unknown"
NATURES = {
    NATURE_DURABLE: "恒久的な設計方針",
    NATURE_STANDING: "継続的な運用方針",
    NATURE_TECHNOLOGY: "現時点の技術選択",
    NATURE_INTERIM: "一時的な運用方針",
    NATURE_TASK_ONLY: "その作業限り",
    NATURE_UNKNOWN: "不明",
}
# 目的の区分（add の purpose の role）
ROLE_INITIAL = "initial"  # 当初の目的。利用者が自分で書いて登録する。1つのプロジェクトに1つ
ROLE_ADDS = "adds"  # 前の目的も有効なまま、目的を足した
ROLE_EMPHASIS = "emphasis"  # 前の目的も有効なまま、重点・優先順位を変えた
ROLE_REPLACES = "replaces"  # 前の目的は、もう目指さない
ROLE_RESTATES = "restates"  # 前の目的の言い直し（中身は同じか、誤りの訂正）
PURPOSE_ROLES = {
    ROLE_INITIAL: "当初の目的",
    ROLE_ADDS: "目的の追加",
    ROLE_EMPHASIS: "重点の変更",
    ROLE_REPLACES: "目的の置き換え",
    ROLE_RESTATES: "目的の言い直し",
}
# 前の目的を終わらせる区分と、そのときの変更の操作。確認待ちで登録し、変更の確定で有効になる
ROLE_OPERATIONS = {ROLE_REPLACES: OP_REPLACE, ROLE_RESTATES: OP_CORRECT}

PROPOSAL_OPEN = "open"
PROPOSAL_RESOLVED = "resolved"
PROPOSAL_REJECTED = "rejected"  # MVP22: 却下された（確定しない。対象の判断は有効のまま）

DECISION_ID_PATTERN = re.compile(r"d\d+")
CHANGE_ID_PATTERN = re.compile(r"dc\d+")
PROPOSAL_ID_PATTERN = re.compile(r"dp\d+")
REVERT_ID_PATTERN = re.compile(r"dr\d+")
REJECT_ID_PATTERN = re.compile(r"dj\d+")

# 対話の回答AI・抽出AIへ渡す上限（select_for_prompt）。開発AI への受け渡し（context.py）では、有効な判断の件数に上限を設けない
MAX_ACTIVE_DECISIONS = 20  # 現在有効な判断
MAX_PENDING_ITEMS = 10  # 確認待ちの判断と確認待ちの変更
MAX_PAST_DECISIONS = 10  # 終了・置き換え・訂正された判断
MAX_RECENT_UTTERANCES = 3  # 抽出AIへ渡す、直前のユーザー発言の数
MAX_UTTERANCE_CHARS = 400  # 直前の発言1つあたりの上限（超えた分は省き、省いたことを書く）
MAX_PROJECT_LENGTH = 64
LOG_FORMAT = 1  # イベントログの1行の形式（{"format": 1, "events": [...]}）
# 判断の内容（AI の要約）に現れるファイル名・パスらしい語。発言・判断の記録に無いものを含む内容は記録しない
PATH_LIKE = re.compile(r"[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]*)+|[A-Za-z0-9_\-]+\.[A-Za-z][A-Za-z0-9]{0,5}\b")

# 終了・変更・訂正を述べるときに現れる表現。自動で確定するための必要条件で、意味の判定には使わない
ENDING_EXPRESSIONS = (
    "終了",
    "完了",
    "終わ",
    "削除",
    "廃止",
    "中止",
    "取りやめ",
    "取り止め",
    "やめ",
    "止め",
    "撤回",
    "不要",
    "いらな",
    "変更",
    "変え",
    "変わ",
    "移し",
    "移す",
    "移行",
    "置き換",
    "切り替",
    "解除",
    "外し",
    "外す",
    "間違",
    "誤り",
    "訂正",
)


class DecisionError(Exception):
    """判断の記憶の読み書き・解析の失敗。メッセージはそのままユーザーに表示できる。"""


def project_from_env(value):
    """環境変数などから得たプロジェクト名を検証して返す。空なら None（プロジェクト未指定）。

    名前は利用者が決めたものをそのまま使い（前後の空白だけ除く）、AI が推測した名前では分類しない。
    """
    if value is None or not value.strip():
        return None
    name = value.strip()
    if len(name) > MAX_PROJECT_LENGTH or any(c in name for c in "\r\n\t"):
        raise DecisionError(f"プロジェクト名が不正です（{MAX_PROJECT_LENGTH}文字以内、改行・タブなし）: {name!r}")
    return name


# --- 読み込みと状態の再構成 ---


def read_log(path):
    """イベントログを読み込み、{events, transactions, incomplete_tail, complete_size} を返す。

    行末の改行まで書けた行だけを読む。最後の改行より後ろに残ったバイト（書き込み途中で止まった操作）は
    incomplete_tail に入れ、イベントとしては適用しない。改行で終わる行が JSON として読めない・形式が不正なら、
    ログ全体を読めないものとして DecisionError にする（一部だけを適用して「判断が無い」と扱わないため）。
    ファイルが無ければ空。
    """
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        return {"events": [], "records": [], "transactions": 0, "incomplete_tail": None, "complete_size": 0}
    except OSError as e:
        raise DecisionError(f"判断の記憶を読み込めませんでした: {path} ({e})") from e
    return parse_log(raw, path)


def parse_log(raw, path):
    """読み込み済みのバイト列を、read_log と同じ規則で解析する（MVP17）。

    ファイルを読み直さずに、解析した内容と同じバイト列からハッシュなどを求めるために分けた。path はメッセージにだけ使う。
    """
    complete_size = raw.rfind(b"\n") + 1
    tail = raw[complete_size:]
    try:
        text = raw[:complete_size].decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise DecisionError(f"判断の記憶を読み込めませんでした: {path} ({e})") from e
    events = []
    records = []
    transactions = 0
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as e:
            raise DecisionError(f"判断の記憶がJSONとして読めません: {path} ({number} 行目: {e.msg})") from e
        if (
            not isinstance(record, dict)
            or record.get("format") != LOG_FORMAT
            or not isinstance(record.get("events"), list)
            or not record["events"]
            or not all(isinstance(e, dict) and e.get("event") in EVENTS for e in record["events"])
        ):
            raise DecisionError(f"判断の記憶の形式が不正です: {path} ({number} 行目)")
        events.extend(record["events"])
        records.append(record)
        transactions += 1
    return {
        "events": events,
        "records": records,  # 行ごとの内容（MVP22。行に付けた一次記憶のイベントの ID を確かめるため）
        "transactions": transactions,
        "incomplete_tail": tail if tail.strip() else None,
        "complete_size": complete_size,
    }


def load_events(path):
    """完了した操作のイベントだけを返す（書き込み途中の末尾は含めない）。"""
    return read_log(path)["events"]


def repair_incomplete_tail(path, stamp):
    """書き込み途中で止まった末尾（改行の無い最後の部分）を別のファイルへ退避し、ログから取り除く。

    退避先のパスを返す。末尾に何も無ければ None。起動時にだけ呼ぶ（別のプロセスが書いている途中の末尾を消さないため。
    複数のプロセスからの同時利用は前提にしていない）。退避か切り詰めに失敗したら DecisionError。
    """
    log = read_log(path)
    if log["incomplete_tail"] is None:
        return None
    path = Path(path)
    aside = path.with_name(f"{path.name}.incomplete-{stamp}")
    try:
        with open(aside, "xb") as f:
            f.write(log["incomplete_tail"])
            f.flush()
            os.fsync(f.fileno())
        os.truncate(path, log["complete_size"])
    except OSError as e:
        raise DecisionError(f"判断の記憶の書き込み途中の末尾を退避できませんでした: {path} ({e})") from e
    return aside


def _require(condition, message):
    if not condition:
        raise DecisionError(f"判断の記憶の内容に矛盾があります: {message}")


def _filled(value):
    return isinstance(value, str) and bool(value.strip())


def _one_of(value, names):
    return isinstance(value, str) and value in names


def _is_quote(value):
    """会話の発言からの抜き出し {utterance_id, quote, start, end} の形か。位置は、発言の本文の中の文字の番号。"""
    return (isinstance(value, dict) and _filled(value.get("utterance_id")) and _filled(value.get("quote"))
            and all(type(value.get(k)) is int for k in ("start", "end"))
            and 0 <= value["start"] and value["end"] - value["start"] == len(value["quote"]))


def _check_candidate(event):
    """候補の出典（candidate）の形と、根拠の発言（evidence）との一致を確かめる。引用が発言にあるかは、点検（audit）で確かめる。"""
    candidate = event["candidate"]
    _require(isinstance(candidate, dict)
             and all(_filled(candidate.get(k)) for k in ("id", "session_id", "utterance_id", "event", "statement"))
             and _one_of(candidate.get("kind"), KIND_LABELS)
             and re.fullmatch("[0-9a-f]{64}", str(candidate.get("content_sha256")))
             and isinstance(candidate.get("about", []), list) and all(map(_filled, candidate.get("about", []))), "候補の出典（candidate）")
    said, pointed = candidate.get("evidence"), candidate.get("ai")
    _require(isinstance(said, list) and said and isinstance(pointed, list) and all(map(_is_quote, said + pointed)), "候補の引用")
    # 表示に使う根拠の発言（evidence）が、出典を確かめられる引用と食い違わないようにする
    _require(event.get("evidence") == "\n".join(q["quote"] for q in said), "候補の引用と、根拠の発言（evidence）")


def _registration(event, decisions):
    """登録のイベントに足した項目（D3）を確かめ、判断に持たせる項目を返す。無い項目は、これまでの記録として読む。

    人の承認（mode が confirmed で、見せた文面と入力がある）の無い行には、目的と候補の出典を認めない。AI の読み取りが、承認を経ずに
    入った形を、正しい記録として読まないため。
    """
    mode, kind = event.get("mode"), event.get("kind") or KIND_DECISION
    approved = mode == MODE_CONFIRMED
    _require(mode is None or _one_of(mode, (MODE_AUTO, MODE_CONFIRMED)), "登録のしかた（mode）")
    _require(_one_of(kind, KIND_LABELS), "登録したものの種類（kind）")
    for key in ("presented", "approval_input"):
        _require(_filled(event.get(key)) if approved else event.get(key) is None, f"承認した登録の、見せた文面と入力（{key}）")

    candidate, nature, basis = event.get("candidate"), event.get("nature"), event.get("nature_basis")
    if candidate is not None:
        _require(approved, "候補からの登録に、人の承認がありません")
        _check_candidate(event)
    _require(nature is None or (kind == KIND_DECISION and _one_of(nature, NATURES)), "方針の性質（nature）")
    # 根拠の引用は、候補と同じ会話（candidate の session_id）の発言からのもの
    _require(basis is None or (nature is not None and candidate is not None and _is_quote(basis)), "方針の性質の根拠（nature_basis）")

    purpose = event.get("purpose")
    _require((purpose is not None) == (kind == KIND_PURPOSE), "目的の区分（purpose）")
    if purpose is not None:
        _require(approved, "目的の登録に、人の承認がありません")
        _require(isinstance(purpose, dict) and _one_of(purpose.get("role"), PURPOSE_ROLES), "目的の区分（purpose の role）")
        role, related, about = purpose["role"], purpose.get("related"), purpose.get("about_time")
        _require(about is None or _filled(about), "目的の、対象の時期の表現（about_time）")
        _require(isinstance(related, list) and all(
            isinstance(k, str) and k in decisions and decisions[k]["kind"] == KIND_PURPOSE and decisions[k]["project"] == event.get("project")
            for k in related), "関係する目的（related）")
        if role == ROLE_INITIAL:
            _require(not related and candidate is None, "当初の目的は、利用者が自分で書いたものだけです")
            _require(initial_purpose(decisions, event.get("project")) is None, "当初の目的が重複")
        _require(role not in ROLE_OPERATIONS or related, "置き換え・言い直しの、前の目的（related）")
        _require((event["status"] == STATUS_PENDING) == (role in ROLE_OPERATIONS), "目的の、登録時の状態")
    return {
        "kind": kind,
        "nature": nature,
        "nature_basis": basis,
        "purpose": purpose,
        "candidate": candidate,
        "mode": mode,
        "presented": event.get("presented"),
        "approval_input": event.get("approval_input"),
        "approved_by": event.get("change_id") if approved else None,  # 人が文面を見て承認した操作（登録か、確認した変更）の ID
    }


def initial_purpose(decisions, project):
    """そのプロジェクトの当初の目的。置き換え・言い直し・終了の後も、当初の目的として返す。登録を取り消したものは除く。無ければ None。"""
    for decision in decisions.values():
        if (decision["kind"] == KIND_PURPOSE and decision["purpose"]["role"] == ROLE_INITIAL
                and decision["project"] == project and decision["status"] != STATUS_REVERTED):
            return decision
    return None


def name_of(decision):
    """利用者に見せる呼び名（「判断 d001」「目的 d011」）。"""
    return f"{KIND_LABELS[decision['kind']]} {decision['id']}"


def events_until(events, moment):
    """その日時までに書いた記録のイベント。ログは書いた順に並ぶので、後の日時の記録が最初に現れた所で切る。moment が None なら全部。"""
    found = []
    for event in events:
        recorded = sources.parse_time(event.get("timestamp"))
        if moment is not None and recorded is not None and recorded > moment:
            break
        found.append(event)
    return found


def replay(events):
    """イベントを古い順に適用して、状態 {decisions, proposals, changes, reverts} を返す。矛盾があれば DecisionError。

    decisions は id → 判断と目的（登録順）。proposals は id → 確認待ちの変更。changes は変更 ID → 登録・変更のイベント。
    """
    decisions = {}
    proposals = {}
    changes = {}
    reverts = {}
    rejections = {}
    for event in events:
        kind = event["event"]
        if kind == EVENT_ADD:
            _require(DECISION_ID_PATTERN.fullmatch(str(event.get("decision_id"))), "判断の ID")
            _require(event["decision_id"] not in decisions, f"判断 {event.get('decision_id')} が重複")
            _require(event.get("status") in (STATUS_ACTIVE, STATUS_PENDING), "登録時の状態")
            _require(isinstance(event.get("statement"), str) and event["statement"].strip(), "判断の内容")
            decisions[event["decision_id"]] = {
                "id": event["decision_id"],
                "project": event.get("project"),
                "statement": event["statement"],
                "reason": event.get("reason"),
                "targets": list(event.get("targets") or []),
                "effective_text": event.get("effective_text"),
                "evidence": event.get("evidence"),
                "context_evidence": event.get("context_evidence"),
                "context_source": event.get("context_source"),
                "target_sources": list(event.get("target_sources") or []),
                "utterance": event.get("utterance"),
                "utterance_id": event.get("utterance_id"),
                "gid": event.get("gid"),  # MVP22: 作ったイベントから決まる ID（統合しても変わらない）。以前の記録には無い
                "related": list(event.get("related") or []),
                "uttered_at": event.get("uttered_at"),
                "recorded_at": event.get("timestamp"),
                "updated_at": event.get("timestamp"),
                "status": event["status"],
                "supersedes": None,  # この判断が置き換えた・訂正した以前の判断
                "superseded_by": None,  # この判断を置き換えた・訂正した判断
                "end": None,  # 終了・置き換え・訂正の内容（理由となった発言など）
                "last_change": event.get("change_id"),
                "change_ids": [event.get("change_id")],
                **_registration(event, decisions),
            }
            _record_change(changes, event)
        elif kind == EVENT_PROPOSE:
            _require(PROPOSAL_ID_PATTERN.fullmatch(str(event.get("proposal_id"))), "確認待ちの ID")
            _require(event["proposal_id"] not in proposals, f"確認待ち {event.get('proposal_id')} が重複")
            _require(event.get("operation") in CHANGE_OPERATIONS, "確認待ちの操作")
            _require(event.get("target_decision_id") in decisions, "確認待ちの対象の判断")
            if event["operation"] != OP_END:
                _require(event.get("new_decision_id") in decisions, "確認待ちの新しい判断")
            if event.get("candidate") is not None:
                _check_candidate(event)
            proposals[event["proposal_id"]] = {**event, "status": PROPOSAL_OPEN, "resolved_by": None}
        elif kind == EVENT_CHANGE:
            operation = event.get("operation")
            _require(operation in CHANGE_OPERATIONS, "変更の操作")
            target = decisions.get(event.get("target_decision_id"))
            _require(target is not None, "変更の対象の判断")
            _require(target["status"] == STATUS_ACTIVE, f"変更の対象 {target['id']} が有効ではない")
            new = decisions.get(event.get("new_decision_id")) if operation != OP_END else None
            if operation != OP_END:
                _require(new is not None, "変更の新しい判断")
                _require(new["status"] in (STATUS_ACTIVE, STATUS_PENDING), "新しい判断の状態")
                # 逆（判断が目的を置き換えた記録）は、種類を知らない前の版のコードが書きえたので、書く側（proposal_problem）で止める
                _require(new["kind"] != KIND_PURPOSE or (ROLE_OPERATIONS.get(new["purpose"]["role"]) == operation
                                                         and target["id"] in new["purpose"]["related"]), "目的の区分と、変更の操作・対象")
            target["status"] = RESULT_STATUS[operation]
            target["end"] = {
                "operation": operation,
                "change_id": event.get("change_id"),
                "mode": event.get("mode"),
                "end_evidence": event.get("end_evidence"),
                "change_reason": event.get("change_reason"),
                "evidence": event.get("evidence"),
                "utterance": event.get("utterance"),
                "utterance_id": event.get("utterance_id"),
                "uttered_at": event.get("uttered_at"),
                "recorded_at": event.get("timestamp"),
                "proposal_id": event.get("proposal_id"),
            }
            target["updated_at"] = event.get("timestamp")
            target["last_change"] = event.get("change_id")
            target["change_ids"].append(event.get("change_id"))
            if new is not None:
                new["status"] = STATUS_ACTIVE
                new["supersedes"] = target["id"]
                new["updated_at"] = event.get("timestamp")
                new["last_change"] = event.get("change_id")
                new["change_ids"].append(event.get("change_id"))
                if event.get("mode") == MODE_CONFIRMED and not new["approved_by"]:
                    new["approved_by"] = event.get("change_id")  # 確認の文面には、新しい判断の内容も示している
                target["superseded_by"] = new["id"]
            if event.get("proposal_id"):
                proposal = proposals.get(event["proposal_id"])
                _require(proposal is not None and proposal["status"] == PROPOSAL_OPEN, "確認した確認待ち")
                proposal["status"] = PROPOSAL_RESOLVED
                proposal["resolved_by"] = event.get("change_id")
            _record_change(changes, event)
        elif kind == EVENT_REJECT:
            _require(REJECT_ID_PATTERN.fullmatch(str(event.get("reject_id"))), "却下の ID")
            _require(event["reject_id"] not in rejections, f"却下 {event.get('reject_id')} が重複")
            proposal = proposals.get(event.get("proposal_id"))
            _require(proposal is not None and proposal["status"] == PROPOSAL_OPEN, "却下した確認待ち")
            proposal["status"] = PROPOSAL_REJECTED
            proposal["resolved_by"] = event["reject_id"]
            if proposal.get("new_decision_id"):
                # 置き換え・訂正の新しい判断は、有効にならないまま閉じる。対象の判断は有効のまま変えない
                new = decisions.get(proposal["new_decision_id"])
                _require(new is not None and new["status"] == STATUS_PENDING, "却下する新しい判断の状態")
                new["status"] = STATUS_REJECTED
                new["updated_at"] = event.get("timestamp")
                new["last_change"] = event["reject_id"]
                new["change_ids"].append(event["reject_id"])
            rejections[event["reject_id"]] = event
        else:  # revert
            _require(REVERT_ID_PATTERN.fullmatch(str(event.get("revert_id"))), "取り消しの ID")
            _require(event["revert_id"] not in reverts, f"取り消し {event.get('revert_id')} が重複")
            change = changes.get(event.get("change_id"))
            _require(change is not None, "取り消した変更")
            _require(change["reverted_by"] is None, f"変更 {event.get('change_id')} の取り消しが重複")
            for decision_id, before in (event.get("before") or {}).items():
                decision = decisions.get(decision_id)
                _require(decision is not None, "取り消しで戻す判断")
                decision.update(before)
                if decision["approved_by"] == event["change_id"]:
                    decision["approved_by"] = None  # 確認した変更ごと取り消した。新しい判断は、また確認待ちになる
                decision["updated_at"] = event.get("timestamp")
                decision["last_change"] = event.get("revert_id")
                decision["change_ids"].append(event.get("revert_id"))
            if change["event"] == EVENT_ADD:
                decision = decisions[change["decision_id"]]
                decision["status"] = STATUS_REVERTED
            if change.get("proposal_id"):
                # 確認で実行した変更の取り消しは、確認待ちを未確認に戻す（発言は撤回されていない）
                proposals[change["proposal_id"]]["status"] = PROPOSAL_OPEN
                proposals[change["proposal_id"]]["resolved_by"] = None
            change["reverted_by"] = event["revert_id"]
            reverts[event["revert_id"]] = event
    return {"decisions": decisions, "proposals": proposals, "changes": changes, "reverts": reverts,
            "rejections": rejections}


def _record_change(changes, event):
    change_id = event.get("change_id")
    _require(CHANGE_ID_PATTERN.fullmatch(str(change_id)), "変更の ID")
    _require(change_id not in changes, f"変更 {change_id} が重複")
    changes[change_id] = {**event, "reverted_by": None}


def load_state(path):
    return replay(load_events(path))


def _next_id(prefix, existing):
    numbers = [int(i[len(prefix):]) for i in existing if re.fullmatch(prefix + r"\d+", i)]
    return f"{prefix}{max(numbers, default=0) + 1:03d}"


def log_line(events, extra=None):
    """判断のログの1行（改行つき）。append_events が書く行と同じ形（写しの修復でも使う）。"""
    return json.dumps({"format": LOG_FORMAT, "events": list(events), **(extra or {})}, ensure_ascii=False) + "\n"


def append_events(path, events, extra=None):
    """1つの発言・操作から生じたイベントを、1行（改行まで書けて完了）にまとめて追記する。

    extra（MVP22）は、行に足す項目（一次記憶のイベントの ID など）。読み込みは format と events だけを使う。
    """
    text = log_line(events, extra)
    try:
        append_text(path, text)
    except PartialWriteError:
        raise
    except OSError as e:
        raise DecisionError(f"判断の記憶を保存できませんでした: {path} ({e})") from e


# --- プロジェクトごとの一覧 ---


def project_decisions(state, project):
    """そのプロジェクトの判断だけを登録順で返す。プロジェクトは完全一致（未指定どうしは None で一致）。"""
    return [d for d in state["decisions"].values() if d["project"] == project]


def open_proposals(state, project):
    return [
        p
        for p in state["proposals"].values()
        if p["status"] == PROPOSAL_OPEN and p.get("project") == project
    ]


def proposal_problem(state, proposal):
    """確認待ちを確定できれば None、できなければ理由。"""
    if proposal["status"] != PROPOSAL_OPEN:
        return f"{proposal['proposal_id']} は既に確定しています"
    target = state["decisions"].get(proposal["target_decision_id"])
    if target is None or target["status"] != STATUS_ACTIVE:
        status = STATUS_LABELS.get(target["status"], "不明") if target else "不明"
        return f"対象の判断 {proposal['target_decision_id']} は現在有効ではありません（{status}）"
    if proposal["operation"] != OP_END:
        new = state["decisions"].get(proposal["new_decision_id"])
        if new is None or new["status"] != STATUS_PENDING:
            status = STATUS_LABELS.get(new["status"], "不明") if new else "不明"
            return f"新しい判断 {proposal['new_decision_id']} は確認待ちではありません（{status}）"
        if new["kind"] != target["kind"]:
            return f"{name_of(target)} を {name_of(new)} で{OPERATION_LABELS[proposal['operation']]}することはできません（種類が違います）"
    return None


def change_revert_problem(state, change_id):
    """登録・変更を取り消せれば None、できなければ理由。"""
    change = state["changes"].get(change_id)
    if change is None:
        return f"{change_id} という判断の登録・変更はありません"
    if change["reverted_by"]:
        return f"{change_id} は {change['reverted_by']} で既に取り消しています"
    for decision_id in _touched(change):
        decision = state["decisions"][decision_id]
        if decision["last_change"] != change_id:
            return f"{change_id} の後に判断 {decision_id} が変更されています（{decision['last_change']}）"
    if change["event"] == EVENT_ADD:
        blocking = [
            p["proposal_id"]
            for p in state["proposals"].values()
            if p["status"] == PROPOSAL_OPEN and change["decision_id"] in (p["target_decision_id"], p.get("new_decision_id"))
        ]
        if blocking:
            return f"判断 {change['decision_id']} に確認待ち {', '.join(blocking)} があります"
    return None


def _touched(change):
    if change["event"] == EVENT_ADD:
        return [change["decision_id"]]
    return [i for i in (change.get("target_decision_id"), change.get("new_decision_id")) if i]


def uses_reject(events):
    """判断のイベントに却下があるか（あるログは、MVP21 以前のコードでは読めない）。"""
    return any(e.get("event") == EVENT_REJECT for e in events)


def plan_rejection(state, proposal_id, approval_input, presented, timestamp):
    """確認待ちを却下するイベントを作る。却下できなければ DecisionError。対象の判断は変えない。"""
    proposal = state["proposals"].get(proposal_id)
    if proposal is None:
        raise DecisionError(f"{proposal_id} という確認待ちの判断はありません")
    if proposal["status"] != PROPOSAL_OPEN:
        raise DecisionError(f"{proposal_id} は既に確定・却下されています")
    return {
        "event": EVENT_REJECT,
        "reject_id": _next_id("dj", list(state.get("rejections", {}))),
        "proposal_id": proposal_id,
        "operation": proposal["operation"],
        "target_decision_id": proposal["target_decision_id"],
        "new_decision_id": proposal.get("new_decision_id"),
        "project": proposal.get("project"),
        "presented": presented,
        "approval_input": approval_input,
        "timestamp": timestamp,
    }


def describe_rejection(state, proposal):
    """却下の確認で表示する内容。"""
    target = state["decisions"].get(proposal["target_decision_id"])
    lines = _said_lines(proposal)
    operation = OPERATION_LABELS[proposal["operation"]]
    named = name_of(target) if target is not None else f"判断 {proposal['target_decision_id']}"
    action = f"確認待ち {proposal['proposal_id']}（{named} の{operation}）を却下します"
    if target is not None:
        action += f"。{named}「{target['statement']}」は{STATUS_LABELS.get(target['status'], '不明')}のまま変えません"
    if proposal.get("new_decision_id"):
        new = state["decisions"][proposal["new_decision_id"]]
        action += f"。確認待ちの新しい判断 {new['id']}「{new['statement']}」は、有効にしないまま閉じます"
    lines.append(f"実行する内容: {action}（発言と提案の記録は残ります。却下は取り消せません。必要なら、あらためて述べてください）")
    return lines


def decision_version(decision):
    """判断の内容の版（内容のハッシュ）。終了・置き換え・訂正・却下が「どの内容の判断を指したか」を残すために使う。"""
    content = [decision.get("project"), decision.get("statement"), decision.get("reason"), list(decision.get("targets") or [])]
    data = json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()[:32]


def annotate_shared_ids(events, state, source_event_id):
    """追記する前の判断のイベントに、統合しても変わらない ID（gid）と、対象の判断の版を足す（MVP22。項目の追加だけ）。

    gid は、根拠の発言の一次記憶のイベントの ID と、その発言から登録した判断の番号から決める
    （同じ発言をもう一度処理しても同じ ID になる）。記憶ストアの中の ID（d001 など）は、これまでどおり使う。
    source_event_id が無ければ gid は付けない（推測で作らない）。
    """
    added = 0
    for event in events:
        if event.get("event") == EVENT_ADD:
            if source_event_id:
                key = json.dumps([source_event_id, "decision", added], separators=(",", ":"))
                event["gid"] = "dec-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
            added += 1
        target = state["decisions"].get(event.get("target_decision_id")) if event.get("target_decision_id") else None
        if target is not None:
            event["target_version"] = decision_version(target)
            if target.get("gid"):
                event["target_gid"] = target["gid"]
    return events


def plan_revert(state, change_id, revert_id, timestamp):
    """取り消しのイベントを作る。before は、取り消しで戻す各判断の状態（変更の前の状態）。"""
    change = state["changes"][change_id]
    before = {}
    if change["event"] == EVENT_CHANGE:
        before[change["target_decision_id"]] = {"status": STATUS_ACTIVE, "end": None, "superseded_by": None}
        if change.get("new_decision_id"):
            # 確認で実行した置き換えの新しい判断は確認待ちに、自動で実行した置き換えの新しい判断は有効のまま残す
            # （新しい判断を述べた発言は撤回されていない。置き換えの関係だけを取り消す）
            was = STATUS_PENDING if change.get("new_status_before") == STATUS_PENDING else STATUS_ACTIVE
            before[change["new_decision_id"]] = {"status": was, "supersedes": None}
    return {
        "event": EVENT_REVERT,
        "revert_id": revert_id,
        "change_id": change_id,
        "project": change.get("project"),
        "before": before,
        "timestamp": timestamp,
    }


# --- AI の提案の検証 ---


def parse_candidates(raw):
    """抽出AIの出力を候補のリストとして解析する。前置きがあれば末尾の唯一のJSONを取り出す。

    戻り値は (候補のリスト, 前置きを除いたか)。
    """
    text = strip_code_fence(raw)
    recovered = False
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        try:
            value = _recover_json(text)
        except StructuredMemoryError as e:
            raise DecisionError(str(e).replace("抽出結果", "判断の抽出結果")) from e
        recovered = True
    if not isinstance(value, list):
        raise DecisionError("判断の抽出結果がJSON配列ではありません")
    return value, recovered


def _text(candidate, name):
    value = candidate.get(name)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _contains(haystack, needle):
    return bool(needle) and normalize(needle) in normalize(haystack)


def _in_any(texts, needle):
    return any(_contains(text, needle) for text in texts if text)


def _decision_texts(decision):
    return [decision["statement"], decision.get("evidence") or "", *decision.get("targets", [])]


def _same_statement(a, b):
    return normalize(" ".join(a.split())) == normalize(" ".join(b.split()))


# 終了・置き換え・訂正を自動で確定しない理由（確認待ちに必ず付ける）
NO_AUTO_CHANGE = (
    "既存の判断を終了・置き換え・訂正する操作は、自動では確定しません"
    "（否定・予定・条件・疑問・撤回・別のプロジェクトの話・伝聞を、文字列の確認では区別できないため）"
)


def change_checks(candidate, target, user_text, recent_texts):
    """確認のときに表示する参考の確認結果（文字列の確認）のリスト。確定の可否には使わない。

    MVP16 の実装の途中では、これらがすべて満たされたら自動で確定していたが、「旧ファイルはまだ削除していません」
    「別のプロジェクトでは旧ファイルを削除しました」などもすべて満たしてしまう（tests/test_decisions.py）。
    そのため、利用者が判断するための材料として表示するだけにした。
    """
    checks = []
    end_evidence = _text(candidate, "end_evidence")
    if not end_evidence or end_evidence not in user_text:
        checks.append("終了・変更を述べた部分（end_evidence）を発言の原文で確かめられません")
    elif not any(expression in end_evidence for expression in ENDING_EXPRESSIONS):
        checks.append("end_evidence に終了・変更・訂正を表す表現がありません")
    named = [t for t in target["targets"] if end_evidence and _contains(end_evidence, t)]
    context = _text(candidate, "context_evidence")
    quoted = bool(context) and _in_any(recent_texts, context) and _contains(target.get("evidence") or "", context)
    if named:
        checks.append(f"発言は判断 {target['id']} の対象「{'」「'.join(named)}」を含みます（同じ語を含むだけで、終了を述べているとは限りません）")
    elif quoted:
        checks.append(f"直前の発言の引用が、判断 {target['id']} の根拠の発言と一致します")
    else:
        checks.append(f"発言が判断 {target['id']} を名指ししていることを確かめられません")
    if candidate.get("explicit") is not True:
        checks.append("AIは、発言が終了・変更をはっきり述べているとは判断していません")
    return checks


def _source_of(value, user_text, recent_texts, decisions):
    """文字列がどこに現れるかを返す。現在の発言、直前のユーザー発言（引用を持つ）、記録済みの判断（ID を持つ）の順。無ければ None。"""
    if _contains(user_text, value):
        return {"source": "utterance"}
    for text in recent_texts:
        if _contains(text, value):
            return {"source": "recent_utterance", "quote": _truncate(text)}
    for decision in decisions:
        if _in_any(_decision_texts(decision), value):
            return {"source": "decision", "decision_id": decision["id"]}
    return None


def plan_extraction(state, project, candidates, user_text, recent_texts, uttered_at, timestamp, utterance_id=None):
    """AI の候補を検証し、(追記するイベントのリスト, 警告のリスト) を返す。状態は変えない。

    - 根拠（evidence）が現在の発言に一字一句無い候補は捨てる（過去の発言を新しい判断として再登録しない）
    - 理由・対象・有効になる時期は、発言（現在の発言か直前のユーザー発言。対象と指示語の引用は、このプロジェクトの判断の記録も可）に
      あるものだけを残す。無ければ null にする（AI に推測させて埋めない）。対象と指示語の引用は、どこで見つけたか（出典）も残す
    - 判断の内容（AI の要約）に、発言・判断の記録に無いファイル名・パスがあれば記録しない
    - 新しい判断の追加（add）だけを自動で記録する。終了・置き換え・訂正は、すべて確認待ち（propose）にする。
      置き換え・訂正の新しい判断は確認待ち（pending）として保存し、既存の判断は有効のまま
    """
    decisions = state["decisions"]
    visible = {d["id"]: d for d in project_decisions(state, project) if d["status"] != STATUS_REVERTED}
    sources = [user_text, *recent_texts]
    ids = {
        "d": list(decisions),
        "dc": list(state["changes"]),
        "dp": list(state["proposals"]),
    }

    def new_id(prefix):
        value = _next_id(prefix, ids[prefix])
        ids[prefix].append(value)
        return value

    events = []
    warnings = []
    touched = set()
    added_statements = [d["statement"] for d in visible.values() if d["status"] in (STATUS_ACTIVE, STATUS_PENDING)]
    context_sources = [*recent_texts, *(t for d in visible.values() for t in _decision_texts(d))]

    for candidate in candidates:
        if not isinstance(candidate, dict):
            warnings.append("判断の候補を保存しませんでした: 形式が不正です")
            continue
        operation = candidate.get("operation")
        if operation not in OPERATIONS:
            warnings.append(f"判断の候補を保存しませんでした: operation が不正です: {operation}")
            continue
        evidence = _text(candidate, "evidence")
        if not evidence or evidence not in user_text:
            warnings.append(f"判断の候補を保存しませんでした: evidence が現在の発言にありません: {evidence}")
            continue
        statement = _text(candidate, "statement")
        target = None
        if operation in CHANGE_OPERATIONS:
            target_id = _text(candidate, "target_decision_id")
            target = visible.get(target_id) if target_id else None
            if target is None or target["status"] != STATUS_ACTIVE:
                if operation == OP_END or not statement:
                    warnings.append(
                        f"判断の候補を保存しませんでした: {OPERATION_LABELS[operation]}の対象 {target_id} が"
                        "このプロジェクトの有効な判断にありません"
                    )
                    continue
                # 対象が分からない置き換え・訂正は、新しい判断の追加として扱う（既存の判断は変えない）
                warnings.append(f"対象の判断 {target_id} が見つからないため、新しい判断として登録します")
                operation, target = OP_ADD, None
            elif target["id"] in touched:
                warnings.append(f"判断の候補を保存しませんでした: 同じ発言に判断 {target['id']} の変更が複数あります")
                continue
            elif target["kind"] == KIND_PURPOSE and operation != OP_END:
                # 新しい目的の区分は、利用者が決める。AI の候補を「判断」として登録し、目的と置き換えることはしない
                warnings.append(f"判断の候補を保存しませんでした: {name_of(target)} の{OPERATION_LABELS[operation]}は、発言からは受け付けません")
                continue
        if operation != OP_END and not statement:
            warnings.append("判断の候補を保存しませんでした: 判断の内容（statement）がありません")
            continue
        if statement:
            invented = [
                token
                for token in PATH_LIKE.findall(statement)
                if not _in_any(sources, token.rstrip("/.")) and not _in_any(context_sources, token.rstrip("/."))
            ]
            if invented:
                warnings.append(
                    f"判断の候補を保存しませんでした: 内容に、発言・判断の記録に無い名前があります: {', '.join(invented)}"
                )
                continue

        reason = _text(candidate, "reason")
        if reason and not _in_any(sources, reason):
            warnings.append(f"判断の理由「{reason}」は発言に無いため保存しません")
            reason = None
        context = _text(candidate, "context_evidence")
        if context and not _in_any(context_sources, context):
            warnings.append(f"文脈の引用「{context}」は直前の発言・判断に無いため保存しません")
            context = None
        context_source = _source_of(context, "", recent_texts, visible.values()) if context else None
        targets = []
        target_sources = []
        for value in candidate.get("targets") or []:
            if not isinstance(value, str) or not value.strip():
                continue
            value = value.strip()
            found = _source_of(value, user_text, recent_texts, visible.values())
            if found is None:
                warnings.append(f"判断の対象「{value}」は発言・判断に無いため保存しません")
            elif value not in targets:
                targets.append(value)
                target_sources.append({"target": value, **found})
        change_reason = _text(candidate, "change_reason") if operation in CHANGE_OPERATIONS else None
        if change_reason and not _in_any(sources, change_reason):
            warnings.append(f"終了・変更の理由「{change_reason}」は発言に無いため保存しません")
            change_reason = None
        effective = _text(candidate, "effective_text")
        if effective and effective not in user_text:
            effective = None
        related = [
            i
            for i in (candidate.get("related_decision_ids") or [])
            if isinstance(i, str) and i in visible and (target is None or i != target["id"])
        ]

        common = {
            "project": project,
            "evidence": evidence,
            "utterance": user_text,
            "uttered_at": uttered_at,
            "timestamp": timestamp,
        }
        if utterance_id:
            common["utterance_id"] = utterance_id
        new_decision = None
        if operation != OP_END:
            if any(_same_statement(statement, s) for s in added_statements):
                # 同じ内容の判断が既に有効・確認待ちにある
                continue
            added_statements.append(statement)
            new_decision = {
                "event": EVENT_ADD,
                "change_id": new_id("dc"),
                "decision_id": new_id("d"),
                # 既存の判断を置き換える・訂正する新しい判断は、置き換えが確認されるまで確認待ち
                "status": STATUS_ACTIVE if target is None else STATUS_PENDING,
                "statement": statement,
                "reason": reason,
                "targets": targets,
                "target_sources": target_sources,
                "effective_text": effective,
                "context_evidence": context,
                "context_source": context_source,
                "related": related,
                **common,
            }
            events.append(new_decision)
        if target is None:
            continue

        touched.add(target["id"])
        events.append(
            {
                "event": EVENT_PROPOSE,
                "proposal_id": new_id("dp"),
                "operation": operation,
                "target_decision_id": target["id"],
                "new_decision_id": new_decision["decision_id"] if new_decision else None,
                "end_evidence": _text(candidate, "end_evidence"),
                "change_reason": change_reason,
                "context_evidence": context,
                "context_source": context_source,
                "ai_explicit": candidate.get("explicit") is True,
                "checks": change_checks(candidate, target, user_text, recent_texts),
                "hold_reason": NO_AUTO_CHANGE,
                **common,
            }
        )
    return events, warnings


def plan_confirmation(state, proposal_id, approval_input, presented, timestamp):
    """確認待ちを確定するイベントを作る。確定できなければ DecisionError。"""
    proposal = state["proposals"].get(proposal_id)
    if proposal is None:
        raise DecisionError(f"{proposal_id} という確認待ちの判断はありません")
    problem = proposal_problem(state, proposal)
    if problem:
        raise DecisionError(problem)
    change_id = _next_id("dc", list(state["changes"]))
    return {
        "event": EVENT_CHANGE,
        "change_id": change_id,
        "mode": MODE_CONFIRMED,
        "proposal_id": proposal_id,
        "operation": proposal["operation"],
        "target_decision_id": proposal["target_decision_id"],
        "new_decision_id": proposal.get("new_decision_id"),
        "new_status_before": STATUS_PENDING if proposal.get("new_decision_id") else None,
        "end_evidence": proposal.get("end_evidence"),
        "change_reason": proposal.get("change_reason"),
        "evidence": proposal.get("evidence"),
        "utterance": proposal.get("utterance"),
        **({"utterance_id": proposal["utterance_id"]} if proposal.get("utterance_id") else {}),
        "uttered_at": proposal.get("uttered_at"),
        "project": proposal.get("project"),
        "presented": presented,
        "approval_input": approval_input,
        "timestamp": timestamp,
    }


def _said_lines(proposal):
    """確認待ちの元の発言。会話の候補から承認したものには、発言の全文が無いので、抜き出しだと分かるようにする。"""
    if proposal.get("utterance"):
        return [f"発言（全文）: {proposal['utterance']}"]
    return [f"発言の抜き出し（全文は、取り込んだ会話にあります）: {proposal.get('evidence')}"]


def describe_proposal(state, proposal):
    """確認で表示する内容。発言の全文（抜き出した部分だけでは、否定・伝聞などの文脈が見えないため）と、実行する内容。"""
    target = state["decisions"][proposal["target_decision_id"]]
    lines = _said_lines(proposal)
    if proposal.get("end_evidence"):
        lines.append(f"終了・変更を述べた部分（AIの抜き出し）: {proposal['end_evidence']}")
    if proposal.get("context_evidence"):
        lines.append(f"対象の特定に使った引用: {proposal['context_evidence']}")
    if proposal["operation"] == OP_END:
        action = f"{name_of(target)}「{target['statement']}」を終了します"
    else:
        new = state["decisions"][proposal["new_decision_id"]]
        verb = "置き換えます" if proposal["operation"] == OP_REPLACE else "誤りだったとして訂正します"
        action = f"{name_of(target)}「{target['statement']}」を、{new['id']}「{new['statement']}」で{verb}"
    lines.append(f"実行する内容: {action}（{target['id']} の内容・理由・根拠は記録に残ります。ほかの判断は変えません）")
    for check in proposal.get("checks") or []:
        lines.append(f"確認の参考: {check}")
    lines.append(f"自動で確定しなかった理由: {proposal.get('hold_reason')}")
    return lines


def describe_revert(state, change_id):
    change = state["changes"][change_id]
    if change["event"] == EVENT_ADD:
        return f"{name_of(state['decisions'][change['decision_id']])}「{change['statement']}」の登録を取り消します（記録は残ります）"
    target = state["decisions"][change["target_decision_id"]]
    text = f"{name_of(target)}「{target['statement']}」の{OPERATION_LABELS[change['operation']]}を取り消し、有効に戻します"
    if change.get("new_decision_id"):
        new = state["decisions"][change["new_decision_id"]]
        was = "確認待ちに戻します" if change.get("new_status_before") == STATUS_PENDING else "有効のまま残します"
        text += f"。新しい{name_of(new)}「{new['statement']}」は{was}"
    if change.get("proposal_id"):
        text += f"。確認待ち {change['proposal_id']} は未確認に戻ります"
    return text


# --- AI へ渡す範囲 ---

MIN_SHARED_EVIDENCE = 8  # ほかの記憶の項目と判断を、根拠の発言で結び付けるときの最短の長さ


def stale_records(state, project, others):
    """ほかの記憶領域（作業記憶・従来形式の記憶）の項目のうち、このプロジェクトで終了・置き換え・訂正された判断と
    同じ発言から作られたものを返す。others は {"source", "text", "evidence", ...} のリスト。

    根拠の発言（evidence）が、判断の根拠の発言と一方が他方を含む関係にあるときだけ結び付ける（文字列の確認）。
    同じ発言が現在有効・確認待ちの判断にも当てはまるときは、どちらの記録か決められないので結び付けない。
    結び付けられない項目は、回答 AI への「方針の有効性は判断の記録を優先する」という指示で扱う。
    """
    own = [d for d in project_decisions(state, project) if d["status"] != STATUS_REVERTED]

    def linked(decision, evidence):
        other = (decision.get("evidence") or "").strip()
        return len(other) >= MIN_SHARED_EVIDENCE and (_contains(other, evidence) or _contains(evidence, other))

    found = []
    for item in others:
        evidence = item.get("evidence")
        if not isinstance(evidence, str) or len(evidence.strip()) < MIN_SHARED_EVIDENCE:
            continue
        evidence = evidence.strip()
        current = [d for d in own if d["status"] in (STATUS_ACTIVE, STATUS_PENDING) and linked(d, evidence)]
        past = [d for d in own if d["status"] in PAST_STATUSES and linked(d, evidence)]
        if past and not current:
            found.append({**item, "decision_id": past[0]["id"], "status": past[0]["status"]})
    return found


def recent_user_texts(messages, limit=MAX_RECENT_UTTERANCES):
    """会話のうち、最後のユーザー発言（現在の発言）より前のユーザー発言を、新しいものから limit 件、古い順で返す。

    AI の応答は渡さない（AI 自身の発言を、ユーザーが決めた判断として記憶しないため）。
    """
    users = [m["content"] for m in messages if m.get("role") == "user"]
    previous = users[:-1]
    return previous[-limit:] if limit > 0 else []


def _truncate(text, limit=MAX_UTTERANCE_CHARS):
    return text if len(text) <= limit else text[:limit] + f"…（以下 {len(text) - limit}文字省略）"


def select_for_prompt(state, project, queries=(), others=()):
    """回答AI・抽出AIへ渡す判断を選ぶ。

    戻り値の dict:
    - active / active_total: 現在有効な判断（更新の新しいものから MAX_ACTIVE_DECISIONS 件、登録順に並べ直す）
    - proposals / pending_total: 確認待ちの変更（置き換え・訂正なら確認待ちの新しい判断を含む。MAX_PENDING_ITEMS 件まで）
    - past / past_total: 終了・置き換え・訂正された判断。検索語に一致したもの、表示する有効な判断が置き換えた以前の判断、
      最近変わったものの順に MAX_PAST_DECISIONS 件まで
    """
    own = [d for d in project_decisions(state, project) if d["status"] != STATUS_REVERTED]
    active = [d for d in own if d["status"] == STATUS_ACTIVE]
    shown_active = sorted(active, key=lambda d: d["updated_at"] or "", reverse=True)[:MAX_ACTIVE_DECISIONS]
    shown_active = [d for d in active if d in shown_active]
    proposals = open_proposals(state, project)
    pending_total = len(proposals)
    past = [d for d in own if d["status"] in PAST_STATUSES]
    keyword_sets = [normalize(q).split() for q in queries if isinstance(q, str) and q.strip()]

    def matches(decision):
        haystack = normalize(
            "\n".join(
                [
                    decision["statement"],
                    decision.get("reason") or "",
                    decision.get("evidence") or "",
                    *decision["targets"],
                    *((decision["end"] or {}).get(k) or "" for k in ("end_evidence", "evidence")),
                ]
            )
        )
        return any(keywords and all(k in haystack for k in keywords) for keywords in keyword_sets)

    predecessors = {d["supersedes"] for d in shown_active if d["supersedes"]}
    ordered = (
        [d for d in past if matches(d)]
        + [d for d in past if d["id"] in predecessors]
        + sorted(past, key=lambda d: d["updated_at"] or "", reverse=True)
    )
    chosen = []
    for d in ordered:
        if d not in chosen and len(chosen) < MAX_PAST_DECISIONS:
            chosen.append(d)
    chosen = [d for d in past if d in chosen]
    return {
        "project": project,
        "active": shown_active,
        "active_total": len(active),
        "proposals": proposals[:MAX_PENDING_ITEMS],
        "pending_total": pending_total,
        "past": chosen,
        "past_total": len(past),
        "decisions": state["decisions"],
        "stale_records": stale_records(state, project, others),
    }
