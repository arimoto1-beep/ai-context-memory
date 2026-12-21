"""一次記憶の共通イベント（MVP22）。発言・確認・承認・却下・取り消し・判断の登録を、1つの形（封筒）で記録する。

    python -m ai_context_memory.events --dir <イベントのディレクトリ> verify [--json]
    python -m ai_context_memory.events --dir <イベントのディレクトリ> status [--json]
    python -m ai_context_memory.events --dir <イベントのディレクトリ> origin show
    python -m ai_context_memory.events --dir <イベントのディレクトリ> origin rotate --reason <理由>
    python -m ai_context_memory.events --dir <イベントのディレクトリ> origin restore --reason <理由> [--origin <origin_id> ...]
    python -m ai_context_memory.events --dir <イベントのディレクトリ> ack <セッション ID> --reason <理由>

ack は、利用者が不整合を認識したことの記録で、整合性が回復したことを意味しない（点検の結果も、確定の停止も変えない）。

このモジュールは AI（llm）も対話（chat）も import しない。設計と保証の範囲は docs/mvp-22.md。

保存の形:

    <イベントのディレクトリ>/store.json                         記憶ストアの識別（origin_id）と、使っている機能の一覧
    <イベントのディレクトリ>/<origin_id>/sessions.jsonl          セッションの台帳（開始・終了・復旧。追記だけ）
    <イベントのディレクトリ>/<origin_id>/<session_id>.jsonl      セッションのイベント（追記だけ。書き手はそのセッションの1プロセス）

イベント（封筒）:

- event_id は、origin_id・session_id・seq（セッション内の通し番号）から決まる。作った場所で決まり、統合しても変わらない。
  メンバー ID は含めない。内容からは決めない（同じ本文の別の発言を同じイベントにしない）
- body_sha256 = SHA-256(salt + 本文)。event_sha256 = SHA-256(本文と salt を除く全項目)。
  本文を除いた形（redacted）でも、ID と番号だけの形（stub）でも、event_sha256 と前後のつながりを確かめられる
  （共有するときに、共有しない情報を除いても、出典と整合性を確かめられるようにするため。salt は、短い本文を
  ハッシュから総当たりで当てられないようにするためのランダムな値で、本文と一緒に除く）
- prev_sha256 は、同じセッションの直前のイベントの event_sha256（最初は null）

**ハッシュと鎖は、破損・不用意な編集・欠落を点検で見つけるためのもので、悪意のある改変を防ぐものではない**
（ファイルを書き換えられる人は、鎖も台帳も計算し直して書き換えられる。鍵を使った署名ではない）。
検出できる範囲・できない範囲は docs/mvp-22.md の 5。

復旧は原始記録を書き換えない（判断 d008）：書き込み途中で止まった末尾（改行の無い断片）は切り取らず、
その後ろに session.recovered のイベントを追記して、断片の位置とハッシュを宣言する。読み手は、宣言された断片だけを飛ばす。
"""

import argparse
import codecs
import hashlib
import json
import os
import re
import secrets
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .sources import MEMBER_ID_PATTERN, parse_time
from .structured_memory import PartialWriteError, append_text, write_text_atomic

FORMAT = 2  # イベントの形式（受付の記録の format 1 の次）
STORE_FORMAT = 1
STORE_FILE = "store.json"
LEDGER_FILE = "sessions.jsonl"
CLIENT = "ai-context-memory/mvp22"

CLASS_SOURCE = "source"  # 発言・表示した文面など、起きたことの原始記録
CLASS_ACT = "act"  # 人の入力による操作（承認・却下・取り消しの y/N、コマンド）
CLASS_TRANSITION = "transition"  # Python が確定した状態遷移
CLASS_PROCESS = "process"  # 処理の記録（抽出の段階など）。共有の対象にしない
CLASSES = (CLASS_SOURCE, CLASS_ACT, CLASS_TRANSITION, CLASS_PROCESS)

SCOPE_PROJECT = "project"
SCOPE_GLOBAL = "global"
SCOPE_UNSPECIFIED = "unspecified"  # プロジェクト未指定のセッション（全プロジェクト共通ではない）
SCOPES = (SCOPE_PROJECT, SCOPE_GLOBAL, SCOPE_UNSPECIFIED)

KIND_SESSION_START = "session.start"
KIND_SESSION_END = "session.end"
KIND_SESSION_RECOVERED = "session.recovered"
KIND_UTTERANCE = "utterance"
KIND_COMMAND = "command"
KIND_CONFIRMATION = "confirmation"  # confirmation.<確認ログのイベント名>
KIND_REVERT = "revert"  # revert.<取り消しログのイベント名>
KIND_DECISION = "decision"  # 判断のログの1行（1つの発言・操作から生じたイベントのまとまり）
KIND_PENDING_DISMISS = "pending.dismiss"  # 長期状態の保留の却下
KIND_STAGE = "stage"  # 抽出の段階の結果
KIND_REPAIR_MIRROR = "repair.mirror"  # 写しの修復の開始（利用者が明示して行った操作の記録。完了は repair.mirror.done）
KIND_REPAIR_DONE = "repair.mirror.done"  # 写しの修復の結果（applied / not_applied / unknown）
KIND_MIRROR_BIND = "mirror.bind"  # 写し先の対応付け（保存先の構成を変えた後、利用者が明示して行った操作の記録）
CLOSING_KINDS = (KIND_SESSION_END, KIND_SESSION_RECOVERED)

# 状態遷移の根拠。承認ではないもの（AI の候補を Python が文字列で確かめただけ）を、承認と区別する
BASIS_HUMAN_APPROVED = "human_approved"
BASIS_AUTO_VALIDATED = "auto_validated"

FORM_FULL = "full"
FORM_REDACTED = "redacted"  # 本文と salt を除いた形（項目は残る）
FORM_STUB = "stub"  # 位置と event_sha256 だけの形
FORMS = (FORM_FULL, FORM_REDACTED, FORM_STUB)

HEADER_KEYS = ("format", "event_id", "origin_id", "session_id", "seq", "prev_sha256", "class", "kind", "member_id",
               "actor", "scope", "project", "source", "uttered_at", "recorded_at", "refs", "ext", "body_sha256")
STUB_KEYS = ("format", "form", "origin_id", "session_id", "seq", "event_sha256")

# 記憶ストアで使っている、旧版のコードでは読めない機能（store.json の features）。知らない機能があれば起動しない
FEATURE_DECISION_REJECT = "decisions.reject"  # 判断のログに却下（reject）のイベントがある。MVP21 以前では読めない
FEATURE_PENDING_DISMISSED = "pending.dismissed"  # 長期状態の保留に却下済み（dismissed）の状態がある。MVP21 以前では読めない
KNOWN_FEATURES = (FEATURE_DECISION_REJECT, FEATURE_PENDING_DISMISSED)

STAGE_ANSWER = "answer"
STAGE_MEMORIES = "memories"
STAGE_MEMORY_STATE = "memory_state"
STAGE_DECISIONS = "decisions"
STAGE_WORKING_MEMORY = "working_memory"
OUTCOME_DONE = "done"
OUTCOME_FAILED = "failed"
OUTCOME_SKIPPED = "skipped"  # その段階を行わないと決めた（書き込みを止めているなど）。未処理として残す
STAGE_OUTCOMES = (OUTCOME_DONE, OUTCOME_FAILED, OUTCOME_SKIPPED)

ID_PATTERN_CHARS = set("0123456789abcdef")


class EventError(Exception):
    """イベントの保存先を使えない・書けない。メッセージはそのままユーザーに表示できる。"""


# --- 記録の状態（読めなかったことを、空であること・無いことと混同しない） ---

STATE_PRESENT = "present"  # 存在し、読めた（中身の形は、読み手ごとに確かめる）
STATE_EMPTY = "empty"  # 存在し、0 バイト
STATE_ABSENT = "absent"  # 存在しない
STATE_UNREADABLE = "unreadable"  # 存在するが、読み取れない
STATE_LABELS = {STATE_PRESENT: "ある", STATE_EMPTY: "空", STATE_ABSENT: "無い", STATE_UNREADABLE: "読めない"}


def read_raw(path):
    """ファイルを読み、(状態, バイト列, 読めなかった理由) を返す。読めないことを、空・無いことにしない。"""
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        return STATE_ABSENT, b"", None
    except OSError as e:
        return STATE_UNREADABLE, b"", str(e)
    return (STATE_PRESENT if raw else STATE_EMPTY), raw, None


def json_prefix(chunk):
    """バイト列が、JSON オブジェクト1個を書いている途中（先頭からの一部分）でありうるかを返す。

    書き込み途中で止まった行（断片）は、正しい行の先頭からの一部分になる。途中のバイトが変わった行・別の内容の行は、
    そうならないことが多い。真なら「断片でありうる」で、「断片である」ではない（完全だった行の末尾が失われた場合と区別できない）。
    完全な JSON（閉じている）は偽（書き込み途中ではない）。
    """
    try:
        text = codecs.getincrementaldecoder("utf-8")().decode(bytes(chunk), False)
    except UnicodeDecodeError:
        return False
    text = text.lstrip("\ufeff")
    if not text.startswith("{"):
        return False
    stack = []  # 開いている括弧
    state = "value"  # value / key_or_end / colon / comma_or_end / key
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in " \t\r":
            i += 1
            continue
        if state in ("value", "key", "key_or_end", "value_or_end"):
            if c == '"':
                j = i + 1
                while j < n:
                    if text[j] == "\\":
                        j += 2
                        continue
                    if text[j] == '"':
                        break
                    if ord(text[j]) < 0x20:
                        return False
                    j += 1
                if j >= n:
                    return True  # 文字列の途中で終わっている
                i = j + 1
                state = "colon" if state in ("key", "key_or_end") else "comma_or_end"
                continue
            if state == "key":
                return False
            if state == "key_or_end":
                if c != "}":
                    return False
                stack.pop()
                state = "comma_or_end"
                i += 1
                continue
            if c == "{":
                stack.append("{")
                state = "key_or_end"
                i += 1
                continue
            if c == "[":
                stack.append("[")
                state = "value_or_end"
                i += 1
                continue
            if c == "]" and state == "value_or_end":
                stack.pop()
                state = "comma_or_end"
                i += 1
                continue
            m = re.compile(r"t(r(ue?)?)?|f(a(l(se?)?)?)?|n(u(ll?)?)?|-[0-9.eE+\-]*|[0-9][0-9.eE+\-]*").match(text, i)
            if not m or m.end() == i:
                return False
            token = text[i:m.end()]
            if m.end() >= n:
                return True  # 数値・true/false/null の途中で終わっている（かもしれない）
            if token not in ("true", "false", "null"):
                try:
                    float(token)
                except ValueError:
                    return False
            i = m.end()
            state = "comma_or_end"
            continue
        if state == "colon":
            if c != ":":
                return False
            state = "value"
            i += 1
            continue
        # comma_or_end
        if not stack:
            return False  # 閉じた後に続きがある
        if c == ",":
            state = "key" if stack[-1] == "{" else "value"
        elif c == ("}" if stack[-1] == "{" else "]"):
            stack.pop()
        else:
            return False
        i += 1
    return bool(stack)  # 閉じていれば、書き込み途中ではない


_FRAGMENT_FIELDS = {
    "seq": re.compile(rb'"seq": (\d+)[,}]'),
    "kind": re.compile(rb'"kind": "([^"\\\\]*)"'),
    "session_id": re.compile(rb'"session_id": "([^"\\\\]*)"'),
    "event": re.compile(rb'"event": "([^"\\\\]*)"'),
}


def fragment_fields(chunk):
    """断片（書きかけの行）から読み取れる項目（最後まで書かれているものだけ）。読み取れない項目は入らない。"""
    found = {}
    for name, pattern in _FRAGMENT_FIELDS.items():
        match = pattern.search(bytes(chunk))
        if match:
            value = match.group(1).decode("utf-8", "replace")
            found[name] = int(value) if name == "seq" else value
    return found


def read_jsonl_rows(path):
    """追記だけの JSON Lines のファイルを、行ごとに読む（点検・照合用。何も書かない）。

    返す dict: state（STATE_*）、error、rows（[(行番号, dict)]。JSON オブジェクトとして読めた行）、
    torn（書き込み途中でありうる読めない行の行番号）、broken（それ以外の読めない行の行番号。破損）、size、raw。
    読めないファイル・読めない行を、行が無いことにしない（呼び出し側が state・broken を確かめる）。
    """
    state, raw, error = read_raw(path)
    return parse_jsonl_rows(raw, state, error)


def parse_jsonl_rows(raw, state=None, error=None):
    """read_jsonl_rows の、バイト列を読む部分（ファイルを書く前の内容を、同じ方法で確かめるときにも使う）。"""
    if state is None:
        state = STATE_PRESENT if raw else STATE_EMPTY
    result = {"state": state, "error": error, "rows": [], "torn": [], "broken": [], "size": len(raw), "raw": raw}
    for number, chunk in enumerate(raw.split(b"\n"), start=1):
        chunk = chunk.rstrip(b"\r")
        if not chunk.strip():
            continue
        try:
            row = json.loads(chunk.decode("utf-8-sig" if number == 1 else "utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            (result["torn"] if json_prefix(chunk) else result["broken"]).append(number)
            continue
        if isinstance(row, dict):
            result["rows"].append((number, row))
        else:
            result["broken"].append(number)
    return result


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="microseconds")


def canonical(value):
    """ハッシュの対象にする決まった形（項目の順・空白・改行の違いで変わらない）。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def event_id_for(origin_id, session_id, seq, nonce=None):
    """イベントの ID。通常のイベントは、記憶ストア・セッション・通し番号で決まる。

    復旧で追記する終了の印（session.recovered）は、nonce（ランダムな値。ext.id_nonce に残す）を加えた別の系統の ID にする。
    末尾が失われたセッションを閉じるとき、終了の印は、失われたイベントと同じ通し番号になる。通し番号だけで ID を決めると、
    失われたイベントの ID を別のイベントに再利用してしまうため（同じ ID が、別の内容を指さないようにする）。
    """
    if nonce is None:
        return "ev" + sha256_text(canonical([origin_id, session_id, seq]))[:32]
    return "ev" + sha256_text(canonical([origin_id, session_id, seq, "recovered", nonce]))[:32]


def id_nonce_of(event):
    """そのイベントの ID の計算に使う nonce（復旧の終了の印だけ。ほかは None）。"""
    if event.get("kind") != KIND_SESSION_RECOVERED or not isinstance(event.get("ext"), dict):
        return None
    nonce = event["ext"].get("id_nonce")
    return nonce if isinstance(nonce, str) and nonce else None


def body_hash(salt, body):
    return sha256_text(salt + "\n" + canonical(body))


def header_of(event):
    return {key: event.get(key) for key in HEADER_KEYS}


def header_hash(event):
    return sha256_text(canonical(header_of(event)))


def scope_of(project):
    return (SCOPE_PROJECT, project) if project is not None else (SCOPE_UNSPECIFIED, None)


def build_event(*, origin_id, session_id, seq, prev_sha256, klass, kind, body, member_id=None, actor=None,
                project=None, scope=None, source="cli", uttered_at=None, recorded_at=None, refs=(), ext=None, salt=None):
    """イベント（完全な形）を作る。保存はしない。"""
    if scope is None:
        scope, project = scope_of(project)
    salt = salt or secrets.token_hex(16)
    ext = dict(ext or {})
    if kind == KIND_SESSION_RECOVERED and not ext.get("id_nonce"):
        ext["id_nonce"] = secrets.token_hex(16)
    event = {
        "format": FORMAT,
        "event_id": event_id_for(origin_id, session_id, seq,
                                 ext.get("id_nonce") if kind == KIND_SESSION_RECOVERED else None),
        "origin_id": origin_id,
        "session_id": session_id,
        "seq": seq,
        "prev_sha256": prev_sha256,
        "class": klass,
        "kind": kind,
        "member_id": member_id,
        "actor": actor,
        "scope": scope,
        "project": project,
        "source": source,
        "uttered_at": uttered_at,
        "recorded_at": recorded_at or now_iso(),
        "refs": list(refs),
        "ext": ext,
        "body_sha256": body_hash(salt, body),
        "salt": salt,
        "body": body,
    }
    event["event_sha256"] = header_hash(event)
    return event


def form_of(event):
    if not isinstance(event, dict):
        return None
    if event.get("form") == FORM_STUB:
        return FORM_STUB
    if "body" in event:
        return FORM_FULL
    return FORM_REDACTED


def redact(event, form=FORM_REDACTED):
    """共有しない本文（か、イベントの項目すべて）を除いた形を返す。元のイベントは変えない。

    redacted: 項目（誰が・いつ・どの種類・どのプロジェクト）は残し、本文と salt を除く。event_sha256 は検証できる
    stub: 位置（origin_id・session_id・seq）と event_sha256 だけ。前後のイベントのつながりは確かめられる
    """
    if form == FORM_FULL:
        return dict(event)
    if form == FORM_STUB:
        return {"format": FORMAT, "form": FORM_STUB, "origin_id": event["origin_id"], "session_id": event["session_id"],
                "seq": event["seq"], "event_sha256": event["event_sha256"]}
    if form_of(event) == FORM_STUB:
        raise EventError("stub から redacted は作れません")
    return {**header_of(event), "form": FORM_REDACTED, "event_sha256": event["event_sha256"]}


def _is_hash(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= ID_PATTERN_CHARS


def event_problems(event):
    """1件のイベントの形とハッシュの問題（前後のつながりは parse_session が確かめる）。"""
    if not isinstance(event, dict):
        return ["JSON オブジェクトではありません"]
    if event.get("format") != FORMAT:
        return [f"format が {FORMAT} ではありません"]
    form = form_of(event)
    problems = []
    for name in ("origin_id", "session_id"):
        if not (isinstance(event.get(name), str) and event[name].strip()):
            problems.append(f"{name} が無いか文字列ではありません")
    seq = event.get("seq")
    if not (isinstance(seq, int) and not isinstance(seq, bool) and seq >= 1):
        problems.append("seq が 1 以上の整数ではありません")
    if not _is_hash(event.get("event_sha256")):
        problems.append("event_sha256 が SHA-256 の形ではありません")
    if form == FORM_STUB:
        problems += [f"知らない項目があります: {key!r}" for key in event if key not in STUB_KEYS]
        return problems
    allowed = HEADER_KEYS + ("event_sha256",) + (("salt", "body") if form == FORM_FULL else ("form",))
    problems += [f"知らない項目があります: {key!r}" for key in event if key not in allowed]
    missing = [key for key in HEADER_KEYS if key not in event]
    if missing:
        return problems + [f"項目がありません: {', '.join(missing)}"]
    if problems:
        return problems
    if event["class"] not in CLASSES:
        problems.append("class が不正です")
    if not (isinstance(event["kind"], str) and event["kind"].strip()):
        problems.append("kind が無いか文字列ではありません")
    if event["scope"] not in SCOPES:
        problems.append("scope が不正です")
    elif (event["scope"] == SCOPE_PROJECT) != isinstance(event["project"], str):
        problems.append("scope と project が合いません（project はプロジェクトの記録のときだけ）")
    if event["member_id"] is not None and not (
        isinstance(event["member_id"], str) and MEMBER_ID_PATTERN.fullmatch(event["member_id"])
    ):
        problems.append("member_id が null か、正しい形のメンバー ID ではありません")
    if parse_time(event["recorded_at"]) is None:
        problems.append("recorded_at がタイムゾーンつきの ISO 8601 の日時ではありません")
    if event["uttered_at"] is not None and parse_time(event["uttered_at"]) is None:
        problems.append("uttered_at が null か、タイムゾーンつきの ISO 8601 の日時ではありません")
    if event["prev_sha256"] is not None and not _is_hash(event["prev_sha256"]):
        problems.append("prev_sha256 が null か SHA-256 の形ではありません")
    if not isinstance(event["refs"], list) or not isinstance(event["ext"], dict):
        problems.append("refs・ext の形が不正です")
    if problems:
        return problems
    if event["event_id"] != event_id_for(event["origin_id"], event["session_id"], event["seq"], id_nonce_of(event)):
        problems.append("event_id が、origin_id・session_id・seq から求めた値と違います")
    try:
        if event["event_sha256"] != header_hash(event):
            problems.append("event_sha256 がイベントの項目と一致しません（項目が変わった可能性があります）")
        if form == FORM_FULL and event["body_sha256"] != body_hash(event.get("salt") or "", event["body"]):
            problems.append("body_sha256 が本文と一致しません（本文が変わった可能性があります）")
    except (TypeError, ValueError) as e:
        problems.append(f"ハッシュを計算できません ({e})")
    return problems


# --- 記憶ストアの識別（store.json） ---


def new_origin_id():
    return "o" + secrets.token_hex(16)


def load_store(events_dir):
    """store.json を読む。無ければ None。読めない・形が不正・知らない機能があるときは EventError（作り直さない）。"""
    path = Path(events_dir) / STORE_FILE
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as e:
        raise EventError(f"記憶ストアの識別を読み込めません: {path} ({e})") from e
    try:
        store = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise EventError(f"記憶ストアの識別が JSON として読めません: {path} ({e})") from e
    if (
        not isinstance(store, dict)
        or store.get("format") != STORE_FORMAT
        or not _is_name(store.get("origin_id"))
        or not _is_name(store.get("legacy_origin_id"))
        or not isinstance(store.get("features"), list)
        or not all(isinstance(f, str) for f in store["features"])
        or not isinstance(store.get("origins", []), list)
        or not all(isinstance(o, dict) and _is_name(o.get("origin_id")) for o in store.get("origins", []))
    ):
        raise EventError(f"記憶ストアの識別の形式が不正です: {path}（作り直しません。バックアップから戻すか、内容を確かめてください）")
    store.setdefault("origins", [])
    unknown = [f for f in store["features"] if f not in KNOWN_FEATURES]
    if unknown:
        raise EventError(
            f"この記憶ストアは、このコードが知らない機能を使っています: {', '.join(map(str, unknown))}"
            f"（{path}。新しい版のコードで書かれた記憶ストアです。この版では読み書きしません）"
        )
    return store


def _is_name(value):
    """フォルダ名にできる識別子か（origin_id など）。"""
    return isinstance(value, str) and bool(value.strip()) and not (set(value) & set('/\\:*?"<>|')) and value not in (".", "..")


def store_origins(store):
    """その記憶ストアの origin_id（古い順。現在の origin_id を含む）。"""
    return list(dict.fromkeys([o["origin_id"] for o in store.get("origins", [])] + [store["origin_id"]]))


def origin_dirs(events_dir):
    """イベントのディレクトリにある、セッションの記録を持つフォルダの名前（store.json に書かれているかは問わない）。"""
    root = Path(events_dir)
    if not root.exists():
        return []
    try:
        return sorted(d.name for d in root.iterdir() if d.is_dir() and any(d.glob("*.jsonl")))
    except OSError as e:
        raise EventError(f"イベントのディレクトリを読み込めません: {root} ({e})") from e


def unknown_origins(events_dir, store):
    """store.json に書かれていないのに、セッションの記録を持つフォルダ（別の記憶ストアの記録の混入か、store.json の巻き戻し）。"""
    known = set(store_origins(store)) if store else set()
    return [name for name in origin_dirs(events_dir) if name not in known]


def _save_store(events_dir, store):
    path = Path(events_dir) / STORE_FILE
    try:
        write_text_atomic(path, json.dumps(store, ensure_ascii=False, indent=1) + "\n")
    except OSError as e:
        raise EventError(f"記憶ストアの識別を保存できません: {path} ({e})") from e


def ensure_store(events_dir, has_records=False):
    """store.json を読み、無ければ作る（origin_id はここで1度だけ決めるランダムな値）。書き手だけが呼ぶ。

    store.json が無いのに、セッションの記録のフォルダがある・従来のファイルがイベントを指している（has_records）ときは、
    新しい記憶ストアとして作らない（EventError）。store.json だけが失われた記憶ストアを、空の新しい記憶ストアと取り違えないため。
    """
    store = load_store(events_dir)
    if store is not None:
        return store
    ensure_store_absent(events_dir, has_records)
    origin_id = new_origin_id()
    store = {
        "format": STORE_FORMAT,
        "origin_id": origin_id,
        # 既存の記録（イベント ID を持たない行）の ID を求めるときに使う。origin_id を付け替えても変えない
        "legacy_origin_id": origin_id,
        "origins": [{"origin_id": origin_id, "created_at": now_iso(), "reason": "created"}],
        "features": [],
    }
    _save_store(events_dir, store)
    return store


def ensure_store_absent(events_dir, has_records=False):
    """store.json が無いことが、イベントをまだ使っていないこととして正常かを確かめる（何も書かない）。正常でなければ EventError。"""
    found = origin_dirs(events_dir)
    if found or has_records:
        what = (f"セッションの記録のフォルダが {len(found)} 個あります" if found
                else "従来のファイルに、一次記憶のイベントを指す記録があります")
        raise EventError(
            f"記憶ストアの識別（{Path(events_dir) / STORE_FILE}）がありませんが、{what}。新しい記憶ストアとしては始めません"
            "（イベントのディレクトリをバックアップから戻してください。戻せないときは、acm-events origin restore で、"
            "残っている記録の候補を確かめてください）")


def restore_candidates(events_dir):
    """store.json を作り直すときの候補：記録のフォルダごとに、読み取れた識別の情報を返す（何も書かない）。

    [{"origin_id", "sessions", "events", "first_at", "last_at", "legacy_origin_ids", "chains", "foreign", "problems"}]
    legacy_origin_ids・chains は、セッションの開始の記録（session.start）に残っている値（重複を除く）。
    foreign は、フォルダ名と違う origin_id を持つイベントの数。
    """
    rows = []
    for name in origin_dirs(events_dir):
        row = {"origin_id": name, "sessions": 0, "events": 0, "first_at": None, "last_at": None,
               "legacy_origin_ids": [], "chains": [], "foreign": 0, "problems": 0, "features": []}
        scan = scan_origin(events_dir, name) if _is_name(name) else None
        if scan is None:
            row["problems"] = 1
            rows.append(row)
            continue
        row["sessions"] = len(scan.sessions)
        row["problems"] = len(scan.problems)
        features = set()
        for session_id in dict.fromkeys([*scan.ledger, *sorted(scan.sessions)]):
            read = scan.sessions.get(session_id)
            if read is None:
                continue
            for event in read.events:
                row["events"] += 1
                if event.get("origin_id") != name:
                    row["foreign"] += 1
                if form_of(event) != FORM_FULL:
                    continue
                at = event["recorded_at"]
                row["first_at"] = min(filter(None, [row["first_at"], at]))
                row["last_at"] = max(filter(None, [row["last_at"], at]))
                body = event["body"] if isinstance(event["body"], dict) else {}
                if event["kind"] == KIND_SESSION_START:
                    legacy = body.get("legacy_origin_id")
                    if _is_name(legacy) and legacy not in row["legacy_origin_ids"]:
                        row["legacy_origin_ids"].append(legacy)
                    chain = body.get("origins")
                    if isinstance(chain, list) and all(_is_name(o) for o in chain) and chain not in row["chains"]:
                        row["chains"].append(chain)
                elif event["kind"] == KIND_PENDING_DISMISS:
                    features.add(FEATURE_PENDING_DISMISSED)
                elif event["kind"] == KIND_DECISION and any(
                    isinstance(e, dict) and e.get("event") == "reject" for e in body.get("events") or []
                ):
                    features.add(FEATURE_DECISION_REJECT)
        row["features"] = [f for f in KNOWN_FEATURES if f in features]
        rows.append(row)
    return rows


def restore_store(events_dir, reason, origins):
    """store.json が失われた記憶ストアの識別を、残っているセッションの記録から作り直す。利用者が明示して行う。

    origins は、この記憶ストアのものとして復元する記録のフォルダ（origin_id）の一覧で、利用者が明示する
    （見つかったフォルダを、自動では取り込まない。別の記憶ストアの記録が混ざっていても、それを自分の記録にしない）。
    次を確かめ、1つでも満たさなければ、何も書かずに EventError：
    - 指定したフォルダがすべてあり、フォルダ名と違う origin_id のイベントを含まない
    - legacy_origin_id（イベントの ID を持たない既存の行の ID の元）を、指定したフォルダのセッションの開始の記録から読み取れ、
      すべて同じ値である（読み取れない・食い違うときは、既存の行の ID が変わりうるので、作り直さない。推測しない）
    - セッションの開始の記録に残っている origin の並び（origins。origin_id を付け替えた履歴）が互いに矛盾せず、
      指定したフォルダが、その並びに含まれる。並びにあってフォルダがある origin は、すべて指定されている
    これから書くイベントは、新しい origin_id（どれが現在の origin だったかは分からない。新しい値なら、既存のイベントの ID と
    重ならない）。既存のイベント・既存の行の ID は変わらない。使っている機能（features）は、指定したフォルダのイベントから決める
    （イベントが失われていると漏れることがある。acm-audit が、機能の記録が無いのに却下がある場合を報告する）。
    失われた記録は戻らない。指定しなかったフォルダは、作り直した後も「知らない origin」の不整合として残る。
    """
    path = Path(events_dir) / STORE_FILE
    if path.exists():
        raise EventError(f"記憶ストアの識別は既にあります: {path}（読めないときは、作り直さず、内容を確かめてください）")
    origins = list(dict.fromkeys(origins or []))
    if not origins:
        raise EventError("復元する記録のフォルダ（--origin）を指定してください（見つかったフォルダを、自動では取り込みません）")
    found = {row["origin_id"]: row for row in restore_candidates(events_dir)}
    missing = [o for o in origins if o not in found]
    if missing:
        raise EventError(f"指定した記録のフォルダがありません: {', '.join(missing)}")
    chosen = [found[o] for o in origins]
    foreign = [r["origin_id"] for r in chosen if r["foreign"]]
    if foreign:
        raise EventError(f"フォルダ名と違う origin_id のイベントを含むフォルダがあります: {', '.join(foreign)}（作り直しません）")
    legacy = sorted({value for r in chosen for value in r["legacy_origin_ids"]})
    without = [r["origin_id"] for r in chosen if not r["legacy_origin_ids"]]
    if len(legacy) != 1 or without:
        raise EventError(
            "legacy_origin_id（既存の行の ID の元）を確かめられません"
            + (f"（食い違う値があります: {', '.join(legacy)}）" if len(legacy) > 1 else "")
            + (f"（セッションの開始の記録から読み取れないフォルダ: {', '.join(without)}）" if without else "")
            + "。既存の行の ID が変わりうるため、作り直しません（イベントのディレクトリを、バックアップから戻してください）")
    chains = sorted({tuple(chain) for r in chosen for chain in r["chains"]}, key=len)
    for shorter, longer in zip(chains, chains[1:]):
        if longer[:len(shorter)] != shorter:
            raise EventError("セッションの開始の記録に残っている origin の並びが、互いに矛盾します（別の記憶ストアの記録が"
                             "混ざっている可能性）。作り直しません")
    chain = list(chains[-1]) if chains else []
    # 指定しなかったフォルダのうち、指定したフォルダと同じ並びに連なるもの（同じ記憶ストアの、付け替えた後の origin）
    linked = [r["origin_id"] for r in found.values() if r["origin_id"] not in origins
              and any(set(c) & set(origins) for c in r["chains"])]
    if linked:
        raise EventError(f"指定したフォルダと同じ記憶ストアの記録のフォルダが、指定されていません: {', '.join(linked)}"
                         "（--origin で、すべて指定してください）")
    if chain:
        outside = [o for o in origins if o not in chain]
        if outside:
            raise EventError(f"指定したフォルダが、記録に残っている origin の並びにありません: {', '.join(outside)}"
                             "（別の記憶ストアの記録の可能性）。作り直しません")
        omitted = [o for o in chain if o in found and o not in origins]
        if omitted:
            raise EventError(f"この記憶ストアの origin の並びにあるフォルダが、指定されていません: {', '.join(omitted)}"
                             "（--origin で、すべて指定してください）")
        if legacy[0] != chain[0]:
            raise EventError("legacy_origin_id が、origin の並びの最初の値と違います（識別の情報が矛盾します）。作り直しません")
    else:
        chain = list(origins)  # 並びの記録が無い（古い形のセッション）。指定された順をそのまま使う
    origin_id = new_origin_id()
    now = now_iso()
    features = {f for r in chosen for f in r["features"]}
    store = {
        "format": STORE_FORMAT,
        "origin_id": origin_id,
        "legacy_origin_id": legacy[0],
        "origins": [*({"origin_id": name, "created_at": None, "reason": "restored"} for name in chain),
                    {"origin_id": origin_id, "created_at": now, "reason": f"restore: {reason}"}],
        "features": [f for f in KNOWN_FEATURES if f in features],
        "restored": {"at": now, "reason": reason, "found_origins": list(origins),
                     "not_restored": [o for o in found if o not in origins]},
    }
    _save_store(events_dir, store)
    return store


def add_feature(events_dir, feature):
    """旧版のコードで読めなくなる機能を使い始めることを、使う前に store.json へ記録する。既にあれば何もしない。"""
    if feature not in KNOWN_FEATURES:
        raise EventError(f"知らない機能です: {feature}")
    store = load_store(events_dir)
    if store is None:
        raise EventError("記憶ストアの識別（store.json）がありません")
    if feature in store["features"]:
        return store
    store["features"] = [*store["features"], feature]
    _save_store(events_dir, store)
    return store


def rotate_origin(events_dir, reason):
    """origin_id を付け替える（記憶ストアを複製して、別のストアとして使い始めるとき）。利用者が明示して行う。

    これから書くイベントだけが新しい origin_id になる。既存のイベント・既存の記録から求める ID（legacy_origin_id）は変えない。
    """
    store = load_store(events_dir)
    if store is None:
        raise EventError("記憶ストアの識別（store.json）がありません")
    origin_id = new_origin_id()
    store["origin_id"] = origin_id
    store["origins"] = [*store.get("origins", []), {"origin_id": origin_id, "created_at": now_iso(), "reason": reason}]
    _save_store(events_dir, store)
    return store


# --- 既存の記録（イベント ID を持たない行）の ID ---


def legacy_ids(legacy_origin_id, log_kind, records):
    """既存のログの行（解析済みの dict）の列に、読み取りのたびに同じ値になる ID を付けて返す（書き込まない）。

    event_id を持つ行（MVP22 以降の行）は、その値。持たない行は、記憶ストア・ログの種類・内容・**同じ内容の行のうち何番目か**から
    決める（同じ内容の別の行を同じ ID にしない。追記だけのログなので、何番目かは変わらない）。
    解析した内容から求めるので、改行（CRLF / LF）・項目の順・空白の違いでは変わらない。
    """
    seen = {}
    ids = []
    for record in records:
        if isinstance(record, dict) and isinstance(record.get("event_id"), str):
            ids.append(record["event_id"])
            continue
        digest = sha256_text(canonical(record))
        occurrence = seen.get(digest, 0)
        seen[digest] = occurrence + 1
        ids.append("lg" + sha256_text(canonical([legacy_origin_id, log_kind, digest, occurrence]))[:32])
    return ids


# --- セッションの台帳 ---


def session_dir(events_dir, origin_id):
    return Path(events_dir) / origin_id


def session_path(events_dir, origin_id, session_id):
    return session_dir(events_dir, origin_id) / f"{session_id}.jsonl"


def _append(path, text):
    try:
        append_text(Path(path), text)
    except PartialWriteError as e:
        raise EventError(f"イベントの追記が途中で失敗し、途中までの内容を取り除けませんでした: {e}") from e
    except OSError as e:
        raise EventError(f"イベントを保存できませんでした: {path} ({e})") from e


def append_ledger(events_dir, origin_id, row):
    _append(session_dir(events_dir, origin_id) / LEDGER_FILE, json.dumps(row, ensure_ascii=False) + "\n")


LEDGER_SESSION_ROWS = ("start", "end", "recovered", "ack")
LEDGER_FRAGMENTS = "fragments"  # 書きかけの行（台帳への追記の途中で止まった行）を、位置とハッシュで宣言する行


@dataclass
class LedgerRead:
    state: str = STATE_ABSENT
    sessions: dict = field(default_factory=dict)  # session_id → {"start", "close", "ack"}（台帳に現れた順）
    problems: list = field(default_factory=list)  # 読めない・形が不正・書き込み途中の形でもない行（文字列）
    torn: list = field(default_factory=list)  # 宣言されていない、書き込み途中でありうる行 {"offset","length","sha256","line","fields"}
    declared: list = field(default_factory=list)  # 宣言済みの書きかけの行


def read_ledger_full(events_dir, origin_id):
    """台帳を読む（何も書かない）。読めない行を、黙って無いことにしない。

    - JSON として読めて、形の正しい行：セッションの開始・終了・復旧・承知（ack）と、書きかけの宣言（fragments）
    - 読めない行のうち、宣言（fragments）にある行：書きかけとして飛ばす（declared に残す）
    - 読めない行のうち、宣言に無く、書き込み途中でありうる行（JSON の先頭からの一部分）：torn（recover_ledger が宣言する）
    - それ以外（途中が変わった行・形の不正な行・知らない種類の行）：problems（不整合。自動では直さない）
    ack は、そのセッションの不整合を利用者が認識したという記録。点検と確定の停止には影響しない。
    """
    path = session_dir(events_dir, origin_id) / LEDGER_FILE
    result = LedgerRead()
    result.state, raw, error = read_raw(path)
    if result.state == STATE_UNREADABLE:
        result.problems.append(f"台帳を読み込めません: {path} ({error})")
        return result
    chunks = []
    position = 0
    number = 0
    while position < len(raw):
        newline = raw.find(b"\n", position)
        end = len(raw) if newline < 0 else newline
        number += 1
        chunk = raw[position:end].rstrip(b"\r")
        if chunk.strip():
            chunks.append((number, position, chunk))
        position = end + 1
    parsed = []
    declared = {}
    for number, offset, chunk in chunks:
        row = None
        try:
            row = json.loads(chunk.decode("utf-8-sig" if offset == 0 else "utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass
        parsed.append((number, offset, chunk, row))
        if isinstance(row, dict) and row.get("event") == LEDGER_FRAGMENTS and isinstance(row.get("fragments"), list):
            for fragment in row["fragments"]:
                if isinstance(fragment, dict) and isinstance(fragment.get("sha256"), str):
                    declared[fragment["sha256"]] = declared.get(fragment["sha256"], 0) + 1
    for number, offset, chunk, row in parsed:
        if row is None:
            digest = hashlib.sha256(chunk).hexdigest()
            fragment = {"offset": offset, "length": len(chunk), "sha256": digest, "line": number}
            if declared.get(digest):
                declared[digest] -= 1
                result.declared.append(fragment)
                continue
            fields = fragment_fields(chunk)
            if json_prefix(chunk) and fields.get("event", "start") in (*LEDGER_SESSION_ROWS, LEDGER_FRAGMENTS):
                result.torn.append({**fragment, "fields": fields})
            else:
                result.problems.append(f"台帳の {number} 行目が読めません（書き込み途中の形でもありません。破損の可能性）")
            continue
        name = row.get("event") if isinstance(row, dict) else None
        if name == LEDGER_FRAGMENTS and isinstance(row.get("fragments"), list):
            continue
        session_id = row.get("session_id") if isinstance(row, dict) else None
        if name not in LEDGER_SESSION_ROWS or not _is_name(session_id):
            result.problems.append(f"台帳の {number} 行目の形が不正です（知らない種類の行か、session_id が正しくありません）")
            continue
        if name in ("end", "recovered") and not (
            isinstance(row.get("count"), int) and not isinstance(row.get("count"), bool) and row["count"] >= 0
            and (row.get("last_sha256") is None or _is_hash(row.get("last_sha256")))
        ):
            result.problems.append(f"台帳の {number} 行目の形が不正です（終了の記録の件数・ハッシュ）")
            continue
        entry = result.sessions.setdefault(session_id, {"start": None, "close": None, "ack": None})
        if name == "start":
            entry["start"] = row
        elif name in ("end", "recovered"):
            entry["close"] = row
        else:
            entry["ack"] = row
    return result


def read_ledger(events_dir, origin_id):
    """台帳を読む。{session_id: {"start", "close", "ack"}} と問題のリスト（宣言されていない書きかけの行も、問題に含める）。"""
    ledger = read_ledger_full(events_dir, origin_id)
    return ledger.sessions, ledger.problems + [f"台帳の {t['line']} 行目が書きかけです（宣言されていません）" for t in ledger.torn]


def recover_ledger(events_dir, origin_id, scan, recovered_by=None, dry_run=False):
    """台帳への追記の途中で止まった行（書きかけ）を、位置とハッシュで宣言する行を追記する。台帳の既存の内容は書き換えない。

    宣言できるのは、書きかけが、台帳からしか分からない情報を持っていなかったと確かめられる場合だけ：
    - 開始の記録（start）の書きかけ：開始の記録は、セッションの最初のイベントより前に書く。書きかけなら、そのセッションの
      ファイルは作られていない（ファイルがあるのに開始の記録が無いセッションは、これまでどおり不整合として残る）
    - 終了の記録（end / recovered）の書きかけ：終了の記録は、ファイルに終了の印を書いた後に書く。そのセッションのファイルが
      終了の印で閉じていれば、件数と最後のハッシュは、ファイルから確かめ直せる。閉じていなければ、台帳の終了の記録が示していた
      件数（末尾の切り詰めの証拠）を確かめられないので、宣言しない
    - どのセッションの、どの種類の行かを読み取れない書きかけ：開始の記録はあるが終了の記録が無く、ファイルが無いか、
      終了の印で閉じていないセッションが1つでもあれば、宣言しない（そのセッションの終了の記録だったかもしれない）
    宣言できないときは、理由のリストを返す（不整合として残す。何も書かない）。宣言したら、空のリストを返す。
    """
    torn = scan.ledger_torn
    if not torn:
        return []
    refused = []
    open_sessions = [
        session_id for session_id, entry in scan.ledger.items()
        if entry["start"] is not None and not entry["close"]
        and (scan.sessions.get(session_id) is None or not scan.sessions[session_id].closed_by)
    ]
    for fragment in torn:
        fields = fragment["fields"]
        name, session_id = fields.get("event"), fields.get("session_id")
        if name == "start" or name == "ack" or name == LEDGER_FRAGMENTS:
            continue
        if session_id is not None:
            read = scan.sessions.get(session_id)
            if read is None or not read.closed_by or read.problems:
                refused.append(
                    f"台帳の {fragment['line']} 行目は、セッション {session_id} の終了の記録の書きかけですが、そのセッションの"
                    "ファイルが終了の印で閉じていません（台帳の終了の記録が示していた件数を確かめられません）")
        elif open_sessions:
            refused.append(
                f"台帳の {fragment['line']} 行目の書きかけが、どのセッションの記録だったかを確かめられません"
                f"（終了の記録が無く、ファイルも閉じていないセッションがあります: {', '.join(open_sessions[:3])}）")
    if refused or dry_run:
        return refused
    append_ledger(events_dir, origin_id, {
        "event": LEDGER_FRAGMENTS, "at": now_iso(), "recovered_by_session": recovered_by,
        "fragments": [{k: f[k] for k in ("offset", "length", "sha256")} for f in torn],
        "fields": [f["fields"] for f in torn],
    })
    return []


# --- セッションのファイルを書く ---


# 追記の途中で中断された（KeyboardInterrupt など、EventError・OSError 以外の例外で抜けた）ときの、停止の理由。
# ディスクへ書けたかどうか（同じ番号のイベントが、すでにファイルにあるか）が分からないので、このセッションでは、以後イベントを
# 書かない（同じ番号・同じ ID を再利用しない）。原始記録は変えず、次の起動の復旧（終了の印の追記）に委ねる
INTERRUPTED = ("イベントの追記の途中で中断されたため、書き込みの結果が分かりません。同じ番号のイベントを重ねて書かないよう、"
               "このセッションでは、以後、一次記憶のイベントを書きません（記録は変えず、次の起動で、終了の記録が無いセッションとして閉じます）")


class SessionLog:
    """1つのセッションのイベントを、追記だけのファイルへ書く。書き手はこのオブジェクトを持つ1プロセスだけ。

    最初のイベントを書くときに、台帳へ開始を書き、session.start を書く（何も記録しなかった起動は、ファイルを作らない）。
    追記は、書き込みを始める前に「結果が分からない」状態にし、書けたと確かめた後にだけ戻す。途中で中断された（例外の種類を
    問わない）ときは、その状態のまま残り、以後の追記・段階の記録・終了の記録を、すべて行わない（INTERRUPTED）。
    """

    def __init__(self, events_dir, store, session_id, *, member_id=None, project=None, source="cli", stages=(),
                 start_body=None, durable=True):
        self.events_dir = Path(events_dir)
        self.origin_id = store["origin_id"]
        self.legacy_origin_id = store.get("legacy_origin_id")
        self.origins = store_origins(store)  # origin_id を付け替えた履歴（store.json を作り直すときの確認に使う）
        self.session_id = session_id
        self.member_id = member_id
        self.project = project
        self.source = source
        self.stages = list(stages)
        self.start_body = dict(start_body or {})
        self.durable = durable
        self.path = session_path(events_dir, self.origin_id, session_id)
        self.seq = 0
        self.last_sha256 = None
        self.closed = False
        self.broken = None  # 追記に失敗した理由（以後は書かない）

    def _write(self, event, sync=True):
        line = json.dumps(event, ensure_ascii=False) + "\n"
        if self.durable and sync:
            _append(self.path, line)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "ab") as f:
                f.write(line.encode("utf-8"))
        self.seq = event["seq"]
        self.last_sha256 = event["event_sha256"]

    def append(self, kind, klass, body, *, actor=None, uttered_at=None, refs=(), ext=None, sync=True):
        """イベントを1件追記して返す。書けなければ EventError（その後は、このセッションではイベントを書かない）。

        sync が偽なら、ディスクへの同期（fsync）を待たない（処理の記録用。電源断で失われても、その発言が未処理として
        残るだけで、原始記録・状態遷移は失われない。次に同期するイベントを書くときに、一緒にディスクへ届く）。
        """
        if self.closed:
            raise EventError("終了したセッションへは追記できません")
        return self._record(kind, klass, body, actor=actor, uttered_at=uttered_at, refs=refs, ext=ext, sync=sync)

    @property
    def interrupted(self):
        """追記の途中で中断され、書き込みの結果が分からないため、イベントの保存を止めているか。"""
        return self.broken == INTERRUPTED

    def _record(self, kind, klass, body, *, actor=None, uttered_at=None, refs=(), ext=None, sync=True):
        if self.broken:
            raise EventError(f"イベントの保存を停止しています（{self.broken}）")
        # 書けたと確かめるまでは、結果が分からない状態にしておく（下のどこで中断されても、この状態が残る）
        self.broken = INTERRUPTED
        try:
            if self.seq == 0 and kind != KIND_SESSION_START:
                append_ledger(self.events_dir, self.origin_id,
                              {"event": "start", "session_id": self.session_id, "at": now_iso()})
                self._write(self._build(KIND_SESSION_START, CLASS_SOURCE,
                                        {"client": CLIENT, "stages": self.stages, "legacy_origin_id": self.legacy_origin_id,
                                         "origins": self.origins, **self.start_body},
                                        actor={"role": "system"}))
            event = self._build(kind, klass, body, actor=actor, uttered_at=uttered_at, refs=refs, ext=ext)
            self._write(event, sync)
        except (EventError, OSError) as e:
            if not isinstance(e, EventError):
                self.broken = str(e)
                raise EventError(f"イベントを保存できませんでした: {self.path} ({e})") from e
            self.broken = str(e)
            raise
        self.broken = None
        return event

    def _build(self, kind, klass, body, **fields):
        return build_event(origin_id=self.origin_id, session_id=self.session_id, seq=self.seq + 1,
                           prev_sha256=self.last_sha256, klass=klass, kind=kind, body=body, member_id=self.member_id,
                           project=self.project, source=self.source, **fields)

    def close(self, end_body=None):
        """session.end を書き、台帳へ終了（件数と最後のハッシュ）を書く。何も書いていなければ何もしない。

        end_body は、終了の記録に足す項目（各記憶層の、終了時点の大きさとハッシュなど）。
        """
        if self.closed or self.seq == 0 or self.broken:
            self.closed = True
            return
        # 終了の記録の途中で中断されても、もう一度終了の記録を書かない（先に閉じた状態にする）
        self.closed = True
        self._record(KIND_SESSION_END, CLASS_SOURCE, {**(end_body or {}), "count": self.seq + 1}, actor={"role": "system"})
        append_ledger(self.events_dir, self.origin_id,
                      {"event": "end", "session_id": self.session_id, "count": self.seq,
                       "last_sha256": self.last_sha256, "at": now_iso()})


# --- セッションのファイルを読む ---


@dataclass
class SessionRead:
    name: str
    origin_id: str = None
    session_id: str = None
    events: list = field(default_factory=list)  # 読めたイベント（full / redacted / stub。ファイルの順）
    problems: list = field(default_factory=list)  # 不整合（破損・欠落・並べ替え・項目の変化）
    fragments: list = field(default_factory=list)  # 宣言どおりに飛ばした、書き込み途中の断片
    state: str = STATE_PRESENT  # ファイルの状態（STATE_*）
    # 宣言されていない、末尾の読めない部分（復旧の対象。{"offset", "length", "sha256"} のリスト）。終了の記録が無いセッションの、
    # 最後のイベントより後ろにある読めない行すべて（書き込み途中の断片と、復旧の途中で止まった終了の印の書きかけ）
    tails: list = field(default_factory=list)
    closed_by: str = None  # session.end / session.recovered / None（終了の記録が無い）
    last_seq: int = 0
    last_sha256: str = None

    @property
    def ok(self):
        return not self.problems

    @property
    def tail(self):
        return self.tails[-1] if self.tails else None

    def full_events(self):
        return [e for e in self.events if form_of(e) == FORM_FULL]


def parse_session(raw, name="(session)"):
    """セッションのファイルの内容（バイト列）を読み、形・ハッシュ・前後のつながりを確かめる。何も書かない。"""
    result = SessionRead(name=name)
    segments = []
    position = 0
    while position < len(raw):
        newline = raw.find(b"\n", position)
        end = len(raw) if newline < 0 else newline
        chunk = raw[position:end].rstrip(b"\r")
        if chunk.strip():
            segments.append((position, chunk, newline >= 0))
        position = end + 1
    parsed = []
    complete = set()  # JSON としては読めたが、イベントの形ではない行（書き込み途中ではない）
    for offset, chunk, terminated in segments:
        event = None
        try:
            value = json.loads(chunk.decode("utf-8-sig" if offset == 0 else "utf-8"))
            if isinstance(value, dict) and value.get("format") == FORMAT:
                event = value
            else:
                complete.add(offset)
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass
        parsed.append((offset, chunk, terminated, event))
    declared = {}
    for _, _, _, event in parsed:
        if event and event.get("kind") == KIND_SESSION_RECOVERED and isinstance(event.get("body"), dict):
            for fragment in event["body"].get("fragments") or []:
                if isinstance(fragment, dict) and isinstance(fragment.get("sha256"), str):
                    declared[fragment["sha256"]] = declared.get(fragment["sha256"], 0) + 1
    previous = None
    undeclared = []  # 宣言されていない読めない行のうち、まだ後ろにイベントが現れていないもの
    shapes = {}  # offset → (書き込み途中でありうるか, 読み取れた項目)

    def flush_broken():
        for fragment in undeclared:
            result.problems.append({"kind": "broken_line", "offset": fragment["offset"],
                                    "detail": "読めない行です（書き込み途中の断片としても宣言されていません）"})
        undeclared.clear()

    for index, (offset, chunk, terminated, event) in enumerate(parsed):
        if event is None:
            digest = hashlib.sha256(chunk).hexdigest()
            fragment = {"offset": offset, "length": len(chunk), "sha256": digest}
            if declared.get(digest):
                declared[digest] -= 1
                result.fragments.append(fragment)
            else:
                undeclared.append(fragment)
                # 書き込み途中でありうる形（JSON オブジェクトの先頭からの一部分）か。完全な JSON・途中が変わった行は、断片ではない
                shapes[offset] = (offset not in complete and json_prefix(chunk), fragment_fields(chunk))
            continue
        flush_broken()  # 読めない行の後ろにイベントがある＝途中の破損
        problems = event_problems(event)
        if problems:
            result.problems.append({"kind": "invalid_event", "offset": offset, "seq": event.get("seq"),
                                    "detail": "; ".join(problems)})
            continue
        if result.origin_id is None:
            result.origin_id, result.session_id = event["origin_id"], event["session_id"]
        elif (event["origin_id"], event["session_id"]) != (result.origin_id, result.session_id):
            result.problems.append({"kind": "foreign_event", "offset": offset, "seq": event["seq"],
                                    "detail": "別の記憶ストア・別のセッションのイベントが混ざっています"})
            continue
        expected = (previous["seq"] if previous else 0) + 1
        if event["seq"] != expected:
            result.problems.append({"kind": "sequence", "offset": offset, "seq": event["seq"],
                                    "detail": f"通し番号が {expected} ではありません（欠落・重複・並べ替えの可能性）"})
        elif form_of(event) != FORM_STUB and event["prev_sha256"] != (previous["event_sha256"] if previous else None):
            result.problems.append({"kind": "chain", "offset": offset, "seq": event["seq"],
                                    "detail": "直前のイベントのハッシュと合いません（差し替え・欠落の可能性）"})
        if result.closed_by:
            result.problems.append({"kind": "after_close", "offset": offset, "seq": event["seq"],
                                    "detail": "終了の記録の後にイベントがあります"})
        if event.get("kind") in CLOSING_KINDS:
            result.closed_by = event["kind"]
        result.events.append(event)
        previous = event
    if result.closed_by:
        flush_broken()  # 終了の記録の後ろの読めない行は、復旧の対象ではない
    else:
        # 終了の記録が無いセッションの末尾：書き込み途中の断片（改行の有無を問わない。復旧が、断片の後ろに改行を足してから
        # 終了の印を書く途中で止まると、改行つきの断片と、終了の印の書きかけが残る）。復旧で宣言する。
        # 断片として扱うのは、書き込み途中でありうる行だけ：(1) JSON オブジェクトの先頭からの一部分で (2) 読み取れる項目が、
        # このセッションの次のイベントと矛盾せず (3) 2つ目以降は、復旧の終了の印の書きかけ。そうでない行は、完全だった行の
        # 破損として、不整合にする（自動では閉じない）。**条件を満たす行が、本当に書き込み途中だったかは確かめられない**
        # （完全だった行の末尾が失われた場合と区別できない。写しがそのイベントを指していれば、起動時の照合が見つける）
        reasons = []
        expected = (previous["seq"] if previous else 0) + 1
        for position, fragment in enumerate(undeclared):
            torn, fields = shapes[fragment["offset"]]
            if not torn:
                reasons.append((fragment, "読めない行です（書き込み途中の形ではありません。完全だった行の破損の可能性）"))
            elif "session_id" in fields and result.session_id is not None and fields["session_id"] != result.session_id:
                reasons.append((fragment, "読めない行のセッションが、このファイルのセッションと違います"))
            elif "seq" in fields and fields["seq"] != expected:
                reasons.append((fragment, f"読めない行の通し番号（{fields['seq']}）が、次の番号（{expected}）ではありません"
                                          "（完全だった行の破損・欠落の可能性）"))
            elif position > 0 and fields.get("kind", KIND_SESSION_RECOVERED) != KIND_SESSION_RECOVERED:
                reasons.append((fragment, "書き込み途中の断片の後ろに、復旧の終了の印ではない読めない行があります"
                                          "（完全だった行の破損の可能性）"))
        if reasons:
            for fragment, detail in reasons:
                result.problems.append({"kind": "broken_line", "offset": fragment["offset"], "detail": detail})
        else:
            result.tails = list(undeclared)
    if previous:
        result.last_seq, result.last_sha256 = previous["seq"], previous["event_sha256"]
    return result


def read_session(path):
    path = Path(path)
    state, raw, error = read_raw(path)
    if state in (STATE_UNREADABLE, STATE_ABSENT):
        result = SessionRead(name=str(path), state=state)
        result.problems.append({"kind": "unreadable", "detail": f"読み込めません ({error or 'ファイルがありません'})"})
        return result
    result = parse_session(raw, str(path))
    result.state = state
    if result.session_id is not None and (result.session_id != path.stem or result.origin_id != path.parent.name):
        result.problems.append({"kind": "misplaced", "detail": "ファイル名・置き場所が、イベントのセッション・記憶ストアと違います"})
    return result


def recover_session(events_dir, origin_id, session_id, read, *, recovered_by=None, member_id=None):
    """終了の記録が無いセッション（異常終了）を閉じる。原始記録は書き換えず、session.recovered を追記するだけ。

    末尾の読めない部分（書き込み途中の断片。前回の復旧が途中で止まったときの書きかけを含む）があれば、切り取らずに残し、
    その位置とハッシュをすべて宣言する。この追記が途中で止まっても、次の起動で、同じ手順をやり直せる（書きかけは、
    次の復旧で断片として宣言される）。不整合のあるファイルは閉じない（EventError。人が確かめる）。追記したイベントを返す。
    終了の印の ID は、通し番号だけでは決めない（event_id_for。失われたイベントの ID を再利用しない）。
    """
    if read.problems:
        raise EventError(f"セッション {session_id} のイベントに不整合があるため、自動では閉じません")
    if read.closed_by:
        return None
    first = read.events[0] if read.events else {}
    event = build_event(
        origin_id=origin_id, session_id=session_id, seq=read.last_seq + 1, prev_sha256=read.last_sha256,
        klass=CLASS_SOURCE, kind=KIND_SESSION_RECOVERED, actor={"role": "system"},
        member_id=first.get("member_id", member_id), scope=first.get("scope"), project=first.get("project"),
        source=first.get("source", "cli"),
        body={"reason": "終了の記録が無いまま終わったセッションを、次の起動で閉じました",
              "fragments": list(read.tails), "recovered_by_session": recovered_by,
              "count": read.last_seq + 1},
    )
    # append_text は、末尾が改行でなければ改行を足してから書く（断片とイベントが同じ行につながらない）
    _append(session_path(events_dir, origin_id, session_id), json.dumps(event, ensure_ascii=False) + "\n")
    return event


# --- 従来のファイルへの写し ---

MIRRORS = ("conversation", "confirmations", "reverts", "decisions", "pending")


def mirror_name(event):
    """そのイベントを写す従来のファイルの名前（写さないイベントは None）。"""
    kind = event.get("kind") or ""
    if kind == KIND_UTTERANCE:
        return "conversation"
    if kind.startswith(KIND_CONFIRMATION + "."):
        return "confirmations"
    if kind.startswith(KIND_REVERT + "."):
        return "reverts"
    if kind == KIND_DECISION:
        return "decisions"
    if kind == KIND_PENDING_DISMISS:
        return "pending"
    return None


# --- 記憶層の完全性の基準 ---
#
# セッションの開始（session.start）と終了（session.end）の記録に、各記憶層のファイルの、その時点の状態・大きさ・ハッシュを残す
# （body.layers）。次の起動時に、いまのファイルを、最も新しい基準と照らす。イベントを使い始める前の行（イベントの ID を
# 持たない行）や、イベントに写しを持たない層（従来の記憶・長期状態・変更履歴・作業記憶）の欠落・巻き戻しを、連番に頼らずに
# 見つけるため。基準は、ファイルの置き場所ではなく、層の名前で対応づける（内容で確かめるので、移行・復元・複製で変わらない）。
#
# 追記だけの層（LAYER_LOGS）：基準の時点の内容（完全な行まで）が、いまのファイルの先頭にそのまま残っていること。
# 書き換える層（LAYER_VALUES）：基準が正常な終了の時点のものなら、いまの内容と同じであること。基準の後にセッションが
#   動いていた（異常終了した）ときは、内容の照合はできない（存在と読み取りだけを確かめる）。
# **基準が記録される前の欠落は、確かめられない。** ハッシュは検出の手段で、悪意のある改変は防がない。

LAYER_LOGS = ("conversation", "memories", "working_memory_history", "memory_history", "confirmations", "reverts", "decisions")
LAYER_VALUES = ("working_memory", "memory_state", "pending")
LAYER_LABELS = {"conversation": "会話原文", "memories": "従来の記憶", "working_memory": "作業記憶",
                "working_memory_history": "作業記憶の変更履歴", "memory_state": "長期状態の現在値",
                "memory_history": "長期状態の変更履歴", "pending": "長期保留", "confirmations": "確認ログ",
                "reverts": "取り消しログ", "decisions": "判断の記憶"}

CHECK_OK = "ok"
CHECK_NO_ANCHOR = "no_anchor"  # 基準がまだ記録されていない（これより前の欠落は確かめられない）
CHECK_UNREADABLE = "unreadable"  # 存在するが読み取れない
CHECK_LOST = "lost"  # 基準の時点より短い・無い・空（記録の欠落）
CHECK_CHANGED = "changed"  # 基準の時点の内容が、先頭に残っていない（途中の欠落・書き換え・並べ替え）
# 正常な終了の後に、イベントに記録の無い追記・変更がある（旧版の使用か、外部からの変更。区別できないので、安全側に倒して、
# 欠落・書き換えと同じく問題として扱う：その層と、その層に依存する確定を止め、検証済みの記憶として扱わない）
CHECK_UNRECORDED = "unrecorded"
CHECK_UNVERIFIED = "unverified"  # 内容を照合する基準が無い（異常終了の後の、書き換える層）
CHECK_PROBLEMS = (CHECK_UNREADABLE, CHECK_LOST, CHECK_CHANGED, CHECK_UNRECORDED)
# 行にイベントの ID（event_id）を持つ追記だけの層（一次記憶のイベントの写し）。イベントを使う記憶ストアでは、対話の CLI が書く行は
# すべてイベントの ID を持つ。基準より後ろにある ID の無い行は、セッションの終わり方（正常・異常終了）によらず、記録の無い追記
EVENT_ID_LAYERS = ("conversation", "confirmations", "reverts", "decisions")


def idless_rows(chunk):
    """追記だけの層の一部分（完全な行）のうち、イベントの ID（文字列の event_id）を持たない行の数。

    数えるのは、JSON のオブジェクトとして読める行だけ（読めない行は、写しの読み取り（破損）と、書き込み途中の断片の扱いで見る）。
    """
    count = 0
    for number, line in enumerate(chunk.split(b"\n")):
        line = line.rstrip(b"\r")
        if not line.strip():
            continue
        try:
            row = json.loads(line.decode("utf-8-sig" if number == 0 else "utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(row, dict) and not isinstance(row.get("event_id"), str):
            count += 1
    return count


def session_order(ledger, sessions):
    """セッションの順（session_writer のリストを作る順）。台帳に開始を書いた順（追記だけなので、起動の順）が先。

    台帳に無いセッション（台帳の欠落・行の欠落）は、その後ろに、最初のイベント（session.start）の記録時刻の順で並べる
    （時刻を読めないものは、さらに後ろに、セッション ID の順）。セッション ID は秒の単位で、同じ秒に始まったセッションの順は
    ID からは分からない。ID の順で並べると、基準を記録したセッションより前のセッションが後ろに来て、「基準の後に、その層を
    書きえたセッションがある」と誤って判定され、照合が緩む（照合する基準が無い状態になる）。
    """
    def started(session_id):
        read = sessions[session_id]
        first = read.events[0] if read.events else None
        moment = parse_time(first.get("recorded_at")) if isinstance(first, dict) else None
        return (moment is None, moment.timestamp() if moment else 0.0, session_id)
    return list(dict.fromkeys([*ledger, *sorted((s for s in sessions if s not in ledger), key=started)]))


def session_writer(session_id, read, entry=None):
    """そのセッションが書きえた記憶層（完全性の基準の照合で、「基準の後に、その層を書いたセッションがあるか」を決めるため）。

    返す dict: session_id、layers（開始の記録 session.start にある層の名前の集合。開始の記録を読めなければ None＝どの層も
    書きえた）。セッションは、開始の記録に残した層（自分のプロジェクトの作業記憶と、共通の層）だけを書く。
    ファイルが無く、台帳で「最初のイベントを書く前に止まった」と閉じたセッション（count 0）は、何も書いていない（None を返す）。
    """
    if read is None:
        close = (entry or {}).get("close")
        if close and close.get("count") == 0:
            return None
        return {"session_id": session_id, "layers": None}
    first = read.events[0] if read.events else None
    layers = None
    if (first is not None and form_of(first) == FORM_FULL and first.get("kind") == KIND_SESSION_START
            and first.get("seq") == 1 and isinstance(first.get("body"), dict) and isinstance(first["body"].get("layers"), dict)):
        layers = frozenset(first["body"]["layers"])
    return {"session_id": session_id, "layers": layers}


def layer_quiet(name, anchor, writers):
    """基準が正常な終了のもので、その後に、この層を書きえたセッションが無いか（あれば、基準の後の変更を、そのセッションの
    書き込みと外部からの変更とに区別できない）。

    記憶ストア全体の最後のセッションではなく、層ごとに決める：別のプロジェクトのセッション・プロジェクト未指定のセッションは、
    このプロジェクトの作業記憶を書かない（開始の記録に、その層が無い）。writers が None なら、後のセッションは無いものとする。
    """
    if anchor["at"] != "end":
        return False
    if writers is None:
        return True
    order = [w["session_id"] for w in writers]
    if anchor["session_id"] not in order:
        return False
    return not any(w["layers"] is None or name in w["layers"] for w in writers[order.index(anchor["session_id"]) + 1:])


def layer_kind(name):
    """層の名前（working_memory:<プロジェクト> のように、後ろに区別が付くことがある）から、層の種類の名前を返す。"""
    return name.split(":", 1)[0]


def layer_label(name):
    kind = layer_kind(name)
    return LAYER_LABELS.get(kind, kind) + (f"（{name.split(':', 1)[1]}）" if ":" in name else "")


def _complete_size(raw):
    """追記だけのファイルの、完全な行まで（最後の改行まで）の大きさ。"""
    return raw.rfind(b"\n") + 1


def layer_bytes(raw):
    """基準と照らすときの内容。改行の違い（CRLF / LF）だけでは、変わったことにしない（大きさも、そろえた後の値）。"""
    return raw.replace(b"\r\n", b"\n")


def layer_snapshot(paths):
    """各層のファイルの、いまの状態・大きさ・ハッシュ（{層: {"state", "size", "sha256"}}）。追記だけの層は、完全な行まで。"""
    snapshot = {}
    for name, path in paths.items():
        if not path:
            continue
        state, raw, _ = read_raw(path)
        if state == STATE_UNREADABLE:
            snapshot[name] = {"state": state, "size": None, "sha256": None}
            continue
        raw = layer_bytes(raw)
        if layer_kind(name) in LAYER_LOGS:
            raw = raw[:_complete_size(raw)]
        snapshot[name] = {"state": state, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    return snapshot


def layer_anchors(events):
    """イベント（セッションの順）から、層ごとの基準を古い順に返す（{層: [基準]}）。

    基準は {"state", "size", "sha256", "at"（start / end / repair / repair_done）, "session_id", "tentative", "held", "problem"}。
    問題のある状態で記録された項目（held）は、**基準にしない**。ただし、一覧には残す：最後の項目が held である間は、
    その層の問題は直っていない（check_layer が、起動や終了を繰り返しても、問題のある状態を正常として扱わない）。
    写しの修復の開始の記録（repair）は、修復後の内容を仮の基準にする
    （置き換えの後・結果の記録の前に止まった場合のため。いまの内容と合わなければ、1つ前の基準を使う）。
    """
    anchors = {}
    for event in events:
        if form_of(event) != FORM_FULL or not isinstance(event["body"], dict):
            continue
        kind, body = event["kind"], event["body"]
        if kind in (KIND_SESSION_START, KIND_SESSION_END):
            for name, snap in (body.get("layers") or {}).items():
                if not isinstance(snap, dict):
                    continue
                at = "start" if kind == KIND_SESSION_START else "end"
                if snap.get("held"):
                    anchors.setdefault(name, []).append({
                        "state": snap.get("state"), "size": snap.get("size") if isinstance(snap.get("size"), int) else None,
                        "sha256": snap.get("sha256"), "at": at, "session_id": event["session_id"], "tentative": False,
                        "held": True, "problem": snap.get("problem")})
                elif snap.get("state") in (STATE_PRESENT, STATE_EMPTY, STATE_ABSENT) and isinstance(snap.get("size"), int):
                    anchors.setdefault(name, []).append({
                        "state": snap["state"], "size": snap["size"], "sha256": snap.get("sha256"),
                        "at": at, "session_id": event["session_id"], "tentative": False})
        elif kind == KIND_REPAIR_MIRROR and body.get("version") == 2 and isinstance(body.get("after_size"), int):
            anchors.setdefault(body.get("mirror"), []).append({
                "state": STATE_PRESENT, "size": body["after_size"], "sha256": body.get("after_sha256"), "at": "repair",
                "session_id": event["session_id"], "tentative": True, **_repair_held(body)})
        elif kind == KIND_REPAIR_DONE and body.get("outcome") == "applied" and isinstance(body.get("after_size"), int):
            anchors.setdefault(body.get("mirror"), []).append({
                "state": STATE_PRESENT, "size": body["after_size"], "sha256": body.get("after_sha256"),
                "at": "repair_done", "session_id": event["session_id"], "tentative": False, **_repair_held(body)})
    return anchors


def _repair_held(body):
    """修復後の内容に、通常の照合で問題が残る（after_problem）修復は、修復後の内容を基準にしない（問題のある状態として残す）。"""
    problem = body.get("after_problem")
    return {"held": True, "problem": problem} if problem in CHECK_PROBLEMS else {}


def _matches(kind, anchor, state, raw):
    if kind in LAYER_LOGS:
        if anchor["size"] == 0:
            return True
        return len(raw) >= anchor["size"] and hashlib.sha256(raw[:anchor["size"]]).hexdigest() == anchor["sha256"]
    if anchor["state"] == STATE_ABSENT:
        return state == STATE_ABSENT
    return state != STATE_ABSENT and hashlib.sha256(raw).hexdigest() == anchor["sha256"]


def good_anchors(anchors):
    """問題のある状態で記録された項目（held）を除いた基準。"""
    return [a for a in anchors or [] if not a.get("held")]


def check_layer(name, anchors, path=None, content=None, writers=None, quiet=None):
    """1つの層のいまのファイル（か、content のバイト列）を、基準と照らす（何も書かない）。

    最後の項目が、問題のある状態で記録されたもの（held）のとき：最後に確かめた基準と同じ内容に戻っていれば（バックアップからの
    復元。変更・削除・空・末尾の欠落のどれからでも）、正常。いまの内容が、その問題のある状態のまま（追記だけの層は、その内容が
    先頭に残っている）なら、同じ問題のまま。どちらでもなければ、書き換え。**起動や終了を繰り返しても、問題のある状態は、
    正常にならない**。

    通常の照合（quiet が None）では、次の2つを、記録の無い追記・変更（CHECK_UNRECORDED）として見分ける：
    - 基準が正常な終了のもので、その後に、この層を書きえたセッションが無い（layer_quiet。writers は、セッションの順の
      session_writer のリスト）のに、基準と違う・基準より後ろに行がある
    - イベントの ID を持つ層（EVENT_ID_LAYERS）で、基準より後ろに、イベントの ID の無い行がある（終わり方によらない）
    quiet が False なら、どちらも見分けない（修復の途中の結果を確かめるときなど、基準の時点の内容が残っているかだけを見る）。

    返す dict: status（CHECK_*）、detail、anchor（照らした基準）、state（いまのファイルの状態）、extra_lines
    （追記だけの層で、基準より後ろにある完全な行の数）、idless_lines（そのうち、イベントの ID の無い行の数）。
    """
    kind = layer_kind(name)
    if content is None:
        state, raw, error = read_raw(path)
    else:
        state, raw, error = (STATE_PRESENT if content else STATE_EMPTY), content, None
    raw = layer_bytes(raw)
    result = {"name": name, "status": CHECK_OK, "detail": "", "anchor": None, "state": state, "extra_lines": 0,
              "idless_lines": 0}
    strict = quiet is None  # 通常の照合（記録の無い追記・変更を見分ける）
    if state == STATE_UNREADABLE:
        result.update(status=CHECK_UNREADABLE, detail=f"読み込めません（{error}）")
        return result
    usable = list(anchors or [])
    while usable and usable[-1]["tentative"] and not _matches(kind, usable[-1], state, raw):
        usable.pop()  # 修復の開始だけが記録され、置き換えは行われなかった
    held = usable[-1] if usable and usable[-1].get("held") else None
    usable = good_anchors(usable)
    while usable and usable[-1]["tentative"] and not _matches(kind, usable[-1], state, raw):
        usable.pop()
    if held is not None:
        good = usable[-1] if usable else None
        result["anchor"] = good
        problem = held.get("problem") if held.get("problem") in CHECK_PROBLEMS else CHECK_CHANGED
        # 先に、最後に確かめた基準と同じ内容に戻っているかを見る（追記だけの層では、削除・空・末尾の欠落の状態（短い内容）は、
        # 戻した内容の先頭に残るので、「問題のある状態のまま」とも合ってしまう。戻した内容を、問題のある状態として扱わない）
        restored = good is not None and _matches(kind, good, state, raw) and (
            kind not in LAYER_LOGS or _complete_size(raw) == good["size"])
        if restored:
            return result  # 最後に確かめた基準と同じ内容に戻っている
        if held["size"] is not None and _matches(kind, held, state, raw) and (
                kind in LAYER_LOGS or held["state"] != STATE_ABSENT or state == STATE_ABSENT):
            result.update(status=problem, detail=(
                "以前の起動で見つかった問題が、直っていません（"
                + {CHECK_UNRECORDED: "正常な終了の後か、基準より後ろの、一次記憶のイベントに記録の無い追記・変更",
                   CHECK_LOST: "記録の欠落", CHECK_UNREADABLE: "読み取りの失敗"}.get(problem, "書き換え")
                + "。その時点の内容が、そのまま残っています）"))
            return result
        if good is None and held["size"] is None:
            result["status"] = CHECK_NO_ANCHOR
            return result
        result.update(status=CHECK_CHANGED, detail="以前の起動で問題が見つかった後、最後に確かめた基準とも、問題が見つかった時点とも違う内容になっています")
        return result
    if not usable:
        result["status"] = CHECK_NO_ANCHOR
        return result
    anchor = usable[-1]
    result["anchor"] = anchor
    # 正常に終了した後、この層を書きえたセッションが無い（開始の記録を読めないセッションが後ろにあれば、そうは言えない）
    if quiet is None:
        quiet = layer_quiet(name, anchor, writers)
    if kind in LAYER_LOGS:
        if not _matches(kind, anchor, state, raw):
            if len(raw) < anchor["size"]:
                what = {STATE_ABSENT: "ファイルがありません", STATE_EMPTY: "ファイルが空です"}.get(
                    state, f"{len(raw)} バイトしかありません")
                result.update(status=CHECK_LOST, detail=f"記録した時点では {anchor['size']} バイトありましたが、{what}（記録の欠落）")
            else:
                result.update(status=CHECK_CHANGED,
                              detail="記録した時点の内容が、ファイルの先頭にそのまま残っていません（途中の欠落・書き換え・並べ替え）")
            return result
        extra = raw[anchor["size"]:_complete_size(raw)] if _complete_size(raw) > anchor["size"] else b""
        result["extra_lines"] = sum(1 for line in extra.split(b"\n") if line.strip())
        if kind in EVENT_ID_LAYERS:
            result["idless_lines"] = idless_rows(extra)
        if quiet and result["extra_lines"]:
            result.update(status=CHECK_UNRECORDED,
                          detail=f"正常な終了の後に、一次記憶のイベントに記録の無い追記が {result['extra_lines']} 行あります")
        elif strict and result["idless_lines"]:
            # 対話の CLI の書き込みは、すべてイベントの ID を持つ。異常終了の後でも、そのセッションの書き込みではない
            result.update(status=CHECK_UNRECORDED,
                          detail=f"完全性の基準より後ろに、一次記憶のイベントの ID を持たない行が {result['idless_lines']} 行あります"
                                 "（セッションの終わり方によらず、対話の CLI の書き込みではありません）")
        return result
    if anchor["state"] != STATE_ABSENT and state in (STATE_ABSENT, STATE_EMPTY) and anchor["size"]:
        result.update(status=CHECK_LOST,
                      detail=f"記録した時点ではありましたが、{'ファイルがありません' if state == STATE_ABSENT else 'ファイルが空です'}")
    elif not _matches(kind, anchor, state, raw):
        if quiet:
            result.update(status=CHECK_UNRECORDED, detail="正常な終了の後に、一次記憶のイベントに記録の無い変更があります")
        else:
            result.update(status=CHECK_UNVERIFIED,
                          detail="終了を確かめられないセッション（異常終了か、一次記憶のイベントに不整合のあるセッション）の後のため、"
                                 "内容を照合する基準がありません（存在と読み取りだけを確かめました）")
    return result


# --- 記憶ストア全体の読み取りと点検 ---


@dataclass
class Scan:
    origin_id: str = None
    sessions: dict = field(default_factory=dict)  # session_id → SessionRead
    ledger: dict = field(default_factory=dict)
    problems: list = field(default_factory=list)  # {"kind", "session_id", "detail"}
    # 利用者が承知した（ack）不整合。problems にも入ったままで、点検でも起動時でも、不整合として扱う（承知は、直ったことではない）
    acknowledged: list = field(default_factory=list)
    unclosed: list = field(default_factory=list)  # 終了の記録が無いセッション（復旧の対象）
    ledger_torn: list = field(default_factory=list)  # 台帳の、宣言されていない書きかけの行（recover_ledger の対象）
    # 不整合は見つからないが、正常だとは確かめられない点（{"kind", "session_id", "detail"}）。正常として報告しない
    notices: list = field(default_factory=list)

    def events(self):
        for read in self.sessions.values():
            yield from read.events

    def index(self):
        return {e["event_id"]: e for e in self.events() if form_of(e) != FORM_STUB}


def scan_origin(events_dir, origin_id):
    """1つの記憶ストア（origin）のすべてのセッションを読み、台帳と照らす。何も書かない。"""
    result = Scan(origin_id=origin_id)
    directory = session_dir(events_dir, origin_id)
    ledger = read_ledger_full(events_dir, origin_id)
    result.ledger = ledger.sessions
    result.ledger_torn = ledger.torn
    result.problems += [{"kind": "ledger", "session_id": None, "detail": p} for p in ledger.problems]
    if ledger.torn:
        result.notices.append({"kind": "ledger_torn", "session_id": None,
                               "detail": f"台帳に、書きかけの行が {len(ledger.torn)} 件あります（次の起動で、確かめたうえで宣言します）"})
    if ledger.declared:
        result.notices.append({"kind": "ledger_fragment", "session_id": None,
                               "detail": f"台帳に、書きかけとして宣言した行が {len(ledger.declared)} 件あります"
                                         "（完全だった行の末尾が失われた場合と、区別できません）"})
    try:
        paths = sorted(directory.glob("*.jsonl")) if directory.is_dir() else []
    except OSError as e:
        paths = []
        result.problems.append({"kind": "unreadable", "session_id": None,
                                "detail": f"セッションの記録のフォルダを読み込めません: {directory} ({e})"})
    for path in paths:
        if path.name == LEDGER_FILE:
            continue
        read = read_session(path)
        result.sessions[path.stem] = read
        result.problems.extend({"session_id": path.stem, **p} for p in read.problems)
        if read.fragments:
            result.notices.append({
                "kind": "fragment", "session_id": path.stem,
                "detail": f"書き込み途中の断片として読み飛ばしている行が {len(read.fragments)} 件あります"
                          "（完全だった行の末尾が失われた場合と、区別できません）"})
        if read.tails and not read.problems:
            result.notices.append({
                "kind": "unclosed_tail", "session_id": path.stem,
                "detail": f"終了の記録が無いセッションの末尾に、読めない部分が {len(read.tails)} 件あります"
                          "（書き込み途中の断片の形。次の起動で、読み飛ばす部分として宣言されます。"
                          "完全だった行の末尾が失われた場合と、区別できません）"})
        if read.state == STATE_EMPTY:
            result.notices.append({"kind": "empty_session", "session_id": path.stem,
                                   "detail": "セッションのファイルが空です（最初のイベントを書く前に止まった場合と、内容が失われた場合を区別できません）"})
    for session_id, entry in result.ledger.items():
        read = result.sessions.get(session_id)
        close = entry["close"]
        if read is None:
            if entry["start"] is None and not close:
                continue  # 承知の記録だけの行（開始の記録が無い）。ファイルも無ければ、点検する対象が無い
            if close and close.get("count") == 0:
                continue  # 最初のイベントを書く前に止まったセッションとして、次の起動で閉じたもの
            # 開始だけ書いて最初のイベントの前に止まったのか、ファイルが失われたのかは、区別できない
            kind = "missing_session" if close and close.get("count") else "missing_or_empty_session"
            result.problems.append({"kind": kind, "session_id": session_id,
                                    "detail": "台帳にあるセッションのファイルがありません"})
            continue
        if close and close.get("count") is not None and (
            read.last_seq != close["count"] or read.last_sha256 != close.get("last_sha256")
        ):
            result.problems.append({
                "kind": "truncated_or_changed", "session_id": session_id,
                "detail": f"台帳の終了の記録（{close['count']} 件）と、ファイルの末尾（{read.last_seq} 件）が合いません"
                          "（末尾の切り詰め・追記の可能性）"})
    for session_id, read in result.sessions.items():
        entry = result.ledger.get(session_id)
        # 台帳にあるとは、開始の記録があること。承知の記録（ack）だけの行は、台帳にあることにしない
        # （承知の記録を書いたことで、「台帳に無い」という不整合が消えないようにする）
        listed = entry is not None and entry["start"] is not None
        if not listed:
            result.problems.append({"kind": "unlisted_session", "session_id": session_id,
                                    "detail": "台帳に無いセッションのファイルがあります"})
        if not read.closed_by or (listed and not entry["close"]):
            result.unclosed.append(session_id)
    for session_id, entry in result.ledger.items():
        if session_id not in result.sessions and entry["start"] is not None and not entry["close"]:
            result.unclosed.append(session_id)
    # 承知の記録（ack）は、承知したときの状態と同じ不整合にだけ付ける。状態が変われば、承知していない不整合に戻る
    for session_id, entry in result.ledger.items():
        ack = entry["ack"]
        if ack and ack.get("state") and ack["state"] == session_state(result, session_id):
            for problem in result.problems:
                if problem.get("session_id") == session_id:
                    problem["acknowledged"] = True
                    result.acknowledged.append(problem)
    return result


def session_state(scan, session_id):
    """そのセッションの、いまの不整合の状態の指紋（不整合の内容と、ファイルの末尾）。不整合が無ければ None。

    承知の記録（ack）を、承知したときの状態に結び付けるために使う（その後に記録がさらに変わったら、承知していない扱いに戻す）。
    """
    problems = sorted(
        canonical({k: v for k, v in p.items() if k not in ("session_id", "acknowledged")})
        for p in scan.problems if p.get("session_id") == session_id
    )
    if not problems:
        return None
    read = scan.sessions.get(session_id)
    return sha256_text(canonical([problems, read.last_seq if read else None, read.last_sha256 if read else None]))[:32]


def unprocessed(events):
    """抽出の完了の記録が無い発言を返す（検出だけ。再処理はしない）。完了の記録が無いことは、未処理を意味するとは限らない
    （段階の記録だけが失われた、反映済みの発言を含むことがある。docs/mvp-22.md の 4.6）。

    対象は、抽出の対象として記録された発言（body.extract が真）と、段階の記録に現れた発言。
    そのセッションで行う段階（session.start の stages）のうち、done の記録が無い段階があるものを返す。
    """
    stages_of = {}
    targets = {}
    done = {}
    seen = {}
    for event in events:
        if form_of(event) != FORM_FULL:
            continue
        kind, body = event["kind"], event["body"]
        if kind == KIND_SESSION_START:
            stages_of[event["session_id"]] = list(body.get("stages") or [])
        elif kind == KIND_UTTERANCE and body.get("extract"):
            targets[event["event_id"]] = event
        elif kind == KIND_STAGE and isinstance(body.get("target"), str):
            seen.setdefault(body["target"], event["session_id"])
            done.setdefault(body["target"], {}).setdefault(body.get("stage"), []).append(body.get("outcome"))
    rows = []
    for event_id in dict.fromkeys([*targets, *seen]):
        event = targets.get(event_id)
        session_id = event["session_id"] if event else seen[event_id]
        results = done.get(event_id, {})
        missing = [s for s in stages_of.get(session_id, []) if OUTCOME_DONE not in results.get(s, [])]
        if missing:
            rows.append({
                "event_id": event_id,
                "session_id": session_id,
                "utterance_id": ((event or {}).get("body", {}).get("line") or {}).get("id"),
                "project": (event or {}).get("project"),
                "uttered_at": (event or {}).get("uttered_at"),
                "missing": missing,
                "failed": [s for s in missing if OUTCOME_FAILED in results.get(s, [])],
            })
    return rows


def verify(events_dir):
    """イベントの保存先を点検する（読み取りだけ）。

    errors は不整合。notices は、不整合は見つからないが、正常だとは確かめられない点（書き込み途中の断片として読み飛ばしている行など）。
    従来のファイル（写し・ほかの記憶層）との照合は、ここでは行わない（保存先を知らない。対話の起動時と acm-audit が行う）。
    """
    store = load_store(events_dir)
    orphans = [{"kind": "unknown_origin", "origin_id": name, "session_id": None,
                "detail": "store.json に無い記憶ストアの記録のフォルダがあります（別の記憶ストアの記録の混入か、store.json の欠落・巻き戻し）"}
               for name in unknown_origins(events_dir, store)]
    if store is None:
        return {"store": None, "origins": [], "notices": [],
                "errors": [{"kind": "no_store", "detail": "store.json がありません"}, *orphans]}
    origins = store_origins(store)
    report = {"store": {"origin_id": store["origin_id"], "legacy_origin_id": store["legacy_origin_id"],
                        "features": store["features"]}, "origins": [], "errors": orphans, "notices": []}
    if store.get("restored"):
        report["notices"].append({"kind": "restored_store", "session_id": None,
                                  "detail": "記憶ストアの識別（store.json）は、作り直したものです（origin restore）"})
    for origin_id in origins:
        scan = scan_origin(events_dir, origin_id)
        events = list(scan.events())
        report["origins"].append({
            "origin_id": origin_id, "sessions": len(scan.sessions), "events": len(events),
            "unclosed": scan.unclosed, "unprocessed": len(unprocessed(events)),
        })
        report["errors"] += [{"origin_id": origin_id, **p} for p in scan.problems]
        report["notices"] += [{"origin_id": origin_id, **n} for n in scan.notices]
        report["notices"] += open_repairs(events)
    return report


def open_repairs(events):
    """開始の記録（repair.mirror）があって、結果の記録（repair.mirror.done）が無い写しの修復を、確かめられない点として返す。"""
    done = {e["body"].get("repair") for e in events
            if form_of(e) == FORM_FULL and e["kind"] == KIND_REPAIR_DONE and isinstance(e["body"], dict)}
    return [{"kind": "repair_unfinished", "session_id": e["session_id"],
             "detail": f"写しの修復（{e['body'].get('mirror')}）の開始の記録に、結果の記録がありません"
                       "（修復の途中で止まった可能性。対話の CLI の repair-mirrors で、結果を確かめて記録します）"}
            for e in events
            if form_of(e) == FORM_FULL and e["kind"] == KIND_REPAIR_MIRROR and isinstance(e["body"], dict)
            and e["body"].get("version") == 2 and e["event_id"] not in done]


# --- CLI ---


def main(argv=None, out=None):
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="acm-events", description="一次記憶のイベントの点検（MVP22）。AI を呼ばない")
    parser.add_argument("--dir", default=os.environ.get("ACM_EVENTS_DIR"),
                        help="イベントのディレクトリ（環境変数 ACM_EVENTS_DIR でも指定できる）")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("verify", "鎖・台帳・形式を点検する（読み取りだけ）"), ("status", "抽出の完了の記録が無い発言を示す（読み取りだけ）")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--json", action="store_true")
    origin = commands.add_parser("origin", help="記憶ストアの識別（origin_id）")
    origin_commands = origin.add_subparsers(dest="origin_command", required=True)
    origin_commands.add_parser("show")
    rotate = origin_commands.add_parser("rotate", help="origin_id を付け替える（複製したストアを別のストアとして使うとき）")
    rotate.add_argument("--reason", required=True)
    restore = origin_commands.add_parser(
        "restore", help="store.json が失われた記憶ストアの識別を、残っているセッションの記録から作り直す（失われた記録は戻らない）。"
                        "--origin を付けなければ、候補を表示するだけで、何も書かない")
    restore.add_argument("--reason")
    restore.add_argument("--origin", action="append", default=[],
                         help="この記憶ストアのものとして復元する記録のフォルダ（origin_id）。複数あれば、すべて指定する")
    lost = commands.add_parser(
        "ack", help="セッションの不整合を、利用者が認識したことを台帳に記録する（記録は直さない。確定の停止も解除しない）")
    lost.add_argument("session_id")
    lost.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    if not args.dir:
        parser.error("--dir（または環境変数 ACM_EVENTS_DIR）でイベントのディレクトリを指定してください")
    try:
        if args.command == "verify":
            report = verify(args.dir)
            if args.json:
                out.write(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
            else:
                for o in report["origins"]:
                    out.write(f"{o['origin_id']}: セッション {o['sessions']}・イベント {o['events']}・"
                              f"終了の記録なし {len(o['unclosed'])}・抽出の完了の記録が無い発言 {o['unprocessed']}\n")
                out.write(f"不整合: {len(report['errors'])} 件\n")
                for e in report["errors"][:50]:
                    mark = "（承知の記録あり。直ってはいません）" if e.get("acknowledged") else ""
                    out.write(f"- {e['kind']}: {e.get('session_id') or e.get('origin_id') or ''} {e.get('detail', '')}{mark}\n")
                if report["notices"]:
                    out.write(f"確かめられない点: {len(report['notices'])} 件（不整合は見つかっていませんが、正常だとは確かめられません）\n")
                    for n in report["notices"][:50]:
                        out.write(f"- {n['kind']}: {n.get('session_id') or n.get('origin_id') or ''} {n.get('detail', '')}\n")
                out.write("（従来のファイルとの照合は、対話の起動時と acm-audit が行います。この点検は、イベントのディレクトリだけを見ます）\n")
            # 0: 不整合なし・確かめられない点なし / 1: 不整合あり / 2: 不整合は見つからないが、確かめられない点がある
            return 1 if report["errors"] else (2 if report["notices"] else 0)
        if args.command == "status":
            store = load_store(args.dir)
            if store is None:
                raise EventError("store.json がありません（記録が無いとは限りません。acm-events verify で確かめてください）")
            rows = []
            for origin_id in store_origins(store):
                rows += unprocessed(list(scan_origin(args.dir, origin_id).events()))
            if args.json:
                out.write(json.dumps({"unprocessed": rows}, ensure_ascii=False, indent=1) + "\n")
            else:
                out.write(f"抽出の完了の記録が無い発言 {len(rows)} 件\n")
                for row in rows[:50]:
                    out.write(f"- {row['utterance_id'] or row['event_id']} 未完了: {', '.join(row['missing'])}\n")
            return 0
        if args.command == "origin":
            from .locking import LockBusy, WriterLock

            if args.origin_command == "show":
                store = load_store(args.dir)
                if store is None:
                    raise EventError("store.json がありません（記録が無いとは限りません。acm-events verify で確かめてください）")
                out.write(json.dumps(store, ensure_ascii=False, indent=1) + "\n")
                return 0
            if args.origin_command == "restore" and not args.origin:
                if (Path(args.dir) / STORE_FILE).exists():
                    raise EventError("記憶ストアの識別は既にあります（読めないときは、作り直さず、内容を確かめてください）")
                rows = restore_candidates(args.dir)
                out.write(f"記録のフォルダ {len(rows)} 個（何も書いていません）:\n")
                for row in rows:
                    out.write(
                        f"- {row['origin_id']}: セッション {row['sessions']}・イベント {row['events']}・"
                        f"記録の期間 {row['first_at'] or '不明'} 〜 {row['last_at'] or '不明'}・不整合 {row['problems']} 件・"
                        f"legacy_origin_id {', '.join(row['legacy_origin_ids']) or '読み取れない'}・"
                        f"origin の並び {' / '.join('→'.join(c) for c in row['chains']) or '記録なし'}\n")
                out.write("この記憶ストアのものだと確かめたフォルダを、--origin <origin_id>（複数あれば、すべて）と --reason <理由> を"
                          "付けて指定してください。見つかったフォルダを、自動では取り込みません\n")
                return 1
            if args.origin_command == "restore" and not args.reason:
                raise EventError("--reason <理由> を指定してください")
            try:
                with WriterLock([Path(args.dir) / STORE_FILE]):
                    if args.origin_command == "restore":
                        store = restore_store(args.dir, args.reason, args.origin)
                    else:
                        store = rotate_origin(args.dir, args.reason)
            except LockBusy as e:
                out.write(f"[エラー] 別の書き込みのコマンドが動いています（{e}）\n")
                return 1
            if args.origin_command == "restore":
                found = store["restored"]["found_origins"]
                left = store["restored"]["not_restored"]
                out.write(f"記憶ストアの識別を作り直しました（復元した記録のフォルダ {len(found)} 個。これからのイベントの origin_id: "
                          f"{store['origin_id']}。legacy_origin_id: {store['legacy_origin_id']}）。失われた記録は戻っていません。"
                          "acm-events verify と、対話の起動時の照合で確かめてください\n")
                if left:
                    out.write(f"指定しなかったフォルダ {len(left)} 個は、取り込んでいません（不整合として残ります）: {', '.join(left)}\n")
                return 0
            out.write(f"origin_id を付け替えました: {store['origin_id']}\n")
            return 0
        store = load_store(args.dir)
        if store is None:
            raise EventError("store.json がありません")
        from .locking import LockBusy, WriterLock

        # 承知の記録は、いま不整合のあるセッションにだけ書く（知らない ID・不整合の無いセッションには書かない）。
        # 承知したときの状態（不整合の内容とファイルの末尾の指紋）を一緒に残し、その後に記録が変われば、承知していない扱いに戻す
        owner = state = None
        for origin_id in store_origins(store):
            scan = scan_origin(args.dir, origin_id)
            state = session_state(scan, args.session_id)
            if state:
                owner = origin_id
                break
        if owner is None:
            out.write(f"[エラー] {args.session_id} には、いま点検で見つかる不整合がありません（セッション ID を確かめてください。"
                      "acm-events verify で一覧できます）。記録しませんでした\n")
            return 1
        try:
            with WriterLock([Path(args.dir) / STORE_FILE]):
                append_ledger(args.dir, owner, {"event": "ack", "session_id": args.session_id,
                                                "reason": args.reason, "state": state, "at": now_iso()})
        except LockBusy as e:
            out.write(f"[エラー] 別の書き込みのコマンドが動いています（{e}）\n")
            return 1
        out.write(f"{args.session_id} の不整合を、利用者が認識したこととして台帳に記録しました。"
                  "記録は直っていません。点検では不整合のままで、確定の停止も解除しません"
                  "（写しの欠落は対話の CLI の repair-mirrors で、イベントの欠落はバックアップからの復元で直します）\n")
        return 0
    except EventError as e:
        out.write(f"[エラー] {e}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
