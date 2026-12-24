"""開発AI（Claude Code）との会話ログの取り込み（D1）。会話を、出典をたどれる一次記憶として残す。

    acm-devlog --store <保存先> scan <ログのフォルダ>
    acm-devlog --store <保存先> import <ログのフォルダ> --apply
    acm-devlog --store <保存先> status
    acm-devlog --store <保存先> show <セッション ID>
    acm-devlog --store <保存先> verify

方式（docs/devlog-import.md）:

- **AI を呼ばない**。ID・順序・親子・日時・プロジェクトは、ログの項目と利用者が書いた対応表だけから決める。
  決められないものは推測せず、取り込まずに件数を示す（d009）
- **元のログは読むだけ**。発言（利用者の発言と AI の文）は、受け取ったまま、既存の受付（intake.submit_many）へ渡す。
  受付の仕様は変えない。同じ発言は同じ記録になり、内容が違えば受付済みの記録を変えずに拒否する
- **選別しない**。AI の文は途中のものも含めてすべて入れる。絞り込み（最後の回答だけ、など）は読むときに行う
- 発言の前後のつながり・圧縮の位置・サブエージェント・題名は、受付とは別の「セッションの情報」に、版を足す形で残す
- 目的・判断・事実の抽出、記憶ストアへの書き込みは、ここではしない

保存の形:

    <store>/projects.json                             対応表（作業ディレクトリ → プロジェクト名。利用者が書く）
    <store>/intake/                                   受付（intake.py の形式）
    <store>/sessions/<セッション ID>/<内容のハッシュ>.json   セッションの情報。置いた後は書き換えない
    <store>/tmp/                                      書きかけの一時ファイル（異常終了で残ることがある）
    <store>/import.lock                               取り込みを1つに限るロック

ログの形式は公式に保証されていない。知らない種類の行は、黙って捨てずに件数を報告する。
"""

import argparse
import hashlib
import json
import ntpath
import os
import posixpath
import re
import secrets
import stat
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import intake, sources
from .decisions import DecisionError, project_from_env
from .locking import WRITER_LOCK_FILE, FileLock, LockBusy

FORMAT = 1
CONVERTER = 1  # 変換の規則の版。セッションの情報に残す
SOURCE = "claude-code"
KIND_SESSION = "devlog_session"

MAP_FILE = "projects.json"
INTAKE_DIR = "intake"
SESSIONS_DIR = "sessions"
TMP_DIR = "tmp"
LOCK_FILE = "import.lock"
# 保存先にしてはいけない場所の目印。リポジトリ（.git）と、記憶ストアのファイル（対話の CLI の既定の名前、書き込みロック、
# イベントの store.json）
FOREIGN_NAMES = (
    ".git", WRITER_LOCK_FILE, "conversation.jsonl", "memories.jsonl", "working_memory.json", "working_memory_history.jsonl",
    "long_term_memory_state.json", "long_term_memory_history.jsonl", "long_term_memory_pending.json",
    "long_term_memory_confirmations.jsonl", "long_term_memory_reverts.jsonl", "ai_calls.jsonl", "decisions.jsonl",
    "store.json")
MEMORY_FOLDERS = ("data", "events")  # 記憶ストアのファイルを置く、既定のフォルダの名前

# 行の分類。すべての行が、どれか1つに入る
UTTERANCE_KINDS = {
    "user": "利用者の発言",
    "user_unmarked": "利用者の発言（発言元の記録なし）",
    "user_queued": "利用者の発言（作業中に送ったもの）",
    "assistant": "AI の文",
}
OTHER_KINDS = {
    "unmapped": "対応表に無いフォルダの発言",
    "evaluation": "評価の実行（sdk-cli）の発言",
    "api_error": "API エラーの表示",
    "compact_summary": "圧縮後の AI の要約",
    "notification": "自動通知",
    "injection": "システムの注入",
    "command": "コマンドの記録",
    "interruption": "中断の印",
    "tool_result": "ツールの結果",
    "no_text": "文字の無い利用者の行",
    "assistant_other": "AI の思考・ツールの呼び出し",
    "sidechain": "サブエージェント側の行",
    "attachment": "添付",
    "internal": "内部の行",
    "unknown": "知らない種類の行",
}
KIND_LABELS = {**UTTERANCE_KINDS, **OTHER_KINDS}

# 確かめた種類（2026-12-22、版 2.1 系のログ）。これ以外は unknown として報告する
INTERNAL_TYPES = frozenset((
    "ai-title", "api-request", "api-request-blob", "api-request-route", "api-request-shape", "atis-latch", "call-started",
    "cost-state", "data-flow-records", "derived-from", "file-history-delta", "file-history-snapshot", "last-prompt", "mode",
    "queue-operation", "session-owner", "tools-used"))
SYSTEM_SUBTYPES = frozenset(("compact_boundary", "informational"))
ATTACHMENT_TYPES = frozenset((
    "agent_listing_delta", "auto_mode", "compact_file_reference", "credential_org", "critical_system_reminder", "date",
    "deferred_tools_delta", "deferred_tools_record", "edited_text_file", "environment", "file", "hook_success",
    "instructions", "mcp_instructions_delta", "model", "prompt_snapshot", "read_truncation_notice",
    "remote_session_change", "session_context", "silent_turn_reminder", "skill_listing", "task_status", "thinking_drop",
    "total_tokens_reminder"))
HUMAN_ORIGIN = "human"
AUTOMATIC_ORIGINS = frozenset(("task-notification", "peer"))
BLOCK_TYPES = {"user": frozenset(("text", "tool_result", "image", "document")),
               "assistant": frozenset(("text", "thinking", "redacted_thinking", "tool_use"))}
FLAGS = ("isSidechain", "isMeta", "isCompactSummary", "isApiErrorMessage")  # 真偽の値だけを読む
QUESTION_TOOLS = ("AskUserQuestion", "ExitPlanMode")  # 利用者の判断になりうる回答。取り込まず、件数を示す

LINK_START = "start"  # セッションの先頭
LINK_PREVIOUS = "previous"  # 前の発言につながる
LINK_ACROSS = "across_compaction"  # 圧縮をまたいで、前の発言につながる
LINK_MISSING = "missing"  # つながりを確認できない（前の行がログに無い、前の行の ID が書かれていない）

# 取り込みの結果（セッションごと）
IMPORTED = "imported"
UNCHANGED = "unchanged"
OLDER_COPY = "older_copy"  # 取り込み済みのものより短い写し。新しいものは無い
EMPTY = "empty"  # 取り込む発言が無い
REFUSED = "refused"  # 何も書かずに報告
FAILED = "failed"  # 途中で書けなかった。再実行してよい
STATUS_LABELS = {IMPORTED: "取り込んだ", UNCHANGED: "変化なし", OLDER_COPY: "取り込み済みより古い写し", EMPTY: "対象の発言なし",
                 REFUSED: "取り込まなかった", FAILED: "失敗（再実行してください）"}


class DevlogError(Exception):
    """設定や保存先の問題。メッセージはそのままユーザーに表示できる。"""


# --- 対応表（作業ディレクトリ → プロジェクト） ---


def normalize_path(path):
    """比べるための (パス, 区切り)。Windows の形は大文字・小文字と区切りをそろえる。絶対パスでなければ None。"""
    if not isinstance(path, str):
        return None
    if re.match(r"[A-Za-z]:[\\/]|\\\\", path):
        return ntpath.normpath(path).rstrip("\\").casefold(), "\\"
    if path.startswith("/"):
        return posixpath.normpath(path).rstrip("/"), "/"
    return None


class ProjectMap:
    """利用者が書いた対応表。下のフォルダを含む。名前の先頭が同じだけの別フォルダは含まない。"""

    def __init__(self, rows=()):
        self.rows = []
        for path, project in rows:
            root = normalize_path(path)
            if root is None:
                raise DevlogError(f"対応表の path は絶対パスで書いてください: {path!r}")
            try:
                name = project_from_env(project) if isinstance(project, str) else None
            except DecisionError as e:
                raise DevlogError(f"対応表のプロジェクト名が不正です: {e}") from e
            if name is None or name != project:
                raise DevlogError(f"対応表のプロジェクト名が空か、前後に空白があります: {project!r}")
            if any(root == known for known, _ in self.rows):
                raise DevlogError(f"対応表に同じフォルダが2回あります: {path!r}")
            self.rows.append((root, name))
        self.rows.sort(key=lambda row: -len(row[0][0]))  # 深いフォルダの指定を先に見る

    def project_for(self, cwd):
        where = normalize_path(cwd)
        if where is None:
            return None
        for (root, separator), project in self.rows:
            if separator == where[1] and (where[0] == root or where[0].startswith(root + separator)):
                return project
        return None


def load_map(path):
    try:
        data = json.loads(Path(path).read_bytes().decode("utf-8-sig"))
    except FileNotFoundError as e:
        raise DevlogError(f"対応表がありません: {path}") from e
    except (OSError, ValueError) as e:
        raise DevlogError(f"対応表を読めません: {path} ({e})") from e
    rows = data.get("projects") if isinstance(data, dict) and data.get("format") == FORMAT else None
    if not isinstance(rows, list) or not all(isinstance(r, dict) and set(r) == {"path", "project"} for r in rows):
        raise DevlogError(f'対応表の形が不正です: {path}（{{"format": 1, "projects": [{{"path": …, "project": …}}]}}）')
    return ProjectMap((r["path"], r["project"]) for r in rows)


# --- ログの読み取り ---


def _name(value):
    """報告に使う種類の名前。名前の形でない値は、中身（会話の内容かもしれない）を写さず、型だけを示す。"""
    if value is None or (isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:/-]{1,60}", value)):
        return value
    return f"<{type(value).__name__}>"


def _attachment(row):
    attachment = row.get("attachment")
    return attachment if isinstance(attachment, dict) else {}


def _blocks(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def _content(row):
    if row.get("type") == "attachment":
        return _attachment(row).get("prompt")
    message = row.get("message")
    return message.get("content") if isinstance(message, dict) else None


def _texts(content):
    return [b["text"] for b in _blocks(content) if b.get("type") == "text" and isinstance(b.get("text"), str)]


def _content_problem(content):
    """本文を読めない形なら、その説明。推測して取り出さない。"""
    if isinstance(content, str):
        return None
    if not isinstance(content, list):
        return f"本文が、文字列でもブロックの並びでもありません（{type(content).__name__}）"
    for block in content:
        if not isinstance(block, dict):
            return f"本文のブロックの形が違います（{type(block).__name__}）"
        if block.get("type") == "text" and not isinstance(block.get("text"), str):
            return "文字のブロックに text がありません"
    return None


def _origin(holder):
    origin = holder.get("origin")
    return _name(origin.get("kind")) if isinstance(origin, dict) else _name(origin)


def classify(row):
    """1行を (種類, 知らない種類の説明 or None) に分ける。本文の意味は見ない。"""
    kind = _name(row.get("type"))
    for flag in FLAGS:
        if not isinstance(row.get(flag), (bool, type(None))):
            return "unknown", f"{flag}={_name(row[flag])}"
    if row.get("isSidechain"):
        return "sidechain", None
    if kind == "user":
        origin = _origin(row)
        if origin == HUMAN_ORIGIN and (row.get("isCompactSummary") or row.get("isMeta")):  # 利用者の印と食い違う
            return "unknown", "user origin=human（要約・注入の印つき）"
        if row.get("isCompactSummary"):
            return "compact_summary", None
        blocks = _blocks(_content(row))
        texts = [t for t in _texts(_content(row)) if t.strip()]
        if any(b.get("type") == "tool_result" for b in blocks):
            return ("unknown", "user tool_result と文字が同じ行") if texts else ("tool_result", None)
        if row.get("isMeta"):
            return "injection", None
        if not texts:
            return "no_text", None
        head = texts[0].lstrip()
        if origin != HUMAN_ORIGIN:  # 利用者が同じ書き出しの文を貼り付けても、印があれば発言として扱う
            if head.startswith("[Request interrupted"):
                return "interruption", None
            if head.startswith(("<command-", "<local-command")):
                return "command", None
        if origin == HUMAN_ORIGIN:
            return "user", None
        if row.get("origin") is None:  # 項目が無い古い版だけ。項目があるのに読めないものは、知らない種類にする
            return "user_unmarked", None
        return ("notification", None) if origin in AUTOMATIC_ORIGINS else ("unknown", f"user origin={origin}")
    if kind == "assistant":
        return ("assistant" if any(t.strip() for t in _texts(_content(row))) else "assistant_other"), None
    if kind == "attachment":
        attachment = _attachment(row)
        if not attachment:
            return "unknown", f"attachment=<{type(row.get('attachment')).__name__}>"
        name = _name(attachment.get("type"))
        if name == "queued_command":
            origin = _origin(attachment)
            if origin == HUMAN_ORIGIN:
                return ("user_queued" if any(t.strip() for t in _texts(attachment.get("prompt"))) else "no_text"), None
            return ("notification", None) if origin in AUTOMATIC_ORIGINS else ("unknown", f"queued_command origin={origin}")
        return ("attachment", None) if name in ATTACHMENT_TYPES else ("unknown", f"attachment type={name}")
    if kind == "system":
        subtype = _name(row.get("subtype"))
        return ("internal", None) if subtype in SYSTEM_SUBTYPES else ("unknown", f"system subtype={subtype}")
    return ("internal", None) if kind in INTERNAL_TYPES else ("unknown", f"type={kind}")


def text_key(content):
    """同文を見つけるための印。貼り付けの囲みと空白を除いた本文のハッシュ。本文そのものは変えない。"""
    text = re.sub(r"\s+", "", re.sub(r"</?pasted_content[^>]*>", "", content))
    return hashlib.sha256(text.encode("utf-8", "backslashreplace")).hexdigest() if text else None


@dataclass
class SessionLog:
    """1つのセッションのログを読んだ結果。problems があれば取り込まない。"""

    session_id: str
    raw: bytes = b""  # 読んだ範囲（最後の改行まで）
    tail_bytes: int = 0  # 書きかけの最後の行。読まない
    lines: int = 0
    problems: list = field(default_factory=list)
    rows: Counter = field(default_factory=Counter)
    unknown: Counter = field(default_factory=Counter)
    unmapped: Counter = field(default_factory=Counter)  # 作業ディレクトリごとの件数
    questions: Counter = field(default_factory=Counter)
    entries: list = field(default_factory=list)  # 受付へ渡す項目
    info: dict = None
    left_out: list = field(default_factory=list)  # 対応表・オプションで対象から外れた発言の ID
    chain: object = None

    @property
    def missing_links(self):
        parts = ("utterances", "compactions", "subagents")
        return sum(item["link"] == LINK_MISSING for part in parts for item in self.info[part]) if self.info else 0


def _is_boundary(row):
    return row.get("type") == "system" and row.get("subtype") == "compact_boundary"


class _Chain:
    """uuid のつながり。前の発言を、間の行（ツールなど）を飛ばして求める。時刻は使わない。"""

    def __init__(self):
        self.parents = {}  # uuid → (前の uuid or None, 圧縮の境目か)
        self.utterances = set()

    def add(self, row):
        uuid = row.get("uuid")
        if isinstance(uuid, str) and uuid not in self.parents:
            parent = row.get("parentUuid", "")  # 項目が無い行は、先頭とみなさない（たどれないものとして報告する）
            if parent is None and _is_boundary(row):  # 圧縮の境目は先頭ではない。前の行の ID が無ければ、たどれないものにする
                logical = row.get("logicalParentUuid")
                self.parents[uuid] = (logical if logical is not None else False, True)  # False は、どの行の ID にもならない
            else:
                self.parents[uuid] = (parent, False) if parent is not None else (row.get("logicalParentUuid"), True)

    def before(self, uuid):
        """uuid より前の、最も近い発言。(発言の ID or None, つながり)。"""
        seen, across = {uuid}, False
        while True:
            uuid, boundary = self.parents[uuid]
            if uuid is None:
                return None, LINK_START
            across = across or boundary
            if not isinstance(uuid, str) or uuid not in self.parents or uuid in seen:
                return None, LINK_MISSING
            if uuid in self.utterances:
                return uuid, LINK_ACROSS if across else LINK_PREVIOUS
            seen.add(uuid)

    def at(self, uuid):
        """uuid の行そのものが発言なら、それ。違えば、その前の発言。"""
        if uuid not in self.parents:
            return None, LINK_MISSING
        return (uuid, LINK_PREVIOUS) if uuid in self.utterances else self.before(uuid)


def _required_problem(row, session_id):
    """発言の行に必要な項目が無ければ、その説明。"""
    for name in ("uuid", "timestamp", "cwd", "sessionId"):
        if not isinstance(row.get(name), str) or not row[name]:
            return f"{name} がありません"
    if "parentUuid" not in row:
        return "parentUuid がありません"
    if row["parentUuid"] is not None and (not isinstance(row["parentUuid"], str) or not row["parentUuid"]):
        return "parentUuid が、発言の ID の形ではありません"
    if sources.parse_time(row["timestamp"]) is None:
        return "timestamp が日時として読めません"
    return None


def read_session(path, project_map, include_evaluation=False):
    """1つのログを読み、発言とセッションの情報に分ける。ファイルは変えない。"""
    path = Path(path)
    log = SessionLog(path.stem)
    try:
        _read_log(log, path, project_map, include_evaluation)
    except Exception as e:  # 想定していない形のログ。ほかのセッションは続ける。例外の文は会話の内容を含みうるので示さない
        log.entries, log.info = [], None
        log.problems.append(f"想定していない形のため読めません（{log.lines} 行目まで読んだところ。{type(e).__name__}）")
    return log


def _read_log(log, path, project_map, include_evaluation):
    try:
        data = path.read_bytes()
    except OSError as e:
        log.problems.append(f"読み込めません ({e})")
        return
    log.raw = data[: data.rfind(b"\n") + 1]
    log.tail_bytes = len(data) - len(log.raw)
    if not intake.SAFE_NAME.fullmatch(log.session_id):
        log.problems.append("ファイル名をセッション ID として使えません")
        return

    chain, found, boundaries, calls, questions = _Chain(), [], [], {}, {}
    log.chain = chain
    title, moments = None, []
    seen_in_project = {name: {} for name in ("cwd", "gitBranch", "version", "entrypoint")}  # 現れた順（dict で重複を除く）
    for number, line in enumerate(log.raw.split(b"\n")[:-1], start=1):
        log.lines += 1
        try:
            row = json.loads(line.decode("utf-8"))
        except (ValueError, RecursionError) as e:
            log.problems.append(f"{number} 行目を JSON として読めません ({type(e).__name__})")
            continue
        if not isinstance(row, dict):
            log.problems.append(f"{number} 行目が JSON オブジェクトではありません")
            continue
        if row.get("sessionId") not in (None, log.session_id):
            log.problems.append(f"{number} 行目の sessionId がファイル名と違います")
            continue
        kind, unknown = classify(row)
        chain.add(row)
        if "uuid" in row and not (isinstance(row["uuid"], str) and isinstance(row.get("parentUuid", 0), (str, type(None)))):
            log.unknown[f"{_name(row.get('type'))} の uuid・parentUuid の形"] += 1
        if row.get("type") == "ai-title" and isinstance(row.get("aiTitle"), str):
            title = row["aiTitle"]
        if _is_boundary(row):
            if not isinstance(row.get("logicalParentUuid"), str) or not row["logicalParentUuid"]:
                log.unknown["system compact_boundary（logicalParentUuid なし）"] += 1
            if isinstance(row.get("uuid"), str):
                boundaries.append(row)
            else:
                log.unknown["system compact_boundary（uuid なし）"] += 1
        queued = kind in ("user_queued", "no_text") and row.get("type") == "attachment"
        if queued or (row.get("type") in ("user", "assistant") and kind != "sidechain"):
            content = _content(row)
            problem = _content_problem(content)
            if problem:
                log.problems.append(f"{number} 行目（{'queued_command' if queued else row['type']}）の{problem}")
                continue
            for block in _blocks(content):
                name = _name(block.get("type"))
                if name not in BLOCK_TYPES["user" if queued else row["type"]]:
                    log.unknown[f"{'queued_command' if queued else row['type']} block={name}"] += 1
                call_id = block.get({"tool_use": "id", "tool_result": "tool_use_id"}.get(name))
                if name not in ("tool_use", "tool_result"):
                    continue
                if not isinstance(call_id, str):
                    log.unknown[f"{row['type']} block={name}（呼び出しの ID なし）"] += 1
                elif name == "tool_use":
                    calls[call_id] = row.get("uuid")
                    if block.get("name") in QUESTION_TOOLS:
                        questions[call_id] = block["name"]
                elif call_id in questions:
                    outcome = "拒否・エラー" if block.get("is_error") else "回答あり"
                    log.questions[f"{questions[call_id]} {outcome}"] += 1
        moment = sources.parse_time(row.get("timestamp"))
        if moment is not None:
            moments.append((moment, row["timestamp"]))
        project = project_map.project_for(row.get("cwd"))
        if project is not None:
            for name, values in seen_in_project.items():
                if isinstance(row.get(name), str):
                    values[row[name]] = True
        if kind in UTTERANCE_KINDS:
            problem = _required_problem(row, log.session_id)
            if problem:
                log.problems.append(f"{number} 行目（{UTTERANCE_KINDS[kind]}）の {problem}")
                continue
            if row.get("entrypoint") == "sdk-cli" and not include_evaluation:
                kind = "evaluation"
            elif row.get("isApiErrorMessage"):
                kind = "api_error"
            elif project is None:
                kind = "unmapped"
                log.unmapped[row["cwd"]] += 1
            else:
                found.append((kind, row, project))
            if kind in ("evaluation", "unmapped"):
                log.left_out.append(row["uuid"])
        log.rows[kind] += 1
        if unknown:
            log.unknown[unknown] += 1

    items = {}
    for kind, row, project in found:
        entry = _entry(kind, row, project)
        if row["uuid"] in items:
            if items[row["uuid"]][2] != entry:
                log.problems.append(f"同じ発言 ID で内容の違う行があります: {row['uuid']}")
            continue
        items[row["uuid"]] = (kind, row, entry)
        chain.utterances.add(row["uuid"])
    log.entries = [entry for _, _, entry in items.values()]
    if log.problems or not items:
        return
    log.info = {
        "format": FORMAT,
        "kind": KIND_SESSION,
        "converter": CONVERTER,
        "source": SOURCE,
        "session_id": log.session_id,
        "title": title,  # 補助情報。プロジェクト・話題・取り込みの可否の決定には使わない
        "started_at": min(moments)[1],
        "ended_at": max(moments)[1],
        "cwds": list(seen_in_project["cwd"]),
        "branches": list(seen_in_project["gitBranch"]),
        "versions": list(seen_in_project["version"]),
        "entrypoints": list(seen_in_project["entrypoint"]),
        "utterances": [_utterance(kind, row, entry, chain) for kind, row, entry in items.values()],
        "compactions": [_compaction(row, chain) for row in boundaries],
        "subagents": _subagents(path.with_suffix("") / "subagents", calls, chain),
        "rows": dict(sorted(log.rows.items())),
        "unknown": dict(sorted(log.unknown.items())),
        "questions": dict(sorted(log.questions.items())),
        "read": {"bytes": len(log.raw), "lines": log.lines, "sha256": hashlib.sha256(log.raw).hexdigest()},
    }


def _entry(kind, row, project):
    """受付へ渡す項目。本文は受け取ったまま（文字のブロックが複数なら改行でつなぐ）。"""
    entry = {"project": project, "source": SOURCE, "session_id": row["sessionId"], "utterance_id": row["uuid"],
             "speaker": "assistant" if kind == "assistant" else "user", "uttered_at": row["timestamp"],
             "content": "\n".join(_texts(_content(row)))}
    model = row["message"].get("model") if kind == "assistant" else None
    if isinstance(model, str) and model:
        entry["speaker_id"] = model
    return entry


def _utterance(kind, row, entry, chain):
    previous, link = chain.before(row["uuid"])
    item = {"id": row["uuid"], "kind": kind, "previous": previous, "link": link, "text_key": text_key(entry["content"])}
    omitted = Counter(str(b.get("type")) for b in _blocks(_content(row)) if b.get("type") != "text")
    if omitted:
        item["omitted"] = dict(sorted(omitted.items()))  # 本文に入れなかったもの（画像、ツールの呼び出しなど）の数
    return item


def _compaction(row, chain):
    previous, link = chain.before(row["uuid"])
    metadata = row.get("compactMetadata")
    return {"id": row["uuid"], "at": row.get("timestamp"), "previous": previous, "link": link,
            "trigger": metadata.get("trigger") if isinstance(metadata, dict) else None}


def _subagents(folder, calls, chain):
    """サブエージェントと、親の呼び出しの対応。会話の中身は写さない。"""
    if not folder.is_dir():
        return []
    metas = {p.name[len("agent-"):-len(".meta.json")]: p for p in folder.glob("agent-*.meta.json")}
    logs = {p.name[len("agent-"):-len(".jsonl")]: p for p in folder.glob("agent-*.jsonl")}
    items, nested = [], None
    for agent_id in sorted({*metas, *logs}):
        try:
            meta = json.loads(metas[agent_id].read_bytes().decode("utf-8"))
        except (KeyError, OSError, ValueError):
            meta = {}
        meta = meta if isinstance(meta, dict) else {}
        tool_use_id = meta.get("toolUseId") if isinstance(meta.get("toolUseId"), str) else None
        item = {"agent_id": agent_id, "agent_type": meta.get("agentType"), "tool_use_id": tool_use_id,
                "parent_agent": None, "call": calls.get(tool_use_id), "previous": None, "link": LINK_MISSING}
        if item["call"] is not None:
            item["previous"], item["link"] = chain.at(item["call"])
        elif tool_use_id:
            nested = _nested_calls(logs) if nested is None else nested
            if tool_use_id in nested:  # サブエージェントが呼んだサブエージェント
                item["parent_agent"], item["call"] = nested[tool_use_id]
                item["link"] = LINK_PREVIOUS
        items.append(item)
    return items


def _nested_calls(logs):
    calls = {}
    for agent_id, path in logs.items():
        try:
            lines = path.read_bytes().split(b"\n")
        except OSError:
            continue
        for line in lines:
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if isinstance(row, dict) and row.get("type") == "assistant":
                for block in _blocks(_content(row)):
                    if block.get("type") == "tool_use" and isinstance(block.get("id"), str):
                        calls[block.get("id")] = (agent_id, row.get("uuid"))
    return calls


def session_files(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise DevlogError(f"ログのフォルダがありません: {folder}")
    files = sorted(folder.glob("*.jsonl"))
    if not files:
        raise DevlogError(f"ログ（*.jsonl）がありません: {folder}")
    return files


# --- セッションの情報の保存 ---


def _core(info):
    return {k: v for k, v in info.items() if k not in ("revision", "previous_revision")}


def read_revisions(store, session_id):
    """セッションの情報のすべての版（古い順）と、問題。"""
    folder = Path(store) / SESSIONS_DIR / session_id
    revisions, problems = [], []
    for path in sorted(folder.glob("*")) if folder.is_dir() else []:
        try:
            raw = path.read_bytes()
        except OSError as e:
            problems.append(f"{path.name}: 読み込めません ({e})")
            continue
        if path.suffix != ".json" or hashlib.sha256(raw).hexdigest() != path.stem:
            problems.append(f"{path.name}: 内容が、ファイル名のハッシュと一致しません")
            continue
        info = json.loads(raw)
        if info.get("format") != FORMAT or info.get("kind") != KIND_SESSION or info.get("session_id") != session_id:
            problems.append(f"{path.name}: 形式かセッション ID が違います")
            continue
        revisions.append((path.stem, info))
    revisions.sort(key=lambda pair: pair[1]["revision"])
    expected = None
    for number, (name, info) in enumerate(revisions, start=1):
        if info["revision"] != number or info["previous_revision"] != expected:
            problems.append(f"{name}.json: 版のつながりが切れています（版 {info['revision']}）")
            break
        expected = name
    return revisions, problems


def _write_revision(store, info, revisions):
    info = {**info, "revision": len(revisions) + 1, "previous_revision": revisions[-1][0] if revisions else None}
    # 対にならないサロゲートは JSON の \udXXX の形で残す
    data = (json.dumps(info, ensure_ascii=False, indent=1) + "\n").encode("utf-8", "backslashreplace")
    name = hashlib.sha256(data).hexdigest()
    final = Path(store) / SESSIONS_DIR / info["session_id"] / f"{name}.json"
    temporary = Path(store) / TMP_DIR / f"{name[:16]}.{os.getpid()}.{secrets.token_hex(4)}{intake.TMP_SUFFIX}"
    temporary.parent.mkdir(parents=True, exist_ok=True)
    final.parent.mkdir(parents=True, exist_ok=True)
    with open(temporary, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    intake._publish_exclusive(temporary, final)


# --- 取り込み ---


def _result(log, status, problems=(), accepted=0, duplicate=0):
    return {"session_id": log.session_id, "status": status, "accepted": accepted, "duplicate": duplicate,
            "problems": list(problems)}


def _dropped(store, log, latest):
    """対応表・オプションで対象から外れた発言のうち、取り込み済みのものの数（途中で止まった取り込みの記録も数える）。"""
    known = {u["id"] for u in latest["utterances"]} if latest else set()
    records = Path(store) / INTAKE_DIR
    return sum(i in known or (not intake._unencodable(i) and intake.record_path(
        records, intake.record_id_for(SOURCE, log.session_id, i)).exists()) for i in dict.fromkeys(log.left_out))


def _history_problem(log, latest):
    """以前に読んだ範囲と食い違うときの説明。(問題 or None, 取り込み済みより短い写しか)。"""
    known = {u["id"] for u in latest["utterances"]}
    current = {e["utterance_id"] for e in log.entries}
    size = latest["read"]["bytes"]
    if len(log.raw) < size:
        extra = len(current - known)
        return (f"取り込み済みのログより短いのに、記録に無い発言が {extra} 件あります。新しい方のログを使ってください"
                if extra else None), True
    if hashlib.sha256(log.raw[:size]).hexdigest() != latest["read"]["sha256"]:
        return "以前に読んだ部分が変わっています（ログは追記だけのはずです）", False
    lost = len(known - current)
    return (f"取り込み済みの発言 {lost} 件が、今回は対象になりません" if lost else None), False


def _merge_subagents(log, latest):
    """サブエージェントの対応を、以前に確かめたものと合わせる。(対応, 食い違い)。

    情報の少ない写し（meta.json が無い、ファイルごと無いなど）で、確かめた対応を失わない。両方にあって違うものは、どちらかを
    選ばずに食い違いとして返す。前の発言は、対象の発言が増えると変わるので、比べずに今回のログから求め直す。
    """
    current = {a["agent_id"]: a for a in log.info["subagents"]}
    items, problems = {}, []
    for old in latest["subagents"]:
        new = current.get(old["agent_id"], {})
        item = {**old}
        for key in ("agent_type", "tool_use_id", "parent_agent", "call"):
            if new.get(key) is not None:
                if old[key] not in (None, new[key]):
                    problems.append(f"サブエージェント {old['agent_id']} の {key} が、取り込み済みの対応と違います")
                item[key] = new[key]
        if item["call"] in log.chain.parents:
            item["previous"], item["link"] = log.chain.at(item["call"])
        elif new.get("link", LINK_MISSING) != LINK_MISSING:
            item["previous"], item["link"] = new["previous"], new["link"]
        items[old["agent_id"]] = item
    return [a for _, a in sorted({**current, **items}.items())], problems


def import_session(store, log):
    """1つのセッションを取り込む。問題を見つけたら、何も書かずに報告する。途中で止まっても、再実行で残りだけが入る。"""
    if log.problems:
        return _result(log, REFUSED, log.problems)
    revisions, problems = read_revisions(store, log.session_id)
    if problems:
        return _result(log, REFUSED, [f"セッションの情報が壊れています: {p}" for p in problems])
    latest = revisions[-1][1] if revisions else None
    dropped = _dropped(store, log, latest)
    if dropped:
        return _result(log, REFUSED, [f"取り込み済みの発言 {dropped} 件が、今回の対応表・オプションでは対象になりません"])
    older = False
    if latest:
        problem, older = _history_problem(log, latest)
        if problem:
            return _result(log, REFUSED, [problem])
    if not log.entries:
        return _result(log, OLDER_COPY if older else EMPTY)
    info = log.info
    if latest:
        subagents, problems = _merge_subagents(log, latest)
        if problems:
            return _result(log, REFUSED, problems)
        info = {**info, "subagents": subagents}

    # 受付済みの記録と照らす。食い違いが1件でもあれば、新しい発言も書かない（途中から別の内容が混ざらないように）
    records = Path(store) / INTAKE_DIR
    fresh, problems = [], []
    for entry in log.entries:
        record, invalid = intake.build_record(entry)
        if invalid:
            problems.append(f"{entry['utterance_id']}: {'; '.join(invalid)}")
            continue
        known = intake.status(records, record["record_id"])
        if known["status"] == "not_found":
            fresh.append(entry)
        elif known["status"] == "broken":
            problems.append(f"{entry['utterance_id']}: 受付済みの記録が壊れています（{'; '.join(known['problems'])}）")
        else:
            differences = [k for k in intake.COMPARED_KEYS if known["record"].get(k) != record.get(k)]
            if differences:
                problems.append(f"{entry['utterance_id']}: 受付済みの記録と内容が違います（conflict。{', '.join(differences)}）")
    if problems:
        return _result(log, REFUSED, problems)
    duplicate = len(log.entries) - len(fresh)
    if older:
        if fresh:
            return _result(log, REFUSED, ["セッションの情報にある発言の記録が、受付にありません（verify で確認してください）"])
        return _result(log, OLDER_COPY, duplicate=duplicate)

    results = intake.submit_many(records, fresh)
    accepted = sum(r.status == intake.STATUS_ACCEPTED for r in results)
    duplicate += sum(r.status == intake.STATUS_DUPLICATE for r in results)
    failures = [f"{e['utterance_id']}: {r.status} {'; '.join(r.problems)}" for e, r in zip(fresh, results) if not r.ok]
    if failures:
        return _result(log, FAILED, failures, accepted, duplicate)
    # 発言を書き終えてから、最後にセッションの情報を置く（無ければ、取り込みの途中だと分かる）
    same = latest is not None and _core(latest) == json.loads(json.dumps(info))
    if not same:
        try:
            _write_revision(store, info, revisions)
        except OSError as e:
            return _result(log, FAILED, [f"セッションの情報を保存できませんでした ({e})"], accepted, duplicate)
    return _result(log, UNCHANGED if same and not accepted else IMPORTED, accepted=accepted, duplicate=duplicate)


def _real_place(path):
    """リンク・ジャンクション・相対パス・大文字と小文字の違いを解いた、実際の場所。まだ無い部分はそのまま足す。"""
    real = os.path.realpath(path)
    if os.name == "nt":
        if re.match(r"\\\\\?\\[A-Za-z]:\\", real):  # \\?\D:\… の形
            real = real[4:]
        if not re.match(r"[A-Za-z]:\\", real):  # 共有フォルダなど。上のフォルダに何があるかを確かめられない
            raise DevlogError(f"保存先が、このマシンのドライブの中にあることを確かめられません: {path}")
    existing = Path(real)
    while not _present(existing) and existing != existing.parent:
        existing = existing.parent
    if Path(os.path.realpath(existing, strict=True)) != existing:
        raise DevlogError(f"保存先の実際の場所を確かめられません: {path}")
    return Path(real)


def _present(path):
    """あるか（リンク先が無いリンクも、ある）。確かめられないときは、無いことにせず OSError にする。"""
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def _same_place(a, b):
    try:
        return a == b or os.path.samefile(a, b)
    except (FileNotFoundError, NotADirectoryError):
        return False


def _is_link(entry):
    tag = getattr(entry.stat(follow_symlinks=False), "st_reparse_tag", 0)
    return entry.is_symlink() or tag == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1)  # 後ろはジャンクション


def _foreign_above(store):
    """保存先か、その上のフォルダにある目印。"""
    for folder in (store, *store.parents):
        for where in (folder, *(folder / name for name in MEMORY_FOLDERS)):
            for name in FOREIGN_NAMES:
                if (where == folder or name != ".git") and _present(where / name):
                    return where / name
    return None


def _foreign_below(store):
    """保存先の中にある目印か、別の場所へ書くことになるリンク。"""
    names, waiting = {os.path.normcase(n) for n in FOREIGN_NAMES}, [store]
    while waiting:
        with os.scandir(waiting.pop()) as entries:
            for entry in entries:
                if os.path.normcase(entry.name) in names or _is_link(entry):
                    return Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    waiting.append(entry.path)
    return None


def check_store(store, folder):
    """保存先として使えるかを確かめ、実際の場所を返す。記憶ストア・リポジトリ・元のログのフォルダと、上下どちらにも重ならないこと。

    書く前に呼び、返した場所へ書く。確かめられないとき（読めないフォルダがあるなど）は、使えないものとして止める。
    """
    try:
        place = _real_place(store)
        logs = Path(os.path.realpath(folder, strict=True))
        if any(_same_place(p, logs) for p in (place, *place.parents)) or any(_same_place(place, p) for p in logs.parents):
            raise DevlogError(f"保存先と元のログのフォルダが重なっています: {place} / {logs}")
        found = _foreign_above(place) or (_foreign_below(place) if _present(place) else None)
        if found is None and _present(place / "events"):  # 中が空でも、記憶ストアのイベントの置き場所とみなす
            found = place / "events"
    except OSError as e:
        raise DevlogError(f"保存先が安全かを確かめられないため、書き込みません: {store} ({e})") from e
    if found is not None:
        raise DevlogError(f"保存先が、記憶ストア・リポジトリと重なるか、中にリンクがあります: {place}（見つけたもの: {found}）")
    return place


def run(folder, project_map, store=None, include_evaluation=False):
    """ログのフォルダを読む。store があれば取り込む（無ければ数えるだけ）。"""
    totals = {"sessions": 0, "lines": 0, "rows": Counter(), "unknown": Counter(), "unknown_sessions": {}, "unmapped": Counter(),
              "questions": Counter(), "compactions": 0, "subagents": 0, "links": Counter(), "missing_links": 0,
              "unfinished_lines": 0, "refused_lines": 0, "refused": [], "results": []}
    for path in session_files(folder):
        log = read_session(path, project_map, include_evaluation)
        totals["sessions"] += 1
        totals["lines"] += log.lines
        totals["unfinished_lines"] += bool(log.tail_bytes)
        if log.problems:  # 問題のあるセッションの行は、種類ごとの件数に入れない
            totals["refused_lines"] += log.lines
            totals["refused"].append({"session_id": log.session_id, "problems": log.problems})
        else:
            for name in ("rows", "unknown", "unmapped", "questions"):
                totals[name].update(getattr(log, name))
            for name in log.unknown:
                totals["unknown_sessions"].setdefault(name, []).append(log.session_id)
        if log.info:
            totals["compactions"] += len(log.info["compactions"])
            totals["subagents"] += len(log.info["subagents"])
            totals["links"].update(u["link"] for u in log.info["utterances"])
            totals["missing_links"] += log.missing_links
        if store is not None:
            totals["results"].append(import_session(store, log))
    return totals


# --- 読み取り ---


def session_ids(store):
    root = Path(store) / SESSIONS_DIR
    return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


def sessions(store):
    """セッションごとの最新の情報（始まりの順）と、1つ前の版からの増分。"""
    rows = []
    for session_id in session_ids(store):
        revisions, problems = read_revisions(store, session_id)
        if not revisions:
            rows.append({"session_id": session_id, "info": None, "added": 0, "problems": problems})
            continue
        info = revisions[-1][1]
        before = len(revisions[-2][1]["utterances"]) if len(revisions) > 1 else 0
        rows.append({"session_id": session_id, "info": info, "added": len(info["utterances"]) - before, "problems": problems})
    return sorted(rows, key=lambda r: (r["info"]["started_at"] if r["info"] else "", r["session_id"]))


def ordered(utterances):
    """発言を、前後のつながりを守って並べる（前の発言を必ず先に出す。それ以外はログの順）。"""
    by_id, done, result = {u["id"]: u for u in utterances}, set(), []
    for item in utterances:
        waiting = []
        while item is not None and item["id"] not in done:
            done.add(item["id"])
            waiting.append(item)
            item = by_id.get(item["previous"])
        result += reversed(waiting)
    return result


def final_answers(utterances):
    """AI の文のうち、すぐ後に別の AI の文が続かないもの（まとまりの最後の回答）の ID。"""
    followed = {u["previous"] for u in utterances if u["kind"] == "assistant"}
    return {u["id"] for u in utterances if u["kind"] == "assistant" and u["id"] not in followed}


def find_session(store, name):
    matches = [s for s in session_ids(store) if s == name] or [s for s in session_ids(store) if s.startswith(name)]
    if len(matches) != 1:
        raise DevlogError(f"セッションが見つかりません: {name}" if not matches else f"候補が {len(matches)} 件あります: {name}")
    return matches[0]


def verify(store):
    """保存した記録とセッションの情報を点検する（読み取りだけ）。"""
    records_dir = Path(store) / INTAKE_DIR
    base = intake.verify(records_dir)
    records = {(r["session_id"], r["utterance_id"]): r for r in intake.scan(records_dir).records}
    errors = [{"where": e.get("path") or e.get("record_id") or e.get("session") or "", "detail": e.get("detail") or e["kind"]}
              for e in base["errors"]]
    links, incomplete, listed, counts = Counter(), [], set(), Counter()
    for session_id in session_ids(store):
        revisions, problems = read_revisions(store, session_id)
        errors += [{"where": session_id, "detail": p} for p in problems]
        known = set()
        for _, info in revisions:
            ids = {u["id"] for u in info["utterances"]}
            if known - ids:
                errors.append({"where": session_id, "detail": f"版 {info['revision']} で発言が {len(known - ids)} 件減っています"})
            known = ids
        if not revisions:
            continue
        info = revisions[-1][1]
        counts.update(sessions=1, compactions=len(info["compactions"]), subagents=len(info["subagents"]))
        listed |= {(session_id, u["id"]) for u in info["utterances"]}
        for item in info["utterances"]:
            record = records.get((session_id, item["id"]))
            links[item["link"]] += 1
            if record is None:
                errors.append({"where": f"{session_id}/{item['id']}", "detail": "発言の記録がありません"})
            elif text_key(record["content"]) != item["text_key"]:
                errors.append({"where": f"{session_id}/{item['id']}", "detail": "記録の本文が、セッションの情報と違います"})
        for part in ("utterances", "compactions", "subagents"):
            for item in info[part]:
                if item["previous"] is not None and item["previous"] not in known:
                    errors.append({"where": f"{session_id}/{part}", "detail": f"前の発言がありません: {item['previous']}"})
                if item["link"] == LINK_MISSING:
                    incomplete.append(f"{session_id}: {part} に、ログの中で前をたどれないものがあります")
    waiting = Counter(s for s, _ in records.keys() - listed)
    incomplete += [f"{s}: 発言 {n} 件が、セッションの情報にありません（取り込みの途中。再実行してください）" for s, n in sorted(waiting.items())]
    temporary = Path(store) / TMP_DIR
    leftovers = len(base["temporary_files"]) + (sum(1 for _ in temporary.iterdir()) if temporary.is_dir() else 0)
    return {"records": base["records"], "by_project": base["by_project"], "sessions": counts["sessions"],
            "compactions": counts["compactions"], "subagents": counts["subagents"], "links": dict(sorted(links.items())),
            "temporary_files": leftovers, "errors": errors, "incomplete": sorted(set(incomplete))}


# --- CLI ---


def _printable(text):
    """端末の制御文字を示すだけにする（保存した本文は変えない）。"""
    return "".join(c if c in "\n\t" or (ord(c) >= 32 and not 127 <= ord(c) < 160 and not 0xD800 <= ord(c) < 0xE000)
                   else f"\\x{ord(c):02x}" for c in text)


def _report_lines(totals, applied):
    rows = totals["rows"]
    taken = sum(rows[k] for k in UTTERANCE_KINDS)
    lines = [f"セッション {totals['sessions']} 件・{totals['lines']} 行（種類ごとの合計 {sum(rows.values())} 行"
             + (f"、取り込まないセッションの {totals['refused_lines']} 行" if totals["refused_lines"] else "") + "）",
             f"取り込む発言: {taken} 件"]
    lines += [f"  {rows[k]:>7}  {label}" for k, label in UTTERANCE_KINDS.items() if rows[k]]
    lines += ["取り込まない行:"] + [f"  {rows[k]:>7}  {label}" for k, label in OTHER_KINDS.items() if rows[k]]
    links = totals["links"]
    lines.append(f"つながり: 前の発言へ {links[LINK_PREVIOUS] + links[LINK_ACROSS]}（うち圧縮をまたぐ {links[LINK_ACROSS]}）・"
                 f"先頭 {links[LINK_START]}／圧縮 {totals['compactions']} 回・サブエージェント {totals['subagents']} 件／"
                 f"たどれないもの {totals['missing_links']} 件")
    questions = "、".join(f"{k} {n} 件" for k, n in sorted(totals["questions"].items())) or "0 件"
    lines.append(f"選択式の質問・計画への回答（取り込みません）: {questions}")
    lines += [f"[注意] 対応表に無いフォルダ: {_printable(cwd)}（{n} 件）" for cwd, n in totals["unmapped"].most_common()]
    for name, n in totals["unknown"].most_common():
        where = totals["unknown_sessions"][name]
        lines.append(f"[注意] 知らない種類（取り込んでいないものがあります）: {_printable(name)}（{n} 件。セッション {'、'.join(where[:3])}"
                     + (f" ほか {len(where) - 3} 件" if len(where) > 3 else "") + "）")
    if totals["unfinished_lines"]:
        lines.append(f"書きかけの最後の行 {totals['unfinished_lines']} 件は読まずに残しました")
    if not applied:
        lines += [f"[取り込めません] {r['session_id']}: {_printable('; '.join(r['problems'][:3]))}" for r in totals["refused"]]
        return lines + ["（数えただけです。何も書いていません）"]
    results = totals["results"]
    lines.append(f"新しく保存 {sum(r['accepted'] for r in results)} 件・保存済み {sum(r['duplicate'] for r in results)} 件")
    for status, n in Counter(r["status"] for r in results).items():
        lines.append(f"  {STATUS_LABELS[status]}: {n} セッション")
    lines += [f"[{STATUS_LABELS[r['status']]}] {r['session_id']}: {_printable('; '.join(r['problems'][:3]))}"
              + (f"（ほか {len(r['problems']) - 3} 件）" if len(r["problems"]) > 3 else "") for r in results if r["problems"]]
    return lines


def _show(store, name, final_only, out):
    session_id = find_session(store, name)
    revisions, problems = read_revisions(store, session_id)
    if problems or not revisions:
        raise DevlogError(f"セッションの情報が壊れています: {'; '.join(problems)}")
    info = revisions[-1][1]
    items = ordered(info["utterances"])
    numbers = {u["id"]: n for n, u in enumerate(items, start=1)}
    same = {}
    for u in items:
        if u["text_key"]:
            same.setdefault(u["text_key"], []).append(numbers[u["id"]])
    finals = final_answers(items)
    after = {}
    for a in info["subagents"]:
        after.setdefault(a["previous"], []).append(f"[サブエージェント {_printable(str(a['agent_type']))} {a['agent_id']}]")
    out.write(f"{session_id}\n題名（補助情報）: {_printable(info['title'] or 'なし')}\n期間: {info['started_at']} 〜 {info['ended_at']}\n")
    failed = 0
    for u in items:
        n = numbers[u["id"]]
        if final_only and u["kind"] == "assistant" and u["id"] not in finals:
            continue
        state = intake.status(Path(store) / INTAKE_DIR, intake.record_id_for(SOURCE, session_id, u["id"]))
        record = state.get("record")
        notes = {LINK_START: ["先頭"], LINK_MISSING: ["つながりを確認できない"], LINK_ACROSS: ["圧縮をまたぐ"]}.get(u["link"], [])
        if u["previous"] is not None and numbers[u["previous"]] != n - 1:
            notes = notes + [f"#{numbers[u['previous']]} の続き"]
        others = [f"#{k}" for k in same.get(u["text_key"], []) if k != n]
        notes = notes + ([f"同文 {' '.join(others)}"] if others else [])
        notes += [f"本文に入れなかったもの: {_printable(k)} {v}" for k, v in u.get("omitted", {}).items() if k != "tool_use"]
        when = record["uttered_at"] if record else "?"
        out.write(f"\n#{n} {UTTERANCE_KINDS[u['kind']]} {when} {u['id']}" + (f"（{'、'.join(notes)}）" if notes else "") + "\n")
        out.write((_printable(record["content"]) if record else "[発言の記録を読めません。verify で確認してください]") + "\n")
        failed += record is None
        for line in after.get(u["id"], []):
            out.write(line + "\n")
    return 1 if failed else 0


def _emit(out, data, as_json, lines):
    out.write((json.dumps(data, ensure_ascii=False, indent=1).encode("utf-8", "backslashreplace").decode("utf-8")
               if as_json else "\n".join(lines)) + "\n")


def _run_command(args, store, out):
    if args.command in ("scan", "import"):
        applied = args.command == "import" and args.apply
        map_file = Path(args.map) if args.map else store / MAP_FILE if store else None
        if map_file is None:
            raise DevlogError("--store か --map を指定してください")
        if args.command == "scan" and not map_file.exists():
            out.write(f"[注意] 対応表がありません（すべて「対応表に無いフォルダ」として数えます）: {map_file}\n")
            project_map = ProjectMap()
        else:
            project_map = load_map(map_file)
        if applied:
            if store is None:
                raise DevlogError("--store（または環境変数 ACM_DEVLOG_DIR）で保存先を指定してください")
            session_files(args.folder)  # フォルダの指定の誤りは、保存先に何かを作る前に知らせる
            store = check_store(store, args.folder)
            with FileLock(store / LOCK_FILE):
                totals = run(args.folder, project_map, store, args.include_evaluation)
        else:
            totals = run(args.folder, project_map, None, args.include_evaluation)
        _emit(out, totals, args.json, _report_lines(totals, applied))
        if totals["refused"] or any(r["status"] in (REFUSED, FAILED) for r in totals["results"]):
            return 1
        return 2 if totals["unknown"] or totals["missing_links"] else 0
    if store is None or not store.is_dir():
        raise DevlogError("--store（または環境変数 ACM_DEVLOG_DIR）で、取り込み済みの保存先を指定してください")
    if args.command == "show":
        return _show(store, args.session_id, args.final_only, out)
    if args.command == "status":
        rows = sessions(store)
        lines = [f"セッション {len(rows)} 件・発言 {sum(len(r['info']['utterances']) for r in rows if r['info'])} 件"]
        for r in rows:
            info = r["info"]
            if info:
                ai = sum(u["kind"] == "assistant" for u in info["utterances"])
                lines.append(f"- {r['session_id']} {info['started_at'][:16]}〜{info['ended_at'][:16]} 利用者 {len(info['utterances']) - ai}・"
                             f"AI {ai}（前回から +{r['added']}、版 {info['revision']}） {_printable(info['title'] or '題名なし')}")
            lines += [f"  [壊れています] {r['session_id']}: {p}" for p in r["problems"]]
        _emit(out, rows, args.json, lines)
        return 1 if any(r["problems"] or not r["info"] for r in rows) else 0
    report = verify(store)
    lines = [f"発言の記録 {report['records']} 件 {report['by_project']}",
             f"セッション {report['sessions']} 件・圧縮 {report['compactions']} 回・サブエージェント {report['subagents']} 件",
             f"つながり {report['links']}", f"書きかけの一時ファイル {report['temporary_files']} 件",
             f"不整合 {len(report['errors'])} 件・確かめるべき点 {len(report['incomplete'])} 件"]
    lines += [f"- [不整合] {e['where']} {e['detail']}" for e in report["errors"][:50]]
    lines += [f"- [確認] {p}" for p in report["incomplete"][:50]]
    _emit(out, report, args.json, lines)
    return 1 if report["errors"] else 2 if report["incomplete"] else 0


def main(argv=None, out=None):
    """終了コード: 0 = 問題なし、1 = 取り込めなかったもの・不整合がある、2 = 知らない種類の行など、確かめるべき点がある。"""
    if out is None:
        out = sys.stdout
        if hasattr(out, "reconfigure"):
            out.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="acm-devlog", description="開発AIとの会話ログの取り込み（D1）。AI を呼ばない。元のログは読むだけ")
    parser.add_argument("--store", default=os.environ.get("ACM_DEVLOG_DIR"),
                        help="保存先のフォルダ（環境変数 ACM_DEVLOG_DIR でも指定できる。既定の場所は無い）")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("scan", "行の種類ごとの件数を示す（何も書かない）"), ("import", "取り込む（--apply が無ければ scan と同じ）")):
        command = commands.add_parser(name, help=text)
        command.add_argument("folder", help="ログのフォルダ（<セッション ID>.jsonl があるところ）")
        command.add_argument("--map", help=f"対応表（既定は <保存先>/{MAP_FILE}）")
        command.add_argument("--include-evaluation", action="store_true", help="評価の実行（claude -p）の発言も含める")
        command.add_argument("--json", action="store_true")
        if name == "import":
            command.add_argument("--apply", action="store_true", help="実際に保存する")
    show = commands.add_parser("show", help="1つのセッションの発言を順に示す")
    show.add_argument("session_id", help="セッション ID（ほかと区別できる先頭だけでもよい）")
    show.add_argument("--final-only", action="store_true", help="AI の文は、まとまりの最後の回答だけを示す")
    for name, text in (("status", "セッションの一覧"), ("verify", "保存した記録を点検する（読み取りだけ）")):
        commands.add_parser(name, help=text).add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    store = Path(args.store) if args.store else None
    try:
        return _run_command(args, store, out)
    except (DevlogError, LockBusy, intake.IntakeError) as e:
        sys.stderr.write(f"acm-devlog: {e}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
