"""一次記憶の受付（MVP20）。複数の情報提供元から、原始記録（発言の原文と出典）を安全に受け入れる。

    python -m ai_context_memory.intake --store <受付のディレクトリ> submit ...
    python -m ai_context_memory.intake --store <受付のディレクトリ> submit-file <JSONL>
    python -m ai_context_memory.intake --store <受付のディレクトリ> import-conversation <会話原文>
    python -m ai_context_memory.intake --store <受付のディレクトリ> import-session <セッションのイベントのファイル>
    python -m ai_context_memory.intake --store <受付のディレクトリ> pending [--project P] [--json]
    python -m ai_context_memory.intake --store <受付のディレクトリ> status <記録 ID>
    python -m ai_context_memory.intake --store <受付のディレクトリ> verify [--json]

方式（受付キュー＋単一の確定処理。docs/mvp-20.md の 4）:

- **受付は1件1ファイル**。記録 ID は、取り込み元・セッション ID・発言 ID から決まる（同じ発言は同じ ID）。
  一時ファイルに書いて fsync してから、記録のファイル名へ「既にあれば失敗する」形で置く（Windows は os.rename、
  それ以外は os.link）。同時に受け付けても、ロックなしで、1つの発言につき1つのファイルだけが残る。
  書き込み途中で止まっても、記録のファイルは「無い」か「完全」のどちらか（一時ファイルが残ることはある）
- **重複の検出**：同じ記録 ID が既にあれば、内容（プロジェクト・発言者・発言日時・本文など）を比べる。
  同じなら duplicate（受付済み。成功として扱う）、違えば conflict（既存の記録を変えずに拒否する）。
  同じ本文でも発言 ID が違えば、別の発言として受け付ける（本文では重複を判定しない）
  受付済みの記録が壊れている（読めない・点検に通らない）ときは broken（重複として扱わない。既存のファイルは変えない）
- **点検**：記録には、本文のハッシュ（content_sha256）と、全項目のハッシュ（record_sha256。プロジェクト・範囲・発言者・
  発言日時・受付日時を含む）を持たせる。破損や不用意な編集を verify で見つけるためのもので、**悪意のある改変を防ぐものではない**
  （記録を書き換えられる人は、ハッシュも書き換えられる）
- **受付と反映の区別**：受付の成功は「記録のファイルができた」こと。二次記憶への反映の完了は、
  単一の確定処理（ProcessorLock を持つプロセス1つ）が反映の記録（reflections.jsonl）に書いたこと。
  反映の記録が無い記録が「未処理」。反映そのもの（二次記憶の整理）は MVP20 の範囲外で、ここには無い
- **一次記憶は消さない**：反映した記録も、受付のファイルとして残す（判断 d008）。この処理は記録を書き換えない

このモジュールは AI（llm）も対話（chat）も import しない。プロジェクトは利用者・取り込み元が明示的に指定し、
推測しない（判断 d009）。指定が無い記録は受け付けない。発言者（speaker / speaker_id）は取り込み元の申告で、
本人確認はしない（アクセス制御・認証ではない）。
"""

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import events as primary
from . import sources
from .decisions import DecisionError, project_from_env
from .locking import FileLock, LockBusy
from .structured_memory import append_text

FORMAT = 1
KIND_UTTERANCE = "utterance"
SCOPE_PROJECT = "project"  # 1つのプロジェクトの記録
SCOPE_GLOBAL = "global"  # 全プロジェクト共通として明示された記録
SCOPES = (SCOPE_PROJECT, SCOPE_GLOBAL)

RECORDS_DIR = "records"
TMP_DIR = "tmp"
REFLECTIONS_FILE = "reflections.jsonl"
LOCK_FILE = "processor.lock"
TMP_SUFFIX = ".part"

MAX_ID_LENGTH = 200  # 取り込み元・セッション ID・発言 ID・発言者 ID の文字数の上限
MAX_CONTENT_BYTES = 1_000_000  # 本文の上限（UTF-8 のバイト数）

# 受付の結果
STATUS_ACCEPTED = "accepted"  # 新しく受け付けた
STATUS_DUPLICATE = "duplicate"  # 同じ発言が同じ内容で受付済み（成功として扱う）
STATUS_CONFLICT = "conflict"  # 同じ発言 ID で内容の違う記録が受付済み。既存の記録は変えない
STATUS_INVALID = "invalid"  # 項目が不正（プロジェクトの指定なし・食い違いを含む）
STATUS_BROKEN = "broken"  # 同じ発言 ID の受付済みの記録が壊れている（読めない・点検に通らない）。重複としては扱わない
STATUS_FAILED = "failed"  # 書き込み・読み込みの失敗。再実行してよい
OK_STATUSES = (STATUS_ACCEPTED, STATUS_DUPLICATE)

# 受付で受け取る項目（received_at などはここで付ける）
INPUT_KEYS = ("project", "scope", "source", "session_id", "utterance_id", "speaker", "speaker_id", "uttered_at", "content")
# 重複の判定で比べる項目（received_at は比べない：同じ発言の再送信は時刻が違う）
COMPARED_KEYS = ("kind", "scope", "project", "source", "session_id", "utterance_id", "speaker", "speaker_id",
                 "uttered_at", "content")
# record_sha256 の対象（記録の、record_sha256 以外のすべての項目）
HASHED_KEYS = ("format", "kind", "record_id") + COMPARED_KEYS[1:] + ("received_at", "content_sha256")
RECORD_KEYS = HASHED_KEYS + ("record_sha256",)

READ_RETRIES = 5  # Windows で、置いた直後のファイルを別のプロセスが開いていて読めないときの再試行


class IntakeError(Exception):
    """受付の保存先を使えない（ロックを取れないなど）。メッセージはそのままユーザーに表示できる。"""


class ProcessorBusy(IntakeError):
    """別の確定処理がロックを持っている。"""


@dataclass
class SubmitResult:
    status: str
    record_id: str = None
    problems: list = field(default_factory=list)
    differences: list = field(default_factory=list)  # conflict のとき、既存の記録と違う項目
    record: dict = None  # accepted / duplicate のときの記録（duplicate は既存の記録）

    @property
    def ok(self):
        return self.status in OK_STATUSES

    def as_dict(self):
        return {"status": self.status, "record_id": self.record_id, "problems": self.problems,
                "differences": self.differences}


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="microseconds")


def record_id_for(source, session_id, utterance_id):
    """記録 ID。取り込み元・セッション ID・発言 ID だけから決まる（プロジェクト・本文は含めない：
    同じ発言を別のプロジェクトとして送り直したことを、同じ ID の内容の食い違いとして見つけるため）。"""
    key = json.dumps([source, session_id, utterance_id], ensure_ascii=False, separators=(",", ":"))
    return "pr" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def content_hash(content):
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def record_hash(record):
    """記録の全項目（record_sha256 以外）のハッシュ。本文だけでなく、プロジェクト・範囲・発言者・発言日時・受付日時の
    破損や不用意な編集を、点検（verify）で見つけるためのもの。

    **悪意のある改変を防ぐものではない**：記録を書き換えられる人は、ハッシュも計算し直して書き換えられる
    （鍵を使った署名ではなく、ハッシュを別の場所に控えてもいない）。
    """
    data = json.dumps([record.get(key) for key in HASHED_KEYS], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _unencodable(value):
    """UTF-8 で表せない文字（対にならないサロゲート）を含む文字列か。JSON の "\\ud800" などから入る。"""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return True
    return False


def record_path(store, record_id):
    return Path(store) / RECORDS_DIR / record_id[2:4] / f"{record_id}.json"


def _identifier_problem(name, value, required=True):
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip():
        return f"{name} が無いか、空の文字列です"
    if len(value) > MAX_ID_LENGTH:
        return f"{name} が長すぎます（{MAX_ID_LENGTH}文字まで）"
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        return f"{name} に制御文字があります"
    if value != value.strip():
        return f"{name} の前後に空白があります"
    return None


def _scope_of(entry, project, global_scope):
    """記録の範囲を (scope, project, problems) で返す。指定が無い・食い違うときは推測せず問題にする。

    entry の project / scope と、呼び出し側の指定（CLI の --project / --global）の両方があれば、一致しなければならない
    （プロジェクトの取り違えを、受付の時点で見つけるため）。
    """
    problems = []
    line_scope = entry.get("scope")
    line_project = entry.get("project")
    if line_scope is not None and line_scope not in SCOPES:
        problems.append(f"scope は {' / '.join(SCOPES)} のどれかです")
    if line_scope == SCOPE_GLOBAL and line_project is not None:
        problems.append("scope が global の記録に project があります")
    if project is not None and global_scope:
        problems.append("プロジェクトと全プロジェクト共通の両方が指定されています")
    if problems:
        return None, None, problems
    for name, value in (("project", line_project), ("指定されたプロジェクト", project)):
        if value is None:
            continue
        if not isinstance(value, str):
            problems.append(f"{name} が文字列ではありません")
            continue
        try:
            checked = project_from_env(value)
        except DecisionError as e:
            problems.append(str(e))
            continue
        if checked != value:
            problems.append(f"{name} が空か、前後に空白があります")
    if problems:
        return None, None, problems
    line_global = line_scope == SCOPE_GLOBAL
    if line_project is not None and project is not None and line_project != project:
        problems.append(f"記録のプロジェクト {line_project!r} と、指定されたプロジェクト {project!r} が違います")
    elif line_project is not None and global_scope:
        problems.append(f"記録のプロジェクト {line_project!r} と、全プロジェクト共通の指定が食い違います")
    elif line_global and project is not None:
        problems.append(f"全プロジェクト共通の記録に、プロジェクト {project!r} が指定されています")
    elif line_scope == SCOPE_PROJECT and global_scope:
        problems.append("プロジェクトの記録（scope が project）に、全プロジェクト共通の指定が食い違います")
    if problems:
        return None, None, problems
    if line_global or global_scope:
        return SCOPE_GLOBAL, None, []
    chosen = line_project if line_project is not None else project
    if chosen is None:
        return None, None, ["プロジェクトが指定されていません（project か、全プロジェクト共通の指定が必要です。推測しません）"]
    if line_scope == SCOPE_PROJECT or line_scope is None:
        return SCOPE_PROJECT, chosen, []
    return None, None, ["scope が不正です"]


def build_record(entry, project=None, global_scope=False, received_at=None):
    """受け付ける記録を作る。(記録, 問題のリスト)。問題があれば記録は None。

    entry: project / scope / source / session_id / utterance_id / speaker / speaker_id / uttered_at / content。
    本文は前後の空白も含めて、受け取ったまま保存する（d008）。
    """
    if not isinstance(entry, dict):
        return None, ["記録が JSON オブジェクトではありません"]
    problems = [f"知らない項目があります: {key!r}" for key in entry if key not in INPUT_KEYS]
    # UTF-8 で表せない文字は、保存もハッシュの計算もできない。ここで不正な記録として返す（例外にして後続の記録を止めない）
    unencodable = [name for name, value in list(entry.items()) + [("指定されたプロジェクト", project)]
                   if isinstance(value, str) and _unencodable(value)]
    unencodable += ["項目名" for key in entry if isinstance(key, str) and _unencodable(key)]
    if unencodable:
        names = ", ".join(repr(n) if _unencodable(n) else n for n in dict.fromkeys(unencodable))
        return None, problems + [f"UTF-8 で表せない文字（対にならないサロゲート）があります: {names}"]
    scope, chosen, scope_problems = _scope_of(entry, project, global_scope)
    problems += scope_problems
    for name in ("source", "session_id", "utterance_id"):
        problem = _identifier_problem(name, entry.get(name))
        if problem:
            problems.append(problem)
    problem = _identifier_problem("speaker_id", entry.get("speaker_id"), required=False)
    if problem:
        problems.append(problem)
    if entry.get("speaker") not in sources.SPEAKERS:
        problems.append(f"speaker は {' / '.join(sources.SPEAKERS)} のどれかです")
    if sources.parse_time(entry.get("uttered_at")) is None:
        problems.append("uttered_at がタイムゾーンつきの ISO 8601 の日時ではありません")
    content = entry.get("content")
    if not isinstance(content, str) or not content:
        problems.append("content が無いか、空です")
    elif len(content.encode("utf-8")) > MAX_CONTENT_BYTES:
        problems.append(f"content が長すぎます（{MAX_CONTENT_BYTES} バイトまで）")
    if problems:
        return None, problems
    record = {
        "format": FORMAT,
        "kind": KIND_UTTERANCE,
        "record_id": record_id_for(entry["source"], entry["session_id"], entry["utterance_id"]),
        "scope": scope,
        "project": chosen,
        "source": entry["source"],
        "session_id": entry["session_id"],
        "utterance_id": entry["utterance_id"],
        "speaker": entry["speaker"],
        "speaker_id": entry.get("speaker_id"),
        "uttered_at": entry["uttered_at"],
        "received_at": received_at or now_iso(),
        "content": content,
        "content_sha256": content_hash(content),
    }
    record["record_sha256"] = record_hash(record)
    return record, []


def _encode(record):
    return (json.dumps(record, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def record_problems(record, expected_id=None):
    """読み込んだ記録の形の問題（壊れた・書き換えられた記録を見つける）。"""
    if not isinstance(record, dict):
        return ["JSON オブジェクトではありません"]
    problems = []
    if record.get("format") != FORMAT:
        problems.append(f"format が {FORMAT} ではありません")
    if record.get("kind") != KIND_UTTERANCE:
        problems.append("kind が不正です")
    missing = [k for k in RECORD_KEYS if k not in record]
    if missing:
        problems.append(f"項目がありません: {', '.join(missing)}")
        return problems
    entry = {k: record[k] for k in INPUT_KEYS}
    rebuilt, entry_problems = build_record(entry, received_at=record["received_at"])
    problems += entry_problems
    if sources.parse_time(record.get("received_at")) is None:
        problems.append("received_at がタイムゾーンつきの ISO 8601 の日時ではありません")
    if rebuilt is not None and record["record_id"] != rebuilt["record_id"]:
        problems.append("record_id が、取り込み元・セッション ID・発言 ID から求めた値と違います")
    if isinstance(record.get("content"), str) and record.get("content_sha256") != content_hash(record["content"]):
        problems.append("content_sha256 が本文と一致しません（本文が変わった可能性があります）")
    try:
        expected_hash = record_hash(record)
    except (TypeError, ValueError):
        expected_hash = None
    if record.get("record_sha256") != expected_hash:
        problems.append("record_sha256 が記録の項目と一致しません（プロジェクト・発言者・日時などの項目が変わった可能性があります）")
    if expected_id is not None and record.get("record_id") != expected_id:
        problems.append("ファイル名と record_id が違います")
    return problems


def _read_record_file(path):
    """記録のファイルを読む。(記録, 問題, 壊れているか)。読めなければ (None, 理由, 壊れているか)。

    壊れているか：ファイルは読めたが JSON でない（真）／ファイルを読めなかった（偽。再実行で読めることがある）。
    """
    last = None
    for attempt in range(READ_RETRIES):
        try:
            raw = path.read_bytes()
            break
        except PermissionError as e:  # Windows: 置いた直後に別のプロセス（ウイルス対策など）が開いている
            last = e
            time.sleep(0.01 * (attempt + 1))
        except OSError as e:
            return None, f"読み込めません ({e})", False
    else:
        return None, f"読み込めません ({last})", False
    try:
        return json.loads(raw.decode("utf-8")), None, False
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        return None, f"JSON として読めません ({e})", True


def _compare(existing, record):
    if not isinstance(existing, dict):
        return list(COMPARED_KEYS)
    return [key for key in COMPARED_KEYS if existing.get(key) != record.get(key)]


def _publish_exclusive(temporary, final):
    """一時ファイルを、既にあれば失敗する形で記録のファイル名へ置く。既にあれば FileExistsError。"""
    if os.name == "nt":
        os.rename(temporary, final)  # Windows の rename は、置き先があれば FileExistsError（上書きしない）
    else:
        os.link(temporary, final)  # link は、置き先があれば FileExistsError
        _remove_quietly(temporary)  # 置けた後の一時ファイルの削除の失敗は、受付の結果を変えない（点検が残りを報告する）
        try:
            fd = os.open(final.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass


def _existing_result(path, record):
    existing, problem, broken = _read_record_file(path)
    if problem and not broken:
        return SubmitResult(STATUS_FAILED, record["record_id"], [f"受付済みの記録を確かめられません: {problem}"])
    # 壊れた記録（読めない・点検に通らない）を、正常な重複（受付済み）として扱わない。既存のファイルは変えない
    problems = [problem] if problem else record_problems(existing, expected_id=record["record_id"])
    if problems:
        return SubmitResult(STATUS_BROKEN, record["record_id"],
                            ["同じ発言 ID の受付済みの記録が壊れています（受付済みとして扱いません。既存のファイルは変えていません。"
                             "verify で確認してください）: " + "; ".join(problems)])
    differences = _compare(existing, record)
    if differences:
        return SubmitResult(STATUS_CONFLICT, record["record_id"],
                            ["同じ発言 ID で内容の違う記録が受付済みです（既存の記録は変えていません）"], differences)
    return SubmitResult(STATUS_DUPLICATE, record["record_id"], record=existing)


def submit(store, entry, project=None, global_scope=False, received_at=None, durable=True, _before_publish=None):
    """1件の発言を受け付け、SubmitResult を返す。AI は呼ばない。何度実行しても、1つの発言は1つの記録になる。

    durable が真なら、一時ファイルを fsync してから置く（電源断でも、置いた記録が空にならないように）。
    _before_publish はテストで異常終了を再現するための差し込み口。
    """
    record, problems = build_record(entry, project, global_scope, received_at)
    if problems:
        return SubmitResult(STATUS_INVALID, problems=problems)
    store = Path(store)
    final = record_path(store, record["record_id"])
    if final.exists():
        return _existing_result(final, record)
    temporary = store / TMP_DIR / f"{record['record_id']}.{os.getpid()}.{secrets.token_hex(4)}{TMP_SUFFIX}"
    try:
        temporary.parent.mkdir(parents=True, exist_ok=True)
        final.parent.mkdir(parents=True, exist_ok=True)
        with open(temporary, "xb") as f:
            f.write(_encode(record))
            f.flush()
            if durable:
                os.fsync(f.fileno())
        if _before_publish:
            _before_publish(temporary, final)
        _publish_exclusive(temporary, final)
    except FileExistsError:
        _remove_quietly(temporary)
        return _existing_result(final, record)
    except OSError as e:
        _remove_quietly(temporary)
        if final.exists():
            return _existing_result(final, record)
        return SubmitResult(STATUS_FAILED, record["record_id"], [f"保存できませんでした ({e})。再実行してください"])
    return SubmitResult(STATUS_ACCEPTED, record["record_id"], record=record)


def _remove_quietly(path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def submit_many(store, entries, project=None, global_scope=False, durable=True):
    """複数の発言を順に受け付ける。1件の失敗で止めない。結果のリストを返す（entries と同じ順）。"""
    return [submit(store, entry, project, global_scope, durable=durable) for entry in entries]


def read_jsonl_entries(path):
    """受付用の JSONL を読む。[(行番号, 項目 or None, 問題 or None)]。壊れた行も行番号つきで返す。"""
    rows = []
    text = Path(path).read_bytes().decode("utf-8-sig")
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            rows.append((number, json.loads(line), None))
        except json.JSONDecodeError as e:
            rows.append((number, None, f"JSON として読めません ({e.msg})"))
    return rows


# --- 会話原文（MVP19 の形式）からの取り込み ---


def conversation_entries(path):
    """会話原文の行を受付の項目にする。(項目のリスト, 取り込まない行の理由ごとの件数)。

    取り込むのは、出典の項目（発言 ID・セッション・発言者・発言日時・プロジェクト）がそろった MVP19 以降の行だけ。
    古い形式の行（出典の項目が無い）とプロジェクト未指定（null）の行は、推測で補わず取り込まない。
    """
    log = sources.read_conversation(path)
    if not log.readable:
        raise IntakeError(f"会話原文を読み込めません: {path} ({log.error or 'ファイルがありません'})")
    entries = []
    skipped = {}

    def skip(reason):
        skipped[reason] = skipped.get(reason, 0) + 1

    for problem in log.problems:
        if problem["kind"] in ("broken_json", "invalid_record"):
            skip("壊れた行")
    for record in log.records:
        if record.record_format != sources.RECORD_FORMAT:
            skip("古い形式（出典の項目なし）")
        elif record.problems:
            skip("出典の項目の形が不正")
        elif record.project is None:
            skip("プロジェクト未指定")
        else:
            entries.append({
                "project": record.project,
                "source": record.source,
                "session_id": record.session_id,
                "utterance_id": record.id,
                "speaker": record.speaker,
                "uttered_at": record.uttered_at,
                "content": record.content,
            })
            if record.speaker == sources.SPEAKER_USER and record.member_id:
                # MVP21: 対話の CLI では、利用者の入力の発言者は、その記録を作ったメンバー（ACM_MEMBER_ID）。申告であり、本人の証明ではない
                entries[-1]["speaker_id"] = record.member_id
    return entries, skipped


# --- 反映の記録と単一の確定処理 ---


class ProcessorLock(FileLock):
    """二次記憶への確定処理を1つに限るロック。OS のファイルロックなので、プロセスが異常終了すると外れる（locking.FileLock）。

    with ProcessorLock(store, "名前") as lock: ... で使う。別のプロセスが持っていれば ProcessorBusy。待たない。
    """

    def __init__(self, store, owner):
        self.store = Path(store)
        self.owner = owner
        super().__init__(self.store / LOCK_FILE)

    def acquire(self):
        try:
            return super().acquire()
        except LockBusy as e:
            raise ProcessorBusy(f"別の確定処理が動いています（{self.path}）") from e


@dataclass
class Reflections:
    by_record: dict = field(default_factory=dict)  # 記録 ID → 最初の反映の記録
    problems: list = field(default_factory=list)  # {"line", "detail"}
    duplicates: int = 0  # 同じ記録の反映の記録が複数（確定処理の再実行。最初のものを使う）


def read_reflections(store):
    """反映の記録を読む。壊れた行・書き込み途中の末尾は問題として報告し、その行は使わない（ファイルは変えない）。"""
    result = Reflections()
    path = Path(store) / REFLECTIONS_FILE
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except FileNotFoundError:
        return result
    except (OSError, UnicodeDecodeError) as e:
        raise IntakeError(f"反映の記録を読み込めません: {path} ({e})") from e
    if text and not text.endswith("\n"):
        result.problems.append({"line": text.count("\n") + 1, "detail": "書き込み途中の末尾（改行なし）"})
        text = text[: text.rfind("\n") + 1]
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            result.problems.append({"line": number, "detail": f"JSON として読めません ({e.msg})"})
            continue
        if not isinstance(row, dict) or row.get("format") != FORMAT or not isinstance(row.get("record_id"), str):
            result.problems.append({"line": number, "detail": "形式が不正です"})
            continue
        if row["record_id"] in result.by_record:
            result.duplicates += 1
            continue
        result.by_record[row["record_id"]] = row
    return result


def mark_reflected(store, lock, record_ids, processor, note=None, now=None):
    """二次記憶への反映が完了した記録を、反映の記録へ書く。ロック（ProcessorLock）を持つ確定処理だけが呼べる。

    反映済みの記録は飛ばす（再実行してよい）。受付に無い記録・壊れた記録（読めない・点検に通らない）は書かない。
    (書いた ID, 飛ばした ID, 無い ID, 壊れた ID) を返す。反映の記録には、そのときの記録の record_sha256 を書く
    （反映した後で記録の項目が変わったことを、verify が見つけられるように）。
    反映（二次記憶の整理）が終わってから呼ぶ。反映の途中で止まったときは、反映の記録が無いので未処理のまま残り、
    次の確定処理がもう一度反映する（反映は一次記憶から作り直せる処理にする前提。docs/mvp-20.md の 4）。
    """
    store = Path(store)
    if not isinstance(lock, ProcessorLock) or not lock.held or lock.store.resolve() != store.resolve():
        raise IntakeError("反映の記録は、この受付の確定処理のロックを持って書いてください")
    done = read_reflections(store).by_record
    written, skipped, missing, broken = [], [], [], []
    lines = []
    for record_id in dict.fromkeys(record_ids):
        if record_id in done:
            skipped.append(record_id)
            continue
        path = record_path(store, record_id)
        if not path.exists():
            missing.append(record_id)
            continue
        record, problem, _ = _read_record_file(path)
        if problem or record_problems(record, expected_id=record_id):
            broken.append(record_id)
            continue
        lines.append(json.dumps({"format": FORMAT, "event": "reflected", "record_id": record_id,
                                 "record_sha256": record["record_sha256"],
                                 "processor": processor, "reflected_at": now or now_iso(), "note": note},
                                ensure_ascii=False) + "\n")
        written.append(record_id)
    if lines:
        # 書き手はロックを持つ確定処理1つだけなので、追記の失敗時に元の長さへ戻しても、別の書き手の行は消えない
        append_text(store / REFLECTIONS_FILE, "".join(lines))
    return written, skipped, missing, broken


# --- 一覧と点検（読み取りだけ） ---


@dataclass
class Scan:
    records: list = field(default_factory=list)  # 正しく読めた記録
    problems: list = field(default_factory=list)  # {"path", "detail"}
    temporary: list = field(default_factory=list)  # 置く前に止まった一時ファイル {"path", "age_seconds"}


def scan(store, now=None):
    """受付のすべての記録を読む。壊れた記録は problems に入れ、records には入れない。ファイルは変えない。"""
    store = Path(store)
    result = Scan()
    root = store / RECORDS_DIR
    if root.is_dir():
        for shard in sorted(p for p in root.iterdir() if p.is_dir()):
            for path in sorted(shard.iterdir()):
                if not path.name.endswith(".json"):
                    result.problems.append({"path": str(path), "detail": "記録ではないファイルです"})
                    continue
                record, problem, _ = _read_record_file(path)
                if problem:
                    result.problems.append({"path": str(path), "detail": problem})
                    continue
                problems = record_problems(record, expected_id=path.stem)
                if path.parent.name != path.stem[2:4]:
                    problems.append("置き場所（ディレクトリ）が記録 ID と違います")
                if problems:
                    result.problems.append({"path": str(path), "detail": "; ".join(problems)})
                    continue
                result.records.append(record)
    tmp = store / TMP_DIR
    if tmp.is_dir():
        moment = now or time.time()
        for path in sorted(tmp.iterdir()):
            try:
                age = moment - path.stat().st_mtime
            except OSError:
                continue
            result.temporary.append({"path": str(path), "age_seconds": round(age, 1)})
    return result


def arrival_order(records):
    """受付の順（received_at、同時刻は記録 ID）。発言日時の順とは違うことがある。"""
    return sorted(records, key=lambda r: (sources.parse_time(r["received_at"]), r["record_id"]))


def utterance_order(records):
    """発言日時の順（同時刻はセッション・発言 ID）。"""
    return sorted(records, key=lambda r: (sources.parse_time(r["uttered_at"]), r["session_id"], r["utterance_id"]))


def in_scope(record, project=None, include_global=True):
    """project が None なら全記録。指定があれば、そのプロジェクトと（include_global なら）全プロジェクト共通の記録。"""
    if project is None:
        return True
    if record["scope"] == SCOPE_GLOBAL:
        return include_global
    return record["project"] == project


def pending(store, project=None, include_global=True):
    """未処理（受付済みで、反映の記録が無い）の記録を、受付の順で返す。(記録のリスト, Scan, Reflections)。"""
    found = scan(store)
    reflections = read_reflections(store)
    rows = [r for r in found.records if r["record_id"] not in reflections.by_record and in_scope(r, project, include_global)]
    return arrival_order(rows), found, reflections


def status(store, record_id):
    """1件の状態。not_found / broken / accepted（未処理）/ reflected。"""
    path = record_path(store, record_id)
    if not path.exists():
        return {"record_id": record_id, "status": "not_found"}
    record, problem, _ = _read_record_file(path)
    problems = [problem] if problem else record_problems(record, expected_id=record_id)
    if problems:
        return {"record_id": record_id, "status": "broken", "problems": problems}
    reflection = read_reflections(store).by_record.get(record_id)
    return {"record_id": record_id, "status": "reflected" if reflection else "accepted", "record": record,
            "reflection": reflection}


def verify(store):
    """受付の保存先を点検する（読み取りだけ）。記録の欠落・重複・破損と、反映の記録の不整合を報告する。"""
    found = scan(store)
    reflections = read_reflections(store)
    ids = [r["record_id"] for r in found.records]
    keys = [(r["source"], r["session_id"], r["utterance_id"]) for r in found.records]
    known = set(ids)
    errors = [{"kind": "broken_record", **p} for p in found.problems]
    errors += [{"kind": "broken_reflection", **p} for p in reflections.problems]
    errors += [{"kind": "reflection_without_record", "record_id": rid}
               for rid in reflections.by_record if rid not in known and not record_path(store, rid).exists()]
    # 反映した後で記録の項目が変わった（反映の記録に控えたハッシュと、いまの記録のハッシュが違う）
    by_id = {r["record_id"]: r for r in found.records}
    errors += [{"kind": "reflection_mismatch", "record_id": rid,
                "detail": "反映したときの記録と、いまの記録の record_sha256 が違います"}
               for rid, row in reflections.by_record.items()
               if rid in by_id and row.get("record_sha256") is not None and row["record_sha256"] != by_id[rid]["record_sha256"]]
    if len(set(keys)) != len(keys):
        errors.append({"kind": "duplicate_key", "detail": f"同じ発言の記録が {len(keys) - len(set(keys))} 件重複しています"})
    sessions = verify_sessions(store)
    by_project = {}
    for r in found.records:
        name = "(全プロジェクト共通)" if r["scope"] == SCOPE_GLOBAL else r["project"]
        by_project[name] = by_project.get(name, 0) + 1
    return {
        "records": len(found.records),
        "reflected": sum(1 for rid in ids if rid in reflections.by_record),
        "pending": sum(1 for rid in ids if rid not in reflections.by_record),
        "by_project": dict(sorted(by_project.items())),
        "duplicate_reflections": reflections.duplicates,
        "temporary_files": found.temporary,
        "sessions": sessions["sessions"],
        "session_events": sessions["events"],
        "errors": errors + sessions["errors"],
    }


# --- セッションのイベントの受付（MVP22） ---
#
# 一次記憶の共通イベント（events.py。format 2）のセッションのファイルを、そのまま受け付ける。発言1件ごとの記録（format 1）へは
# 変換しない（イベントの ID・ハッシュ・前後のつながりを保つため。import-conversation の記録の形も変えない）。
# 本文を除いた形（redacted）・位置とハッシュだけの形（stub）のイベントを含むファイルも受け付ける（共有しない情報を除いた
# ファイルでも、出典と整合性を確かめられる）。
#
#   <受付>/sessions/<origin_id>/<session_id>/<最初の seq>-<最後の seq>.<内容のハッシュ>.jsonl   受け付けた分（書き換えない）
#   <受付>/sessions/receipts.jsonl                                                           受付の記録（受付日時。追記だけ）
#
# 受付日時（received_at）は、受け取った側の記録で、イベントそのものには書き足さない。
# ファイルは、セッションの最初（seq 1）からの続きであること。同じファイルを何度受け付けても、増えた分だけが保存される。
# 受付済みのイベントと同じ番号で内容（event_sha256）の違うイベントを含むファイルは、全体を受け付けない（既存の記録は変えない）。

SESSIONS_DIR = "sessions"
RECEIPTS_FILE = "receipts.jsonl"
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}")
FORM_RANK = {primary.FORM_STUB: 0, primary.FORM_REDACTED: 1, primary.FORM_FULL: 2}


def _session_folder(store, origin_id, session_id):
    return Path(store) / SESSIONS_DIR / origin_id / session_id


def _read_segments(folder):
    """受付済みの分を読み、番号ごとに、最も情報の多い形のイベントを返す。({seq: event}, 問題, [ファイル名])。"""
    by_seq, problems, names = {}, [], []
    if not folder.is_dir():
        return by_seq, problems, names
    for path in sorted(folder.glob("*.jsonl")):
        names.append(path.name)
        try:
            raw = path.read_bytes()
        except OSError as e:
            problems.append({"path": str(path), "detail": f"読み込めません ({e})"})
            continue
        if hashlib.sha256(raw).hexdigest()[:16] != path.name.split(".")[-2]:
            problems.append({"path": str(path), "detail": "内容が、ファイル名のハッシュと一致しません"})
            continue
        for line in raw.decode("utf-8").splitlines():
            event = json.loads(line)
            known = by_seq.get(event["seq"])
            if known is not None and known["event_sha256"] != event["event_sha256"]:
                problems.append({"path": str(path), "detail": f"seq {event['seq']} に、内容の違うイベントが受け付けられています"})
            elif known is None or FORM_RANK[primary.form_of(event)] > FORM_RANK[primary.form_of(known)]:
                by_seq[event["seq"]] = event
    return by_seq, problems, names


def _read_receipts(store, problems=None):
    """受付の記録を読む。読めないファイル・読めない行は、problems（リスト）に残す（無い行として、黙って飛ばさない）。"""
    path = Path(store) / SESSIONS_DIR / RECEIPTS_FILE
    read = primary.read_jsonl_rows(path)
    if problems is not None:
        if read["state"] == primary.STATE_UNREADABLE:
            problems.append({"kind": "receipts_unreadable", "session": str(path), "detail": f"受付の記録を読み込めません（{read['error']}）"})
        for number in [*read["broken"], *read["torn"]]:
            problems.append({"kind": "receipts_broken_line", "session": str(path),
                             "detail": f"受付の記録の {number} 行目が読めません"})
    rows = {}
    for number, row in read["rows"]:
        if isinstance(row.get("segment"), str):
            rows.setdefault(row["segment"], row)
        elif problems is not None:
            problems.append({"kind": "receipts_broken_line", "session": str(path),
                             "detail": f"受付の記録の {number} 行目の形が不正です"})
    return rows


def _ensure_receipts(store, folder, names, received_at=None):
    """受付の記録が無い分（置いた直後に止まった分）に、受付の記録を足す。"""
    problems = []
    receipts = _read_receipts(store, problems)
    if any(p["kind"] == "receipts_unreadable" for p in problems):
        # 読めない受付の記録を、空として扱って書き足さない
        raise OSError(problems[0]["detail"])
    for name in names:
        key = f"{folder.parent.name}/{folder.name}/{name}"
        if key not in receipts:
            append_text(Path(store) / SESSIONS_DIR / RECEIPTS_FILE,
                        json.dumps({"segment": key, "received_at": received_at or now_iso()}, ensure_ascii=False) + "\n")


def submit_session(store, path, received_at=None, durable=True):
    """セッションのイベントのファイルを受け付ける。AI は呼ばない。何度実行しても、同じイベントは1度だけ保存される。

    返す dict: status（accepted / duplicate / conflict / invalid / failed）、origin_id、session_id、
    events（ファイルのイベント数）、new（今回保存した数）、problems。
    """
    result = {"status": STATUS_INVALID, "origin_id": None, "session_id": None, "events": 0, "new": 0, "problems": []}
    try:
        raw = Path(path).read_bytes()
    except OSError as e:
        return {**result, "status": STATUS_FAILED, "problems": [f"読み込めません ({e})"]}
    read = primary.parse_session(raw, str(path))
    result.update(origin_id=read.origin_id, session_id=read.session_id, events=len(read.events))
    problems = [p["detail"] for p in read.problems]
    if read.tail:
        problems.append("末尾に、書き込み途中の断片があります（終わっていないファイルは受け付けません）")
    if not read.events:
        problems.append("イベントがありません")
    elif not (SAFE_NAME.fullmatch(read.origin_id) and SAFE_NAME.fullmatch(read.session_id)):
        problems.append("origin_id・session_id に、ファイル名にできない文字があります")
    if problems:
        return {**result, "problems": problems}
    folder = _session_folder(store, read.origin_id, read.session_id)
    known, broken, names = _read_segments(folder)
    if broken:
        return {**result, "status": STATUS_BROKEN, "problems": [p["detail"] for p in broken]}
    conflicts = [e["seq"] for e in read.events if e["seq"] in known and known[e["seq"]]["event_sha256"] != e["event_sha256"]]
    if conflicts:
        return {**result, "status": STATUS_CONFLICT,
                "problems": [f"受付済みのイベントと内容の違うイベントがあります（seq {conflicts[0]} ほか {len(conflicts) - 1} 件。"
                             "既存の記録は変えていません）"]}
    fresh = [e for e in read.events
             if e["seq"] not in known or FORM_RANK[primary.form_of(e)] > FORM_RANK[primary.form_of(known[e["seq"]])]]
    try:
        if fresh:
            data = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in fresh).encode("utf-8")
            name = f"{fresh[0]['seq']:08d}-{fresh[-1]['seq']:08d}.{hashlib.sha256(data).hexdigest()[:16]}.jsonl"
            final = folder / name
            temporary = Path(store) / TMP_DIR / f"{name}.{os.getpid()}.{secrets.token_hex(4)}{TMP_SUFFIX}"
            temporary.parent.mkdir(parents=True, exist_ok=True)
            folder.mkdir(parents=True, exist_ok=True)
            with open(temporary, "xb") as f:
                f.write(data)
                f.flush()
                if durable:
                    os.fsync(f.fileno())
            try:
                _publish_exclusive(temporary, final)
            except FileExistsError:
                _remove_quietly(temporary)  # 同じ内容の分を、別のプロセスが先に置いた
            names = [*names, name]
        _ensure_receipts(store, folder, names, received_at)
    except OSError as e:
        return {**result, "status": STATUS_FAILED, "problems": [f"保存できませんでした ({e})。再実行してください"]}
    return {**result, "status": STATUS_ACCEPTED if fresh else STATUS_DUPLICATE, "new": len(fresh)}


def read_session_events(store, origin_id, session_id):
    """受け付けたセッションのイベント（番号の順。番号ごとに、最も情報の多い形）と、問題を返す。"""
    known, problems, _ = _read_segments(_session_folder(store, origin_id, session_id))
    events = [known[seq] for seq in sorted(known)]
    text = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events).encode("utf-8")
    problems = problems + [{"detail": p["detail"]} for p in primary.parse_session(text).problems]
    return events, problems


def verify_sessions(store):
    """受け付けたセッションのイベントを点検する（読み取りだけ）。"""
    root = Path(store) / SESSIONS_DIR
    report = {"sessions": 0, "events": 0, "errors": []}
    receipts = _read_receipts(store, report["errors"])
    for folder in sorted(p for p in root.glob("*/*") if p.is_dir()):
        events, problems = read_session_events(store, folder.parent.name, folder.name)
        report["sessions"] += 1
        report["events"] += len(events)
        where = f"{folder.parent.name}/{folder.name}"
        report["errors"] += [{"kind": "broken_session", "session": where, **p} for p in problems]
        report["errors"] += [{"kind": "segment_without_receipt", "session": where, "detail": path.name}
                             for path in sorted(folder.glob("*.jsonl")) if f"{where}/{path.name}" not in receipts]
    return report


# --- CLI ---


def _entry_from_args(args):
    if args.content is not None:
        content = args.content
    elif args.content_file:
        content = Path(args.content_file).read_bytes().decode("utf-8-sig")
    else:
        content = sys.stdin.buffer.read().decode("utf-8-sig")
    entry = {"source": args.source, "session_id": args.session_id, "utterance_id": args.utterance_id,
             "speaker": args.speaker, "uttered_at": args.uttered_at, "content": content}
    if args.speaker_id is not None:
        entry["speaker_id"] = args.speaker_id
    return entry


def _summary(results):
    counts = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    return counts


def _emit(out, data, as_json, text):
    if as_json:
        out.write(json.dumps(data, ensure_ascii=False, indent=1) + "\n")
    else:
        out.write(text + "\n")


def main(argv=None, out=None):
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="acm-intake", description="一次記憶の受付（MVP20）。AI を呼ばない")
    parser.add_argument("--store", default=os.environ.get("ACM_INTAKE_DIR"),
                        help="受付のディレクトリ（必須。環境変数 ACM_INTAKE_DIR でも指定できる）")
    commands = parser.add_subparsers(dest="command", required=True)

    def scope_options(command):
        group = command.add_mutually_exclusive_group()
        group.add_argument("--project", help="プロジェクト名（記録にプロジェクトがあれば、一致しなければ受け付けない）")
        group.add_argument("--global", dest="global_scope", action="store_true", help="全プロジェクト共通の記録として受け付ける")

    one = commands.add_parser("submit", help="1件の発言を受け付ける")
    scope_options(one)
    one.add_argument("--source", required=True)
    one.add_argument("--session-id", required=True)
    one.add_argument("--utterance-id", required=True)
    one.add_argument("--speaker", required=True, choices=sources.SPEAKERS)
    one.add_argument("--speaker-id")
    one.add_argument("--uttered-at", required=True, help="タイムゾーンつきの ISO 8601")
    body = one.add_mutually_exclusive_group()
    body.add_argument("--content")
    body.add_argument("--content-file")
    one.add_argument("--json", action="store_true")
    many = commands.add_parser("submit-file", help="JSONL の各行を1件ずつ受け付ける（再実行してよい）")
    scope_options(many)
    many.add_argument("file")
    many.add_argument("--json", action="store_true")
    conv = commands.add_parser("import-conversation", help="会話原文（MVP19 以降の行）を受け付ける（再実行してよい）")
    conv.add_argument("file")
    conv.add_argument("--json", action="store_true")
    sess = commands.add_parser("import-session", help="一次記憶のイベントのセッションのファイルを受け付ける（再実行してよい）")
    sess.add_argument("file")
    sess.add_argument("--json", action="store_true")
    pend = commands.add_parser("pending", help="未処理（反映の記録が無い）の記録を受付の順に示す")
    pend.add_argument("--project")
    pend.add_argument("--no-global", action="store_true", help="全プロジェクト共通の記録を含めない")
    pend.add_argument("--limit", type=int, default=20)
    pend.add_argument("--json", action="store_true")
    stat = commands.add_parser("status", help="1件の状態（未処理・反映済み）")
    stat.add_argument("record_id")
    ver = commands.add_parser("verify", help="記録の欠落・重複・破損を点検する（読み取りだけ）")
    ver.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not args.store:
        parser.error("--store（または環境変数 ACM_INTAKE_DIR）で受付のディレクトリを指定してください")
    store = Path(args.store)

    if args.command == "submit":
        result = submit(store, _entry_from_args(args), args.project, args.global_scope)
        _emit(out, result.as_dict(), args.json, f"{result.status} {result.record_id or ''} {'; '.join(result.problems)}".strip())
        return 0 if result.ok else 1
    if args.command in ("submit-file", "import-conversation"):
        if args.command == "submit-file":
            rows = read_jsonl_entries(args.file)
            results = []
            for number, entry, problem in rows:
                result = SubmitResult(STATUS_INVALID, problems=[problem]) if problem else submit(
                    store, entry, args.project, args.global_scope)
                results.append((number, result))
            skipped = {}
        else:
            entries, skipped = conversation_entries(args.file)
            results = [(None, submit(store, entry)) for entry in entries]
        counts = _summary([r for _, r in results])
        failures = [{"line": n, **r.as_dict()} for n, r in results if not r.ok]
        data = {"counts": counts, "skipped": skipped, "failures": failures}
        lines = [f"{k}: {v}" for k, v in sorted(counts.items())] + [f"取り込まない行（{k}）: {v}" for k, v in skipped.items()]
        lines += [f"失敗 {f['line'] or ''} {f['status']} {'; '.join(f['problems'])}" for f in failures[:20]]
        _emit(out, data, args.json, "\n".join(lines) or "記録はありません")
        return 0 if not failures else 1
    if args.command == "import-session":
        result = submit_session(store, args.file)
        _emit(out, result, args.json,
              f"{result['status']} {result['origin_id'] or ''}/{result['session_id'] or ''} "
              f"イベント {result['events']} 件（新しく保存 {result['new']} 件） {'; '.join(result['problems'])}".strip())
        return 0 if result["status"] in OK_STATUSES else 1
    if args.command == "pending":
        rows, found, reflections = pending(store, args.project, not args.no_global)
        data = {"pending": len(rows), "shown": rows[: args.limit], "broken_records": len(found.problems),
                "broken_reflections": len(reflections.problems)}
        lines = [f"未処理 {len(rows)} 件（受付の順）"]
        for r in rows[: args.limit]:
            where = "(全プロジェクト共通)" if r["scope"] == SCOPE_GLOBAL else r["project"]
            lines.append(f"- {r['record_id']} {where} {r['source']}/{r['session_id']}/{r['utterance_id']} "
                         f"受付 {r['received_at']} 発言 {r['uttered_at']}")
        if found.problems or reflections.problems:
            lines.append(f"[注意] 読めない記録 {len(found.problems)} 件・反映の記録の問題 {len(reflections.problems)} 件"
                         "があります（verify で確認してください。未処理の件数に含めていません）")
        _emit(out, data, args.json, "\n".join(lines))
        return 1 if found.problems or reflections.problems else 0
    if args.command == "status":
        data = status(store, args.record_id)
        out.write(json.dumps(data, ensure_ascii=False, indent=1) + "\n")
        return 0 if data["status"] in ("accepted", "reflected") else 1
    report = verify(store)
    text = [f"記録 {report['records']} 件（反映済み {report['reflected']}・未処理 {report['pending']}）",
            f"プロジェクトごと: {report['by_project']}",
            f"置く前に止まった一時ファイル: {len(report['temporary_files'])} 件",
            f"セッションのイベント: {report['sessions']} セッション・{report['session_events']} 件",
            f"不整合: {len(report['errors'])} 件"]
    text += [f"- {e['kind']}: {e.get('path') or e.get('record_id') or ''} {e.get('detail', '')}".rstrip()
             for e in report["errors"][:50]]
    _emit(out, report, args.json, "\n".join(text))
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
