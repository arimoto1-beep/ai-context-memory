"""会話原文（原始記録）の出典の情報（MVP19）。

会話原文（conversation.jsonl）の1行は、これまで {"role", "content"}（と確認・取り消しの項目）だけだった。
MVP19 から、新しく書く行に次の項目を足す。既存の行は書き換えない。

- id: 発言 ID。セッション ID と、セッション内の行の通し番号から作る（例 20261216T221500-3f9a2b1c4d5e.0003）
- session_id: 対話の起動ごとの ID（起動時刻とランダムな値。推測した値ではない）
- turn: そのセッションで受け付けた入力の番号（1から。確認の質問など、入力に続いて表示した行も同じ番号）
- seq: セッション内の行の通し番号（1から）
- speaker: 発言者。user（利用者の入力）/ assistant（回答 AI の応答）/ system（CLI が表示した確認の質問・承認の問い合わせなど。
  文面に AI が提案した質問を含むことがある）。role は回答 AI へ渡す形（user / assistant）で、これまでと同じ
- uttered_at: 発言日時。user は入力を受け付けた日時、assistant は応答を受け取った日時、system は表示した日時
- recorded_at: この行を会話原文へ書いた日時
- project: そのセッションのプロジェクト（利用者が ACM_PROJECT で指定したもの。未指定は null。推測しない）
- source: 取り込み元（対話の CLI は cli）
- record_format: 2
- member_id（MVP21）: その記録を作ったメンバーの ID（利用者が ACM_MEMBER_ID で設定したもの。未設定は null）。
  記憶の所属（どのメンバーの記録か）の基盤。Git のユーザー情報などから推測しない。MVP21 より前の行には項目が無い（不明）。
  発言者（speaker）は役割で、member_id は記録の持ち主。対話の CLI では、利用者の入力の発言者は member_id のメンバーである

日時はどれも ISO 8601 の UTC からの差つき（+09:00 など）で、タイムゾーンを含む。
**現実の出来事の時期（「来月引っ越す」の来月など）は、会話原文の項目にしない。** 発言の本文にあるだけで、
解釈は記憶の側（判断の effective_text など）の役目。発言日時・記録日時を、出来事の時期として扱わない。

読み込み（read_conversation）は、古い形式の行も読む。古い行の発言 ID・日時・セッション・プロジェクト・取り込み元は
「不明」（None）のままにし、ファイルの中の位置（行番号）や前後の行から推測して補わない。
行番号は、ファイルの中の位置を示すだけで、安定した ID ではない（ファイルが変われば変わる）。
"""

import json
import re
import secrets
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta

RECORD_FORMAT = 2
SPEAKER_USER = "user"
SPEAKER_ASSISTANT = "assistant"
SPEAKER_SYSTEM = "system"
SPEAKERS = (SPEAKER_USER, SPEAKER_ASSISTANT, SPEAKER_SYSTEM)
SOURCE_CLI = "cli"
ROLES = ("user", "assistant")
# 新しい形式の行が持つ出典の項目
METADATA_KEYS = (
    "id",
    "session_id",
    "turn",
    "seq",
    "speaker",
    "uttered_at",
    "recorded_at",
    "project",
    "source",
    "record_format",
    "member_id",  # MVP21。任意（MVP20 までの形式 2 の行には無い）
)

# メンバー ID の形（MVP21）。共有するときにファイル名の一部になりうるので、英数字と . _ - だけ
MEMBER_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


class MemberIdError(ValueError):
    """メンバー ID の形が不正。メッセージはそのままユーザーに表示できる。"""


def member_id_from_env(value):
    """環境変数などから得たメンバー ID を検証して返す。空なら None（未設定）。推測で補わない。"""
    if value is None or not value.strip():
        return None
    name = value.strip()
    if not MEMBER_ID_PATTERN.fullmatch(name):
        raise MemberIdError(
            f"メンバー ID が不正です（英数字で始まり、英数字と . _ - だけの 64 文字以内）: {name!r}"
        )
    return name

# 根拠の候補の分類（発言 ID が無い記憶の根拠を、本文の一致で探したとき）
MATCH_NONE = "none"  # 根拠の文を含む発言が無い
MATCH_UNIQUE = "unique"  # 1行だけ（候補。推測で、確定ではない）
MATCH_SAME_TEXT = "same_text"  # 同じ本文の発言が複数あり、どれかを特定できない
MATCH_MULTIPLE = "multiple"  # 本文の違う複数の発言が根拠の文を含む
MATCH_KINDS = (MATCH_NONE, MATCH_UNIQUE, MATCH_SAME_TEXT, MATCH_MULTIPLE)


def new_session_id(now=None):
    """対話の起動ごとの ID。起動時刻（読みやすさのため）とランダムな値（重複しないため）。"""
    moment = (now or datetime.now().astimezone()).strftime("%Y%m%dT%H%M%S")
    return f"{moment}-{secrets.token_hex(6)}"


def now_iso():
    """会話原文の日時（発言日時・記録日時）。記憶の更新日時（structured_memory.timestamp_now）とは別に取る。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def utterance_id(session_id, seq):
    return f"{session_id}.{seq:04d}"


def parse_time(value):
    """タイムゾーンつきの ISO 8601 の日時なら datetime、そうでなければ None。"""
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else None


def parse_moment(text):
    """利用者が指定した日時（2026-12-19 か 2026-12-19T10:30）。日付だけなら、その日の終わり。時差が無ければ、この PC の時刻とみなす。

    読めなければ ValueError。記録の中の日時には使わない（時差の無い記録を、推測で読まないため）。
    """
    moment = datetime.fromisoformat(text)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        moment += timedelta(days=1, microseconds=-1)
    return moment if moment.tzinfo else moment.astimezone()


def normalize_text(text):
    """本文の比較用。全角・半角と大文字小文字、空白の連続だけをそろえる（意味の比較はしない）。"""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


@dataclass
class ConversationRecord:
    """会話原文の1行。古い形式の行では、出典の項目は None（不明）。"""

    line: int  # ファイルの中の行番号（位置を示すだけで、ID ではない）
    role: str
    content: str
    record_format: int  # 1（古い形式。出典の項目なし）/ 2
    id: str = None
    session_id: str = None
    turn: int = None
    seq: int = None
    speaker: str = None
    uttered_at: str = None
    recorded_at: str = None
    project: str = None
    project_known: bool = False  # project の項目があったか（null は「未指定」、項目なしは「不明」）
    source: str = None
    member_id: str = None  # MVP21。記録を作ったメンバー（未設定・不明は None）
    member_known: bool = False  # member_id の項目があったか（null は「未設定」、項目なしは「不明」）
    extra: dict = field(default_factory=dict)  # 確認・取り消しの項目など
    problems: list = field(default_factory=list)  # 出典の項目の形の問題

    @property
    def effective_speaker(self):
        """発言者。新しい形式では speaker、古い形式では role から（user は利用者、assistant は不明確なので None）。"""
        if self.speaker:
            return self.speaker
        return SPEAKER_USER if self.role == "user" else None


@dataclass
class ConversationLog:
    path: str
    exists: bool = True
    error: str = None  # ファイル全体を読めなかった理由
    records: list = field(default_factory=list)
    problems: list = field(default_factory=list)  # 行ごとの問題 {"line", "kind", "detail"}
    incomplete_tail: bool = False  # 最後の行に改行が無い（書き込み途中の可能性）

    @property
    def readable(self):
        return self.exists and self.error is None

    def by_id(self):
        """発言 ID → 行のリスト（重複があれば複数）。"""
        index = {}
        for record in self.records:
            if record.id:
                index.setdefault(record.id, []).append(record)
        return index


def stamp(entry, *, session_id, seq, turn, speaker, uttered_at, recorded_at, project, source=SOURCE_CLI, member_id=None):
    """会話原文へ書く1行に、出典の項目を足した新しい辞書を返す。entry（role / content など）は変えない。

    member_id（MVP21）は常に書く（未設定は null）。項目の無い行（MVP20 まで）は「不明」として区別する。
    """
    return {
        **entry,
        "id": utterance_id(session_id, seq),
        "session_id": session_id,
        "turn": turn,
        "seq": seq,
        "speaker": speaker,
        "uttered_at": uttered_at,
        "recorded_at": recorded_at,
        "project": project,
        "source": source,
        "record_format": RECORD_FORMAT,
        "member_id": member_id,
    }


def _metadata_problems(data):
    problems = []
    if not (isinstance(data.get("id"), str) and data["id"].strip()):
        problems.append("id が無いか文字列ではありません")
    if not (isinstance(data.get("session_id"), str) and data["session_id"].strip()):
        problems.append("session_id が無いか文字列ではありません")
    for name, minimum in (("turn", 0), ("seq", 1)):
        value = data.get(name)
        if not (isinstance(value, int) and not isinstance(value, bool) and value >= minimum):
            problems.append(f"{name} が {minimum} 以上の整数ではありません")
    if data.get("speaker") not in SPEAKERS:
        problems.append(f"speaker が {' / '.join(SPEAKERS)} のどれでもありません")
    for name in ("uttered_at", "recorded_at"):
        if parse_time(data.get(name)) is None:
            problems.append(f"{name} がタイムゾーンつきの ISO 8601 の日時ではありません")
    if "project" not in data:
        problems.append("project の項目がありません")
    elif data["project"] is not None and not isinstance(data["project"], str):
        problems.append("project が文字列か null ではありません")
    if not (isinstance(data.get("source"), str) and data["source"].strip()):
        problems.append("source が無いか文字列ではありません")
    if "member_id" in data and data["member_id"] is not None and not (
        isinstance(data["member_id"], str) and MEMBER_ID_PATTERN.fullmatch(data["member_id"])
    ):
        problems.append("member_id が null か、正しい形のメンバー ID ではありません")
    if data.get("speaker") == SPEAKER_USER and data.get("role") != "user":
        problems.append("speaker が user なのに role が user ではありません")
    if data.get("speaker") in (SPEAKER_ASSISTANT, SPEAKER_SYSTEM) and data.get("role") != "assistant":
        problems.append("speaker が assistant / system なのに role が assistant ではありません")
    return problems


def parse_record(data, line):
    """JSON の1行を ConversationRecord にする。role / content が無ければ None（呼び出し側で行の問題にする）。"""
    if not isinstance(data, dict) or data.get("role") not in ROLES or not isinstance(data.get("content"), str):
        return None
    extra = {k: v for k, v in data.items() if k not in METADATA_KEYS and k not in ("role", "content")}
    if "record_format" not in data and not any(k in data for k in METADATA_KEYS):
        return ConversationRecord(line=line, role=data["role"], content=data["content"], record_format=1, extra=extra)
    problems = _metadata_problems(data)
    if data.get("record_format") != RECORD_FORMAT:
        problems.append(f"record_format が {RECORD_FORMAT} ではありません")

    def text(name):
        value = data.get(name)
        return value if isinstance(value, str) and value.strip() else None

    def number(name):
        value = data.get(name)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    return ConversationRecord(
        line=line,
        role=data["role"],
        content=data["content"],
        record_format=RECORD_FORMAT,
        id=text("id"),
        session_id=text("session_id"),
        turn=number("turn"),
        seq=number("seq"),
        speaker=data.get("speaker") if data.get("speaker") in SPEAKERS else None,
        # 形の正しくない日時は使わない（推測して直さない）
        uttered_at=data.get("uttered_at") if parse_time(data.get("uttered_at")) else None,
        recorded_at=data.get("recorded_at") if parse_time(data.get("recorded_at")) else None,
        project=data.get("project") if isinstance(data.get("project"), str) else None,
        project_known="project" in data and (data["project"] is None or isinstance(data["project"], str)),
        source=text("source"),
        member_id=data.get("member_id") if isinstance(data.get("member_id"), str)
        and MEMBER_ID_PATTERN.fullmatch(data["member_id"]) else None,
        member_known="member_id" in data and (
            data["member_id"] is None or (isinstance(data["member_id"], str) and bool(MEMBER_ID_PATTERN.fullmatch(data["member_id"])))
        ),
        extra=extra,
        problems=problems,
    )


def read_conversation(path):
    """会話原文を読み、ConversationLog を返す。ファイルを書き換えない。

    load_history（回答 AI へ渡す読み込み）と違い、読めない行があっても止まらず、行の問題として記録して続ける（点検用）。
    """
    log = ConversationLog(path=str(path))
    try:
        raw = open(path, "rb").read()
    except FileNotFoundError:
        log.exists = False
        return log
    except OSError as e:
        log.error = f"読み込めませんでした ({e})"
        return log
    log.incomplete_tail = bool(raw) and not raw.endswith(b"\n")
    # 行ごとに読む：書き込みの途中で止まった行（文字の途中で切れた行）が1つあっても、ほかの行を読めないことにしない。
    # 読めない行は、行の問題として残す（無い行として扱わない）
    for number, chunk in enumerate(raw.split(b"\n"), start=1):
        if not chunk.strip():
            continue
        try:
            line = chunk.decode("utf-8-sig" if number == 1 else "utf-8")
        except UnicodeDecodeError as e:
            log.problems.append({"line": number, "kind": "broken_utf8", "detail": f"UTF-8 として読めません ({e.reason})"})
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as e:
            log.problems.append({"line": number, "kind": "broken_json", "detail": e.msg})
            continue
        record = parse_record(data, number)
        if record is None:
            log.problems.append({"line": number, "kind": "invalid_record", "detail": "role / content の形が不正です"})
            continue
        for problem in record.problems:
            log.problems.append({"line": number, "kind": "invalid_metadata", "detail": problem})
        log.records.append(record)
    return log


def find_candidates(records, quote, speaker=SPEAKER_USER):
    """根拠の文（quote）をそのまま含む発言を探し、(分類, 候補の行のリスト) を返す。推測で確定しない。

    比較は normalize_text（全角・半角、大文字小文字、空白）だけをそろえた部分一致。speaker が None なら発言者を問わない。
    """
    needle = normalize_text(quote or "")
    if not needle:
        return MATCH_NONE, []
    found = [
        r
        for r in records
        if (speaker is None or r.effective_speaker == speaker) and needle in normalize_text(r.content)
    ]
    if not found:
        return MATCH_NONE, []
    if len(found) == 1:
        return MATCH_UNIQUE, found
    if len({normalize_text(r.content) for r in found}) == 1:
        return MATCH_SAME_TEXT, found
    return MATCH_MULTIPLE, found
