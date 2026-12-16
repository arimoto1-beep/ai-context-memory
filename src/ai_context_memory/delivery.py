"""開発AIの文脈に届いている、最新の判断の記録（ACM-CONTEXT ブロック）を探す（MVP18）。読み取り専用。

UserPromptSubmit フック（`acm-context context --hook --on-prompt`）が、記録を渡し直すかを決めるために使う。
フックの入力（stdin の JSON）にある transcript_path（Claude Code のセッション記録）と prompt_id から、
「いま送られたプロンプトから会話をさかのぼって、開発AIの文脈にある最新のブロック」を求める。

- 会話は、各行の uuid と parentUuid でつながる。会話の末尾から parentUuid をたどった行だけが、開発AIの文脈にある
  （巻き戻し・分岐で捨てられた行はたどらない）。/compact の区切り（compact_boundary）は parentUuid が無いので、
  そこで止まる（要約より前の記録は文脈に残らない）
- 会話の末尾：今のプロンプトの行（promptId が一致する user の行）が書かれていればそこから。UserPromptSubmit の
  時点ではまだ書かれていない（Claude Code 2.1.348 で確認）ので、そのときは、ファイルの中で最も後にある
  「会話の行（uuid のある行。サブエージェントの行は除く）」か「last-prompt の行の leafUuid」から。
  last-prompt は毎ターン書かれるとは限らない（実測：失敗のブロックを返したターンの後に書かれなかった）ので、
  それだけには頼らない
- 末尾より後に壊れた行（JSON として読めない行）があるときは、末尾を特定できないので「確認できない」にする
  （壊れた行が本当の末尾だった可能性がある）
- そのうち、SessionStart か UserPromptSubmit のフック出力（attachment.type=hook_success）で、そのフックの
  コマンドが忘れないAIの取得コマンド（context_cli の --hook）であるものにある ACM-CONTEXT ブロックを、新しい順に
  探す。ツールの結果・利用者の発言・ほかのフック（同じイベントのものも）の出力に書かれたブロックは数えない。
  フックのコマンドが記録に無いときも数えない（形が変わったときは、記録の全体を渡す側に倒れる）
- 確かめられないとき（記録が無い・読めない・形が分からない・連なりが途切れている）は「確認できない」を返す。
  呼び出し側はそのとき記録の全体を渡し直す（届いていると推測しない）

ファイルは書かない。セッション記録は Claude Code の内部の形式で、公式には文書化されていない
（Claude Code 2.1.348 で確認）。形が変わって読めなくなったときは「確認できない」になり、記録の全体を毎回渡す側に倒れる。
"""

import json
import os
import re

# 結果
FOUND = "found"  # 文脈にある最新のブロックを見つけた
NO_BLOCK = "no_block"  # 確かめられたが、文脈にブロックは無い（新しいセッション・/compact の後など）
UNVERIFIABLE = "unverifiable"  # 確かめられない

HOOK_EVENTS = ("SessionStart", "UserPromptSubmit")
# 忘れないAIの取得コマンドを示す文字列（フックの command に含まれるもの）。どれかを含み、かつ --hook を含むこと
ACM_COMMANDS = ("ai_context_memory.context_cli", "acm-context")
HOOK_FLAG_RE = re.compile(r"(?<![\w-])--hook(?![\w-])")  # 「--hook)」のようにシェルの記号が続く形も含む
MAX_TRANSCRIPT_BYTES = 64 * 1024 * 1024  # これより大きい記録は読まない（フックの時間を抑える）
MAX_CHAIN = 200_000  # たどる行数の上限（ループの検出）

MARKER_RE = re.compile(r"^<<<ACM-CONTEXT (BEGIN|END)\b(.*)$", re.M)
MARKER_BODY = re.compile(r" outcome=(\S+) retrieval=(\S+)>>>")


def _result(status, detail, **extra):
    return {"status": status, "detail": detail, **extra}


def _hook_text(entry):
    """フック出力の行なら、その本文。それ以外は None。"""
    if entry.get("type") != "attachment":
        return None
    att = entry.get("attachment")
    if not isinstance(att, dict) or att.get("type") != "hook_success":
        return None
    event = att.get("hookEvent") or str(att.get("hookName") or "").split(":")[0]
    if event not in HOOK_EVENTS:
        return None
    if not is_acm_command(att.get("command")):
        return None  # ほかのフックの出力（利用者の発言やファイルを出力しうる）や、コマンドが分からない出力
    text = att.get("content")
    if not isinstance(text, str):
        text = att.get("stdout")
    return text if isinstance(text, str) else None


def is_acm_command(command):
    """フックのコマンドが、忘れないAIの取得コマンド（--hook を付けたもの）か。"""
    return (isinstance(command, str) and HOOK_FLAG_RE.search(command) is not None
            and any(name in command for name in ACM_COMMANDS))


def last_block(text):
    """本文の中の最後のブロック（BEGIN の行から END の行まで）。印が無ければ None。

    印の並びが BEGIN・END の交互でない（END が無い、ブロックの中に別の BEGIN がある）、BEGIN と END の
    outcome・retrieval が一致しない、印の形が違うときは ""（壊れている）を返す。
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    markers = list(MARKER_RE.finditer(text))
    if not markers:
        return None
    if len(markers) % 2:
        return ""
    for begin, end in zip(markers[0::2], markers[1::2]):
        if begin.group(1) != "BEGIN" or end.group(1) != "END":
            return ""
        b, e = MARKER_BODY.fullmatch(begin.group(2)), MARKER_BODY.fullmatch(end.group(2))
        if not b or not e or b.groups() != e.groups():
            return ""
    return text[markers[-2].start():markers[-1].end()]


def latest_delivered_block(transcript_path, prompt_id):
    """開発AIの文脈にある最新のブロック。{status, detail, block?, hook?}。

    block は届いた本文のブロック（壊れていれば ""）。hook はそのフックの名前（SessionStart:compact など）。
    """
    if not transcript_path:
        return _result(UNVERIFIABLE, "フックの入力にセッション記録のパスがありません")
    if not prompt_id:
        return _result(UNVERIFIABLE, "フックの入力にプロンプトの ID がありません")
    try:
        size = os.path.getsize(transcript_path)
    except FileNotFoundError:
        # 新しいセッションの最初のプロンプトでは、セッション記録はまだ作られていない
        return _result(NO_BLOCK, "セッション記録がまだありません（新しいセッション）")
    except OSError as e:
        return _result(UNVERIFIABLE, f"セッション記録を確かめられません（{type(e).__name__}）")
    if size > MAX_TRANSCRIPT_BYTES:
        return _result(UNVERIFIABLE, f"セッション記録が大きすぎます（{size} バイト）")
    try:
        with open(transcript_path, "rb") as f:
            raw = f.read(MAX_TRANSCRIPT_BYTES + 1)
    except OSError as e:
        return _result(UNVERIFIABLE, f"セッション記録を読み込めません（{type(e).__name__}）")
    entries = {}
    current = None
    tip, tip_at, broken_at = None, -1, -1
    for n, line in enumerate(raw.split(b"\n")):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            broken_at = n  # 書き込み途中の行など。連なりの上にあれば、下で「途切れている」になる
            continue
        if not isinstance(entry, dict):
            continue
        if entry.get("type") == "last-prompt" and isinstance(entry.get("leafUuid"), str):
            tip, tip_at = entry["leafUuid"], n
            continue
        uuid = entry.get("uuid")
        if not isinstance(uuid, str):
            continue
        entries[uuid] = entry
        if entry.get("isSidechain") is not True:
            tip, tip_at = uuid, n
        if entry.get("type") == "user" and entry.get("promptId") == prompt_id:
            current = uuid
    if current is None and broken_at > tip_at:
        return _result(UNVERIFIABLE, "セッション記録の末尾の行が壊れています")
    start = current or tip
    if start is None:
        return _result(UNVERIFIABLE, "セッション記録で会話の末尾を特定できません")
    seen = set()
    uuid = start
    while uuid is not None:
        if uuid in seen or len(seen) > MAX_CHAIN:
            return _result(UNVERIFIABLE, "セッション記録の連なりがループしています")
        seen.add(uuid)
        entry = entries.get(uuid)
        if entry is None:
            return _result(UNVERIFIABLE, "セッション記録の連なりが途切れています")
        text = _hook_text(entry)
        if text is not None:
            block = last_block(text)
            if block is not None:
                hook = (entry.get("attachment") or {}).get("hookName")
                return _result(FOUND, "文脈にある最新のブロックを見つけました", block=block, hook=hook)
        parent = entry.get("parentUuid")
        if parent is not None and not isinstance(parent, str):
            return _result(UNVERIFIABLE, "セッション記録の形が想定と違います")
        uuid = parent
    return _result(NO_BLOCK, "文脈にブロックはありません")
