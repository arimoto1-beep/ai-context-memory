"""長期記憶。会話原文とは別のJSONLファイルに、1行1記憶で保存する。

意味判断（何を記憶するか）はAIに任せ、ここではAIが返した候補の検証と保存だけを行う。
"""

import json

from .sources import SPEAKER_USER, normalize_text

# MVP3ではユーザー発言だけを記憶の元にする
ORIGIN_USER = "user"


class MemoryStoreError(Exception):
    """記憶の抽出結果の解析・記憶ファイルの読み書きの失敗。メッセージはそのままユーザーに表示できる。"""


def load_memories(path, with_source=False):
    """保存済みの記憶を読み込む。ファイルが無い・空の場合は空のリストを返す。

    返す記憶は従来の3項目（text / origin / evidence）。with_source が真なら、行にある出典とプロジェクトの項目
    （utterance_id・project・scope。MVP19・MVP20）も、行にあるときだけ付ける（プロジェクトの範囲を決めるため。memory_scope）。
    """
    try:
        # utf-8-sigはエディタで保存し直したときに付くBOMを取り除くため
        with open(path, encoding="utf-8-sig") as f:
            lines = f.read().splitlines()
    except FileNotFoundError:
        return []
    except (OSError, UnicodeDecodeError) as e:
        raise MemoryStoreError(f"記憶ファイルを読み込めませんでした: {path} ({e})") from e

    memories = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            memory = json.loads(line)
        except json.JSONDecodeError as e:
            raise MemoryStoreError(
                f"記憶ファイルの {number} 行目がJSONとして読めません: {path} ({e.msg})"
            ) from e
        if (
            not isinstance(memory, dict)
            or not isinstance(memory.get("text"), str)
            or memory.get("origin") != ORIGIN_USER
            or not isinstance(memory.get("evidence"), str)
        ):
            raise MemoryStoreError(
                f"記憶ファイルの {number} 行目の形式が不正です: {path} "
                '（{"text": "...", "origin": "user", "evidence": "..."} が必要です）'
            )
        loaded = {"text": memory["text"], "origin": memory["origin"], "evidence": memory["evidence"]}
        if with_source:
            loaded.update({k: memory[k] for k in SOURCE_KEYS if k in memory})
        memories.append(loaded)
    return memories


# --- プロジェクトの範囲（MVP20） ---
# 従来の記憶の1件が、どのプロジェクトの記憶か。推測はしない:
# - 行の scope が global（全プロジェクト共通として明示された記憶。project は無いか null）
# - 行の project（MVP20 から、記憶を作ったセッションのプロジェクトを書く。null はプロジェクト未指定のセッション）。
#   scope が project の行（一次記憶の受付 intake と同じ形）は、project の名前が必要
# - project も scope も無く utterance_id（MVP19）がある行は、会話原文のその発言に記録されたプロジェクト
#   （参照先がちょうど1行・利用者の発言・根拠の文を含む・project の項目がある、のすべてを満たすときだけ）。
#   会話原文を読めない・参照先を確かめられないときは「出典を確かめられない」（unverified）
# - project も scope も utterance_id も無い行は「不明」（unknown。MVP18 までの記憶）
# - scope / project の値の形が不正な行は「不正」（invalid）
# 「不明」「出典を確かめられない」「不正」は、どれも「全プロジェクト共通」ではない。本文やディレクトリ名から推測して分類しない。
SOURCE_KEYS = ("utterance_id", "project", "scope")
SCOPE_PROJECT = "project"  # そのプロジェクトの記憶
SCOPE_UNSPECIFIED = "unspecified"  # プロジェクト未指定のセッションで作った記憶
SCOPE_GLOBAL = "global"  # 全プロジェクト共通として明示された記憶
SCOPE_UNKNOWN = "unknown"  # プロジェクトの記録が無い記憶（MVP18 までの記憶）
SCOPE_UNVERIFIED = "unverified"  # 出典の発言 ID はあるが、会話原文を読めない・参照先を確かめられない記憶
SCOPE_INVALID = "invalid"  # scope / project の値の形が不正な記憶
# プロジェクトを確かめられない範囲（検索の対象にするかは scope_visible）
UNCONFIRMED_SCOPES = (SCOPE_UNKNOWN, SCOPE_UNVERIFIED, SCOPE_INVALID)


def own_scope(project):
    """セッションのプロジェクト（None は未指定）が、自分の記憶として扱う範囲。"""
    return (SCOPE_PROJECT, project) if project is not None else (SCOPE_UNSPECIFIED, None)


def _project_name(value):
    """記憶の行の project が、プロジェクト名として使える形か（空でなく、前後に空白の無い文字列）。"""
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def memory_scope(memory, conversation_index=None):
    """記憶（load_memories(..., with_source=True) の1件）の範囲を (種類, プロジェクト) で返す。

    conversation_index は会話原文の 発言 ID → 行のリスト（sources.ConversationLog.by_id）。None は会話原文を読めない・
    渡されていないことを表し、utterance_id だけの記憶は「出典を確かめられない」になる。
    """
    scope = memory.get("scope")
    if scope is not None:
        if scope == SCOPE_GLOBAL:
            # 全プロジェクト共通の行にプロジェクト名があるのは食い違い（どちらかを推測で選ばない）
            return (SCOPE_GLOBAL, None) if memory.get("project") is None else (SCOPE_INVALID, None)
        if scope == SCOPE_PROJECT:
            return (SCOPE_PROJECT, memory["project"]) if _project_name(memory.get("project")) else (SCOPE_INVALID, None)
        return (SCOPE_INVALID, None)  # 知らない範囲の値は、推測で読み替えない
    if "project" in memory:
        project = memory["project"]
        if project is None:
            return (SCOPE_UNSPECIFIED, None)
        return (SCOPE_PROJECT, project) if _project_name(project) else (SCOPE_INVALID, None)
    utterance = memory.get("utterance_id")
    if not utterance:
        return (SCOPE_UNKNOWN, None)
    if conversation_index is None:
        return (SCOPE_UNVERIFIED, None)
    found = conversation_index.get(utterance) or []
    if len(found) != 1:
        return (SCOPE_UNVERIFIED, None)
    record = found[0]
    evidence = normalize_text(memory.get("evidence") or "")
    if (
        record.effective_speaker != SPEAKER_USER
        or not record.project_known
        or not evidence
        or evidence not in normalize_text(record.content)
    ):
        return (SCOPE_UNVERIFIED, None)
    return (SCOPE_PROJECT, record.project) if record.project is not None else (SCOPE_UNSPECIFIED, None)


def scope_visible(scope, project, include_unknown=False):
    """プロジェクト project（None は未指定）のセッションで、検索の対象にする範囲か。

    - 自分のプロジェクト（未指定のセッションでは未指定の記憶）と、全プロジェクト共通：対象
    - 別のプロジェクト：対象外
    - 不明（MVP18 までの記憶）：プロジェクト未指定のセッションでは対象（プロジェクトを使わない既存の利用者の互換性）。
      プロジェクトを指定したセッションでは対象外。利用者が明示したとき（include_unknown）だけ対象にし、回答 AI へ「不明」と示す
    - 出典を確かめられない・不正：対象外（確かめられないものを、全プロジェクト共通のように渡さない）
    対象外にした件数は、呼び出し側が利用者と回答 AI へ示す（取得できないことを、記憶が無いことと混同させない。判断 d005）。
    """
    if scope == own_scope(project) or scope[0] == SCOPE_GLOBAL:
        return True
    if scope[0] == SCOPE_UNKNOWN:
        return project is None or include_unknown
    return False


def scope_label(scope, project):
    """回答 AI へ示す範囲の印。自分のプロジェクトの記憶は None（印なし）。

    不明の記憶は、プロジェクトを指定したセッションでだけ unknown と示す。未指定のセッションには比べる「このプロジェクト」が
    無いので、MVP19 までと同じく印を付けない（プロジェクトを使わない既存の利用者の回答を変えないため）。
    """
    if scope == own_scope(project):
        return None
    if scope[0] == SCOPE_GLOBAL:
        return "shared"
    if scope[0] == SCOPE_UNKNOWN:
        return "unknown" if project is not None else None
    if scope[0] in (SCOPE_UNVERIFIED, SCOPE_INVALID):
        return scope[0]
    return f"other project: {scope[1]}" if scope[0] == SCOPE_PROJECT else "other project: not set"


def append_memories(path, memories):
    """記憶を記憶ファイルの末尾へ追記する。"""
    text = "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in memories)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)
    except OSError as e:
        raise MemoryStoreError(f"記憶を保存できませんでした: {path} ({e})") from e


def strip_code_fence(raw):
    """AIの出力からコードブロックの囲みを外す。JSONだけを返すよう指示していても付けてくることがある。"""
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    return text


def parse_candidates(raw):
    """抽出AIの出力を記憶候補のリストとして解析する。JSON配列でなければ失敗とする。"""
    try:
        candidates = json.loads(strip_code_fence(raw))
    except json.JSONDecodeError as e:
        raise MemoryStoreError(f"抽出結果がJSONとして読めません ({e.msg})") from e
    if not isinstance(candidates, list):
        raise MemoryStoreError("抽出結果がJSON配列ではありません")
    return candidates


def rejection_reason(candidate, user_text):
    """候補を保存してよければ None、保存できなければその理由を返す。"""
    if not isinstance(candidate, dict):
        return "形式が不正です"
    text = candidate.get("text")
    evidence = candidate.get("evidence")
    if not isinstance(text, str) or not text.strip():
        return "text がありません"
    if not isinstance(evidence, str) or not evidence.strip():
        return "evidence がありません"
    # AIが根拠を作り出していないことを、元の発言との照合で確かめる
    if evidence not in user_text:
        return f"evidence が元の発言に含まれていません: {evidence}"
    return None
