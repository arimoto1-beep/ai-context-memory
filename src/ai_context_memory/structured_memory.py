"""構造化した長期記憶。ユーザーについての属性を subject / key / value で持ち、現在値と変更履歴を分けて保存する。

subject + key が意味上の住所で、1つの住所には現在値が1つだけある。
どの key に分類するか、新しい発言が既存の値とどういう関係にあるか（replace / coexist / pending / no_change）は
AIが判断する。ここではAIの判断を検証し、許された状態遷移だけを実行する。
AIが replace と判断しても、既存の値の終了・訂正を発言の原文で確かめられなければ置き換えず、保留（pending）にする。
現在値（long_term_memory_state.json）とは別に、変更履歴を JSONL へ追記し、保留を別のファイルへ保存する。
従来の長期記憶（memories.jsonl）とは別のレイヤーで、そちらは変更しない。
"""

import json
import os
import re
from datetime import datetime

from .memory import strip_code_fence
from .search import MAX_RESULTS, normalize

# 今回扱う subject はユーザー自身だけ
SUBJECT_USER = "user"
ALLOWED_SUBJECTS = (SUBJECT_USER,)

# key の形式。意味はAIが決め、ここでは形だけを確かめる
KEY_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
MAX_KEY_LENGTH = 64

# AIが判断する、新しい発言と既存の値の関係
DECISION_REPLACE = "replace"
DECISION_COEXIST = "coexist"
DECISION_PENDING = "pending"
DECISION_NO_CHANGE = "no_change"
DECISIONS = (DECISION_REPLACE, DECISION_COEXIST, DECISION_PENDING, DECISION_NO_CHANGE)

# Pythonが実行した結果。add / replace は現在値の変更で履歴に残る。pending は保留で、現在値も履歴も変えない
OP_ADD = "add"
OP_REPLACE = "replace"
OP_PENDING = "pending"

# replace を自動で実行してよいかの判断に使う、AIの自己申告の値。許可の根拠にはせず、止める方向にだけ使う
OLD_VALUE_ENDED_OR_WRONG = ("ended", "wrong")
TEMPORAL_SCOPE_CURRENT = "current"

# 既存の値の終了・変更・訂正を述べるときに現れる表現。意味の判定には使わない。
# replace を自動で実行するための必要条件で、これが無ければ置き換えずに保留にするだけ
ENDING_EXPRESSIONS = (
    "引き払",
    "引っ越",
    "転居",
    "退去",
    "離れ",
    "辞め",
    "やめ",
    "退職",
    "転職",
    "終わ",
    "変わ",
    "変え",
    "間違",
    "誤り",
    "訂正",
)

PENDING_STATUS_UNRESOLVED = "unresolved"
# 確認によって解決した保留。解決の内容は resolution / resolved_key / resolved_at / confirmation_id に残す
PENDING_STATUS_RESOLVED = "resolved"
# 解決した確認が /revert で取り消された保留。解決の記録はそのまま残し、取り消しは reverted_by / reverted_at に残す。
# 発言は撤回されていないので、同じ発言の新しい保留（reopened_from がこの保留の id）を作る
PENDING_STATUS_REVERTED = "reverted"
# MVP22: 利用者が /reject で却下した保留。現在値は変えず、保留の記録は残す。却下の記録は dismissed_at / dismissal_event_id
# （一次記憶のイベントの ID）に残す。**この状態のある保留のファイルは、MVP21 以前のコードでは読めない**
PENDING_STATUS_DISMISSED = "dismissed"
PENDING_STATUSES = (PENDING_STATUS_UNRESOLVED, PENDING_STATUS_RESOLVED, PENDING_STATUS_REVERTED, PENDING_STATUS_DISMISSED)
LEGACY_PENDING_STATUSES = (PENDING_STATUS_UNRESOLVED, PENDING_STATUS_RESOLVED, PENDING_STATUS_REVERTED)
# 保留の1項目が持つキー（保存する順）。id / subject / evidence / created_at は必須、それ以外は文字列か null
PENDING_KEYS = (
    "id",
    "subject",
    "target_key",
    "target_value",
    "target_updated_at",
    "proposed_key",
    "proposed_value",
    "evidence",
    "decision",
    "hold_reason",
    "reason",
    "confirmation_question",
    "status",
    "created_at",
    "resolution",
    "resolved_key",
    "resolved_at",
    "confirmation_id",
    "reverted_by",
    "reverted_at",
    "reopened_from",
    "reopened_by",
)
PENDING_REQUIRED_KEYS = ("id", "subject", "evidence", "created_at")
# MVP19: 保留の根拠にした発言の、会話原文の発言 ID（sources.py）。ある保留だけが持つ（MVP18 までの保留には無い）
# MVP21: 保留にした発言の時期についての、抽出AIの判断（temporal_scope）。current 以外（予定・一時的・過去）と記録された保留は、
# 確認（/confirm）で現在の値として確定させない（confirmation.resolution_problem）。MVP20 までの保留には無い
# MVP22: 却下した日時と、却下を記録した一次記憶のイベントの ID。却下した保留だけが持つ
PENDING_OPTIONAL_KEYS = ("utterance_id", "temporal_scope", "dismissed_at", "dismissal_event_id", "dismissal_event_session")
NON_CURRENT_TEMPORAL_SCOPES = {"future": "これからの予定", "temporary": "一時的な状況", "past": "過去のこと"}

# MVP15: 関係判断AI（抽出AI）へ渡す長期状態の範囲。属性数（番号付きの key は番号の無い key にまとめた数）で決める。
# EXTRACTION_FULL_MAX_ATTRIBUTES 以下: 従来どおり現在値をすべて渡す（VIEW_FULL）。
# EXTRACTION_KEY_LIST_MAX_ATTRIBUTES 以下: すべての属性の key の一覧と、一部の属性の値を渡す（VIEW_KEYS）。
# それを超える: key の一覧は渡さず、一部の属性の値だけを渡す（VIEW_SELECTED）。このときは新しい key を自動では追加しない
# 調査（docs/mvp-15.md）: key の一覧は1属性あたり約20〜27文字で、評価データの値の短い記憶では、100属性まで全量より
# 小さくならなかった（51属性で +10%、100属性で +5%。値の長い記憶では −13%、−22%）。100属性までは、これまでの評価を
# すべて行った全量のままにする。300属性の一覧で抽出AIの入力は約7,600トークン（実測）。それを超える一覧での判断は評価していない
EXTRACTION_FULL_MAX_ATTRIBUTES = 100
EXTRACTION_KEY_LIST_MAX_ATTRIBUTES = 300
# VIEW_KEYS / VIEW_SELECTED で値を渡す属性の上限。発言に値がそのまま現れる属性は、上限に関係なく必ず渡す
EXTRACTION_MAX_VALUE_ATTRIBUTES = 15
VIEW_FULL = "full"
VIEW_KEYS = "keys"
VIEW_SELECTED = "selected"
# 抽出AIへ渡した key の一覧が、保存されている現在値の属性をすべて含むか
COVERAGE_COMPLETE = "complete"  # すべて含む（全量の現在値か、全属性の key の一覧を渡した）
COVERAGE_PARTIAL = "partial"  # 一部だけ（属性が多すぎて一覧を渡さなかった）
COVERAGE_UNAVAILABLE = "unavailable"  # 保存されている現在値を確かめられなかった（読めない・セッションの外で変わった）

# 同じ属性に同時に有効な値が複数あるとき、2つ目以降の値に付ける key の形（例: home_location_2）。
# この形の key は、保留の確認で共存と判断したときにここで作るだけで、AIには作らせない。番号は優先順位を表さない
NUMBERED_KEY_PATTERN = re.compile(r"(?P<base>[a-z][a-z0-9_]*?)_(?P<number>[0-9]+)")


class StructuredMemoryError(Exception):
    """構造化した長期記憶の抽出結果の解析・ファイルの読み書きの失敗。メッセージはそのままユーザーに表示できる。"""


def timestamp_now(now=None):
    """現在値の updated_at、履歴の timestamp、保留の created_at に使う時刻。作業記憶の変更履歴と同じ形式。"""
    return (now or datetime.now().astimezone()).isoformat(timespec="seconds")


def _address(item):
    return item["subject"], item["key"]


def attribute_base(key):
    """番号付きの key（home_location_2）なら番号の無い key（home_location）を、それ以外はそのまま返す。"""
    match = NUMBERED_KEY_PATTERN.fullmatch(key)
    if match and int(match["number"]) >= 2:
        return match["base"]
    return key


def find_item(items, subject, key):
    """現在値から subject + key の項目を返す。無ければ None。"""
    return next((item for item in items if _address(item) == (subject, key)), None)


def same_attribute_items(items, subject, key):
    """key と同じ属性の項目（番号の無い key と、その番号付きの key）を、保存順で返す。"""
    base = attribute_base(key)
    return [item for item in items if item["subject"] == subject and attribute_base(item["key"]) == base]


def attribute_of(subject, key):
    """属性を表す (subject, 番号の無い key)。番号付きの key（home_location_2）は、番号の無い key と同じ属性。"""
    return subject, attribute_base(key)


def pending_attributes(pending):
    """保留が関係する属性（target_key と proposed_key のもの）を、重複なく返す。"""
    return list(
        dict.fromkeys(attribute_of(pending["subject"], pending[k]) for k in ("target_key", "proposed_key") if pending.get(k))
    )


def attribute_catalog(items, pending):
    """現在値と保留（呼び出し側が未解決のものだけを渡す）から、属性 (subject, 番号の無い key) の一覧を返す。

    検索プランナーへ渡すためのもので、値や発言は含めない。重複を除き、subject・key の順に並べる（決定的な順序）。
    """
    attributes = {attribute_of(item["subject"], item["key"]) for item in items}
    for item in pending:
        attributes.update(pending_attributes(item))
    return sorted(attributes)


ATTRIBUTE_NOT_IN_LIST = "not_in_list"  # 一覧に無い属性
ATTRIBUTE_AMBIGUOUS = "ambiguous"  # subject の無い key が、複数の subject の属性に当てはまる


def resolve_attribute(identifier, catalog):
    """検索プランナーが選んだ属性の識別子を、一覧 catalog の属性に完全一致で照らし合わせる。

    「subject.key」はその subject と key の組だけに、subject の無い「key」は、その key を持つ属性が
    一覧にちょうど1つあるときだけに当てはめる。部分一致・番号付きの key の読み替え・新しい属性の作成はしない。
    戻り値は (属性, None) か、当てはまらなければ (None, 理由)。
    """
    text = identifier.strip()
    if "." in text:
        subject, key = text.split(".", 1)
        attribute = (subject, key)
        return (attribute, None) if attribute in catalog else (None, ATTRIBUTE_NOT_IN_LIST)
    matches = [attribute for attribute in catalog if attribute[1] == text]
    if len(matches) == 1:
        return matches[0], None
    return None, ATTRIBUTE_AMBIGUOUS if matches else ATTRIBUTE_NOT_IN_LIST


def related_memory_state(items, found, attributes=()):
    """検索でヒットした現在値に、同じ属性の項目（番号付きの key など）と、attributes の属性の項目を足して返す。

    同じ属性に値が複数あるとき、回答AIがどれか1つだけを見て断定しないようにするため。並びはヒットした順の後に保存順。
    """
    groups = {attribute_of(item["subject"], item["key"]) for item in found} | set(attributes)
    extra = [
        item
        for item in items
        if attribute_of(item["subject"], item["key"]) in groups and item not in found
    ]
    return list(found) + extra


def related_memory_pending(items, attributes, found=(), limit=MAX_RESULTS):
    """回答に渡す保留を、保存順で limit 件まで返す。

    attributes の属性に target_key か proposed_key でつながる保留（番号付きの key も同じ属性）を優先して選び、
    残りを found（検索語でヒットした保留）から選ぶ。つながる保留が limit を超える場合は、新しく保存されたものを残す。
    """
    attributes = set(attributes)
    linked = [p for p in reversed(items) if attributes.intersection(pending_attributes(p))]
    chosen = []
    for pending in linked + list(found):
        if pending not in chosen and len(chosen) < limit:
            chosen.append(pending)
    return [p for p in items if p in chosen]


def attribute_history(events, attribute, limit):
    """変更履歴から、属性のイベント（番号付きの key のものも含む）を古い順に limit 件まで返す。

    戻り値は (イベントのリスト, その属性のイベントの全件数)。limit を超える場合は新しいほうを残す。
    """
    matched = [
        event
        for event in events
        if isinstance(event.get("subject"), str)
        and isinstance(event.get("key"), str)
        and attribute_of(event["subject"], event["key"]) == attribute
    ]
    return (matched[-limit:] if limit > 0 else []), len(matched)


def next_numbered_key(items, subject, key, history=()):
    """key と同じ属性の値を新しく持たせるための、まだ使われていない番号付きの key を返す。

    history（変更履歴のイベント）に現れる key も使用済みとする。取り消しで現在値から外した key を
    別の値に使い回すと、変更履歴の同じ key のイベントがどの値のものか分からなくなるため。
    """
    base = attribute_base(key)
    used = {item["key"] for item in items if item["subject"] == subject}
    used |= {event.get("key") for event in history if event.get("subject") == subject}
    number = 2
    while f"{base}_{number}" in used:
        number += 1
    return f"{base}_{number}"


def neutral_question(value):
    """既存の値が今も有効かを、推測を含めずに確かめる質問。"""
    return f"以前の「{value}」は今も有効ですか？"


class PartialWriteError(StructuredMemoryError):
    """追記の途中で失敗し、途中まで書かれた内容を取り除けなかった。ファイルの末尾が壊れている可能性がある。"""


def write_text_atomic(path, text):
    """一時ファイルへ書いてから置き換える。失敗しても元のファイルは書きかけにならない。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with open(temporary, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    except OSError:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def append_text(path, text):
    """ファイルの末尾へ追記する。途中で失敗したら、追記する前の長さに戻す。

    戻せなかったときは PartialWriteError にする（末尾に途中までの行が残っている可能性があるため）。
    前回の追記が改行の前で止まっていた場合に行がつながらないよう、末尾が改行でなければ改行を足してから書く。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        size = 0
    try:
        with open(path, "a+b") as f:
            if size:
                f.seek(size - 1)
                if f.read(1) != b"\n":
                    text = "\n" + text
            f.seek(0, os.SEEK_END)
            f.write(text.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
    except OSError as e:
        try:
            if path.exists() and path.stat().st_size != size:
                os.truncate(path, size)
        except OSError as truncate_error:
            raise PartialWriteError(
                f"{path} への追記が途中で失敗し、途中まで書かれた内容を取り除けませんでした ({e}; {truncate_error})"
            ) from e
        raise


def load_memory_state(path):
    """保存済みの現在値を読み込む。ファイルが無い・空の場合は空のリストを返す。"""
    try:
        # utf-8-sigはエディタで保存し直したときに付くBOMを取り除くため
        with open(path, encoding="utf-8-sig") as f:
            raw = f.read()
    except FileNotFoundError:
        return []
    except (OSError, UnicodeDecodeError) as e:
        raise StructuredMemoryError(f"長期状態ファイルを読み込めませんでした: {path} ({e})") from e
    if not raw.strip():
        return []

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise StructuredMemoryError(
            f"長期状態ファイルがJSONとして読めません: {path} ({e.lineno} 行目: {e.msg})"
        ) from e
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list) or not all(
        isinstance(item, dict)
        and all(isinstance(item.get(k), str) for k in ("subject", "key", "value", "evidence"))
        and isinstance(item.get("updated_at", ""), str)
        for item in items
    ):
        raise StructuredMemoryError(
            f"長期状態ファイルの形式が不正です: {path} "
            '（{"items": [{"subject": "...", "key": "...", "value": "...", "evidence": "..."}]} が必要です）'
        )
    seen = set()
    for item in items:
        if _address(item) in seen:
            raise StructuredMemoryError(
                f"長期状態ファイルに同じ subject + key が複数あります: {path} "
                f"({item['subject']}.{item['key']})"
            )
        seen.add(_address(item))
    keys = ("subject", "key", "value", "evidence", "updated_at")
    return [{k: item[k] for k in keys if k in item} for item in items]


def save_memory_state(path, items):
    """現在値の全項目をファイルへ書き出す。"""
    text = json.dumps({"items": items}, ensure_ascii=False, indent=2) + "\n"
    try:
        write_text_atomic(path, text)
    except OSError as e:
        raise StructuredMemoryError(f"長期状態を保存できませんでした: {path} ({e})") from e


def _recover_json(text):
    """JSON以外の前置きが付いた出力から、末尾にある唯一のJSONの値を取り出す。取り出せなければ失敗とする。

    出力の中で `{` か `[` から始まり、それ自体で完結するJSONの値を左から探す。
    見つかったのがちょうど1つで、その後ろに空白しか無いときだけ使う。
    複数あればどれも選ばず、途中を切り貼りして直すこともしない。
    """
    decoder = json.JSONDecoder()
    found = []
    index = 0
    while index < len(text):
        if text[index] not in "[{":
            index += 1
            continue
        try:
            value, end = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            index += 1
            continue
        found.append((value, end))
        index = end
    if not found:
        raise StructuredMemoryError("抽出結果がJSONとして読めません (JSONが見つかりません)")
    if len(found) > 1:
        raise StructuredMemoryError("抽出結果がJSONとして読めません (JSONの候補が複数あります)")
    value, end = found[0]
    if text[end:].strip():
        raise StructuredMemoryError("抽出結果がJSONとして読めません (JSONの後ろに別の出力があります)")
    return value


def parse_extraction(raw):
    """抽出AIの出力を (候補のリスト, JSON以外の前置きを除いて取り出したか) として解析する。

    JSON配列でなければ失敗とする。通常の解析に失敗したときだけ、末尾にある唯一のJSONを取り出す。
    """
    text = strip_code_fence(raw)
    recovered = False
    try:
        candidates = json.loads(text)
    except json.JSONDecodeError:
        candidates = _recover_json(text)
        recovered = True
    if not isinstance(candidates, list):
        raise StructuredMemoryError("抽出結果がJSON配列ではありません")
    return candidates, recovered


def parse_candidates(raw):
    """抽出AIの出力を候補のリストとして解析する。JSON配列でなければ失敗とする。"""
    return parse_extraction(raw)[0]


def _text(candidate, name):
    """候補の文字列フィールドを前後の空白を除いて返す。空・文字列でない・無い場合は None。"""
    value = candidate.get(name)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _key_problem(candidate, name, required):
    """key のフィールドの形式に問題があればその理由を、無ければ None を返す。"""
    key = candidate.get(name)
    if key is None or (isinstance(key, str) and not key.strip()):
        return f"{name} がありません" if required else None
    if not isinstance(key, str) or len(key.strip()) > MAX_KEY_LENGTH or not KEY_PATTERN.fullmatch(key.strip()):
        return f"{name} の形式が不正です: {key}"
    if name == "proposed_key" and attribute_base(key.strip()) != key.strip():
        # 番号付きの key は、保留の確認で共存と判断したときにだけ作る（AIの命名と衝突させないため）
        return f"proposed_key に番号付きの key は使えません: {key}"
    return None


def rejection_reason(candidate, user_text):
    """候補を検証してよければ None、反映できなければその理由を返す。値の意味が正しいかは判断しない。"""
    if not isinstance(candidate, dict):
        return "形式が不正です"
    decision = candidate.get("decision")
    if decision not in DECISIONS:
        return f"decision が不正です: {decision}"
    subject = candidate.get("subject")
    if subject not in ALLOWED_SUBJECTS:
        return f"subject が不正です: {subject}"
    evidence = candidate.get("evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        return "evidence がありません"
    # AIが根拠を作り出していないことを、元の発言との照合で確かめる
    if evidence not in user_text:
        return f"evidence が元の発言に含まれていません: {evidence}"
    if decision == DECISION_NO_CHANGE:
        return None
    problem = _key_problem(candidate, "target_key", required=False) or _key_problem(
        candidate, "proposed_key", required=decision == DECISION_COEXIST
    )
    if problem:
        return problem
    if decision == DECISION_COEXIST and not _text(candidate, "proposed_value"):
        return "proposed_value がありません"
    value = candidate.get("proposed_value")
    if value is not None and not isinstance(value, str):
        return f"proposed_value の形式が不正です: {value}"
    return None


def _contains(haystack, needle):
    return normalize(needle) in normalize(haystack)


def replace_hold_reason(candidate, current, user_text):
    """replace を自動で実行してよければ None、置き換えずに保留にするならその理由を返す。

    current は target_key の現在値の項目（無ければ None）。AIの old_value_status と temporal_scope は
    自己申告なので、条件を満たさないときに止めるためだけに使い、満たしていても許可の根拠にはしない。
    許可の根拠は、新しい値が発言の原文に現れること、既存の値の終了・訂正を述べた部分（old_value_evidence）が
    発言の原文にあり、その中に既存の値と、終了・変更・訂正を表す表現が現れることを、ここで確かめられることだけである。
    これは意味の検証ではない。否定や、別のものの終了を述べた発言は、AIが誤れば通ってしまう。
    """
    if current is None:
        if not _text(candidate, "target_key"):
            return "置き換える既存の項目（target_key）がありません"
        return f"target_key の {candidate['subject']}.{candidate['target_key'].strip()} が現在の長期状態にありません"
    value = _text(candidate, "proposed_value")
    if not value:
        return "置き換え後の値（proposed_value）がありません"
    # 新しい値もユーザー自身が述べたものに限る（AIが作った値で現在値を消さないため）
    if not _contains(user_text, value):
        return f"置き換え後の値「{value}」が元の発言に含まれていません"
    status = candidate.get("old_value_status")
    if status not in OLD_VALUE_ENDED_OR_WRONG:
        return f"AIが既存の値の終了・訂正を示していません（old_value_status: {status}）"
    scope = candidate.get("temporal_scope")
    if scope != TEMPORAL_SCOPE_CURRENT:
        return f"現在の状態についての発言と判断されていません（temporal_scope: {scope}）"
    old_evidence = candidate.get("old_value_evidence")
    if not isinstance(old_evidence, str) or not old_evidence.strip():
        return "既存の値の終了・訂正を述べた部分（old_value_evidence）がありません"
    if old_evidence not in user_text:
        return f"old_value_evidence が元の発言に含まれていません: {old_evidence}"
    if not _contains(old_evidence, current["value"]):
        return f"old_value_evidence に既存の値「{current['value']}」が含まれていません"
    if not any(expression in old_evidence for expression in ENDING_EXPRESSIONS):
        return "old_value_evidence に終了・変更・訂正を表す表現がありません"
    return None


def coexist_hold_reason(candidate):
    """新しい属性の追加（coexist）を現在値として確定してよければ None、保留にするならその理由を返す（MVP21）。

    AI の temporal_scope は自己申告なので、replace と同じく止める方向にだけ使う：current 以外（future / temporary / past）と、
    判断が無いときは、現在値にしない。current でも、発言が現在の事実を述べていることを Python が確かめたわけではない。
    MVP20 の再評価で、予定の発言（「来月、大阪支社へ転勤する予定です。」）を、AI は temporal_scope: future と判断しながら、
    属性名 work_location の現在値として登録していた（予定を示す属性名を付けたモデルでは起きなかった）。
    """
    scope = candidate.get("temporal_scope")
    if scope == TEMPORAL_SCOPE_CURRENT:
        return None
    labels = NON_CURRENT_TEMPORAL_SCOPES
    if scope in labels:
        return f"現在の状態ではなく{labels[scope]}と判断されたため、現在の値としては追加しません（temporal_scope: {scope}）"
    return f"現在の状態についての発言か判断されていないため、現在の値としては追加しません（temporal_scope: {scope}）"


def _same_value(a, b):
    return normalize(" ".join(a.split())) == normalize(" ".join(b.split()))


def _held(candidate, target_key, target, hold_reason):
    """現在値を変えずに保留にする提案を作る。id と created_at は保存するときに付ける。"""
    question = _text(candidate, "confirmation_question")
    if question is None and target is not None:
        # 格下げした replace には質問が無いことがある。推測を含まない、既存の値を確かめる質問にする
        question = neutral_question(target["value"])
    held = {
        "operation": OP_PENDING,
        "subject": candidate["subject"],
        "target_key": target_key,
        "target_value": target["value"] if target else None,
        # 確認するときに、保留した後で既存の値が変わっていないかを確かめるため
        "target_updated_at": target.get("updated_at") if target else None,
        "proposed_key": _text(candidate, "proposed_key"),
        "proposed_value": _text(candidate, "proposed_value"),
        "evidence": candidate["evidence"],
        "decision": candidate["decision"],
        "hold_reason": hold_reason,
        "reason": _text(candidate, "reason"),
        "confirmation_question": question,
    }
    if candidate.get("temporal_scope") in NON_CURRENT_TEMPORAL_SCOPES:
        # MVP21: 予定・一時的・過去と判断された発言を、後の確認で現在の値にしないために残す（それ以外は記録しない）
        held["temporal_scope"] = candidate["temporal_scope"]
    return held


def attributes_in_text(items, text):
    """値が text にそのまま現れる現在値の属性を、保存順で重複なく返す（大文字小文字と全角・半角の違いはそろえる）。

    置き換えを自動で実行できるのは、既存の値が発言に現れるときだけ（replace_hold_reason）なので、
    抽出AIへ一部の値だけを渡すときも、この属性の値は必ず渡す。
    """
    return list(
        dict.fromkeys(
            attribute_of(item["subject"], item["key"])
            for item in items
            if item["value"].strip() and _contains(text, item["value"].strip())
        )
    )


def extraction_view(items, user_text, store_problem=None, selected=(), queried=(), pending=()):
    """関係判断AI（抽出AI）へ渡す長期状態の範囲を決める。AIは呼ばない。

    items はこのセッションが持っている現在値の全量（検証にはこれを使う。ここで決めるのはAIへ見せる範囲だけ）。
    store_problem は、保存されている現在値と items が同じだと確かめられなかった理由（確かめられたら None）。
    selected（検索プランナーが選んだ属性）、queried（検索語に一致した属性）、pending（未解決の保留）は、
    VIEW_KEYS / VIEW_SELECTED で値を渡す属性の候補。値を渡す属性の順は、発言に値が現れる属性、selected、
    queried、新しい保留の属性の順で、発言に値が現れる属性のほかは EXTRACTION_MAX_VALUE_ATTRIBUTES まで。

    戻り値の dict:
    - mode: VIEW_FULL / VIEW_KEYS / VIEW_SELECTED
    - key_coverage: COVERAGE_COMPLETE / COVERAGE_PARTIAL / COVERAGE_UNAVAILABLE と、coverage_reason
    - total_attributes: 現在値の属性の数
    - keys: AIへ渡す key の一覧（VIEW_KEYS のときだけ。それ以外は空）
    - items: AIへ値を渡す現在値の項目（VIEW_FULL では全量）
    - value_attributes: 値を渡した属性（VIEW_FULL では全属性）と、上限で値を渡さなかった候補の数 omitted_value_attributes
    """
    catalog = attribute_catalog(items, [])
    total = len(catalog)
    if total <= EXTRACTION_FULL_MAX_ATTRIBUTES:
        mode = VIEW_FULL
    elif total <= EXTRACTION_KEY_LIST_MAX_ATTRIBUTES:
        mode = VIEW_KEYS
    else:
        mode = VIEW_SELECTED
    if store_problem:
        coverage, reason = COVERAGE_UNAVAILABLE, store_problem
    elif mode == VIEW_SELECTED:
        coverage = COVERAGE_PARTIAL
        reason = f"属性が {total} 個あり、key の一覧を渡せる上限 {EXTRACTION_KEY_LIST_MAX_ATTRIBUTES} を超えています"
    else:
        coverage, reason = COVERAGE_COMPLETE, None
    view = {
        "mode": mode,
        "key_coverage": coverage,
        "coverage_reason": reason,
        "total_attributes": total,
        "keys": catalog if mode == VIEW_KEYS else [],
        "items": list(items),
        "value_attributes": catalog,
        "omitted_value_attributes": 0,
    }
    if mode == VIEW_FULL:
        return view
    stored = set(catalog)
    in_text = attributes_in_text(items, user_text)
    newest_pending = [a for p in reversed(list(pending)) for a in pending_attributes(p)]
    others = [a for a in dict.fromkeys([*selected, *queried, *newest_pending]) if a in stored and a not in in_text]
    room = max(0, EXTRACTION_MAX_VALUE_ATTRIBUTES - len(in_text))
    chosen = in_text + others[:room]
    view["value_attributes"] = chosen
    view["omitted_value_attributes"] = len(others) - len(others[:room])
    view["items"] = [item for item in items if attribute_of(item["subject"], item["key"]) in set(chosen)]
    return view


def apply_candidates(items, candidates, user_text, timestamp, new_key_hold=None, write_hold=None, replace_hold=None):
    """AIの判断を検証して現在値へ反映し、(新しい現在値, 変更のリスト, 警告メッセージ) を返す。

    元の items は書き換えない。AIの判断（decision）ごとに、ここで許された状態遷移だけを実行する。
    - replace: replace_hold_reason の条件をすべて満たすときだけ置き換える。満たさなければ保留
    - coexist: Current に無い key への追加だけ。既存の key と衝突したら上書きせず、同じ値なら何もしない、違えば保留。
      MVP21: 新しい key の追加は、AI が発言を現在の状態（temporal_scope: current）と判断したときだけ。予定（future）・
      一時的な状況（temporary）・過去（past）・判断なしは、現在値にせず保留にする（coexist_hold_reason）
    - pending: 現在値を変えずに保留
    - no_change: 何もしない
    items には、AIへ見せた範囲によらず、現在値の全量を渡す（検証は全量に対して行う）。
    MVP15:
    - new_key_hold（理由の文字列）があれば、coexist で Current に無い key を追加せず保留にする
      （抽出AIが既存の属性の一覧をすべては見ていないとき、同じ意味の属性を別の key で確定させないため）
    - write_hold（理由の文字列）があれば、置き換えも新しい key の追加も行わず保留にする
      （保存されている現在値を確かめられないとき、items で上書きしないため）
    MVP20:
    - replace_hold（現在値の項目を受け取り、理由の文字列か None を返す関数）があれば、ほかの条件を満たした置き換えについて
      呼び、理由が返れば置き換えずに保留にする（別のプロジェクトのセッションで登録した値を、確認なしに置き換えないため）
    変更は operation が add / replace のものが現在値の変更で、履歴に残すイベントと同じ形
    （operation / subject / key / value / evidence と、replace のときだけ old_value）。
    operation が pending のものは保留の提案で、現在値も履歴も変えない。timestamp は変更した項目の updated_at になる。
    """
    updated = list(items)
    changes = []
    warnings = []
    touched = set()

    def index_of(subject, key):
        return next((i for i, c in enumerate(updated) if _address(c) == (subject, key)), None)

    for candidate in candidates:
        reason = rejection_reason(candidate, user_text)
        if reason:
            warnings.append(f"長期状態の候補を保存しませんでした: {reason}")
            continue
        decision = candidate["decision"]
        if decision == DECISION_NO_CHANGE:
            continue
        subject = candidate["subject"]
        target_key = _text(candidate, "target_key")
        target_index = index_of(subject, target_key) if target_key else None
        target = updated[target_index] if target_index is not None else None

        if decision == DECISION_PENDING:
            changes.append(_held(candidate, target_key, target, None))
            continue

        key = target_key if decision == DECISION_REPLACE else _text(candidate, "proposed_key")
        if key and (subject, key) in touched:
            # 1つの発言の中で、同じ項目を自分自身で置き換えない
            warnings.append(
                f"長期状態の候補を保存しませんでした: 同じ発言に {subject}.{key} の候補が複数あります"
            )
            continue

        if decision == DECISION_REPLACE:
            proposed_value = _text(candidate, "proposed_value")
            if target is not None and proposed_value and _same_value(target["value"], proposed_value):
                # 現在値と同じ値への置き換えは、条件を確かめるまでもなく何もしない
                touched.add((subject, key))
                continue
            hold_reason = replace_hold_reason(candidate, target, user_text)
            if hold_reason is None and write_hold:
                hold_reason = f"保存されている長期状態を確かめられないため、自動では置き換えません（{write_hold}）"
            if hold_reason is None and replace_hold:
                hold_reason = replace_hold(target)
            if hold_reason:
                changes.append(_held(candidate, target_key, target, hold_reason))
                continue
            value = candidate["proposed_value"].strip()
            touched.add((subject, key))
            updated[target_index] = {
                "subject": subject,
                "key": key,
                "value": value,
                "evidence": candidate["evidence"],
                "updated_at": timestamp,
            }
            changes.append(
                {
                    "operation": OP_REPLACE,
                    "subject": subject,
                    "key": key,
                    "old_value": target["value"],
                    "value": value,
                    "evidence": candidate["evidence"],
                }
            )
            continue

        # coexist
        value = candidate["proposed_value"].strip()
        touched.add((subject, key))
        existing_index = index_of(subject, key)
        if existing_index is not None:
            existing = updated[existing_index]
            if not _same_value(existing["value"], value):
                # 既存の値を上書きしない。AIが別の属性と判断した値を、同じ key の値として扱わないため保留にする
                changes.append(
                    _held(
                        candidate,
                        key,
                        existing,
                        f"proposed_key の {subject}.{key} は既に現在の長期状態にあり、上書きしません",
                    )
                )
            continue
        scope_reason = coexist_hold_reason(candidate)
        if scope_reason:
            # 予定や過去のことを、現在の事実として確定しない（MVP21。予定であることが属性名の付け方に左右されないように）
            changes.append(_held(candidate, target_key, target, scope_reason))
            continue
        if new_key_hold or write_hold:
            # 見落とした既存の属性と同じ意味かもしれないので、新しい属性としては確定させない
            reason = (
                f"既存の属性の一覧をすべては確認できていないため、新しい属性 {subject}.{key} として自動では追加しません"
                f"（{new_key_hold or write_hold}）"
            )
            changes.append(_held(candidate, target_key, target, reason))
            continue
        updated.append(
            {"subject": subject, "key": key, "value": value, "evidence": candidate["evidence"], "updated_at": timestamp}
        )
        changes.append(
            {"operation": OP_ADD, "subject": subject, "key": key, "value": value, "evidence": candidate["evidence"]}
        )
    return updated, changes, warnings


def append_memory_history(path, changes, timestamp):
    """現在値の変更を、1行1イベントで履歴ファイルへ追記する。置き換えた古い値を残すため。"""
    lines = "".join(
        json.dumps({"timestamp": timestamp, **change}, ensure_ascii=False) + "\n"
        for change in changes
    )
    try:
        append_text(path, lines)
    except OSError as e:
        raise StructuredMemoryError(f"長期状態の変更履歴を保存できませんでした: {path} ({e})") from e


def load_memory_history(path):
    """履歴ファイルを全イベント読み込む。ファイルが無ければ空のリストを返す。

    回答用のLLMへは、ここから検索でヒットした属性のイベントだけを渡す（attribute_history）。
    """
    try:
        with open(path, encoding="utf-8-sig") as f:
            lines = f.read().splitlines()
    except FileNotFoundError:
        return []
    except (OSError, UnicodeDecodeError) as e:
        raise StructuredMemoryError(f"長期状態の変更履歴を読み込めませんでした: {path} ({e})") from e

    events = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as e:
            raise StructuredMemoryError(
                f"長期状態の変更履歴がJSONとして読めません: {path} ({number} 行目: {e.msg})"
            ) from e
        if not isinstance(event, dict):
            raise StructuredMemoryError(
                f"長期状態の変更履歴の形式が不正です: {path} ({number} 行目: JSONオブジェクトが必要です)"
            )
        events.append(event)
    return events


def load_memory_pending(path):
    """保存済みの保留を読み込む。ファイルが無い・空の場合は空のリストを返す。"""
    try:
        with open(path, encoding="utf-8-sig") as f:
            raw = f.read()
    except FileNotFoundError:
        return []
    except (OSError, UnicodeDecodeError) as e:
        raise StructuredMemoryError(f"長期保留ファイルを読み込めませんでした: {path} ({e})") from e
    if not raw.strip():
        return []

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise StructuredMemoryError(
            f"長期保留ファイルがJSONとして読めません: {path} ({e.lineno} 行目: {e.msg})"
        ) from e
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list) or not all(
        isinstance(item, dict)
        and all(isinstance(item.get(k), str) for k in PENDING_REQUIRED_KEYS)
        and all(item.get(k) is None or isinstance(item.get(k), str) for k in PENDING_KEYS + PENDING_OPTIONAL_KEYS)
        and (item.get("status") or PENDING_STATUS_UNRESOLVED) in PENDING_STATUSES
        for item in items
    ):
        raise StructuredMemoryError(
            f"長期保留ファイルの形式が不正です: {path} "
            '（{"items": [{"id": "...", "subject": "...", "evidence": "...", "created_at": "..."}]} が必要です）'
        )
    ids = [item["id"] for item in items]
    if len(set(ids)) != len(ids):
        raise StructuredMemoryError(f"長期保留ファイルに同じ id が複数あります: {path}")
    return [
        {
            **{k: item.get(k) for k in PENDING_KEYS},
            "status": item.get("status") or PENDING_STATUS_UNRESOLVED,
            **{k: item[k] for k in PENDING_OPTIONAL_KEYS if item.get(k)},
        }
        for item in items
    ]


def save_memory_pending(path, items):
    """保留の全項目をファイルへ書き出す。"""
    text = json.dumps({"items": items}, ensure_ascii=False, indent=2) + "\n"
    try:
        write_text_atomic(path, text)
    except OSError as e:
        raise StructuredMemoryError(f"長期保留を保存できませんでした: {path} ({e})") from e


def _pending_identity(item):
    """完全一致相当の重複を見分けるための値。AIの理由や質問の言い回しの違いは見ない。"""
    return tuple(
        normalize(" ".join((item.get(k) or "").split()))
        for k in ("subject", "target_key", "proposed_key", "proposed_value", "evidence")
    )


def _next_pending_number(items):
    numbers = [int(item["id"][1:]) for item in items if re.fullmatch(r"p\d+", item["id"])]
    return max(numbers, default=0) + 1


def add_pending(items, held, timestamp):
    """保留の提案に id と created_at を付けて追加し、(新しい保留の全項目, 追加した項目) を返す。

    元の items は書き換えない。既にある保留（または同じ提案の中）と完全一致相当のものは追加しない。
    """
    updated = list(items)
    added = []
    seen = {_pending_identity(item) for item in items}
    number = _next_pending_number(items)
    for proposal in held:
        identity = _pending_identity(proposal)
        if identity in seen:
            continue
        seen.add(identity)
        fields = {
            **proposal,
            "id": f"p{number:03d}",
            "status": PENDING_STATUS_UNRESOLVED,
            "created_at": timestamp,
        }
        item = {k: fields.get(k) for k in PENDING_KEYS}
        item.update({k: fields[k] for k in PENDING_OPTIONAL_KEYS if fields.get(k)})
        number += 1
        updated.append(item)
        added.append(item)
    return updated, added
