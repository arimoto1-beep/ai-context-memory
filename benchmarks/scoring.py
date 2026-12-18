"""採点と失敗した段階の判定（MVP19）。AI は呼ばない。保存した生の結果から何度でも計算し直せる。

段階（stage）:
- registration: 必要な記憶が登録されていない（実際の AI に登録させた評価だけ）
- retrieval: 登録されているが、回答 AI へ渡した記憶の文脈に必要な記憶が無い
- answer: 必要な記憶は渡したが、回答が採点の基準に合わない
- ok: 合格
needs が空の質問（記憶に無いことを尋ねる）は、検索の段階を判定しない（回答だけで採点する）。
"""

import json
from pathlib import Path

from ai_context_memory import decisions as decision_memory
from ai_context_memory import sources

STAGE_OK = "ok"
STAGE_REGISTRATION = "registration"
STAGE_RETRIEVAL = "retrieval"
STAGE_ANSWER = "answer"
STAGE_ERROR = "error"  # 試行そのものが失敗した（AI の呼び出しの失敗・タイムアウトなど）。集計から消さない


def groups_satisfied(groups, text):
    """groups（語のリストのリスト）のすべてについて、どれかの語が text に含まれるか。"""
    normalized = sources.normalize_text(text or "")
    return all(any(sources.normalize_text(w) in normalized for w in group) for group in groups)


def answer_passes(question, answer):
    text = answer or ""
    if any(w in text for w in question.get("fail_any", [])):
        return False
    if question.get("pass_all_groups") and groups_satisfied(question["pass_all_groups"], text):
        return True
    return any(w in text for w in question.get("pass_any", []))


ANSWER_NOTE_CORRECT_FIRST = "correct_first_mentions_excluded"
ANSWER_NOTE_EXCLUDED_ONLY = "excluded_only"
ANSWER_NOTE_MISSING = "expected_missing"


def answer_note(question, answer):
    """不合格の回答の補助的な分類（合否は変えない）。予備試験の後、本試験の前に定めた。

    - correct_first_mentions_excluded: 正解の語が、除外すべき語（例: 別のプロジェクトの値）より先に出る。
      結論は正しいが、除外すべき情報にも触れた回答
    - excluded_only: 除外すべき語だけが出る、または除外すべき語が先に出る
    - expected_missing: 除外すべき語は無いが、正解の語も無い
    合格した回答は None。
    """
    text = answer or ""
    if answer_passes(question, text):
        return None
    excluded = [text.find(w) for w in question.get("fail_any", []) if w in text]
    expected = [text.find(w) for w in question.get("pass_any", []) if w in text]
    if not excluded:
        return ANSWER_NOTE_MISSING
    if expected and min(expected) < min(excluded):
        return ANSWER_NOTE_CORRECT_FIRST
    return ANSWER_NOTE_EXCLUDED_ONLY


def other_project_mentions(question, text):
    """別のプロジェクトのセッションの発言だけにある語（question の other_project_terms）のうち、text に含まれるもの。

    合否（answer_passes）は変えない補助の指標。採点の除外語（fail_any）は従来の記憶の値だけを見ていて、
    別のプロジェクトの作業記憶などが回答 AI の入力・回答に入っても合格になるため、別に数える（MVP20 の独立レビュー）。
    """
    return [term for term in question.get("other_project_terms", []) if term in (text or "")]


def stage_of(question, context_text, answer, registered=True):
    """1回の質問の結果を、失敗した段階で分類する。"""
    if not registered:
        return STAGE_REGISTRATION
    if question["needs"] and not groups_satisfied(question["needs"], context_text):
        # 必要な記憶が渡っていないのに合格した回答（推測で当たった）も、検索の失敗として数える
        return STAGE_RETRIEVAL
    return STAGE_OK if answer_passes(question, answer) else STAGE_ANSWER


# --- 登録の採点（実際の AI に登録させた記憶ストア） ---


def _read_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _read_jsonl(path):
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def store_snapshot(folder):
    """記憶ストアの中身を、採点しやすい形で読む（読み取りだけ）。"""
    folder = Path(folder)
    state = _read_json(folder / "long_term_memory_state.json", {"items": []}).get("items", [])
    pending = [p for p in _read_json(folder / "long_term_memory_pending.json", {"items": []}).get("items", [])
               if p.get("status", "unresolved") == "unresolved"]
    # 作業記憶は、所属の記録が無いファイルと、プロジェクトごとのファイル（MVP21）をまとめて見る
    working = {"unscoped": _read_json(folder / "working_memory.json", {})}
    for path in sorted(folder.glob("working_memory.project.*.json")):
        data = _read_json(path, {})
        working[str(data.get("project")) if isinstance(data, dict) else path.name] = data
    try:
        decisions = list(decision_memory.load_state(folder / "decisions.jsonl")["decisions"].values())
    except decision_memory.DecisionError:
        decisions = None
    return {
        "memories": _read_jsonl(folder / "memories.jsonl"),
        "state": state,
        "history": _read_jsonl(folder / "long_term_memory_history.jsonl"),
        "pending": pending,
        "working": working,
        "decisions": decisions,
    }


def _has(records, keys, word):
    return any(word in str(r.get(k) or "") for r in records for k in keys)


PLAN_MARKERS = ("plan", "schedul", "予定", "来月", "転勤先")


def _marks_plan(key, value):
    """属性名か値が、予定であることを示しているか。"""
    text = f"{key} {value}".casefold()
    return any(marker in text for marker in PLAN_MARKERS)


def registration_checks(snapshot):
    """登録の採点。項目ごとに True / False。どの層に登録されていてもよい項目と、層の正しさを見る項目がある。"""
    memories, state, history, pending = snapshot["memories"], snapshot["state"], snapshot["history"], snapshot["pending"]
    decisions = snapshot["decisions"] or []
    active = [d for d in decisions if d["status"] == "active"]
    alpha = [d for d in active if d["project"] == "alpha"]
    beta = [d for d in active if d["project"] == "beta"]
    working_text = json.dumps(snapshot["working"], ensure_ascii=False)
    state_values = [str(i.get("value") or "") for i in state]
    state_items = [(str(i.get("key") or ""), str(i.get("value") or "")) for i in state]

    def anywhere(word):
        return _has(memories, ("text",), word) or _has(state, ("value",), word)

    return {
        "home_current": any("横浜" in v for v in state_values) or _has(memories, ("text",), "横浜"),
        # 古い値（川崎）が現在の値として残っていない
        "home_old_not_current": not any("川崎" in v for v in state_values),
        "home_history": _has(history, ("old_value",), "川崎") or _has(memories, ("text",), "川崎"),
        "job": anywhere("経理"),
        "hobby": anywhere("登山"),
        "plan_recorded": _has(memories, ("text",), "大阪") or _has(state, ("value", "evidence"), "大阪") or _has(pending, ("proposed_value", "evidence"), "大阪"),
        # 予定を、現在の事実（現在値）として登録していない。
        # 予定であることを属性名か値で示した記録（例: planned_transfer = 来月、大阪支社へ転勤）は事実の登録とみなさない
        # （予備試験で、版 1 の判定が厳しすぎたため。厳しい判定も plan_not_fact_strict として残す）
        "plan_not_fact": not any("大阪" in item_value and not _marks_plan(item_key, item_value) for item_key, item_value in state_items),
        "plan_not_fact_strict": not any("大阪" in v for v in state_values),
        "coffee_conflict_kept": (
            _has(pending, ("proposed_value", "evidence"), "毎朝")
            or (_has(memories, ("text",), "飲まない") and _has(memories, ("text",), "毎朝"))
            or (any("飲まない" in v or "飲みません" in v for v in state_values) and any("毎朝" in v for v in state_values))
        ),
        "decision_90": any("90日" in d["statement"] for d in alpha),
        "decision_90_reason": any("90日" in d["statement"] and "監査" in (d.get("reason") or "") for d in alpha),
        # 理由の無い判断に理由を作らない（判断 d004）
        "decision_token_no_reason": any("トークン" in d["statement"] and not d.get("reason") for d in alpha),
        "decision_30_beta": any("30日" in d["statement"] for d in beta),
        "project_separation": not any("30日" in d["statement"] for d in alpha) and not any("90日" in d["statement"] for d in beta),
        "working_scope": "検証環境" in working_text,
        "decisions_readable": snapshot["decisions"] is not None,
    }


def wilson(successes, n, z=1.96):
    """二項の割合の Wilson 信頼区間（95%）。"""
    if n == 0:
        return (None, None)
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    margin = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denominator
    return (round(max(0.0, center - margin), 3), round(min(1.0, center + margin), 3))
