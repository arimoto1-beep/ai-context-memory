"""開発AIとの読み取り連携（MVP17）。判断の記憶を、ファイルを一切変えずに読み取る。

役割:
- 開発AIが作業を始めるとき（SessionStart フック）と作業中に、現在のプロジェクトの判断を取得する
- 既存の decisions.py の処理（parse_log / replay / project_decisions / open_proposals）を使う
- 有効な判断は、件数で省かない（MVP23 の D3 の段階2。それまでは 20 件までで、超えると古いものから渡らなかった）。
  文字数の上限に収めるのは、表示の側（context_cli.py）の役目

読み取り専用の保証（テストで固定）:
- 記憶ファイルを1回だけ読み（read_bytes）、書かない。書き込み途中の末尾を切り詰めない（repair_incomplete_tail を呼ばない）
- ファイル・ディレクトリを作らない。ChatSession を起動しない。AI を呼ばない（llm・chat を import しない）
- 会話原文やほかの記憶に操作記録を追記しない
- 別のプロジェクトの判断は返さない（show に別プロジェクトの ID を指定しても、存在することも明かさない）

取得状態（retrieval）と、取得したデータの鮮度・完全性（snapshot）は別に返す。
- retrieval: 方針を取得できたか（7種類）
- snapshot: 取得した時点、読み込んだバイト列のハッシュ、確定済みの記録の範囲、書き込み途中の末尾の有無
"""

import hashlib
import os
import re
import stat
from datetime import datetime
from pathlib import Path, PurePosixPath, PureWindowsPath

from . import decisions as dm

# 取得状態
COMPLETE = "complete"  # 有効な判断をすべて取得した
PARTIAL = "partial"  # 上限のため、確認待ちの一部を省略した（表示では、判断を見出しに縮めたときも）
NONE_ACTIVE = "none_active"  # 記録はあるが、現在有効な判断は無い
NO_RECORDS = "no_records_for_project"  # このプロジェクトの記録が1件も無い（プロジェクト名の誤りもありうる）
STORE_MISSING = "store_missing"  # 記憶ファイルが無い、または指定されていない
UNAVAILABLE = "unavailable"  # 読み込めない、内容に矛盾がある、内部エラー
PROJECT_UNKNOWN = "project_unknown"  # プロジェクトを識別できない
RETRIEVAL_STATES = (COMPLETE, PARTIAL, NONE_ACTIVE, NO_RECORDS, STORE_MISSING, UNAVAILABLE, PROJECT_UNKNOWN)
# 方針を取得できた状態（取得結果は obtained）と、取得できなかった状態（failed）
OBTAINED_STATES = (COMPLETE, PARTIAL, NONE_ACTIVE, NO_RECORDS)
FAILED_STATES = (STORE_MISSING, UNAVAILABLE, PROJECT_UNKNOWN)

NOT_ABSENCE = "これは「守るべき方針が無い」という意味ではありません。"

# MVP22：この取得は、判断のログ（従来のファイル）だけを読む。一次記憶のイベントと、記憶層の完全性の基準との照合は行わない
# （本格的な統合は MVP23 の課題。docs/mvp-22.md の 14）。retrieval（complete など）は、取得の範囲を示すもので、記録の内容の
# 整合性を示すものではないことを、取得の結果に明記する（開発 AI が、complete を「記録が正しい」と読まないように）
INTEGRITY = {
    "checked": False,
    "detail": ("この結果は判断のログ（従来のファイル）だけを読んだもので、一次記憶のイベントとの照合と、"
               "記憶層の完全性の基準との照合をしていません。retrieval の complete は、このファイルから読めた有効な判断をすべて示したという"
               "意味（取得の範囲）で、判断のログに欠落・書き換え・記録の無い追記が無いこと（記録の内容の整合性）を保証しません。"
               "対話の CLI が判断の記憶を「検証できない」として回答 AI へ渡していない場合も、この結果には現れません。"),
}

# 出力の上限（有効な判断の件数には上限を設けない。確認待ちの件数は decisions.MAX_PENDING_ITEMS まで）
MAX_FIELD_CHARS = 200  # 内容・理由・根拠の発言など、1つの項目の文字数
MAX_UTTERANCE_CHARS = 300  # 確認待ちの発言の全文
MAX_REPO_ROWS = 30  # リポジトリとの照合の行数
MAX_SEARCH_HITS = 20  # 検索の結果の件数
DELETION_EXPRESSIONS = ("削除", "消し", "消去", "取り除")  # 終了の記録に現れたら、対象が残っていないか確認を促す

# リポジトリとの照合の結果
REPO_EXISTS = "exists"  # リポジトリの中のそのパスにある
REPO_MISSING = "missing"  # リポジトリの中のそのパスには見つからなかった（別の場所にある可能性は残る）
REPO_OUTSIDE = "outside_repo"  # 絶対パス・親ディレクトリ・リンクでリポジトリの外を指す。参照しない
REPO_UNCHECKED = "unchecked"  # パスとして確かめられない（ワイルドカード、不正な文字、OS のエラー）
WILDCARD = re.compile(r"[*?\[\]]")


def now_text():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def resolve_project(value):
    """(プロジェクト名, 問題)。指定が無ければ (None, None)、名前が不正なら (None, 理由)。"""
    try:
        return dm.project_from_env(value), None
    except dm.DecisionError as e:
        return None, str(e)


# --- 読み込み（1回だけ読み、同じバイト列から状態とハッシュを求める） ---


def read_store(store, now=None, at=None):
    """記憶ストアを読み、(問題の取得状態か None, 詳細, 状態, snapshot) を返す。ファイルは変えない。

    at（日時）を渡すと、その日時までに書かれた記録だけで状態を求める（ログの全体が読めることは、いつも確かめる）。
    """
    snapshot = {"store": str(store) if store else None, "retrieved_at": now or now_text()}
    if not store:
        return STORE_MISSING, "記憶ストアが指定されていません（--store か ACM_DECISIONS_FILE）", None, snapshot
    path = Path(store)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return STORE_MISSING, f"記憶ストアのファイルがありません: {path}", None, snapshot
    except OSError as e:
        return UNAVAILABLE, f"記憶ストアを読み込めませんでした: {path} ({e})", None, snapshot
    complete_size = raw.rfind(b"\n") + 1
    tail = raw[complete_size:]
    snapshot.update(
        {
            "file_size": len(raw),
            "complete_size": complete_size,
            # 読み込んだバイト列のうち、確定済みの記録（改行まで書けた行）だけのハッシュ
            "digest": "sha256:" + hashlib.sha256(raw[:complete_size]).hexdigest(),
            "incomplete_tail": bool(tail.strip()),
            "incomplete_tail_bytes": len(tail) if tail.strip() else 0,
            "basis": "completed_records_only",
        }
    )
    try:
        log = dm.parse_log(raw, path)
        state, events = dm.replay(log["events"]), dm.events_until(log["events"], at)
        if at is not None:
            state = dm.replay(events)
    except dm.DecisionError as e:
        return UNAVAILABLE, str(e), None, snapshot
    state["events"], state["later"] = events, log["events"][len(events):]
    snapshot["transactions"] = log["transactions"]
    snapshot["last_recorded_at"] = log["events"][-1].get("timestamp") if log["events"] else None
    return None, None, state, snapshot


def _failed(project, retrieval, detail, snapshot, project_problem=None):
    if retrieval == PROJECT_UNKNOWN:
        reason = project_problem or "プロジェクトが指定されていません（--project か ACM_PROJECT）"
        message = f"プロジェクトを識別できないため、判断を取得していません（{reason}）。" + NOT_ABSENCE
    else:
        message = f"判断の記録を取得できませんでした（{detail}）。" + NOT_ABSENCE
    return {"retrieval": retrieval, "outcome": "failed", "project": project, "message": message, "snapshot": snapshot}


# --- 項目の整形（長い文字列は省略し、省略したことを残す） ---


def clip(text, limit=MAX_FIELD_CHARS):
    """(文字列, 省略したか)。limit を超えた分を省き、省いた文字数を書く。limit が None なら省かない。"""
    if text is None:
        return None, False
    text = str(text)
    if limit is None or len(text) <= limit:
        return text, False
    return text[:limit] + f"…（以下 {len(text) - limit}文字省略）", True


def approval(state, decision):
    """人が文面を見て承認した操作 {id, at}。承認の操作の記録が無ければ None（未承認という意味ではない）。"""
    change = state["changes"].get(decision["approved_by"])
    return change and {"id": change["change_id"], "at": change.get("timestamp")}


def pointed_text(candidate, limit=MAX_FIELD_CHARS):
    """利用者の「推奨どおり」などが指していた、AI の案 (文字列か None, 省略したか)。"""
    return clip("\n".join(q["quote"] for q in (candidate or {}).get("ai", ())) or None, limit)


def brief(state, decision, limit=MAX_FIELD_CHARS):
    """判断か目的1件の要約。省略した項目は truncated に名前を残す。目的の文は、省略しない。"""
    purpose = decision["purpose"]
    item = {"id": decision["id"], "kind": decision["kind"], "status": decision["status"]}
    truncated = []
    for key in ("statement", "reason", "effective_text", "evidence"):
        value, cut = (decision["statement"], False) if purpose and key == "statement" else clip(decision.get(key), limit)
        if value:
            item[key] = value
        if cut:
            truncated.append(key)
    for key in ("supersedes", "superseded_by"):
        if decision.get(key):
            item[key] = decision[key]
    if decision.get("targets"):
        item["targets"] = list(decision["targets"])
    if purpose:
        item["purpose"] = {"role": purpose["role"], "related": list(purpose["related"]), "about_time": purpose.get("about_time")}
    if decision["nature"]:
        item["nature"] = decision["nature"]
    pointed, cut = pointed_text(decision["candidate"], limit)
    if pointed:
        item["ai_proposal"] = pointed
    if cut:
        truncated.append("ai_proposal")
    item["approved"] = approval(state, decision)
    item["uttered_at"] = decision.get("uttered_at")
    item["recorded_at"] = decision.get("recorded_at")
    end = decision.get("end")
    if end:
        item["end"] = {"operation": end.get("operation")}
        for key in ("end_evidence", "change_reason"):
            value, cut = clip(end.get(key), limit)
            if value:
                item["end"][key] = value
            if cut:
                truncated.append(f"end.{key}")
    if truncated:
        item["truncated"] = truncated
    return item


def proposal_brief(state, proposal):
    target = state["decisions"][proposal["target_decision_id"]]
    statement, _ = clip(target["statement"])
    item = {
        "id": proposal["proposal_id"],
        "operation": proposal["operation"],
        "target_id": target["id"],
        "target_kind": target["kind"],
        "target_statement": statement,
    }
    utterance, cut = clip(proposal.get("utterance") or proposal.get("evidence"), MAX_UTTERANCE_CHARS)
    item["utterance"] = utterance
    if proposal.get("new_decision_id"):
        new = state["decisions"][proposal["new_decision_id"]]
        item["new_decision_id"], item["new_kind"] = new["id"], new["kind"]
        item["new_statement"], _ = clip(new["statement"])
    problem = dm.proposal_problem(state, proposal)
    if problem:
        item["problem"] = problem
    if cut:
        item["truncated"] = ["utterance"]
    return item


# --- リポジトリとの照合（存在の確認だけ。作成・削除・移動はしない） ---


def path_candidates(decision):
    """判断の対象と内容から、パスらしい語を集める（重複は除く）。"""
    tokens = []
    for value in list(decision.get("targets") or []) + dm.PATH_LIKE.findall(decision["statement"]):
        value = value.strip()
        if ("/" in value or "\\" in value or "." in value) and value not in tokens:
            tokens.append(value)
    return tokens


MAX_LINK_STEPS = 40  # リンクをたどる回数の上限（ループの検出）


def _inside(root, path):
    """path が root の中か（文字列だけで判定し、ファイルシステムには触れない）。"""
    root, path = (os.path.normcase(os.path.normpath(x)) for x in (root, path))
    try:
        return os.path.commonpath([root, path]) == root
    except ValueError:  # 別のドライブなど
        return False


def _is_absolute(text):
    return (PureWindowsPath(text).is_absolute() or bool(PureWindowsPath(text).drive)
            or PurePosixPath(text).is_absolute() or text.startswith(("\\", "/")))


def _parts(text):
    return [part for part in re.split(r"[\\/]+", text) if part not in ("", ".")]


def _is_link(st):
    """シンボリックリンクか、Windows のジャンクション（マウントポイント）か。"""
    if stat.S_ISLNK(st.st_mode):
        return True
    return getattr(st, "st_reparse_tag", 0) == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1)


def _link_target(path):
    """リンクそのものに書かれた行き先（行き先は開かない）。Windows の長いパスの接頭辞（\\\\?\\ など）は外す。"""
    target = os.readlink(path)
    for prefix in ("\\\\?\\UNC\\", "\\??\\UNC\\"):
        if target.startswith(prefix):
            return "\\\\" + target[len(prefix):]
    for prefix in ("\\\\?\\", "\\??\\"):
        if target.startswith(prefix):
            return target[len(prefix):]
    return target


def check_path(root, token):
    """リポジトリの中の相対パスとして存在を確かめる。(結果, 説明)。

    リポジトリの外のパスには一切触れない（存在の確認も、リンクの解決も、内容の読み込みもしない）。
    - 絶対パス（C:/…、/…、\\\\server\\…）: 文字列だけで REPO_OUTSIDE
    - パスを1要素ずつたどる。`..` は文字列の操作で親に移り、リポジトリの外に出るなら、その先に触れずに REPO_OUTSIDE
    - 各要素は lstat（リンクそのものの情報）で調べる。シンボリックリンク・ジャンクションは readlink（リンクに書かれた
      行き先の文字列）を読み、行き先がリポジトリの外なら、行き先に触れずに REPO_OUTSIDE
    - ワイルドカード・制御文字・リンクのループ・OS のエラーは REPO_UNCHECKED
    REPO_OUTSIDE と REPO_UNCHECKED は「存在しない」とは扱わない。
    """
    if any(ord(c) < 32 or ord(c) == 127 for c in token) or WILDCARD.search(token):
        return REPO_UNCHECKED, "パスとして確かめられません"
    if _is_absolute(token):
        return REPO_OUTSIDE, "絶対パスのため参照しません"
    root = str(root)
    current = root
    queue = _parts(token)
    steps = 0
    try:
        while queue:
            part = queue.pop(0)
            if part == "..":
                parent = os.path.dirname(current)
                if not _inside(root, parent):
                    return REPO_OUTSIDE, "親ディレクトリの参照でリポジトリの外に出るため参照しません"
                current = parent
                continue
            following = os.path.join(current, part)
            if not _inside(root, following):
                return REPO_OUTSIDE, "リポジトリの外を指すため参照しません"
            st = os.lstat(following)
            if not _is_link(st):
                current = following
                continue
            steps += 1
            if steps > MAX_LINK_STEPS:
                return REPO_UNCHECKED, "リンクをたどる回数が多すぎます（ループの可能性）"
            target = _link_target(following)
            if _is_absolute(target):
                if ".." in _parts(target):
                    return REPO_UNCHECKED, "リンクの行き先を確かめられません"
                target = os.path.normpath(target)
                if not _inside(root, target):
                    return REPO_OUTSIDE, "リンクがリポジトリの外を指すため参照しません"
                current, queue = root, _parts(os.path.relpath(target, root)) + queue
            else:
                queue = _parts(target) + queue  # 相対の行き先は、リンクのあるディレクトリから
    except (FileNotFoundError, NotADirectoryError):
        return REPO_MISSING, None
    except (OSError, ValueError) as e:
        return REPO_UNCHECKED, f"確かめられませんでした（{type(e).__name__}）"
    return REPO_EXISTS, None


def repo_check(repo, decisions):
    """表示する判断について、対象のパスの存在を調べる。{status, rows, omitted}。ディレクトリの一覧は取らない。"""
    if not repo:
        return None
    try:
        root = Path(os.path.realpath(repo))
        is_dir = root.is_dir()
    except (OSError, ValueError) as e:
        return {"status": "unavailable", "detail": f"リポジトリを確かめられません: {repo} ({e})", "rows": [], "omitted": 0}
    if not is_dir:
        return {"status": "unavailable", "detail": f"リポジトリのディレクトリがありません: {repo}", "rows": [], "omitted": 0}
    rows = []
    for decision in decisions:
        for token in path_candidates(decision):
            result, detail = check_path(root, token)
            note = None
            end = decision.get("end") or {}
            if decision["status"] == dm.STATUS_ACTIVE and result == REPO_MISSING:
                note = "有効な判断の対象が、リポジトリのこのパスに見つかりません"
            elif (
                decision["status"] in dm.PAST_STATUSES
                and result == REPO_EXISTS
                and any(word in (end.get("end_evidence") or "") for word in DELETION_EXPRESSIONS)
            ):
                note = "終了の記録に削除の表現がありますが、このパスに存在します（確認してください）"
            rows.append({"decision_id": decision["id"], "status": decision["status"], "path": token,
                         "result": result, "detail": detail, "note": note})
    # 印のある行を先に残す
    rows.sort(key=lambda r: r["note"] is None)
    shown = rows[:MAX_REPO_ROWS]
    return {"status": "checked", "root": str(root), "rows": shown, "omitted": len(rows) - len(shown)}


# --- 公開する処理 ---


def load_context(store, project_value, repo=None, now=None):
    """作業開始時に渡す、現在のプロジェクトの目的と判断。戻り値は dict（retrieval・outcome・message・snapshot ほか）。

    有効な判断は、全件を active に入れる（古い順）。目的は purposes に分け、当初の目的は、置き換えた後も必ず示す。
    """
    project, project_problem = resolve_project(project_value)
    if project is None:
        snapshot = {"store": str(store) if store else None, "retrieved_at": now or now_text()}
        return _failed(None, PROJECT_UNKNOWN, None, snapshot, project_problem)
    problem, detail, state, snapshot = read_store(store, now)
    if problem:
        return _failed(project, problem, detail, snapshot)
    everything = dm.project_decisions(state, project)
    decisions, purposes = ([d for d in everything if d["kind"] == kind] for kind in (dm.KIND_DECISION, dm.KIND_PURPOSE))
    active, aims = ([d for d in group if d["status"] == dm.STATUS_ACTIVE] for group in (decisions, purposes))
    waiting = dm.open_proposals(state, project)
    proposals, active_total, pending_total = waiting[:dm.MAX_PENDING_ITEMS], len(active), len(waiting)
    omitted = {"active": 0, "pending": pending_total - len(proposals)}
    if not everything:
        retrieval = NO_RECORDS
        message = (
            f"プロジェクト {project} の判断は1件も記録されていません。プロジェクト名が正しいか確認してください"
            "（名前は完全一致で、ほかのプロジェクトの記録は使いません）。" + NOT_ABSENCE
        )
    elif omitted["pending"]:
        retrieval = PARTIAL
        message = (
            f"上限のため、確認待ちの変更は一部だけを示します（有効な判断 {active_total} 件中 {active_total} 件、"
            f"確認待ち {pending_total} 件中 {len(proposals)} 件）。"
        )
    elif active_total == 0:
        retrieval = NONE_ACTIVE
        others = "目的の記録はあります" if purposes and not decisions else "終了・置き換え済みや取り消し済みの記録はあります"
        message = f"このプロジェクトに現在有効な判断はありません（{others}）。"
    else:
        retrieval = COMPLETE
        message = f"有効な判断 {active_total} 件をすべて示します。"
    predecessors = [state["decisions"][d["supersedes"]] for d in active if d.get("supersedes")]
    past = [d for d in decisions if d["status"] in dm.PAST_STATUSES]
    initial = dm.initial_purpose(state["decisions"], project)
    return {
        "retrieval": retrieval,
        "outcome": "obtained",
        "project": project,
        "message": message,
        "snapshot": snapshot,
        "purposes": {
            "initial": initial and brief(state, initial),  # None は未登録
            "active": [brief(state, d) for d in aims],
            "past_total": sum(d["status"] in dm.PAST_STATUSES for d in purposes),
        },
        "active": [brief(state, d) for d in active],
        "active_total": active_total,
        "approved_total": sum(bool(d["approved_by"]) for d in active),
        "pending": [proposal_brief(state, p) for p in proposals],
        "pending_total": pending_total,
        "omitted": omitted,
        "replaced_by_active": [brief(state, d) for d in predecessors],
        "past_total": len(past),
        "repo_check": repo_check(repo, list({d["id"]: d for d in active + predecessors + past}.values())),
        "integrity": dict(INTEGRITY),
    }


def _read_for_project(store, project_value, now, at=None):
    """show / search / pending / history の共通の読み込み。(結果の土台, 状態, プロジェクト)。失敗なら状態は None。"""
    project, project_problem = resolve_project(project_value)
    if project is None:
        snapshot = {"store": str(store) if store else None, "retrieved_at": now or now_text()}
        return _failed(None, PROJECT_UNKNOWN, None, snapshot, project_problem), None, None
    problem, detail, state, snapshot = read_store(store, now, at)
    if problem:
        return _failed(project, problem, detail, snapshot), None, project
    retrieval = COMPLETE if dm.project_decisions(state, project) else NO_RECORDS
    return ({"retrieval": retrieval, "outcome": "obtained", "project": project, "snapshot": snapshot,
             "integrity": dict(INTEGRITY)}, state, project)


def show_decision(store, project_value, decision_id, now=None):
    """判断か目的1件の詳細（省略しない）。別のプロジェクトの ID は、存在しない ID と同じ扱いにする。"""
    result, state, project = _read_for_project(store, project_value, now)
    if state is None:
        return result
    decision = state["decisions"].get(decision_id)
    if decision is None or decision["project"] != project:
        result.update({"found": False, "message": f"プロジェクト {project} に {decision_id} という判断はありません"})
        return result
    keys = ("id", "kind", "status", "statement", "purpose", "nature", "nature_basis", "reason", "targets", "effective_text", "evidence",
            "utterance", "context_evidence", "uttered_at", "recorded_at", "updated_at", "supersedes", "superseded_by", "related",
            "target_sources", "context_source", "end", "candidate", "presented", "approval_input")
    result.update({"found": True, "decision": {**{k: decision.get(k) for k in keys}, "approved": approval(state, decision)}})
    return result


def search_decisions(store, project_value, words, now=None):
    """終了・置き換え済みを含めて、部分一致で探す（すべての語を含むもの）。取り消した判断は含めない。"""
    result, state, project = _read_for_project(store, project_value, now)
    if state is None:
        return result
    keywords = [k for k in dm.normalize(" ".join(words)).split() if k]
    own = [d for d in dm.project_decisions(state, project) if d["status"] != dm.STATUS_REVERTED]

    def haystack(d):
        end = d.get("end") or {}
        parts = [d["statement"], d.get("reason") or "", d.get("evidence") or "", d.get("effective_text") or "",
                 *d.get("targets", []), end.get("end_evidence") or "", end.get("change_reason") or ""]
        return dm.normalize("\n".join(parts))

    hits = [d for d in own if keywords and all(k in haystack(d) for k in keywords)]
    result.update({
        "query": list(words),
        "hits": [brief(state, d) for d in hits[:MAX_SEARCH_HITS]],
        "hits_total": len(hits),
        "omitted": max(0, len(hits) - MAX_SEARCH_HITS),
        "message": (
            f"{len(hits)} 件見つかりました。" if hits else
            "見つかりませんでした。部分一致の検索なので、言い換えた記録が存在する可能性があります。"
        ),
    })
    return result


def open_pending(store, project_value, now=None):
    """確認待ち（すべて。確定できない理由も付ける）。"""
    result, state, project = _read_for_project(store, project_value, now)
    if state is None:
        return result
    proposals = dm.open_proposals(state, project)
    result.update({
        "pending": [proposal_brief(state, p) for p in proposals],
        "pending_total": len(proposals),
        "message": f"確認待ちは {len(proposals)} 件です（確定していません）。",
    })
    return result


# 履歴のできごとの ID が入っている項目
REFERENCES = {dm.EVENT_ADD: "change_id", dm.EVENT_CHANGE: "change_id", dm.EVENT_PROPOSE: "proposal_id",
              dm.EVENT_REJECT: "reject_id", dm.EVENT_REVERT: "revert_id"}


def history(store, project_value, at=None, now=None):
    """目的と判断の履歴。述べた日時、登録した日時、何を何で変えたか（理由つき）を、書かれた順に並べる。

    終了・置き換え・却下・登録の取り消しをしたものも、すべて入れる（件数の上限は無い）。at（日時）を渡すと、その日時までに書かれた記録
    だけで求めた、その時点の状態。その後に書かれた、このプロジェクトの記録の件数を later に示す。
    """
    result, state, project = _read_for_project(store, project_value, now, at)
    if state is None:
        return result
    told = {d["id"]: [] for d in dm.project_decisions(state, project)}
    for event in state["events"]:
        kind = event["event"]
        about = state["changes"][event["change_id"]] if kind == dm.EVENT_REVERT else event
        entry = {"event": kind, "id": event.get(REFERENCES[kind]), "recorded_at": event.get("timestamp")}
        for key, source in (("operation", "operation"), ("target_id", "target_decision_id"), ("new_id", "new_decision_id"),
                            ("reason", "change_reason"), ("evidence", "end_evidence"), ("uttered_at", "uttered_at")):
            if event.get(source):
                entry[key] = event[source]
        pointed, _ = pointed_text(event.get("candidate"), None)
        if pointed:
            entry["ai_proposal"] = pointed
        if kind == dm.EVENT_REVERT:  # 何を取り消したか（登録なら operation は無い）
            entry["reverted"], entry["operation"] = event["change_id"], about.get("operation")
        if kind in (dm.EVENT_ADD, dm.EVENT_CHANGE):
            entry["approved"] = event.get("mode") == dm.MODE_CONFIRMED
        for decision_id in {about.get("decision_id"), about.get("target_decision_id"), about.get("new_decision_id")} & told.keys():
            told[decision_id].append(entry)
    items = [{**brief(state, state["decisions"][k], limit=None), "events": events} for k, events in told.items()]
    later = sum(e.get("project") == project for e in state["later"])
    result.update({
        "as_of": at and at.isoformat(timespec="seconds"),
        "later": later,
        "initial_purpose": (dm.initial_purpose(state["decisions"], project) or {}).get("id"),
        "items": items,
        "message": (f"目的と判断の記録は {len(items)} 件です。" if items else
                    f"この時点までに登録された記録はありません（その後の記録は {later} 件あります）。" if later else
                    f"プロジェクト {project} の記録はありません（名前は完全一致です）。" + NOT_ABSENCE),
    })
    return result
