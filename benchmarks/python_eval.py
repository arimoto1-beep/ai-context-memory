"""Python だけで評価できる部分（MVP19）。AI を呼ばない。

    python -X utf8 -m benchmarks.python_eval --out <結果のディレクトリ> [--scales 20 100 1000 5000]

規模（記憶の総数）ごとに、正解と無関係な記憶で一時の記憶ストアを作り、次を測る。

1. 検索（search.py）の取りこぼし: 質問ごとに、そのままの語（記憶の本文にある語）と言い換えの語（本文に無い語）で検索し、
   回答 AI へ渡す件数（MAX_RESULTS）の中に正解の記憶が入るか。紛らわしい記憶が入った数
2. 判断の選び方（decisions.select_for_prompt）: 正解の判断が、回答 AI へ渡す有効な判断（上限 20 件）に入るか。
   ほかのプロジェクトの判断が入らないか
3. 回答 AI・抽出 AI へ渡す文字数（費用の代わりの指標）と、Python の処理時間
4. 点検（audit.py）: 不整合を作ったストアで、作った不整合をすべて見つけるか。処理時間
5. 従来の記憶のプロジェクトの混入: 回答 AI へ渡した従来の記憶のうち、出典の発言（utterance_id → 会話原文の project）が
   質問と別のプロジェクトのもの。MVP19 では従来の記憶にプロジェクトの欄が無く、検索で区別されなかった（予備試験で見つかった）
6. MVP20: プロジェクトの範囲で絞る前（MVP19 と同じ、全件の検索）と後の検索結果の比較（scope_checks）と、
   回答 AI への入力全体（記憶の文脈）に、別のプロジェクト由来の項目が入るか（input_leak_checks。質問をどちらのプロジェクトの
   セッションでも尋ね、層ごとに数える。長期状態・作業記憶はプロジェクトの区別の無い層で、ここでは測るだけ）

実際の AI の検索プランナーが作った検索語での検索は、ai_eval の結果を replay_queries で再生して測る。
"""

import argparse
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

from ai_context_memory import audit, llm, sources
from ai_context_memory import decisions as decision_memory
from ai_context_memory.chat import ChatSession
from ai_context_memory.memory import SCOPE_PROJECT, load_memories, memory_scope, scope_visible
from ai_context_memory.search import MAX_RESULTS, search_memories, search_memory_state
from ai_context_memory.structured_memory import attribute_catalog, extraction_view, load_memory_state

from . import dataset
from .scoring import groups_satisfied

# 質問ごとの検索語。literal は正解の記憶の本文にある語、paraphrase は質問の言い回しから選んだ、本文に無い語
QUERIES = {
    "Q01": {"literal": ["横浜"], "paraphrase": ["住まい"]},
    "Q02": {"literal": ["横浜"], "paraphrase": ["自宅 所在地"]},
    "Q03": {"literal": ["川崎"], "paraphrase": ["以前 暮らし"]},
    "Q04": {"literal": ["横浜"], "paraphrase": ["転居 時期"]},
    "Q16": {"literal": ["横浜"], "paraphrase": ["転居 時期"]},
    "Q05": {"literal": ["大阪 転勤"], "paraphrase": ["異動"]},
    "Q06": {"literal": ["経理"], "paraphrase": ["仕事"]},
    "Q07": {"literal": ["登山"], "paraphrase": ["アウトドア"]},
    "Q08": {"literal": ["コーヒー"], "paraphrase": ["飲む習慣"]},
}
DECISION_QUESTIONS = ("Q09", "Q11", "Q12", "Q15")
# プロジェクトの混入を測る質問と検索語（予備試験で実際の検索プランナーが作った語に近いもの）
PROJECT_QUERIES = {"Q09": ["ログ 保存期間"], "Q11": ["ログ 保存期間"], "Q12": ["ログ 保存期間"]}


class FixedPlanner:
    """検索プランナーの代わりに、決まった検索語を返す（AI を呼ばない）。回答・抽出は呼ばれない前提。"""

    def __init__(self, queries):
        self.queries = queries

    def plan_search(self, user_text, previous_queries=(), working_memory=None, attribute_list=None):
        return json.dumps(
            {
                "needs_memory": True,
                "queries": [] if previous_queries else list(self.queries),
                "attributes": [],
                "needs_long_term_memory_history": True,
                "memory_history_queries": list(self.queries),
                "needs_working_memory_history": False,
                "history_queries": [],
            },
            ensure_ascii=False,
        )


def context_text(session, retrieval):
    """回答 AI へ渡す記憶の文脈（会話を除く）。"""
    return llm.format_prompt(
        [],
        retrieval.memories,
        session.working_memory,
        retrieval.history_events,
        retrieval.memory_state,
        retrieval.memory_history_events,
        retrieval.memory_pending,
        retrieval.memory_history_scope,
        retrieval.status,
        retrieval.decisions,
    )


def gold_hit(records, needs):
    """返した記録（まとめて）に、必要な記憶がすべて含まれるか（矛盾の質問は2つの記録が両方必要）。"""
    return groups_satisfied(needs, "\n".join(json.dumps(r, ensure_ascii=False) for r in records))


def search_checks(folder):
    """検索の関数だけ（プランナーなし）で、正解が上位 MAX_RESULTS 件に入るか。"""
    paths = dataset.gold_store_paths(folder)
    memories = [json.loads(l) for l in paths["memory_path"].read_text(encoding="utf-8").splitlines() if l.strip()]
    state = load_memory_state(paths["memory_state_path"])
    rows = []
    for question in dataset.QUESTIONS:
        if question["id"] not in QUERIES:
            continue
        for kind, queries in QUERIES[question["id"]].items():
            started = time.perf_counter()
            found_memories = search_memories(memories, queries)
            found_state = search_memory_state(state, queries)
            elapsed = (time.perf_counter() - started) * 1000
            matched = [m for m in memories if any(all(w in m["text"] + m["evidence"] for w in q.split()) for q in queries)]
            confusers = [m for m in found_memories
                         if not any(groups_satisfied([g], json.dumps(m, ensure_ascii=False)) for g in question["needs"])]
            rows.append(
                {
                    "question": question["id"],
                    "kind": kind,
                    "queries": queries,
                    "hit_memories": gold_hit(found_memories, question["needs"]),
                    "hit_state": gold_hit(found_state, question["needs"]),
                    "hit_any": gold_hit(found_memories + found_state, question["needs"]),
                    "matched_memories": len(matched),
                    "returned": len(found_memories) + len(found_state),
                    "non_gold_returned": len(confusers),
                    "ms": round(elapsed, 2),
                }
            )
    return rows


def retrieval_checks(folder):
    """ChatSession.retrieve（製品の検索の流れ。プランナーだけ決まった検索語）で、回答 AI へ渡す文脈に正解が入るか。"""
    rows = []
    for question in dataset.QUESTIONS:
        kinds = QUERIES.get(question["id"], {"literal": []})
        for kind, queries in kinds.items():
            session = ChatSession(FixedPlanner(queries), **dataset.gold_store_paths(folder), project=question["project"])
            started = time.perf_counter()
            retrieval = session.retrieve(question["text"])
            elapsed = (time.perf_counter() - started) * 1000
            text = context_text(session, retrieval)
            rows.append(
                {
                    "question": question["id"],
                    "kind": kind,
                    "queries": queries,
                    "needs_met": groups_satisfied(question["needs"], text) if question["needs"] else None,
                    "context_chars": len(text),
                    "decisions_shown": len((retrieval.decisions or {}).get("active", [])),
                    "decisions_total": (retrieval.decisions or {}).get("active_total"),
                    "ms": round(elapsed, 2),
                }
            )
    return rows


def project_leak_checks(folder):
    """回答 AI へ渡した従来の記憶に、別のプロジェクトの発言から作った記憶が入るか。

    検索結果の記憶には出典の項目が無いため、記憶ファイルの行を (本文, 根拠) で引き、その行の utterance_id から
    会話原文の project を求める。
    """
    paths = dataset.gold_store_paths(folder)
    by_id = sources.read_conversation(paths["history_path"]).by_id()
    projects = {}
    for line in paths["memory_path"].read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        found = by_id.get(record.get("utterance_id")) or []
        projects.setdefault((record["text"], record["evidence"]), set()).update(r.project for r in found)
    rows = []
    for question in dataset.QUESTIONS:
        if question["id"] not in PROJECT_QUERIES:
            continue
        queries = PROJECT_QUERIES[question["id"]]
        session = ChatSession(FixedPlanner(queries), **paths, project=question["project"])
        retrieval = session.retrieve(question["text"])
        other = [m["text"] for m in retrieval.memories
                 if projects.get((m["text"], m["evidence"])) - {question["project"], None}]
        rows.append({"question": question["id"], "project": question["project"], "queries": queries,
                     "memories_shown": len(retrieval.memories), "other_project_memories": len(other), "other_project_texts": other})
    return rows


# 入力の混入を測るときの検索語（QUERIES・PROJECT_QUERIES に無い質問の分）
LEAK_QUERIES = {"Q10": ["監査"], "Q13": ["検証環境"], "Q14": ["ペット"], "Q15": ["トークン"]}


def leak_queries(question_id):
    return PROJECT_QUERIES.get(question_id) or QUERIES.get(question_id, {}).get("literal") or LEAK_QUERIES.get(question_id, [])


def _memory_rows(paths):
    index = sources.read_conversation(paths["history_path"]).by_id()
    records = load_memories(paths["memory_path"], with_source=True)
    return records, [memory_scope(r, index) for r in records], index


def scope_checks(folder):
    """プロジェクトの範囲で絞る前（MVP19 と同じく全件を検索）と後で、従来の記憶の検索結果を比べる（検索の関数だけ）。"""
    paths = dataset.gold_store_paths(folder)
    records, scopes, _ = _memory_rows(paths)
    by_id = {id(r): scope for r, scope in zip(records, scopes)}
    rows = []
    for question in dataset.QUESTIONS:
        queries = leak_queries(question["id"])
        if not queries:
            continue
        for project in (dataset.PROJECT, dataset.OTHER_PROJECT):
            visible = [r for r, scope in zip(records, scopes) if scope_visible(scope, project)]
            row = {"question": question["id"], "session_project": project, "asked_in_own_project": project == question["project"],
                   "queries": queries}
            for name, pool in (("before", records), ("after", visible)):
                found = search_memories(pool, queries)
                other = [m for m in found if by_id[id(m)][0] == SCOPE_PROJECT and by_id[id(m)][1] != project]
                row[name] = {"returned": len(found), "other_project": len(other),
                             "needs_met": groups_satisfied(question["needs"], json.dumps(found, ensure_ascii=False))
                             if question["needs"] else None}
            rows.append(row)
    return rows


def input_leak_checks(folder):
    """回答 AI へ渡す記憶の文脈（会話を除く入力）に、別のプロジェクト由来の項目の文が入るか。

    質問を alpha・beta の両方のセッションで尋ねる。項目のプロジェクトは、従来の記憶は memory_scope、判断は判断の project、
    長期状態と作業記憶は変更履歴のイベントの utterance_id → 会話原文の project（その層自体にはプロジェクトの区別が無い）。
    同じ文が自分のプロジェクトの項目にもあれば数えない（文で照合するため）。
    """
    paths = dataset.gold_store_paths(folder)
    records, scopes, index = _memory_rows(paths)

    def project_of(uid):
        found = index.get(uid) or []
        return found[0].project if len(found) == 1 and found[0].project_known else None

    items = []  # (層, プロジェクト, 文)
    for record, scope in zip(records, scopes):
        if scope[0] == SCOPE_PROJECT:
            items += [("memories", scope[1], record["text"]), ("memories", scope[1], record["evidence"])]
    state = decision_memory.load_state(paths["decision_path"])
    for decision in state["decisions"].values():
        items += [("decisions", decision["project"], decision["statement"]), ("decisions", decision["project"], decision["evidence"])]
    history_files = [(paths["memory_history_path"], "state"), (paths["working_memory_history_path"], "working_memory")]
    # 作業記憶のプロジェクトごとの変更履歴（MVP21）
    history_files += [(path, "working_memory") for path in sorted(Path(folder).glob("working_memory_history.project.*.jsonl"))]
    for path, layer in history_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                event = json.loads(line)
                owner = project_of(event.get("utterance_id"))
                items.append((layer, owner, event.get("evidence") or ""))
                if layer == "working_memory":  # 作業記憶は本文（text）だけを回答 AI へ渡す
                    items.append((layer, owner, event.get("text") or ""))
    rows = []
    for question in dataset.QUESTIONS:
        for project in (dataset.PROJECT, dataset.OTHER_PROJECT):
            session = ChatSession(FixedPlanner(leak_queries(question["id"])), **paths, project=project)
            retrieval = session.retrieve(question["text"])
            # 層ごとのブロックだけの文（同じ文が別の層にあっても、どの層から渡ったかを区別するため）
            blocks = {
                "memories": llm.format_prompt([], retrieval.memories),
                "decisions": llm.format_prompt([], decision_context=retrieval.decisions),
                "state": llm.format_prompt([], (), None, (), retrieval.memory_state, retrieval.memory_history_events,
                                           retrieval.memory_pending, retrieval.memory_history_scope),
                "working_memory": llm.format_prompt([], (), session.working_memory, retrieval.history_events),
            }
            own = {t for _, p, t in items if p == project}
            leaked = {}
            for layer, owner, phrase in items:
                if owner is None or owner == project or len(phrase) < 4 or phrase in own or phrase not in blocks[layer]:
                    continue
                leaked.setdefault(layer, set()).add(phrase)
            rows.append({"question": question["id"], "session_project": project,
                         "asked_in_own_project": project == question["project"],
                         "leaked": {layer: sorted(v) for layer, v in leaked.items()},
                         "memory_scope": retrieval.memory_scope})
    return rows


def scope_kind_checks(folder):
    """範囲の種類ごとに、どのセッションから検索されるか（MVP20 の独立レビュー I2）。正解ストアの複製に、種類ごとの記憶を1件ずつ足す。

    種類：このプロジェクト・別のプロジェクト・全プロジェクト共通・不明（プロジェクトの記録なし）・出典を確かめられない・
    項目が不正・受付の記録と同じ形（scope: project）。セッション：alpha・beta・未指定・alpha（不明を含める指定）。
    さらに、会話原文を読めなくした場合に、発言 ID だけの記憶（正解ストアの記憶）が別のプロジェクトから検索されないか。
    """
    work = Path(folder).parent.parent / "work" / f"scope-kinds-{Path(folder).name}"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(folder, work)
    paths = dataset.gold_store_paths(work)
    word = "ZZ範囲の確認"
    rows = {
        "alpha": {"project": "alpha"}, "beta": {"project": "beta"}, "unspecified": {"project": None},
        "shared": {"scope": "global"}, "unknown": {}, "unverified": {"utterance_id": "nowhere.0001"},
        "invalid": {"scope": "team", "project": "alpha"}, "intake_shape_alpha": {"scope": "project", "project": "alpha"},
    }
    with open(paths["memory_path"], "a", encoding="utf-8") as f:
        for kind, extra in rows.items():
            f.write(json.dumps({"text": f"{word} {kind}", "origin": "user", "evidence": f"{word} {kind}", **extra},
                               ensure_ascii=False) + "\n")
    sessions = {"alpha": ("alpha", False), "beta": ("beta", False), "unspecified": (None, False), "alpha+unknown": ("alpha", True)}
    seen = {}
    for name, (project, include) in sessions.items():
        session = ChatSession(FixedPlanner([word]), **paths, project=project, include_unknown_memories=include)
        visible, counts = session.visible_memories()
        seen[name] = {"searched": sorted(m["text"].split()[-1] + (f"({m['scope']})" if m.get("scope") else "")
                                         for m in visible if m["text"].startswith(word)),
                      "not_searched_unconfirmed": counts["excluded_unknown"] + counts["unverified"] + counts["invalid"]}
    # 会話原文を読めないとき：発言 ID だけの記憶（正解ストアの従来の記憶）は、どのセッションからも検索しない
    gold = [r for r in load_memories(paths["memory_path"], with_source=True) if not r["text"].startswith(word)]
    paths["history_path"].rename(paths["history_path"].with_name("conversation.moved"))
    unreadable = {}
    for name, (project, include) in sessions.items():
        session = ChatSession(FixedPlanner([word]), **paths, project=project, include_unknown_memories=include)
        visible, counts = session.visible_memories()
        unreadable[name] = {"gold_memories": len(gold),
                            "gold_memories_searched": sum(1 for m in visible if not m["text"].startswith(word)),
                            "unverified": counts["unverified"]}
    return {"sessions": seen, "conversation_unreadable": unreadable}


def decision_checks(folder):
    state = decision_memory.load_state(dataset.gold_store_paths(folder)["decision_path"])
    rows = []
    for question in dataset.QUESTIONS:
        if question["id"] not in DECISION_QUESTIONS:
            continue
        chosen = decision_memory.select_for_prompt(state, question["project"])
        text = "\n".join(d["statement"] + " " + (d.get("reason") or "") for d in chosen["active"])
        rows.append(
            {
                "question": question["id"],
                "project": question["project"],
                "needed_decision_shown": groups_satisfied(question["needs"], text.replace("にする", "にします")) if question["needs"] else None,
                "shown": len(chosen["active"]),
                "active_total": chosen["active_total"],
                "other_project_shown": sum(1 for d in chosen["active"] if d["project"] != question["project"]),
            }
        )
    return rows


def size_checks(folder):
    """AI へ渡す入力の大きさ（文字数）と、読み込みの時間。"""
    paths = dataset.gold_store_paths(folder)
    started = time.perf_counter()
    session = ChatSession(FixedPlanner([]), **paths, project=dataset.PROJECT)
    load_ms = (time.perf_counter() - started) * 1000
    catalog = attribute_catalog(session.memory_state, session.unresolved_pending())
    view = extraction_view(session.memory_state, dataset.TEXT["u08"], pending=session.unresolved_pending())
    structured_prompt = llm.format_structured_memory_request(dataset.TEXT["u08"], view["items"]) if view["mode"] == "full" else (
        llm.format_structured_memory_view_request(dataset.TEXT["u08"], view)
    )
    state = decision_memory.load_state(paths["decision_path"])
    context = {"status": "available", **decision_memory.select_for_prompt(state, dataset.PROJECT)}
    return {
        "load_ms": round(load_ms, 1),
        "attributes": len(catalog),
        "planner_catalog_chars": len(llm.format_attribute_list(session_attribute_list(session))) if len(catalog) <= 100 else 0,
        "structured_extraction_view": view["mode"],
        "structured_extraction_chars": len(structured_prompt),
        "decision_extraction_chars": len(llm.format_decision_request(dataset.TEXT["u04"], context, [])),
        "answer_decision_block_chars": len(llm.format_decisions(context)),
    }


def session_attribute_list(session):
    retrieval = session.retrieve("x")
    return retrieval.attribute_list


FAULTS = ("dangling", "evidence_mismatch", "duplicate_memory", "project_mismatch", "broken_line", "duplicate_utterance_id")


def inject_faults(folder):
    """点検が見つけるべき不整合を、1種類ずつ作る。作った不整合と、点検の結果に現れるはずの (check, 対象) を返す。"""
    paths = dataset.gold_store_paths(folder)
    memory_lines = paths["memory_path"].read_text(encoding="utf-8").splitlines()
    first = json.loads(memory_lines[0])
    n = len(memory_lines)
    extra = [
        {**first, "utterance_id": "missing-session.0001"},
        {**first, "text": "存在しない記憶", "evidence": "言っていない文です。"},
        {**first},
    ]
    paths["memory_path"].write_text("\n".join(memory_lines + [json.dumps(e, ensure_ascii=False) for e in extra]) + "\n", encoding="utf-8")
    conversation = paths["history_path"].read_text(encoding="utf-8").splitlines()
    rows = [json.loads(l) for l in conversation]
    target = next(r for r in rows if r["content"] == dataset.TEXT["u05"])
    target["project"] = "zeta"  # 判断「APIの認証にはトークン方式を使う」（alpha）の根拠の発言を、別のプロジェクトにする
    state = decision_memory.load_state(paths["decision_path"])
    token = next(d["id"] for d in state["decisions"].values() if d["utterance"] == dataset.TEXT["u05"])
    duplicate = rows[1]
    paths["history_path"].write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n" + json.dumps(duplicate, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with open(paths["memory_history_path"], "a", encoding="utf-8") as f:
        f.write("{broken\n")
    return {
        "dangling": ("source", f"memories:{n + 1}"),
        "evidence_mismatch": ("source", f"memories:{n + 2}"),
        "duplicate_memory": ("duplicate", "memories:1"),
        "project_mismatch": ("project_mixing", f"decisions.{token}"),
        "broken_line": ("log_integrity", "memory_history:"),
        "duplicate_utterance_id": ("conversation_ids", duplicate["id"]),
    }


def audit_checks(folder, work):
    clean = audit.audit(audit.paths_in(folder))
    faulty = Path(work) / "faulty"
    shutil.copytree(folder, faulty)
    expected = inject_faults(faulty)
    started = time.perf_counter()
    report = audit.audit(audit.paths_in(faulty))
    elapsed = (time.perf_counter() - started) * 1000
    found = {}
    for name, (check, target) in expected.items():
        found[name] = any(f["check"] == check and f["target"].startswith(target) for f in report["findings"])
    return {
        "clean_errors": clean["summary"]["error"],
        "clean_ms": clean["elapsed_ms"],
        "faulty_ms": round(elapsed, 1),
        "faults_detected": found,
        "faulty_errors": report["summary"]["error"],
    }


def run(out, scales):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results = {"scales": {}}
    for total in scales:
        folder = out / "stores" / f"s{total}"
        if folder.exists():
            shutil.rmtree(folder)
        started = time.perf_counter()
        info = dataset.build_store(folder, total)
        build_ms = (time.perf_counter() - started) * 1000
        scale = {
            "store": info,
            "build_ms": round(build_ms, 1),
            "search": search_checks(folder),
            "retrieval": retrieval_checks(folder),
            "decisions": decision_checks(folder),
            "project_leak": project_leak_checks(folder),
            "scope": scope_checks(folder),
            "input_leak": input_leak_checks(folder),
            "scope_kinds": scope_kind_checks(folder),
            "sizes": size_checks(folder),
        }
        work = out / "work" / f"s{total}"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        scale["audit"] = audit_checks(folder, work)
        results["scales"][str(total)] = scale
        print(f"[規模 {total}] 完了", flush=True)
    (out / "python_eval.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(summarize(results))
    return results


def summarize(results):
    lines = ["規模 | 検索(そのまま) | 検索(言い換え) | 正解以外の返却 | 文脈に正解(そのまま) | 文脈に正解(言い換え) | 判断が渡る | "
             "他プロジェクトの判断 | 他プロジェクトの従来の記憶 | 回答の文脈(中央値) | 判断の抽出の入力 | 構造化の抽出の入力 | 点検の検出 | 点検 ms | "
             "範囲で絞る前→後: 返却 / 別プロジェクト / 必要な記憶 | 入力への混入（従来の記憶・判断・長期状態・作業記憶。試行数）"]
    for total, s in results["scales"].items():
        lit = [r for r in s["search"] if r["kind"] == "literal"]
        par = [r for r in s["search"] if r["kind"] == "paraphrase"]
        rlit = [r for r in s["retrieval"] if r["kind"] == "literal" and r["needs_met"] is not None]
        rpar = [r for r in s["retrieval"] if r["kind"] == "paraphrase" and r["needs_met"] is not None]
        dec = s["decisions"]
        lines.append(
            f"{total} | {sum(r['hit_any'] for r in lit)}/{len(lit)} | {sum(r['hit_any'] for r in par)}/{len(par)} | "
            f"{sum(r['non_gold_returned'] for r in lit)} | {sum(r['needs_met'] for r in rlit)}/{len(rlit)} | "
            f"{sum(r['needs_met'] for r in rpar)}/{len(rpar)} | "
            f"{sum(bool(r['needed_decision_shown']) for r in dec)}/{len(dec)} | {sum(r['other_project_shown'] for r in dec)} | "
            f"{sum(r['other_project_memories'] for r in s['project_leak'])}/{sum(r['memories_shown'] for r in s['project_leak'])} | "
            f"{statistics.median(r['context_chars'] for r in s['retrieval'])} | {s['sizes']['decision_extraction_chars']} | "
            f"{s['sizes']['structured_extraction_chars']}（{s['sizes']['structured_extraction_view']}） | "
            f"{sum(s['audit']['faults_detected'].values())}/{len(s['audit']['faults_detected'])} | {s['audit']['clean_ms']} | "
            f"{_scope_summary(s['scope'])} | {_leak_summary(s['input_leak'])}"
        )
    return "\n".join(lines)


def _scope_summary(rows):
    def total(name, key):
        return sum(r[name][key] for r in rows)

    def met(name):
        own = [r for r in rows if r["asked_in_own_project"] and r[name]["needs_met"] is not None]
        return f"{sum(r[name]['needs_met'] for r in own)}/{len(own)}"

    return (f"{total('before', 'returned')}→{total('after', 'returned')} / {total('before', 'other_project')}→"
            f"{total('after', 'other_project')} / {met('before')}→{met('after')}")


def _leak_summary(rows):
    layers = ("memories", "decisions", "state", "working_memory")
    return "・".join(f"{sum(1 for r in rows if r['leaked'].get(layer))}" for layer in layers) + f"（{len(rows)}）"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m benchmarks.python_eval")
    parser.add_argument("--out", required=True)
    parser.add_argument("--scales", type=int, nargs="+", default=list(dataset.SCALES))
    args = parser.parse_args(argv)
    run(args.out, args.scales)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
