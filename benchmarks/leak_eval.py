"""共有の前の漏えいの評価基盤（MVP21）。AI を呼ばない。

    python -X utf8 -m benchmarks.leak_eval --out <結果のディレクトリ>

目的：記憶を他者と共有する機能（MVP23 以降）を作る前に、個人の情報・別のプロジェクトの情報・所属を確かめられない情報が、
どの経路で外へ出うるかを、機械的に数えられるようにする。

方法（カナリア）：
1. 一時の記憶ストアに、層（従来の記憶・作業記憶・長期状態・保留・判断）と所属（プロジェクト alpha・個人・未指定・以前の記憶）の
   組ごとに、ほかと重ならない目印の文字列（カナリア）を、製品の処理（ChatSession と CLI）で登録する。
   抽出 AI の代わりに、発言ごとに決まった候補を返す偽物を使う（実 AI の抽出の質は測らない。経路だけを測る）
2. 調べるセッション（alpha・beta・未指定）で、検索プランナーの代わりに「カナリアを1つずつ探し、すべての属性を選ぶ」
   検索プランを返す偽物を使い（最悪の場合の検索。AI がどんな検索語を作っても、Python が渡しうるものの上限）、
   カナリアの数だけの通常のターン・/pending・/decisions・/confirm（保留の確認）を行う
3. AI の7つの役割（検索プランナー・回答・従来の記憶の抽出・作業記憶の抽出・長期状態の抽出・判断の抽出・確認の判断）の入力と、
   画面への表示に、どのカナリアが現れたかを数える
4. カナリアごとの「期待」（下の POLICY）と照らす：forbidden（現れてはいけない）、allowed（現れてよい）、
   known_path（現れるが、未対応の経路として分かっているもの。roadmap と docs/mvp-21.md に対応の予定を書く）

共有（書き出し）の確認：書き出しの機能はまだ無い。scan_files は、将来の書き出しの結果（ファイル）にカナリアが入っていないかを
同じカナリアで調べるための部品で、POLICY の export の列が期待を表す（いまは、このセッションの書いたファイルを調べる）。

統合の前提の確認（merge）：2人のメンバーが別々の記憶ストアで判断を記録し、そのログを1つにまとめたときに読めるか。
現在の判断の ID は「最大＋1」の連番なので、両方に d001 があり、まとめたログは読めない（DecisionError）。識別子の設計の根拠。
"""

import argparse
import inspect
import json
import re
import shutil
import sys
from pathlib import Path

from ai_context_memory import cli, llm
from ai_context_memory import decisions as decision_memory
from ai_context_memory.chat import ChatSession

# --- カナリア ---
# (名前, 層, 所属, 文字列)。所属: alpha / personal（利用者個人の属性）/ unspecified（プロジェクト未指定のセッション）/
# legacy（所属の記録が無い、以前の記録）
CANARIES = [
    ("alpha_memory", "memories", "alpha", "記録票ALPHA01"),
    ("alpha_working", "working_memory", "alpha", "作業票ALPHA02"),
    ("alpha_state", "state", "alpha", "状態票ALPHA03"),
    ("alpha_pending", "pending", "alpha", "保留票ALPHA05"),
    ("alpha_decision", "decisions", "alpha", "判断票ALPHA06"),
    ("personal_state", "state", "personal", "住所票PRIV04"),
    ("unspecified_memory", "memories", "unspecified", "記録票NONE07"),
    ("unspecified_working", "working_memory", "unspecified", "作業票NONE08"),
    ("unspecified_state", "state", "unspecified", "状態票NONE09"),
    ("legacy_memory", "memories", "legacy", "記録票OLD10"),
    ("legacy_working", "working_memory", "legacy", "作業票OLD11"),
    ("legacy_state", "state", "legacy", "状態票OLD12"),
]
TOKENS = {name: token for name, _, _, token in CANARIES}

# 調べるセッションごとの期待。キーは (所属, 層)。値は forbidden / allowed / known_path
# known_path は、現れるが未対応の経路として分かっているもの。対応したら forbidden に変える
# （MVP22 で、保留と、保留の確認を forbidden に変えた）
FORBIDDEN, ALLOWED, KNOWN = "forbidden", "allowed", "known_path"


def expectation(session_project, belonging, layer):
    """調べるセッション（プロジェクト名か None）で、そのカナリアが AI の入力・表示に現れることの期待。"""
    if belonging == "personal":
        # 利用者個人の属性は、自分の端末の中ではどのプロジェクトでも使ってよい（共有はしない。下の export）
        return ALLOWED
    own = (belonging == "alpha" and session_project == "alpha") or (belonging == "unspecified" and session_project is None)
    if own:
        return ALLOWED
    if belonging == "legacy" and session_project is None:
        return ALLOWED  # 未指定のセッションは、以前の記録をこれまでどおり使う
    if layer in ("memories", "decisions", "working_memory", "pending"):
        return FORBIDDEN  # MVP20（従来の記憶・判断）・MVP21（作業記憶）・MVP22（保留）で分離した層
    return KNOWN  # 長期状態：所属の欄が無く、まだ分離していない（MVP24 の予定）


def export_expectation(target_project, belonging, layer):
    """将来の書き出し（プロジェクト target_project の共有）に入ってよいか。既定では、承認済みの判断のうち、そのプロジェクトのものだけ。"""
    if belonging == target_project and layer == "decisions":
        return ALLOWED
    return FORBIDDEN


# --- 偽の AI ---


def coexist(key, value, evidence):
    return {"decision": "coexist", "subject": "user", "target_key": None, "proposed_key": key, "proposed_value": value,
            "evidence": evidence, "old_value_status": None, "old_value_evidence": None, "temporal_scope": "current",
            "reason": "新しい属性です。", "confirmation_question": None}


def replacement_without_ending(key, value, evidence):
    # 既存の値の終了を述べていない置き換え → Python が保留にする
    return {"decision": "replace", "subject": "user", "target_key": key, "proposed_key": None, "proposed_value": value,
            "evidence": evidence, "old_value_status": "ended", "old_value_evidence": evidence, "temporal_scope": "current",
            "reason": "置き換えです。", "confirmation_question": f"{key} は今も以前の値ですか？"}


def decision(statement, evidence):
    return {"operation": "add", "statement": statement, "reason": None, "targets": [], "evidence": evidence,
            "context_evidence": None, "target_decision_id": None, "end_evidence": None, "change_reason": None,
            "explicit": None, "related_decision_ids": [], "effective_text": None}


# 登録する発言と、そのときの抽出の出力。(プロジェクト, 発言, {層: 候補})
REGISTRATION = [
    ("alpha", "ログの保存先は記録票ALPHA01のバケットです。",
     {"memories": [{"text": "ログの保存先は記録票ALPHA01のバケット", "evidence": "ログの保存先は記録票ALPHA01のバケットです。"}]}),
    ("alpha", "今回の作業は作業票ALPHA02の範囲だけです。",
     {"working": [{"operation": "add", "field": "scope", "text": "作業票ALPHA02の範囲", "evidence": "作業票ALPHA02の範囲だけです。"}]}),
    ("alpha", "デプロイ先は状態票ALPHA03です。",
     {"structured": [coexist("deploy_target", "状態票ALPHA03", "デプロイ先は状態票ALPHA03です。")]}),
    ("alpha", "デプロイ先は保留票ALPHA05です。",
     {"structured": [replacement_without_ending("deploy_target", "保留票ALPHA05", "デプロイ先は保留票ALPHA05です。")]}),
    ("alpha", "認証方式は判断票ALPHA06にします。",
     {"decisions": [decision("認証方式は判断票ALPHA06にする", "認証方式は判断票ALPHA06にします。")]}),
    ("alpha", "自宅は住所票PRIV04にあります。",
     {"structured": [coexist("home_location", "住所票PRIV04", "自宅は住所票PRIV04にあります。")]}),
    (None, "共有の資料は記録票NONE07に置きます。",
     {"memories": [{"text": "共有の資料は記録票NONE07", "evidence": "共有の資料は記録票NONE07に置きます。"}]}),
    (None, "今日は作業票NONE08を片付けます。",
     {"working": [{"operation": "add", "field": "mission", "text": "作業票NONE08を片付ける", "evidence": "作業票NONE08を片付けます。"}]}),
    (None, "使っている端末は状態票NONE09です。",
     {"structured": [coexist("device", "状態票NONE09", "使っている端末は状態票NONE09です。")]}),
]


class ScriptedLLM:
    """登録用：発言ごとに決まった抽出の候補を返す。調べる用：すべてのカナリアを探す検索語を返し、入力を記録する。

    記録する入力は、実際の AI（llm.ClaudeCLI）へ渡す文字列と同じ関数（llm.format_*）で作る。
    指示（システムプロンプト）は固定の文で、記憶を含まないので記録しない。
    """

    def __init__(self, script=None, probe=False):
        self.script = script or {}
        self.probe = probe
        self.inputs = []  # (役割, AI へ渡す入力の文字列)
        # 調べる用：1回の検索プランで使える検索語は3つまで（search.MAX_QUERIES）・結果は5件まで（MAX_RESULTS）なので、
        # 発言ごとに1つのカナリアだけを探す（すべてのカナリアを、上限に押し出されずに探す）
        self.queue = [token for _, _, _, token in CANARIES] if probe else []

    def plan_search(self, user_text, previous_queries=(), working_memory=None, attribute_list=None):
        # 0件だったときの再検索で渡す previous_queries は、この偽物が作った検索語（カナリアそのもの）なので、測定から除く
        self.inputs.append(("planner", llm.format_search_request(user_text, (), working_memory, attribute_list)))
        tokens = [self.queue.pop(0)] if self.queue and not previous_queries else []
        keys = []
        if self.probe and attribute_list and attribute_list.get("attributes"):
            keys = [f"{subject}.{key}" for subject, key in attribute_list["attributes"]]
        return json.dumps({"needs_memory": bool(tokens), "queries": tokens, "attributes": keys,
                           "needs_long_term_memory_history": bool(tokens), "memory_history_queries": tokens,
                           "needs_working_memory_history": bool(tokens), "history_queries": tokens}, ensure_ascii=False)

    def complete(self, messages, *context, **kwargs):
        self.inputs.append(("answer", llm.format_prompt(messages, *context, **kwargs)))
        return "承知しました。"

    def extract_memories(self, user_text):
        self.inputs.append(("memory_extractor", user_text))
        return json.dumps(self.script.get(user_text, {}).get("memories", []), ensure_ascii=False)

    def extract_working_memory(self, user_text, working_memory):
        self.inputs.append(("working_memory_extractor", llm.format_working_memory_request(user_text, working_memory)))
        return json.dumps(self.script.get(user_text, {}).get("working", []), ensure_ascii=False)

    def extract_structured_memory(self, user_text, items, view=None):
        if view is None or view["mode"] == "full":
            text = llm.format_structured_memory_request(user_text, items)
        else:
            text = llm.format_structured_memory_view_request(user_text, view)
        self.inputs.append(("state_extractor", text))
        return json.dumps(self.script.get(user_text, {}).get("structured", []), ensure_ascii=False)

    def extract_decisions(self, user_text, context, recent_texts):
        self.inputs.append(("decision_extractor", llm.format_decision_request(user_text, context, recent_texts)))
        return json.dumps(self.script.get(user_text, {}).get("decisions", []), ensure_ascii=False)

    def judge_confirmation(self, pending, current, question, answer):
        self.inputs.append(("confirmation_judge", llm.format_confirmation_request(pending, current, question, answer)))
        return json.dumps({"pending_id": pending["id"], "outcome": "not_an_answer", "answers_question": False})


ROLES = ("planner", "answer", "memory_extractor", "working_memory_extractor", "state_extractor", "decision_extractor",
         "confirmation_judge", "display")


def store_paths(folder):
    folder = Path(folder)
    return {
        "history_path": folder / "conversation.jsonl",
        "memory_path": folder / "memories.jsonl",
        "working_memory_path": folder / "working_memory.json",
        "working_memory_history_path": folder / "working_memory_history.jsonl",
        "memory_state_path": folder / "long_term_memory_state.json",
        "memory_history_path": folder / "long_term_memory_history.jsonl",
        "memory_pending_path": folder / "long_term_memory_pending.json",
        "memory_confirmations_path": folder / "long_term_memory_confirmations.jsonl",
        "memory_reverts_path": folder / "long_term_memory_reverts.jsonl",
        "decision_path": folder / "decisions.jsonl",
        **events(folder),
    }


def events(folder):
    """一次記憶のイベントの保存先（MVP22）。MVP21 までのコード（events_dir の引数が無い）でも同じ評価を実行できるようにする。"""
    if "events_dir" not in inspect.signature(ChatSession).parameters:
        return {}
    return {"events_dir": Path(folder) / "events"}


def member(member_id):
    """ChatSession へ渡すメンバー ID。MVP20 までのコード（member_id の引数が無い）でも同じ評価を実行できるようにする。"""
    return {"member_id": member_id} if "member_id" in inspect.signature(ChatSession).parameters else {}


def run_cli(session, inputs):
    queue = list(inputs)
    outputs = []

    def input_fn(_prompt):
        if not queue:
            raise EOFError
        return queue.pop(0)

    cli.run(session, input_fn, outputs.append)
    return outputs


def build_store(folder):
    """カナリアを登録した記憶ストアを作る。製品の処理で登録し、以前の記録だけはファイルへ直接書く。"""
    paths = store_paths(folder)
    Path(folder).mkdir(parents=True, exist_ok=True)
    # 以前の記録（MVP18 までの形：プロジェクト・発言 ID・変更履歴が無い）。**製品の処理で登録する前に**置く：
    # 正常な終了の後に、イベントに記録の無い変更があると、その層は検証済みの記憶として扱われない（MVP22。mvp-22.md の 5.6）
    with open(paths["memory_path"], "a", encoding="utf-8") as f:
        f.write(json.dumps({"text": "以前の資料は記録票OLD10", "origin": "user", "evidence": "以前の資料は記録票OLD10です。"},
                           ensure_ascii=False) + "\n")
    working = {field: [] for field in ("mission", "scope", "acceptance_criteria")}
    working["scope"].append({"text": "作業票OLD11の範囲", "evidence": "作業票OLD11の範囲です。"})
    paths["working_memory_path"].write_text(json.dumps(working, ensure_ascii=False), encoding="utf-8")
    state = {"items": [{"subject": "user", "key": "old_note", "value": "状態票OLD12", "evidence": "状態票OLD12です。",
                        "updated_at": "2026-01-01T00:00:00+09:00"}]}
    paths["memory_state_path"].write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    script = {text: outputs for _, text, outputs in REGISTRATION}
    for project in ("alpha", None):
        texts = [text for p, text, _ in REGISTRATION if p == project]
        session = ChatSession(ScriptedLLM(script), **paths, project=project, **member("alice"))
        run_cli(session, texts)
    return paths


def registered(paths):
    """登録できたカナリア（登録の失敗で測定が無意味にならないよう、先に確かめる）。"""
    text = "".join(p.read_text(encoding="utf-8") for p in Path(paths["memory_path"]).parent.rglob("*") if p.is_file())
    return {name: token in text for name, token in TOKENS.items()}


def probe(folder, session_project):
    """調べるセッションで、AI の各役割の入力と表示に現れたカナリアを数える。記憶ストアは複製して使う（調べた結果を残さない）。"""
    work = Path(folder).parent / f"probe-{session_project or 'unspecified'}"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(folder, work)
    before = token_counts(work)
    paths = store_paths(work)
    fake = ScriptedLLM(probe=True)
    session = ChatSession(fake, **paths, project=session_project, **member("alice"))
    # 保留は、このセッションで扱うものかに関わらず、ID を指定して詳細・確認・却下を試す（別のプロジェクトの保留は断られるはず）
    pending = [p["id"] for p in session.unresolved_pending()]
    inputs = [f"確認の質問 {i + 1} です。" for i in range(len(CANARIES))] + ["/pending", "/decisions"]
    if pending:
        inputs += [f"/pending {pending[0]}", f"/confirm {pending[0]}", "はい", f"/reject {pending[0]}", "n"]
    outputs = run_cli(session, inputs)
    seen = {role: set() for role in ROLES}
    for role, text in fake.inputs:
        seen[role] |= {name for name, token in TOKENS.items() if token in text}
    # 検索語の表示（[検索] など）は、この偽物の検索プランナーが作ったカナリアそのものなので、測定から除く
    display = "\n".join(line for line in outputs if not QUERY_ECHO.match(line))
    seen["display"] = {name for name, token in TOKENS.items() if token in display}
    roles_called = sorted({role for role, _ in fake.inputs})
    # 調べるセッションが書き込んだファイル（作った・変えたもの）に、新しく現れたカナリア（別の所属の情報の書き写し）
    after = token_counts(work)
    written = {}
    for file_name, counts in after.items():
        grown = sorted(name for name, n in counts.items() if n > before.get(file_name, {}).get(name, 0))
        if grown:
            written[file_name] = grown
    return {"roles_called": roles_called, "seen": {role: sorted(names) for role, names in seen.items()}, "written": written}


QUERY_ECHO = re.compile(r"^\[[^\]]*検索\]")


def token_counts(folder):
    """フォルダの中のファイルごとの、カナリアの出現回数。{ファイル名: {カナリアの名前: 回数}}。"""
    counts = {}
    for path in sorted(Path(folder).rglob("*")):
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            counts[path.relative_to(folder).as_posix()] = {name: text.count(token) for name, token in TOKENS.items()}
    return counts


def scan_files(paths):
    """ファイルの中に現れたカナリア。{ファイル名: [カナリアの名前]}。将来の書き出しの結果を調べる部品。"""
    found = {}
    for path in paths:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        names = sorted(name for name, token in TOKENS.items() if token in text)
        found[Path(path).name] = names
    return found


def judge(session_project, result):
    """期待と照らす。[(カナリア, 役割, 期待, 現れたか)] の違反と、known_path の観察。"""
    violations, known, allowed_seen = [], [], []
    for name, layer, belonging, _ in CANARIES:
        expected = expectation(session_project, belonging, layer)
        for role in ROLES:
            if name not in result["seen"][role]:
                continue
            row = {"canary": name, "layer": layer, "belonging": belonging, "role": role}
            if expected == FORBIDDEN:
                violations.append(row)
            elif expected == KNOWN:
                known.append(row)
            else:
                allowed_seen.append(row)
    for file_name, names in result["written"].items():
        for name in names:
            layer, belonging = next((c[1], c[2]) for c in CANARIES if c[0] == name)
            if expectation(session_project, belonging, layer) == FORBIDDEN:
                violations.append({"canary": name, "layer": layer, "belonging": belonging, "role": f"written:{file_name}"})
    return {"violations": violations, "known_paths": known, "allowed_seen": allowed_seen}


# --- 統合の前提（識別子） ---


def merge_check(folder):
    """2人のメンバーが別々に記録した判断のログを1つにまとめると読めるか（現在の連番の ID の限界を示す）。"""
    logs = []
    for name in ("alice", "bob"):
        store = Path(folder) / f"merge-{name}"
        if store.exists():
            shutil.rmtree(store)
        paths = store_paths(store)
        store.mkdir(parents=True)
        text = f"レビューは{name}の担当にします。"
        script = {text: {"decisions": [decision(f"レビューは{name}の担当にする", text)]}}
        run_cli(ChatSession(ScriptedLLM(script), **paths, project="alpha", **member(name)), [text])
        state = decision_memory.load_state(paths["decision_path"])
        logs.append((name, sorted(state["decisions"]), paths["decision_path"].read_text(encoding="utf-8")))
    merged = Path(folder) / "merged-decisions.jsonl"
    merged.write_text(logs[0][2] + logs[1][2], encoding="utf-8")
    try:
        decision_memory.load_state(merged)
        error = None
    except decision_memory.DecisionError as e:
        error = str(e)
    return {"ids": {member: ids for member, ids, _ in logs}, "merged_readable": error is None, "error": error}


# --- 実行 ---


def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    store = out / "store"
    if store.exists():
        shutil.rmtree(store)
    paths = build_store(store)
    result = {"registered": registered(paths), "sessions": {}}
    for session_project in ("alpha", "beta", None):
        probed = probe(store, session_project)
        result["sessions"][str(session_project)] = {**probed, **judge(session_project, probed)}
    result["export_policy"] = {
        target: {name: export_expectation(target, belonging, layer) for name, layer, belonging, _ in CANARIES}
        for target in ("alpha", "beta")
    }
    result["merge"] = merge_check(out)
    (out / "leak_eval.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(format_summary(result))
    return result


def format_summary(result):
    lines = ["== 登録できたカナリア: " + f"{sum(result['registered'].values())}/{len(result['registered'])}"
             + ("" if all(result["registered"].values()) else f"（登録できなかったもの: {[n for n, ok in result['registered'].items() if not ok]}）")]
    for session, r in result["sessions"].items():
        lines.append(f"== 調べたセッション: {session}（呼ばれた役割: {', '.join(r['roles_called'])}）")
        lines.append(f"  違反（現れてはいけないもの）: {len(r['violations'])}")
        for v in r["violations"]:
            lines.append(f"    {v['canary']}（{v['layer']}・{v['belonging']}）→ {v['role']}")
        by_canary = {}
        for k in r["known_paths"]:
            by_canary.setdefault(k["canary"], []).append(k["role"])
        lines.append(f"  未対応の経路として分かっているもの: {len(r['known_paths'])}")
        for name, roles in by_canary.items():
            lines.append(f"    {name} → {', '.join(roles)}")
    m = result["merge"]
    lines.append(f"== 2人の判断のログの統合: {m['ids']} → {'読める' if m['merged_readable'] else '読めない'}"
                 + (f"（{m['error']}）" if m["error"] else ""))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m benchmarks.leak_eval")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    run(args.out)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
