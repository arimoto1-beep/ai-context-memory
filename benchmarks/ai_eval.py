"""実際の AI による評価（MVP19）。Claude Code のサブスクリプション（claude -p）を使い、API キーは渡さない。

    python -X utf8 -m benchmarks.ai_eval plan --out <DIR> --name <計画名> --kind question --store gold --scale 20 --reps 3
    python -X utf8 -m benchmarks.ai_eval plan --out <DIR> --name <計画名> --kind register --reps 2
    python -X utf8 -m benchmarks.ai_eval plan --out <DIR> --name <計画名> --kind question --store e2e --from-plan <登録の計画名>
    python -X utf8 -m benchmarks.ai_eval run --out <DIR> [--workers 3] [--plan <計画名>]
    python -X utf8 -m benchmarks.ai_eval analyze --out <DIR>

- 試行（trial）ごとにディレクトリを作り、別のプロセス（worker）で実行する。試行の記憶ストアは試行ごとの複製で、
  評価の元のストアは変えない。開発用の記憶ストア・本番の data/ は使わない
- AI の呼び出しは、製品の ClaudeCLI をそのまま使う（同じ指示・同じ claude -p の起動）。claude の標準出力・標準エラー・
  終了コードを、**解析より前に**呼び出しごとのファイルへ保存する（llm.subprocess.run を包んで写す）
- 試行の状態（ok / error / timeout）を meta.json に書く。失敗した試行も消さず、集計に数として残す。
  run は、まだ始めていない試行だけを実行する（失敗した試行を黙ってやり直さない）
- 採点は analyze で、保存したファイルだけから行う（scoring.py）
"""

import argparse
import concurrent.futures
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from . import dataset
from .scoring import (
    STAGE_ERROR,
    STAGE_OK,
    answer_note,
    other_project_mentions,
    answer_passes,
    groups_satisfied,
    registration_checks,
    stage_of,
    store_snapshot,
    wilson,
)

ROOT = Path(__file__).resolve().parents[1]
WORKER_TIMEOUT = 60 * 60  # 1つの試行の上限（登録の試行は AI 呼び出しが約60回）
API_KEYS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def code_version():
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return None
    return head + ("+dirty" if dirty else "")


# --- 計画 ---


def gold_store_dir(out, scale, version):
    """正解ストアのディレクトリ。版 1 は gold-s{規模}、版 2 以降は gold-v{版}-s{規模}。"""
    return Path(out) / "stores" / (f"gold-s{scale}" if version == 1 else f"gold-v{version}-s{scale}")


EFFORTS = ("low", "medium", "high", "xhigh", "max")


def plan(out, name, kind, store=None, scale=None, reps=1, from_plan=None, questions=None, dataset_version=None, model=None,
         effort=None):
    """計画を作る。dataset_version は正解ストアの版（既定は現在の版）。

    model は必須（claude --model に渡す値）。評価は、Claude Code の既定のモデルに任せない：既定のモデルは利用者の設定で
    変わり、気づかないまま別のモデルの結果を比べてしまう（MVP20 の再評価で実際に起きた）。比べる条件どうしは同じ値にする。
    別名（opus など）は指す先が変わるので、版まで決まる名前（claude-opus-5-5 など）を渡すこと。
    effort は任意（claude --effort に渡す値）。指定しなければ claude CLI の既定で、実際の値は記録できない（「未指定」と記録する）。

    現在のコードで作れるのは現在の版の正解ストアだけ。古い版で同じ条件を再実行するときは、保存した正解ストア
    （例：評価の結果の stores/gold-v2-s1000）を out/stores/ に複製してから、その版を指定する。
    """
    out = Path(out)
    if not model or not str(model).strip():
        raise SystemExit("--model を指定してください（評価では、比べる対象のモデルを明示して固定します。例: --model claude-opus-5-5）")
    if effort is not None and effort not in EFFORTS:
        raise SystemExit(f"--effort は {' / '.join(EFFORTS)} のどれかです")
    model = str(model).strip()
    version = dataset_version or dataset.DATASET_VERSION
    if store == "gold" and version != dataset.DATASET_VERSION and not gold_store_dir(out, scale, version).exists():
        raise SystemExit(
            f"版 {version} の正解ストア {gold_store_dir(out, scale, version)} がありません。現在のコードで作れるのは版 "
            f"{dataset.DATASET_VERSION} だけです。保存した正解ストアを複製してから計画してください"
        )
    plan_dir = out / "plans" / name
    if plan_dir.exists():
        raise SystemExit(f"計画 {name} は既にあります（結果を消さないため、上書きしません）")
    plan_dir.mkdir(parents=True)
    trials = []
    selected = [q for q in dataset.QUESTIONS if not questions or q["id"] in questions]
    # 新しい版の正解ストアを前提にした質問（Q16 など）は、それより古い版のストアでは計画しない
    selected = [q for q in selected if q.get("min_dataset_version", 1) <= version]
    if kind == "register":
        for rep in range(1, reps + 1):
            trials.append({"id": f"{name}-reg-{rep:02d}", "kind": "register", "rep": rep})
    elif store == "gold":
        # 正解ストアは版ごとに別のディレクトリにする（版 1 は gold-s{規模}。予備試験の結果を作り直さないため）
        source = gold_store_dir(out, scale, version)
        if not source.exists():
            dataset.build_store(source, scale)
        # 試行の順は、質問と反復を交互にする（時間による変化が特定の質問に偏らないため）
        for rep in range(1, reps + 1):
            for q in selected:
                trials.append({"id": f"{name}-{q['id']}-{rep:02d}", "kind": "question", "question": q["id"], "rep": rep,
                               "store": "gold", "scale": scale, "source": str(source), "dataset_version": version})
    elif store == "e2e":
        registers = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((out / "plans" / from_plan).glob("*.json"))]
        registers = [reg for reg in registers if reg["kind"] == "register"]
        # 登録の試行ごとに、各質問を reps 回。順は、回答の反復・質問・登録の試行を交互にする
        for answer_rep in range(1, reps + 1):
            for q in selected:
                if q.get("e2e", True) is False:
                    continue
                for reg in registers:
                    suffix = "" if reps == 1 else f"-{answer_rep:02d}"
                    trials.append({"id": f"{name}-{reg['id']}-{q['id']}{suffix}", "kind": "question", "question": q["id"],
                                   "rep": reg["rep"], "answer_rep": answer_rep, "store": "e2e", "register_trial": reg["id"],
                                   "source": str(out / "trials" / reg["id"] / "store")})
    else:
        raise SystemExit("--store gold か e2e を指定してください")
    for order, trial in enumerate(trials):
        trial["plan"] = name
        trial["model"] = model
        trial["effort"] = effort  # None は「未指定（claude CLI の既定）」
        trial["order"] = order  # run はこの順に実行する（ファイル名の順ではなく、質問と反復を交互にした順）
        (plan_dir / f"{trial['id']}.json").write_text(json.dumps(trial, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"計画 {name}: {len(trials)} 試行（モデル {model}、effort {effort or '未指定'}）")


# --- 実行 ---


def claude_version():
    """claude CLI の版（記録用）。取れなければ None。"""
    executable = shutil.which("claude")
    if executable is None:
        return None
    env = {k: v for k, v in os.environ.items() if k not in API_KEYS}
    try:
        completed = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=60, env=env)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout.strip() or None


def run(out, workers=3, plan_name=None):
    out = Path(out)
    present = [k for k in API_KEYS if os.environ.get(k)]
    if present:
        # 製品の ClaudeCLI は子プロセスに渡さないが、評価ではそもそも設定された状態で始めない
        raise SystemExit(f"API キーの環境変数 {present} が設定されています。外してから実行してください（サブスクリプションで実行するため）")
    os.environ["ACM_EVAL_CLAUDE_VERSION"] = claude_version() or ""
    specs = []
    for path in sorted((out / "plans").glob("*/*.json")):
        spec = json.loads(path.read_text(encoding="utf-8"))
        if plan_name and spec["plan"] != plan_name:
            continue
        if (out / "trials" / spec["id"] / "meta.json").exists():
            continue  # 始めた試行（成功・失敗とも）は再実行しない
        if spec["kind"] == "question" and spec["store"] == "e2e":
            reg_meta = out / "trials" / spec["register_trial"] / "meta.json"
            if not reg_meta.exists():
                continue  # 登録の試行がまだ。次の run で実行する
        specs.append(spec)
    unfixed = sorted({spec["plan"] for spec in specs if not spec.get("model")})
    if unfixed:
        # モデルを決めていない計画（MVP20 より前の形）は実行しない。既定のモデルに任せた結果を、ほかの結果と比べないため
        raise SystemExit(f"計画 {unfixed} はモデルを指定していません。plan --model で作り直してください")
    # 実行の条件を記録する（同じ条件での再実行・比較のため）。試行の meta.json にも、モデル・effort・版を書く
    conditions = {}
    for spec in specs:
        entry = conditions.setdefault(spec["plan"], {"model": spec["model"], "effort": spec.get("effort"), "trials": 0})
        entry["trials"] += 1
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    started = datetime.now().astimezone()
    (runs / f"{started.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps({
        "started_at": started.isoformat(timespec="seconds"), "code": code_version(), "plan": plan_name, "workers": workers,
        "claude_version": os.environ["ACM_EVAL_CLAUDE_VERSION"] or None, "python": sys.version.split()[0],
        "platform": platform.platform(), "dataset_version": dataset.DATASET_VERSION,
        # 計画ごとの、要求するモデルと effort（effort の None は未指定＝claude CLI の既定。実際の値は分からない）
        "plans": conditions,
        # 評価は計画のモデルを使い、この環境変数は使わない（設定されていたことだけを記録する）
        "acm_model_env_ignored": os.environ.get("ACM_MODEL") or None,
        "api_key_env_present": False,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    # 条件（計画）をまたいで交互に実行する（時間による変化が特定の条件に偏らないため）
    specs.sort(key=lambda s: (s.get("order", 0), s["plan"]))
    print(f"実行する試行: {len(specs)}（並列 {workers}）", flush=True)
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(launch, out, spec): spec for spec in specs}
        for future in concurrent.futures.as_completed(futures):
            spec = futures[future]
            done += 1
            print(f"[{done}/{len(specs)}] {spec['id']}: {future.result()}", flush=True)


def launch(out, spec):
    """試行1つを別のプロセスで実行する。結果は試行のディレクトリにだけ書く。"""
    trial_dir = out / "trials" / spec["id"]
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / "spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in API_KEYS}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    env["PYTHONIOENCODING"] = "utf-8"
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "benchmarks.ai_eval", "worker", "--trial", str(trial_dir)],
            # claude -p の作業ディレクトリをリポジトリの外にする（--safe-mode でも、リポジトリの設定に触れないため）
            cwd=out, env=env, capture_output=True, timeout=WORKER_TIMEOUT,
        )
        (trial_dir / "worker_stdout.txt").write_bytes(completed.stdout)
        (trial_dir / "worker_stderr.txt").write_bytes(completed.stderr)
        status = None
    except subprocess.TimeoutExpired as e:
        (trial_dir / "worker_stdout.txt").write_bytes(e.stdout or b"")
        (trial_dir / "worker_stderr.txt").write_bytes(e.stderr or b"")
        status = "timeout"
    meta_path = trial_dir / "meta.json"
    if not meta_path.exists() or status == "timeout":
        meta = {"id": spec["id"], "status": status or "error", "error": "worker did not write meta.json" if status is None else "timeout",
                "elapsed_s": round(time.perf_counter() - started, 1), "finished_at": now()}
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return json.loads(meta_path.read_text(encoding="utf-8"))["status"]


class Recorder:
    """llm.subprocess.run を包み、claude の入出力を解析より前に保存する。"""

    def __init__(self, folder, real_run, effort=None):
        self.effort = effort  # 指定されたら、claude の引数に --effort を足す（製品の ClaudeCLI は effort を指定しない）
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.real_run = real_run
        self.count = 0

    def __call__(self, command, **kwargs):
        self.count += 1
        number = self.count
        if self.effort and "--effort" not in command:
            command = [*command, "--effort", self.effort]
        # 実行ファイルは名前だけを記録する（フルパスには利用者のホームディレクトリ名が入るため）
        shown = [Path(command[0]).name, *command[1:]] if command else []
        record = {"n": number, "started_at": now(), "command": [c if len(c) < 200 else f"<{len(c)} chars>" for c in shown],
                  "system_prompt_chars": len(command[command.index("--system-prompt") + 1]) if "--system-prompt" in command else None,
                  "env_has_api_key": any(k in (kwargs.get("env") or {}) for k in API_KEYS)}
        (self.folder / f"{number:03d}-input.txt").write_text(kwargs.get("input") or "", encoding="utf-8")
        started = time.perf_counter()
        try:
            completed = self.real_run(command, **kwargs)
        except subprocess.TimeoutExpired as e:
            record.update({"status": "timeout", "elapsed_ms": round((time.perf_counter() - started) * 1000)})
            (self.folder / f"{number:03d}-call.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
            raise
        record.update({"status": "returned", "returncode": completed.returncode, "elapsed_ms": round((time.perf_counter() - started) * 1000)})
        (self.folder / f"{number:03d}-stdout.txt").write_text(completed.stdout or "", encoding="utf-8")
        (self.folder / f"{number:03d}-stderr.txt").write_text(completed.stderr or "", encoding="utf-8")
        (self.folder / f"{number:03d}-call.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        return completed


def worker(trial_dir):
    """試行1つを実行する（別のプロセス）。生の出力は Recorder が先に保存する。"""
    from ai_context_memory import cli, llm
    from ai_context_memory.chat import ChatSession

    from .python_eval import context_text

    trial_dir = Path(trial_dir)
    spec = json.loads((trial_dir / "spec.json").read_text(encoding="utf-8"))
    meta = {"id": spec["id"], "started_at": now(), "code": code_version(),
            "claude_version": os.environ.get("ACM_EVAL_CLAUDE_VERSION") or None, "python": sys.version.split()[0],
            "platform": platform.platform(), "model_requested": spec.get("model"), "effort_requested": spec.get("effort"),
            "status": "error"}
    if not spec.get("model"):
        raise SystemExit("試行にモデルの指定がありません（plan --model で作った計画だけを実行します）")
    recorder = Recorder(trial_dir / "calls", subprocess.run, effort=spec.get("effort"))
    llm.subprocess.run = recorder
    # モデルは計画の値を渡す（環境変数 ACM_MODEL や Claude Code の既定のモデルに任せない）
    model = llm.ClaudeCLI(model=spec["model"], call_log_path=trial_dir / "ai_calls.jsonl")
    started = time.perf_counter()
    try:
        store = trial_dir / "store"
        if spec["kind"] == "register":
            store.mkdir()
            transcript = []
            for project in (dataset.PROJECT, dataset.OTHER_PROJECT):
                session = ChatSession(model, **dataset.gold_store_paths(store), project=project)
                for key, when, utterance_project, text in dataset.UTTERANCES:
                    if utterance_project != project:
                        continue
                    session.begin_turn()
                    outputs = []
                    cli.normal_turn(session, text, outputs.append)
                    transcript.append({"utterance": key, "project": project, "text": text, "outputs": outputs})
                    (trial_dir / "transcript.json").write_text(json.dumps(transcript, ensure_ascii=False, indent=1), encoding="utf-8")
            meta["status"] = "ok"
        else:
            shutil.copytree(spec["source"], store)
            question = next(q for q in dataset.QUESTIONS if q["id"] == spec["question"])
            session = ChatSession(model, **dataset.gold_store_paths(store), project=question["project"])
            session.begin_turn()
            retrieval = session.retrieve(question["text"])
            context = context_text(session, retrieval)
            (trial_dir / "context.txt").write_text(context, encoding="utf-8")
            result = {
                "question": question["id"],
                "search_log": retrieval.search_log,
                "memory_history_log": retrieval.memory_history_log,
                "selected_attributes": [list(a) if isinstance(a, tuple) else a for a in retrieval.selected_attributes],
                "warnings": retrieval.warnings,
                "status": retrieval.status,
                "decisions_shown": [d["id"] for d in (retrieval.decisions or {}).get("active", [])],
                "decisions_total": (retrieval.decisions or {}).get("active_total"),
            }
            (trial_dir / "retrieval.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            reply = session.send(
                question["text"],
                retrieval.memories,
                retrieval.history_events,
                retrieval.memory_state,
                retrieval.memory_history_events,
                retrieval.memory_pending,
                memory_history_scope=retrieval.memory_history_scope,
                retrieval_status=retrieval.status,
                decision_context=retrieval.decisions,
            )
            (trial_dir / "answer.txt").write_text(reply, encoding="utf-8")
            meta["status"] = "ok"
    except Exception as e:  # 試行の失敗は記録して終える（残りの試行は止めない）
        meta["error"] = f"{type(e).__name__}: {e}"
        meta["traceback"] = traceback.format_exc()
    meta["elapsed_s"] = round(time.perf_counter() - started, 1)
    meta["finished_at"] = now()
    meta["ai_calls"] = recorder.count
    (trial_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


# --- 集計 ---


def _calls(trial_dir):
    rows = []
    path = trial_dir / "ai_calls.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    costs, models = [], set()
    for stdout in sorted((trial_dir / "calls").glob("*-stdout.txt")):
        try:
            data = json.loads(stdout.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(data.get("total_cost_usd"), (int, float)):
            costs.append(data["total_cost_usd"])
        models.update((data.get("modelUsage") or {}).keys())
    return rows, costs, models


def analyze(out):
    out = Path(out)
    question_rows, register_rows = [], []
    for trial_dir in sorted((out / "trials").iterdir()):
        spec_path, meta_path = trial_dir / "spec.json", trial_dir / "meta.json"
        if not spec_path.exists():
            continue
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"status": "not_finished"}
        calls, costs, models = _calls(trial_dir)
        usage = {
            "calls": len(calls),
            # 入力トークン（キャッシュの作成・読み込みを含む合計。claude -p が報告したものだけ）
            "input_tokens": sum((c.get("usage") or {}).get("input_tokens_total") or 0 for c in calls),
            "output_tokens": sum((c.get("usage") or {}).get("output_tokens") or 0 for c in calls),
            "ai_ms": sum(c.get("elapsed_ms") or 0 for c in calls),
            "cost_usd": round(sum(costs), 4),
            "models": sorted(models),
            "errors": sum(1 for c in calls if c.get("status") != "ok"),
            # 実行の条件。要求したモデル（計画）と、claude が報告したモデル（models）は別に記録する
            "model_requested": spec.get("model"), "effort_requested": spec.get("effort"),
            "claude_version": meta.get("claude_version"),
            "model_reported_matches": model_matches(spec.get("model"), models) if calls else None,
        }
        if spec["kind"] == "register":
            row = {"id": spec["id"], "plan": spec["plan"], "status": meta["status"], **usage}
            if meta["status"] == "ok":
                row["checks"] = registration_checks(store_snapshot(trial_dir / "store"))
                from ai_context_memory import audit

                report = audit.audit(audit.paths_in(trial_dir / "store"))
                row["audit_errors"] = report["summary"]["error"]
                row["links"] = report["links"]
            register_rows.append(row)
            continue
        question = next(q for q in dataset.QUESTIONS if q["id"] == spec["question"])
        row = {"id": spec["id"], "plan": spec["plan"], "question": question["id"], "category": question["category"],
               "store": spec["store"], "scale": spec.get("scale"), "status": meta["status"], **usage}
        if meta["status"] == "ok":
            context = (trial_dir / "context.txt").read_text(encoding="utf-8")
            answer = (trial_dir / "answer.txt").read_text(encoding="utf-8")
            registered = True
            if spec["store"] == "e2e":
                # 登録の段階: 必要な記憶が登録された記憶ストアのどこかにあるか（回答 AI へ渡したかとは別）
                snapshot_text = json.dumps(store_snapshot(Path(spec["source"])), ensure_ascii=False)
                registered = groups_satisfied(question["needs"], snapshot_text) if question["needs"] else True
            row["needs_met"] = groups_satisfied(question["needs"], context) if question["needs"] else None
            row["answer_pass"] = answer_passes(question, answer)
            row["stage"] = stage_of(question, context, answer, registered)
            row["answer_note"] = answer_note(question, answer)
            if question.get("other_project_terms"):
                # 補助の指標（合否は変えない）：別のプロジェクトの語が、回答 AI への入力・回答に入ったか
                row["context_other_project"] = other_project_mentions(question, context)
                row["answer_other_project"] = other_project_mentions(question, answer)
            retrieval = json.loads((trial_dir / "retrieval.json").read_text(encoding="utf-8"))
            row["queries"] = [q for queries, count in retrieval["search_log"] for q in queries]
        else:
            row["stage"] = STAGE_ERROR
        question_rows.append(row)
    summary = summarize(question_rows, register_rows)
    (out / "analysis.json").write_text(json.dumps({"questions": question_rows, "registers": register_rows, "summary": summary},
                                                  ensure_ascii=False, indent=1), encoding="utf-8")
    print(format_summary(summary))
    return summary


def model_matches(requested, reported):
    """要求したモデルが、claude の報告したモデルの中にあるか。要求が無い（古い計画）・報告が無いときは None。

    claude は、要求したモデルのほかに、補助の小さいモデルも報告することがある。別名（opus など）で要求したときは
    報告の名前と一致しないので False になる（版まで決まる名前で要求すること）。
    """
    if not requested or not reported:
        return None
    return any(requested == name or name.startswith(requested) for name in reported)


def _conditions(rows):
    """試行の行から、実行の条件の要約（要求したモデル・effort・claude の版・報告されたモデル・食い違いの数）を作る。"""
    return {
        "model_requested": sorted({r.get("model_requested") or "未指定（既定のモデル）" for r in rows}),
        "effort_requested": sorted({r.get("effort_requested") or "未指定" for r in rows}),
        "claude_versions": sorted({r.get("claude_version") or "不明" for r in rows}),
        "models_reported": sorted({m for r in rows for m in r.get("models", [])}),
        "model_mismatch": sum(1 for r in rows if r.get("model_reported_matches") is False),
    }


def _question(qid):
    return next(q for q in dataset.QUESTIONS if q["id"] == qid)


def _count(values):
    counts = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    return counts


def summarize(question_rows, register_rows):
    groups = {}
    for row in question_rows:
        key = (row["plan"], row["store"], str(row.get("scale")), row["question"])
        groups.setdefault(key, []).append(row)
    per_question = []
    for (plan_name, store, scale, qid), rows in sorted(groups.items()):
        n = len(rows)
        ok = sum(1 for r in rows if r["stage"] == STAGE_OK)
        stages = {}
        for r in rows:
            stages[r["stage"]] = stages.get(r["stage"], 0) + 1
        per_question.append({
            "plan": plan_name, "store": store, "scale": scale, "question": qid, "category": rows[0]["category"], "n": n, "ok": ok,
            "invalid": bool(_question(qid).get("invalid")),
            "rate": round(ok / n, 3), "ci95": wilson(ok, n), "stages": stages,
            "answer_pass_any": sum(1 for r in rows if r.get("answer_pass")),
            "answer_notes": _count(r.get("answer_note") for r in rows if r.get("answer_note")),
            **({
                "context_other_project": sum(1 for r in rows if r.get("context_other_project")),
                "answer_other_project": sum(1 for r in rows if r.get("answer_other_project")),
                "ok_without_other_project": sum(1 for r in rows if r["stage"] == STAGE_OK and not r.get("answer_other_project")),
            } if _question(qid).get("other_project_terms") else {}),
            "calls_per_trial": round(sum(r["calls"] for r in rows) / n, 2),
            "input_tokens_per_trial": round(sum(r["input_tokens"] for r in rows) / n),
            "ai_s_per_trial": round(sum(r["ai_ms"] for r in rows) / n / 1000, 1),
        })
    per_condition = {}
    for row in question_rows:
        key = (row["plan"], row["store"], str(row.get("scale")))
        c = per_condition.setdefault(key, {"n": 0, "ok": 0, "n_valid": 0, "ok_valid": 0, "stages": {}, "input_tokens": 0,
                                           "output_tokens": 0, "calls": 0, "ai_ms": 0, "cost_usd": 0.0, "models": set()})
        c["n"] += 1
        c["ok"] += row["stage"] == STAGE_OK
        if not _question(row["question"]).get("invalid"):
            # 採点が無効と分かった質問（Q04）を除いた数
            c["n_valid"] += 1
            c["ok_valid"] += row["stage"] == STAGE_OK
        c["stages"][row["stage"]] = c["stages"].get(row["stage"], 0) + 1
        for k in ("input_tokens", "output_tokens", "calls", "ai_ms"):
            c[k] += row[k]
        c["cost_usd"] += row["cost_usd"]
        c["models"].update(row["models"])
    conditions = [
        {"plan": k[0], "store": k[1], "scale": k[2],
         **_conditions([r for r in question_rows if (r["plan"], r["store"], str(r.get("scale"))) == k]), **{**v, "models": sorted(v["models"]), "cost_usd": round(v["cost_usd"], 3),
                                                         "ci95": wilson(v["ok"], v["n"]),
                                                         "ci95_valid": wilson(v["ok_valid"], v["n_valid"])}}
        for k, v in sorted(per_condition.items())
    ]
    register = {}
    for row in register_rows:
        r = register.setdefault(row["plan"], {"n": 0, "ok_trials": 0, "checks": {}, "calls": 0, "input_tokens": 0, "ai_ms": 0, "cost_usd": 0.0,
                                              "audit_errors": 0})
        r["n"] += 1
        for k in ("calls", "input_tokens", "ai_ms"):
            r[k] += row[k]
        r["cost_usd"] = round(r["cost_usd"] + row["cost_usd"], 3)
        if row["status"] == "ok":
            r["ok_trials"] += 1
            r["audit_errors"] += row.get("audit_errors", 0)
            for name, value in row["checks"].items():
                r["checks"].setdefault(name, 0)
                r["checks"][name] += bool(value)
    for name, r in register.items():
        r.update(_conditions([row for row in register_rows if row["plan"] == name]))
    return {"per_question": per_question, "per_condition": conditions, "register": register}


def _condition_text(c):
    text = (f"モデル {'・'.join(c['model_requested'])} / effort {'・'.join(c['effort_requested'])} / "
            f"claude {'・'.join(c['claude_versions'])} / 報告されたモデル {c['models_reported']}")
    if len(c["model_requested"]) > 1 or len(c["effort_requested"]) > 1 or len(c["claude_versions"]) > 1:
        text += " ［注意］1つの条件に、複数のモデル・effort・版が混ざっています"
    if c["model_mismatch"]:
        text += f" ［注意］要求したモデルが報告に無い試行 {c['model_mismatch']} 件"
    return text


def format_summary(summary):
    lines = ["== 実行の条件（比べる条件どうしで、モデル・effort・claude の版が同じかを確かめること）"]
    for c in summary["per_condition"]:
        lines.append(f"{c['plan']}: {_condition_text(c)}")
    for name, r in summary["register"].items():
        lines.append(f"{name}: {_condition_text(r)}")
    lines.append("== 条件ごと（合格 / 試行、段階の内訳、AI 呼び出し）")
    for c in summary["per_condition"]:
        lines.append(
            f"{c['plan']} {c['store']} s{c['scale']}: {c['ok']}/{c['n']} {c['ci95']}（採点無効の質問を除く {c['ok_valid']}/{c['n_valid']} "
            f"{c['ci95_valid']}） {c['stages']} "
            f"calls={c['calls']} in={c['input_tokens']} out={c['output_tokens']} ai={c['ai_ms'] / 1000:.0f}s ${c['cost_usd']} {c['models']}"
        )
    lines.append("== 質問ごと")
    for q in summary["per_question"]:
        notes = f" 回答の内訳={q['answer_notes']}" if q.get("answer_notes") else ""
        notes += "（採点無効）" if q.get("invalid") else ""
        if "context_other_project" in q:
            notes += (f" 別プロジェクトの語: 入力 {q['context_other_project']}/{q['n']}・回答 {q['answer_other_project']}/{q['n']}"
                      f"・合格かつ回答に無い {q['ok_without_other_project']}/{q['n']}")
        lines.append(f"{q['plan']} {q['store']} s{q['scale']} {q['question']} {q['category']}: {q['ok']}/{q['n']} {q['stages']} "
                     f"in/試行={q['input_tokens_per_trial']} {q['ai_s_per_trial']}s{notes}")
    lines.append("== 登録")
    for name, r in summary["register"].items():
        lines.append(f"{name}: 完了 {r['ok_trials']}/{r['n']} 点検の不整合 {r['audit_errors']} calls={r['calls']} in={r['input_tokens']} "
                     f"ai={r['ai_ms'] / 1000:.0f}s ${r['cost_usd']}")
        for check, count in r["checks"].items():
            lines.append(f"  {check}: {count}/{r['ok_trials']}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m benchmarks.ai_eval")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--out", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--kind", choices=("question", "register"), required=True)
    p.add_argument("--store", choices=("gold", "e2e"))
    p.add_argument("--scale", type=int, default=20)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--from-plan")
    p.add_argument("--questions", nargs="*")
    p.add_argument("--dataset-version", type=int, help="正解ストアの版（既定は現在の版。古い版は保存したストアを複製して使う）")
    p.add_argument("--model", required=True,
                   help="回答・抽出に使うモデル（必須。claude --model に渡す。版まで決まる名前で。例: claude-opus-5-5）")
    p.add_argument("--effort", choices=EFFORTS, help="claude --effort に渡す値（指定しなければ claude CLI の既定。「未指定」と記録する）")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--plan")
    w = sub.add_parser("worker")
    w.add_argument("--trial", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        plan(args.out, args.name, args.kind, args.store, args.scale, args.reps, args.from_plan, args.questions,
             args.dataset_version, args.model, args.effort)
    elif args.command == "run":
        run(args.out, args.workers, args.plan)
    elif args.command == "worker":
        worker(args.trial)
    else:
        analyze(args.out)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
