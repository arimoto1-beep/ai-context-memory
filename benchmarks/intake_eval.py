"""一次記憶の受付の評価（MVP20）。AI を呼ばない。

    python -X utf8 -m benchmarks.intake_eval --out <結果のディレクトリ> [--scales 1000 10000] [--workers 8]

規模ごとに、評価用の一時の受付ディレクトリを作り、次を測る（本番 data/ や開発用の記憶ストアは使わない）。

1. 複数プロセスの同時受付：各発言を2つのプロセスから送る（各プロセスの順は乱数で混ぜる）。全プロセスは同じ時刻に始める。
   受付後の記録が、送った発言とちょうど1対1か（欠落・重複・破損・内容の違い）。duplicate の数。処理時間
2. 同じ会話の再送信：全件をもう一度送ると、すべて duplicate で、記録のファイルが変わらないか
3. プロジェクトの取り違え：同じ発言を別のプロジェクトで送り直すと conflict で、既存の記録が変わらないか。
   プロジェクトの指定の無い送信は invalid
4. 同じ本文の別の発言：本文が同じで発言 ID の違う発言が、別の記録として残るか
5. 発言日時と到着順序：発言日時の順と受付の順が違っても、発言日時がそのまま残り、両方の順で並べられるか
6. 異常終了と復旧：(a) 記録を置く直前にプロセスを終了させる（os._exit）、(b) 送信中のプロセスを外から終了させる。
   その後に全件を送り直して、ちょうど1対1になるか。残った一時ファイルの数
7. 破損の検出：記録の切り詰め・本文の書き換え・置き場所の違い・反映の記録の壊れた行を、verify が見つけるか
8. 単一の確定処理：別のプロセスがロックを持つ間は確定処理を始められないか。ロックを持つプロセスが異常終了すると外れるか。
   反映の記録を書いた記録だけが未処理から外れるか（受付と反映の区別）
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from ai_context_memory import intake

ROOT = Path(__file__).resolve().parent.parent
PROJECTS = ("alpha", "beta", "gamma")
COMMON_TEXTS = ("了解です。", "ありがとうございます。", "はい")  # 同じ本文の別の発言


def make_entries(total, seed=20):
    """評価用の発言。プロジェクト3つと全プロジェクト共通、セッションごとの発言 ID、到着とずれた発言日時。"""
    rng = random.Random(seed)
    base = datetime.fromisoformat("2026-12-01T09:00:00+09:00")
    entries = []
    for i in range(total):
        session = f"s{i % 97:03d}"
        common = i % 10 == 0
        text = COMMON_TEXTS[i % len(COMMON_TEXTS)] if common else f"発言 {i}：ログの保存期間は{(i % 90) + 1}日にします。\n  2行目 "
        entry = {
            "source": "bench",
            "session_id": session,
            "utterance_id": f"{session}.{i:05d}",
            "speaker": "user" if i % 3 else "assistant",
            "speaker_id": f"member-{i % 5}",
            "uttered_at": (base + timedelta(seconds=rng.randint(0, 86_400))).isoformat(),
            "content": text,
        }
        if i % 25 == 0:
            entry["scope"] = "global"
        else:
            entry["project"] = PROJECTS[i % len(PROJECTS)]
        entries.append(entry)
    return entries


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- 子プロセス ---


def worker(store, entries_path, results_path, start_at=None, crash_after=None, durable=True):
    """発言を1件ずつ受け付け、結果を1件ごとに追記する。crash_after 件目で、記録を置く直前に os._exit(3) で止まる。"""
    entries = read_jsonl(Path(entries_path))
    if start_at:
        while time.time() < start_at:
            time.sleep(0.001)
    count = 0

    def crash(temporary, final):
        if crash_after is not None and count + 1 >= crash_after:
            os._exit(3)

    with open(results_path, "a", encoding="utf-8") as out:
        for entry in entries:
            result = intake.submit(store, entry, durable=durable, _before_publish=crash)
            out.write(json.dumps({"key": [entry["session_id"], entry["utterance_id"]], **result.as_dict()}, ensure_ascii=False) + "\n")
            out.flush()
            count += 1


def hold_lock(store, seconds):
    with intake.ProcessorLock(store, "holder"):
        print("locked", flush=True)
        time.sleep(seconds)


def spawn(*args):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)]), "PYTHONIOENCODING": "utf-8"}
    return subprocess.Popen([sys.executable, "-X", "utf8", "-m", "benchmarks.intake_eval", *map(str, args)], cwd=ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")


def run_workers(store, shares, work, crash_after=None, durable=True):
    """shares（プロセスごとの発言のリスト）を同時に送る。(結果のリスト, 秒, 終了コードのリスト)。"""
    work.mkdir(parents=True, exist_ok=True)
    start_at = time.time() + 2.0  # 全プロセスの起動を待ってから、同じ時刻に始める
    procs = []
    for n, share in enumerate(shares):
        write_jsonl(work / f"in-{n}.jsonl", share)
        (work / f"out-{n}.jsonl").unlink(missing_ok=True)
        args = ["worker", store, work / f"in-{n}.jsonl", work / f"out-{n}.jsonl", "--start-at", start_at]
        if crash_after is not None:
            args += ["--crash-after", crash_after]
        if not durable:
            args.append("--no-fsync")
        procs.append(spawn(*args))
    codes = []
    for proc in procs:
        _, err = proc.communicate()
        codes.append(proc.returncode)
        if proc.returncode not in (0, 3):
            raise RuntimeError(err)
    elapsed = time.time() - start_at
    results = [row for n in range(len(shares)) for row in read_jsonl(work / f"out-{n}.jsonl")]
    return results, round(elapsed, 2), codes


# --- 照合 ---


def store_fingerprint(store):
    """記録のファイルの内容のハッシュ（変わっていないことの確認用）。"""
    digest = hashlib.sha256()
    root = Path(store) / intake.RECORDS_DIR
    for path in sorted(root.rglob("*.json")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def reconcile(store, entries):
    """受付の記録と送った発言を1対1で照合する。"""
    found = intake.scan(store)
    by_key = {}
    for record in found.records:
        by_key.setdefault((record["session_id"], record["utterance_id"]), []).append(record)
    missing = mismatched = 0
    for entry in entries:
        rows = by_key.get((entry["session_id"], entry["utterance_id"]), [])
        if not rows:
            missing += 1
            continue
        record = rows[0]
        expected_scope = "global" if entry.get("scope") == "global" else "project"
        if (record["content"] != entry["content"] or record["uttered_at"] != entry["uttered_at"]
                or record["scope"] != expected_scope or record["project"] != entry.get("project")
                or record["speaker"] != entry["speaker"] or record["speaker_id"] != entry.get("speaker_id")):
            mismatched += 1
    sent = {(e["session_id"], e["utterance_id"]) for e in entries}
    return {
        "records": len(found.records),
        "missing": missing,
        "duplicated": sum(len(rows) - 1 for rows in by_key.values()),
        "unexpected": sum(1 for key in by_key if key not in sent),
        "content_mismatch": mismatched,
        "broken": len(found.problems),
        "temporary_files": len(found.temporary),
    }


def counts(results):
    out = {}
    for row in results:
        out[row["status"]] = out.get(row["status"], 0) + 1
    return out


# --- 評価 ---


def concurrency_check(store, entries, workers, work):
    rng = random.Random(7)
    slices = [entries[i::workers] for i in range(workers)]
    shares = []
    for i in range(workers):
        share = slices[i] + slices[(i + 1) % workers]  # 各発言を2つのプロセスから送る
        rng.shuffle(share)
        shares.append(share)
    results, seconds, _ = run_workers(store, shares, work)
    return {"workers": workers, "submissions": len(results), "seconds": seconds,
            "per_second": round(len(results) / seconds, 1) if seconds else None,
            "results": counts(results), "reconcile": reconcile(store, entries), "verify_errors": len(intake.verify(store)["errors"])}


def resend_check(store, entries):
    before = store_fingerprint(store)
    started = time.perf_counter()
    results = intake.submit_many(store, entries)
    seconds = time.perf_counter() - started
    return {"results": counts([r.as_dict() for r in results]), "seconds": round(seconds, 2),
            "unchanged": store_fingerprint(store) == before}


def project_mistake_check(store, entries, sample=100):
    before = store_fingerprint(store)
    chosen = [e for e in entries if e.get("project")][:sample]
    moved = [{**e, "project": "beta" if e["project"] != "beta" else "alpha"} for e in chosen]
    to_global = [{k: v for k, v in e.items() if k != "project"} | {"scope": "global"} for e in chosen[:10]]
    unspecified = [{k: v for k, v in e.items() if k != "project"} | {"utterance_id": e["utterance_id"] + "-np"} for e in chosen]
    mismatch_flag = [intake.submit(store, e, project="delta") for e in chosen[:10]]  # 記録の project と指定の食い違い
    return {
        "moved_project": counts([intake.submit(store, e).as_dict() for e in moved]),
        "moved_to_global": counts([intake.submit(store, e).as_dict() for e in to_global]),
        "no_project": counts([intake.submit(store, e).as_dict() for e in unspecified]),
        "explicit_mismatch": counts([r.as_dict() for r in mismatch_flag]),
        "unchanged": store_fingerprint(store) == before,
    }


def same_text_check(store, entries):
    found = intake.scan(store).records
    by_text = {}
    for record in found:
        by_text.setdefault(record["content"], set()).add(record["record_id"])
    sent = {}
    for entry in entries:
        sent.setdefault(entry["content"], set()).add((entry["session_id"], entry["utterance_id"]))
    return {text: {"sent": len(sent[text]), "records": len(by_text.get(text, ()))} for text in COMMON_TEXTS}


def order_check(store):
    found = intake.scan(store).records
    arrival = [r["record_id"] for r in intake.arrival_order(found)]
    uttered = [r["record_id"] for r in intake.utterance_order(found)]
    position = {rid: i for i, rid in enumerate(uttered)}
    inversions = sum(1 for a, b in zip(arrival, arrival[1:]) if position[a] > position[b])
    received = [r["received_at"] for r in intake.arrival_order(found)]
    return {
        "records": len(found),
        "adjacent_out_of_utterance_order": inversions,  # 受付の順で隣り合う2件のうち、発言日時の順と逆のもの
        "same_received_at": len(received) - len(set(received)),  # 受付時刻が同じ記録（記録 ID で順を決める）
        "uttered_at_kept": all(sources_ok(r) for r in found),
    }


def sources_ok(record):
    from ai_context_memory import sources

    return sources.parse_time(record["uttered_at"]) is not None and sources.parse_time(record["received_at"]) is not None


def crash_check(store, entries, workers, work):
    """(a) 置く直前に os._exit、(b) 外から終了。その後、全件を送り直す。"""
    shares = [entries[i::workers] for i in range(workers)]
    crash_after = max(2, len(entries) // workers // 3)
    results_a, _, codes = run_workers(store, shares, work / "a", crash_after=crash_after)
    after_crash = reconcile(store, entries)
    # (b) 送信中のプロセスを外から終了する
    write_jsonl(work / "b" / "in.jsonl", entries)
    proc = spawn("worker", store, work / "b" / "in.jsonl", work / "b" / "out.jsonl")
    time.sleep(1.5)
    proc.kill()
    proc.communicate()
    after_kill = reconcile(store, entries)
    started = time.perf_counter()
    rerun = intake.submit_many(store, entries)
    seconds = time.perf_counter() - started
    return {
        "crashed_processes": sum(1 for c in codes if c == 3),
        "accepted_before_crash": counts(results_a).get("accepted", 0),
        "after_crash": after_crash,
        "after_kill": after_kill,
        "rerun": counts([r.as_dict() for r in rerun]),
        "rerun_seconds": round(seconds, 2),
        "final": reconcile(store, entries),
        "verify_errors": len(intake.verify(store)["errors"]),
    }


def corruption_check(store, work):
    copy = work / "corrupted"
    if copy.exists():
        shutil.rmtree(copy)
    shutil.copytree(store, copy)
    files = sorted((copy / intake.RECORDS_DIR).rglob("*.json"))
    truncated, edited, moved = files[0], files[1], files[2]
    truncated.write_bytes(truncated.read_bytes()[:40])
    data = json.loads(edited.read_text(encoding="utf-8"))
    data["content"] += "（書き換え）"
    edited.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    moved.rename(moved.with_name("pr" + "0" * 32 + ".json"))
    with open(copy / intake.REFLECTIONS_FILE, "a", encoding="utf-8") as f:
        f.write('{"format": 1, "record_id": "prmissing"}\n{broken\n')
    report = intake.verify(copy)
    kinds = {}
    for error in report["errors"]:
        kinds[error["kind"]] = kinds.get(error["kind"], 0) + 1
    paths = {e.get("path") for e in report["errors"]}
    return {
        "truncated_found": str(truncated) in paths,
        "edited_found": str(edited) in paths,
        "moved_found": str(moved.with_name("pr" + "0" * 32 + ".json")) in paths,
        "error_kinds": kinds,
        "broken_records_excluded_from_pending": len(intake.pending(copy)[0]) == report["pending"],
    }


def integrity_check(store, work):
    """独立レビュー（MVP20）の再現を、受付の保存先の複製で行う。

    - 本文以外の項目（プロジェクト・範囲・発言者・発言日時・受付日時）の書き換えを点検が見つけるか（S3）
    - 書き換えた記録が、別のプロジェクトの未処理として出ないか
    - 壊れた記録への再送信が、重複（成功）にならず broken になるか。既存のファイルは変わらないか（I4）
    - 不正な文字（対にならないサロゲート）の行が混ざっても、ほかの行を受け付けるか（S4）
    - ハッシュも計算し直した書き換え：反映済みの記録は反映の記録との違いで見つかり、未反映の記録は見つからない（限界）
    """
    copy = work / "integrity"
    if copy.exists():
        shutil.rmtree(copy)
    shutil.copytree(store, copy)
    reflected = set(intake.read_reflections(copy).by_record)
    records = sorted(intake.scan(copy).records, key=lambda r: r["record_id"])
    alpha = [r for r in records if r["project"] == "alpha"]
    edits = {"project": "beta", "speaker": "assistant", "uttered_at": "2020-01-01T00:00:00+00:00",
             "received_at": "2020-01-01T00:00:00+00:00", "scope": "global"}
    per_field = 20
    changed = {}

    def rewrite(record, **changes):
        path = intake.record_path(copy, record["record_id"])
        data = {**json.loads(path.read_text(encoding="utf-8")), **changes}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return data

    targets = iter(alpha)
    for field, value in edits.items():
        for _ in range(per_field):
            record = next(targets)
            if field == "scope":
                rewrite(record, scope="global", project=None)
            elif field == "speaker":  # いまの発言者と違う値にする
                rewrite(record, speaker="system" if record["speaker"] != "system" else "user")
            else:
                rewrite(record, **{field: value})
            changed[record["record_id"]] = field
    report = intake.verify(copy)
    found = {Path(e["path"]).stem for e in report["errors"] if e["kind"] == "broken_record"}
    detected = {field: sum(1 for rid, f in changed.items() if f == field and rid in found) for field in edits}
    pending_beta = {r["record_id"] for r in intake.pending(copy, "beta", include_global=True)[0]}
    # 壊れた記録への再送信
    entries = {intake.record_id_for(e["source"], e["session_id"], e["utterance_id"]): e for e in make_entries(len(records))}
    resend = {}
    unchanged = True
    for rid in list(changed)[: 3 * per_field]:
        path = intake.record_path(copy, rid)
        before = path.read_bytes()
        status = intake.submit(copy, entries[rid]).status
        resend[status] = resend.get(status, 0) + 1
        unchanged = unchanged and path.read_bytes() == before
    truncated = [r for r in alpha if r["record_id"] not in changed][:per_field]
    for record in truncated:
        path = intake.record_path(copy, record["record_id"])
        path.write_bytes(path.read_bytes()[:50])
        status = intake.submit(copy, entries[record["record_id"]]).status
        resend[status] = resend.get(status, 0) + 1
    # 不正な文字の行
    batch = [{**make_entries(1)[0], "session_id": "bad-chars", "utterance_id": f"bad.{n:04d}",
              "content": ("a\ud800b" if n % 10 == 0 else f"正常な行 {n}")} for n in range(200)]
    statuses = {}
    raised = None
    try:
        for result in intake.submit_many(copy, batch):
            statuses[result.status] = statuses.get(result.status, 0) + 1
    except Exception as e:  # noqa: BLE001  評価では、例外になったこと自体を結果に残す
        raised = type(e).__name__
    # ハッシュも計算し直した書き換え（悪意のある改変は防げないことの記録）
    untouched = [r for r in records if r["record_id"] not in changed and r not in truncated and r["project"] == "beta"]
    recomputed_reflected = [r for r in untouched if r["record_id"] in reflected][:per_field]
    recomputed_pending = [r for r in untouched if r["record_id"] not in reflected][:per_field]
    for record in recomputed_reflected + recomputed_pending:
        data = rewrite(record, project="gamma")
        rewrite(record, record_sha256=intake.record_hash(data))
    after = intake.verify(copy)
    mismatch = {e["record_id"] for e in after["errors"] if e["kind"] == "reflection_mismatch"}
    broken = {Path(e["path"]).stem for e in after["errors"] if e["kind"] == "broken_record"}
    return {
        "edited_per_field": per_field,
        "edits_detected": detected,
        "edited_records_listed_as_pending_of_other_project": len(pending_beta & set(changed)),
        "resend_over_broken_record": resend,
        "broken_files_unchanged_by_resend": unchanged,
        "bad_character_batch": {"lines": len(batch), "bad_lines": 20, "statuses": statuses, "raised": raised},
        "recomputed_hash": {
            "reflected_rewritten": len(recomputed_reflected),
            "reflected_detected": len(mismatch & {r["record_id"] for r in recomputed_reflected}),
            "pending_rewritten": len(recomputed_pending),
            "pending_detected": len((mismatch | broken) & {r["record_id"] for r in recomputed_pending}),
        },
    }


def processor_check(store):
    holder = spawn("hold-lock", store, 30)
    assert holder.stdout.readline().strip() == "locked"
    busy = False
    try:
        intake.ProcessorLock(store, "second").acquire()
    except intake.ProcessorBusy:
        busy = True
    holder.kill()  # ロックを持ったまま異常終了
    holder.communicate()
    rows, _, _ = intake.pending(store)
    half = [r["record_id"] for r in rows[: len(rows) // 2]]
    with intake.ProcessorLock(store, "bench") as lock:
        written, skipped, missing, broken = intake.mark_reflected(store, lock, half, "bench")
        again = intake.mark_reflected(store, lock, half, "bench")
    after, _, _ = intake.pending(store)
    report = intake.verify(store)
    return {
        "second_processor_refused": busy,
        "lock_released_after_crash": True,  # 上の with が ProcessorBusy にならずに入れた
        "marked": len(written),
        "rerun_skipped": len(again[1]),
        "pending_before": len(rows),
        "pending_after": len(after),
        "verify_reflected": report["reflected"],
        "verify_errors": len(report["errors"]),
    }


def run(out, scales, workers):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results = {"workers": workers, "platform": sys.platform, "python": sys.version.split()[0], "scales": {}}
    for total in scales:
        base = out / f"s{total}"
        if base.exists():
            shutil.rmtree(base)
        entries = make_entries(total)
        store = base / "store"
        scale = {"entries": total}
        scale["concurrency"] = concurrency_check(store, entries, workers, base / "work-concurrency")
        scale["resend"] = resend_check(store, entries)
        scale["project_mistake"] = project_mistake_check(store, entries)
        scale["same_text"] = same_text_check(store, entries)
        scale["order"] = order_check(store)
        scale["corruption"] = corruption_check(store, base)
        scale["processor"] = processor_check(store)
        scale["integrity"] = integrity_check(store, base)
        scale["crash"] = crash_check(base / "store-crash", entries, workers, base / "work-crash")
        results["scales"][str(total)] = scale
        print(f"[規模 {total}] 完了", flush=True)
    (out / "intake_eval.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(summarize(results))
    return results


def summarize(results):
    lines = []
    for total, s in results["scales"].items():
        c, r, cr = s["concurrency"], s["concurrency"]["reconcile"], s["crash"]
        lines += [
            f"== {total} 件（{results['workers']} プロセス、各発言を2回送信）",
            f"同時受付: {c['results']}、{c['seconds']} 秒（{c['per_second']} 件/秒）。記録 {r['records']}・欠落 {r['missing']}・"
            f"重複 {r['duplicated']}・内容の違い {r['content_mismatch']}・破損 {r['broken']}・点検の不整合 {c['verify_errors']}",
            f"再送信: {s['resend']['results']}、記録は不変 {s['resend']['unchanged']}",
            f"取り違え: 別プロジェクト {s['project_mistake']['moved_project']}・共通へ {s['project_mistake']['moved_to_global']}・"
            f"指定なし {s['project_mistake']['no_project']}・指定の食い違い {s['project_mistake']['explicit_mismatch']}、"
            f"記録は不変 {s['project_mistake']['unchanged']}",
            f"同じ本文の別の発言: {s['same_text']}",
            f"順序: 受付の順で隣り合う2件のうち発言日時と逆 {s['order']['adjacent_out_of_utterance_order']}/{s['order']['records'] - 1}、"
            f"受付時刻の同時 {s['order']['same_received_at']}",
            f"異常終了: 途中で止まったプロセス {cr['crashed_processes']}、止まった後の記録 {cr['after_crash']['records']}"
            f"（破損 {cr['after_crash']['broken']}・一時ファイル {cr['after_crash']['temporary_files']}）、外から終了の後 "
            f"{cr['after_kill']['records']}（破損 {cr['after_kill']['broken']}）、再実行 {cr['rerun']}、最終 欠落 {cr['final']['missing']}・"
            f"重複 {cr['final']['duplicated']}・内容の違い {cr['final']['content_mismatch']}",
            f"破損の検出: 切り詰め {s['corruption']['truncated_found']}・書き換え {s['corruption']['edited_found']}・"
            f"置き場所 {s['corruption']['moved_found']}・{s['corruption']['error_kinds']}",
            f"確定処理: 2つ目を拒否 {s['processor']['second_processor_refused']}・異常終了でロック解放 "
            f"{s['processor']['lock_released_after_crash']}・反映 {s['processor']['marked']}・未処理 "
            f"{s['processor']['pending_before']}→{s['processor']['pending_after']}",
            f"項目の書き換えの検出（各 {s['integrity']['edited_per_field']} 件）: {s['integrity']['edits_detected']}、"
            f"別プロジェクトの未処理に出た件数 {s['integrity']['edited_records_listed_as_pending_of_other_project']}",
            f"壊れた記録への再送信: {s['integrity']['resend_over_broken_record']}、既存のファイルは不変 "
            f"{s['integrity']['broken_files_unchanged_by_resend']}",
            f"不正な文字の行: {s['integrity']['bad_character_batch']}",
            f"ハッシュも計算し直した書き換え: {s['integrity']['recomputed_hash']}",
        ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m benchmarks.intake_eval")
    sub = parser.add_subparsers(dest="command")
    w = sub.add_parser("worker")
    w.add_argument("store")
    w.add_argument("entries")
    w.add_argument("results")
    w.add_argument("--start-at", type=float)
    w.add_argument("--crash-after", type=int)
    w.add_argument("--no-fsync", action="store_true")
    h = sub.add_parser("hold-lock")
    h.add_argument("store")
    h.add_argument("seconds", type=float)
    parser.add_argument("--out")
    parser.add_argument("--scales", type=int, nargs="+", default=[1000, 10000])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if args.command == "worker":
        worker(args.store, args.entries, args.results, args.start_at, args.crash_after, not args.no_fsync)
    elif args.command == "hold-lock":
        hold_lock(args.store, args.seconds)
    else:
        if not args.out:
            parser.error("--out を指定してください")
        run(args.out, args.scales, args.workers)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
