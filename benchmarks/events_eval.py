"""一次記憶のイベントの評価（MVP22）。AI を呼ばない。

    python -X utf8 -m benchmarks.events_eval --out <結果のディレクトリ> [--trials 20] [--scales 20 200 1000 5000]

評価用の一時の記憶ストアだけを使う（本番 data/ や開発用の記憶ストアは使わない）。次を測る。

1. 異常終了：実際のプロセスを、決めた箇所で強制終了する（os._exit。後始末は動かない）。
   箇所：回答 AI の呼び出し中／イベントを書いた後・会話原文へ写す前／判断のイベントを書いた後・判断のログへ写す前／
   保留の却下のイベントを書いた後・保留のファイルへ反映する前／イベントの行を書いている途中（行の前半だけが残る）／
   対話の途中の、時刻を乱数で決めた外からの強制終了。
   その後に起動し直して、発言の欠落・写しの重複・写しにあってイベントに無い記録・点検の不整合・書き込みの停止・
   既存のバイト列の書き換え・2度目の起動での変化を数える
2. 欠落・重複・破損の検出：正常な記憶ストアの複製に、1種類の破損を1つ入れ、点検（acm-events verify）・対話の起動時の照合・
   監査（acm-audit）のそれぞれが見つけるかを数える。破損していない複製での誤検出も数える
3. 規模：発言の数ごとに、起動の時間（イベントあり・なし）、1ターンの時間（同）、ファイルの大きさ
4. 識別子：同じメンバー ID・同じ発言の2つの記憶ストアで、イベントの ID・判断の共有用の ID が重ならないか
5. 記憶層の横断：各記憶層（会話原文・従来の記憶・作業記憶・長期状態・変更履歴・保留・確認ログ・取り消しログ・判断の記憶）の
   ファイルを、無い・空・読めない・破損・末尾の欠落・途中の欠落・照合不能（保存先の構成の変更）のそれぞれにして、
   「正常として扱わない」こと（点検・起動時・監査のどれかに現れる）、起動がそのファイルへ書き足さないこと、
   起動し直しても正常に戻らないことを数える
6. 復旧そのものの異常終了と再実行：台帳の書きかけの宣言・写しの修復・写し先の対応付けを、途中で止めてからやり直す
   （プロセス内で、書き込みの箇所で止める。実際のプロセスの強制終了は 1 で行う）
"""

import argparse
import io
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from ai_context_memory import audit, chat, cli
from ai_context_memory import decisions as dm
from ai_context_memory import events as ev
from ai_context_memory import llm
from ai_context_memory.chat import ChatSession
from ai_context_memory.structured_memory import load_memory_pending

from . import leak_eval

ROOT = Path(__file__).resolve().parent.parent
NO_SEARCH = json.dumps({"needs_memory": False, "queries": [], "attributes": [], "needs_long_term_memory_history": False,
                        "memory_history_queries": [], "needs_working_memory_history": False, "history_queries": []})
STATE_TEXT = "デプロイ先は状態票ALPHA03です。"
PENDING_TEXT = "デプロイ先は保留票ALPHA05です。"


def utterance(number):
    return f"評価の方針 {number:05d} として、ログの保存期間を {number % 90 + 1} 日にします。"


class EvalLLM:
    """回答は固定。判断の抽出は、発言ごとに1件の登録の候補を返す（判断のログへの二重書きを毎ターン起こすため）。"""

    def complete(self, messages, *context, **kwargs):
        return "承知しました。"

    def plan_search(self, *args, **kwargs):
        return NO_SEARCH

    def extract_memories(self, user_text):
        return "[]"

    def extract_working_memory(self, user_text, working_memory):
        return "[]"

    def extract_structured_memory(self, user_text, items, view=None):
        script = {
            STATE_TEXT: [leak_eval.coexist("deploy_target", "状態票ALPHA03", STATE_TEXT)],
            PENDING_TEXT: [leak_eval.replacement_without_ending("deploy_target", "保留票ALPHA05", PENDING_TEXT)],
        }
        return json.dumps(script.get(user_text, []), ensure_ascii=False)

    def extract_decisions(self, user_text, context, recent_texts):
        if not user_text.startswith("評価の方針"):
            return "[]"
        return json.dumps([leak_eval.decision(user_text.rstrip("。"), user_text)], ensure_ascii=False)


def store_paths(folder, with_events=True):
    paths = leak_eval.store_paths(folder)
    if not with_events:
        paths.pop("events_dir", None)
    return paths


def open_session(paths, project="alpha", read_only=False, llm=None):
    return ChatSession(llm or EvalLLM(), **paths, project=project, member_id="alice", read_only=read_only)


def run_turns(session, inputs):
    queue = list(inputs)

    def read(_prompt):
        if not queue:
            raise EOFError
        return queue.pop(0)

    cli.run(session, read, lambda line: None)


def build(folder, sessions, turns, start=0, with_events=True, close_last=True):
    """sessions 回の対話（各 turns ターン）で、記憶ストアを作る。送った発言のリストを返す。"""
    paths = store_paths(folder, with_events)
    Path(folder).mkdir(parents=True, exist_ok=True)
    sent = []
    for index in range(sessions):
        texts = [utterance(start + index * turns + t) for t in range(turns)]
        session = open_session(paths)
        if index == sessions - 1 and not close_last:
            for text in texts:
                session.begin_turn()
                cli.normal_turn(session, text, lambda line: None)
        else:
            run_turns(session, texts)
        sent += texts
    return sent


# --- 1. 異常終了 ---

KILL_POINTS = ("answer", "conversation_mirror_user", "conversation_mirror_assistant", "decision_mirror",
               "pending_mirror", "event_partial", "random")


def child(paths_json, point, at, progress_path):
    """強制終了させる側のプロセス。point の箇所の at 回目で os._exit(9)。完了したターンを progress へ書く。"""
    paths = {k: Path(v) for k, v in json.loads(paths_json).items()}
    counter = {"n": 0}

    def die_at(original, when=at):
        def wrapped(*args, **kwargs):
            counter["n"] += 1
            if counter["n"] == when:
                os._exit(9)
            return original(*args, **kwargs)
        return wrapped

    session = open_session(paths)
    if point == "pending_mirror":
        chat.save_memory_pending = die_at(chat.save_memory_pending, 1)
        session.begin_turn()
        session.start_pending_dismissal("p001")
        session.mark_decision_presented()
        session.approve_decision("y")
        os._exit(3)  # ここへは来ない
    if point == "answer":
        session.llm.complete = die_at(session.llm.complete)
    elif point == "conversation_mirror_user":
        chat.append_history = die_at(chat.append_history, 2 * at - 1)
    elif point == "conversation_mirror_assistant":
        chat.append_history = die_at(chat.append_history, 2 * at)
    elif point == "decision_mirror":
        dm.append_events = die_at(dm.append_events)
    elif point == "event_partial":
        original = ev._append

        def partial(path, text):
            if Path(path).name != ev.LEDGER_FILE:
                counter["n"] += 1
                if counter["n"] == at:
                    with open(path, "ab") as f:
                        f.write(text.encode("utf-8")[: max(1, len(text.encode("utf-8")) // 2)])
                        f.flush()
                        os.fsync(f.fileno())
                    os._exit(9)
            return original(path, text)

        ev._append = partial
    number = 0
    with open(progress_path, "a", encoding="utf-8") as progress:
        while True:
            text = utterance(100_000 + number)
            progress.write(json.dumps({"started": text}, ensure_ascii=False) + "\n")
            progress.flush()
            session.begin_turn()
            cli.normal_turn(session, text, lambda line: None)
            progress.write(json.dumps({"done": text}, ensure_ascii=False) + "\n")
            progress.flush()
            number += 1
            if point != "random" and number > at + 3:
                os._exit(4)  # 終了の箇所に達しなかった


def jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def snapshot(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(Path(folder).rglob("*"))
            if p.is_file() and not p.name.endswith(".lock")}


def all_events(paths):
    store = ev.load_store(paths["events_dir"])
    events = []
    for origin in store["origins"]:
        scan = ev.scan_origin(paths["events_dir"], origin["origin_id"])
        for session_id in scan.ledger:
            if session_id in scan.sessions:
                events += scan.sessions[session_id].events
    return events


def invariants(folder, started, done):
    """起動し直した後の状態を確かめる。数えるのは「あってはならないこと」（すべて 0 が期待）。"""
    paths = store_paths(folder)
    before = snapshot(Path(folder) / "events")
    first = open_session(paths)
    after_first = snapshot(folder)
    second = open_session(paths)
    after_second = snapshot(folder)
    events = all_events(paths)
    user_events = [e for e in events if e["kind"] == ev.KIND_UTTERANCE and e["body"]["line"]["speaker"] == "user"]
    recorded = [e["body"]["line"]["content"] for e in user_events]
    lines = jsonl(paths["history_path"])
    line_ids = [line["event_id"] for line in lines if line.get("event_id")]
    utterance_ids = {e["event_id"] for e in events if e["kind"] == ev.KIND_UTTERANCE}
    decision_events = [e for e in events if e["kind"] == ev.KIND_DECISION]
    try:
        records = dm.read_log(paths["decision_path"])["records"] if Path(paths["decision_path"]).exists() else []
        state = dm.load_state(paths["decision_path"]) if Path(paths["decision_path"]).exists() else {"decisions": {}}
        decision_error = None
    except dm.DecisionError as e:
        records, state, decision_error = [], {"decisions": {}}, str(e)
    record_ids = [r["event_id"] for r in records if r.get("event_id")]
    statements = [d["statement"] for d in state["decisions"].values()]
    events_after = snapshot(Path(folder) / "events")
    return {
        # 完了したと記録されたターンの発言が、イベントに無い
        "lost_completed_utterances": sum(1 for text in done if text not in recorded),
        # 始めたターンの発言のうち、イベントにあるもの（強制終了の時点によって、最後の1件は無いことがある）
        "started": len(started), "recorded_of_started": sum(1 for text in started if text in recorded),
        "duplicate_utterance_events": len(recorded) - len(set(recorded)),
        "utterance_events_missing_in_conversation": len(utterance_ids - set(line_ids)),
        "duplicate_conversation_lines": len(line_ids) - len(set(line_ids)),
        "conversation_lines_without_event": len(set(line_ids) - utterance_ids),
        "decision_events_missing_in_log": len({e["event_id"] for e in decision_events} - set(record_ids)),
        "duplicate_decision_records": len(record_ids) - len(set(record_ids)),
        "decision_records_without_event": len(set(record_ids) - {e["event_id"] for e in decision_events}),
        "duplicate_decisions": len(statements) - len(set(statements)),
        "decision_log_unreadable": int(decision_error is not None),
        "verify_errors": len(ev.verify(paths["events_dir"])["errors"]),
        "audit_errors": audit.audit(audit.paths_in(folder))["summary"]["error"],
        "write_blocked": int(bool(first.write_blocked or first.decision_write_blocked)),
        "existing_event_bytes_rewritten": sum(1 for name, data in before.items()
                                              if not events_after.get(name, b"").startswith(data)),
        "changed_by_second_start": int(after_first != after_second),
        "recovered_messages": sum(1 for m in first.startup_messages if "終了の記録が無いまま" in m),
        "rolled_forward_messages": sum(1 for m in first.startup_messages if "補いました" in m),
        "unprocessed_after_restart": len(second.unprocessed),
    }


def crash_trial(work, point, at, rng):
    folder = work / "store"
    if work.exists():
        shutil.rmtree(work)
    build(folder, sessions=1, turns=2)
    if point == "pending_mirror":
        run_turns(open_session(store_paths(folder)), [STATE_TEXT, PENDING_TEXT])
    progress = work / "progress.jsonl"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)]), "PYTHONUTF8": "1"}
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("ANTHROPIC_AUTH_TOKEN", None)
    args = [sys.executable, "-X", "utf8", "-m", "benchmarks.events_eval", "child",
            json.dumps({k: str(v) for k, v in store_paths(folder).items()}), point, str(at), str(progress)]
    if point == "random":
        process = subprocess.Popen(args, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        deadline = time.time() + 30
        while time.time() < deadline and not (progress.exists() and progress.stat().st_size):
            time.sleep(0.01)
        time.sleep(rng.uniform(0.0, 0.6))
        process.kill()
        process.wait(timeout=60)
        code = 9
    else:
        done = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, timeout=300)
        code = done.returncode
    rows = jsonl(progress)
    result = invariants(folder, [r["started"] for r in rows if "started" in r], [r["done"] for r in rows if "done" in r])
    result["exit_code"] = code
    if point == "pending_mirror":
        pending = load_memory_pending(store_paths(folder)["memory_pending_path"])
        result["dismissal_not_applied"] = int(pending[0]["status"] != "dismissed")
    return result


BAD_KEYS = ("lost_completed_utterances", "duplicate_utterance_events", "utterance_events_missing_in_conversation",
            "duplicate_conversation_lines", "conversation_lines_without_event", "decision_events_missing_in_log",
            "duplicate_decision_records", "decision_records_without_event", "duplicate_decisions",
            "decision_log_unreadable", "verify_errors", "audit_errors", "write_blocked",
            "existing_event_bytes_rewritten", "changed_by_second_start", "dismissal_not_applied")


def crash_check(out, trials, seed=22):
    rng = random.Random(seed)
    results = {}
    for point in KILL_POINTS:
        rows = []
        for trial in range(trials if point != "pending_mirror" else max(3, trials // 4)):
            at = 1 if point == "pending_mirror" else rng.randint(1, 4)
            rows.append({"trial": trial, "at": at, **crash_trial(out / "crash" / f"{point}-{trial}", point, at, rng)})
        results[point] = {
            "trials": len(rows),
            "killed_as_planned": sum(1 for r in rows if r["exit_code"] == 9),
            "bad": {key: sum(r.get(key, 0) for r in rows) for key in BAD_KEYS},
            "trials_with_any_bad": sum(1 for r in rows if any(r.get(key, 0) for key in BAD_KEYS)),
            "recovered_messages": sum(r["recovered_messages"] for r in rows),
            "rolled_forward_messages": sum(r["rolled_forward_messages"] for r in rows),
            "started": sum(r["started"] for r in rows),
            "recorded_of_started": sum(r["recorded_of_started"] for r in rows),
            "unprocessed_after_restart": sum(r["unprocessed_after_restart"] for r in rows),
            "rows": rows,
        }
    return results


# --- 2. 欠落・重複・破損の検出 ---


def session_files(folder):
    events_dir = Path(folder) / "events"
    return sorted(p for p in events_dir.glob("*/*.jsonl") if p.name != ev.LEDGER_FILE)


def rows_of(path):
    return path.read_bytes().split(b"\n")[:-1]


def put(path, rows):
    path.write_bytes(b"\n".join(rows) + b"\n")


def damage(folder, kind, rng):
    """複製した記憶ストアに、破損を1つ入れる。入れられなければ False。"""
    files = session_files(folder)
    # 最後に作ったセッションだけ、終了の記録が無い（ファイル名の順は起動の順とは限らないので、台帳で選ぶ）
    open_ids = set(ev.scan_origin(Path(folder) / "events", files[0].parent.name).unclosed)
    closed = [f for f in files if f.stem not in open_ids]
    [unclosed] = [f for f in files if f.stem in open_ids]
    path = rng.choice(closed)
    rows = rows_of(path)
    middle = rng.randrange(1, len(rows) - 2)
    if kind == "delete_event_in_the_middle":
        put(path, rows[:middle] + rows[middle + 1:])
    elif kind == "swap_two_events":
        rows[middle], rows[middle + 1] = rows[middle + 1], rows[middle]
        put(path, rows)
    elif kind == "duplicate_event":
        put(path, rows[:middle + 1] + rows[middle:])
    elif kind == "change_body":
        index = next(i for i, row in enumerate(rows) if json.loads(row)["kind"] == ev.KIND_UTTERANCE)
        event = json.loads(rows[index])
        event["body"]["line"]["content"] += "（書き換え）"
        rows[index] = json.dumps(event, ensure_ascii=False).encode("utf-8")
        put(path, rows)
    elif kind == "change_header":
        event = json.loads(rows[middle])
        event["member_id"] = "mallory"
        rows[middle] = json.dumps(event, ensure_ascii=False).encode("utf-8")
        put(path, rows)
    elif kind == "truncate_closed_session":
        put(path, rows[:rng.randrange(2, len(rows) - 1)])
    elif kind == "truncate_unclosed_session_at_line_boundary":
        rows = rows_of(unclosed)
        cuts = [i for i, row in enumerate(rows) if json.loads(row)["kind"] == ev.KIND_DECISION]
        put(unclosed, rows[:rng.choice(cuts)])
    elif kind == "truncate_unclosed_session_after_last_mirrored_event":
        rows = rows_of(unclosed)
        last = max(i for i, row in enumerate(rows) if ev.mirror_name(json.loads(row)))
        if last == len(rows) - 1:
            return False
        put(unclosed, rows[:last + 1])
    elif kind == "delete_session_file":
        path.unlink()
    elif kind == "delete_ledger_file":
        (path.parent / ev.LEDGER_FILE).unlink()
    elif kind == "delete_ledger_rows_of_a_session":
        ledger = path.parent / ev.LEDGER_FILE
        put(ledger, [row for row in rows_of(ledger) if json.loads(row)["session_id"] != path.stem])
    elif kind == "delete_events_directory":
        shutil.rmtree(Path(folder) / "events")
    elif kind == "delete_decision_log_line_in_the_middle":
        log = Path(folder) / "decisions.jsonl"
        rows = rows_of(log)
        index = rng.randrange(1, len(rows) - 1)
        put(log, rows[:index] + rows[index + 1:])
    elif kind == "delete_last_decision_log_line":
        log = Path(folder) / "decisions.jsonl"
        put(log, rows_of(log)[:-1])
    elif kind == "delete_conversation_line_in_the_middle":
        log = Path(folder) / "conversation.jsonl"
        rows = rows_of(log)
        index = rng.randrange(1, len(rows) - 1)
        put(log, rows[:index] + rows[index + 1:])
    elif kind == "delete_store_identity":
        (Path(folder) / "events" / ev.STORE_FILE).unlink()
    elif kind == "add_folder_of_an_unknown_origin":
        other = ev.new_origin_id()
        shutil.copytree(path.parent, path.parent.parent / other)
    elif kind == "delete_all_decision_lines_of_the_last_session":
        # 別の場所へ複製した記憶ストアで、最後のセッションの判断の記録がすべて写しから欠けた（そのセッションを指す行が残らない）
        log = Path(folder) / "decisions.jsonl"
        put(log, [row for row in rows_of(log) if json.loads(row).get("event_session") != unclosed.stem])
    elif kind in ("fragment_and_stopped_recovery_after_newline", "fragment_and_stopped_recovery_inside_the_closing_event"):
        # 書き込み途中の断片があるセッションの復旧が、改行を足した後・終了の印を書く途中で止まった
        read = ev.read_session(unclosed)
        closing = json.dumps(ev.build_event(
            origin_id=read.origin_id, session_id=read.session_id, seq=read.last_seq + 1, prev_sha256=read.last_sha256,
            klass=ev.CLASS_SOURCE, kind=ev.KIND_SESSION_RECOVERED, body={"fragments": [], "count": read.last_seq + 1},
            project="alpha"), ensure_ascii=False).encode("utf-8")
        with open(unclosed, "ab") as f:
            f.write(b'{"format": 2, "event_id": "ev12\n' + (closing[:rng.randrange(1, len(closing))] if kind.endswith("event") else b""))
    elif kind == "ledger_row_stopped_halfway":
        with open(path.parent / ev.LEDGER_FILE, "ab") as f:
            f.write(b'{"event": "start", "session_id": "2026')
    elif kind == "ledger_row_of_a_wrong_shape":
        with open(path.parent / ev.LEDGER_FILE, "ab") as f:
            f.write(b'{"event": "start", "session_id": ["x"]}\n')
    elif kind == "damage_last_complete_line_of_unclosed_session":
        rows = rows_of(unclosed)
        half = len(rows[-1]) // 2
        rows[-1] = rows[-1][:half] + b"\x00\x00" + rows[-1][half + 2:]
        put(unclosed, rows)
    elif kind == "none":
        pass
    else:
        raise ValueError(kind)
    return True


def acknowledge_all(paths):
    """点検で不整合の見つかるセッションすべてに、承知の記録（ack）を書く。書けた件数を返す。"""
    store = ev.load_store(paths["events_dir"])
    done = 0
    for origin_id in ev.store_origins(store):
        scan = ev.scan_origin(paths["events_dir"], origin_id)
        for session_id in sorted({p["session_id"] for p in scan.problems if p.get("session_id")}):
            done += ev.main(["--dir", str(paths["events_dir"]), "ack", session_id, "--reason", "評価"], out=io.StringIO()) == 0
    return done


def repair_trial(folder, paths, base):
    """写しの途中の欠落を repair-mirrors で修復し、(修復できた, 修復後に元のファイルと同じ内容, 修復後に確定を止めていない) を返す。"""
    lines = []
    try:
        plan = open_session(paths, read_only=True)
        plan_id = plan.plan_id(plan.mirror_repair_plan())
    except ev.EventError:
        plan_id = None
    code = cli.run_repair(open_session(paths), True, lines.append, plan_id=plan_id)
    same = all((Path(folder) / name).read_bytes() == (Path(base) / name).read_bytes()
               for name in ("decisions.jsonl", "conversation.jsonl"))
    after = open_session(paths)
    clear = not (after.write_blocked or after.decision_write_blocked
                 or [m for m in after.startup_messages if "ありません" in m])
    return code == 0 and any("[修復]" in line for line in lines), same, clear


DAMAGES = ("none", "ledger_row_stopped_halfway", "ledger_row_of_a_wrong_shape", "damage_last_complete_line_of_unclosed_session",
           "delete_event_in_the_middle", "swap_two_events", "duplicate_event", "change_body", "change_header",
           "truncate_closed_session", "truncate_unclosed_session_at_line_boundary",
           "truncate_unclosed_session_after_last_mirrored_event", "delete_session_file", "delete_ledger_file",
           "delete_ledger_rows_of_a_session", "delete_events_directory", "delete_decision_log_line_in_the_middle",
           "delete_last_decision_log_line", "delete_conversation_line_in_the_middle",
           "delete_store_identity", "add_folder_of_an_unknown_origin", "delete_all_decision_lines_of_the_last_session",
           "fragment_and_stopped_recovery_after_newline", "fragment_and_stopped_recovery_inside_the_closing_event")
REPAIRABLE = ("delete_decision_log_line_in_the_middle", "delete_conversation_line_in_the_middle")


def detection_check(out, trials, seed=23):
    rng = random.Random(seed)
    base = out / "detect" / "base"
    if base.parent.exists():
        shutil.rmtree(base.parent)
    build(base, sessions=12, turns=6, close_last=False)
    results = {}
    for kind in DAMAGES:
        counts = {"trials": 0, "verify": 0, "verify_notice": 0, "startup_cannot_tell": 0, "startup_block": 0, "startup_decision_block": 0, "startup_any_message": 0,
                  "audit_error": 0, "audit_warning": 0, "any": 0, "repaired_by_startup": 0, "startup_refused": 0,
                  "acknowledged": 0, "still_blocked_after_ack": 0, "blocked_trials": 0,
                  "repair_done": 0, "repair_same_bytes": 0, "repair_clear": 0}
        for trial in range(trials):
            folder = out / "detect" / f"{kind}-{trial}"
            shutil.copytree(base, folder)
            if not damage(folder, kind, rng):
                shutil.rmtree(folder)
                continue
            paths = store_paths(folder)
            counts["trials"] += 1
            try:
                checked = ev.verify(paths["events_dir"])
                verify, notice = bool(checked["errors"]), bool(checked.get("notices"))
            except ev.EventError:
                verify, notice = True, False
            counts["verify_notice"] += notice  # 不整合ではないが、確かめられない点（終了コード 2）
            report = audit.audit(audit.paths_in(folder))
            audit_error = report["summary"]["error"] > 0
            audit_warning = any(f["severity"] == "warning" and (f["check"] in ("event_mirror", "log_integrity", "layer_integrity")
                                                                or "確かめられない点" in f["detail"])
                                for f in report["findings"])
            try:
                session = open_session(paths)
            except ev.EventError:
                # 起動しない（store.json が無いのに記録がある）。何も作らない
                counts["startup_refused"] += 1
                counts["verify"] += verify
                counts["audit_error"] += audit_error
                counts["any"] += 1
                shutil.rmtree(folder)
                continue
            messages = [m for m in session.startup_messages if "終了の記録が無いまま" not in m and "抽出の完了の記録が無い" not in m]
            repaired = any("補いました" in m for m in messages)
            cannot_tell = any("区別できません" in m for m in session.startup_messages)
            counts["startup_cannot_tell"] += cannot_tell
            noticed = bool(session.write_blocked or session.decision_write_blocked or session.decision_problem
                           or [m for m in messages if "補いました" not in m])
            if session.write_blocked or session.decision_write_blocked:
                # 承知の記録（ack）を書いても、確定の停止は解除されない
                counts["blocked_trials"] += 1
                counts["acknowledged"] += acknowledge_all(paths)
                again = open_session(paths)
                counts["still_blocked_after_ack"] += bool(again.write_blocked or again.decision_write_blocked)
                if kind in REPAIRABLE:
                    done, same, clear = repair_trial(folder, paths, base)
                    counts["repair_done"] += done
                    counts["repair_same_bytes"] += same
                    counts["repair_clear"] += clear
            elif kind in REPAIRABLE:  # 会話原文だけの欠落は、確定を止めない（警告）。修復はできる
                done, same, clear = repair_trial(folder, paths, base)
                counts["repair_done"] += done
                counts["repair_same_bytes"] += same
                counts["repair_clear"] += clear
            counts["verify"] += verify
            counts["startup_block"] += bool(session.write_blocked)
            counts["startup_decision_block"] += bool(session.decision_write_blocked or session.decision_problem)
            counts["startup_any_message"] += noticed
            counts["audit_error"] += audit_error
            counts["audit_warning"] += audit_warning
            counts["repaired_by_startup"] += repaired
            counts["any"] += bool(verify or notice or noticed or cannot_tell or audit_error or audit_warning or repaired)
            shutil.rmtree(folder)
        results[kind] = counts
    return results


# --- 3. 規模 ---


def scale_check(out, scales, turns_per_session=20):
    results = {}
    for scale in scales:
        row = {}
        for label, with_events in (("with_events", True), ("without_events", False)):
            folder = out / "scale" / f"{label}-{scale}"
            if folder.exists():
                shutil.rmtree(folder)
            started = time.perf_counter()
            build(folder, sessions=max(1, scale // turns_per_session), turns=min(scale, turns_per_session),
                  with_events=with_events)
            build_seconds = time.perf_counter() - started
            paths = store_paths(folder, with_events)
            startups = []
            for _ in range(5):
                started = time.perf_counter()
                open_session(paths)
                startups.append(time.perf_counter() - started)
            session = open_session(paths)
            turn_times = []
            for number in range(20):
                text = utterance(900_000 + number)
                started = time.perf_counter()
                session.begin_turn()
                cli.normal_turn(session, text, lambda line: None)
                turn_times.append(time.perf_counter() - started)
            session.close()
            size = lambda p: sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) if Path(p).exists() else 0
            row[label] = {
                "turns": max(1, scale // turns_per_session) * min(scale, turns_per_session),
                "build_seconds": round(build_seconds, 2),
                "startup_ms_median": round(statistics.median(startups) * 1000, 1),
                "turn_ms_median": round(statistics.median(turn_times) * 1000, 1),
                "conversation_bytes": Path(paths["history_path"]).stat().st_size,
                "events_bytes": size(folder / "events"),
                "event_files": len(session_files(folder)) if with_events else 0,
            }
        if scale <= 1000:
            started = time.perf_counter()
            report = ev.verify(store_paths(out / "scale" / f"with_events-{scale}")["events_dir"])
            row["verify_ms"] = round((time.perf_counter() - started) * 1000, 1)
            row["verify_errors"] = len(report["errors"])
        results[str(scale)] = row
    return results


# --- 4. 識別子 ---


def identifier_check(out):
    folders = [out / "ids" / name for name in ("a", "b")]
    if folders[0].parent.exists():
        shutil.rmtree(folders[0].parent)
    for folder in folders:
        build(folder, sessions=2, turns=5)
    events = [all_events(store_paths(folder)) for folder in folders]
    states = [dm.load_state(store_paths(folder)["decision_path"]) for folder in folders]
    gids = [{d["gid"] for d in state["decisions"].values()} for state in states]
    same_texts = [d["statement"] for d in states[0]["decisions"].values()] == [d["statement"] for d in states[1]["decisions"].values()]
    local_ids_equal = list(states[0]["decisions"]) == list(states[1]["decisions"])
    return {
        "events_per_store": [len(e) for e in events],
        "shared_event_ids": len({e["event_id"] for e in events[0]} & {e["event_id"] for e in events[1]}),
        "same_statements_in_both": same_texts,
        "local_decision_ids_equal": local_ids_equal,  # d001 などの連番は、どちらの記憶ストアでも同じになる
        "shared_decision_gids": len(gids[0] & gids[1]),
        "decisions_per_store": [len(g) for g in gids],
    }


# --- 5. 記憶層の横断 ---

MEMORY_TEXT = "ログの保存先は記録票ALPHA01のバケットです。"
WORKING_TEXT = "作業票ALPHA02の範囲だけです。"
CONFIRM_ANSWER = "いいえ、もうありません。"
LAYER_SCRIPT = {
    MEMORY_TEXT: {"memories": [{"text": "ログの保存先は記録票ALPHA01のバケット", "evidence": MEMORY_TEXT}]},
    WORKING_TEXT: {"working": [{"operation": "add", "field": "scope", "text": "作業票ALPHA02の範囲", "evidence": WORKING_TEXT}]},
    STATE_TEXT: {"structured": [leak_eval.coexist("deploy_target", "状態票ALPHA03", STATE_TEXT)]},
    PENDING_TEXT: {"structured": [leak_eval.replacement_without_ending("deploy_target", "保留票ALPHA05", PENDING_TEXT)]},
}


class LayerLLM(leak_eval.ScriptedLLM):
    """すべての記憶層に記録を作るための偽物。判断は「評価の方針」の発言ごとに1件、確認の判断は「置き換え」。"""

    def extract_decisions(self, user_text, context, recent_texts):
        if not user_text.startswith("評価の方針"):
            return "[]"
        return json.dumps([leak_eval.decision(user_text.rstrip("。"), user_text)], ensure_ascii=False)

    def judge_confirmation(self, pending, current, question, answer):
        return json.dumps({"pending_id": pending["id"], "answers_question": True, "old_value_status": "ended",
                           "new_statement_status": "stands", "outcome": "replace", "answer_evidence": answer,
                           "reason": "判断理由です。"}, ensure_ascii=False)


SECOND_PENDING_TEXT = "デプロイ先は保留票ALPHA07です。"
LATER_MEMORY_TEXT = "ログの保存先は記録票ALPHA21のバケットです。"
LATER_WORKING_TEXT = "作業票ALPHA22の範囲だけです。"
LATER_STATE_TEXT = "担当者は状態票ALPHA23です。"
EARLIER_MEMORY_TEXT = "ログの保存先は記録票ALPHA31のバケットです。"
EARLIER_WORKING_TEXT = "作業票ALPHA32の範囲だけです。"
EARLIER_STATE_TEXT = "連絡先は状態票ALPHA33です。"
THIRD_PENDING_TEXT = "デプロイ先は保留票ALPHA09です。"
OPEN_PENDING = "p005"  # build_layers の後に、確認できる保留（c002 の取り消しで戻った保留）
LAYER_SCRIPT_ALL = {
    **LAYER_SCRIPT,
    EARLIER_MEMORY_TEXT: {"memories": [{"text": "ログの保存先は記録票ALPHA31のバケット", "evidence": EARLIER_MEMORY_TEXT}]},
    EARLIER_WORKING_TEXT: {"working": [{"operation": "add", "field": "scope", "text": "作業票ALPHA32の範囲", "evidence": EARLIER_WORKING_TEXT}]},
    EARLIER_STATE_TEXT: {"structured": [leak_eval.coexist("contact_name", "状態票ALPHA33", EARLIER_STATE_TEXT)]},
    THIRD_PENDING_TEXT: {"structured": [leak_eval.replacement_without_ending("deploy_target", "保留票ALPHA09", THIRD_PENDING_TEXT)]},
    SECOND_PENDING_TEXT: {"structured": [leak_eval.replacement_without_ending("deploy_target", "保留票ALPHA07", SECOND_PENDING_TEXT)]},
    LATER_MEMORY_TEXT: {"memories": [{"text": "ログの保存先は記録票ALPHA21のバケット", "evidence": LATER_MEMORY_TEXT}]},
    LATER_WORKING_TEXT: {"working": [{"operation": "add", "field": "scope", "text": "作業票ALPHA22の範囲", "evidence": LATER_WORKING_TEXT}]},
    LATER_STATE_TEXT: {"structured": [leak_eval.coexist("owner_name", "状態票ALPHA23", LATER_STATE_TEXT)]},
}
# すべての記憶層を変える1回の対話（従来の記憶・作業記憶・長期状態・判断の登録、残っている保留の確認、その取り消し）。
# イベントの保存先なしで実行すると、「イベントを使わない版のコードの使用」に当たる
TOUCH_EVERY_LAYER = [LATER_MEMORY_TEXT, LATER_WORKING_TEXT, LATER_STATE_TEXT, utterance(9),
                     f"/confirm {OPEN_PENDING}", CONFIRM_ANSWER, "y", "/revert c003", "y"]
LAYER_KEYS = {"conversation": "history_path", "memories": "memory_path", "working_memory": "working_memory_path",
              "working_memory_history": "working_memory_history_path", "memory_state": "memory_state_path",
              "memory_history": "memory_history_path", "pending": "memory_pending_path",
              "confirmations": "memory_confirmations_path", "reverts": "memory_reverts_path", "decisions": "decision_path"}


def build_layers(folder, on_step=None):
    """すべての記憶層のファイルがある記憶ストアを作る（正常に終了している）。on_step(番号) は、対話を1回終えるたびに呼ぶ。"""
    paths = store_paths(folder)
    Path(folder).mkdir(parents=True, exist_ok=True)
    for number, inputs in enumerate((
            [MEMORY_TEXT, WORKING_TEXT, STATE_TEXT, PENDING_TEXT, utterance(1), utterance(2)],
            ["/confirm p001", CONFIRM_ANSWER, "y"], ["/revert c001", "y"], [SECOND_PENDING_TEXT, utterance(3)],
            ["/reject p003", "y"], [utterance(4)],
            # どの層にも、より前の内容（巻き戻しの対象）があるように、すべての層をもう一度変える
            [EARLIER_MEMORY_TEXT, EARLIER_WORKING_TEXT, EARLIER_STATE_TEXT, THIRD_PENDING_TEXT, utterance(5)],
            ["/confirm p002", CONFIRM_ANSWER, "y"], ["/revert c002", "y"])):
        run_turns(open_session(paths, llm=LayerLLM(LAYER_SCRIPT_ALL)), inputs)
        if on_step:
            on_step(number)
    return paths


def layer_files(folder, paths=None):
    """各記憶層のファイル（folder からの相対のパス）。{層: パス}。プロジェクトごとの作業記憶は、alpha のファイル。"""
    paths = paths or store_paths(folder)
    probe = open_session(paths, read_only=True)
    files = {}
    for layer, key in LAYER_KEYS.items():
        name = next((n for n in probe.layer_checks if n.split(":")[0] == layer), None)
        files[layer] = (Path(probe._layer_paths()[name]) if name else Path(paths[key])).relative_to(folder)
    return files


LAYER_DAMAGES = ("none", "absent", "empty", "unreadable", "corrupt", "truncated_tail", "line_removed_in_the_middle",
                 # 正常な終了の後の、読み込める形のままの変更（旧版のコードの使用・外部からの変更と区別できないもの）
                 "changed_but_readable", "replaced_but_readable", "rolled_back")


def damage_layer(path, kind, is_log, earlier=None):
    """層のファイルを1つ壊す。壊せなければ False。earlier は、その層の、より前の時点の内容（巻き戻し用）。"""
    raw = path.read_bytes()
    if kind == "none":
        return True
    if kind == "changed_but_readable":
        if is_log:  # 行として読める追記（最後の行の写しから、イベントとの対応の項目を除き、ID を変える）
            row = json.loads(raw.splitlines()[-1])
            for key in ("event_id", "event_session"):
                row.pop(key, None)
            if isinstance(row.get("id"), str):
                row["id"] += "-x"
            path.write_bytes(raw + (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
        else:
            path.write_bytes(raw.rstrip(b"\n") + b"\n\n")  # 内容は同じに読めるが、ファイルは変わっている
        return True
    if kind == "replaced_but_readable":
        for old, new in ((b"ALPHA0", b"OMEGA0"), (b"00001", b"00008"), (b"p001", b"p009")):
            if old in raw:
                path.write_bytes(raw.replace(old, new, 1))
                return True
        return False
    if kind == "rolled_back":
        if earlier is None or earlier == raw:
            return False
        path.write_bytes(earlier)
        return True
    if kind == "absent":
        path.unlink()
    elif kind == "empty":
        path.write_bytes(b"")
    elif kind == "unreadable":
        path.unlink()
        path.mkdir()  # 同じ名前のディレクトリ：読み取りは OSError になる（存在するが、読めない）
    elif kind == "corrupt":
        middle = len(raw) // 2
        path.write_bytes(raw[:middle] + b"\xff\xfe" + raw[middle + 2:])
    elif kind == "truncated_tail":
        if is_log:
            lines = raw.splitlines(keepends=True)
            if len(lines) < 2:
                return False
            path.write_bytes(b"".join(lines[:-1]))
        else:
            path.write_bytes(raw[:len(raw) * 2 // 3])
    elif kind == "line_removed_in_the_middle":
        lines = raw.splitlines(keepends=True)
        if not is_log or len(lines) < 3:
            return False
        path.write_bytes(b"".join(lines[:1] + lines[2:]))
    else:
        raise ValueError(kind)
    return True


def file_bytes(path):
    path = Path(path)
    return path.read_bytes() if path.is_file() else ("directory" if path.is_dir() else None)


def last_good_anchor(paths, layer):
    """その層の、最後の正常な基準（問題のある状態で記録されたものを除く）の (大きさ, ハッシュ)。無ければ None。"""
    anchors = ev.layer_anchors(all_events(paths))
    good = ev.good_anchors(next((v for n, v in anchors.items() if n.split(":")[0] == layer), []))
    return (good[-1]["size"], good[-1]["sha256"]) if good else None


def observe(folder, paths, layer, target, baseline=None):
    """壊した後の記憶ストアを、点検・監査・起動のそれぞれで見る（見つけたか・書き足したか・起動し直した後も同じか）。"""
    row = {}
    anchor = last_good_anchor(paths, layer)
    try:
        report = ev.verify(paths["events_dir"])
        row["verify_errors"], row["verify_notices"] = len(report["errors"]), len(report.get("notices", []))
    except ev.EventError:
        row["verify_errors"], row["verify_notices"] = 1, 0
    try:
        found = audit.audit(audit.paths_in(folder))
        row["audit_errors"] = found["summary"]["error"]
        row["audit_warnings"] = sum(1 for f in found["findings"] if f["severity"] == "warning")
    except Exception as e:  # noqa: BLE001  監査が例外で落ちることも、結果として残す（あってはならない）
        row["audit_errors"], row["audit_warnings"], row["audit_exception"] = 0, 0, f"{type(e).__name__}: {e}"[:200]
    others = {name: file_bytes(path) for name, path in paths.items() if name != "events_dir"}
    before = file_bytes(target)
    starts = []
    for _ in range(2):
        try:
            session = open_session(paths)
        except Exception as e:  # noqa: BLE001  読めない現在値は、起動時の読み込みで止まる（空として始めない）
            starts.append({"refused": type(e).__name__})
            continue
        check = next((c for name, c in session.layer_checks.items() if name.split(":")[0] == layer), {})
        flagged = [m for m in session.startup_messages if m.startswith(("[食い違い]", "[警告]", "[エラー]"))
                   or "区別できません" in m or "基準がありません" in m]
        starts.append({"status": check.get("status"), "state_blocked": bool(session.write_blocked),
                       "decision_blocked": bool(session.decision_write_blocked or session.decision_problem),
                       "flagged": len(flagged), "filled_in": sum(1 for m in session.startup_messages if "補いました" in m),
                       "problem": bool(getattr(session, "memory_source_problem", None))})
        try:
            session.begin_turn()
            session.record_command("/pending")
            session.close()
        except Exception as e:  # noqa: BLE001
            starts[-1]["close_error"] = type(e).__name__
    row["starts"] = starts
    row["target_changed_by_startup"] = file_bytes(target) != before
    row["other_files_changed_by_startup"] = sorted(
        name for name, path in paths.items() if name != "events_dir" and file_bytes(path) != others[name]
        and Path(path) != Path(target))

    def noticed(start):
        return bool(start.get("refused") or start.get("status") not in (ev.CHECK_OK, None) or start.get("state_blocked")
                    or start.get("decision_blocked") or start.get("flagged") or start.get("problem"))

    # 異常な状態が、起動・終了によって、新しい正常の基準として登録されていないか
    row["anomaly_became_baseline"] = last_good_anchor(paths, layer) != anchor
    row["layer_stopped"] = [bool(s.get("refused") or s.get("status") in ev.CHECK_PROBLEMS) for s in starts]
    row["noticed_at_startup"] = noticed(starts[0])
    row["noticed_at_second_startup"] = noticed(starts[1])
    row["noticed_anywhere"] = bool(row["noticed_at_startup"] or row["verify_errors"] or row["audit_errors"] or row["audit_warnings"])
    if baseline is not None:
        # 5b. この状態で対話を1回行い、AI への入力を記録する（問題のある層の内容が入らないか・状態が伝わるか・ほかの層は同じか）
        probe = flow_probe(paths)
        row["ai"] = flow_of(layer, probe, baseline)
        if not probe.get("refused") and probe["answers"]:
            row["ai"]["same_as_untouched"] = probe["blocks"] == baseline
    return row


def layer_check(out):
    base = out / "layers" / "base"
    if base.parent.exists():
        shutil.rmtree(base.parent)
    steps = []
    base_paths = build_layers(base, lambda _n: steps.append({f.name: f.read_bytes() for f in base.iterdir() if f.is_file()}))
    results = {"layers_without_a_file": [], "cells": {}, "relocated": {}}
    files = {}
    for layer, relative in layer_files(base, base_paths).items():
        if not (base / relative).is_file():
            results["layers_without_a_file"].append(layer)
            continue
        files[layer] = relative
    untouched = out / "layers" / "untouched"
    shutil.copytree(base, untouched)
    baseline = flow_probe(store_paths(untouched))["blocks"]
    shutil.rmtree(untouched)
    results["ai_blocks_when_untouched"] = sorted(baseline)
    for layer, relative in files.items():
        for kind in LAYER_DAMAGES:
            folder = out / "layers" / f"{layer}-{kind}"
            shutil.copytree(base, folder)
            final = (base / relative).read_bytes()
            earlier = next((step[relative.name] for step in reversed(steps)
                            if relative.name in step and step[relative.name] != final), None)
            if not damage_layer(folder / relative, kind, layer in ev.LAYER_LOGS, earlier):
                shutil.rmtree(folder)
                continue
            results["cells"][f"{layer}/{kind}"] = observe(folder, store_paths(folder), layer, folder / relative, baseline)
            shutil.rmtree(folder)
    # 照合不能：イベントのディレクトリだけを別の場所へ移す（写し先との対応を確かめられない）
    folder = out / "layers" / "relocated"
    shutil.copytree(base, folder)
    shutil.move(str(folder / "events"), str(folder / "moved" / "events"))
    paths = {**store_paths(folder), "events_dir": folder / "moved" / "events"}
    before = {name: file_bytes(path) for name, path in paths.items() if name != "events_dir"}
    session = open_session(paths)
    results["relocated"] = {
        "unbound": dict(session.unbound_mirror_events), "state_blocked": bool(session.write_blocked),
        "decision_blocked": bool(session.decision_write_blocked),
        "files_changed_by_startup": sorted(name for name, path in paths.items()
                                           if name != "events_dir" and file_bytes(path) != before[name])}
    shutil.rmtree(folder)
    return results


# --- 5b. 異常のある記憶層から、AI への入力への流入 ---

FLOW_QUESTION = "これまでの記録と、いまの方針を教えてください。"
FLOW_QUERIES = ("ALPHA",)
# 層ごとの、回答 AI への入力のブロック（その層の内容が入るところ）。確認ログ・取り消しログは、変更履歴に付く原文の行
FLOW_BLOCKS = {"memories": "retrieved memories", "working_memory": "working memory",
               "working_memory_history": "working memory history", "memory_state": "long-term memory state",
               "memory_history": "long-term memory history", "pending": "long-term memory pending",
               "decisions": "project decisions"}
FLOW_LINES = {"confirmations": ("confirmation_question", "confirmation_answer", "approval_input"),
              "reverts": ("revert_approval_input",)}
# 層の完全性を確かめられないとき、内容が変わってよい回答 AI のブロック（その層のブロックと、その層に頼って決めるもの）。
# これ以外のブロックは、正常なときと同じでなければならない（正常な記憶層の取得に、退行が無いこと）
FLOW_AFFECTS = {
    "conversation": {"long-term memory pending"},  # 保留の所属は、会話原文の発言からたどる
    "memories": {"retrieved memories"}, "working_memory": {"working memory"},
    "working_memory_history": {"working memory history"},
    "memory_state": {"long-term memory state"}, "memory_history": {"long-term memory history"},
    "pending": {"long-term memory pending"}, "confirmations": {"long-term memory history"},
    "reverts": {"long-term memory history"}, "decisions": {"project decisions"},
}
FLOW_STATUS = "retrieval status"


class FlowLLM(LayerLLM):
    """すべての AI 処理への入力を記録する偽物（入力は、実際の AI へ渡す文字列と同じ関数 llm.format_* で作る）。

    検索計画は、決まった検索語と、渡された属性のすべてを選ぶ（渡された記憶が、できるだけ回答 AI へ届くようにする）。
    """

    def __init__(self, script=None, queries=FLOW_QUERIES):
        super().__init__(script)
        self.queries = list(queries)

    def plan_search(self, user_text, previous_queries=(), working_memory=None, attribute_list=None):
        self.inputs.append(("planner", llm.format_search_request(user_text, previous_queries, working_memory, attribute_list)))
        keys = [f"{subject}.{key}" for subject, key in (attribute_list or {}).get("attributes", [])]
        queries = [] if previous_queries else self.queries
        return json.dumps({"needs_memory": True, "queries": queries, "attributes": keys,
                           "needs_long_term_memory_history": True, "memory_history_queries": queries,
                           "needs_working_memory_history": True, "history_queries": queries}, ensure_ascii=False)

    def complete(self, messages, *context, **kwargs):
        prompt = llm.format_prompt(messages, *context, **kwargs)
        names = ("memories", "working_memory", "history_events", "memory_state", "memory_history_events", "memory_pending",
                 "memory_history_scope", "retrieval_status", "decision_context")
        given = {**dict(zip(names, context)), **kwargs}
        extra = llm.has_withheld(given.get("retrieval_status"), given.get("decision_context"))
        self.inputs.append(("answer", prompt))
        self.inputs.append(("answer_system_has_withheld_note", "yes" if extra else "no"))
        return "承知しました。"

    def extract_decisions(self, user_text, context, recent_texts):
        self.inputs.append(("decision_extractor", llm.format_decision_request(user_text, context, recent_texts)))
        return LayerLLM.extract_decisions(self, user_text, context, recent_texts)

    def judge_confirmation(self, pending, current, question, answer):
        self.inputs.append(("confirmation_judge", llm.format_confirmation_request(pending, current, question, answer)))
        return LayerLLM.judge_confirmation(self, pending, current, question, answer)


def prompt_blocks(text):
    """AI への入力の、[名前] 〜 [/名前] のブロック（名前 → 内容）。"""
    return {m.group(1): m.group(2) for m in re.finditer(r"\[([a-z][a-z -]*)\]\n(.*?)\n\[/\1\]", text, re.S)}


def flow_probe(paths, inputs=(FLOW_QUESTION,), queries=FLOW_QUERIES, project="alpha"):
    """対話を1回行い、すべての AI 処理への入力を記録する。起動できなければ {"refused": 例外の名前}。"""
    probe = FlowLLM(LAYER_SCRIPT_ALL, queries)
    try:
        session = ChatSession(probe, **paths, project=project, member_id="alice")
    except Exception as e:  # noqa: BLE001  読めない現在値は、起動時の読み込みで止まる（空として始めない）
        return {"refused": type(e).__name__}
    withheld = dict(session.withheld)
    run_turns(session, list(inputs))
    answers = [text for role, text in probe.inputs if role == "answer"]
    return {"inputs": probe.inputs, "withheld": withheld, "answers": answers,
            "blocks": prompt_blocks(answers[0]) if answers else {},
            "system_note": [text for role, text in probe.inputs if role == "answer_system_has_withheld_note"]}


def flow_of(layer, probe, baseline):
    """層 layer の内容が、回答 AI への入力へ入ったか、回答 AI へ状態が伝わったか、ほかの層の入力が正常なときと同じか。"""
    if probe.get("refused"):
        return {"refused": probe["refused"]}
    if not probe["answers"]:
        # 発言を記録できず、回答 AI を呼ばなかった（読めない会話原文など）。AI への入力は、検索計画だけ
        return {"no_answer": True, "withheld": probe["withheld"].get(layer),
                "roles": sorted({role for role, _ in probe["inputs"]})}
    blocks = probe["blocks"]
    status = blocks.get(FLOW_STATUS, "")
    label = llm.WITHHELD_LAYER_LABELS[layer]
    state = probe["withheld"].get(layer)
    if layer == "decisions":
        passed = "status: withheld" not in blocks.get("project decisions", "status: withheld")
    elif layer in FLOW_BLOCKS:
        passed = any(FLOW_BLOCKS[layer] in prompt_blocks(answer) for answer in probe["answers"])
    elif layer in FLOW_LINES:
        passed = any(f"\n  {name}:" in answer for answer in probe["answers"] for name in FLOW_LINES[layer])
    else:
        passed = False  # 会話原文そのものは、AI へ渡さない（このセッションの発言だけを渡す）
    scope_line = next((line for line in status.splitlines() if line.startswith(f"{label}:")), "")
    allowed = FLOW_AFFECTS[layer] | {FLOW_STATUS}
    return {
        "withheld": state,
        "content_passed": passed,
        "told": f"- {label}: {state}" in status if state else False,
        "system_note": probe["system_note"][0] == "yes" if probe["system_note"] else False,
        "reported_as_none_stored": "none_stored" in scope_line or "no_match" in scope_line,
        "other_blocks_changed": sorted(name for name in set(blocks) | set(baseline) if name not in allowed
                                       and blocks.get(name) != baseline.get(name)),
    }

# --- 6. 復旧そのものの異常終了と再実行 ---


class Stopped(BaseException):
    """書き込みの箇所でプロセスが止まったことの代わり（except Exception では捕まらない）。"""


def healthy(paths):
    session = open_session(paths)
    result = {"blocked": bool(session.write_blocked or session.decision_write_blocked),
              "open_repairs": len(session.open_repairs), "gaps": sorted(session.mirror_gaps),
              "verify_errors": len(ev.verify(paths["events_dir"])["errors"])}
    return result


def ledger_recovery_trials(out, trials, rng):
    """台帳の書きかけを宣言する行の追記が、途中で止まった（宣言の行そのものが、書きかけになった）後の、やり直し。"""
    base = out / "recovery" / "ledger-base"
    build(base, sessions=4, turns=3)
    counts = {"trials": 0, "existing_bytes_rewritten": 0, "blocked_after_rerun": 0, "verify_errors_after_rerun": 0,
              "reported_as_clean": 0, "changed_by_third_start": 0}
    for trial in range(trials):
        folder = out / "recovery" / f"ledger-{trial}"
        shutil.copytree(base, folder)
        paths = store_paths(folder)
        ledger = session_files(folder)[0].parent / ev.LEDGER_FILE
        with open(ledger, "ab") as f:
            f.write(b'{"event": "start", "session_id": "2026')
        torn = ledger.read_bytes()
        open_session(paths)  # 宣言の行を追記する
        declared = ledger.read_bytes()
        added = declared[len(torn):]
        if len(added) < 3:
            shutil.rmtree(folder)
            continue
        ledger.write_bytes(torn + added[:rng.randrange(1, len(added) - 1)])  # 宣言の行の途中で止まった
        stopped = ledger.read_bytes()
        counts["trials"] += 1
        session = open_session(paths)
        counts["existing_bytes_rewritten"] += not ledger.read_bytes().startswith(stopped)
        counts["blocked_after_rerun"] += bool(session.write_blocked or session.decision_write_blocked)
        report = ev.verify(paths["events_dir"])
        counts["verify_errors_after_rerun"] += bool(report["errors"])
        counts["reported_as_clean"] += not (report["errors"] or report.get("notices"))  # 書きかけがあった事実が、消えた
        after = snapshot(folder)
        open_session(paths)
        counts["changed_by_third_start"] += snapshot(folder) != after
        shutil.rmtree(folder)
    shutil.rmtree(base)
    return counts


def repair_recovery_trials(out, trials, rng):
    """写しの修復を、ファイルの置き換えの前・後で止めてから、やり直す。"""
    base = out / "recovery" / "repair-base"
    build(base, sessions=6, turns=4)
    counts = {"trials": 0, "stopped": 0, "unfinished_shown_by_verify": 0, "rerun_failed": 0, "not_same_bytes": 0,
              "blocked_after_rerun": 0, "open_repairs_after_rerun": 0, "verify_errors_after_rerun": 0,
              "starts_without_result": 0, "temporary_files_left": 0, "outcomes": {}}
    real = chat.os.replace
    for trial in range(trials):
        folder = out / "recovery" / f"repair-{trial}"
        shutil.copytree(base, folder)
        paths = store_paths(folder)
        for name in ("decisions.jsonl", "conversation.jsonl"):
            rows = rows_of(folder / name)
            index = rng.randrange(1, len(rows) - 1)
            put(folder / name, rows[:index] + rows[index + 1:])
        counts["trials"] += 1
        at, after_replace = rng.randrange(1, 5), rng.random() < 0.5
        calls = {"n": 0}

        def replace(source, target, at=at, after_replace=after_replace, calls=calls):
            calls["n"] += 1
            if calls["n"] == at:
                if after_replace:
                    real(source, target)
                raise Stopped()
            return real(source, target)

        session = open_session(paths)
        plans = session.mirror_repair_plan()
        chat.os.replace = replace
        try:
            session.repair_mirrors(plans)
            session.close()
        except Stopped:
            counts["stopped"] += 1
            report = ev.verify(paths["events_dir"])
            counts["unfinished_shown_by_verify"] += any(n.get("kind") == "repair_unfinished" for n in report.get("notices", []))
        finally:
            chat.os.replace = real
        lines = []
        for _ in range(3):  # やり直し（修復するものが無くなるまで）
            try:
                plan = open_session(paths, read_only=True)
                todo = plan.mirror_repair_plan()
                if not todo and not plan.open_repairs:
                    break
                code = cli.run_repair(open_session(paths), True, lines.append, plan_id=plan.plan_id(todo))
            except ev.EventError as e:
                lines.append(f"[エラー] {e}")
                code = 1
            if code != 0:
                counts["rerun_failed"] += 1
                break
        counts["not_same_bytes"] += any((folder / name).read_bytes() != (base / name).read_bytes()
                                        for name in ("decisions.jsonl", "conversation.jsonl"))
        state = healthy(paths)
        counts["blocked_after_rerun"] += state["blocked"]
        counts["open_repairs_after_rerun"] += bool(state["open_repairs"])
        counts["verify_errors_after_rerun"] += bool(state["verify_errors"])
        events = all_events(paths)
        done = {e["body"].get("repair") for e in events if e["kind"] == ev.KIND_REPAIR_DONE}
        counts["starts_without_result"] += sum(1 for e in events if e["kind"] == ev.KIND_REPAIR_MIRROR and e["event_id"] not in done)
        for e in events:
            if e["kind"] == ev.KIND_REPAIR_DONE:
                counts["outcomes"][e["body"].get("outcome")] = counts["outcomes"].get(e["body"].get("outcome"), 0) + 1
        counts["temporary_files_left"] += len(list(folder.glob("*.repair-tmp")))
        shutil.rmtree(folder)
    shutil.rmtree(base)
    return counts


def bind_recovery_trials(out, trials):
    """写し先の対応付けを、1つ目の記録を書いた後で止めてから、やり直す。"""
    base = out / "recovery" / "bind-base"
    build(base, sessions=3, turns=3)
    counts = {"trials": 0, "stopped": 0, "rerun_failed": 0, "unbound_after_rerun": 0, "blocked_after_rerun": 0,
              "files_changed": 0, "verify_errors_after_rerun": 0}
    for trial in range(trials):
        folder = out / "recovery" / f"bind-{trial}"
        shutil.copytree(base, folder)
        shutil.move(str(folder / "events"), str(folder / "moved" / "events"))
        paths = {**store_paths(folder), "events_dir": folder / "moved" / "events"}
        before = {name: file_bytes(path) for name, path in paths.items() if name != "events_dir"}
        counts["trials"] += 1
        session = open_session(paths)
        plans = session.mirror_bind_plan()
        real = session.event_log.append
        written = {"n": 0}

        def append(kind, *args, real=real, written=written, **kwargs):
            if kind == ev.KIND_MIRROR_BIND:
                written["n"] += 1
                if written["n"] == 2:
                    raise Stopped()
            return real(kind, *args, **kwargs)

        session.event_log.append = append
        try:
            session.bind_mirrors(plans)
        except Stopped:
            counts["stopped"] += 1
        plan = open_session(paths, read_only=True)
        todo = plan.mirror_bind_plan()
        if todo and cli.run_bind(open_session(paths), True, lambda line: None, plan_id=plan.plan_id(todo)) != 0:
            counts["rerun_failed"] += 1
        after = open_session(paths)
        counts["unbound_after_rerun"] += bool(after.unbound_mirror_events)
        counts["blocked_after_rerun"] += bool(after.write_blocked or after.decision_write_blocked)
        counts["files_changed"] += any(file_bytes(path) != before[name] for name, path in paths.items() if name != "events_dir")
        counts["verify_errors_after_rerun"] += bool(ev.verify(paths["events_dir"])["errors"])
        shutil.rmtree(folder)
    shutil.rmtree(base)
    return counts


def recovery_check(out, trials, seed=24):
    rng = random.Random(seed)
    if (out / "recovery").exists():
        shutil.rmtree(out / "recovery")
    return {"ledger_declaration_stopped_halfway": ledger_recovery_trials(out, trials, rng),
            "mirror_repair_stopped": repair_recovery_trials(out, trials, rng),
            "mirror_bind_stopped": bind_recovery_trials(out, max(1, trials // 4))}


def run(out, trials, scales):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results = {"platform": sys.platform, "python": sys.version.split()[0], "trials": trials}
    results["identifiers"] = identifier_check(out)
    results["detection"] = detection_check(out, trials)
    results["layers"] = layer_check(out)
    results["recovery"] = recovery_check(out, trials)
    results["crash"] = crash_check(out, trials)
    results["scale"] = scale_check(out, scales)
    (out / "events_eval.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(summarize(results))
    return results


def summarize(results):
    lines = [f"== 識別子: {results['identifiers']}"]
    lines.append("== 破損の検出（見つけた回数 / 試行）")
    for kind, c in results["detection"].items():
        extra = f"・起動しない {c['startup_refused']}" if c.get("startup_refused") else ""
        if c.get("blocked_trials"):
            extra += f"・承知の記録の後も停止 {c['still_blocked_after_ack']}/{c['blocked_trials']}（承知の記録 {c['acknowledged']} 件）"
        if c.get("repair_done"):
            extra += f"・修復 {c['repair_done']}（元と同じ内容 {c['repair_same_bytes']}・修復後に停止なし {c['repair_clear']}）"
        lines.append(f"  {kind}: verify {c['verify']}/{c['trials']}（確かめられない点 {c.get('verify_notice', 0)}）・起動時の「区別できません」 {c.get('startup_cannot_tell', 0)}・起動時 {c['startup_any_message']}/{c['trials']}{extra}"
                     f"（長期状態の停止 {c['startup_block']}・判断の停止 {c['startup_decision_block']}・補った {c['repaired_by_startup']}）"
                     f"・監査 不整合 {c['audit_error']} 要確認 {c['audit_warning']}・どれか {c['any']}/{c['trials']}")
    lines.append("== 異常終了（あってはならないことの数。すべて 0 が期待）")
    for point, c in results["crash"].items():
        bad = {k: v for k, v in c["bad"].items() if v}
        lines.append(f"  {point}: 試行 {c['trials']}（計画どおり終了 {c['killed_as_planned']}）・問題のあった試行 {c['trials_with_any_bad']} {bad or ''}"
                     f"・閉じたセッション {c['recovered_messages']}・写しへ補った {c['rolled_forward_messages']}"
                     f"・始めた発言 {c['started']} のうち記録 {c['recorded_of_started']}")
    layers = results.get("layers")
    if layers:
        cells = layers["cells"]
        damaged = {k: v for k, v in cells.items() if not k.endswith("/none")}
        lines.append(f"== 記憶層の横断（層 × 状態 {len(damaged)} 通り。ファイルの無い層: {layers['layers_without_a_file'] or 'なし'}）")
        lines.append(f"  どこにも現れない: {sorted(k for k, v in damaged.items() if not v['noticed_anywhere'])}")
        lines.append(f"  起動時に現れない（点検・監査だけ）: {sorted(k for k, v in damaged.items() if not v['noticed_at_startup'])}")
        lines.append(f"  起動し直すと現れなくなる: {sorted(k for k, v in damaged.items() if v['noticed_at_startup'] and not v['noticed_at_second_startup'])}")
        lines.append(f"  起動が、壊れたファイルを変えた: {sorted(k for k, v in damaged.items() if v['target_changed_by_startup'])}")
        lines.append(f"  監査が例外で落ちた: {sorted(k for k, v in cells.items() if v.get('audit_exception'))}")
        lines.append(f"  異常な状態が、新しい正常の基準として登録された: {sorted(k for k, v in damaged.items() if v.get('anomaly_became_baseline'))}")
        lines.append(f"  その層が止まらなかった（1回目・2回目の起動のどちらか）: {sorted(k for k, v in damaged.items() if not all(v.get('layer_stopped', [False])))}")
        lines.append(f"  壊していないのに現れる（誤検出）: {sorted(k for k, v in cells.items() if k.endswith('/none') and v['noticed_anywhere'])}")
        for key, row in cells.items():
            first = row["starts"][0]
            lines.append(f"  {key}: 起動 {first.get('refused') or first.get('status')}"
                         f"・長期状態の停止 {int(bool(first.get('state_blocked')))}・判断の停止 {int(bool(first.get('decision_blocked')))}"
                         f"・点検 {row['verify_errors']}・監査 不整合 {row['audit_errors']} 要確認 {row['audit_warnings']}")
        lines.append(f"  照合不能（保存先の構成の変更）: {layers['relocated']}")
        ai = {k: v["ai"] for k, v in cells.items() if v.get("ai")}
        if ai:
            started = {k: v for k, v in ai.items() if not v.get("refused") and not v.get("no_answer") and not k.endswith("/none")}
            unanswered = {k: v["roles"] for k, v in ai.items() if v.get("no_answer")}
            lines.append(f"== 異常のある記憶層から、AI への入力への流入（起動できた {len(started)} 通り。起動しない "
                         f"{sum(1 for k, v in ai.items() if v.get('refused'))} 通り。正常なときに回答 AI へ渡るブロック: "
                         f"{', '.join(layers.get('ai_blocks_when_untouched', []))}）")
            lines.append(f"  問題のある層を、渡さない層にしなかった: {sorted(k for k, v in started.items() if not v['withheld'])}")
            lines.append(f"  問題のある層の内容が、回答 AI への入力に入った: {sorted(k for k, v in started.items() if v['content_passed'])}")
            lines.append(f"  渡さなかった層と状態を、回答 AI へ伝えなかった: {sorted(k for k, v in started.items() if v['withheld'] and not (v['told'] and v['system_note']))}")
            lines.append(f"  「記録が無い」「見つからない」と伝えた: {sorted(k for k, v in started.items() if v['reported_as_none_stored'])}")
            lines.append(f"  正常な層の、回答 AI への入力が変わった: { {k: v['other_blocks_changed'] for k, v in started.items() if v['other_blocks_changed']} }")
            lines.append(f"  壊していないのに、渡さなかった・入力が変わった: {sorted(k for k, v in ai.items() if k.endswith('/none') and (v.get('withheld') or not v.get('same_as_untouched')))}")
            states = {}
            for v in started.values():
                states[v["withheld"]] = states.get(v["withheld"], 0) + 1
            lines.append(f"  回答 AI へ伝えた状態の内訳: {states}")
            lines.append(f"  発言を記録できず、回答 AI を呼ばなかった（呼んだ AI 処理）: {unanswered}")
    if results.get("recovery"):
        lines.append("== 復旧そのものの異常終了と再実行（あってはならないことの数。trials・stopped・outcomes・unfinished_shown_by_verify 以外は 0 が期待）")
        for name, counts in results["recovery"].items():
            lines.append(f"  {name}: {counts}")
    lines.append("== 規模")
    for scale, row in results["scale"].items():
        w, n = row["with_events"], row["without_events"]
        lines.append(f"  {scale}: 起動 {w['startup_ms_median']}ms（なし {n['startup_ms_median']}ms）・1ターン {w['turn_ms_median']}ms"
                     f"（なし {n['turn_ms_median']}ms）・イベント {w['events_bytes']} バイト（会話原文 {w['conversation_bytes']}）"
                     f"・ファイル {w['event_files']}・verify {row.get('verify_ms')}ms")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m benchmarks.events_eval")
    commands = parser.add_subparsers(dest="command")
    c = commands.add_parser("child")
    c.add_argument("paths")
    c.add_argument("point")
    c.add_argument("at", type=int)
    c.add_argument("progress")
    parser.add_argument("--out")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--scales", type=int, nargs="+", default=[20, 200, 1000, 5000])
    args = parser.parse_args(argv)
    if args.command == "child":
        child(args.paths, args.point, args.at, args.progress)
        return 0
    if not args.out:
        parser.error("--out を指定してください")
    run(args.out, args.trials, args.scales)
    return 0


if __name__ == "__main__":
    sys.exit(main())
