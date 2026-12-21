"""MVP22 第3回独立レビュー（2026-12-20）の指摘の再現と、修正の回帰試験。後続の MVP でも使う試験資産。

レビューの再現試験（D:\\work\\ai-context-memory-eval\\mvp22\\review3\\ の t1・t1b・t2・t3・t4・t5・t11・t11b）を基にした。
方針（docs/mvp-22.md の 5.6〜5.9・12.12）：

1. イベントの追記の途中の中断（KeyboardInterrupt・実際の SIGINT）：書き込みの結果が分からない状態で、同じ番号・同じ ID を
   再利用しない。そのセッションでは、段階の記録・終了の記録を含めて、以後イベントを書かない。原始記録は変えず、次の起動の復旧に委ねる
2. 修復：修復後のファイル全体を、起動時と同じ通常の照合にかける。欠落を補っても、記録の無い追記が残るなら、停止と除外を続け、
   修復後の内容を正常の基準にしない。修復計画の表示と、実行後の状態が一致する
3. 完全性の照合は、記憶ストア全体の最後のセッションではなく、層と基準の関係で決める（別のプロジェクト・プロジェクト未指定の
   セッションは、このプロジェクトの作業記憶を書かない。異常終了していないのに、異常終了の後として扱わない）
4. 最後に確かめた基準と同じ内容に戻せば（変更・削除・空・末尾の欠落のどれからでも）、その層の停止を解除する。
   ほかの不整合が残っていれば、その不整合による停止は残す
5. イベントの ID を持つ4層（会話原文・確認ログ・取り消しログ・判断の記憶）で、基準より後ろに ID の無い行があれば、セッションの
   終わり方によらず、記録の無い追記として扱う（確定の停止・AI への入力からの除外・基準への登録の禁止・点検と監査での表示）
6. context_cli は、一次記憶・完全性の基準との照合をしていないことを、出力に明記する（complete は取得の範囲で、内容の整合性ではない）
"""

import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import test_layer_integrity as L
from ai_context_memory import audit, chat, cli, context_cli, delivery
from ai_context_memory import events as ev
from benchmarks import events_eval as E

base = L.base
store = L.store

REPO = Path(__file__).resolve().parents[1]
LOG_LAYERS = list(ev.LAYER_LOGS)
VALUE_LAYERS = list(ev.LAYER_VALUES)


def open_session(folder, project="alpha", read_only=False, llm=None):
    return E.open_session(E.store_paths(folder), project=project, read_only=read_only,
                          llm=llm or E.LayerLLM(E.LAYER_SCRIPT_ALL))


def run(session, inputs):
    return L.run(session, inputs)


def touch(folder, project="alpha"):
    """起動して、コマンドを1つ記録して、正常に終了する。"""
    run(open_session(folder, project=project), ["/pending"])


def crash(folder, project="alpha"):
    """起動して、コマンドを1つ記録して、終了の記録を書かずに終わる（異常終了）。"""
    session = open_session(folder, project=project)
    session.begin_turn()
    session.record_command("/pending")
    return session


def problems(session):
    return {name.split(":")[0] for name in session.layer_problems}


def status(session, name):
    """層の照合の結果（name は、層の種類か、working_memory:alpha のような完全な名前）。"""
    if name in session.layer_checks:
        return session.layer_checks[name]["status"]
    return L.status_of(session, name)


def anchor_of(folder, name):
    """層の名前（完全な名前）の、最後の正常な基準の (大きさ, ハッシュ)。"""
    anchors = ev.layer_anchors(E.all_events(E.store_paths(folder)))
    good = ev.good_anchors(anchors.get(name))
    return (good[-1]["size"], good[-1]["sha256"]) if good else None


def full_name(session, layer):
    return next(n for n in session.layer_checks if n.split(":")[0] == layer)


def audit_errors(folder):
    report = audit.audit(audit.paths_in(folder))
    return {f["target"] for f in report["findings"] if f["check"] == "layer_integrity" and f["severity"] == audit.SEVERITY_ERROR}


def idless_row(path, text=None):
    """追記だけの層の、最後の行の写しから、イベントとの対応の項目を除いた行（読み込める形）。text があれば、文字列の値に入れる。"""
    row = json.loads(path.read_bytes().splitlines()[-1])
    for key in ("event_id", "event_session"):
        row.pop(key, None)
    if isinstance(row.get("id"), str):
        row["id"] += "-x"
    if text and isinstance(row.get("text"), str):
        row["text"] = text
    return (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")


FAKE = "外部から追記した方針ZZIDLESS"


def fake_decision_row(path, statement=FAKE):
    """判断の記憶に、イベントの ID の無い、新しい判断（d099）の行を作る（読み込める形のまま）。"""
    lines = path.read_bytes().splitlines()
    event = next(json.loads(line)["events"][0] for line in lines if json.loads(line)["events"][0]["event"] == "add")
    event = {k: v for k, v in event.items() if k not in ("gid", "target_version", "target_gid")}
    event.update(decision_id="d099", statement=statement, evidence=statement, change_id="dc099")
    row = {k: v for k, v in json.loads(lines[-1]).items() if k not in ("event_id", "event_session")}
    row["events"] = [event]
    return (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")


def append_idless(folder, base, layer):
    path = folder / base["files"][layer]
    path.write_bytes(path.read_bytes() + (fake_decision_row(path) if layer == "decisions" else idless_row(path)))
    return path


def drop_line(path, index):
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(lines[:index] + lines[index + 1:]))
    return lines[index]


def session_files(folder):
    events = E.store_paths(folder)["events_dir"]
    return sorted(p for p in events.rglob("*.jsonl") if p.name != ev.LEDGER_FILE)


# --- 1. イベントの追記の途中の中断（重大1） ---


def count_events(folder, inputs):
    """中断しない対照：同じ入力で、セッションが書くイベントの数。"""
    session = open_session(folder)
    run(session, inputs)
    return len(ev.read_session(session.event_log.path).events)


INTERRUPT_INPUTS = [E.utterance(71), E.utterance(72), "/pending"]


@pytest.fixture(scope="module")
def event_count(base, tmp_path_factory):
    folder = tmp_path_factory.mktemp("count") / "store"
    shutil.copytree(base["folder"], folder)
    return count_events(folder, INTERRUPT_INPUTS)


def interrupt_at(folder, at, inputs=INTERRUPT_INPUTS):
    """at 番目のイベントを、ディスクへ書いた直後（書き手の番号を進める前）に、KeyboardInterrupt にする。

    発言・回答・段階（同期しない書き込み）・判断・コマンド・終了の、どのイベントでも同じ位置で止める。
    """
    session = open_session(folder)
    original = ev.SessionLog._write
    count = [0]

    def write(self, event, sync=True):
        count[0] += 1
        if count[0] == at:
            ev._append(self.path, json.dumps(event, ensure_ascii=False) + "\n")  # ディスクへは書けた
            raise KeyboardInterrupt  # その直後（番号を進める前）に、Ctrl+C が届いた
        return original(self, event, sync)

    ev.SessionLog._write = write
    outputs = []
    try:
        outputs = run(session, inputs)
        escaped = False
    except KeyboardInterrupt:
        escaped = True  # 終了の記録の途中で中断された（対話の CLI の外へ出る。プロセスは終わる）
    finally:
        ev.SessionLog._write = original
    return session, outputs, escaped


def test_the_interrupt_cases_cover_every_event_of_a_session(event_count):
    # 開始・発言・回答・段階・判断・コマンド・終了（すべてが、下の試験の対象に入る。増えたら、下の範囲を広げる）
    assert 10 <= event_count <= 24


@pytest.mark.parametrize("at", range(1, 25))
def test_an_interrupted_event_write_never_reuses_its_number(store, event_count, at):
    if at > event_count:
        pytest.skip("このセッションのイベントの数より後ろ")
    session, outputs, escaped = interrupt_at(store, at)
    path = session.event_log.path
    read = ev.read_session(path)
    ids = [e["event_id"] for e in read.events]
    # 同じ番号・同じ ID のイベントが無い。中断したイベントの後ろには、段階・終了を含めて、何も書いていない
    assert len(ids) == len(set(ids)) and not read.problems, read.problems
    assert [e["seq"] for e in read.events] == list(range(1, at + 1))
    assert session.event_log.interrupted
    if not escaped:
        assert sum("発言の記録・回答・記憶の確定を行えません" in line for line in outputs) == 1, outputs  # 1回だけ伝える
        assert any("終了の記録を書きませんでした" in line for line in outputs)
    before = path.read_bytes()
    # 次の起動：原始記録は変えず（末尾に終了の印を足すだけ）、不整合として止めない
    after = open_session(store)
    assert path.read_bytes().startswith(before)
    assert not after.event_problems, after.event_problems
    code = ev.main(["--dir", str(E.store_paths(store)["events_dir"]), "verify"], out=io.StringIO())
    assert code in (0, 2)
    after.close()


def test_after_an_interrupt_nothing_is_recorded_and_the_session_says_so(store):
    session, outputs, _ = interrupt_at(store, 2, [E.utterance(71), E.utterance(72), "/pending", E.utterance(73)])
    # 中断の後の発言は、記録できないので、回答を求めない（記憶の確定もしない）
    assert any("発言を記録できないため、回答を求めませんでした" in line for line in outputs), outputs
    assert sum("承知しました" in line for line in outputs) == 0
    assert len(ev.read_session(session.event_log.path).events) == 2


SIGINT_SCRIPT = r'''
import json, os, shutil, signal, sys, tempfile
from pathlib import Path
repo, work = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(repo / "src"), str(repo)]
for key in [k for k in os.environ if k.startswith("ACM_")]:
    del os.environ[key]
from ai_context_memory import cli, events as ev
from benchmarks import events_eval as E

base = work / "base"
E.build_layers(base)
results = []
for at in range(1, int(sys.argv[3]) + 1):
    folder = work / f"s{at}"
    shutil.copytree(base, folder)
    paths = E.store_paths(folder)
    session = E.open_session(paths, llm=E.LayerLLM(E.LAYER_SCRIPT_ALL))
    real_fsync, real_append = os.fsync, ev._append
    state = {"n": 0, "inside": False, "sent": False}

    def append(path, text):
        state["inside"] = Path(path).name != ev.LEDGER_FILE
        try:
            return real_append(path, text)
        finally:
            state["inside"] = False

    def fsync(fd):
        real_fsync(fd)
        if state["inside"]:
            state["n"] += 1
            if state["n"] == at and not state["sent"]:
                state["sent"] = True
                signal.raise_signal(signal.SIGINT)  # 本物の SIGINT（Ctrl+C と同じ信号）

    ev._append, os.fsync = append, fsync
    queue = [E.utterance(81), E.utterance(82), "/pending"]
    def read(_prompt):
        if not queue:
            raise EOFError
        return queue.pop(0)
    escaped = False
    try:
        cli.run(session, read, lambda line: None)
    except KeyboardInterrupt:
        escaped = True
    finally:
        ev._append, os.fsync = real_append, real_fsync
    read_back = ev.read_session(session.event_log.path)
    ids = [e["event_id"] for e in read_back.events]
    after = E.open_session(paths, llm=E.LayerLLM(E.LAYER_SCRIPT_ALL))
    import io
    code = ev.main(["--dir", str(paths["events_dir"]), "verify"], out=io.StringIO())
    results.append({"at": at, "sent": state["sent"], "escaped": escaped, "duplicates": len(ids) - len(set(ids)),
                    "problems": len(read_back.problems), "interrupted": session.event_log.interrupted,
                    "next_event_problems": len(after.event_problems), "verify": code})
print(json.dumps(results))
'''


def test_a_real_sigint_during_an_event_write_never_reuses_its_number(tmp_path):
    """実際の SIGINT（Ctrl+C と同じ信号）を、イベントのファイルへの同期の最中に、自分のプロセスへ送る（別のプロセスで行う）。"""
    script = tmp_path / "sigint_probe.py"
    script.write_text(SIGINT_SCRIPT, encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    done = subprocess.run([sys.executable, "-X", "utf8", str(script), str(REPO), str(work), "8"],
                          capture_output=True, text=True, encoding="utf-8", timeout=600, cwd=str(tmp_path),
                          env={k: v for k, v in __import__("os").environ.items() if not k.startswith("ACM_")})
    assert done.returncode == 0, done.stderr[-3000:]
    results = json.loads(done.stdout.strip().splitlines()[-1])
    sent = [r for r in results if r["sent"]]
    assert len(sent) == 8, results
    for r in sent:
        assert r["duplicates"] == 0 and r["problems"] == 0, r
        assert r["next_event_problems"] == 0 and r["verify"] in (0, 2), r
    assert sum(r["interrupted"] for r in sent) >= 7  # 信号が、イベントの書き込みの途中で届いた回


# --- 2. 修復と、複数の異常の組み合わせ（重大2） ---


def repair(folder, apply_plan=True):
    """repair-mirrors の計画の表示（読み取り専用）と、実行（--apply --plan）。(計画の出力, 計画, 実行の終了コード, 実行の出力)。"""
    shown = []
    viewer = open_session(folder, read_only=True)
    code = cli.run_repair(viewer, False, output=shown.append)
    plans = viewer.mirror_repair_plan() if code == 0 else []
    plan_id = next((line.split("計画の指紋:")[1].strip() for line in shown if line.startswith("計画の指紋:")), None)
    if not apply_plan or plan_id is None:
        return shown, plans, None, []
    done = []
    worker = open_session(folder)
    result = cli.run_repair(worker, True, output=done.append, plan_id=plan_id)
    return shown, plans, result, done


@pytest.mark.parametrize("layer", ["decisions", "conversation", "confirmations"])
@pytest.mark.parametrize("ending", ["clean", "crash"])
def test_a_repair_does_not_turn_an_unrecorded_addition_into_a_verified_layer(store, base, layer, ending):
    """途中の行の欠落（修復できる）＋ 末尾への記録の無い追記：修復の後も、停止と除外を続け、正常の基準にしない。"""
    if ending == "crash":
        crash(store)
    path = store / base["files"][layer]
    lines = path.read_bytes().splitlines(keepends=True)
    assert len(lines) >= 3, (layer, len(lines))
    drop_line(path, len(lines) - 2)  # 最後から2番目の行（イベントのある行）を欠く
    append_idless(store, base, layer)
    anchor = anchor_of(store, layer)
    shown, plans, code, done = repair(store)
    [plan] = [p for p in plans if p["name"] == layer]
    # 計画の表示：修復後も問題が残ること
    assert plan["after_problem"] == ev.CHECK_UNRECORDED and not plan["verified"], plan
    assert any("修復後も、この層は検証済みの記憶になりません" in line for line in shown), shown
    # 実行：欠けていた行は補う。ただし、修復後も止まったまま（終了コード 1・説明）
    assert code == 1, done
    assert any("修復の後も検証済みの記憶ではありません" in line for line in done), done
    assert lines[-2] in path.read_bytes()
    # 実行後の状態は、計画の表示と同じ
    after = open_session(store)
    assert status(after, layer) == plan["after_problem"], after.startup_messages
    assert L.EXPECTED_BLOCKS[layer] <= L.blocked(after) and layer in after.withheld
    if layer == "decisions":
        assert FAKE not in json.dumps(after.decision_context(), ensure_ascii=False)
    assert anchor_of(store, layer) == anchor  # 修復後の内容は、正常の基準にならない
    after.close()
    again = open_session(store)
    assert status(again, layer) == ev.CHECK_UNRECORDED and anchor_of(store, layer) == anchor
    assert layer in audit_errors(store)
    # 記録の無い行を取り除く（正常に終了した時点の内容に戻る）と、解除される
    path.write_bytes(b"".join(lines))
    restored = open_session(store)
    assert layer not in problems(restored) and not (L.EXPECTED_BLOCKS[layer] & L.blocked(restored)), restored.startup_messages


def test_a_repair_that_restores_the_verified_content_lifts_the_stop(store, base):
    """対照：途中の行の欠落だけなら、修復で解除され、修復後の内容が基準になる（計画の表示も、そのとおり）。"""
    path = store / base["files"]["decisions"]
    original = path.read_bytes()
    drop_line(path, 2)
    shown, plans, code, done = repair(store)
    [plan] = plans
    assert plan["verified"] and not plan["after_problem"]
    assert any("記録した時点の内容と一致します" in line for line in shown)
    assert code == 0 and path.read_bytes() == original
    after = open_session(store)
    assert "decisions" not in problems(after) and not after.decision_write_blocked
    assert anchor_of(store, "decisions")[0] == len(ev.layer_bytes(original))


def test_a_repair_of_one_layer_leaves_the_other_problems_in_place(store, base):
    """複数の異常：判断の記憶の途中の欠落（修復できる）＋ 長期状態の現在値の変更（修復では直らない）。"""
    path = store / base["files"]["decisions"]
    drop_line(path, 2)
    assert L.apply(store, base, "memory_state", "replaced")
    first = open_session(store, read_only=True)
    assert {"decisions", "memory_state"} <= problems(first)
    shown, plans, code, done = repair(store)
    assert [p["name"] for p in plans] == ["decisions"] and not plans[0]["after_problem"]
    after = open_session(store)
    assert "decisions" not in problems(after) and not after.decision_write_blocked
    assert "memory_state" in problems(after) and after.write_blocked and "memory_state" in after.withheld


def test_a_repair_with_an_unrecorded_addition_and_a_second_damaged_layer(store, base):
    """複数の異常：判断の記憶（欠落＋記録の無い追記）と、会話原文（記録の無い追記）。どちらも止まったまま。"""
    path = store / base["files"]["decisions"]
    drop_line(path, 2)
    append_idless(store, base, "decisions")
    append_idless(store, base, "conversation")
    shown, plans, code, done = repair(store)
    [plan] = [p for p in plans if p["name"] == "decisions"]
    assert plan["after_problem"] == ev.CHECK_UNRECORDED and code == 1
    after = open_session(store)
    assert {"decisions", "conversation"} <= problems(after)
    assert {"state", "decisions"} <= L.blocked(after)


# --- 3. プロジェクトをまたぐ完全性の照合（重要1） ---

CANARY = "作業票OMEGA99の範囲"


def tamper_alpha_working_memory(folder, base):
    current = folder / base["files"]["working_memory"]
    raw = current.read_bytes()
    assert "作業票ALPHA".encode() in raw
    current.write_bytes(re.sub("作業票ALPHA\\d\\dの範囲".encode(), CANARY.encode(), raw, count=1))
    history = folder / base["files"]["working_memory_history"]
    history.write_bytes(history.read_bytes() + idless_row(history, CANARY))


@pytest.mark.parametrize("between", ["none", "beta", "unspecified", "beta_crashed", "unspecified_crashed"])
def test_another_projects_session_does_not_make_alpha_unverifiable(store, base, between):
    """alpha の正常な終了 → 別のプロジェクト・プロジェクト未指定のセッション（正常終了・異常終了）→ alpha の作業記憶を外から変更。

    別のプロジェクト・未指定のセッションは、alpha の作業記憶を書かない。間にあっても、alpha の作業記憶の変更は、正常な終了の後の
    記録の無い変更として、止めて、AI への入力に使わず、基準にしない。
    """
    project = {"beta": "beta", "unspecified": None, "beta_crashed": "beta", "unspecified_crashed": None}.get(between)
    if between.endswith("crashed"):
        crash(store, project=project)
    elif between != "none":
        touch(store, project=project)
    tamper_alpha_working_memory(store, base)
    anchors = {name: anchor_of(store, name) for name in ("working_memory:alpha", "working_memory_history:alpha")}
    session = open_session(store, read_only=True)
    assert status(session, "working_memory:alpha") == ev.CHECK_UNRECORDED, session.startup_messages
    assert status(session, "working_memory_history:alpha") == ev.CHECK_UNRECORDED
    assert session.working_memory_write_blocked and "working_memory" in session.withheld
    # AI への入力に使わない
    result = E.flow_probe(E.store_paths(store), [E.FLOW_QUESTION, E.LATER_WORKING_TEXT], ("ALPHA", "OMEGA"))
    assert not any(CANARY in text for _, text in result["inputs"]), "回答 AI へ渡った"
    # 正常の基準にしない（その後の起動でも、止まったまま）
    assert {name: anchor_of(store, name) for name in anchors} == anchors
    again = open_session(store)
    assert status(again, "working_memory:alpha") == ev.CHECK_UNRECORDED and again.working_memory_write_blocked
    assert "working_memory:alpha" in audit_errors(store)


@pytest.mark.parametrize("project", ["beta", None])
def test_a_clean_session_of_another_project_is_not_treated_as_a_crash(store, base, project):
    """異常終了していないのに、異常終了の後として扱わない（「照合する基準がありません」を表示しない・基準を作り直さない）。"""
    touch(store, project=project)
    session = open_session(store, read_only=True)
    assert not session.layer_notes and not session.layer_problems, session.startup_messages
    assert not any("内容を照合する基準がありません" in m for m in session.startup_messages)
    assert {n: c["status"] for n, c in session.layer_checks.items()} == dict.fromkeys(session.layer_checks, ev.CHECK_OK)
    # 共通の層は、そのセッションの終了の記録が基準になる（その後の変更は、記録の無い変更として止める）
    assert L.apply(store, base, "memory_state", "replaced")
    changed = open_session(store, read_only=True)
    assert status(changed, "memory_state") == ev.CHECK_UNRECORDED and changed.write_blocked


def sessions_in_one_second(monkeypatch, folder, ids):
    """同じ秒に始まった、いくつかの正常なセッション（セッション ID を ids の順に使う）。"""
    supply = iter(ids)
    monkeypatch.setattr(chat.sources, "new_session_id", lambda now=None: next(supply))
    for _ in ids:
        touch(folder)
    monkeypatch.undo()


def test_without_the_ledger_sessions_of_one_second_keep_their_order(store, base, monkeypatch):
    """台帳（sessions.jsonl）が無いとき、同じ秒に始まったセッションを、ID の順（秒の後ろのランダムな値の順）で並べない。

    ID の順で並べると、基準を記録した最後のセッションより前のセッションが後ろに来て、「基準の後に、その層を書きえたセッションが
    ある」と誤って判定され、照合が緩む（照合する基準が無い状態になり、外からの変更が AI へ渡り、基準になる）。
    events_eval の delete_ledger_file で見つけた（3回目のレビューの重要1の修正による退行）。
    """
    later, earlier = "29991231T235959-000000000000", "29991231T235959-ffffffffffff"
    sessions_in_one_second(monkeypatch, store, [earlier, later])
    assert sorted([earlier, later]) == [later, earlier]  # ID の順は、実際の順と逆
    for ledger in E.store_paths(store)["events_dir"].rglob(ev.LEDGER_FILE):
        ledger.unlink()
    order = [w["session_id"] for w in open_session(store, read_only=True)._writers]
    assert order.index(earlier) < order.index(later)
    assert L.apply(store, base, "memory_state", "replaced")
    session = open_session(store, read_only=True)
    assert status(session, "memory_state") == ev.CHECK_UNRECORDED, session.startup_messages
    assert session.write_blocked
    assert not any("内容を照合する基準がありません" in m for m in session.startup_messages)
    assert "memory_state" in audit_errors(store)


def test_a_crash_of_alpha_itself_is_still_after_a_crash(store, base):
    """対照（MVP22 の範囲外の限界）：alpha 自身が異常終了した後の、alpha の作業記憶の変更は、区別できない（基準が無い）。"""
    crash(store, project="alpha")
    current = store / base["files"]["working_memory"]
    current.write_bytes(current.read_bytes().replace("作業票ALPHA".encode(), "作業票OMEGA".encode(), 1))
    session = open_session(store, read_only=True)
    assert status(session, "working_memory:alpha") == ev.CHECK_UNVERIFIED
    assert any("内容を照合する基準がありません" in m for m in session.startup_messages)


# --- 4. 正常な内容への復元と、停止の解除（重要2） ---


def damage(path, operation, is_log):
    raw = path.read_bytes()
    if operation == "changed":
        E.damage_layer(path, "changed_but_readable", is_log)
    elif operation == "deleted":
        path.unlink()
    elif operation == "emptied":
        path.write_bytes(b"")
    elif operation == "truncated_tail":
        lines = raw.splitlines(keepends=True)
        path.write_bytes(b"".join(lines[:-1]))
    return raw


RESTORE_CASES = [(layer, op) for layer in LOG_LAYERS for op in ("changed", "deleted", "emptied", "truncated_tail")] + [
    (layer, op) for layer in VALUE_LAYERS for op in ("changed", "deleted", "emptied")]


@pytest.mark.parametrize("ending", ["clean", "crash"])
@pytest.mark.parametrize("layer,operation", RESTORE_CASES)
def test_restoring_the_last_verified_content_lifts_the_stop(store, base, layer, operation, ending):
    path = store / base["files"][layer]
    original = damage(path, operation, layer in ev.LAYER_LOGS)
    try:
        found = open_session(store)
    except Exception:  # noqa: BLE001  読み込めない形（起動しない。従来どおり）
        path.write_bytes(original)
        assert layer not in problems(open_session(store, read_only=True))
        return
    assert layer in problems(found), (layer, operation, found.startup_messages)
    if ending == "clean":
        run(found, ["/pending"])  # 問題のある状態（held）を、終了の記録に残す
    else:
        found.begin_turn()
        found.record_command("/pending")  # 開始の記録（held）だけを残して、異常終了
    still = open_session(store, read_only=True)
    assert layer in problems(still)  # 起動し直しても、問題のある状態は正常にならない
    path.write_bytes(original)  # 最後に確かめた基準の内容へ戻す（バックアップからの復元）
    restored = open_session(store)
    assert layer not in problems(restored), (layer, operation, ending, restored.startup_messages)
    assert not (L.EXPECTED_BLOCKS[layer] & L.blocked(restored)), restored.startup_messages
    assert layer not in restored.withheld


def test_restoring_one_layer_keeps_the_stop_of_another(store, base):
    """ほかの不整合が残っていれば、その不整合による停止は解除しない。"""
    decisions = store / base["files"]["decisions"]
    original = damage(decisions, "deleted", True)
    assert L.apply(store, base, "memory_state", "replaced")
    run(open_session(store), ["/pending"])
    decisions.write_bytes(original)
    session = open_session(store)
    assert "decisions" not in problems(session) and not session.decision_write_blocked
    assert "memory_state" in problems(session) and session.write_blocked and "memory_state" in session.withheld


def test_restoring_a_layer_does_not_lift_a_stop_from_an_event_inconsistency(store, base):
    decisions = store / base["files"]["decisions"]
    original = damage(decisions, "truncated_tail", True)
    run(open_session(store), ["/pending"])
    target = session_files(store)[0]
    lines = target.read_bytes().splitlines(keepends=True)
    middle = lines[len(lines) // 2]
    lines[len(lines) // 2] = middle[:40] + b"\x00\x00" + middle[42:]  # イベントの行の中ほどを壊す（一次記憶の不整合）
    target.write_bytes(b"".join(lines))
    decisions.write_bytes(original)
    session = open_session(store)
    assert "decisions" not in problems(session)
    assert session.event_problems and session.decision_write_blocked and session.write_blocked


def test_restoring_with_something_extra_is_not_a_restore(store, base):
    decisions = store / base["files"]["decisions"]
    original = damage(decisions, "truncated_tail", True)
    run(open_session(store), ["/pending"])
    decisions.write_bytes(original + fake_decision_row(decisions))
    session = open_session(store)
    assert "decisions" in problems(session) and session.decision_write_blocked


# --- 5. 異常終了の後の、イベントの ID の無い行（重要3） ---


@pytest.mark.parametrize("layer", list(ev.EVENT_ID_LAYERS))
@pytest.mark.parametrize("ending", ["clean", "crash", "crash_then_clean_read_only"])
def test_a_row_without_an_event_id_after_the_baseline_is_unrecorded_whatever_the_ending(store, base, layer, ending):
    if ending.startswith("crash"):
        crash(store)
    if ending == "crash_then_clean_read_only":
        open_session(store, read_only=True)  # 読み取り専用の起動は、何も変えない
    path = append_idless(store, base, layer)
    damaged = path.read_bytes()
    anchor = anchor_of(store, layer)
    session = open_session(store)
    # 確定の停止・AI への入力からの除外
    assert status(session, layer) == ev.CHECK_UNRECORDED, (layer, ending, session.layer_checks[layer])
    assert L.EXPECTED_BLOCKS[layer] <= L.blocked(session)
    assert session.withheld.get(layer) == chat.WITHHELD_STATES[ev.CHECK_UNRECORDED]
    assert any(m.startswith("[食い違い]") and ev.layer_label(layer) in m for m in session.startup_messages)
    # 会話は続けられ、止まった確定は、その層を変えない
    before = L.content(store, base)
    run(session, L.PROBE_INPUTS)
    after = L.content(store, base)
    for key in L.blocked(session):
        for written in L.WRITTEN_BY[key]:
            assert after[written] == before[written], (layer, key, written)
    assert path.read_bytes().startswith(damaged)
    # 正常の基準に登録しない（起動・終了を繰り返しても、止まったまま）
    for _ in range(2):
        again = open_session(store)
        assert status(again, layer) == ev.CHECK_UNRECORDED and L.EXPECTED_BLOCKS[layer] <= L.blocked(again)
        touch(store)
    assert anchor_of(store, layer) == anchor
    # 点検（起動時）と監査の表示
    assert layer in audit_errors(store)


def test_a_decision_written_without_an_event_after_a_crash_never_reaches_the_ai(store, base):
    crash(store)
    append_idless(store, base, "decisions")
    result = E.flow_probe(E.store_paths(store), [E.FLOW_QUESTION, E.utterance(41)], ("ALPHA", "ZZIDLESS"))
    assert result["withheld"].get("decisions") == chat.WITHHELD_STATES[ev.CHECK_UNRECORDED]
    assert not any("ZZIDLESS" in text for role, text in result["inputs"] if role != "answer_system_has_withheld_note")
    decisions = (store / base["files"]["decisions"]).read_bytes().decode("utf-8")
    assert "評価の方針 00041" not in decisions  # その状態を基に、新しい判断を登録しない


def test_rows_with_event_ids_after_a_crash_are_not_flagged(store, base):
    """誤検出の確認：異常終了したセッションが書いた行（イベントの ID がある）は、記録の無い追記ではない。"""
    session = open_session(store)
    session.begin_turn()
    cli.normal_turn(session, E.utterance(61), lambda *_: None)  # 判断を登録し、終了の記録を書かない
    after = open_session(store)
    for layer in ev.EVENT_ID_LAYERS:
        assert status(after, layer) == ev.CHECK_OK, (layer, after.layer_checks[layer])
    assert not after.layer_problems and not L.blocked(after)


# --- 6. context_cli の完全性に関する表示（重要4） ---


def acm_context(folder, *argv, project="alpha", stdin=None):
    out, err = io.StringIO(), io.StringIO()
    paths = E.store_paths(folder)
    code = context_cli.main([*argv, "--project", project, "--store", str(paths["decision_path"])], out=out, err=err,
                            stdin=stdin)
    return code, out.getvalue()


@pytest.mark.parametrize("command", [("context",), ("show", "d001"), ("search", "評価"), ("pending",)])
def test_context_cli_says_it_has_not_checked_the_integrity(store, command):
    code, text = acm_context(store, *command)
    assert code == 0
    assert context_cli.INTEGRITY_LINE in text
    assert "完全性の照合: 未実施" in text and "一次記憶のイベントとの照合" in text and "整合性" in text
    if command[0] == "context":
        first = text.splitlines()[0]
        assert first == "<<<ACM-CONTEXT BEGIN outcome=obtained retrieval=complete>>>"  # 印の形は変えない
        assert text.rstrip().splitlines()[-1] == "<<<ACM-CONTEXT END outcome=obtained retrieval=complete>>>"
        assert text.count("retrieval=complete") == 2  # 本文で、印と同じ形の文字列を使わない
        assert any("取得結果の complete は、取得の範囲が完全だという意味です" in line for line in text.splitlines())


def test_context_cli_json_carries_the_integrity_field(store):
    code, text = acm_context(store, "context", "--format", "json")
    data = json.loads(text)
    assert data["integrity"]["checked"] is False and "整合性" in data["integrity"]["detail"]
    assert data["retrieval"] == "complete" and data["outcome"] == "obtained"


def test_context_cli_still_says_so_when_the_chat_withholds_the_decisions(store, base):
    """対話の CLI が判断の記憶を検証できない（AI へ渡さない）状態でも、context_cli は照合しない。そのことを出力が示す。"""
    append_idless(store, base, "decisions")
    assert "decisions" in open_session(store, read_only=True).withheld
    before = {p: p.read_bytes() for p in store.rglob("*") if p.is_file()}
    code, text = acm_context(store, "context")
    assert code == 0 and context_cli.INTEGRITY_LINE in text
    assert {p: p.read_bytes() for p in store.rglob("*") if p.is_file()} == before  # 何も書かない


def test_context_cli_hook_output_stays_within_the_limit_and_keeps_its_fingerprint(store):
    code, first = acm_context(store, "context", "--hook")
    assert code == 0 and context_cli.output_length(first) <= context_cli.MAX_TEXT_CHARS
    code, second = acm_context(store, "context", "--hook")
    assert context_cli.stated_fingerprint(first) == context_cli.stated_fingerprint(second)
    assert context_cli.content_fingerprint(first) == context_cli.stated_fingerprint(first)
    match = delivery.MARKER_BODY.search(first)
    assert match and match.group(2) == "complete"
