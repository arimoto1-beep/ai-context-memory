"""イベントの記録の後・写し（従来のファイル）への書き込みの前の中断（MVP22 の最終レビューの重要指摘。2026-12-21）。

一次記憶のイベントを書き終えた後、判断の記憶・会話原文・確認ログ・取り消しログ・長期保留へ写し終える前に、Ctrl+C
（KeyboardInterrupt）が届いた場合を、写しへの書き込みの失敗と同じに扱うことを確かめる回帰試験。MVP23 以降も、写しを
持つ層・イベントの種類を足すたびに使う試験資産。

- 通常のターン（33 件のイベント）の、すべてのイベントの追記の後に中断する（レビューの F2b の 33 位置）
- 確認・取り消し・却下の流れの、すべてのイベントの追記の後に中断する
- 中断の後の対話の継続、正常終了・異常終了、再起動（起動時の復旧）、復旧の後の確定の再開
- 会話原文へ書いている途中の中断（書けたかどうかが分からない）
- 実際の SIGINT（別のプロセス）

確かめること：写しの途中に欠けを作らない（後の書き込みが、写しの欠けを飛び越えない）、欠けた状態を正常の基準にしない、
一次記憶が正常なら次の起動時の復旧で回復する、原始記録（一次記憶のイベント）を変えない。
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import test_layer_integrity as L
from ai_context_memory import cli
from ai_context_memory import events as ev
from benchmarks import events_eval as E

base = L.base
store = L.store

REPO = Path(__file__).resolve().parents[1]
# レビューの F2b と同じ入力（通常のターン。イベント 33 件：開始・発言・回答・段階・判断・コマンド・終了）
TURN = [E.utterance(71), E.LATER_WORKING_TEXT, E.LATER_STATE_TEXT, E.utterance(72), "/pending"]
FLOWS = {
    "confirm": [f"/confirm {E.OPEN_PENDING}", E.CONFIRM_ANSWER, "y", "/pending"],
    "revert": [f"/confirm {E.OPEN_PENDING}", E.CONFIRM_ANSWER, "y", "/revert c003", "y", "/pending"],
    "reject": [f"/reject {E.OPEN_PENDING}", "y", "/pending"],
}
LATER = [E.utterance(73), E.utterance(74), "/pending"]  # 中断の後に続ける対話（判断の発言を含む）


def open_session(folder, read_only=False):
    return L.open_session(folder, read_only=read_only)


def blocked(session):
    return sorted(name for name, flag in (("state", session.write_blocked), ("decisions", session.decision_write_blocked),
                                          ("memories", session.memory_write_blocked),
                                          ("working_memory", session.working_memory_write_blocked)) if flag)


def interrupt_after_append(folder, inputs, pick, crash=False):
    """pick(番号, イベントの種類) が真になった最初の追記の後（イベントは書けた・写しは書く前）に、KeyboardInterrupt にする。

    crash なら、入力を処理した後、終了の記録を書かずに終わる（異常終了）。(セッション, 出力, 中断したイベントの種類, 外へ出たか)。
    """
    session = open_session(folder)
    real = ev.SessionLog.append
    state = {"n": 0, "kind": None}

    def append(self, kind, *args, **kwargs):
        event = real(self, kind, *args, **kwargs)
        state["n"] += 1
        if state["kind"] is None and pick(state["n"], kind):
            state["kind"] = kind
            raise KeyboardInterrupt  # イベントの追記は終わった（番号も進んだ）。写しを書く前に Ctrl+C が届いた
        return event

    ev.SessionLog.append = append
    outputs, escaped = [], False
    try:
        if crash:
            for text in inputs:
                try:
                    session.begin_turn()
                    command = cli.parse_command(text)
                    if command:
                        session.record_command(text)
                        cli.run_command(session, command, outputs.append)
                    else:
                        cli.normal_turn(session, text, outputs.append)
                except KeyboardInterrupt:
                    outputs.append("[外へ出た中断]")
                for warning in session.event_interruption_warnings():
                    outputs.append(f"[警告] {warning}")
        else:
            outputs = L.run(session, inputs)
    except KeyboardInterrupt:
        escaped = True
    finally:
        ev.SessionLog.append = real
    return session, outputs, state["kind"], escaped


def count_appends(folder, inputs):
    """中断しない対照：同じ入力で、追記を呼ぶ回数と、その種類。"""
    kinds = []
    interrupt_after_append(folder, inputs, lambda n, kind: kinds.append(kind) and False)
    return kinds


def rows(path):
    out = []
    for line in Path(path).read_bytes().splitlines():
        try:
            out.append(json.loads(line))
        except (UnicodeDecodeError, json.JSONDecodeError):
            out.append(None)
    return out


def mirror_check(folder):
    """判断の記憶・会話原文が、一次記憶のイベントの写しとして、欠け・重複・順の入れ替わりが無いか。問題のリストを返す。"""
    events = E.all_events(E.store_paths(folder))
    files = {layer: folder / rel for layer, rel in E.layer_files(folder).items()}
    problems = []
    for layer, kind in (("conversation", ev.KIND_UTTERANCE), ("decisions", ev.KIND_DECISION)):
        expected = [e["event_id"] for e in events if e.get("kind") == kind]
        found = [r.get("event_id") for r in rows(files[layer]) if isinstance(r, dict) and r.get("event_id")]
        if None in rows(files[layer]):
            problems.append(f"{layer}: 読めない行")
        if len(found) != len(set(found)):
            problems.append(f"{layer}: 同じイベントの行が2つ")
        if [i for i in found if i in set(expected)] != expected:
            problems.append(f"{layer}: 一次記憶のイベントと、行の有無・順が違う")
    return problems


def session_events(session):
    return [(e["seq"], e["event_id"]) for e in ev.read_session(session.event_log.path).events]


def recover_and_resume(folder):
    """次の起動（起動時の復旧）と、その後の確定の再開を確かめ、問題のリストを返す。"""
    problems = []
    viewer = open_session(folder, read_only=True)
    if viewer.event_problems or viewer.layer_problems or blocked(viewer):
        problems.append(f"起動時の照合（復旧の前）: {viewer.event_problems} {dict(viewer.layer_problems)} {blocked(viewer)}")
    if getattr(viewer, "mirror_gaps", None):
        problems.append(f"写しの途中の欠け: {sorted(viewer.mirror_gaps)}")
    # 復旧する起動で、続けて新しい判断を確定する（確定の再開）
    decisions_before = len(rows(folder / E.layer_files(folder)["decisions"]))
    session = open_session(folder)
    if session.event_problems or session.layer_problems or blocked(session):
        problems.append(f"復旧した起動: {session.event_problems} {dict(session.layer_problems)} {blocked(session)}")
    outputs = L.run(session, [E.utterance(75), "/pending"])
    if len(rows(folder / E.layer_files(folder)["decisions"])) <= decisions_before:
        problems.append(f"復旧の後に、判断を確定できない: {[o for o in outputs if '[警告]' in o or '[エラー]' in o][:3]}")
    problems += mirror_check(folder)
    third = open_session(folder, read_only=True)
    if third.event_problems or third.layer_problems or blocked(third):
        problems.append(f"その次の起動: {third.event_problems} {dict(third.layer_problems)} {blocked(third)}")
    return problems


# --- 1. 通常のターンの 33 位置（レビューの F2b） ---


@pytest.fixture(scope="module")
def turn_kinds(base, tmp_path_factory):
    folder = tmp_path_factory.mktemp("count") / "store"
    shutil.copytree(base["folder"], folder)
    return count_appends(folder, TURN)


def test_the_turn_covers_the_33_positions_of_the_review(base, tmp_path, turn_kinds):
    # レビューの F2b と同じ 33 位置（セッションのファイルのイベントの数）。そのうち、追記（SessionLog.append）を呼ぶのは 31 回で、
    # 開始の記録は最初の追記の中で、終了の記録は close で書く。F2b も、32・33 番目は中断しない対照になる。
    # 種類が増減したら、下の範囲と、この数を見直す
    folder = tmp_path / "store"
    shutil.copytree(base["folder"], folder)
    session = open_session(folder)
    L.run(session, TURN)
    assert len(ev.read_session(session.event_log.path).events) == 33
    assert len(turn_kinds) == 31
    assert {ev.KIND_UTTERANCE, ev.KIND_DECISION, ev.KIND_STAGE, ev.KIND_COMMAND} <= set(turn_kinds)


@pytest.mark.parametrize("at", range(1, 34))
def test_an_interrupt_after_the_event_never_leaves_a_gap_in_a_mirror(store, turn_kinds, at):
    """at 番目のイベントの追記の後・写しの前に中断し、対話を続けて終わる。写しの途中に欠けを作らず、次の起動で回復する。"""
    session, outputs, kind, escaped = interrupt_after_append(store, TURN, lambda n, _kind: n == at)
    assert (kind is None) == (at > len(turn_kinds))  # 32・33 は、中断しない対照（F2b と同じ）
    recorded = session_events(session)
    assert [seq for seq, _ in recorded] == list(range(1, len(recorded) + 1))
    assert len({i for _, i in recorded}) == len(recorded)  # 同じ ID のイベントが無い
    raw = session.event_log.path.read_bytes()
    problems = recover_and_resume(store)
    assert not problems, (kind, escaped, problems, [o for o in outputs if "[警告]" in o][:3])
    # 原始記録は変えない（次の起動は、終了の記録が無ければ、末尾に終了の印を足すだけ）
    assert session.event_log.path.read_bytes().startswith(raw)


def test_after_an_interrupt_before_the_decision_mirror_the_session_stops_writing_decisions(store):
    session, outputs, kind, _ = interrupt_after_append(store, TURN + LATER, lambda n, k: k == ev.KIND_DECISION)
    assert kind == ev.KIND_DECISION
    assert session.decision_write_blocked and "写す前に中断されました" in session.decision_write_blocked
    # 中断の後は、判断のイベントも写しも書かない（一次記憶に、写しの無い判断の後ろへ、別の判断を書かない）
    kinds = [e["kind"] for e in ev.read_session(session.event_log.path).events]
    assert kinds.count(ev.KIND_DECISION) == 1
    assert any("判断の記憶の書き込みを停止しています" in o for o in outputs)
    # 会話と、ほかの層の記録は続く
    assert kinds.count(ev.KIND_UTTERANCE) > 4 and kinds[-1] == ev.KIND_SESSION_END
    # 正常に終了したセッションの基準は、写しの途中が欠けた状態ではない（末尾が遅れているだけ）。次の起動が補う
    viewer = open_session(store, read_only=True)
    assert not viewer.layer_problems and not getattr(viewer, "mirror_gaps", None) and not blocked(viewer)
    assert not recover_and_resume(store)


def test_after_an_interrupt_before_the_conversation_mirror_the_line_is_written_first_next_time(store):
    """会話原文：書けた発言の行を写し残しにし、次に書くときに先に（同じ順で）写す（既存の写し残しの仕組み）。"""
    files = E.layer_files(store)
    session, outputs, kind, _ = interrupt_after_append(store, TURN + LATER, lambda n, k: k == ev.KIND_UTTERANCE and n > 1)
    assert kind == ev.KIND_UTTERANCE
    # 同じセッションの中で、会話原文が一次記憶に追いついている（欠けを飛び越えていない）
    assert not session._conversation_backlog
    assert not mirror_check(store), mirror_check(store)
    assert not session._conversation_mirror_stopped and not blocked(session)
    assert not recover_and_resume(store)
    assert files  # 記憶ストアの層が揃っている


@pytest.mark.parametrize("ending", ["clean", "crash"])
@pytest.mark.parametrize("target", [ev.KIND_UTTERANCE, ev.KIND_DECISION])
def test_continue_end_restart_and_resume_after_an_interrupt(store, target, ending):
    """中断の後に対話を続け、正常に終了／異常終了し、再起動（復旧）して、確定を再開できる。"""
    session, outputs, kind, escaped = interrupt_after_append(
        store, TURN + LATER, lambda n, k: k == target and n > 2, crash=ending == "crash")
    assert kind == target and not escaped
    read = ev.read_session(session.event_log.path)
    assert read.closed_by == (ev.KIND_SESSION_END if ending == "clean" else None)
    assert not read.problems
    problems = recover_and_resume(store)
    assert not problems, problems


# --- 2. 確認・取り消し・却下の、すべての位置 ---


@pytest.mark.parametrize("flow", sorted(FLOWS))
def test_an_interrupt_after_any_event_of_a_confirmation_flow_is_recovered(base, tmp_path, flow):
    counter = tmp_path / "count"
    shutil.copytree(base["folder"], counter)
    total = len(count_appends(counter, FLOWS[flow]))
    assert total >= 5
    failures = []
    for at in range(1, total + 1):
        folder = tmp_path / f"s{at}"
        shutil.copytree(base["folder"], folder)
        session, _, kind, _ = interrupt_after_append(folder, FLOWS[flow], lambda n, _k, at=at: n == at)
        if kind is None:
            failures.append((at, "中断しなかった"))
            continue
        viewer = open_session(folder, read_only=True)
        found = [viewer.event_problems, dict(viewer.layer_problems), blocked(viewer), getattr(viewer, "mirror_gaps", None)]
        if any(found):
            failures.append((at, kind, found))
            continue
        recovering = open_session(folder)
        recovering.close()
        third = open_session(folder, read_only=True)
        if third.event_problems or third.layer_problems or blocked(third):
            failures.append((at, kind, "その次の起動", dict(third.layer_problems), blocked(third)))
    assert not failures, failures


@pytest.mark.parametrize("label,kind", [("確認ログ", "confirmation"), ("取り消しログ", "revert")])
def test_an_interrupt_before_a_confirmation_or_revert_mirror_stops_state_writes(store, label, kind):
    inputs = FLOWS["revert"]
    session, outputs, fired, _ = interrupt_after_append(
        store, inputs, lambda n, k: k.startswith(f"{getattr(ev, 'KIND_' + kind.upper())}.") and k.endswith(".approval"))
    assert fired is not None, fired
    assert session.write_blocked and label in session.write_blocked


# --- 3. 会話原文へ書いている途中の中断（書けたかどうかが分からない） ---


@pytest.mark.parametrize("written", [True, False])
def test_an_interrupt_while_writing_the_conversation_stops_its_mirror_for_the_session(store, monkeypatch, written):
    from ai_context_memory import chat
    real = chat.append_history
    state = {"n": 0}

    def append_history(path, messages):
        state["n"] += 1
        if state["n"] == 2:
            if written:
                real(path, messages)  # 書けた後に中断（書けたかどうかは、呼び出し側には分からない）
            raise KeyboardInterrupt
        return real(path, messages)

    monkeypatch.setattr(chat, "append_history", append_history)
    session = open_session(store)
    outputs = L.run(session, TURN + LATER)
    monkeypatch.undo()
    assert session._conversation_mirror_stopped
    assert sum("会話原文へ写しません" in o for o in outputs) == 1, outputs  # 1回だけ伝える
    # 重ねて書かない（重複が無い）。写しを止めた後の行は、一次記憶にだけある（次の起動時に、末尾に続く記録として補う）
    found = [r.get("event_id") for r in rows(store / E.layer_files(store)["conversation"]) if isinstance(r, dict)]
    assert len([i for i in found if i]) == len({i for i in found if i})
    assert not recover_and_resume(store)


# --- 4. 実際の SIGINT（別のプロセス） ---


SIGINT_SCRIPT = r'''
import io, json, os, shutil, signal, sys
from pathlib import Path
repo, work = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(repo / "src"), str(repo), str(repo / "tests")]
for key in [k for k in os.environ if k.startswith("ACM_")]:
    del os.environ[key]
from ai_context_memory import cli, events as ev
from benchmarks import events_eval as E
import test_mirror_interrupt as T

base = work / "base"
E.build_layers(base)
kinds = []
probe = work / "probe"
shutil.copytree(base, probe)
T.interrupt_after_append(probe, T.TURN, lambda n, k: kinds.append(k) and False)
targets = [n for n, k in enumerate(kinds, 1) if k in (ev.KIND_UTTERANCE, ev.KIND_DECISION)]
results = []
for at in targets:
    folder = work / f"s{at}"
    shutil.copytree(base, folder)
    session = T.open_session(folder)
    real = ev.SessionLog.append
    state = {"n": 0, "sent": None}

    def append(self, kind, *a, **k):
        event = real(self, kind, *a, **k)
        state["n"] += 1
        if state["n"] == at and state["sent"] is None:
            state["sent"] = kind
            signal.raise_signal(signal.SIGINT)  # 本物の SIGINT（Ctrl+C と同じ信号）。イベントの追記は終わった後
        return event

    ev.SessionLog.append = append
    escaped = False
    try:
        T.L.run(session, T.TURN + T.LATER)
    except KeyboardInterrupt:
        escaped = True
    finally:
        ev.SessionLog.append = real
    results.append({"at": at, "kind": state["sent"], "escaped": escaped,
                    "decision_blocked": bool(session.decision_write_blocked),
                    "problems": T.recover_and_resume(folder),
                    "verify": ev.main(["--dir", str(E.store_paths(folder)["events_dir"]), "verify"], out=io.StringIO())})
print(json.dumps(results, ensure_ascii=False))
'''


def test_a_real_sigint_after_the_event_and_before_the_mirror(tmp_path):
    """実際の SIGINT を、判断・発言のイベントの追記が終わった直後（写しの前）に、自分のプロセスへ送る（別のプロセスで行う）。"""
    script = tmp_path / "sigint_mirror_probe.py"
    script.write_text(SIGINT_SCRIPT, encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    done = subprocess.run([sys.executable, "-X", "utf8", str(script), str(REPO), str(work)],
                          capture_output=True, text=True, encoding="utf-8", timeout=900, cwd=str(tmp_path),
                          env={k: v for k, v in __import__("os").environ.items() if not k.startswith("ACM_")})
    assert done.returncode == 0, done.stderr[-3000:]
    results = json.loads(done.stdout.strip().splitlines()[-1])
    kinds = {r["kind"] for r in results}
    assert {ev.KIND_UTTERANCE, ev.KIND_DECISION} <= kinds, results
    for r in results:
        assert not r["problems"] and r["verify"] in (0, 2), r
    assert any(r["decision_blocked"] for r in results if r["kind"] == ev.KIND_DECISION)
