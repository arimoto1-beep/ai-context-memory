"""MVP22 の修正後の独立レビュー（2回目）で見つかった不具合の再現と、修正の回帰試験。

共通の方針：読めなかったことを、空の記録・無い記録として扱わない。確かめられない状態を、正常として扱わない。

- 会話原文を読めないときに、全発言を再追記した（重大1）／発言 ID の重複の検出
- 写し先との対応を確かめられないとき、確定が続いた（重要2）／明示的な対応付け（bind-mirrors）
- 台帳への追記の途中で止まると、確定が恒久的に止まった（重要3）
- イベントを使い始める前の行のある写しが丸ごと失われても、イベントの記録だけで作り直して確定を続けた（重要4）
- origin restore が、知らない origin を取り込んだ（重要5）
- 以前の入口（cli:main）が引数を無視して対話を始めた（重要6）
- repair-mirrors の計画の表示が、ファイルを変えた（重要7）
- 断片と破損の区別、修復の位置、修復の開始と結果、計画の後の変更、台帳の不正な形、会話原文の書き込みの失敗の後、
  store.json が無いときの status・origin show（改善事項）
"""

import hashlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ai_context_memory import audit, chat, cli
from ai_context_memory import decisions as dm
from ai_context_memory import events as ev
from ai_context_memory.chat import ChatSession
from ai_context_memory.history import HistoryError
from test_decisions import ADD_KEEP, ADD_LEGACY, KEEP, LEGACY, FakeLLM, run_cli
from test_primary_memory import (
    PATH_ORDER,
    all_events,
    held_end_session,
    jsonl,
    open_session,
    paths,  # noqa: F401  (fixture)
    pending_session,
    session_file,
)
from test_primary_review import ADD_FOURTH, ADD_THIRD, FOURTH, THIRD, Killed, decisions_of, drop_line, three_decisions

ENV = {"ACM_HISTORY_FILE": "history_path", "ACM_MEMORY_FILE": "memory_path", "ACM_WORKING_MEMORY_FILE": "working_memory_path",
       "ACM_WORKING_MEMORY_HISTORY_FILE": "working_memory_history_path",
       "ACM_LONG_TERM_MEMORY_STATE_FILE": "memory_state_path", "ACM_LONG_TERM_MEMORY_HISTORY_FILE": "memory_history_path",
       "ACM_LONG_TERM_MEMORY_PENDING_FILE": "memory_pending_path",
       "ACM_LONG_TERM_MEMORY_CONFIRMATIONS_FILE": "memory_confirmations_path",
       "ACM_LONG_TERM_MEMORY_REVERTS_FILE": "memory_reverts_path", "ACM_DECISIONS_FILE": "decision_path",
       "ACM_EVENTS_DIR": "events_dir"}


def tree(root):
    """ディレクトリの下の全ファイルの {相対パス: 内容のハッシュ}。"""
    root = Path(root)
    return {str(f.relative_to(root)).replace("\\", "/"): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(root.rglob("*")) if f.is_file()}


def acm_events(paths, *args):
    out = io.StringIO()
    code = ev.main(["--dir", str(paths["events_dir"]), *args], out=out)
    return code, out.getvalue()


def ledger_path(paths):
    return ev.session_dir(paths["events_dir"], ev.load_store(paths["events_dir"])["origin_id"]) / ev.LEDGER_FILE


def blocked_messages(session):
    return [m for m in session.startup_messages if m.startswith("[食い違い]")]


def use_cli_environment(monkeypatch, paths, tmp_path):
    for name, key in ENV.items():
        monkeypatch.setenv(name, str(paths[key]))
    monkeypatch.setenv("ACM_AI_CALL_LOG_FILE", str(tmp_path / "calls" / "ai_calls.jsonl"))
    monkeypatch.setenv("ACM_PROJECT", "alpha")
    monkeypatch.setenv("ACM_MEMBER_ID", "alice")
    monkeypatch.setattr(sys.stdin, "reconfigure", lambda **_: None, raising=False)
    monkeypatch.setattr(sys.stdout, "reconfigure", lambda **_: None, raising=False)


def unreadable(path):
    """ファイルを、存在するが読み取れないものにする（同じ名前のディレクトリに置き換える。読み取りは OSError になる）。"""
    path = Path(path)
    if path.exists():
        path.unlink()
    path.mkdir(parents=True)


# --- 重大1：会話原文を読めないときに、全発言を再追記しない ---


@pytest.mark.parametrize("damage", ["torn_inside_a_character", "byte_changed_in_the_middle"])
def test_an_unreadable_conversation_file_is_not_filled_in_again(paths, damage):
    """再現：会話原文が UTF-8 として読めないと、行が無いものとして扱い、起動のたびに全発言を追記した（3回で 6 行 → 24 行）。"""
    run_cli(open_session(paths), ["一つ目の発言です。", "二つ目の発言です。", "三つ目の発言です。"])
    path = paths["history_path"]
    raw = path.read_bytes()
    rows = len(jsonl(path))
    if damage == "torn_inside_a_character":
        with open(path, "ab") as f:
            f.write('{"role": "user", "content": "書きかけ'.encode("utf-8")[:-1])  # 文字の途中で切れた書きかけ
    else:
        middle = raw.index("二つ目".encode("utf-8"))
        path.write_bytes(raw[:middle] + b"\xff" + raw[middle + 1:])
    sizes = set()
    for _ in range(3):
        session = open_session(paths)
        assert not any("補いました" in m for m in session.startup_messages), session.startup_messages
        session.close()
        sizes.add(path.stat().st_size)
    assert len(sizes) == 1  # 起動を繰り返しても、ファイルは増えない
    readable = [json.loads(line) for line in path.read_bytes().split(b"\n")
                if line.strip() and not line.startswith(b'{"role": "user", "content": "\xe6\x9b\xb8') and b"\xff" not in line]
    ids = [row["id"] for row in readable]
    assert len(ids) == len(set(ids))  # 同じ発言の行が増えていない
    session = open_session(paths)
    if damage == "torn_inside_a_character":
        # 書き込みの途中で止まった行（書きかけ）は、追記の途中の異常終了で残りうる。ほかの行は読める
        assert len(ids) == rows and not session.layer_problems
    else:
        # 完全だった行が読めなくなった：読めないことを、無いこととして補わない。確定を止めて示す
        assert len(ids) == rows - 1
        assert "conversation" in session.layer_problems and session.write_blocked and session.decision_write_blocked
        assert any("会話原文の完全性を確かめられません" in m for m in blocked_messages(session))


def test_a_conversation_file_that_cannot_be_opened_is_not_taken_for_an_empty_one(paths):
    run_cli(open_session(paths), ["一つ目の発言です。"])
    unreadable(paths["history_path"])
    session = open_session(paths)
    assert session.layer_checks["conversation"]["status"] == ev.CHECK_UNREADABLE
    assert session.write_blocked and session.decision_write_blocked
    assert not any("補いました" in m for m in session.startup_messages)
    assert paths["history_path"].is_dir()  # 何も書いていない


def test_duplicated_utterance_ids_in_the_conversation_file_are_reported(paths):
    """再現した不具合が残した重複（同じ発言 ID の行が複数）も、黙って読まない。"""
    run_cli(open_session(paths), ["一つ目の発言です。"])
    session = open_session(paths)
    session.begin_turn()
    session.send("終了の記録を書かずに止まった発言です。")  # 異常終了（正常な終了の後の変更ではない）
    path = paths["history_path"]
    first = path.read_bytes().splitlines(keepends=True)[0]
    with open(path, "ab") as f:
        f.write(first)
    session = open_session(paths)
    assert "conversation" in session.layer_problems and "重複" in session.layer_problems["conversation"]["detail"]
    assert session.write_blocked and session.decision_write_blocked
    report = audit.audit(audit.paths_in(path.parent))
    assert any(f["check"] == "event_mirror" and "重複" in f["detail"] and f["severity"] == audit.SEVERITY_ERROR
               for f in report["findings"])


# --- 重要2：写し先との対応を確かめられないときは、確定を止める。対応付けは、利用者が明示して行う ---


def moved_layout(paths, tmp_path):
    """イベントのディレクトリだけを、別の場所へ移す（従来のファイルとの相対の位置が変わる）。"""
    elsewhere = tmp_path / "elsewhere" / "events"
    shutil.move(str(paths["events_dir"]), str(elsewhere))
    return {**paths, "events_dir": elsewhere}


def test_records_whose_mirror_cannot_be_matched_stop_the_confirmation(paths, tmp_path):
    """再現：保存先の構成を変えた後、あるセッションの唯一の判断の行が写しから欠けても、警告だけで確定が続き、
    同じ判断の ID（d003）が、2つの判断に使われた。"""
    three_decisions(paths)
    moved = moved_layout(paths, tmp_path)
    session = open_session(moved, FakeLLM([[ADD_FOURTH]]))
    assert session.unbound_mirror_events == {"conversation": 6, "decisions": 3}
    assert session.decision_write_blocked and "bind-mirrors" in session.decision_write_blocked
    assert not session.write_blocked  # 長期状態の記録（確認・取り消し・保留）には、対応を確かめられない記録が無い
    before = moved["decision_path"].read_bytes()
    run_cli(session, [FOURTH])
    assert moved["decision_path"].read_bytes() == before and decisions_of(moved) == ["d001", "d002", "d003"]


def test_the_mirrors_are_bound_only_by_an_explicit_operation(paths, tmp_path):
    three_decisions(paths)
    original = paths["decision_path"].read_bytes()
    moved = moved_layout(paths, tmp_path)
    drop_line(moved["decision_path"], 2)  # 3つ目のセッションの、唯一の判断の行
    before = tree(tmp_path)
    plan = open_session(moved, read_only=True)
    lines = []
    assert cli.run_bind(plan, False, lines.append) == 0
    assert tree(tmp_path) == before  # 計画の表示は、何も書かない
    assert any("[対応付けの計画] 判断の記憶" in line and "無い記録 1 件" in line for line in lines)
    assert any("記録した時点より短い" in line for line in lines)  # いまのファイルが、基準と合わないことも示す
    plan_id = plan.plan_id(plan.mirror_bind_plan())
    # 指紋が違えば、対応付けない
    session = open_session(moved)
    assert cli.run_bind(session, True, [].append, plan_id="0" * 12) == 1
    session = open_session(moved)
    assert cli.run_bind(session, True, lines.append, plan_id=plan_id) == 0
    assert moved["decision_path"].read_bytes() != original  # 対応付けは、ファイルを変えない
    binds = [e for e in all_events(moved) if e["kind"] == ev.KIND_MIRROR_BIND]
    assert {e["body"]["mirror"] for e in binds} == {"conversation", "decisions"}
    assert all(e["class"] == ev.CLASS_ACT and e["ext"]["basis"] == ev.BASIS_HUMAN_APPROVED for e in binds)
    # 対応付けは、内容の承認ではない：欠けている記録が見つかり、確定は止まったまま。修復で直る
    after = open_session(moved)
    assert not after.unbound_mirror_events and after.decision_write_blocked
    assert list(after.mirror_gaps) == ["decisions"]
    after.repair_mirrors(after.mirror_repair_plan())
    after.close()
    assert moved["decision_path"].read_bytes() == original
    final = open_session(moved, FakeLLM([[ADD_FOURTH]]))
    assert not final.decision_write_blocked, final.startup_messages
    run_cli(final, [FOURTH])
    assert decisions_of(moved) == ["d001", "d002", "d003", "d004"]


def test_a_dismissal_whose_mirror_cannot_be_matched_stops_the_long_term_state(paths, tmp_path):
    pending_session(paths)
    run_cli(open_session(paths), ["/reject p001", "y"])
    moved = moved_layout(paths, tmp_path)
    session = open_session(moved)
    assert session.unbound_mirror_events.get("pending") == 1 and session.write_blocked


# --- 重要3：台帳への追記の途中で止まった行 ---


@pytest.mark.parametrize("followed", [False, True])
def test_a_ledger_row_that_stopped_halfway_is_declared_and_the_store_keeps_working(paths, followed):
    """再現：台帳の書きかけの行が残ると、確定が恒久的に止まり、ack も修復もできなかった。"""
    three_decisions(paths)
    ledger = ledger_path(paths)
    with open(ledger, "ab") as f:
        f.write(b'{"event": "start", "session_id": "2026')  # 開始の記録の書きかけ（そのセッションのファイルは無い）
    before = ledger.read_bytes()
    assert acm_events(paths, "verify")[0] == 2  # 不整合ではないが、正常とも報告しない
    session = open_session(paths, FakeLLM([[ADD_FOURTH]]))
    assert not session.write_blocked and not session.decision_write_blocked, session.startup_messages
    assert any("書き込みの途中で止まった行が 1 件" in m and "区別できません" in m for m in session.startup_messages)
    after = ledger.read_bytes()
    assert after.startswith(before)  # 台帳の既存の内容は、1バイトも変えない（書きかけも残す）
    declared = [json.loads(line) for line in after[len(before):].split(b"\n") if line.strip()]
    assert declared[0]["event"] == ev.LEDGER_FRAGMENTS and declared[0]["fragments"][0]["length"] == 38
    if followed:
        run_cli(session, [FOURTH])
        assert decisions_of(paths) == ["d001", "d002", "d003", "d004"]
        again = open_session(paths)
        assert not again.write_blocked and not again.decision_write_blocked
        assert not any("書き込みの途中" in m for m in again.startup_messages)  # 宣言は1度だけ
    code, text = acm_events(paths, "verify")
    assert code == 2 and "不整合: 0 件" in text and "ledger_fragment" in text  # 書きかけがあった事実は、残る


def test_a_half_written_closing_row_is_not_declared_when_its_evidence_cannot_be_checked(paths):
    """台帳の終了の記録は、ファイルの末尾の切り詰めを見つけるための記録。書きかけが終了の記録で、そのセッションのファイルが
    終了の印で閉じていなければ、件数を確かめられないので、書きかけとして片付けない（不整合のまま）。"""
    ids = three_decisions(paths)
    ledger = ledger_path(paths)
    rows = ledger.read_bytes().splitlines(keepends=True)
    closing = next(i for i, row in enumerate(rows) if ids[2].encode() in row and b'"end"' in row)
    ledger.write_bytes(b"".join(rows[:closing]) + rows[closing][:70])  # 3つ目のセッションの終了の記録が、書きかけになった
    assert json.loads(rows[closing])["count"] == 10
    path = ev.session_path(paths["events_dir"], ev.load_store(paths["events_dir"])["origin_id"], ids[2])
    events = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(events[:-3]))  # そのセッションのファイルの末尾（終了の印を含む）も失われた
    session = open_session(paths)
    assert session.write_blocked and session.decision_write_blocked
    assert any("終了の記録の書きかけ" in p["detail"] for p in session.event_problems)
    assert path.read_bytes() == b"".join(events[:-3])  # 閉じ直して、切り詰めを見えなくしない
    assert acm_events(paths, "verify")[0] != 0


def test_a_half_written_closing_row_of_a_closed_session_is_written_again_from_the_file(paths):
    ids = three_decisions(paths)
    ledger = ledger_path(paths)
    rows = ledger.read_bytes().splitlines(keepends=True)
    assert ids[2].encode() in rows[-1] and b'"end"' in rows[-1]
    ledger.write_bytes(b"".join(rows[:-1]) + rows[-1][:70])
    session = open_session(paths)
    assert not session.write_blocked and not session.decision_write_blocked, session.startup_messages
    entry = ev.read_ledger_full(paths["events_dir"], ev.load_store(paths["events_dir"])["origin_id"]).sessions[ids[2]]
    assert entry["close"]["count"] == json.loads(rows[-1])["count"]  # 件数は、閉じているファイルから確かめ直した値


@pytest.mark.parametrize("row", [b'{"event": "start", "session_id": ["x"]}\n', b'{"event": "end", "session_id": "s", "count": "9"}\n',
                                 b'{"event": "unknown", "session_id": "s"}\n', b"[1, 2]\n", b'{"event": "start", "session_id": "s" BROKEN}\n',
                                 b"\xff\xfe\n"])
def test_a_ledger_row_of_a_wrong_shape_is_an_inconsistency_not_an_exception(paths, row):
    """再現：台帳に、session_id が文字列でない行があると、verify も起動も例外で落ちた。"""
    three_decisions(paths)
    with open(ledger_path(paths), "ab") as f:
        f.write(row)
    code, text = acm_events(paths, "verify")
    assert code == 1 and "ledger" in text
    session = open_session(paths)
    assert session.write_blocked and session.decision_write_blocked  # 書きかけの形ではないので、片付けない
    report = audit.audit(audit.paths_in(paths["history_path"].parent))
    assert any(f["check"] == "event_integrity" and f["severity"] == audit.SEVERITY_ERROR for f in report["findings"])


# --- 重要4：イベントを使い始める前の記録・ほかの記憶層の、欠落の検出 ---


def store_with_rows_before_events(paths):
    """イベントを使わずに2件（d001・d002）、その後イベントを使って2件（d003・d004）の判断を登録する。"""
    without = {name: path for name, path in paths.items() if name != "events_dir"}
    run_cli(open_session(without, FakeLLM([[ADD_LEGACY]])), [LEGACY])
    run_cli(open_session(without, FakeLLM([[ADD_KEEP]])), [KEEP])
    run_cli(open_session(paths, FakeLLM([[ADD_THIRD]])), [THIRD])
    run_cli(open_session(paths, FakeLLM([[ADD_FOURTH]])), [FOURTH])
    assert decisions_of(paths) == ["d001", "d002", "d003", "d004"]


@pytest.mark.parametrize("loss", ["deleted", "emptied", "rows_before_events_removed"])
def test_a_mirror_that_lost_its_rows_from_before_the_events_is_not_rebuilt_from_the_events_alone(paths, loss):
    """再現：イベントを使い始める前の行（d001・d002）のある判断のログが丸ごと失われると、イベントにある d003・d004 だけで
    作り直し、確定を続けた（d005 を登録できた）。"""
    store_with_rows_before_events(paths)
    path = paths["decision_path"]
    rows = path.read_bytes().splitlines(keepends=True)
    if loss == "deleted":
        path.unlink()
    elif loss == "emptied":
        path.write_bytes(b"")
    else:
        path.write_bytes(b"".join(rows[2:]))  # イベントを指す行は、すべて残っている
    before = path.read_bytes() if path.exists() else None
    fifth = "リリースは金曜日に行いません。"
    session = open_session(paths, FakeLLM([[{**ADD_FOURTH, "statement": "リリースは金曜日に行わない", "evidence": fifth}]]))
    assert session.decision_write_blocked and "decisions" in session.layer_problems
    assert session.layer_problems["decisions"]["status"] in (ev.CHECK_LOST, ev.CHECK_CHANGED)
    run_cli(session, [fifth])
    assert (path.read_bytes() if path.exists() else None) == before  # 何も書き足さない
    # 修復もしない：イベントにある記録を補っても、記録した時点の内容に戻らない（イベントに記録の無い行が失われている）
    plan = open_session(paths, read_only=True)
    if plan.mirror_gaps:
        with pytest.raises(ev.EventError, match="記録した時点の内容に戻りません"):
            plan.mirror_repair_plan()
    else:
        assert plan.mirror_repair_plan() == []
    report = audit.audit(audit.paths_in(paths["history_path"].parent))
    assert any(f["check"] == "layer_integrity" and f["severity"] == audit.SEVERITY_ERROR and f["target"] == "decisions"
               for f in report["findings"])
    # 承知の記録でも、次の起動でも、基準は取り直されない（欠落を、正常な状態として記録しない）
    assert open_session(paths).decision_write_blocked


def state_store(paths):
    """長期状態・変更履歴・保留・従来の記憶・作業記憶のファイルがある記憶ストア（正常に終了している）。"""
    pending_session(paths)
    for name in ("memory_state_path", "memory_history_path", "memory_pending_path"):
        assert paths[name].exists(), name
    return open_session(paths).layer_checks


LAYER_FILE = {"conversation": "history_path", "memory_state": "memory_state_path", "memory_history": "memory_history_path",
              "pending": "memory_pending_path"}


@pytest.mark.parametrize("layer", sorted(LAYER_FILE))
@pytest.mark.parametrize("damage", ["deleted", "emptied", "unreadable", "truncated", "replaced"])
def test_every_layer_is_checked_for_loss_and_never_reported_as_normal(paths, layer, damage):
    """各記憶層について、無い・空・読めない・短い・別の内容、のどれも、正常として扱わない（確定を止めて、理由を示す）。

    基準は、正常な終了の時点の、ファイルの大きさとハッシュ（連番には頼らない）。
    """
    checks = state_store(paths)
    assert checks[layer]["status"] == ev.CHECK_OK
    path = paths[LAYER_FILE[layer]]
    raw = path.read_bytes()
    is_log = layer in ev.LAYER_LOGS
    if damage == "deleted":
        path.unlink()
    elif damage == "emptied":
        path.write_bytes(b"")
    elif damage == "unreadable":
        unreadable(path)
    elif damage == "truncated":
        path.write_bytes(raw[:raw.rstrip(b"\n").rfind(b"\n") + 1] if is_log and raw.count(b"\n") > 1 else raw[:len(raw) // 2])
    else:
        path.write_bytes(raw.replace(b"ALPHA0", b"OMEGA0", 1))
        assert path.read_bytes() != raw
    events_before = tree(paths["events_dir"])
    try:
        session = open_session(paths)
    except Exception as error:  # noqa: BLE001  読めない現在値は、起動時の読み込みで止まる（従来どおり。空として始めない）
        assert not is_log and damage in ("unreadable", "truncated", "emptied", "replaced"), (layer, damage, error)
        assert tree(paths["events_dir"]) == events_before
        return
    check = session.layer_checks[layer]
    # 書き換える層の、正常な終了の後の変更は、旧版のコードの使用と区別できない。安全側に倒して、確定を止める
    expected = {"unreadable": (ev.CHECK_UNREADABLE,),
                "replaced": (ev.CHECK_CHANGED,) if is_log else (ev.CHECK_UNRECORDED,)}.get(damage, (ev.CHECK_LOST,))
    assert check["status"] in expected, (layer, damage, check)
    assert session.write_blocked, session.startup_messages
    if layer == "conversation":
        assert session.decision_write_blocked
    assert any(primary_label in m for m in blocked_messages(session) for primary_label in [ev.layer_label(layer)])
    # 問題のある状態は、次の起動の基準にしない（起動し直しても、正常に戻らない）
    session.record_command("/pending")
    session.close()
    assert open_session(paths).layer_checks[layer]["status"] in expected


def test_layers_that_do_not_take_part_in_confirmation_are_reported_without_stopping_it(paths):
    """従来の記憶・作業記憶は、確定に関わらない。欠落は表示するが、確定は止めない。"""
    from benchmarks import leak_eval

    session = open_session(paths, leak_eval.ScriptedLLM({"覚えてください。": {"memories": [{"text": "覚えた事柄", "evidence": "覚えてください。"}]}}))
    run_cli(session, ["覚えてください。"])
    if not paths["memory_path"].exists():
        pytest.skip("従来の記憶が保存されない構成")
    paths["memory_path"].write_bytes(b"")
    session = open_session(paths)
    assert session.layer_checks["memories"]["status"] == ev.CHECK_LOST
    assert not session.write_blocked and not session.decision_write_blocked
    assert any(m.startswith("[食い違い] 従来の記憶の完全性を確かめられません") for m in session.startup_messages)


def test_changes_made_without_events_are_found_in_every_layer(paths):
    """イベントを使わない版のコード（か、イベントの保存先なし）での使用を、行に ID を持たない層でも見つける。

    再現：旧版相当で確認を確定しても（長期状態・保留・変更履歴が変わる）、起動時の表示にも監査にも現れなかった。
    """
    pending_session(paths)
    without = {name: path for name, path in paths.items() if name != "events_dir"}
    from benchmarks import leak_eval
    from test_primary_memory import STATE_SCRIPT, STATE_TEXT

    other = "デプロイ先は状態票ALPHA09です。"
    script = {**STATE_SCRIPT, other: {"structured": [leak_eval.coexist("deploy_region", "状態票ALPHA09", other)]}}
    run_cli(open_session(without, leak_eval.ScriptedLLM(script)), [other])
    session = open_session(paths)
    changed = {name for name, note in session.layer_notes.items() if note["status"] == ev.CHECK_UNRECORDED}
    assert {"conversation", "memory_state", "memory_history"} <= changed, session.layer_notes
    # 旧版の使用と、外部からの変更を区別できない。安全側に倒す：検証済みの記憶として扱わず、確定を止める
    assert session.write_blocked and session.decision_write_blocked
    assert any("検証済みの記憶として扱えません" in m and "区別できません" in m for m in session.startup_messages)
    report = audit.audit(audit.paths_in(paths["history_path"].parent))
    assert any(f["check"] == "layer_integrity" and f["target"] == "memory_state" and f["severity"] == audit.SEVERITY_ERROR
               for f in report["findings"])
    assert STATE_TEXT


def test_after_a_crash_the_rewritten_layers_are_reported_as_unverified_not_as_normal(paths):
    """異常終了の後は、書き換える層（長期状態の現在値など）の内容を照らす基準が無い。検出できないことを、正常の根拠にしない。"""
    session = pending_session(paths)
    crashed = open_session(paths)
    crashed.begin_turn()
    crashed.send("終了の記録を書かずに止まった発言です。")
    raw = paths["memory_state_path"].read_bytes()
    paths["memory_state_path"].write_bytes(raw.replace(b"ALPHA0", b"OMEGA0", 1))
    after = open_session(paths)
    assert after.layer_checks["memory_state"]["status"] == ev.CHECK_UNVERIFIED
    assert any("内容を照合する基準がありません" in m and "長期状態の現在値" in m for m in after.startup_messages)
    assert session.session_id


# --- 重要5：origin restore ---


def two_stores_mixed(paths, tmp_path):
    """記憶ストア A（paths）のイベントのディレクトリに、別の記憶ストア B の記録のフォルダが混ざった状態。"""
    held_end_session(paths)
    other = {name: tmp_path / "other" / Path(path).name for name, path in paths.items()}
    run_cli(open_session(other), ["別の記憶ストアの発言です。"])
    own = ev.load_store(paths["events_dir"])
    foreign = ev.load_store(other["events_dir"])
    shutil.copytree(other["events_dir"] / foreign["origin_id"], paths["events_dir"] / foreign["origin_id"])
    return own, foreign


def test_the_restore_does_not_take_in_records_of_an_unknown_origin(paths, tmp_path):
    """再現：別の記憶ストアの記録のフォルダが混ざった状態で origin restore すると、それを自分の記録として取り込み、
    「知らない origin」の不整合が消えた。"""
    own, foreign = two_stores_mixed(paths, tmp_path)
    (paths["events_dir"] / ev.STORE_FILE).unlink()
    code, text = acm_events(paths, "origin", "restore", "--reason", "x")
    assert code == 1 and own["origin_id"] in text and foreign["origin_id"] in text  # 候補を示すだけ
    assert not (paths["events_dir"] / ev.STORE_FILE).exists()
    # 両方を指定しても、識別の情報が食い違うので、作り直さない
    code, text = acm_events(paths, "origin", "restore", "--reason", "x", "--origin", own["origin_id"],
                            "--origin", foreign["origin_id"])
    assert code == 1 and not (paths["events_dir"] / ev.STORE_FILE).exists()
    # 混ざった側だけを指定しても、既存の行の ID の元が自分のものと違うことは、ここでは分からない。自分の側を指定する
    code, text = acm_events(paths, "origin", "restore", "--reason", "x", "--origin", own["origin_id"])
    assert code == 0 and foreign["origin_id"] in text  # 取り込まなかったフォルダを示す
    restored = ev.load_store(paths["events_dir"])
    assert foreign["origin_id"] not in ev.store_origins(restored)
    assert restored["legacy_origin_id"] == own["legacy_origin_id"]
    code, text = acm_events(paths, "verify")
    assert code == 1 and "unknown_origin" in text  # 不整合は、消えない
    session = open_session(paths)
    assert session.write_blocked and session.decision_write_blocked


def test_the_restore_keeps_the_identity_and_every_existing_id(paths):
    held_end_session(paths)
    acm_events(paths, "origin", "rotate", "--reason", "複製した")
    run_cli(open_session(paths), ["付け替えた後の発言です。"])
    old = ev.load_store(paths["events_dir"])
    ids = [e["event_id"] for e in all_events(paths)]
    before = tree(paths["events_dir"])
    (paths["events_dir"] / ev.STORE_FILE).unlink()
    origins = ev.store_origins(old)
    # 並びにあるフォルダを1つでも指定しなければ、作り直さない
    assert acm_events(paths, "origin", "restore", "--reason", "x", "--origin", origins[0])[0] == 1
    code, _ = acm_events(paths, "origin", "restore", "--reason", "x", "--origin", origins[1], "--origin", origins[0])
    assert code == 0
    restored = ev.load_store(paths["events_dir"])
    assert restored["legacy_origin_id"] == old["legacy_origin_id"]
    assert ev.store_origins(restored)[:2] == origins and restored["origin_id"] not in origins
    after = tree(paths["events_dir"])
    assert {k: v for k, v in after.items() if k != ev.STORE_FILE} == {k: v for k, v in before.items() if k != ev.STORE_FILE}
    assert [e["event_id"] for e in all_events(paths)][:len(ids)] == ids
    session = open_session(paths)
    assert not session.write_blocked and not session.decision_write_blocked, session.startup_messages


def test_the_restore_stops_when_the_identity_cannot_be_read_from_the_records(paths):
    """legacy_origin_id（既存の行の ID の元）を、セッションの開始の記録から読み取れないときは、推測せずに止まる。

    再現：読み取れないとき、フォルダ名の順で最初のものを使い、既存の行の ID が変わった。
    """
    held_end_session(paths)
    store = ev.load_store(paths["events_dir"])
    folder = paths["events_dir"] / store["origin_id"]
    for path in folder.glob("*.jsonl"):
        if path.name != ev.LEDGER_FILE:
            path.write_bytes(b"\xff\xfe broken\n")  # セッションのファイルが読めない（台帳だけが残っている）
    (paths["events_dir"] / ev.STORE_FILE).unlink()
    code, text = acm_events(paths, "origin", "restore", "--reason", "x", "--origin", store["origin_id"])
    assert code == 1 and "legacy_origin_id" in text and "確かめられません" in text
    assert not (paths["events_dir"] / ev.STORE_FILE).exists()


def test_status_and_origin_show_do_not_report_success_without_the_identity(paths):
    """再現：store.json が無いとき、status は「0 件」、origin show は「null」を、正常終了として表示した。"""
    held_end_session(paths)
    (paths["events_dir"] / ev.STORE_FILE).unlink()
    for command in (("status",), ("status", "--json"), ("origin", "show")):
        code, text = acm_events(paths, *command)
        assert code == 1 and "store.json がありません" in text, command


# --- 重要6：コマンドの入口 ---


def test_the_old_entry_point_reads_the_arguments(monkeypatch, capsys):
    """再現：以前の入口（cli:main を引数なしで呼ぶ）は、引数を無視して対話を始めた（repair-mirrors も、知らないコマンドも）。"""
    monkeypatch.setattr(sys, "argv", ["ai-context-memory", "bogus"])
    assert cli.main() == 2 and "知らないコマンド" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["ai-context-memory", "repair-mirrors", "--aply"])
    assert cli.main() == 2
    monkeypatch.setattr(sys, "argv", ["ai-context-memory", "repair-mirrors", "--apply"])
    assert cli.main() == 2 and "--plan" in capsys.readouterr().out
    assert cli.entry() == 2
    capsys.readouterr()
    assert cli.main(["--help"]) == 0 and "使い方" in capsys.readouterr().out  # 使い方を示すだけ（対話を始めない）


@pytest.mark.parametrize("entry", ["main", "entry"])
def test_both_entry_points_refuse_an_unknown_command_in_a_new_process(tmp_path, entry):
    code = f"import sys; sys.argv = ['ai-context-memory', 'bogus']; from ai_context_memory.cli import {entry}; sys.exit({entry}())"
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, input=b"", timeout=120)
    assert done.returncode == 2 and "あなた>".encode("utf-8") not in done.stdout  # 対話を始めない


# --- 重要7：計画の表示は、何も書かない ---


def test_showing_the_repair_plan_writes_nothing_at_all(paths, tmp_path, monkeypatch, capsys):
    """再現：repair-mirrors（--apply なし）が、起動時の復旧（終了の印・台帳・会話原文への補完）を行い、ファイルを変えた。"""
    ids = three_decisions(paths)
    drop_line(paths["decision_path"], 1)
    # 終了の記録が無いセッション（発言のイベントの後で停止）と、会話原文の末尾の欠落（起動時に補われるもの）と、台帳の書きかけ
    crashed = open_session(paths)
    crashed.begin_turn()
    crashed.send("終了の記録を書かずに止まった発言です。")
    rows = paths["history_path"].read_bytes().splitlines(keepends=True)
    paths["history_path"].write_bytes(b"".join(rows[:-1]))
    with open(ledger_path(paths), "ab") as f:
        f.write(b'{"event": "start", "session_id": "2026')
    with open(paths["decision_path"], "ab") as f:
        f.write(b'{"events": [{"event": "add"')  # 判断のログの、書き込みが完了していない末尾（起動時に退避されるもの）
    use_cli_environment(monkeypatch, paths, tmp_path)
    before = tree(tmp_path)
    assert cli.main(["repair-mirrors"]) == 0
    shown = capsys.readouterr().out
    assert tree(tmp_path) == before, set(tree(tmp_path).items()) ^ set(before.items())  # ロックのファイルも作らない
    assert "[修復の計画] 判断の記憶" in shown and ids[1] in shown and "今回は何も変更していません" in shown
    assert "起動時の復旧が残っています" in shown and "終了の記録が無いセッションを閉じる 1 件" in shown
    assert cli.main(["bind-mirrors"]) == 0 and tree(tmp_path) == before
    capsys.readouterr()
    # 読み取り専用の起動は、API でも何も書かない。書く操作は拒む
    session = open_session(paths, read_only=True)
    assert tree(tmp_path) == before and session.event_log is None
    with pytest.raises(ev.EventError, match="読み取り専用"):
        session.repair_mirrors(session.mirror_repair_plan())


def test_showing_the_plan_of_a_store_without_events_creates_nothing(paths, tmp_path, monkeypatch, capsys):
    use_cli_environment(monkeypatch, paths, tmp_path)
    assert cli.main(["repair-mirrors"]) == 0
    assert "まだ使っていません" in capsys.readouterr().out
    assert tree(tmp_path) == {}  # 記憶ストアの識別（store.json）も作らない


# --- 改善：書き込み途中の断片と、完全だった行の破損の区別 ---


def unclosed_session(paths, command=False):
    run_cli(open_session(paths, FakeLLM([[ADD_LEGACY]])), [LEGACY])
    session = open_session(paths, FakeLLM([[ADD_KEEP]]))
    session.begin_turn()
    cli.normal_turn(session, KEEP, lambda *_: None)
    if command:
        session.begin_turn()
        session.record_command("/pending")
    return session, session_file(paths, session)


@pytest.mark.parametrize("command", [False, True])
def test_a_complete_event_line_that_got_damaged_is_not_taken_for_a_half_written_one(paths, command):
    """再現：終了の記録が無いセッションの、最後の完全なイベントの行が壊れると、書き込み途中の断片として片付け、
    点検は「不整合 0 件」と報告した（写しの無いコマンドのイベントでは、どこにも現れなかった）。"""
    session, path = unclosed_session(paths, command)
    rows = path.read_bytes().splitlines(keepends=True)
    damaged = rows[-1][:len(rows[-1]) // 2] + b"\x00\x00" + rows[-1][len(rows[-1]) // 2 + 2:]  # 行の中ほどが変わった
    path.write_bytes(b"".join(rows[:-1]) + damaged)
    before = path.read_bytes()
    code, text = acm_events(paths, "verify")
    assert code == 1 and "broken_line" in text and "書き込み途中の形ではありません" in text
    after = open_session(paths)
    assert after.write_blocked and after.decision_write_blocked
    assert path.read_bytes() == before  # 閉じない（終了の印を追記しない）
    assert acm_events(paths, "verify")[0] == 1


def test_a_half_written_tail_is_closed_but_never_reported_as_verified(paths):
    """書き込み途中でありうる行（JSON の先頭からの一部分）は、断片として閉じる。ただし、完全だった行の末尾が失われた場合と
    区別できないので、点検は「正常」と報告しない（終了コード 2・確かめられない点）。"""
    session, path = unclosed_session(paths, command=True)
    rows = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(rows[:-1]) + rows[-1][:120])  # 最後の行（コマンドのイベント）の途中まで
    code, text = acm_events(paths, "verify")  # 閉じる前の点検も、正常とは報告しない
    assert code == 2 and "unclosed_tail" in text and "区別できません" in text
    after = open_session(paths)
    assert not after.write_blocked and not after.decision_write_blocked
    assert any("区別できません" in m for m in after.startup_messages)
    code, text = acm_events(paths, "verify")
    assert code == 2 and "不整合: 0 件" in text and "確かめられない点: 1 件" in text and "fragment" in text
    report = audit.audit(audit.paths_in(paths["history_path"].parent))
    assert any(f["check"] == "event_integrity" and "確かめられない点" in f["detail"] and f["severity"] == audit.SEVERITY_WARNING
               for f in report["findings"])
    assert json.loads(acm_events(paths, "verify", "--json")[1])["notices"][0]["kind"] == "fragment"


def test_a_file_of_unreadable_lines_only_is_not_closed_as_a_session_of_fragments(paths):
    """再現：すべての行が読めなくなったセッションのファイルを、「断片 9 件」として閉じた。"""
    session, path = unclosed_session(paths)
    rows = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(row[:220] + b"\n" for row in rows))  # どの行も、途中まで（JSON の先頭からの一部分）
    before = path.read_bytes()
    after = open_session(paths)
    assert after.write_blocked and path.read_bytes() == before
    assert any("通し番号" in p.get("detail", "") or "復旧の終了の印ではない" in p.get("detail", "") for p in after.event_problems)


@pytest.mark.parametrize("chunk,expected", [
    (b'{"event": "start", "session_id": "2026', True), (b'{"a": 1', True), (b'{"a": [1, {"b": "c\\"', True),
    (b'{"a": tru', True), (b'{"a": "\xe3\x81', True), (b"{", True),
    (b'{"a": 1}', False), (b'{"a": 1}}', False), (b'x{"a": 1', False), (b'{"a" 1', False), (b'{"a": trx', False),
    (b'{"a": "\xff\xfe"', False), (b"[1, 2", False), (b'{"a": 1\x00\x00 "b"', False),
])
def test_what_can_be_a_half_written_line(chunk, expected):
    assert ev.json_prefix(chunk) is expected


# --- 改善：修復の位置・開始と結果・計画の後の変更 ---


def test_the_repair_puts_the_line_back_where_it_was_even_next_to_rows_without_events(paths):
    """再現：イベントに記録の無い行の隣の行が欠けると、修復が記録の無い行の後ろに入れ、行の順が変わった。

    イベントに記録の無い行は、イベントを使い始める前の行（完全性の基準に含まれている）。欠けた行（d003）の位置の候補は、
    記録の無い行（d001・d002）の前後の3か所で、完全性の基準で1つに決まる。
    """
    without = {name: path for name, path in paths.items() if name != "events_dir"}
    run_cli(open_session(without, FakeLLM([[ADD_LEGACY]])), [LEGACY])  # イベントを使い始める前の行
    run_cli(open_session(without, FakeLLM([[ADD_KEEP]])), [KEEP])
    run_cli(open_session(paths, FakeLLM([[ADD_THIRD]])), [THIRD])
    run_cli(open_session(paths, FakeLLM([[ADD_FOURTH]])), [FOURTH])
    original = paths["decision_path"].read_bytes()
    drop_line(paths["decision_path"], 2)
    session = open_session(paths)
    [plan] = session.mirror_repair_plan()
    assert plan["verified"] and not plan["after_problem"] and [i["line"] for i in plan["inserts"]] == [3]
    session.repair_mirrors([plan])
    session.close()
    assert paths["decision_path"].read_bytes() == original
    assert decisions_of(paths) == ["d001", "d002", "d003", "d004"]
    after = open_session(paths)
    assert not after.decision_write_blocked and "decisions" not in after.layer_problems, after.startup_messages


def test_a_row_without_an_event_written_after_a_crash_is_not_trusted(paths):
    """第3回レビュー（重要3）：異常終了の後に、イベントの ID の無い行が書かれた場合も、記録の無い追記として扱う
    （以前は、異常終了の後なので見分けず、次のセッションの開始の記録で、正常の基準になった）。"""
    without = {name: path for name, path in paths.items() if name != "events_dir"}
    run_cli(open_session(paths, FakeLLM([[ADD_LEGACY]])), [LEGACY])
    crashed = open_session(paths, FakeLLM([[ADD_KEEP]]))
    crashed.begin_turn()
    cli.normal_turn(crashed, KEEP, lambda *_: None)  # 終了の記録なし（異常終了）
    run_cli(open_session(without, FakeLLM([[ADD_THIRD]])), [THIRD])  # イベントなしで書いた行
    session = open_session(paths, FakeLLM([[ADD_FOURTH]]))
    assert session.layer_checks["decisions"]["status"] == ev.CHECK_UNRECORDED
    assert session.decision_write_blocked and session.withheld.get("decisions") == chat.WITHHELD_STATES[ev.CHECK_UNRECORDED]
    run_cli(session, [FOURTH])
    assert decisions_of(paths) == ["d001", "d002", "d003"]  # 確定しない
    again = open_session(paths)
    assert again.layer_checks["decisions"]["status"] == ev.CHECK_UNRECORDED and again.decision_write_blocked


def test_the_repair_does_not_guess_a_place_it_cannot_determine(paths):
    """直前・直後のイベントの行の間に、イベントに記録の無い行があり、完全性の基準でも確かめられないときは、修復しない。"""
    without = {name: path for name, path in paths.items() if name != "events_dir"}
    run_cli(open_session(paths, FakeLLM([[ADD_LEGACY]])), [LEGACY])
    crashed = open_session(paths, FakeLLM([[ADD_KEEP]]))
    crashed.begin_turn()
    cli.normal_turn(crashed, KEEP, lambda *_: None)  # 終了の記録なし（この後の内容には、基準が無い）
    run_cli(open_session(without, FakeLLM([[ADD_THIRD]])), [THIRD])  # イベントなしで書いた行
    assert decisions_of(paths) == ["d001", "d002", "d003"]
    drop_line(paths["decision_path"], 1)
    before = paths["decision_path"].read_bytes()
    # d002 は、d003（イベントに記録の無い行）の前か後ろか：イベントからも、基準からも決まらない
    for read_only in (True, False):
        session = open_session(paths, read_only=read_only)
        assert list(session.mirror_gaps) == ["decisions"]
        with pytest.raises(ev.EventError, match="元の位置を確かめられない"):
            session.mirror_repair_plan()
        assert paths["decision_path"].read_bytes() == before
        assert read_only or session.decision_write_blocked


@pytest.mark.parametrize("change", ["appended", "emptied", "deleted"])
def test_the_repair_refuses_a_plan_whose_file_changed_was_emptied_or_was_deleted(paths, change):
    """再現：計画を作った後に対象のファイルが空になると、そのまま修復し、イベントにある行だけのファイルを作った。"""
    three_decisions(paths)
    drop_line(paths["decision_path"], 1)
    session = open_session(paths)
    plans = session.mirror_repair_plan()
    if change == "appended":
        with open(paths["decision_path"], "ab") as f:
            f.write(b"\n")
    elif change == "emptied":
        paths["decision_path"].write_bytes(b"")
    else:
        paths["decision_path"].unlink()
    after = paths["decision_path"].read_bytes() if paths["decision_path"].exists() else None
    with pytest.raises(ev.EventError, match="計画を作った後に変わっています"):
        session.repair_mirrors(plans)
    assert (paths["decision_path"].read_bytes() if paths["decision_path"].exists() else None) == after
    assert not [e for e in all_events(paths) if e["kind"] == ev.KIND_REPAIR_MIRROR]  # 開始の記録も書かない
    assert not list(paths["decision_path"].parent.glob("*.repair-tmp"))


@pytest.mark.parametrize("stop", ["before_replace", "after_replace"])
def test_a_repair_that_stopped_is_traced_by_its_start_and_its_result(paths, monkeypatch, stop):
    """再現：途中で止まった修復の記録と、やり直した修復の記録を区別できなかった（置き換え 2 回に、修復の記録 3 件）。"""
    three_decisions(paths)
    original = paths["decision_path"].read_bytes()
    drop_line(paths["decision_path"], 1)
    real_replace = chat.os.replace
    calls = {"n": 0}

    def replace(source, target):
        calls["n"] += 1
        if calls["n"] == 2:
            if stop == "after_replace":
                real_replace(source, target)
            raise Killed()
        return real_replace(source, target)

    session = open_session(paths)
    monkeypatch.setattr(chat.os, "replace", replace)
    with pytest.raises(Killed):
        session.repair_mirrors(session.mirror_repair_plan())
    monkeypatch.setattr(chat.os, "replace", real_replace)
    starts = [e for e in all_events(paths) if e["kind"] == ev.KIND_REPAIR_MIRROR]
    assert len(starts) == 1 and not [e for e in all_events(paths) if e["kind"] == ev.KIND_REPAIR_DONE]
    code, text = acm_events(paths, "verify")
    assert code == 2 and "repair_unfinished" in text  # 結果の記録が無い修復は、点検に現れる
    plan = open_session(paths, read_only=True)
    assert len(plan.open_repairs) == 1
    assert any("結果の記録が無いものが 1 件" in m for m in plan.startup_messages)
    lines = []
    plan_id = plan.plan_id(plan.mirror_repair_plan())
    assert cli.run_repair(open_session(paths), True, lines.append, plan_id=plan_id) == 0, lines
    assert paths["decision_path"].read_bytes() == original
    results = [e["body"] for e in all_events(paths) if e["kind"] == ev.KIND_REPAIR_DONE]
    starts = [e for e in all_events(paths) if e["kind"] == ev.KIND_REPAIR_MIRROR]
    if stop == "before_replace":
        # 止まった修復は「置き換えは行われなかった」、やり直した修復は「行った」
        assert [r["outcome"] for r in results] == ["not_applied", "applied"] and len(starts) == 2
        assert results[0]["repair"] == starts[0]["event_id"] and results[1]["repair"] == starts[1]["event_id"]
    else:
        # 置き換えは済んでいた：やり直さず、結果だけを記録する
        assert [r["outcome"] for r in results] == ["applied"] and len(starts) == 1 and results[0]["resumed"] is True
        assert any("置き換えは済んでいました" in line for line in lines)
    assert not list(paths["decision_path"].parent.glob("*.repair-tmp"))
    assert acm_events(paths, "verify")[0] == 0
    final = open_session(paths)
    assert not final.decision_write_blocked and not final.open_repairs, final.startup_messages


def test_the_repair_of_a_dismissed_pending_item_records_its_start_and_result(paths):
    """保留の却下の修復も、開始と結果を記録する。"""
    from benchmarks import leak_eval
    from test_primary_memory import PENDING_TEXT, STATE_SCRIPT, STATE_TEXT

    second = "デプロイ先は保留票ALPHA07です。"
    script = {**STATE_SCRIPT, second: {"structured": [leak_eval.replacement_without_ending("deploy_target", "保留票ALPHA07", second)]}}
    run_cli(open_session(paths, leak_eval.ScriptedLLM(script)), [STATE_TEXT, PENDING_TEXT, second])
    run_cli(open_session(paths), ["/reject p001", "y"])
    run_cli(open_session(paths), ["/reject p002", "y"])
    path = paths["memory_pending_path"]
    original = path.read_bytes()
    # 1件目の却下の反映が失われた（保留のファイルの p001 が、却下の前の内容に戻った）。却下のイベントは残っている
    document = json.loads(original.decode("utf-8"))

    def undo(node):
        if isinstance(node, dict):
            if node.get("id") == "p001" and node.get("dismissal_event_id"):
                node["status"] = "unresolved"
                for key in ("dismissed_at", "dismissal_event_id", "dismissal_event_session"):
                    node.pop(key, None)
            for value in node.values():
                undo(value)
        elif isinstance(node, list):
            for value in node:
                undo(value)

    undo(document)
    path.write_bytes(json.dumps(document, ensure_ascii=False, indent=2).encode("utf-8") + b"\n")
    assert path.read_bytes() != original
    session = open_session(paths)
    assert "pending" in session.mirror_gaps and session.write_blocked, session.startup_messages
    plans = session.mirror_repair_plan()
    assert [plan["name"] for plan in plans] == ["pending"]
    session.repair_mirrors(plans)
    session.close()
    kinds = [(e["kind"], e["body"].get("outcome")) for e in all_events(paths)
             if e["kind"] in (ev.KIND_REPAIR_MIRROR, ev.KIND_REPAIR_DONE) and e["body"].get("mirror") == "pending"]
    assert kinds == [(ev.KIND_REPAIR_MIRROR, None), (ev.KIND_REPAIR_DONE, "applied")]
    from ai_context_memory.structured_memory import load_memory_pending
    assert [(p["id"], p["status"]) for p in load_memory_pending(path)] == [("p001", "dismissed"), ("p002", "dismissed")]
    after = open_session(paths)
    assert not after.write_blocked and not after.mirror_gaps and not after.open_repairs, after.startup_messages


# --- 改善：会話原文への書き込みが失敗した後 ---


def test_a_failed_conversation_write_is_carried_in_order_by_the_next_write(paths, monkeypatch):
    """再現：会話原文への書き込みが1回失敗した後、同じセッションで会話を続けると、失敗した発言だけが写しの途中で欠け、
    次の起動で「途中の欠落」になった。"""
    session = open_session(paths)
    real = chat.append_history
    state = {"fail": True}

    def flaky(path, lines):
        if state["fail"]:
            state["fail"] = False
            raise HistoryError("一時的な失敗")
        return real(path, lines)

    monkeypatch.setattr(chat, "append_history", flaky)
    outputs = run_cli(session, ["保存に失敗する発言です。", "次の発言です。"])
    assert any("発言を記録できないため、回答を求めませんでした" in line for line in outputs)
    contents = [row["content"] for row in jsonl(paths["history_path"]) if row["role"] == "user"]
    assert contents == ["保存に失敗する発言です。", "次の発言です。"]  # 一次記憶のイベントと同じ順
    events = [e["body"]["line"]["content"] for e in all_events(paths)
              if e["kind"] == ev.KIND_UTTERANCE and e["body"]["line"]["role"] == "user"]
    assert events == contents
    again = open_session(paths)
    assert not again.mirror_gaps and not [m for m in again.startup_messages if "ありません" in m], again.startup_messages


def test_a_conversation_write_that_keeps_failing_is_filled_in_at_the_next_start(paths, monkeypatch):
    session = open_session(paths)
    monkeypatch.setattr(chat, "append_history", lambda *a, **k: (_ for _ in ()).throw(HistoryError("失敗")))
    run_cli(session, ["保存に失敗する発言です。"])
    monkeypatch.undo()
    assert not paths["history_path"].exists()
    again = open_session(paths)
    assert any("会話原文へ補いました" in m for m in again.startup_messages)
    assert [row["content"] for row in jsonl(paths["history_path"])] == ["保存に失敗する発言です。"]


# --- 受付：読めない受付の記録を、空として扱わない ---


def test_an_unreadable_receipt_log_is_reported_by_the_intake(paths, tmp_path):
    from ai_context_memory import intake

    session = open_session(paths)
    run_cli(session, ["受け付ける発言です。"])
    store = tmp_path / "intake"
    assert intake.submit_session(store, session_file(paths, session))["status"] == intake.STATUS_ACCEPTED
    receipts = store / intake.SESSIONS_DIR / intake.RECEIPTS_FILE
    with open(receipts, "ab") as f:
        f.write(b"\xff\xfe broken\n")
    assert any(e["kind"] == "receipts_broken_line" for e in intake.verify_sessions(store)["errors"])
    unreadable(receipts)
    assert any(e["kind"] == "receipts_unreadable" for e in intake.verify_sessions(store)["errors"])
    other = open_session(paths)
    run_cli(other, ["もう1つの発言です。"])
    assert intake.submit_session(store, session_file(paths, other))["status"] == intake.STATUS_FAILED
