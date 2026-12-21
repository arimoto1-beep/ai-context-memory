"""記憶層の完全性の、横断の試験（MVP22 の共通の安全性方針。MVP23 以降も、層や経路を足したら、ここに足す）。

方針（docs/mvp-22.md の 5.6）：
- 読み取りの失敗を、空の記録として扱わない。確かめられない状態を、正常として扱わない
- 正常な終了の後に変わった記憶層は、旧版のコードの使用か外部からの変更かを区別できないので、安全側に倒す：
  検証済みの記憶として扱わず、その層と、その層に依存する確定を止める。正常な層への影響は最小限。会話と点検は続けられる
- 見つけた異常な状態を、次の起動・終了で、新しい正常の基準として登録しない
- 承知の記録（ack）・警告の確認・起動のし直しでは、停止を解除しない。正常に終了した時点の内容に戻ったときだけ、解除される

試験の作り：すべての記憶層のファイルがある記憶ストア（benchmarks.events_eval.build_layers）の複製に、層 × 操作を1つ入れる。
新しい記憶層を足すときは、events.LAYER_LOGS / LAYER_VALUES、chat.LAYER_BLOCKS、events_eval.LAYER_KEYS に足すと、ここの
すべての試験の対象になる（足し忘れは test_every_layer_is_covered が見つける）。
"""

import hashlib
import io
import shutil
from pathlib import Path

import pytest

from ai_context_memory import audit, chat, cli
from ai_context_memory import events as ev
from benchmarks import events_eval as E

LAYERS = sorted(E.LAYER_KEYS)
OPERATIONS = ("changed", "deleted", "replaced", "rolled_back")
# 層の完全性を確かめられないとき、止まるもの（chat.LAYER_BLOCKS と同じであることを、下の試験が確かめる）
EXPECTED_BLOCKS = {
    "conversation": {"state", "decisions"}, "decisions": {"decisions"},
    "confirmations": {"state"}, "reverts": {"state"}, "pending": {"state"}, "memory_state": {"state"}, "memory_history": {"state"},
    "memories": {"memories"}, "working_memory": {"working_memory"}, "working_memory_history": {"working_memory"},
}
# 止まったときに、変わってはいけないファイル（その確定が書く層）
WRITTEN_BY = {"state": ("memory_state", "memory_history", "pending", "confirmations", "reverts"), "decisions": ("decisions",),
              "memories": ("memories",), "working_memory": ("working_memory", "working_memory_history")}
FLAGS = {"state": "write_blocked", "decisions": "decision_write_blocked", "memories": "memory_write_blocked",
         "working_memory": "working_memory_write_blocked"}
# すべての確定を試す1回の対話（従来の記憶・作業記憶・長期状態・判断の登録、保留 p002 の確認）
PROBE_INPUTS = [E.LATER_MEMORY_TEXT, E.LATER_WORKING_TEXT, E.LATER_STATE_TEXT, E.utterance(9),
                f"/confirm {E.OPEN_PENDING}", E.CONFIRM_ANSWER, "y"]


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """すべての記憶層のファイルがある記憶ストア（正常に終了している）と、作る途中の時点の、各層のファイルの内容。"""
    folder = tmp_path_factory.mktemp("layers") / "base"
    steps = []

    def keep(_number):
        steps.append({p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()})

    paths = E.build_layers(folder, keep)
    files = E.layer_files(folder, paths)
    # 層ごとの、より前の時点の内容（最後の内容と違う、いちばん新しいもの）。build_layers は、どの層にも作る
    earlier = {}
    for relative in files.values():
        name = Path(relative).name
        final = (folder / relative).read_bytes()
        earlier[name] = next((step[name] for step in reversed(steps) if name in step and step[name] != final), None)
    return {"folder": folder, "files": files, "earlier": earlier}


@pytest.fixture
def store(base, tmp_path):
    folder = tmp_path / "store"
    shutil.copytree(base["folder"], folder)
    return folder


def open_session(folder, read_only=False):
    return E.open_session(E.store_paths(folder), llm=E.LayerLLM(E.LAYER_SCRIPT_ALL), read_only=read_only)


def run(session, inputs):
    outputs = []
    queue = list(inputs)

    def read(_prompt):
        if not queue:
            raise EOFError
        return queue.pop(0)

    cli.run(session, read, outputs.append)
    return outputs


def content(folder, base):
    return {layer: E.file_bytes(folder / relative) for layer, relative in base["files"].items()}


def blocked(session):
    return {key for key, flag in FLAGS.items() if getattr(session, flag)}


def status_of(session, layer):
    return next((c["status"] for name, c in session.layer_checks.items() if name.split(":")[0] == layer), None)


def problems_of(session):
    return {name.split(":")[0] for name in session.layer_problems}


def good_anchor(folder, layer):
    """その層の、最後の正常な基準（問題のある状態で記録されたものを除く）の (大きさ, ハッシュ)。"""
    events = E.all_events(E.store_paths(folder))
    anchors = ev.layer_anchors(events)
    name = next(n for n in anchors if n.split(":")[0] == layer)
    good = ev.good_anchors(anchors[name])[-1]
    return good["size"], good["sha256"]


def apply(folder, base, layer, operation):
    """正常な終了の後に、層のファイルを1つ変える。その操作ができなければ False。"""
    path = folder / base["files"][layer]
    raw = path.read_bytes()
    is_log = layer in ev.LAYER_LOGS
    if operation == "deleted":
        path.unlink()
    elif operation == "replaced":
        # 同じ大きさの、別の内容（読み込める形のまま：値の中の文字を変える）
        for old, new in ((b"ALPHA0", b"OMEGA0"), (b"00001", b"00008"), (b"p001", b"p009")):
            if old in raw:
                path.write_bytes(raw.replace(old, new, 1))
                break
        else:
            return False
    elif operation == "rolled_back":
        old = base["earlier"].get(path.name)
        if old is None or old == raw:
            return False
        path.write_bytes(old)
    elif operation == "changed":
        if is_log:
            # 追記（行として読める形。最後の行の写しから、イベントとの対応の項目を除き、ID を変える）
            import json

            row = json.loads(raw.splitlines()[-1])
            for key in ("event_id", "event_session"):
                row.pop(key, None)
            if isinstance(row.get("id"), str):
                row["id"] = row["id"] + "-x"
            path.write_bytes(raw + (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
        else:
            path.write_bytes(raw.rstrip(b"\n") + b"\n\n")  # 内容は同じに読めるが、ファイルは変わっている
    return path.read_bytes() != raw if path.exists() else True


# --- 試験の対象の網羅 ---


def test_every_layer_is_covered(base):
    """記憶層を足したら、この試験の対象にも足す。"""
    assert set(LAYERS) == set(ev.LAYER_LOGS) | set(ev.LAYER_VALUES) == set(EXPECTED_BLOCKS)
    assert {layer: set(blocks) for layer, blocks in chat.LAYER_BLOCKS.items()} == EXPECTED_BLOCKS
    assert all((base["folder"] / relative).is_file() for relative in base["files"].values()), base["files"]
    session = open_session(base["folder"], read_only=True)
    assert {name.split(":")[0]: check["status"] for name, check in session.layer_checks.items()} == dict.fromkeys(LAYERS, ev.CHECK_OK)
    assert not blocked(session) and not session.layer_problems


def test_an_untouched_store_keeps_working(store, base):
    """誤検出の確認：何も変えていない記憶ストアは、起動と終了を繰り返しても、すべての確定ができる。"""
    for _ in range(2):
        session = open_session(store)
        assert not blocked(session) and not session.layer_problems, session.startup_messages
        session.begin_turn()
        session.record_command("/pending")
        session.close()
    before = content(store, base)
    run(open_session(store), PROBE_INPUTS)
    after = content(store, base)
    assert all(after[layer] != before[layer] for layer in ("conversation", "memories", "working_memory", "working_memory_history",
                                                           "memory_state", "memory_history", "pending", "confirmations", "decisions"))
    session = open_session(store)
    assert not blocked(session) and not session.layer_problems, session.startup_messages
    assert ev.main(["--dir", str(store / "events"), "verify"], out=io.StringIO()) == 0


# --- 正常な終了の後の、各記憶層の変更・削除・置き換え・巻き戻し ---


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("layer", LAYERS)
def test_a_layer_changed_after_a_clean_end_is_not_trusted(store, base, layer, operation):
    assert apply(store, base, layer, operation), "この層に、この操作ができない（build_layers を確かめる）"
    target = store / base["files"][layer]
    damaged = E.file_bytes(target)
    anchor = good_anchor(store, layer)
    others = content(store, base)
    # 監査（読み取りだけ）は、不整合として報告する
    report = audit.audit(audit.paths_in(store))
    assert report["summary"]["error"] > 0, (layer, operation)
    assert content(store, base) == others
    try:
        session = open_session(store)
    except Exception as error:  # noqa: BLE001
        # 読み込めない形になった現在値・ログでは、起動しない（従来どおり。空として始めない）。起動し直しても同じで、何も書かない
        with pytest.raises(type(error)):
            open_session(store)
        assert content(store, base) == others and good_anchor(store, layer) == anchor
        return
    # 1. 検証済みの記憶として扱わない：その層は問題のある層で、その層に依存する確定が止まる
    assert layer in problems_of(session), (status_of(session, layer), session.startup_messages)
    assert status_of(session, layer) in ev.CHECK_PROBLEMS
    assert EXPECTED_BLOCKS[layer] <= blocked(session)
    assert any(m.startswith("[食い違い]") and ev.layer_label(layer) in m for m in session.startup_messages)
    # 2. 正常な層への影響は最小限：ほかの層に問題が無ければ、その層に依存しない確定は止まらない
    #    （会話原文・判断のログ・確認ログ・取り消しログ・保留は、写しの照合でも止まることがある）
    if problems_of(session) == {layer}:
        allowed = set(EXPECTED_BLOCKS[layer])
        if layer in chat.MIRROR_LABELS and session.mirror_gaps:
            allowed |= {"state", "decisions"}
        assert blocked(session) <= allowed, (blocked(session), session.startup_messages)
    # 3. 起動は、変えられたファイルを直さない・書き足さない
    assert E.file_bytes(target) == damaged
    # 4. 会話は続けられる。止まった確定は、その確定が書く層を変えない。止まっていない確定は、行われる
    stopped = blocked(session)
    before = content(store, base)
    outputs = run(session, PROBE_INPUTS)
    after = content(store, base)
    assert after["conversation"] != before["conversation"] or layer == "conversation" and operation == "deleted"
    assert any("承知しました" in line for line in outputs)  # 回答は返る
    for key in stopped:
        for written in WRITTEN_BY[key]:
            assert after[written] == before[written], (layer, operation, key, written)
    for key in set(FLAGS) - stopped:
        assert any(after[written] != before[written] for written in WRITTEN_BY[key]), (layer, operation, key)
    # 5. 承知の記録（ack）は、停止を解除しない（イベントに不整合が無いので、承知の対象も無い）
    out = io.StringIO()
    assert ev.main(["--dir", str(store / "events"), "ack", session.session_id, "--reason", "確認した"], out=out) != 0
    # 6. 起動と終了を繰り返しても、異常な状態は、正常の基準にならない。停止も解除されない
    for _ in range(3):
        again = open_session(store)
        assert layer in problems_of(again), (layer, operation, status_of(again, layer), again.startup_messages)
        assert EXPECTED_BLOCKS[layer] <= blocked(again)
        again.begin_turn()
        again.record_command("/pending")
        again.close()
        assert good_anchor(store, layer) == anchor  # 最後の正常な基準は、変わる前のまま
    report = audit.audit(audit.paths_in(store))
    assert any(f["check"] == "layer_integrity" and f["severity"] == audit.SEVERITY_ERROR and f["target"].split(":")[0] == layer
               for f in report["findings"]), [f for f in report["findings"] if f["severity"] == audit.SEVERITY_ERROR]
    # 計画の表示（読み取り専用の起動）も、同じ判定で、何も書かない
    snapshot = content(store, base)
    assert layer in problems_of(open_session(store, read_only=True))
    assert content(store, base) == snapshot


@pytest.mark.parametrize("layer", [name for name in LAYERS if name != "conversation"])
def test_the_stop_is_lifted_only_when_the_verified_content_is_back(store, base, layer):
    """正常に終了した時点の内容に戻す（バックアップからの復元）と、その層の停止が解除される。それ以外では解除されない。"""
    original = (store / base["files"][layer]).read_bytes()
    assert apply(store, base, layer, "changed")
    session = open_session(store)
    assert layer in problems_of(session)
    session.begin_turn()
    session.send("止まっている間の発言です。")
    session.close()
    # さらに別の内容に変えても、正常にはならない（問題が見つかった時点の内容とも、基準とも違う）
    target = store / base["files"][layer]
    target.write_bytes(target.read_bytes() + (b"\n" if layer in ev.LAYER_VALUES else b'{"another": 1}\n'))
    try:
        again = open_session(store, read_only=True)
    except Exception:  # noqa: BLE001  読み込めない形（起動しない）
        again = None
    assert again is None or layer in problems_of(again)
    # 正常に終了した時点の内容に戻す
    target.write_bytes(original)
    restored = open_session(store)
    assert layer not in problems_of(restored), restored.startup_messages
    assert not (EXPECTED_BLOCKS[layer] & blocked(restored)), restored.startup_messages
    restored.begin_turn()
    restored.record_command("/pending")
    restored.close()
    final = open_session(store)
    assert not final.layer_problems and not blocked(final), final.startup_messages


def test_using_the_store_without_events_stops_every_layer_it_touched(store, base):
    """イベントを使わない経路（旧版のコードの使用に当たる）で、すべての層を変えた後。

    旧版の使用と、外部からの変更を区別できないので、変わった層のすべてを、検証済みの記憶として扱わない。
    """
    paths = E.store_paths(store)
    without = {name: path for name, path in paths.items() if name != "events_dir"}
    before = content(store, base)
    run(E.open_session(without, llm=E.LayerLLM(E.LAYER_SCRIPT_ALL)), E.TOUCH_EVERY_LAYER)
    changed = {layer for layer, raw in content(store, base).items() if raw != before[layer]}
    assert changed == set(LAYERS)
    session = open_session(store)
    assert problems_of(session) == set(LAYERS)
    assert {status_of(session, layer) for layer in LAYERS} == {ev.CHECK_UNRECORDED}
    assert blocked(session) == set(FLAGS)
    assert all(any("検証済みの記憶として扱えません" in m and ev.layer_label(layer) in m for m in session.startup_messages)
               for layer in LAYERS)
    frozen = content(store, base)
    outputs = run(session, PROBE_INPUTS)
    assert any("承知しました" in line for line in outputs)
    after = content(store, base)
    assert {layer for layer in LAYERS if after[layer] != frozen[layer]} == {"conversation"}  # 会話の記録だけが増える
    # 点検（イベントのディレクトリ）は続けられる。監査は、すべての層を不整合として報告する
    assert ev.main(["--dir", str(store / "events"), "verify"], out=io.StringIO()) == 0
    report = audit.audit(audit.paths_in(store))
    flagged = {f["target"].split(":")[0] for f in report["findings"]
               if f["check"] == "layer_integrity" and f["severity"] == audit.SEVERITY_ERROR}
    assert flagged == set(LAYERS)
    # 開始の記録に、見つかった事実が残る。問題のある状態は、基準として記録されない
    events = E.all_events(E.store_paths(store))
    start = [e for e in events if e["kind"] == ev.KIND_SESSION_START][-1]
    assert {name.split(":")[0] for name in start["body"]["layer_notes"]} == set(LAYERS)
    assert all(snap.get("held") for snap in start["body"]["layers"].values())
    end = [e for e in events if e["kind"] == ev.KIND_SESSION_END][-1]
    assert all(snap.get("held") and snap["problem"] == ev.CHECK_UNRECORDED for snap in end["body"]["layers"].values())
    for _ in range(2):
        again = open_session(store)
        assert problems_of(again) == set(LAYERS) and blocked(again) == set(FLAGS)
        again.begin_turn()
        again.record_command("/pending")
        again.close()


def test_a_state_found_broken_is_never_registered_as_the_baseline(store, base):
    """異常を検出したセッションが、終了の記録を書かずに止まっても（異常終了）、次の起動は、その状態を正常として扱わない。"""
    for layer in ("memory_state", "decisions"):
        assert apply(store, base, layer, "replaced" if layer == "memory_state" else "changed")
    anchors = {layer: good_anchor(store, layer) for layer in ("memory_state", "decisions")}
    crashed = open_session(store)
    assert {"memory_state", "decisions"} <= problems_of(crashed)
    crashed.begin_turn()
    crashed.send("終了の記録を書かずに止まった発言です。")  # 異常終了
    for _ in range(2):
        session = open_session(store)
        assert {"memory_state", "decisions"} <= problems_of(session), session.startup_messages
        assert {"state", "decisions"} <= blocked(session)
        assert {layer: good_anchor(store, layer) for layer in anchors} == anchors
        session.begin_turn()
        session.record_command("/pending")
        session.close()


def test_the_hash_of_a_changed_value_file_is_never_the_latest_good_anchor(store, base):
    target = store / base["files"]["pending"]
    assert apply(store, base, "pending", "replaced")
    changed = hashlib.sha256(ev.layer_bytes(target.read_bytes())).hexdigest()
    for _ in range(3):
        session = open_session(store)
        session.begin_turn()
        session.record_command("/pending")
        session.close()
    assert good_anchor(store, "pending")[1] != changed
    assert Path(target).exists()


# --- 照合する基準が無い状態（異常終了したセッションの後。docs/mvp-22.md の 5.8） ---
#
# 異常終了の後の変更は、そのセッション自身の書き込みと区別できない（MVP22 では、検出しない。MVP24〜25 の設計課題）。
# ここでは、いまの実装の扱いを固定する：表示する・確定は止めない・AI への入力に使う・基準が無かったことを開始の記録に残す・
# その起動の開始の記録から、いまの内容が基準になる。


def crash(store):
    session = open_session(store)
    session.begin_turn()
    session.send("終了の記録を書かずに止まった発言です。")  # 終了の記録を書かない
    return session


def test_after_a_crash_a_changed_value_layer_has_no_baseline_and_is_said_so(store, base):
    crash(store)
    assert apply(store, base, "memory_state", "replaced")
    changed = (store / base["files"]["memory_state"]).read_bytes()
    session = open_session(store)
    # 表示：正常とは報告しない（基準が無いこと・区別できないこと・扱いを、起動時に示す）
    assert status_of(session, "memory_state") == ev.CHECK_UNVERIFIED
    message = next(m for m in session.startup_messages if "内容を照合する基準がありません" in m)
    assert "長期状態の現在値" in message and "区別できません" in message and "確定は止めず" in message and "基準にします" in message
    # 確定への影響：止めない。AI への入力からも除かない（問題のある層として扱わない）
    assert not blocked(session) and not session.layer_problems and not session.withheld
    # 何も記録しなかった起動は、開始の記録も書かない（基準は、まだ変わらない。次の起動でも、同じ表示になる）
    assert good_anchor(store, "memory_state")[1] != hashlib.sha256(ev.layer_bytes(changed)).hexdigest()
    session.begin_turn()
    session.record_command("/pending")
    # 記録：基準が無かったことを、このセッションの開始の記録（最初の記録を書くときに作る）に残す
    start = next(e for e in E.all_events(E.store_paths(store))
                 if e["kind"] == ev.KIND_SESSION_START and e["session_id"] == session.session_id)
    assert start["body"]["layer_notes"]["memory_state"] == {"status": ev.CHECK_UNVERIFIED}
    assert not start["body"]["layers"]["memory_state"].get("held")
    # 基準への登録：開始の記録を書いた時点で、起動時の内容が基準になる（終了を待たない）
    assert good_anchor(store, "memory_state")[1] == hashlib.sha256(ev.layer_bytes(changed)).hexdigest()
    session.close()
    after = open_session(store, read_only=True)
    assert status_of(after, "memory_state") == ev.CHECK_OK and not after.layer_problems
    assert not any("内容を照合する基準がありません" in m for m in after.startup_messages)


def test_after_a_crash_rows_added_to_a_log_without_event_ids_are_said_to_have_no_baseline(store, base):
    crash(store)
    assert apply(store, base, "memories", "changed")  # 1 行の追記
    session = open_session(store)
    assert status_of(session, "memories") == ev.CHECK_OK  # 基準の時点の内容は、先頭に残っている
    message = next(m for m in session.startup_messages if "内容を照合する基準がありません" in m)
    assert "従来の記憶（基準より後ろの 1 行）" in message
    assert session.layer_notes["memories"] == {"status": ev.CHECK_UNVERIFIED, "extra_lines": 1}
    assert not blocked(session) and not session.withheld


def test_after_a_crash_a_loss_is_still_a_problem(store, base):
    """基準が無いのは、内容の照合だけ。欠落（無い・空・基準より短い）は、異常終了の後でも、問題として止める。"""
    crash(store)
    (store / base["files"]["memory_state"]).unlink()
    assert apply(store, base, "decisions", "rolled_back")
    try:
        session = open_session(store)
    except Exception:  # noqa: BLE001  読めない現在値は、起動時の読み込みで止まる（空として始めない）
        return
    assert {"memory_state", "decisions"} <= problems_of(session)
    assert {"state", "decisions"} <= blocked(session)
    assert {"memory_state", "decisions"} <= set(session.withheld)


def test_a_clean_session_after_a_crash_restores_the_strict_check(store, base):
    """異常終了の後、正常に終了したセッションが1つあれば、その後の変更は、また検出して止める。"""
    crash(store)
    session = open_session(store)
    session.begin_turn()
    session.record_command("/pending")
    session.close()
    assert apply(store, base, "memory_state", "replaced")
    session = open_session(store)
    assert status_of(session, "memory_state") == ev.CHECK_UNRECORDED
    assert "state" in blocked(session) and "memory_state" in session.withheld
