"""完全性を確かめられない記憶層から、AI 処理への情報の流入の、横断の試験（MVP22。MVP23 以降も、層や AI 処理を足したら、ここに足す）。

方針（docs/mvp-22.md の 5.7）：
- 完全性に問題があると判定した記憶層は、回答 AI・検索計画・各抽出・確認の判断のどの入力にも使わない
- 「記録が無い」（none_stored）・「見つからない」（no_match）と、「確かめられないので渡していない」（withheld）を区別し、
  渡さなかった層と状態を、回答 AI へ伝える
- 正常な記憶層は、これまでどおり渡す（正常なときと同じ入力）
- 原始記録・記憶層のファイルは変えない。検証できない内容が、AI 処理を経由して、正常な記憶層へ書かれない

試験の作り：すべての記憶層のファイルがある記憶ストア（benchmarks.events_eval.build_layers）の複製で、正常な終了の後に、
層のファイルの内容の一部を、目印（カナリア）に置き換える（読み込める形のまま）。すべての AI 処理への入力を記録して、目印を探す。
新しい記憶層を足すときは、events_eval.FLOW_AFFECTS と llm.WITHHELD_LAYER_LABELS、chat.WITHHELD_ORDER に足す
（足し忘れは test_every_layer_has_a_rule が見つける）。
"""

import shutil

import pytest

import test_layer_integrity as L
from ai_context_memory import chat, llm
from ai_context_memory import events as ev
from benchmarks import events_eval as E

base = L.base
store = L.store

LAYERS = L.LAYERS
QUERIES = ("ALPHA", "ZZLEAK")
# 層のファイルの中の、置き換える文字列（正常なときに、回答 AI へ届く内容の一部）
PLANT = {
    "conversation": "ALPHA31", "memories": "ALPHA31", "working_memory": "ALPHA32", "working_memory_history": "ALPHA32",
    "memory_state": "ALPHA33", "memory_history": "ALPHA33", "pending": "ALPHA09", "confirmations": "もうありません",
    "reverts": '"input": "y"', "decisions": "00005",
}
# 確定が止まったときに、呼ばれない AI 処理
ROLES_OF = {"state": {"state_extractor", "confirmation_judge"}, "decisions": {"decision_extractor"},
            "memories": {"memory_extractor"}, "working_memory": {"working_memory_extractor"}}
INPUTS = [E.FLOW_QUESTION, *L.PROBE_INPUTS]


def canary(layer):
    return "ZZLEAK" + layer.replace("_", "").upper()


def plant(folder, base, layer):
    """正常な終了の後に、層のファイルの内容の一部を、目印に置き換える（読み込める形のまま）。"""
    path = folder / base["files"][layer]
    raw = path.read_bytes()
    old = PLANT[layer].encode("utf-8")
    assert old in raw, (layer, PLANT[layer])
    new = canary(layer).encode("utf-8")
    path.write_bytes(raw.replace(old, b'"input": "' + new + b'"' if layer == "reverts" else new))
    return path


def probe(folder, inputs=INPUTS, with_events=True):
    return E.flow_probe(E.store_paths(folder, with_events), inputs, QUERIES)


def texts(result):
    return [text for role, text in result["inputs"] if role != "answer_system_has_withheld_note"]


def roles(result):
    return {role for role, _ in result["inputs"]}


@pytest.fixture(scope="module")
def baseline(base, tmp_path_factory):
    """何も変えていない記憶ストアでの、同じ対話の、AI への入力。"""
    folder = tmp_path_factory.mktemp("flow") / "baseline"
    shutil.copytree(base["folder"], folder)
    return probe(folder)


# --- 試験の対象の網羅と、正常なとき ---


def test_every_layer_has_a_rule():
    assert set(LAYERS) == set(E.FLOW_AFFECTS) == set(llm.WITHHELD_LAYER_LABELS) == set(chat.WITHHELD_ORDER) == set(PLANT)
    assert set(E.FLOW_BLOCKS) | set(E.FLOW_LINES) | {"conversation"} == set(LAYERS)
    assert set(chat.SEARCHED_LAYERS) <= set(LAYERS) and set(chat.STATUS_SCOPE_LAYERS.values()) <= set(LAYERS)
    assert set(chat.WITHHELD_STATES) == set(ev.CHECK_PROBLEMS)  # 完全性の問題の状態のすべてに、伝える名前がある


def test_an_untouched_store_passes_every_layer_as_before(baseline):
    """正常な記憶ストアでは、すべての層が回答 AI へ届き、除外の表示・追加の指示は、どこにも現れない。"""
    assert baseline["withheld"] == {}
    assert set(E.FLOW_BLOCKS.values()) <= set(baseline["blocks"]), sorted(baseline["blocks"])
    assert all(f"\n  {name}:" in baseline["answers"][0] for names in E.FLOW_LINES.values() for name in names)
    assert set(baseline["system_note"]) == {"no"}
    assert not any("withheld" in text for text in texts(baseline))
    # すべての AI 処理が呼ばれている（止まっていない）
    assert roles(baseline) >= {"planner", "answer", "memory_extractor", "working_memory_extractor", "state_extractor",
                               "decision_extractor", "confirmation_judge"}


@pytest.mark.parametrize("layer", [layer for layer in LAYERS if layer != "conversation"])
def test_the_planted_content_would_reach_the_ai_without_the_check(store, base, layer):
    """試験の感度の確認：完全性を確かめない使い方（イベントの保存先なし）では、置き換えた内容が、AI への入力に入る。"""
    plant(store, base, layer)
    result = probe(store, [E.FLOW_QUESTION], with_events=False)
    assert any(canary(layer) in text for text in texts(result)), layer


# --- 異常のある層から、AI への入力へ ---


@pytest.mark.parametrize("operation", ["planted", "deleted"])
@pytest.mark.parametrize("layer", LAYERS)
def test_a_layer_that_cannot_be_verified_is_not_given_to_any_ai(store, base, baseline, layer, operation):
    if operation == "planted":
        path = plant(store, base, layer)
    else:
        path = store / base["files"][layer]
        path.unlink()
    before = E.file_bytes(path)
    others = {p: p.read_bytes() for p in store.rglob("*") if p.is_file() and p != path}
    result = probe(store)
    assert "refused" not in result, result
    flow = E.flow_of(layer, result, baseline["blocks"])
    # その層は、渡さない層になり、内容は回答 AI へ入らない
    assert flow["withheld"] in chat.WITHHELD_STATES.values(), flow
    assert not flow["content_passed"], flow
    # 渡さなかった層と状態を、回答 AI へ伝える（検索の状態のブロックと、追加の指示）。「記録が無い」とは伝えない
    assert flow["told"] and flow["system_note"], (flow, result["blocks"].get(E.FLOW_STATUS))
    assert set(result["system_note"]) == {"yes"}  # このセッションの、すべての回答で
    assert not flow["reported_as_none_stored"], result["blocks"].get(E.FLOW_STATUS)
    if operation == "deleted":
        assert flow["withheld"] == "missing_or_truncated"
    # 正常な層の入力は、正常なときと同じ（退行が無い）
    assert flow["other_blocks_changed"] == [], {
        name: (result["blocks"].get(name), baseline["blocks"].get(name)) for name in flow["other_blocks_changed"]}
    if layer == "conversation":
        # 保留の所属は、会話原文の発言からたどる。確かめられないので、以前のセッションの保留は渡さない
        assert "long-term memory pending" not in result["blocks"]
    # 回答 AI 以外（検索計画・各抽出・確認の判断）への入力にも、置き換えた内容は入らない
    if operation == "planted":
        assert not [role for role, text in result["inputs"] if canary(layer) in text]
    # その層に依存する AI 処理は呼ばれず、ほかの AI 処理は、これまでどおり呼ばれる
    stopped = set().union(*(ROLES_OF[key] for key in L.EXPECTED_BLOCKS[layer]))
    assert not roles(result) & stopped, roles(result) & stopped
    assert roles(result) >= set().union(*ROLES_OF.values()) - stopped
    # 層のファイルは変えない。置き換えた内容は、AI 処理を経由して、ほかのどのファイルにも書かれない
    if layer == "conversation":
        # 会話は続けられる：このセッションの発言を、追記するだけ（これまでの内容は変えない）
        assert E.file_bytes(path).startswith(before or b"")
    else:
        assert E.file_bytes(path) == before
    if operation == "planted":
        token = canary(layer).encode("utf-8")
        assert not [str(p) for p in store.rglob("*") if p.is_file() and p != path and token in p.read_bytes()]
    # 原始記録（一次記憶のイベント・会話原文）の、これまでの内容は、変えていない（追記だけ）
    for p, raw in others.items():
        if p.suffix == ".jsonl" and ("events" in p.parts or p.name == "conversation.jsonl"):
            assert p.read_bytes().startswith(raw), p


@pytest.mark.parametrize("layer", LAYERS)
def test_the_layer_is_given_again_only_after_the_verified_content_is_back(store, base, baseline, layer):
    path = store / base["files"][layer]
    good = path.read_bytes()
    plant(store, base, layer)
    session = L.open_session(store)
    assert layer in session.withheld
    session.begin_turn()
    session.record_command("/pending")
    session.close()
    assert layer in L.open_session(store, read_only=True).withheld  # 起動し直しても、渡さないまま
    path.write_bytes(good)
    result = probe(store, [E.FLOW_QUESTION])
    assert result["withheld"] == {} and set(result["system_note"]) == {"no"}
    assert result["blocks"] == baseline["blocks"]


def test_no_records_and_cannot_be_verified_are_told_apart(tmp_path, store, base):
    """記録が1件も無い層は none_stored、確かめられない層は withheld。"""
    empty = tmp_path / "empty"
    empty.mkdir()
    result = probe(empty, [E.FLOW_QUESTION])
    status = result["blocks"][E.FLOW_STATUS]
    assert "retrieved memories: none_stored" in status and "withheld" not in status
    assert result["system_note"] == ["no"]
    (store / base["files"]["memories"]).unlink()
    status = probe(store, [E.FLOW_QUESTION])["blocks"][E.FLOW_STATUS]
    assert "retrieved memories: withheld (missing_or_truncated)" in status and "none_stored" not in status
    assert "- retrieved memories: missing_or_truncated" in status


def test_nothing_searchable_because_of_withholding_is_not_reported_as_nothing_stored(store, base):
    """検索の対象の層がすべて使えないときも、「検索できる記憶が保存されていない」（skipped）とは伝えない。"""
    for layer in chat.SEARCHED_LAYERS:
        (store / base["files"][layer]).unlink()
    result = probe(store, [E.FLOW_QUESTION])
    status = result["blocks"][E.FLOW_STATUS]
    assert "search: withheld" in status and "search: skipped" not in status
    assert "none_stored" not in status
    # 使える層（作業記憶）は、渡している
    assert "working memory" in result["blocks"]


def test_the_answer_is_told_even_when_no_search_status_is_passed(store, base):
    """検索の状態を渡さない呼び出し（ChatSession.send を直接使う）でも、渡さなかった層と状態は伝える。"""
    plant(store, base, "working_memory")
    recorder = E.FlowLLM(E.LAYER_SCRIPT_ALL)
    session = E.open_session(E.store_paths(store), llm=recorder)
    session.begin_turn()
    session.send("作業の範囲を教えてください。")
    session.close()
    prompt = next(text for role, text in recorder.inputs if role == "answer")
    assert "- working memory: changed_after_last_verified_end" in prompt
    assert "[working memory]" not in prompt and canary("working_memory") not in prompt
    assert [text for role, text in recorder.inputs if role == "answer_system_has_withheld_note"] == ["yes"]


def test_the_extra_instruction_is_added_only_when_a_layer_is_withheld():
    """実際の AI への指示（システムプロンプト）：正常なときは、これまでと同じ。渡さなかった層があるときだけ、説明を足す。"""
    calls = []

    class Recorder(llm.ClaudeCLI):
        def _run(self, system_prompt, prompt, role=None, details=None):
            calls.append((system_prompt, prompt))
            return "応答です。"

    client = Recorder()
    messages = [{"role": "user", "content": "方針を教えてください。"}]
    client.complete(messages, retrieval_status={"search": "done", "scopes": []})
    client.complete(messages, retrieval_status={"search": "done", "scopes": [("memories", {"result": "withheld", "state": "unreadable"})],
                                                "withheld": [{"layer": "memories", "state": "unreadable"}]})
    client.complete(messages, decision_context={"status": "withheld", "project": "alpha", "state": "content_changed"})
    assert calls[0][0] == llm.SYSTEM_PROMPT and "withheld" not in calls[0][1]
    assert calls[1][0] == llm.SYSTEM_PROMPT + llm.WITHHELD_SYSTEM_PROMPT
    assert "retrieved memories: withheld (unreadable)" in calls[1][1] and "- retrieved memories: unreadable" in calls[1][1]
    assert calls[2][0] == llm.SYSTEM_PROMPT + llm.WITHHELD_SYSTEM_PROMPT
    assert "status: withheld (content_changed)" in calls[2][1] and "unavailable" not in calls[2][1]
    # 状態の名前のすべてに、説明がある
    for state in [*chat.WITHHELD_STATES.values(), chat.WITHHELD_INCOMPLETE, chat.WITHHELD_UNBOUND]:
        assert state in llm.WITHHELD_SYSTEM_PROMPT, state


# --- 基準との照合のほかの、確かめられない状態 ---


def test_a_log_that_lacks_records_of_the_primary_memory_is_not_given(tmp_path):
    """一次記憶のイベントにある判断の行が、判断のログの途中から欠けている（補えない）：判断を渡さない。"""
    folder = tmp_path / "store"
    E.build(folder, sessions=2, turns=3, close_last=False)  # 最後のセッションは、終了の記録が無い
    paths = E.store_paths(folder)
    log = folder / "decisions.jsonl"
    lines = log.read_bytes().splitlines(keepends=True)
    log.write_bytes(b"".join(lines[:-2] + lines[-1:]))  # 異常終了したセッションの、途中の行
    result = E.flow_probe(paths, [E.FLOW_QUESTION], QUERIES)
    assert result["withheld"].get("decisions") in (chat.WITHHELD_INCOMPLETE, "content_changed", "missing_or_truncated"), result["withheld"]
    assert "status: withheld" in result["blocks"]["project decisions"]
    assert "評価の方針" not in result["blocks"]["project decisions"]
    assert "- project decisions:" in result["blocks"][E.FLOW_STATUS]
    assert "decision_extractor" not in roles(result)


def test_layers_whose_location_cannot_be_matched_are_not_given(store):
    """保存先の構成を変えた後（写し先との対応を確かめられない）：対応付けるまで、その層を渡さない。"""
    shutil.move(str(store / "events"), str(store / "moved" / "events"))
    paths = {**E.store_paths(store), "events_dir": store / "moved" / "events"}
    result = E.flow_probe(paths, [E.FLOW_QUESTION], QUERIES)
    assert {"decisions", "pending", "confirmations", "reverts"} <= set(result["withheld"]), result["withheld"]
    assert result["withheld"]["decisions"] == chat.WITHHELD_UNBOUND
    assert "status: withheld (location_not_verified)" in result["blocks"]["project decisions"]
    assert "long-term memory pending" not in result["blocks"]
    assert "\n  confirmation_answer:" not in result["answers"][0] and "\n  revert_approval_input:" not in result["answers"][0]
    # 対応を確かめられた層・対応付けの対象でない層は、渡している
    assert {"working memory", "retrieved memories", "long-term memory state"} <= set(result["blocks"])
