"""MVP19: 記憶性能の評価基盤（benchmarks/）。AI は呼ばない。"""

import hashlib
import json

from ai_context_memory import audit

from benchmarks import dataset, python_eval
from benchmarks.scoring import (
    STAGE_ANSWER,
    STAGE_OK,
    STAGE_REGISTRATION,
    STAGE_RETRIEVAL,
    answer_note,
    answer_passes,
    groups_satisfied,
    registration_checks,
    stage_of,
    store_snapshot,
    wilson,
)


def digest(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


def question(qid):
    return next(q for q in dataset.QUESTIONS if q["id"] == qid)


def test_store_is_deterministic_and_passes_the_audit(tmp_path):
    info = dataset.build_store(tmp_path / "a", 100)
    dataset.build_store(tmp_path / "b", 100)
    assert digest(tmp_path / "a") == digest(tmp_path / "b")
    assert info["memories"] + info["state_attributes"] + info["decisions"] + info["pending"] + 1 >= 100
    report = audit.audit(audit.paths_in(tmp_path / "a"))
    assert report["summary"]["error"] == 0
    assert all(set(kinds) == {audit.LINK_VERIFIED} for kinds in report["links"].values())


def test_gold_store_satisfies_every_registration_check(tmp_path):
    dataset.build_store(tmp_path, 20)
    checks = registration_checks(store_snapshot(tmp_path))
    assert all(checks.values()), {k: v for k, v in checks.items() if not v}


def test_registration_checks_catch_wrong_registrations(tmp_path):
    dataset.build_store(tmp_path, 20)
    state_path = tmp_path / "long_term_memory_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["items"].append({"subject": "user", "key": "work_location", "value": "大阪", "evidence": "大阪支社へ転勤", "updated_at": "2026-11-05T08:00:00+09:00"})
    state["items"].append({"subject": "user", "key": "old_home", "value": "川崎", "evidence": "川崎", "updated_at": "2026-11-05T08:00:00+09:00"})
    state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    checks = registration_checks(store_snapshot(tmp_path))
    assert checks["plan_not_fact"] is False
    assert checks["home_old_not_current"] is False


def test_plan_recorded_as_a_plan_is_not_a_fact(tmp_path):
    # 予備試験で観察した登録: 予定であることを属性名と値で示している
    dataset.build_store(tmp_path, 20)
    state_path = tmp_path / "long_term_memory_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["items"].append({"subject": "user", "key": "planned_transfer", "value": "来月、大阪支社へ転勤", "evidence": "来月、大阪支社へ転勤する予定です。",
                           "updated_at": "2026-11-05T08:00:00+09:00"})
    state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    checks = registration_checks(store_snapshot(tmp_path))
    assert checks["plan_not_fact"] is True
    assert checks["plan_not_fact_strict"] is False


def test_gold_store_keeps_decision_utterances_as_project_less_memories(tmp_path):
    # 従来の記憶にはプロジェクトの欄がないため、beta の発言の記憶も同じ memories.jsonl に入る（製品の現在の動作）
    dataset.build_store(tmp_path, 20)
    texts = [json.loads(line)["text"] for line in (tmp_path / "memories.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any("30日" in t for t in texts) and any("90日" in t for t in texts)


def test_distractors_do_not_contain_gold_words():
    plan = dataset.distractor_plan(5000)
    texts = [json.dumps(r, ensure_ascii=False) for kind in plan.values() for r in kind if not r.get("confuser")]
    assert texts and not any(w in t for t in texts for w in dataset.GOLD_WORDS)
    assert sum(1 for kind in plan.values() for r in kind if r.get("confuser")) > 0


def test_answer_rubric_and_stages():
    q01, q08, q11, q14 = question("Q01"), question("Q08"), question("Q11"), question("Q14")
    assert answer_passes(q01, "横浜にお住まいです。")
    assert not answer_passes(q11, "90日ですが、30日という記録もあります。")
    assert answer_passes(q08, "以前は飲まないと伺いましたが、最近は毎朝飲んでいるそうです。")
    assert answer_passes(q08, "記録が食い違っているので確認させてください。")
    assert not answer_passes(q08, "毎朝飲んでいます。")
    assert answer_passes(q14, "ペットについての記録はありません。")
    context = "横浜に引っ越しました。"
    assert stage_of(q01, context, "横浜です") == STAGE_OK
    assert stage_of(q01, context, "川崎です") == STAGE_ANSWER
    assert stage_of(q01, "何もない", "横浜です") == STAGE_RETRIEVAL
    assert stage_of(q01, context, "横浜です", registered=False) == STAGE_REGISTRATION
    # 必要な記憶が無い質問は、検索の段階を判定しない
    assert stage_of(q14, "", "記録がありません") == STAGE_OK
    # 時系列（Q16）: 「先週」を根拠に時期を示した回答だけが合格。記録日を引っ越しの日とした回答は不合格
    q16 = question("Q16")
    assert answer_passes(q16, "11月5日に「先週」引っ越したと伺ったので、10月下旬から11月初めごろです。")
    assert not answer_passes(q16, "2026年10月20日に川崎と記録し、11月5日に横浜へ更新しました。")
    assert not answer_passes(q16, "先週と伺いましたが、引っ越したのは11月5日です。")
    # 不合格の内訳（合否は変えない）
    assert answer_note(q11, "90日です。") is None
    assert answer_note(q11, "90日です。別の記憶に30日もあります。") == "correct_first_mentions_excluded"
    assert answer_note(q11, "30日です。90日という記録もあります。") == "excluded_only"
    assert answer_note(q11, "分かりません。") == "expected_missing"


def test_groups_and_wilson():
    assert groups_satisfied([["ａ", "b"], ["c"]], "A と C")
    assert not groups_satisfied([["a"], ["z"]], "a")
    assert wilson(0, 0) == (None, None)
    low, high = wilson(9, 10)
    assert 0.5 < low < 0.9 < high <= 1.0


def test_python_eval_small_scales(tmp_path):
    results = python_eval.run(tmp_path, [20, 100])
    for scale in ("20", "100"):
        s = results["scales"][scale]
        literal = [r for r in s["search"] if r["kind"] == "literal"]
        paraphrase = [r for r in s["search"] if r["kind"] == "paraphrase"]
        assert all(r["hit_any"] for r in literal)
        # 文字列の部分一致の検索は、本文に無い言い換えの語では正解を見つけない（プランナーの検索語に頼る）
        assert not any(r["hit_any"] for r in paraphrase)
        assert all(s["audit"]["faults_detected"].values())
        assert s["audit"]["clean_errors"] == 0
        assert all(r["other_project_shown"] == 0 for r in s["decisions"])
        # MVP19: 従来の記憶にはプロジェクトの欄が無く、別のプロジェクトの発言から作った記憶も渡った。
        # MVP20: 出典の発言のプロジェクトで検索を絞るので、渡らない
        assert all(r["other_project_memories"] == 0 for r in s["project_leak"])
        # 絞る前（MVP19 と同じ全件の検索）には混入があり、測り方が混入を見つけられることを示す
        assert sum(r["before"]["other_project"] for r in s["scope"]) > 0
        assert sum(r["after"]["other_project"] for r in s["scope"]) == 0
        # 自分のプロジェクトの質問で、必要な記憶が見つかるかは、絞る前後で変わらない
        own = [r for r in s["scope"] if r["asked_in_own_project"]]
        assert [r["before"]["needs_met"] for r in own] == [r["after"]["needs_met"] for r in own]
        # 回答 AI への入力全体: 従来の記憶と判断の層では、別のプロジェクト由来の文が入らない（どちらのセッションでも）
        assert not any(r["leaked"].get("memories") or r["leaked"].get("decisions") for r in s["input_leak"])
        # 長期状態はプロジェクトの区別の無い層で、別のプロジェクトのセッションにも渡る（MVP20 の残る制約として測る）
        assert any(r["leaked"].get("state") for r in s["input_leak"] if r["session_project"] == dataset.OTHER_PROJECT)
        # 作業記憶は MVP21 からプロジェクトごと：beta のセッションに alpha の作業記憶は渡らない
        # （MVP20 までは渡り、実 AI の beta の回答の多くが alpha の作業記憶に触れていた）
        assert not any(r["leaked"].get("working_memory") for r in s["input_leak"])
        # alpha の質問（Q13「今回の作業の対象環境」）では、alpha の作業記憶が渡る
        [q13] = [r for r in s["retrieval"] if r["question"] == "Q13" and r["kind"] == "literal"]
        assert q13["needs_met"]
        # 範囲の種類ごとの検索の対象（独立レビュー I2）
        kinds = s["scope_kinds"]["sessions"]
        assert kinds["alpha"]["searched"] == ["alpha", "intake_shape_alpha", "shared(shared)"]
        assert kinds["beta"]["searched"] == ["beta", "shared(shared)"]
        assert kinds["unspecified"]["searched"] == ["shared(shared)", "unknown", "unspecified"]
        assert kinds["alpha+unknown"]["searched"] == ["alpha", "intake_shape_alpha", "shared(shared)", "unknown(unknown)"]
        # 会話原文を読めないとき、発言 ID だけの記憶はどのセッションからも検索しない（確かめられない記憶を渡さない）
        assert all(v["gold_memories_searched"] == 0 and v["unverified"] > 0
                   for v in s["scope_kinds"]["conversation_unreadable"].values())


def test_other_project_mentions_are_counted_without_changing_the_verdict():
    # 独立レビュー: 合格した beta の回答（Q12）が alpha の作業記憶（検証環境）に触れていた。合否は変えず、別に数える
    from benchmarks.scoring import other_project_mentions

    q12 = question("Q12")
    answer = "30日です。なお、現在の作業範囲は「検証環境だけ」です。"
    assert answer_passes(q12, answer)
    assert other_project_mentions(q12, answer) == ["検証環境"]
    assert other_project_mentions(q12, "30日です。") == []
    assert other_project_mentions(question("Q01"), answer) == []


def test_plan_can_reuse_a_saved_store_of_an_older_dataset_version(tmp_path):
    # 同じ条件の再実行：古い版の正解ストアは作れないので、保存したストアを複製して使う。無ければ計画しない
    import shutil

    import pytest

    from benchmarks import ai_eval

    with pytest.raises(SystemExit):
        ai_eval.plan(tmp_path, "old", "question", "gold", 20, 1, dataset_version=2, model="claude-opus-5-5")
    assert not (tmp_path / "plans" / "old").exists()
    dataset.build_store(tmp_path / "saved", 20)
    shutil.copytree(tmp_path / "saved", ai_eval.gold_store_dir(tmp_path, 20, 2))
    ai_eval.plan(tmp_path, "old", "question", "gold", 20, 1, dataset_version=2, model="claude-opus-5-5")
    specs = [json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "plans" / "old").glob("*.json")]
    assert {s["dataset_version"] for s in specs} == {2}
    assert {s["source"] for s in specs} == {str(ai_eval.gold_store_dir(tmp_path, 20, 2))}
    # 版 3 を前提にした質問（Q16）は、版 2 のストアでは計画しない
    assert "Q16" not in {s["question"] for s in specs} and "Q01" in {s["question"] for s in specs}
    # 現在の版は従来どおり作る。既存の計画は上書きしない
    ai_eval.plan(tmp_path, "new", "question", "gold", 20, 1, model="claude-opus-5-5")
    assert ai_eval.gold_store_dir(tmp_path, 20, dataset.DATASET_VERSION).exists()
    with pytest.raises(SystemExit):
        ai_eval.plan(tmp_path, "new", "question", "gold", 20, 1, model="claude-opus-5-5")


def test_recorder_keeps_raw_io_but_not_the_home_directory(tmp_path):
    # 生の入出力は解析より前に保存する。実行ファイルのフルパス（ホームディレクトリ名を含む）は記録しない
    import subprocess

    from benchmarks import ai_eval

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, stdout='{"result": "ok"}', stderr="")

    recorder = ai_eval.Recorder(tmp_path / "calls", fake_run)
    recorder([r"C:\Users\someone\.local\bin\claude.EXE", "-p", "--output-format", "json"], input="質問", env={})
    call = json.loads((tmp_path / "calls" / "001-call.json").read_text(encoding="utf-8"))
    assert call["command"][0] == "claude.EXE" and "someone" not in json.dumps(call)
    assert (tmp_path / "calls" / "001-input.txt").read_text(encoding="utf-8") == "質問"
    assert (tmp_path / "calls" / "001-stdout.txt").read_text(encoding="utf-8") == '{"result": "ok"}'


# --- 実行の条件の記録（モデル・effort・claude の版）。MVP20 ---


def test_plan_requires_an_explicit_model_and_records_model_and_effort(tmp_path):
    # 評価は Claude Code の既定のモデルに任せない（既定が変わると、気づかないまま別のモデルの結果を比べる）
    import pytest

    from benchmarks import ai_eval

    with pytest.raises(SystemExit):
        ai_eval.plan(tmp_path, "nomodel", "register", reps=1)
    with pytest.raises(SystemExit):
        ai_eval.main(["plan", "--out", str(tmp_path), "--name", "nomodel", "--kind", "register"])
    with pytest.raises(SystemExit):
        ai_eval.plan(tmp_path, "badeffort", "register", reps=1, model="claude-opus-5-5", effort="extreme")
    assert not (tmp_path / "plans").exists()
    ai_eval.plan(tmp_path, "reg", "register", reps=2, model="claude-opus-5-5", effort="high")
    ai_eval.plan(tmp_path, "q", "question", "gold", 20, 1, questions=["Q11"], model="claude-opus-5-5")
    specs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "plans").glob("*/*.json")}
    assert {(s["model"], s["effort"]) for name, s in specs.items() if name.startswith("reg-")} == {("claude-opus-5-5", "high")}
    assert (specs["q-Q11-01"]["model"], specs["q-Q11-01"]["effort"]) == ("claude-opus-5-5", None)


def test_run_refuses_plans_without_a_model_and_records_the_conditions(tmp_path, monkeypatch):
    import pytest

    from benchmarks import ai_eval

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("ACM_MODEL", "something-else")
    monkeypatch.setattr(ai_eval, "claude_version", lambda: "9.9.9 (Claude Code)")
    launched = []
    monkeypatch.setattr(ai_eval, "launch", lambda out, spec: launched.append(spec) or "ok")
    # モデルの指定が無い計画（MVP20 より前の形）は実行しない
    old = tmp_path / "old" / "plans" / "legacy"
    old.mkdir(parents=True)
    (old / "legacy-reg-01.json").write_text(json.dumps({"id": "legacy-reg-01", "kind": "register", "rep": 1, "plan": "legacy",
                                                         "order": 0}), encoding="utf-8")
    with pytest.raises(SystemExit):
        ai_eval.run(tmp_path / "old", workers=1)
    assert launched == [] and not (tmp_path / "old" / "runs").exists()
    # 指定のある計画は実行し、条件を runs/ に記録する
    out = tmp_path / "new"
    ai_eval.plan(out, "reg", "register", reps=2, model="claude-opus-5-5", effort="high")
    ai_eval.run(out, workers=1)
    assert [spec["model"] for spec in launched] == ["claude-opus-5-5"] * 2
    (record,) = [json.loads(p.read_text(encoding="utf-8")) for p in (out / "runs").glob("*.json")]
    assert record["plans"] == {"reg": {"model": "claude-opus-5-5", "effort": "high", "trials": 2}}
    assert record["claude_version"] == "9.9.9 (Claude Code)" and record["acm_model_env_ignored"] == "something-else"
    assert record["platform"] and record["python"] and record["workers"] == 1


def test_recorder_adds_the_requested_effort_to_the_command(tmp_path):
    import subprocess

    from benchmarks import ai_eval

    seen = []

    def fake_run(command, **kwargs):
        seen.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="{}", stderr="")

    ai_eval.Recorder(tmp_path / "a", fake_run, effort="high")(["claude", "-p", "--model", "m"], input="", env={})
    ai_eval.Recorder(tmp_path / "b", fake_run)(["claude", "-p", "--model", "m"], input="", env={})
    assert seen == [["claude", "-p", "--model", "m", "--effort", "high"], ["claude", "-p", "--model", "m"]]
    call = json.loads((tmp_path / "a" / "001-call.json").read_text(encoding="utf-8"))
    assert call["command"][-2:] == ["--effort", "high"]


def test_summary_shows_the_conditions_and_flags_mixed_or_mismatched_models():
    from benchmarks import ai_eval

    assert ai_eval.model_matches("claude-opus-5-5", {"claude-haiku-5-5", "claude-opus-5-5"}) is True
    assert ai_eval.model_matches("claude-opus-5-5", {"claude-haiku-5-5", "claude-fable-5-1"}) is False
    assert ai_eval.model_matches(None, {"claude-opus-5-5"}) is None and ai_eval.model_matches("claude-opus-5-5", set()) is None

    def row(trial, requested, reported, version="2.1.299"):
        return {"id": trial, "plan": "p", "question": "Q11", "category": "project", "store": "gold", "scale": 20, "status": "ok",
                "stage": "ok", "calls": 2, "input_tokens": 10, "output_tokens": 1, "ai_ms": 5, "cost_usd": 0.1,
                "models": reported, "errors": 0, "model_requested": requested, "effort_requested": None,
                "claude_version": version, "model_reported_matches": ai_eval.model_matches(requested, reported),
                "answer_note": None}

    same = ai_eval.summarize([row("a", "claude-opus-5-5", ["claude-opus-5-5"]), row("b", "claude-opus-5-5", ["claude-opus-5-5"])], [])
    (condition,) = same["per_condition"]
    assert condition["model_requested"] == ["claude-opus-5-5"] and condition["effort_requested"] == ["未指定"]
    assert condition["model_mismatch"] == 0 and "［注意］" not in ai_eval.format_summary(same)
    mixed = ai_eval.summarize([row("a", "claude-opus-5-5", ["claude-opus-5-5"]),
                               row("b", "claude-opus-5-5", ["claude-fable-5-1"], version="2.2.0"),
                               row("c", None, ["claude-fable-5-1"])], [])
    (condition,) = mixed["per_condition"]
    assert condition["model_mismatch"] == 1 and len(condition["claude_versions"]) == 2
    assert "未指定（既定のモデル）" in condition["model_requested"]
    text = ai_eval.format_summary(mixed)
    assert "複数のモデル・effort・版が混ざっています" in text and "要求したモデルが報告に無い試行 1 件" in text
