"""初期学習の先行調査（benchmarks/bootstrap_eval.py）の試験。AI は呼ばない。"""

import json
import subprocess

import pytest

from benchmarks import bootstrap_eval as b

GOLD = """# 忘れないAI：このプロジェクトの判断の記録（読み取り専用）
取得結果: 成功（complete）

## 現在有効な判断（2 件中 2 件）
- d001 「記憶の意味の判断はAIが行い、保存と状態遷移の確定はPythonが行う。」
  理由: 「AIの誤りで記憶が壊れるため」 / 根拠の発言: 「…」
- d002 「プロジェクトは利用者が明示的に指定する。」
  理由: 「別のプロジェクトの方針が当てはめられるため」 / 根拠の発言: 「…」

## 確認待ちの変更（0 件中 0 件）— 確定していません
- なし
"""

DOC = """# 設計

## 方針

記憶の意味の判断はAIが行い、保存と状態遷移の確定はPythonが行う。

鍵は api_key = "abcdefghijklmnopqrstu" に置いた。

作業場所は C:\\Users\\someone\\work です。

d002 の扱いは変えない。

## 理由

AIの誤りで記憶が壊れるため、確定は Python に任せる。
"""


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "repo"
    path.mkdir()

    def run(*args):
        subprocess.run(["git", *args], cwd=path, check=True, capture_output=True)

    run("init", "-q")
    run("config", "user.email", "t@example.invalid")
    run("config", "user.name", "t")
    (path / "README.md").write_text(DOC, encoding="utf-8")
    (path / "notes.txt").write_text("対象外", encoding="utf-8")
    run("add", ".")
    run("commit", "-q", "-m", "最初の版\n\n確定は Python に任せる方針にした。")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, check=True).stdout.strip()
    gold = tmp_path / "gold.txt"
    gold.write_text(GOLD, encoding="utf-8")
    return path, commit, gold


def test_load_gold_reads_only_active_decisions(tmp_path):
    path = tmp_path / "gold.txt"
    path.write_text(GOLD, encoding="utf-8")
    gold = b.load_gold(path)
    assert [g["id"] for g in gold] == ["d001", "d002"]
    assert gold[0]["reason"] == "AIの誤りで記憶が壊れるため"


def test_corpus_is_read_from_git_sanitized_and_marks_copies(repo, tmp_path):
    path, commit, gold = repo
    (path / "README.md").write_text("作業ツリーだけの変更", encoding="utf-8")  # 素材はコミットから読む
    corpus = b.build_corpus(path, commit, tmp_path / "out", gold)
    assert corpus["repo_commit"] == commit
    assert [f["path"] for f in corpus["files"]] == ["README.md"]
    file_chunks = [c for c in corpus["chunks"] if c["source"] == "file"]
    text = "\n".join(line for c in file_chunks for line in c["lines"])
    assert "作業ツリーだけ" not in text
    assert "abcdefghijklmnopqrstu" not in text and "[redacted: secret-like line]" in text
    assert "someone" not in text and "C:\\Users\\<user>" in text
    assert corpus["sanitized"] == {"secret_lines": 1, "home_dirs": 1}
    rules = {(c["rule"], tuple(c["gold"])) for c in corpus["copies"]}
    assert ("statement", ("d001",)) in rules and ("decision_id", ()) in rules
    commits = [c for c in corpus["chunks"] if c["source"] == "commits"]
    assert commits and commits[0]["owners"][0] == commit


def test_no_copies_blanks_the_copied_lines_but_keeps_numbers(repo, tmp_path):
    path, commit, gold = repo
    corpus = b.build_corpus(path, commit, tmp_path / "out", gold)
    chunk = next(c for c in corpus["chunks"] if c["source"] == "file" and c["excluded_lines"])
    full = b.chunk_text(chunk, "all")
    blank = b.chunk_text(chunk, "no-copies")
    assert "保存と状態遷移の確定はPython" in full and "保存と状態遷移の確定はPython" not in blank
    assert "d002" not in blank
    assert full.count("\n") == blank.count("\n")


def test_large_sections_are_split(monkeypatch):
    monkeypatch.setattr(b, "CHUNK_CHARS", 50)
    lines = ["# 見出し"] + [f"段落 {i} の本文です。" if i % 3 else "" for i in range(30)]
    pieces = b.pieces(lines)
    assert pieces[0][0] == 1 and pieces[-1][1] == len(lines)
    assert all(sum(len(lines[n - 1]) + 1 for n in range(s, e + 1)) <= 50 + 20 for s, e in pieces)
    assert all(pieces[i][1] + 1 == pieces[i + 1][0] for i in range(len(pieces) - 1))


def test_citations_are_checked_against_the_source(repo, tmp_path):
    path, commit, gold = repo
    corpus = b.build_corpus(path, commit, tmp_path / "out", gold)
    chunk = next(c for c in corpus["chunks"] if c["source"] == "file")
    line = next(n for n, text in enumerate(chunk["lines"], chunk["line_start"]) if "確定は Python に任せる" in text)
    item = {"statement": "確定は Python", "reason": None, "kind": "explicit_decision", "status": "current",
            "evidence": [{"line_start": line, "line_end": line, "quote": "確定は Python に任せる"}]}
    assert b.validate(item, chunk, "all")["valid"]
    bad = dict(item, evidence=[{"line_start": line, "line_end": line, "quote": "書いていない文"}])
    assert b.validate(bad, chunk, "all")["problems"] == ["根拠の引用を確かめられない"]
    outside = dict(item, evidence=[{"line_start": 999, "line_end": 999, "quote": "確定"}])
    assert b.validate(outside, chunk, "all")["evidence"][0]["problem"] == "範囲外の行"
    copied = next(n for n, text in enumerate(chunk["lines"], chunk["line_start"]) if "保存と状態遷移" in text)
    quoting_copy = dict(item, evidence=[{"line_start": copied, "line_end": copied, "quote": "保存と状態遷移"}])
    assert b.validate(quoting_copy, chunk, "all")["valid"]
    assert b.validate(quoting_copy, chunk, "no-copies")["evidence"][0]["problem"] == "除いた行"
    unreasoned = dict(item, reason="推測した理由", reason_evidence=[])
    assert "理由の引用を確かめられない" in b.validate(unreasoned, chunk, "all")["problems"]
    commits = next(c for c in corpus["chunks"] if c["source"] == "commits")
    n = next(i for i, text in enumerate(commits["lines"], 1) if "方針にした" in text)
    cited = b.check_citations([{"line_start": n, "line_end": n, "quote": "方針にした"}], commits, "all")
    assert cited[0]["valid"] and cited[0]["commit"] == commit


def test_extract_resumes_and_records_without_calling_ai(repo, tmp_path, monkeypatch):
    path, commit, gold = repo
    out = tmp_path / "out"
    b.build_corpus(path, commit, out, gold)
    calls = []

    def fake_call(folder, system_prompt, prompt, role, model, effort, cwd):
        calls.append((role, model, effort, prompt))
        return "```json\n[]\n```", {"usage": {"input_tokens": 10, "output_tokens": 2}}

    monkeypatch.setattr(b, "call_claude", fake_call)
    monkeypatch.setattr(b.ai_eval, "claude_version", lambda: "test")
    b.extract(out, "no-copies", "claude-test", "high", workers=1)
    first = len(calls)
    assert first >= 2 and all(c[1:3] == ("claude-test", "high") for c in calls)
    assert all("保存と状態遷移の確定はPython" not in c[3] for c in calls)
    b.extract(out, "no-copies", "claude-test", "high", workers=1)
    assert len(calls) == first  # 終わった区切りは飛ばす
    summary = b.summarize(out, "no-copies")
    assert summary["status"] == {"ok": first} and summary["extract_usage"]["input_tokens"] == 10 * first


def test_extract_refuses_api_keys_and_no_copies_without_gold(repo, tmp_path, monkeypatch):
    path, commit, _ = repo
    out = tmp_path / "out"
    b.build_corpus(path, commit, out)
    with pytest.raises(SystemExit, match="no-copies"):
        b.extract(out, "no-copies", "m")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    with pytest.raises(SystemExit, match="API キー"):
        b.extract(out, "all", "m")


def test_judge_sees_only_statements_and_reasons(repo, tmp_path, monkeypatch):
    path, commit, gold = repo
    out = tmp_path / "out"
    corpus = b.build_corpus(path, commit, out, gold)
    chunk = corpus["chunks"][0]
    folder = out / "all" / "chunks" / chunk["id"]
    folder.mkdir(parents=True)
    candidate = {"statement": "確定は Python が行う", "reason": "壊れるため", "kind": "explicit_decision", "status": "current",
                 "valid": True, "chunk": chunk["id"], "evidence": [{"quote": "原文の引用"}]}
    (folder / "result.json").write_text(json.dumps({"chunk": chunk["id"], "status": "ok", "candidates": [candidate]}), encoding="utf-8")
    prompts = []

    def fake_call(folder, system_prompt, prompt, role, model, effort, cwd):
        prompts.append(prompt)
        return json.dumps({"matches": [1], "reason": "partial", "note": "-"}), {"usage": {"input_tokens": 5}}

    monkeypatch.setattr(b, "call_claude", fake_call)
    rows = b.judge(out, "all", gold, "m")
    assert [r["gold"] for r in rows] == ["d001", "d002"]
    assert all("原文の引用" not in p for p in prompts)
    summary = b.summarize(out, "all")
    assert summary["judge"]["found"] == 2 and summary["judge"]["found_explicit"] == 2


def test_parallel_calls_are_recorded_separately(tmp_path, monkeypatch):
    """並列の呼び出しの記録が混ざらず、effort と作業ディレクトリが付き、subprocess.run そのものは変えない。"""
    import threading

    from ai_context_memory import llm

    seen = []
    barrier = threading.Barrier(2)

    class Completed:
        returncode = 0
        stderr = ""

        def __init__(self, prompt):
            self.stdout = json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": prompt,
                                      "usage": {"input_tokens": 1, "output_tokens": 1}})

    def fake_run(command, **kwargs):
        barrier.wait(timeout=10)
        seen.append((command, kwargs.get("cwd"), "ANTHROPIC_API_KEY" in kwargs["env"]))
        return Completed(kwargs["input"])

    original = subprocess.run
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(llm.shutil, "which", lambda name: "claude")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    results = {}

    def one(name):
        results[name] = b.call_claude(tmp_path / name, "system", f"prompt-{name}", "r", "m", "high", tmp_path)

    with b.routed_llm():
        assert isinstance(llm.subprocess, b._ThreadRouter)
        threads = [threading.Thread(target=one, args=(n,)) for n in ("a", "b")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert llm.subprocess is subprocess
    assert subprocess.run is fake_run and original is not fake_run
    assert results["a"][0] == "prompt-a" and results["b"][0] == "prompt-b"
    for name in ("a", "b"):
        assert (tmp_path / name / "001-input.txt").read_text(encoding="utf-8") == f"prompt-{name}"
        assert not (tmp_path / name / "002-input.txt").exists()
    assert all("--effort" in c and c[c.index("--effort") + 1] == "high" for c, _, _ in seen)
    assert all(cwd == tmp_path and not has_key for _, cwd, has_key in seen)
