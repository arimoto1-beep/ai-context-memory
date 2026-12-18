"""MVP19: 記憶の点検（audit.py）。AI を呼ばない、読み取り専用の点検。"""

import hashlib
import io
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from ai_context_memory import audit
from ai_context_memory.chat import ChatSession

from test_sources import APPLE_TEXT, PEAR_TEXT, TURNS, FakeLLM, decision_candidate, paths, raw_lines, run_cli, talk  # noqa: F401

NOW = datetime.now().astimezone()


def data_dir(paths):
    return paths["history_path"].parent


def run_audit(paths, **kwargs):
    return audit.audit(audit.paths_in(data_dir(paths)), now=kwargs.pop("now", NOW), **kwargs)


def checks(report, severity=None):
    return [(f["check"], f["target"]) for f in report["findings"] if severity is None or f["severity"] == severity]


def write_lines(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def tree_hashes(root):
    return {
        str(p.relative_to(root)): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
        for p in sorted(Path(root).rglob("*"))
        if p.is_file()
    }


# --- 正常な記録 ---


def test_linked_memories_are_verified_by_utterance_id(paths):
    talk(paths)
    report = run_audit(paths)
    assert report["summary"]["error"] == 0
    for layer in ("memories", "memory_history", "memory_state", "memory_pending", "working_memory_history", "working_memory", "decisions"):
        assert report["links"][layer] == {audit.LINK_VERIFIED: 1}, layer
    assert report["counts"]["conversation"]["current_lines"] == 4
    assert report["counts"]["conversation"]["legacy_lines"] == 0
    # 一時的な判断（時期の表現あり）は経過日数を報告するだけ
    assert ("temporary_decision", "decisions.d001") in checks(report, audit.SEVERITY_INFO)
    assert report["unverified"] == list(audit.UNVERIFIED)


def test_audit_is_read_only_and_creates_nothing(paths, tmp_path):
    talk(paths)
    before = tree_hashes(tmp_path)
    out = io.StringIO()
    audit.main(["--data-dir", str(data_dir(paths)), "--json"], out=out)
    audit.main(["--data-dir", str(data_dir(paths))], out=io.StringIO())
    assert tree_hashes(tmp_path) == before
    assert json.loads(out.getvalue())["summary"]["error"] == 0


def test_audit_does_not_import_ai_or_chat():
    code = (
        "import sys, ai_context_memory.audit; "
        "print(sorted(m for m in sys.modules if m.startswith('ai_context_memory')))"
    )
    src = Path(__file__).resolve().parents[1] / "src"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=src, check=True)
    modules = result.stdout
    assert "ai_context_memory.llm" not in modules and "ai_context_memory.chat" not in modules


# --- 根拠の不整合 ---


def test_dangling_and_mismatched_references_are_errors(paths):
    talk(paths)
    rows = raw_lines(paths["memory_path"])
    rows.append({**rows[0], "utterance_id": "nosuch.0001"})
    rows.append({**rows[0], "text": "別の記憶", "evidence": "言っていない文"})
    write_lines(paths["memory_path"], rows)
    report = run_audit(paths)
    assert report["links"]["memories"] == {audit.LINK_VERIFIED: 1, audit.LINK_DANGLING: 1, audit.LINK_MISMATCH: 1}
    assert ("source", "memories:2") in checks(report, audit.SEVERITY_ERROR)
    assert ("source", "memories:3") in checks(report, audit.SEVERITY_ERROR)
    assert audit.main(["--data-dir", str(data_dir(paths))], out=io.StringIO()) == 1


def test_reference_to_an_assistant_line_is_an_error(paths):
    talk(paths)
    assistant_id = raw_lines(paths["history_path"])[1]["id"]
    rows = raw_lines(paths["memory_path"])
    rows[0]["utterance_id"] = assistant_id
    rows[0]["evidence"] = "応答です"
    write_lines(paths["memory_path"], rows)
    report = run_audit(paths)
    assert any("利用者の発言ではありません" in f["detail"] for f in report["findings"])


def test_project_mismatch_between_decision_and_utterance(paths):
    talk(paths)
    lines = raw_lines(paths["history_path"])
    lines[0]["project"] = "beta"
    lines[1]["project"] = "beta"
    write_lines(paths["history_path"], lines)
    report = run_audit(paths)
    errors = checks(report, audit.SEVERITY_ERROR)
    assert ("project_mixing", "decisions.d001") in errors
    # 1つのセッションに alpha と beta が混ざっている
    assert any(c == "project_mixing" and t == lines[0]["session_id"] for c, t in errors)


def test_duplicate_utterance_ids_and_order_problems(paths):
    talk(paths)
    lines = raw_lines(paths["history_path"])
    write_lines(paths["history_path"], lines + [lines[0]])
    report = run_audit(paths)
    assert ("conversation_ids", lines[0]["id"]) in checks(report, audit.SEVERITY_ERROR)
    assert ("conversation_order", lines[0]["session_id"]) in checks(report, audit.SEVERITY_WARNING)


def test_sequence_gap_is_reported(paths):
    talk(paths)
    lines = raw_lines(paths["history_path"])
    write_lines(paths["history_path"], [lines[0], lines[1], lines[3]])
    report = run_audit(paths)
    assert any(f["check"] == "conversation_order" and "欠番" in f["detail"] for f in report["findings"])


# --- 古い形式 ---


def test_legacy_memories_get_candidates_but_nothing_is_confirmed(paths):
    folder = data_dir(paths)
    folder.mkdir(parents=True)
    write_lines(
        paths["history_path"],
        [
            {"role": "user", "content": "梨が好きです。"},
            {"role": "assistant", "content": "梨が好きです。"},
            {"role": "user", "content": "犬を飼っています。"},
            {"role": "user", "content": "犬を飼っています。"},
        ],
    )
    write_lines(
        paths["memory_path"],
        [
            {"text": "梨が好き", "origin": "user", "evidence": "梨が好きです。"},
            {"text": "犬を飼う", "origin": "user", "evidence": "犬を飼っています。"},
            {"text": "猫", "origin": "user", "evidence": "猫がいます。"},
        ],
    )
    before = tree_hashes(folder)
    report = run_audit(paths)
    assert report["links"]["memories"] == {"legacy_unique": 1, "legacy_same_text": 1, "legacy_none": 1}
    assert ("source", "memories:3") in checks(report, audit.SEVERITY_WARNING)
    assert report["summary"]["error"] == 0
    assert tree_hashes(folder) == before


# --- 重複・壊れたログ ---


def test_exact_duplicates_are_reported(paths):
    talk(paths)
    rows = raw_lines(paths["memory_path"])
    write_lines(paths["memory_path"], rows + rows)
    report = run_audit(paths)
    assert ("duplicate", "memories:1") in checks(report, audit.SEVERITY_WARNING)


def test_duplicate_active_decisions_are_reported(paths):
    same = decision_candidate(statement="APIは非公開にする", evidence="APIは非公開にします。")
    talk(paths, turns=[{"decisions": [same]}], texts=("APIは非公開にします。",))
    # 抽出の重複検出を通らない形（別の起動で同じ文が登録された状態）をログに直接作る
    log = paths["decision_path"]
    rows = raw_lines(log)
    copy = json.loads(json.dumps(rows[0]))
    copy["events"][0]["decision_id"] = "d002"
    copy["events"][0]["change_id"] = "dc002"
    write_lines(log, rows + [copy])
    report = run_audit(paths)
    assert ("duplicate", "decisions[alpha]") in checks(report, audit.SEVERITY_WARNING)


def test_broken_lines_and_unreadable_decisions_are_reported(paths):
    talk(paths)
    with open(paths["memory_history_path"], "a", encoding="utf-8") as f:
        f.write("{broken\n")
    with open(paths["working_memory_history_path"], "a", encoding="utf-8") as f:
        f.write('{"operation": "add"')  # 改行なしの末尾
    paths["decision_path"].write_text("not json\n", encoding="utf-8")
    report = run_audit(paths)
    errors = checks(report, audit.SEVERITY_ERROR)
    assert any(c == "log_integrity" and t.startswith("memory_history:") for c, t in errors)
    assert ("log_integrity", "decisions") in errors
    assert report["files"]["decisions"]["status"] == "unreadable"
    assert ("log_integrity", "working_memory_history") in checks(report)
    assert any("読めない状態" in f["detail"] for f in report["findings"])


def test_invalid_current_state_file_is_reported(paths):
    talk(paths)
    paths["memory_state_path"].write_text('{"items": [{"subject": "user"}]}', encoding="utf-8")
    report = run_audit(paths)
    assert report["files"]["memory_state"]["status"] == "invalid"
    assert ("log_integrity", "memory_state") in checks(report, audit.SEVERITY_ERROR)


# --- 長く残る確認待ち・一時的な判断 ---


def test_stale_pending_items_are_reported_by_age(paths):
    first = decision_candidate(statement="共通処理は utils に置く", evidence="共通処理は utils に置きます。")
    end = decision_candidate(
        operation="end", evidence="共通処理を utils に置くのはやめます。", target_decision_id="d001", end_evidence="やめます"
    )
    talk(
        paths,
        turns=[{"structured": TURNS[0]["structured"], "decisions": [first]}, {**TURNS[1], "decisions": [end]}],
        texts=("私の好きな果物は梨です。共通処理は utils に置きます。", APPLE_TEXT + "共通処理を utils に置くのはやめます。"),
    )
    assert run_audit(paths)["summary"]["warning"] == 0
    later = run_audit(paths, now=NOW + timedelta(days=30))
    stale = [t for c, t in checks(later, audit.SEVERITY_WARNING) if c == "stale_pending"]
    assert "decisions.dp001" in stale
    assert "memory_pending.p001" in stale
    assert run_audit(paths, now=NOW + timedelta(days=30), stale_days=60)["summary"]["warning"] == 0


def test_project_filter_limits_decision_checks(paths):
    talk(paths)
    report = run_audit(paths, project="other")
    assert "decisions" not in report["links"]
    assert report["counts"]["decisions"] == {}


def test_cli_requires_an_explicit_data_dir(tmp_path, capsys):
    with pytest.raises(SystemExit):
        audit.main([])
    with pytest.raises(SystemExit):
        audit.main(["--data-dir", str(tmp_path / "none")])
    with pytest.raises(SystemExit):
        audit.main(["--data-dir", str(tmp_path), "--now", "2026-12-01T10:00:00"])
    out = io.StringIO()
    assert audit.main(["--data-dir", str(tmp_path)], out=out) == 0
    assert "記憶は変更していません" in out.getvalue()


# --- 取り消し・再確認の後の出典 ---


class ConfirmingLLM(FakeLLM):
    """確認の判断AIの出力を順に返す（会話の抽出は FakeLLM と同じ）。"""

    def __init__(self, judgments):
        super().__init__([])
        self.judgments = list(judgments)

    def judge_confirmation(self, pending, current, question, answer):
        return self.judgments.pop(0)


def judged_replace(pending_id):
    return json.dumps(
        {
            "pending_id": pending_id,
            "answers_question": True,
            "old_value_status": "ended",
            "new_statement_status": "stands",
            "outcome": "replace",
            "answer_evidence": "いいえ",
            "reason": "判断理由です。",
        },
        ensure_ascii=False,
    )


def state_source(paths):
    """現在の長期状態 favorite_fruit の値と、点検が求めた根拠の発言の本文。"""
    from ai_context_memory.structured_memory import load_memory_pending, load_memory_state

    [item] = load_memory_state(paths["memory_state_path"])
    return item["value"], {p["id"]: p.get("utterance_id") for p in load_memory_pending(paths["memory_pending_path"])}


def test_sources_stay_consistent_after_revert_and_reconfirmation(paths):
    # 梨（1ターン目の発言）→ りんごの保留 p001（2ターン目の発言）を確認で確定 → 取り消し → 作り直した p002 を再確認 → 取り消し
    talk(paths)
    lines = raw_lines(paths["history_path"])
    pear_id, apple_id = lines[0]["id"], lines[2]["id"]
    steps = [
        (["/confirm p001", "いいえ", "y"], [judged_replace("p001")], "りんご"),
        (["/revert c001", "y"], [], "梨"),
        (["/confirm p002", "いいえ", "y"], [judged_replace("p002")], "りんご"),
        (["/revert c002", "y"], [], "梨"),
    ]
    for inputs, judgments, value in steps:
        run_cli(ChatSession(ConfirmingLLM(judgments), **paths, project="alpha"), [*inputs, "exit"])
        current, pending_sources = state_source(paths)
        assert current == value
        # 作り直した保留は、元の発言の ID を引き継ぐ（新しい発言 ID を作らない）
        assert set(pending_sources.values()) == {apple_id}
        report = run_audit(paths)
        assert report["summary"]["error"] == 0, report["findings"]
        assert report["links"]["memory_state"] == {audit.LINK_VERIFIED: 1}
        assert set(report["links"]["memory_history"]) == {audit.LINK_VERIFIED}
    # 発言 ID は、取り消し・再確認で書いた行を含めて重複しない
    ids = [l["id"] for l in raw_lines(paths["history_path"])]
    assert len(ids) == len(set(ids))
    assert pear_id in ids and apple_id in ids


def test_current_value_restored_by_revert_is_not_attributed_to_the_reverted_change(paths):
    # 変更履歴だけを作り、取り消した確認のイベントが現在値の根拠にされないことを確かめる
    talk(paths, turns=[{}, {}], texts=("梨が好きです。", "やっぱり梨です。"))
    first, second = [l for l in raw_lines(paths["history_path"]) if l["speaker"] == "user"]
    write_lines(paths["memory_history_path"], [
        {"operation": "add", "subject": "user", "key": "fruit", "value": "梨", "evidence": "梨が好きです。",
         "utterance_id": first["id"], "timestamp": "2026-12-16T10:00:00+09:00"},
        {"operation": "replace", "subject": "user", "key": "fruit", "old_value": "梨", "value": "柿",
         "evidence": "梨が好きです。", "pending_id": "p001", "confirmation_id": "c001", "timestamp": "2026-12-16T10:01:00+09:00"},
        {"operation": "replace", "subject": "user", "key": "fruit", "old_value": "柿", "value": "梨",
         "evidence": "やっぱり梨です。", "pending_id": "p002", "confirmation_id": "c002", "timestamp": "2026-12-16T10:02:00+09:00"},
        {"operation": "revert", "subject": "user", "key": "fruit", "old_value": "梨", "value": "柿",
         "reverted_confirmation_id": "c002", "timestamp": "2026-12-16T10:03:00+09:00"},
        {"operation": "revert", "subject": "user", "key": "fruit", "old_value": "柿", "value": "梨",
         "reverted_confirmation_id": "c001", "timestamp": "2026-12-16T10:04:00+09:00"},
    ])
    paths["memory_state_path"].write_text(json.dumps({"items": [
        {"subject": "user", "key": "fruit", "value": "梨", "evidence": "梨が好きです。", "updated_at": "2026-12-16T10:04:00+09:00"}
    ]}, ensure_ascii=False), encoding="utf-8")
    report = run_audit(paths)
    assert report["links"]["memory_state"] == {audit.LINK_VERIFIED: 1}
    assert not [f for f in report["findings"] if f["target"].startswith("memory_state")
                and f["severity"] == audit.SEVERITY_ERROR]


def test_memory_project_must_match_its_source_utterance(tmp_path):
    # MVP20: 従来の記憶の行の project は、根拠の発言のプロジェクトと同じはず。違えば project_mixing
    import json as _json

    from ai_context_memory import audit as _audit
    from ai_context_memory import sources as _sources

    data = tmp_path / "data"
    data.mkdir()
    line = _sources.stamp({"role": "user", "content": "ログは90日です。"}, session_id="s", seq=1, turn=1, speaker="user",
                          uttered_at="2026-12-01T10:00:00+09:00", recorded_at="2026-12-01T10:00:00+09:00", project="alpha")
    (data / "conversation.jsonl").write_text(_json.dumps(line, ensure_ascii=False) + "\n", encoding="utf-8")
    rows = [
        {"text": "ログは90日", "origin": "user", "evidence": "ログは90日です。", "utterance_id": line["id"], "project": "alpha"},
        {"text": "ログは90日", "origin": "user", "evidence": "ログは90日です。", "utterance_id": line["id"], "project": "beta"},
        {"text": "ログは90日", "origin": "user", "evidence": "ログは90日です。", "utterance_id": line["id"], "project": None},
    ]
    (data / "memories.jsonl").write_text("".join(_json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    report = _audit.audit(_audit.paths_in(data))
    mixing = [f["target"] for f in report["findings"] if f["check"] == "project_mixing"]
    assert mixing == ["memories:2", "memories:3"]
    # 別のプロジェクトにある同じ本文は、重複として報告しない
    assert not [f for f in report["findings"] if f["check"] == "duplicate"]
