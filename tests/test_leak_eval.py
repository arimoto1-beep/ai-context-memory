"""共有の前の漏えいの評価基盤（benchmarks/leak_eval.py）の試験。"""

import json

import pytest

from ai_context_memory import chat
from benchmarks import leak_eval


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    return leak_eval.run(tmp_path_factory.mktemp("leak"))


def test_every_canary_is_registered_and_every_role_is_probed(result):
    assert all(result["registered"].values()), result["registered"]
    roles = {"planner", "answer", "memory_extractor", "working_memory_extractor", "state_extractor",
             "decision_extractor"}
    for name, session in result["sessions"].items():
        # 保留の確認の判断 AI は、保留のあるプロジェクト（alpha）のセッションでだけ呼ばれる（MVP22。
        # 別のプロジェクトのセッションでは、ID を指定しても確認を始めない）
        assert set(session["roles_called"]) == (roles | {"confirmation_judge"} if name == "alpha" else roles), name


def test_no_forbidden_path_after_mvp22(result):
    for name, session in result["sessions"].items():
        assert session["violations"] == [], name


def test_known_paths_are_exactly_the_documented_ones(result):
    """未対応の経路（docs/mvp-22.md の表）。対応したら、この期待と文書を一緒に直す。

    MVP22 で、保留（回答・表示・確認の判断）と、別のプロジェクトの保留の確認（既存の値が確認の判断・表示に出る経路）を閉じた。
    残るのは、長期状態の現在値（回答・長期状態の抽出）。
    """
    known = {
        name: {(row["canary"], row["role"]) for row in session["known_paths"]}
        for name, session in result["sessions"].items()
    }
    alpha_state_paths = {("alpha_state", role) for role in ("answer", "state_extractor")}
    unscoped_state_paths = {(canary, role) for canary in ("unspecified_state", "legacy_state")
                            for role in ("answer", "state_extractor")}
    assert known["alpha"] == unscoped_state_paths
    assert known["beta"] == alpha_state_paths | unscoped_state_paths
    assert known["None"] == alpha_state_paths


def test_own_items_reach_the_answer(result):
    """測定が働いている確認：自分のプロジェクトの記憶・作業記憶・判断は回答 AI に届く。"""
    seen = result["sessions"]["alpha"]["seen"]["answer"]
    assert {"alpha_memory", "alpha_working", "alpha_decision", "alpha_state"} <= set(seen)
    seen = result["sessions"]["None"]["seen"]["answer"]
    assert {"unspecified_memory", "unspecified_working", "legacy_memory", "legacy_working"} <= set(seen)


def test_merged_logs_of_two_members_cannot_be_read(result):
    merge = result["merge"]
    assert merge["ids"] == {"alice": ["d001"], "bob": ["d001"]}
    assert merge["merged_readable"] is False
    assert "d001" in merge["error"]


def test_a_removed_project_filter_is_detected(tmp_path, monkeypatch):
    """感度の確認：従来の記憶のプロジェクトの絞り込み（MVP20）を外すと、違反として現れる。"""
    monkeypatch.setattr(chat, "scope_visible", lambda *args, **kwargs: True)
    broken = leak_eval.run(tmp_path)
    rows = {(row["canary"], row["role"]) for row in broken["sessions"]["beta"]["violations"]}
    assert ("alpha_memory", "answer") in rows
    assert ("legacy_memory", "answer") in rows
    # 保留の絞り込み（MVP22）も同じ関数を使うので、外すと保留の経路が違反として現れる
    assert {("alpha_pending", "answer"), ("alpha_pending", "display"), ("alpha_pending", "confirmation_judge")} <= rows


def test_the_export_policy_shares_only_the_projects_decisions():
    alpha = {name: leak_eval.export_expectation("alpha", belonging, layer)
             for name, layer, belonging, _ in leak_eval.CANARIES}
    assert [name for name, value in alpha.items() if value == leak_eval.ALLOWED] == ["alpha_decision"]
    beta = [leak_eval.export_expectation("beta", belonging, layer) for _, layer, belonging, _ in leak_eval.CANARIES]
    assert set(beta) == {leak_eval.FORBIDDEN}


def test_scan_files_finds_canaries(tmp_path):
    path = tmp_path / "export.jsonl"
    path.write_text(json.dumps({"text": "住所票PRIV04"}, ensure_ascii=False) + "\n", encoding="utf-8")
    assert leak_eval.scan_files([path]) == {"export.jsonl": ["personal_state"]}


def test_written_files_do_not_copy_other_projects(result):
    """調べるセッションが書いたファイルに、別の所属のカナリアが新しく書き写されない（会話原文・作業記憶など）。"""
    for name, session in result["sessions"].items():
        for file_name, canaries in session["written"].items():
            for canary in canaries:
                _, layer, belonging, _ = next(c for c in leak_eval.CANARIES if c[0] == canary)
                expected = leak_eval.expectation(None if name == "None" else name, belonging, layer)
                assert expected != leak_eval.FORBIDDEN, (name, file_name, canary)
