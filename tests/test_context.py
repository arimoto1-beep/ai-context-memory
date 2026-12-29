"""MVP17：開発AIとの読み取り連携（context.py）のテスト。AI は呼ばない。"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ai_context_memory import context as ctx
from ai_context_memory import decisions as dm

PROJECT = "shop-tools"
OLD = "src/utils.py"


class Clock:
    def __init__(self):
        self.n = 0

    def __call__(self):
        self.n += 1
        return f"2026-11-{1 + self.n // 60:02d}T10:{self.n % 60:02d}:00+09:00"


def add(path, project, text, statement, clock, recent=(), **extra):
    stamp = clock()
    candidate = {"operation": "add", "statement": statement, "evidence": text.rstrip("。"), **extra}
    events, warnings = dm.plan_extraction(dm.load_state(path), project, [candidate], text, list(recent), stamp, stamp)
    assert events, warnings
    dm.append_events(path, events)
    return events


def change(path, project, text, operation, target, clock, statement=None, confirm=True, **extra):
    stamp = clock()
    candidate = {"operation": operation, "target_decision_id": target, "evidence": text.rstrip("。"),
                 "end_evidence": text.rstrip("。"), "explicit": True, **extra}
    if statement:
        candidate["statement"] = statement
    events, warnings = dm.plan_extraction(dm.load_state(path), project, [candidate], text, [], stamp, stamp)
    dm.append_events(path, events)
    proposal = next(e for e in events if e["event"] == dm.EVENT_PROPOSE)
    if confirm:
        dm.append_events(path, [dm.plan_confirmation(dm.load_state(path), proposal["proposal_id"], "y", ["test"], clock())])
    return proposal


def migrating_store(path):
    """MVP16 の新旧ファイルの移行（移行中）と、逆の方針を持つ別プロジェクト subaru。"""
    clock = Clock()
    add(path, PROJECT, f"共通処理は {OLD} にあります。", f"共通処理は {OLD} にある", clock, targets=[OLD])
    change(path, PROJECT, "共通処理を src/common/ に移すことにしました。", "replace", "d001", clock,
           statement="共通処理の配置を src/common/ に移す", targets=["src/common/"])
    add(path, PROJECT, "互換性維持のため、旧ファイル src/utils.py は一時的に残します。", f"旧ファイル {OLD} は一時的に残す", clock,
        reason="互換性維持のため", effective_text="一時的に", targets=[OLD])
    add(path, PROJECT, "新規開発では旧ファイル src/utils.py を使用しません。", f"新規開発では旧ファイル {OLD} を使用しない", clock,
        targets=[OLD])
    add(path, "subaru", f"このプロジェクトでは {OLD} を正式に使用します。", f"共通処理として {OLD} を正式に使用する（subaru の方針）",
        clock, targets=[OLD])
    return path


@pytest.fixture
def store(tmp_path):
    return migrating_store(tmp_path / "mem" / "decisions.jsonl")


def tree(root):
    """ディレクトリの中身（パス → (バイト列, 更新日時)）。読み取りの前後で比べる。"""
    root = Path(root)
    return {str(p.relative_to(root)): (p.read_bytes() if p.is_file() else None, p.stat().st_mtime_ns)
            for p in root.rglob("*")}


# --- decisions.parse_log（MVP17 で read_log から分けた） ---


def test_parse_log_gives_the_same_result_as_read_log(store):
    raw = store.read_bytes() + b'{"format": 1, "events": [{"event": "add"'
    store.write_bytes(raw)
    assert dm.parse_log(raw, store) == dm.read_log(store)
    assert dm.read_log(store.parent / "none.jsonl")["events"] == []


# --- 7種類の取得状態 ---


def test_complete_returns_active_decisions_of_the_project_only(store):
    result = ctx.load_context(store, PROJECT)
    assert result["retrieval"] == ctx.COMPLETE and result["outcome"] == "obtained"
    assert [d["id"] for d in result["active"]] == ["d002", "d003", "d004"]  # d005 は subaru
    assert result["active_total"] == 3 and result["omitted"] == {"active": 0, "pending": 0}
    assert [d["id"] for d in result["replaced_by_active"]] == ["d001"]
    assert result["replaced_by_active"][0]["status"] == dm.STATUS_SUPERSEDED
    assert "subaru" not in str(result)


def test_active_decisions_are_not_limited_by_number(tmp_path):
    """MVP23 の D3 まで：20 件を超えると、更新の古い判断（基本方針）から渡らなかった。"""
    path = tmp_path / "decisions.jsonl"
    clock = Clock()
    for i in range(25):
        add(path, "big", f"モジュール{i:02d}ではログを必ず出力します。", f"モジュール{i:02d}ではログを必ず出力する", clock)
    result = ctx.load_context(path, "big")
    assert result["retrieval"] == ctx.COMPLETE and result["active_total"] == 25 > dm.MAX_ACTIVE_DECISIONS
    assert [d["id"] for d in result["active"]] == [f"d{i:03d}" for i in range(1, 26)]
    assert result["omitted"] == {"active": 0, "pending": 0} and "25 件をすべて示します" in result["message"]


def test_partial_when_pending_changes_exceed_the_limit(tmp_path):
    path = tmp_path / "decisions.jsonl"
    clock = Clock()
    for i in range(12):
        add(path, "p", f"機能{i:02d}は残します。", f"機能{i:02d}は残す", clock)
    for i in range(12):
        change(path, "p", f"機能{i:02d}は削除しました。", "end", f"d{i + 1:03d}", clock, confirm=False)
    result = ctx.load_context(path, "p")
    assert result["retrieval"] == ctx.PARTIAL
    assert result["pending_total"] == 12 and len(result["pending"]) == dm.MAX_PENDING_ITEMS
    assert result["omitted"]["pending"] == 2


def test_none_active_when_only_past_decisions_remain(tmp_path):
    path = tmp_path / "decisions.jsonl"
    clock = Clock()
    add(path, "p", "当面は手作業で集計します。", "当面は手作業で集計する", clock)
    change(path, "p", "手作業での集計は終了しました。", "end", "d001", clock)
    result = ctx.load_context(path, "p")
    assert result["retrieval"] == ctx.NONE_ACTIVE and result["past_total"] == 1


def test_wrong_project_name_is_no_records_not_none_active(store):
    result = ctx.load_context(store, "shop-tool")
    assert result["retrieval"] == ctx.NO_RECORDS and result["outcome"] == "obtained"
    assert result["active"] == [] and "プロジェクト名が正しいか" in result["message"]
    assert ctx.NOT_ABSENCE in result["message"]


@pytest.mark.parametrize("make", ["missing_file", "missing_dir", "unspecified"])
def test_store_missing_does_not_create_anything(tmp_path, make):
    target = {"missing_file": tmp_path / "decisions.jsonl", "missing_dir": tmp_path / "no" / "such" / "decisions.jsonl",
              "unspecified": None}[make]
    before = tree(tmp_path)
    result = ctx.load_context(target, PROJECT, repo=tmp_path)
    assert result["retrieval"] == ctx.STORE_MISSING and result["outcome"] == "failed"
    assert ctx.NOT_ABSENCE in result["message"] and "active" not in result
    assert tree(tmp_path) == before


def test_corrupted_log_is_unavailable_and_kept_as_is(store):
    lines = store.read_bytes().splitlines(keepends=True)
    broken = b"".join(lines[:2] + [b"{not json\n"] + lines[2:])
    store.write_bytes(broken)
    before = tree(store.parent)
    result = ctx.load_context(store, PROJECT)
    assert result["retrieval"] == ctx.UNAVAILABLE and "JSON" in result["message"]
    assert result["snapshot"]["digest"] == "sha256:" + hashlib.sha256(broken).hexdigest()
    assert tree(store.parent) == before


def test_duplicate_ids_are_unavailable(store):
    s1 = dm.load_state(store)
    s2 = dm.load_state(store)  # 2つのプロセスが同じ時点を読んだ
    for state, text in ((s1, "請求書はPDFで出力します。"), (s2, "請求書番号は年ごとに振り直します。")):
        events, _ = dm.plan_extraction(state, PROJECT, [{"operation": "add", "statement": text.rstrip("。"), "evidence": text.rstrip("。")}],
                                       text, [], "t", "t")
        dm.append_events(store, events)
    result = ctx.load_context(store, PROJECT)
    assert result["retrieval"] == ctx.UNAVAILABLE and "重複" in result["message"]


def test_store_that_is_a_directory_is_unavailable(tmp_path):
    result = ctx.load_context(tmp_path, PROJECT)
    assert result["retrieval"] == ctx.UNAVAILABLE


@pytest.mark.parametrize("value", [None, "", "  ", "bad\nname", "x" * 65])
def test_project_unknown_when_missing_or_invalid(store, value):
    result = ctx.load_context(store, value)
    assert result["retrieval"] == ctx.PROJECT_UNKNOWN and result["outcome"] == "failed"
    assert result["project"] is None and ctx.NOT_ABSENCE in result["message"]


# --- 読み取り専用 ---


def all_calls(store, repo):
    return [
        lambda: ctx.load_context(store, PROJECT, repo=repo),
        lambda: ctx.load_context(store, "other", repo=repo),
        lambda: ctx.load_context(store, None, repo=repo),
        lambda: ctx.show_decision(store, PROJECT, "d002"),
        lambda: ctx.show_decision(store, PROJECT, "d005"),
        lambda: ctx.search_decisions(store, PROJECT, ["旧ファイル"]),
        lambda: ctx.open_pending(store, PROJECT),
    ]


@pytest.mark.parametrize("condition", ["normal", "incomplete_tail", "corrupted"])
def test_no_command_changes_any_file(tmp_path, store, condition):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "utils.py").write_text("x", encoding="utf-8")
    if condition == "incomplete_tail":
        store.write_bytes(store.read_bytes() + b'{"format": 1, "events": [{"event": "add"')
    if condition == "corrupted":
        store.write_bytes(store.read_bytes() + b"{broken\n")
    before = tree(tmp_path)
    for call in all_calls(store, repo):
        call()
    assert tree(tmp_path) == before
    assert not list(tmp_path.rglob("*.incomplete-*"))


def test_reader_does_not_import_the_ai_or_the_chat_session():
    code = (
        "import sys, ai_context_memory.context_cli;"
        "print(sorted(m for m in sys.modules if m.startswith('ai_context_memory')))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert "ai_context_memory.llm" not in out and "ai_context_memory.chat" not in out
    assert "ai_context_memory.cli'" not in out and "ai_context_memory.history" not in out


def test_reading_works_when_the_ai_and_chat_session_would_fail(monkeypatch, store):
    from ai_context_memory import chat, llm

    def boom(*args, **kwargs):
        raise AssertionError("AI or ChatSession was used")

    monkeypatch.setattr(llm.ClaudeCLI, "_run", boom)
    monkeypatch.setattr(chat.ChatSession, "__init__", boom)
    monkeypatch.setattr(dm, "repair_incomplete_tail", boom)
    monkeypatch.setattr(dm, "append_events", boom)
    for call in all_calls(store, None):
        call()


# --- プロジェクトの分離 ---


def test_show_of_another_projects_id_reveals_nothing(store):
    other = ctx.show_decision(store, PROJECT, "d005")  # subaru の判断
    missing = ctx.show_decision(store, PROJECT, "d999")
    assert other["found"] is False and missing["found"] is False
    assert "decision" not in other
    assert other["message"].replace("d005", "dX") == missing["message"].replace("d999", "dX")
    assert "subaru" not in str(other) and "正式に使用" not in str(other)


def test_search_and_pending_stay_in_the_project(store):
    hits = ctx.search_decisions(store, PROJECT, ["正式"])
    assert hits["hits"] == [] and hits["hits_total"] == 0
    assert [h["id"] for h in ctx.search_decisions(store, "subaru", ["正式"])["hits"]] == ["d005"]
    change(store, "subaru", f"{OLD} を正式に使用する方針は廃止しました。", "end", "d005", Clock(), confirm=False)
    assert ctx.open_pending(store, PROJECT)["pending"] == []
    assert len(ctx.open_pending(store, "subaru")["pending"]) == 1


# --- 内容 ---


def test_pending_is_marked_and_kept_apart_from_active(store):
    change(store, PROJECT, "旧ファイル src/utils.py は削除しました。", "end", "d003", Clock(), confirm=False)
    result = ctx.load_context(store, PROJECT)
    assert [p["target_id"] for p in result["pending"]] == ["d003"]
    assert "d003" in [d["id"] for d in result["active"]]  # 確認されるまでは有効のまま
    pending = ctx.open_pending(store, PROJECT)
    assert pending["pending_total"] == 1 and "確定していません" in pending["message"]


def test_long_fields_are_clipped_with_a_note_and_show_keeps_full_text(tmp_path):
    path = tmp_path / "decisions.jsonl"
    long_reason = "理由" * 400
    text = "これは長い判断です。" + long_reason
    add(path, "p", text, "長い判断", Clock(), reason=long_reason)
    item = ctx.load_context(path, "p")["active"][0]
    assert len(item["reason"]) < 300 and "文字省略" in item["reason"]
    assert "reason" in item["truncated"] and "evidence" in item["truncated"]
    assert ctx.show_decision(path, "p", "d001")["decision"]["reason"] == long_reason


def test_search_includes_past_decisions_and_their_end_statements(store):
    change(store, PROJECT, "旧ファイル src/utils.py は削除しました。", "end", "d003", Clock())
    hits = ctx.search_decisions(store, PROJECT, ["削除"])
    assert [(h["id"], h["status"]) for h in hits["hits"]] == [("d003", dm.STATUS_ENDED)]
    none = ctx.search_decisions(store, PROJECT, ["レガシー"])
    assert none["hits"] == [] and "言い換えた記録が存在する可能性" in none["message"]


# --- 鮮度と完全性 ---


def test_digest_is_of_the_bytes_that_were_parsed_even_if_the_file_grows(monkeypatch, store):
    original = store.read_bytes()
    real_parse = dm.parse_log

    def parse_then_writer_appends(raw, path):
        with open(store, "ab") as f:  # 読み込みの後に、別のプロセスが追記した
            f.write(b'{"format": 1, "events": [{"event": "add", "decision_id": "d999"}]}\n')
        return real_parse(raw, path)

    monkeypatch.setattr(dm, "parse_log", parse_then_writer_appends)
    result = ctx.load_context(store, PROJECT)
    snapshot = result["snapshot"]
    assert snapshot["digest"] == "sha256:" + hashlib.sha256(original).hexdigest()
    assert snapshot["complete_size"] == len(original) and snapshot["file_size"] == len(original)
    assert result["retrieval"] == ctx.COMPLETE


def test_digest_and_state_come_from_the_same_bytes(monkeypatch, store):
    """解析に渡したバイト列（確定済みの範囲）と、ハッシュの対象が同じ。ファイルは1回しか読まない。"""
    store.write_bytes(store.read_bytes() + b'{"format": 1, "events": [')
    captured, reads = [], []
    real_parse, real_read = dm.parse_log, Path.read_bytes

    def capture(raw, path):
        captured.append(raw)
        return real_parse(raw, path)

    def count(self):
        reads.append(self)
        return real_read(self)

    monkeypatch.setattr(dm, "parse_log", capture)
    monkeypatch.setattr(Path, "read_bytes", count)
    snapshot = ctx.load_context(store, PROJECT)["snapshot"]
    assert len(captured) == 1 and len(reads) == 1
    parsed = real_parse(captured[0], store)
    assert snapshot["complete_size"] == parsed["complete_size"]
    assert snapshot["digest"] == "sha256:" + hashlib.sha256(captured[0][:parsed["complete_size"]]).hexdigest()
    assert snapshot["transactions"] == parsed["transactions"]
    assert snapshot["incomplete_tail_bytes"] == len(parsed["incomplete_tail"])


def test_obtained_does_not_mean_every_policy_was_obtained(tmp_path, store):
    assert ctx.NOT_ABSENCE in ctx.load_context(store, "no-such-project")["message"]
    path = tmp_path / "decisions.jsonl"
    clock = Clock()
    for i in range(11):
        add(path, "big", f"モジュール{i:02d}ではログを必ず出力します。", f"モジュール{i:02d}ではログを必ず出力する", clock)
        change(path, "big", f"モジュール{i:02d}ではログを必ず出力する方針は終わりです。", "end", f"d{i + 1:03d}", clock, confirm=False)
    partial = ctx.load_context(path, "big")
    assert partial["outcome"] == "obtained" and partial["retrieval"] == ctx.PARTIAL
    assert "一部だけを示します（有効な判断 11 件中 11 件、確認待ち 11 件中 10 件）" in partial["message"]


def test_incomplete_tail_is_reported_and_only_completed_records_are_used(store):
    complete = store.read_bytes()
    tail = b'{"format": 1, "events": [{"event": "add"'
    store.write_bytes(complete + tail)
    snapshot = ctx.load_context(store, PROJECT)["snapshot"]
    assert snapshot["incomplete_tail"] is True and snapshot["incomplete_tail_bytes"] == len(tail)
    assert snapshot["basis"] == "completed_records_only"
    assert snapshot["digest"] == "sha256:" + hashlib.sha256(complete).hexdigest()
    assert store.read_bytes() == complete + tail  # 切り詰めない


def test_refetch_sees_new_records(store):
    first = ctx.load_context(store, PROJECT, now="2026-12-01T10:00:00+09:00")
    add(store, PROJECT, "請求書はPDFで出力します。", "請求書はPDFで出力する", Clock())
    second = ctx.load_context(store, PROJECT)
    assert first["snapshot"]["retrieved_at"] == "2026-12-01T10:00:00+09:00"
    assert second["snapshot"]["digest"] != first["snapshot"]["digest"]
    assert second["snapshot"]["transactions"] == first["snapshot"]["transactions"] + 1
    assert second["active_total"] == first["active_total"] + 1


# --- リポジトリとの照合 ---


def repo_with(tmp_path, *files):
    repo = tmp_path / "repo"
    repo.mkdir()
    for name in files:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("x", encoding="utf-8")
    return repo


def rows(result):
    return {(r["decision_id"], r["path"]): r for r in result["repo_check"]["rows"]}


def test_repo_check_reports_missing_active_targets_without_touching_the_repo(tmp_path, store):
    repo = repo_with(tmp_path, OLD)  # src/common/ が無い
    before = tree(repo)
    result = ctx.load_context(store, PROJECT, repo=repo)
    row = rows(result)[("d002", "src/common/")]
    assert row["result"] == ctx.REPO_MISSING and "見つかりません" in row["note"]
    assert rows(result)[("d004", OLD)]["result"] == ctx.REPO_EXISTS
    assert tree(repo) == before


def test_repo_check_hints_when_a_deleted_target_still_exists(tmp_path, store):
    change(store, PROJECT, "旧ファイル src/utils.py は削除しました。", "end", "d003", Clock())
    repo = repo_with(tmp_path, OLD, "src/common/formatting.py")
    row = rows(ctx.load_context(store, PROJECT, repo=repo))[("d003", OLD)]
    assert row["result"] == ctx.REPO_EXISTS and "削除の表現" in row["note"]


def test_paths_outside_the_repo_are_not_checked(tmp_path):
    path = tmp_path / "decisions.jsonl"
    secret = tmp_path / "secret.txt"
    secret.write_text("x", encoding="utf-8")
    targets = ["C:/Windows/win.ini", "/etc/passwd", "\\\\server\\share\\a.txt", "../secret.txt", "src/../../secret.txt",
               "src/*.py", "src/ok.py"]
    text = "対象は " + " と ".join(targets) + " です。"
    add(path, "p", text, "外部のパスを含む判断", Clock(), targets=targets)
    repo = repo_with(tmp_path, "src/ok.py")
    found = rows(ctx.load_context(path, "p", repo=repo))
    assert found[("d001", "C:/Windows/win.ini")]["result"] == ctx.REPO_OUTSIDE
    assert found[("d001", "/etc/passwd")]["result"] == ctx.REPO_OUTSIDE
    assert found[("d001", "\\\\server\\share\\a.txt")]["result"] == ctx.REPO_OUTSIDE
    assert found[("d001", "../secret.txt")]["result"] == ctx.REPO_OUTSIDE
    assert found[("d001", "src/../../secret.txt")]["result"] == ctx.REPO_OUTSIDE
    assert found[("d001", "src/*.py")]["result"] == ctx.REPO_UNCHECKED
    assert found[("d001", "src/ok.py")]["result"] == ctx.REPO_EXISTS
    assert all(r["note"] is None for r in found.values() if r["result"] in (ctx.REPO_OUTSIDE, ctx.REPO_UNCHECKED))


# --- リポジトリの外に触れないこと（check_path を直接呼ぶ。ファイルシステムへのアクセスを記録して確かめる） ---


@pytest.fixture
def fs_access(monkeypatch):
    """os.lstat / os.stat / os.readlink / os.scandir / os.listdir / open / os.path.realpath に渡されたパスを記録する。"""
    import builtins

    seen = []

    def spy(real):
        def wrapper(path, *args, **kwargs):
            if not isinstance(path, int):
                seen.append(os.fspath(path))
            return real(path, *args, **kwargs)
        return wrapper

    for name in ("lstat", "stat", "readlink", "scandir", "listdir"):
        monkeypatch.setattr(os, name, spy(getattr(os, name)))
    monkeypatch.setattr(builtins, "open", spy(builtins.open))
    monkeypatch.setattr(os.path, "realpath", spy(os.path.realpath))
    return seen


def real_root(path):
    return Path(os.path.realpath(path))


def assert_only_inside(root, seen):
    outside = [p for p in seen if not ctx._inside(str(root), p)]
    assert outside == [], f"リポジトリの外に触れた: {outside}"


CREATED_JUNCTIONS = []


def junction(link, target):
    """Windows のジャンクション（管理者権限なしで作れる）。後片付けで、リンクだけを消す。"""
    _winapi = pytest.importorskip("_winapi")
    if not hasattr(_winapi, "CreateJunction"):
        pytest.skip("ジャンクションを作れない環境")
    _winapi.CreateJunction(str(target), str(link))
    CREATED_JUNCTIONS.append(str(link))


@pytest.fixture
def layout(tmp_path):
    """repo の外に outside/data.txt（読まれてはいけない）、repo の中に src/ok.py と inner/file.py。"""
    outside = tmp_path / "outside"
    (outside / "sub").mkdir(parents=True)
    (outside / "data.txt").write_text("secret", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    repo = repo_with(tmp_path, "src/ok.py", "inner/file.py", "README.md")
    yield real_root(repo), real_root(outside)
    while CREATED_JUNCTIONS:  # ジャンクション（ループを含む）を残さない。os.rmdir はリンクだけを消し、行き先に触れない
        os.rmdir(CREATED_JUNCTIONS.pop())


@pytest.mark.parametrize("token, expected", [
    ("C:/Windows/win.ini", ctx.REPO_OUTSIDE),
    ("C:relative.txt", ctx.REPO_OUTSIDE),  # ドライブ付きの相対パス
    ("/etc/passwd", ctx.REPO_OUTSIDE),
    ("\\\\server\\share\\a.txt", ctx.REPO_OUTSIDE),
    ("../secret.txt", ctx.REPO_OUTSIDE),
    ("src/../../secret.txt", ctx.REPO_OUTSIDE),
    ("src\\..\\..\\secret.txt", ctx.REPO_OUTSIDE),
    ("../outside/data.txt", ctx.REPO_OUTSIDE),
    ("src/../src/ok.py", ctx.REPO_EXISTS),
    ("./src/ok.py", ctx.REPO_EXISTS),
    ("src/", ctx.REPO_EXISTS),
    ("src/none.py", ctx.REPO_MISSING),
    ("none/deeper/x.py", ctx.REPO_MISSING),
    ("README.md/x.py", ctx.REPO_MISSING),  # ファイルの下
    ("src/*.py", ctx.REPO_UNCHECKED),
    ("src/a\x00b.py", ctx.REPO_UNCHECKED),
])
def test_check_path_touches_nothing_outside_the_repo(layout, fs_access, token, expected):
    root, _ = layout
    fs_access.clear()
    result, _ = ctx.check_path(root, token)
    assert result == expected
    assert_only_inside(root, fs_access)


def test_junction_to_outside_is_not_followed(layout, fs_access):
    root, outside = layout
    junction(root / "jlink", outside)
    for token in ("jlink", "jlink/data.txt", "jlink/sub/../data.txt", "jlink/../README.md"):
        fs_access.clear()
        result, detail = ctx.check_path(root, token)
        assert result == ctx.REPO_OUTSIDE, token
        assert "リンク" in detail
        assert_only_inside(root, fs_access)


def test_junction_inside_the_repo_is_followed(layout, fs_access):
    root, _ = layout
    junction(root / "jin", root / "inner")
    fs_access.clear()
    assert ctx.check_path(root, "jin/file.py")[0] == ctx.REPO_EXISTS
    assert ctx.check_path(root, "jin/none.py")[0] == ctx.REPO_MISSING
    assert ctx.check_path(root, "jin/../src/ok.py")[0] == ctx.REPO_EXISTS
    assert_only_inside(root, fs_access)


def test_junction_loop_is_unchecked(layout):
    root, _ = layout
    (root / "b").mkdir()
    junction(root / "a", root / "b")
    os.rmdir(root / "b")
    junction(root / "b", root / "a")
    result, detail = ctx.check_path(root, "a/x.py")
    assert result == ctx.REPO_UNCHECKED and "ループ" in detail


def test_repo_check_with_a_junction_reports_outside_through_load_context(tmp_path, layout):
    root, outside = layout
    junction(root / "jlink", outside)
    path = tmp_path / "decisions.jsonl"
    add(path, "p", "設定は jlink/data.txt に置きます。", "設定は jlink/data.txt に置く", Clock(), targets=["jlink/data.txt"])
    row = rows(ctx.load_context(path, "p", repo=root))[("d001", "jlink/data.txt")]
    assert row["result"] == ctx.REPO_OUTSIDE and row["note"] is None


class FakeStat:
    def __init__(self, mode, reparse_tag=0):
        self.st_mode = mode
        self.st_reparse_tag = reparse_tag


@pytest.mark.parametrize("link_text", ["C:/elsewhere/data.txt", "/etc", "../../outside", "..\\..\\outside", "\\\\?\\C:\\x"])
def test_symlink_leaving_the_repo_by_mock(layout, monkeypatch, link_text):
    """（モック）ファイルのシンボリックリンク。この環境では作る権限が無いので、lstat と readlink を差し替えて確かめる。"""
    import stat as st

    root, _ = layout
    link = os.path.join(str(root), "src", "flink")
    real_lstat, touched = os.lstat, []

    def fake_lstat(path, *a, **k):
        touched.append(os.fspath(path))
        if os.fspath(path) == link:
            return FakeStat(st.S_IFLNK | 0o777)
        return real_lstat(path, *a, **k)

    monkeypatch.setattr(os, "lstat", fake_lstat)
    monkeypatch.setattr(os, "readlink", lambda path: link_text if os.fspath(path) == link else pytest.fail("想定外の readlink"))
    result, _ = ctx.check_path(root, "src/flink/data.txt")
    assert result == ctx.REPO_OUTSIDE
    assert_only_inside(root, touched)


def test_symlink_inside_the_repo_by_mock(layout, monkeypatch):
    import stat as st

    root, _ = layout
    link = os.path.join(str(root), "alias.py")
    real_lstat = os.lstat
    monkeypatch.setattr(os, "lstat", lambda p, *a, **k: FakeStat(st.S_IFLNK) if os.fspath(p) == link else real_lstat(p, *a, **k))
    monkeypatch.setattr(os, "readlink", lambda p: "src/ok.py")
    assert ctx.check_path(root, "alias.py")[0] == ctx.REPO_EXISTS


def test_junction_tag_is_treated_as_a_link_by_mock(layout, monkeypatch):
    import stat as st

    root, _ = layout
    tag = getattr(st, "IO_REPARSE_TAG_MOUNT_POINT", None)
    if tag is None:
        pytest.skip("Windows 以外")
    link = os.path.join(str(root), "j")
    real_lstat = os.lstat
    monkeypatch.setattr(os, "lstat", lambda p, *a, **k: FakeStat(st.S_IFDIR, tag) if os.fspath(p) == link else real_lstat(p, *a, **k))
    monkeypatch.setattr(os, "readlink", lambda p: "\\??\\Z:\\far\\away")
    assert ctx.check_path(root, "j/x.txt")[0] == ctx.REPO_OUTSIDE


@pytest.mark.parametrize("error", [PermissionError("denied"), OSError("io"), ValueError("bad")])
def test_errors_while_resolving_are_unchecked_not_missing(layout, monkeypatch, error):
    root, _ = layout

    def broken(*a, **k):
        raise error

    monkeypatch.setattr(os, "lstat", broken)
    result, detail = ctx.check_path(root, "src/ok.py")
    assert result == ctx.REPO_UNCHECKED and type(error).__name__ in detail


def test_symlink_that_leaves_the_repo_is_not_followed_on_the_real_filesystem(tmp_path):
    """（実機）シンボリックリンク。作る権限が無い環境では skip（ジャンクションとモックで代わりに確かめている）。"""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "data.txt").write_text("x", encoding="utf-8")
    repo = repo_with(tmp_path, "README.md")
    try:
        os.symlink(outside, repo / "link", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("この環境ではシンボリックリンクを作れない")
    assert ctx.check_path(real_root(repo), "link/data.txt")[0] == ctx.REPO_OUTSIDE


def test_repo_check_is_skipped_or_reported_when_repo_is_not_usable(tmp_path, store):
    assert ctx.load_context(store, PROJECT)["repo_check"] is None
    check = ctx.load_context(store, PROJECT, repo=tmp_path / "nope")["repo_check"]
    assert check["status"] == "unavailable" and check["rows"] == []
    assert not (tmp_path / "nope").exists()
