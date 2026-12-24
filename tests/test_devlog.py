"""D1: 開発AIとの会話ログの取り込み（devlog.py）。AI を呼ばない。

ログはすべてこのファイルで合成したもの。実際の会話・実際の保存先・記憶ストアは使わない。
"""

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from ai_context_memory import devlog, intake

SRC = Path(devlog.__file__).resolve().parent.parent
SID = "11111111-1111-4111-8111-111111111111"
CWD = "D:\\work\\sample"
PROJECT = "sample"


class Log:
    """合成したセッションのログ。行を足すと、直前の行につながる。"""

    def __init__(self, session_id=SID, cwd=CWD):
        self.session_id, self.cwd = session_id, cwd
        self.rows, self.last, self.n = [], None, 0

    def add(self, kind, uuid=None, **fields):
        self.n += 1
        uuid = uuid or f"u{self.n:03d}"
        row = {"parentUuid": self.last, "isSidechain": False, "type": kind, "uuid": uuid,
               "timestamp": f"2026-12-20T10:{self.n // 60:02d}:{self.n % 60:02d}.000Z", "entrypoint": "claude-vscode",
               "cwd": self.cwd, "sessionId": self.session_id, "version": "2.1.0", "gitBranch": "main", **fields}
        self.rows.append(row)
        self.last = uuid
        return uuid

    def user(self, text, **fields):
        return self.add("user", message={"role": "user", "content": text}, **{"origin": {"kind": "human"}, **fields})

    def ai(self, text, **fields):
        return self.add("assistant", message={"id": "m", "model": "claude-test", "content": [{"type": "text", "text": text}]}, **fields)

    def tool(self, name="Bash", tool_id=None, result="ok", is_error=False):
        """ツールの呼び出しと結果。呼び出しの行の uuid を返す。"""
        tool_id = tool_id or f"toolu_{self.n}"
        call = self.add("assistant", message={"model": "claude-test", "content": [
            {"type": "tool_use", "id": tool_id, "name": name, "input": {"secret": "TOOL-INPUT"}}]})
        self.add("user", message={"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": tool_id, "content": result, "is_error": is_error}]})
        return call

    def queued(self, text, origin="human"):
        return self.add("attachment", attachment={"type": "queued_command", "prompt": text, "commandMode": "prompt",
                                                  "origin": {"kind": origin}})

    def compact(self):
        before = self.last
        self.last = None
        boundary = self.add("system", subtype="compact_boundary", content="", logicalParentUuid=before,
                            compactMetadata={"trigger": "auto"})
        self.add("user", message={"role": "user", "content": "要約です"}, isCompactSummary=True)
        return boundary

    def meta(self, kind, **fields):
        self.rows.append({"type": kind, "sessionId": self.session_id, **fields})

    def data(self):
        return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.rows).encode("utf-8")

    def write(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.session_id}.jsonl"
        path.write_bytes(self.data())
        return path


def conversation(session_id=SID, cwd=CWD):
    """利用者3・AI 4 の会話。ツール、圧縮、サブエージェントの呼び出しを挟む。"""
    log = Log(session_id, cwd)
    log.meta("ai-title", aiTitle="別の話題の題名")
    log.user("  保存期間は90日にします。\n")
    log.ai("調べます。")
    log.tool("Agent", "toolu_agent")
    log.ai("90日にしました。")
    log.compact()
    log.user("次は表示です。")
    log.ai("表示を直します。")
    log.queued("途中ですが、色は青で。")
    log.ai("青にしました。")
    return log


def add_agent(folder, session_id=SID, agent="abc", tool_use_id="toolu_agent", rows=()):
    where = folder / session_id / "subagents"
    where.mkdir(parents=True, exist_ok=True)
    (where / f"agent-{agent}.meta.json").write_text(
        json.dumps({"agentType": "Explore", "toolUseId": tool_use_id, "description": "AGENT-DESCRIPTION"}), encoding="utf-8")
    (where / f"agent-{agent}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def tree(folder):
    """中身・大きさ・更新日時。"""
    return {str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def write_map(path, rows=((CWD, PROJECT),)):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format": 1, "projects": [{"path": p, "project": n} for p, n in rows]}), encoding="utf-8")


@pytest.fixture(autouse=True)
def no_real_store(monkeypatch):
    monkeypatch.delenv("ACM_DEVLOG_DIR", raising=False)


@pytest.fixture
def tmp_path():
    """リポジトリの外の一時フォルダ。pytest の既定（.pytest-tmp）はリポジトリの中で、保存先にできない（check_store が止める）。"""
    folder = tempfile.mkdtemp(prefix="acm-devlog-test-")
    yield Path(os.path.realpath(folder))
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def logs(tmp_path):
    return tmp_path / "logs"


@pytest.fixture
def store(tmp_path):
    write_map(tmp_path / "store" / devlog.MAP_FILE)
    return tmp_path / "store"


def link_folder(link, target):
    """フォルダへのリンク。Windows では、管理者の権限が要らないジャンクション。"""
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def cli(store, *args):
    out = io.StringIO()
    code = devlog.main(["--store", str(store), *map(str, args)], out)
    return code, out.getvalue()


def do_import(store, logs, *args):
    code, text = cli(store, "import", logs, "--apply", "--json", *args)
    return code, json.loads(text)


def records(store):
    return {r["utterance_id"]: r for r in intake.scan(store / "intake").records}


def info_of(store, session_id=SID):
    revisions, problems = devlog.read_revisions(store, session_id)
    assert problems == []
    return revisions[-1][1]


# --- 分類と本文 ---


def test_imports_every_utterance_as_received(store, logs):
    log = conversation()
    log.write(logs)
    code, report = do_import(store, logs)
    assert code == 0 and report["results"][0]["accepted"] == 7
    saved = records(store)
    assert [saved[k]["content"] for k in ("u001", "u002")] == ["  保存期間は90日にします。\n", "調べます。"]
    assert {r["project"] for r in saved.values()} == {PROJECT}
    first, second = saved["u001"], saved["u002"]
    assert (first["speaker"], first["speaker_id"], second["speaker"], second["speaker_id"]) == (
        "user", None, "assistant", "claude-test")
    assert first["uttered_at"] == log.rows[1]["timestamp"] and first["source"] == "claude-code"
    assert [r["content"] for r in saved.values() if "青で" in r["content"]] == ["途中ですが、色は青で。"]  # 作業中に送った発言


def test_every_row_falls_into_exactly_one_kind(store, logs):
    log = conversation()
    log.user("<command-name>/model</command-name>", origin=None)
    log.user("<local-command-stdout>x</local-command-stdout>", origin=None)
    log.user("[Request interrupted by user]", origin=None)
    log.user("<command-name> で始まる文を貼り付けた発言")  # 利用者の印があるので発言
    log.user("印の無い古い版の発言", origin=None)
    log.user("完了しました", origin={"kind": "task-notification"})
    log.user("注入", isMeta=True, origin=None)
    log.queued("別のセッションから", origin="peer")
    log.ai("API エラー", isApiErrorMessage=True)
    log.user("評価の入力", entrypoint="sdk-cli", origin=None)
    log.add("attachment", attachment={"type": "date"})
    log.add("assistant", message={"content": [{"type": "thinking", "thinking": "SECRET-THOUGHT"}]})
    log.user(" ")
    log.write(logs)
    code, report = do_import(store, logs)
    assert code == 0 and sum(report["rows"].values()) == report["lines"] == len(log.rows)
    assert report["rows"] == {
        "user": 3, "user_unmarked": 1, "user_queued": 1, "assistant": 4, "evaluation": 1, "api_error": 1, "compact_summary": 1,
        "notification": 2, "injection": 1, "command": 2, "interruption": 1, "tool_result": 1, "no_text": 1,
        "assistant_other": 2, "attachment": 1, "internal": 2}
    assert len(records(store)) == 9


def test_evaluation_rows_can_be_included(store, logs):
    log = Log()
    log.user("評価の入力", entrypoint="sdk-cli", origin=None)
    log.write(logs)
    assert do_import(store, logs)[1]["results"][0]["status"] == devlog.EMPTY
    assert do_import(store, logs, "--include-evaluation")[1]["results"][0]["accepted"] == 1
    # 一度入れた発言が対象から外れる条件では、黙って減らさずに止める
    log.user("普通の発言")
    log.write(logs)
    code, report = do_import(store, logs)
    assert code == 1 and "対象になりません" in report["results"][0]["problems"][0]


def test_answers_to_questions_are_counted_not_imported(store, logs):
    log = Log()
    log.user("どうしますか")
    log.tool("AskUserQuestion", result="ANSWER-TEXT")
    log.tool("AskUserQuestion", is_error=True)
    log.write(logs)
    _, report = do_import(store, logs)
    assert report["questions"] == {"AskUserQuestion 回答あり": 1, "AskUserQuestion 拒否・エラー": 1}
    assert len(records(store)) == 1


def test_session_info_copies_only_chosen_items(store, logs):
    log = conversation()
    log.rows[0]["accountUuid"] = "ACCOUNT-ID"
    log.rows[1]["unknownItem"] = "UNKNOWN-VALUE"
    log.tool(result="TOOL-OUTPUT")
    log.write(logs)
    add_agent(logs)
    do_import(store, logs)
    saved = "".join(p.read_text(encoding="utf-8") for p in store.rglob("*.json"))
    for text in ("ACCOUNT-ID", "UNKNOWN-VALUE", "TOOL-INPUT", "TOOL-OUTPUT", "要約です", "AGENT-DESCRIPTION"):
        assert text not in saved
    info = info_of(store)
    assert info["title"] == "別の話題の題名" and info["cwds"] == [CWD] and info["branches"] == ["main"]
    assert info["read"]["sha256"] == hashlib.sha256(log.data()).hexdigest()


def test_images_are_noted_and_text_blocks_are_joined(store, logs):
    log = Log()
    log.user([{"type": "text", "text": "前"}, {"type": "image", "source": {}}, {"type": "text", "text": "後"}])
    log.write(logs)
    assert do_import(store, logs)[0] == 0
    assert records(store)["u001"]["content"] == "前\n後"
    assert info_of(store)["utterances"][0]["omitted"] == {"image": 1}


# --- つながり（圧縮・親子） ---


def test_links_survive_compaction_and_name_the_subagent_call(store, logs):
    log = conversation()
    call = next(r["uuid"] for r in log.rows if r["type"] == "assistant" and r["message"]["content"][0]["type"] == "tool_use")
    boundary = next(r for r in log.rows if r.get("subtype") == "compact_boundary")
    log.write(logs)
    add_agent(logs)
    do_import(store, logs)
    info = info_of(store)
    links = {records(store)[u["id"]]["content"].strip(): (u["previous"], u["link"]) for u in info["utterances"]}
    ids = {r["content"].strip(): k for k, r in records(store).items()}
    assert links["保存期間は90日にします。"] == (None, "start")
    assert links["90日にしました。"] == (ids["調べます。"], "previous")  # ツールの行を飛ばす
    assert links["次は表示です。"] == (ids["90日にしました。"], "across_compaction")
    assert info["compactions"] == [{"id": boundary["uuid"], "at": boundary["timestamp"], "trigger": "auto",
                                    "previous": ids["90日にしました。"], "link": "across_compaction"}]
    assert info["subagents"] == [{"agent_id": "abc", "agent_type": "Explore", "tool_use_id": "toolu_agent", "parent_agent": None,
                                  "call": call, "previous": ids["調べます。"], "link": "previous"}]


def test_subagent_called_by_a_subagent_points_to_its_parent(store, logs):
    log = conversation()
    log.write(logs)
    inner = {"type": "assistant", "uuid": "x1", "message": {"content": [{"type": "tool_use", "id": "toolu_inner", "name": "Agent"}]}}
    add_agent(logs, rows=[inner])
    add_agent(logs, agent="child", tool_use_id="toolu_inner")
    assert do_import(store, logs)[0] == 0
    child = {a["agent_id"]: a for a in info_of(store)["subagents"]}["child"]
    assert (child["parent_agent"], child["call"], child["link"]) == ("abc", "x1", "previous")


def test_missing_parents_are_reported_not_guessed(store, logs):
    log = conversation()
    log.last = "no-such-row"
    log.user("途切れた発言")
    log.write(logs)
    add_agent(logs, tool_use_id="toolu_unknown")
    code, report = do_import(store, logs)
    assert code == 2 and report["missing_links"] == 2
    assert info_of(store)["utterances"][-1]["previous"] is None
    code, text = cli(store, "verify", "--json")
    assert code == 2 and json.loads(text)["errors"] == []


def test_order_follows_links_not_times(store, logs):
    log = Log()
    first, second, third = log.user("一"), log.ai("二"), log.user("三")
    log.rows[0]["timestamp"], log.rows[2]["timestamp"] = log.rows[2]["timestamp"], log.rows[0]["timestamp"]
    log.last = first
    fork = log.user("二の別案")  # 途中へ戻って送り直した発言
    log.write(logs)
    do_import(store, logs)
    items = info_of(store)["utterances"]
    assert [u["id"] for u in devlog.ordered(items)] == [first, second, third, fork]
    assert [u["id"] for u in devlog.ordered(items[::-1])][0] == first
    assert "#1 の続き" in cli(store, "show", SID)[1]


# --- プロジェクトの対応 ---


def test_project_map_matches_folders_not_name_prefixes():
    project_map = devlog.ProjectMap([("D:\\work\\sample", "a"), ("D:/work/sample/inner", "b"), ("/home/x", "c")])
    expected = {"d:\\Work\\SAMPLE": "a", "D:/work/sample/src/": "a", "D:\\work\\sample\\inner\\x": "b", "/home/x/y": "c",
                "D:\\work\\sample-eval": None, "D:\\work\\sample\\..\\other": None, "D:\\work": None, "/home/xy": None,
                "/home/X": None, "sample": None, "": None}
    assert {k: project_map.project_for(k) for k in expected} == expected


@pytest.mark.parametrize("rows", [[("sample", "a")], [(CWD, "")], [(CWD, " a")], [(CWD, 1)], [(CWD, "a"), (CWD.lower(), "b")]])
def test_project_map_rejects_unclear_rows(rows):
    with pytest.raises(devlog.DevlogError):
        devlog.ProjectMap(rows)


def test_rows_outside_the_map_are_counted_and_never_saved(store, logs):
    other = "22222222-2222-4222-8222-222222222222"
    conversation(other, "D:\\work\\sample-eval").write(logs)
    mixed = conversation()
    mixed.cwd = "D:\\work\\elsewhere"
    mixed.user("OTHER-PROJECT の発言")
    mixed.cwd = "D:\\work\\Sample\\src"
    mixed.ai("戻りました。")
    mixed.write(logs)
    code, report = do_import(store, logs)
    assert code == 0 and report["unmapped"] == {"D:\\work\\sample-eval": 7, "D:\\work\\elsewhere": 1}
    assert len(records(store)) == 8 and devlog.session_ids(store) == [SID]
    assert not any("OTHER-PROJECT" in p.read_text(encoding="utf-8") or "elsewhere" in p.read_text(encoding="utf-8")
                   for p in store.rglob("*.json"))


def test_a_project_can_be_added_later(store, logs):
    other = "22222222-2222-4222-8222-222222222222"
    conversation().write(logs)
    conversation(other, "D:\\work\\second").write(logs)
    do_import(store, logs)
    before = tree(store / "intake")
    write_map(store / devlog.MAP_FILE, ((CWD, PROJECT), ("D:\\work\\second", "second")))
    code, report = do_import(store, logs)
    assert code == 0 and sum(r["accepted"] for r in report["results"]) == 7
    assert before.items() <= tree(store / "intake").items()
    assert json.loads(cli(store, "verify", "--json")[1])["by_project"] == {PROJECT: 7, "second": 7}


def test_import_needs_a_map_and_scan_does_not(tmp_path, logs):
    conversation().write(logs)
    assert cli(tmp_path / "new", "import", logs, "--apply")[0] == 1
    code, text = cli(tmp_path / "new", "scan", logs)
    assert code == 0 and "対応表に無いフォルダ: D:\\work\\sample（7 件）" in text
    assert not (tmp_path / "new").exists()


# --- 再取り込み ---


def test_reimport_adds_nothing(store, logs):
    conversation().write(logs)
    add_agent(logs)
    do_import(store, logs)
    before = tree(store)
    code, report = do_import(store, logs)
    result = report["results"][0]
    assert code == 0 and (result["status"], result["accepted"], result["duplicate"]) == ("unchanged", 0, 7)
    assert tree(store) == before


def test_growing_session_adds_only_the_new_utterances(store, logs):
    log = conversation()
    path = log.write(logs)
    do_import(store, logs)
    before = tree(store)
    log.user("続きです。")
    # 書きかけの最後の行は読まずに残す
    unfinished = json.dumps({**log.rows[-1], "uuid": "later"}).encode("utf-8")
    path.write_bytes(log.data() + unfinished[:40])
    code, report = do_import(store, logs)
    assert code == 0 and report["unfinished_lines"] == 1 and report["results"][0]["accepted"] == 1
    # 書き終わると、次の取り込みで入る。最後に改行が無いうちは、JSON として読めても待つ
    path.write_bytes(log.data() + unfinished)
    assert do_import(store, logs)[1]["results"][0]["accepted"] == 0
    path.write_bytes(log.data() + unfinished + b"\n")
    assert do_import(store, logs)[1]["results"][0]["accepted"] == 1
    assert len(records(store)) == 9 and before.items() <= tree(store).items()  # 以前の版・記録は変えない
    info = info_of(store)
    assert info["revision"] == 3 and info["utterances"][7]["previous"] == info["utterances"][6]["id"]
    assert "（前回から +1、版 3）" in cli(store, "status")[1]
    assert cli(store, "verify")[0] == 0


def test_older_copy_adds_nothing_and_keeps_the_newer_info(store, logs, tmp_path):
    log = conversation()
    log.write(tmp_path / "archive")
    log.user("続きです。")
    log.write(logs)
    add_agent(logs)
    do_import(store, logs)
    before = tree(store)
    code, report = do_import(store, tmp_path / "archive")
    assert code == 0 and report["results"][0]["status"] == devlog.OLDER_COPY and tree(store) == before


def test_subagents_are_kept_when_a_copy_lacks_their_files(store, logs, tmp_path):
    log = conversation()
    log.write(logs)
    add_agent(logs)
    do_import(store, logs)
    log.user("続きです。")
    log.write(tmp_path / "copy")
    do_import(store, tmp_path / "copy")
    assert [a["agent_id"] for a in info_of(store)["subagents"]] == ["abc"]


@pytest.mark.parametrize("change", ["earlier_text", "internal_row", "row_removed"])
def test_changed_history_is_refused(store, logs, change):
    log = conversation()
    log.write(logs)
    do_import(store, logs)
    before = tree(store)
    if change == "earlier_text":
        log.rows[1]["message"]["content"] = "保存期間は30日にします。"
    elif change == "internal_row":
        log.rows[0]["aiTitle"] = "変わった題名です"
    else:
        del log.rows[2]
    for _ in range(5):
        log.user("続きです。" * 10)
    log.write(logs)
    code, report = do_import(store, logs)
    assert code == 1 and report["results"][0]["status"] == devlog.REFUSED and tree(store) == before


def test_same_id_with_different_content_never_overwrites(store, logs):
    log = conversation()
    log.write(logs)
    # セッションの情報が無い状態（取り込みの途中）で、同じ ID の違う内容が来た
    entry = {"project": PROJECT, "source": "claude-code", "session_id": SID, "utterance_id": "u002", "speaker": "assistant",
             "speaker_id": "claude-test", "uttered_at": log.rows[2]["timestamp"], "content": "先に入っていた別の内容"}
    assert intake.submit(store / "intake", entry).ok
    before = tree(store / "intake")
    code, report = do_import(store, logs)
    result = report["results"][0]
    assert code == 1 and result["accepted"] == 0 and "conflict" in result["problems"][0] and "u002" in result["problems"][0]
    assert tree(store / "intake") == before and devlog.session_ids(store) == []


def test_conflict_found_while_writing_is_reported(store, logs, monkeypatch):
    conversation().write(logs)
    monkeypatch.setattr(intake, "submit_many", lambda s, entries: [
        intake.SubmitResult(intake.STATUS_CONFLICT, "x", ["違います"]) for _ in entries])
    code, report = do_import(store, logs)
    assert code == 1 and report["results"][0]["status"] == devlog.FAILED and devlog.session_ids(store) == []


def test_same_id_twice_in_one_log(store, logs):
    log = conversation()
    log.rows.append(dict(log.rows[1]))
    log.write(logs)
    assert do_import(store, logs)[1]["results"][0]["accepted"] == 7
    log.rows.append({**log.rows[1], "message": {"role": "user", "content": "違う内容"}})
    log.write(logs)
    before = tree(store)
    code, report = do_import(store, logs)
    assert code == 1 and "同じ発言 ID" in report["refused"][0]["problems"][0] and tree(store) == before


def test_renaming_a_project_is_refused(store, logs):
    log = conversation()
    log.write(logs)
    do_import(store, logs)
    before = tree(store)
    write_map(store / devlog.MAP_FILE, ((CWD, "renamed"),))
    log.user("改名の後の発言")  # 新しい発言だけが別の名前で入ることも無い
    log.write(logs)
    code, report = do_import(store, logs)
    assert code == 1 and "project" in report["results"][0]["problems"][0]
    after = tree(store)
    assert {k: v for k, v in after.items() if k != devlog.MAP_FILE} == {k: v for k, v in before.items() if k != devlog.MAP_FILE}


# --- 途中で止まったとき ---

CRASH = """
import os, sys
from ai_context_memory import devlog, intake
publish, left = intake._publish_exclusive, [int(sys.argv[1])]
def crash(temporary, final):
    left[0] -= 1
    if left[0] == 0 and sys.argv[2] == "before":
        os._exit(9)
    publish(temporary, final)
    if left[0] == 0:
        os._exit(9)
intake._publish_exclusive = crash
sys.exit(devlog.main(["--store", sys.argv[3], "import", sys.argv[4], "--apply"], open(os.devnull, "w")))
"""


@pytest.mark.parametrize("position", ["before", "after"])
@pytest.mark.parametrize("step", [1, 4, 7, 8])  # 発言は7件。8 はセッションの情報
def test_killed_import_is_completed_by_running_again(store, logs, step, position):
    conversation().write(logs)
    add_agent(logs)
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    done = subprocess.run([sys.executable, "-c", CRASH, str(step), position, str(store), str(logs)], env=env, timeout=60)
    assert done.returncode == 9
    finished = (step, position) == (8, "after")
    saved = min(step if position == "after" else step - 1, 7)
    assert len(records(store)) == saved and bool(devlog.session_ids(store) and devlog.read_revisions(store, SID)[0]) == finished
    if not finished and saved:
        code, text = cli(store, "verify")
        assert code == 2 and "取り込みの途中" in text
    code, report = do_import(store, logs)  # 止まったプロセスのロックは残らない
    result = report["results"][0]
    assert code == 0 and (result["accepted"], result["duplicate"]) == (7 - saved, saved)
    assert len(records(store)) == 7 and len(devlog.read_revisions(store, SID)[0]) == 1
    code, text = cli(store, "verify", "--json")
    assert code == 0 and json.loads(text)["temporary_files"] == (1 if position == "before" else 0)


def test_failed_writes_leave_the_session_unfinished(store, logs, monkeypatch):
    conversation().write(logs)

    def full(*args):
        raise OSError("disk full")
    with monkeypatch.context() as m:
        m.setattr(devlog, "_write_revision", full)
        code, report = do_import(store, logs)
        assert code == 1 and report["results"][0]["status"] == devlog.FAILED
    assert do_import(store, logs)[0] == 0 and cli(store, "verify")[0] == 0


def test_only_one_import_runs_at_a_time(store, logs, capsys):
    conversation().write(logs)
    with devlog.FileLock(store / devlog.LOCK_FILE):
        assert cli(store, "import", logs, "--apply")[0] == 1
    assert "ロック" in capsys.readouterr().err and records(store) == {}


# --- 形式が変わったとき ---


def test_unknown_kinds_are_reported_and_the_rest_continues(store, logs):
    log = conversation()
    log.meta("brand-new-row")
    log.add("attachment", attachment={"type": "new-attachment"})
    log.add("system", subtype="new-subtype")
    log.user("知らない発言元", origin={"kind": "robot"})
    log.queued("発言元なし", origin=None)
    log.add("assistant", message={"content": [{"type": "text", "text": "文"}, {"type": "new-block"}]})
    log.write(logs)
    code, report = do_import(store, logs)
    assert code == 2 and report["results"][0]["accepted"] == 8 and report["rows"]["unknown"] == 5
    assert set(report["unknown"]) == {"type=brand-new-row", "attachment type=new-attachment", "system subtype=new-subtype",
                                      "user origin=robot", "queued_command origin=None", "assistant block=new-block"}


@pytest.mark.parametrize("damage", ["uuid", "timestamp", "cwd", "parentUuid", "message", "naive_time", "session", "json", "list"])
def test_unreadable_session_is_refused_whole_and_others_continue(store, logs, damage):
    log = conversation()
    path = log.write(logs)
    if damage == "naive_time":
        log.rows[2]["timestamp"] = "2026-12-20T10:00:00"
    elif damage == "session":
        log.rows[2]["sessionId"] = "another"
    elif damage not in ("json", "list"):
        del log.rows[2][damage]
    lines = log.data().split(b"\n")
    if damage in ("json", "list"):
        lines[2] = b'{"broken' if damage == "json" else b"[]"
    path.write_bytes(b"\n".join(lines))
    conversation("22222222-2222-4222-8222-222222222222").write(logs)
    code, report = do_import(store, logs)
    assert code == 1 and [r["session_id"] for r in report["refused"]] == [SID]
    assert len(records(store)) == 7 and SID not in devlog.session_ids(store)
    assert sum(report["rows"].values()) + report["refused_lines"] == report["lines"]


def test_text_that_intake_cannot_hold_is_refused_not_altered(store, logs):
    log = conversation()
    path = log.write(logs)
    path.write_bytes(path.read_bytes().replace("調べます。".encode(), b"\\ud800"))
    code, report = do_import(store, logs)
    assert code == 1 and "サロゲート" in report["results"][0]["problems"][0] and records(store) == {}


# --- 元のログ・ほかの保存先への影響 ---


def test_source_logs_and_memory_store_are_untouched(store, logs, tmp_path):
    conversation().write(logs)
    add_agent(logs)
    memory = tmp_path / "memory"
    (memory / "events").mkdir(parents=True)
    (memory / "decisions.jsonl").write_text("{}\n", encoding="utf-8")
    before, memory_before = tree(logs), tree(memory)
    for args in (("scan", logs), ("import", logs), ("import", logs, "--apply"), ("status",), ("show", SID), ("verify",)):
        assert cli(store, *args)[0] == 0
    assert tree(logs) == before and tree(memory) == memory_before
    # 記憶ストア・ログのフォルダ・その中や上は、保存先にできない
    write_map(tmp_path / "map.json")
    for bad in (memory, logs, logs / "inside", tmp_path):
        assert cli(bad, "import", logs, "--apply", "--map", tmp_path / "map.json")[0] == 1
    assert tree(logs) == before and tree(memory) == memory_before and not (logs / "inside").exists()


def test_import_without_apply_writes_nothing(store, logs):
    conversation().write(logs)
    before = tree(store)
    assert cli(store, "import", logs) == cli(store, "scan", logs)
    assert tree(store) == before


def test_module_does_not_load_ai_or_the_chat_cli():
    code = ("import sys; import ai_context_memory.devlog; "
            "print([m for m in ('llm', 'chat', 'cli', 'confirmation') if 'ai_context_memory.' + m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(SRC)}, capture_output=True, text=True)
    assert out.stdout.strip() == "[]", out.stderr


# --- 読むとき ---


def test_show_can_be_limited_to_final_answers(store, logs):
    log = conversation()
    log.user("<pasted_content id=\"1\">\n次は表示です。</pasted_content>")
    log.ai("\x1b[31m赤\x1b[0m")
    log.write(logs)
    add_agent(logs)
    do_import(store, logs)
    everything, finals = cli(store, "show", SID[:8])[1], cli(store, "show", SID, "--final-only")[1]
    assert "調べます。" in everything and "調べます。" not in finals
    for text in ("90日にしました。", "青にしました。", "途中ですが、色は青で。", "圧縮をまたぐ"):
        assert text in everything and text in finals
    assert "[サブエージェント Explore abc]" in everything
    assert everything.count("同文 #") == 2  # 囲みと空白だけが違う発言。記録は2件とも残る
    assert "\x1b" not in everything and "\\x1b[31m赤" in everything


def test_show_reports_unknown_sessions(store, logs):
    conversation().write(logs)
    conversation("11111111-2222-4222-8222-222222222222").write(logs)
    do_import(store, logs)
    assert cli(store, "show", "11111111")[0] == 1 and cli(store, "show", "9")[0] == 1
    assert cli(store, "show", "11111111-2")[0] == 0


@pytest.mark.parametrize("damage", ["record_removed", "record_edited", "record_replaced", "info_edited", "info_removed", "first_revision_removed"])
def test_verify_finds_damage(store, logs, damage):
    log = conversation()
    log.write(logs)
    do_import(store, logs)
    log.user("続きです。")
    log.write(logs)
    do_import(store, logs)
    record = intake.record_path(store / "intake", intake.record_id_for("claude-code", SID, "u002"))
    revisions = [store / "sessions" / SID / f"{name}.json" for name, _ in devlog.read_revisions(store, SID)[0]]
    if damage == "record_removed":
        record.unlink()
    elif damage == "record_edited":
        record.write_text(record.read_text(encoding="utf-8").replace("調べます", "決めました"), encoding="utf-8")
    elif damage == "record_replaced":  # 記録のハッシュまで作り直した書き換え
        data = json.loads(record.read_text(encoding="utf-8"))
        rebuilt, _ = intake.build_record({k: data[k] for k in intake.INPUT_KEYS} | {"content": "決めました"})
        record.write_text(json.dumps(rebuilt), encoding="utf-8")
    elif damage == "info_edited":
        revisions[-1].write_text(revisions[-1].read_text(encoding="utf-8").replace("別の話題", "違う話題"), encoding="utf-8")
    elif damage == "info_removed":
        for path in revisions:
            path.unlink()
    else:
        revisions[0].unlink()
    code, text = cli(store, "verify")
    assert code == (2 if damage == "info_removed" else 1), text
    if damage in ("record_edited", "info_edited", "first_revision_removed"):  # 壊れたものの上に書き足さない
        before = tree(store)
        assert do_import(store, logs)[0] == 1 and tree(store) == before


# --- 独立レビュー（2026-12-22）の指摘 ---

SID_A, SID_B, SID_C = (f"{c}0000000-1111-4111-8111-111111111111" for c in "abc")


def tool_call(call_id):
    return {"model": "m", "content": [{"type": "tool_use", "id": call_id, "name": "Bash"}]}


UNEXPECTED = {
    "attachment_text": lambda g: g.add("attachment", attachment="SECRET 本文"),
    "attachment_list": lambda g: g.add("attachment", attachment=["SECRET"]),
    "type_list": lambda g: g.meta(["SECRET"]),
    "type_sentence": lambda g: g.meta("SECRET の本文"),
    "subtype_dict": lambda g: g.add("system", subtype={"SECRET": 1}),
    "attachment_type_list": lambda g: g.add("attachment", attachment={"type": ["SECRET"]}),
    "origin_kind_list": lambda g: g.user("SECRET", origin={"kind": ["human"]}),
    "origin_without_kind": lambda g: g.user("SECRET", origin={"by": "x"}),
    "flag_is_text": lambda g: g.user("SECRET", isSidechain="no"),  # サブエージェント側の行として捨てない
    "human_marked_as_injection": lambda g: g.user("SECRET", isMeta=True),
    "human_marked_as_summary": lambda g: g.user("SECRET", isCompactSummary=True),
    "text_beside_tool_result": lambda g: g.user([{"type": "tool_result", "tool_use_id": "t", "content": "r"},
                                                 {"type": "text", "text": "SECRET"}]),
    "block_type_dict": lambda g: g.user([{"type": {"SECRET": 1}}]),
    "queued_new_block": lambda g: g.queued([{"type": "new-block", "value": "SECRET"}]),
    "tool_use_id_list": lambda g: g.add("assistant", message=tool_call(["SECRET"])),
    "tool_result_id_dict": lambda g: g.user([{"type": "tool_result", "tool_use_id": {"SECRET": 1}, "content": "r"}]),
    "tool_row_parent_list": lambda g: g.add("assistant", message=tool_call("t"), parentUuid=["SECRET"]),
    "uuid_list": lambda g: g.rows.append({**g.rows[-1], "type": "system", "subtype": "informational", "uuid": ["SECRET"]}),
    "boundary_without_uuid": lambda g: g.meta("system", subtype="compact_boundary"),
}


@pytest.mark.parametrize("shape", UNEXPECTED)
def test_unexpected_shapes_are_reported_and_nothing_else_stops(store, logs, shape):
    conversation(SID_A).write(logs)
    damaged = conversation(SID_B)
    UNEXPECTED[shape](damaged)
    damaged.write(logs)
    conversation(SID_C).write(logs)
    code, report = do_import(store, logs)
    assert code == 2 and [r["accepted"] for r in report["results"]] == [7, 7, 7]  # 読める発言は、同じセッションのものも入る
    assert report["unknown"] and all(found == [SID_B] for found in report["unknown_sessions"].values())
    code, text = cli(store, "scan", logs)
    assert code == 2 and SID_B in text and "SECRET" not in text + json.dumps(report)  # 中身は報告に写さない


UNREADABLE = {
    "queued_prompt_renamed": lambda g: g.add("attachment", attachment={"type": "queued_command", "text": "SECRET",
                                                                       "origin": {"kind": "human"}}),
    "queued_prompt_dict": lambda g: g.queued({"text": "SECRET"}),
    "content_list_of_text": lambda g: g.user(["SECRET"]),
    "content_dict": lambda g: g.user({"text": "SECRET"}),
    "user_text_renamed": lambda g: g.user([{"type": "text", "content": "SECRET"}]),
    "assistant_text_renamed": lambda g: g.add("assistant", message={"model": "m", "content": [{"type": "text", "value": "SECRET"}]}),
    "parent_number": lambda g: g.user("SECRET", parentUuid=5),
    "parent_empty": lambda g: g.user("SECRET", parentUuid=""),
}


@pytest.mark.parametrize("shape", UNREADABLE)
def test_utterance_that_cannot_be_read_refuses_its_session(store, logs, shape):
    conversation(SID_A).write(logs)
    damaged = conversation(SID_B)
    UNREADABLE[shape](damaged)
    damaged.write(logs)
    conversation(SID_C).write(logs)
    code, report = do_import(store, logs)
    assert code == 1 and [r["status"] for r in report["results"]] == ["imported", "refused", "imported"]
    assert [r["session_id"] for r in report["refused"]] == [SID_B] and "行目" in report["refused"][0]["problems"][0]
    assert devlog.session_ids(store) == [SID_A, SID_C] and len(records(store)) == 7  # 発言の ID は A と C で同じ
    assert "SECRET" not in json.dumps(report, ensure_ascii=False)


def test_unforeseen_error_while_reading_is_kept_to_its_session(store, logs, monkeypatch):
    for session_id in (SID_A, SID_B, SID_C):
        conversation(session_id).write(logs)
    classify = devlog.classify

    def failing(row):
        if row.get("sessionId") == SID_B and row.get("uuid") == "u002":
            raise KeyError("SECRET")
        return classify(row)
    monkeypatch.setattr(devlog, "classify", failing)
    code, report = do_import(store, logs)
    assert code == 1 and [r["status"] for r in report["results"]] == ["imported", "refused", "imported"]
    assert "KeyError" in report["refused"][0]["problems"][0] and "SECRET" not in json.dumps(report)


def test_a_row_without_its_parent_item_is_not_taken_as_the_start(store, logs):
    log = conversation()
    call = next(r for r in log.rows if r["type"] == "assistant" and r["message"]["content"][0]["type"] == "tool_use")
    del call["parentUuid"]
    log.write(logs)
    code, report = do_import(store, logs)
    assert code == 2 and report["links"]["start"] == 1 and report["missing_links"] == 1


# 圧縮の境目の logicalParentUuid が読めない形。どれも、前の行を確かめられない
BOUNDARY_WITHOUT_PARENT = {
    "removed": lambda b: b.pop("logicalParentUuid"),
    "null": lambda b: b.update(logicalParentUuid=None),
    "renamed": lambda b: b.update(logicalParent=b.pop("logicalParentUuid")),
    "empty": lambda b: b.update(logicalParentUuid=""),
    "number": lambda b: b.update(logicalParentUuid=5),
}
BOUNDARY_UNKNOWN = "system compact_boundary（logicalParentUuid なし）"


def boundary_of(log):
    return next(r for r in log.rows if r.get("subtype") == "compact_boundary")


def after_compaction(store, session_id=SID):
    """圧縮と、圧縮の後の最初の発言の (前の発言, つながり)。"""
    info = info_of(store, session_id)
    first = next(u for u in info["utterances"] if records(store)[u["id"]]["content"] == "次は表示です。")
    return [(x["previous"], x["link"]) for x in (info["compactions"][0], first)]


@pytest.mark.parametrize("shape", BOUNDARY_WITHOUT_PARENT)
def test_compaction_without_its_parent_is_not_taken_as_the_start(store, logs, shape):
    conversation(SID_A).write(logs)
    damaged = conversation(SID_B)
    BOUNDARY_WITHOUT_PARENT[shape](boundary_of(damaged))
    damaged.write(logs)
    for command in (["scan"], ["import", "--apply"], ["import", "--apply"]):  # 再実行しても、問題なしにはならない
        code, text = cli(store, command[0], logs, *command[1:], "--json")
        report = json.loads(text)
        assert code == 2 and report["missing_links"] == 2
        assert report["links"]["start"] == 2 and report["links"]["missing"] == 1  # 先頭は、2つのセッションの本当の先頭だけ
        assert report["unknown"] == {BOUNDARY_UNKNOWN: 1} and report["unknown_sessions"] == {BOUNDARY_UNKNOWN: [SID_B]}
    assert after_compaction(store, SID_B) == [(None, "missing")] * 2  # 前の発言を推測で補わない
    assert [link for _, link in after_compaction(store, SID_A)] == ["across_compaction"] * 2
    code, text = cli(store, "verify", "--json")
    assert code == 2 and json.loads(text)["errors"] == [] and all(SID_B in line for line in json.loads(text)["incomplete"])
    assert "つながりを確認できない" in cli(store, "show", SID_B)[1] and "つながりを確認できない" not in cli(store, "show", SID_A)[1]


def test_compaction_pointing_to_an_absent_row_is_missing(store, logs):
    log = conversation()
    boundary_of(log)["logicalParentUuid"] = "no-such-row"
    log.write(logs)
    code, report = do_import(store, logs)
    assert code == 2 and report["missing_links"] == 2 and report["links"]["start"] == 1
    assert report["unknown"] == {} and after_compaction(store) == [(None, "missing")] * 2  # 項目はあるので、形の問題ではない


def test_intact_compaction_ends_normally(store, logs):
    conversation().write(logs)
    code, report = do_import(store, logs)
    assert code == 0 and report["missing_links"] == 0 and report["unknown"] == {} and report["links"]["start"] == 1
    assert [link for _, link in after_compaction(store)] == ["across_compaction"] * 2
    assert cli(store, "verify")[0] == 0


def test_damaged_compaction_added_later_keeps_what_was_saved(store, logs):
    log = conversation()
    log.write(logs)
    do_import(store, logs)
    before, links = tree(store), [(u["id"], u["link"]) for u in info_of(store)["utterances"]]
    log.compact()
    del log.rows[-2]["logicalParentUuid"]
    log.user("2回目の圧縮の後")
    log.write(logs)
    code, report = do_import(store, logs)
    info = info_of(store)
    assert code == 2 and report["results"][0]["accepted"] == 1 and before.items() <= tree(store).items()
    assert [(u["id"], u["link"]) for u in info["utterances"]] == [*links, (log.last, "missing")]
    assert [c["link"] for c in info["compactions"]] == ["across_compaction", "missing"]


def test_link_saved_as_the_start_by_an_older_rule_is_corrected_by_a_new_revision(store, logs, monkeypatch):
    log = conversation()
    del boundary_of(log)["logicalParentUuid"]
    log.write(logs)
    with monkeypatch.context() as m:
        real = devlog._Chain.before
        m.setattr(devlog._Chain, "before", lambda self, uuid: (None, "start") if real(self, uuid)[1] == "missing" else real(self, uuid))
        do_import(store, logs)
    before = tree(store)
    assert after_compaction(store) == [(None, "start")] * 2
    code, report = do_import(store, logs)
    assert code == 2 and report["results"][0]["accepted"] == 0 and before.items() <= tree(store).items()
    assert after_compaction(store) == [(None, "missing")] * 2 and info_of(store)["revision"] == 2


# 保存先


@pytest.fixture
def places(tmp_path, logs):
    """リポジトリと記憶ストア（最上位・data・events）。"""
    conversation().write(logs)
    write_map(tmp_path / "map.json")
    (tmp_path / "area" / "repo" / ".git").mkdir(parents=True)
    (tmp_path / "area" / "repo" / "docs").mkdir()
    (tmp_path / "area" / "memory" / "data").mkdir(parents=True)
    (tmp_path / "area" / "memory" / "data" / "decisions.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "events-only" / "events").mkdir(parents=True)
    (tmp_path / "events-only" / "events" / "store.json").write_text("{}", encoding="utf-8")
    return tmp_path


def everything(folder):
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*"))


def refused_store(places, logs, store, capsys):
    before = everything(places), tree(places)
    code = devlog.main(["--store", str(store), "import", str(logs), "--apply", "--map", str(places / "map.json")], io.StringIO())
    assert code == 1 and "保存先" in capsys.readouterr().err
    assert (everything(places), tree(places)) == before  # フォルダもロックファイルも作らない


@pytest.mark.parametrize("where", [
    "area/repo", "area/repo/docs", "area/repo/new/sub", "area/repo/.git/x", "area/memory", "area/memory/data", "area/memory/data/x",
    "area/memory/data/events", "area/memory/other/x", "area", "events-only", "events-only/events/x", "events-only/new",
    "area/safe/../repo/docs", "logs", "logs/x", "."])
def test_store_may_not_overlap_a_repository_or_memory_store(places, logs, capsys, where):
    refused_store(places, logs, f"{places}/{where}", capsys)


def test_store_is_checked_at_its_real_place(places, logs, capsys, monkeypatch):
    link_folder(places / "link", places / "area" / "repo" / "docs")
    link_folder(places / "logs-link", logs)
    (places / "area" / "repo" / "gone").mkdir()
    link_folder(places / "dangling", places / "area" / "repo" / "gone")
    (places / "area" / "repo" / "gone").rmdir()  # リンク先が無くなったリンク
    for where in ("link", "link/new", "logs-link/x", "dangling"):
        refused_store(places, logs, places / where, capsys)
    monkeypatch.chdir(places / "area" / "repo" / "docs")
    for where in ("x", "../../memory/data/x"):
        refused_store(places, logs, where, capsys)
    if os.name == "nt":
        refused_store(places, logs, str(places / "LOGS" / "x"), capsys)
        refused_store(places, logs, "\\\\?\\" + str(places / "logs" / "x"), capsys)


def test_store_with_a_link_inside_is_refused(places, logs, capsys):
    """保存先の中の intake などがリンクだと、別の場所へ書くことになる。"""
    (places / "good").mkdir()
    link_folder(places / "good" / "intake", places / "area" / "repo" / "docs")
    refused_store(places, logs, places / "good", capsys)


def test_store_that_cannot_be_checked_is_refused(places, logs, capsys, monkeypatch):
    (places / "good" / "inside").mkdir(parents=True)

    def denied(*args, **kwargs):
        raise PermissionError("denied")
    for name in ("scandir", "lstat"):
        with monkeypatch.context() as m:
            m.setattr(devlog.os, name, denied)
            with pytest.raises(devlog.DevlogError, match="確かめられない"):
                devlog.check_store(places / "good", logs)
    if os.name == "nt":  # 共有フォルダは、上のフォルダに何があるかを確かめられない
        with monkeypatch.context() as m:
            m.setattr(devlog.os.path, "realpath", lambda *a, **k: "\\\\server\\share\\x")
            with pytest.raises(devlog.DevlogError, match="このマシンのドライブの中"):
                devlog.check_store("X:\\x", logs)


def test_separate_store_is_accepted(places, logs):
    (places / "real").mkdir()
    link_folder(places / "to-real", places / "real")
    wheres = [str(places / where) for where in ("new/deep", "area/repo-devlog", "to-real/store")]
    if os.name == "nt":
        wheres.append("\\\\?\\" + str(places / "long-form"))
    for where in wheres:
        for expected in (7, 0):  # 2回目は、取り込み済みの保存先として検査される
            code, text = cli(where, "import", logs, "--apply", "--json", "--map", places / "map.json")
            assert code == 0 and json.loads(text)["results"][0]["accepted"] == expected
    assert (places / "real" / "store" / "intake").is_dir()


# 対応表から外したとき


@pytest.mark.parametrize("interrupted", [False, True])
def test_removing_a_project_from_the_map_is_refused(store, logs, monkeypatch, interrupted):
    conversation().write(logs)
    with monkeypatch.context() as m:
        if interrupted:  # 発言の記録だけがあり、セッションの情報が無い
            m.setattr(devlog, "_write_revision", lambda *a: (_ for _ in ()).throw(OSError("stopped")))
        do_import(store, logs)
    write_map(store / devlog.MAP_FILE, (("D:\\work\\another", "another"),))
    before = tree(store)
    code, report = do_import(store, logs)
    assert code == 1 and report["results"][0]["status"] == devlog.REFUSED and tree(store) == before
    assert "取り込み済みの発言 7 件" in report["results"][0]["problems"][0]


# サブエージェントの対応


@pytest.mark.parametrize("lost", ["meta", "meta_items", "log"])
def test_confirmed_subagent_survives_a_poorer_copy(store, logs, lost):
    log = conversation()
    log.write(logs)
    add_agent(logs)
    do_import(store, logs)
    confirmed = info_of(store)["subagents"]
    folder = logs / SID / "subagents"
    if lost == "meta_items":
        (folder / "agent-abc.meta.json").write_text("{}", encoding="utf-8")
    else:
        (folder / {"meta": "agent-abc.meta.json", "log": "agent-abc.jsonl"}[lost]).unlink()
    for _ in range(2):
        do_import(store, logs)
        assert info_of(store)["subagents"] == confirmed and info_of(store)["revision"] == 1
        assert cli(store, "verify")[0] == 0
    log.user("続きです。")
    log.write(logs)
    do_import(store, logs)
    assert info_of(store)["subagents"] == confirmed and info_of(store)["revision"] == 2


def test_nested_subagent_survives_a_poorer_copy(store, logs):
    conversation().write(logs)
    add_agent(logs, rows=[{"type": "assistant", "uuid": "x1", "message": tool_call("toolu_inner")}])
    add_agent(logs, agent="child", tool_use_id="toolu_inner")
    do_import(store, logs)
    confirmed = info_of(store)["subagents"]
    (logs / SID / "subagents" / "agent-abc.jsonl").write_text("", encoding="utf-8")
    do_import(store, logs)
    assert info_of(store)["subagents"] == confirmed and confirmed[1]["parent_agent"] == "abc"


def test_contradicting_subagent_is_refused(store, logs):
    log = conversation()
    log.tool("Agent", "toolu_other")
    log.write(logs)
    add_agent(logs)
    do_import(store, logs)
    log.user("続きです。")
    log.write(logs)
    add_agent(logs, tool_use_id="toolu_other")
    before = tree(store)
    code, report = do_import(store, logs)
    assert code == 1 and "tool_use_id" in report["results"][0]["problems"][0] and tree(store) == before


def test_subagent_follows_utterances_added_by_the_map(store, logs):
    """対象の発言が増えて直前の発言が変わるのは、食い違いではない。"""
    log = conversation()
    log.rows[2]["cwd"] = "D:\\work\\second"  # サブエージェントを呼ぶ直前の AI の文
    log.write(logs)
    add_agent(logs)
    do_import(store, logs)
    assert info_of(store)["subagents"][0]["previous"] == "u001"
    write_map(store / devlog.MAP_FILE, ((CWD, PROJECT), ("D:\\work\\second", "second")))
    (logs / SID / "subagents" / "agent-abc.meta.json").unlink()
    do_import(store, logs)
    assert (info_of(store)["subagents"][0]["previous"], info_of(store)["subagents"][0]["link"]) == ("u002", "previous")


# 試験の不足


@pytest.mark.parametrize("case", ["unseen_utterance", "record_missing"])
def test_older_copy_that_does_not_fit_is_refused(store, logs, tmp_path, case):
    log = conversation()
    log.user("続きです。" * 100)
    log.write(logs)
    do_import(store, logs)
    copy = conversation()
    if case == "unseen_utterance":
        copy.user("別の続き", uuid="only-here")
    else:
        intake.record_path(store / "intake", intake.record_id_for("claude-code", SID, "u002")).unlink()
    copy.write(tmp_path / "archive")
    before = tree(store)
    code, report = do_import(store, tmp_path / "archive")
    assert code == 1 and report["results"][0]["status"] == devlog.REFUSED and tree(store) == before
    expected = {"unseen_utterance": "新しい方のログを使ってください", "record_missing": "verify で確認してください"}[case]
    assert expected in report["results"][0]["problems"][0]


def test_utterance_dropped_by_a_changed_rule_is_refused(store, logs, monkeypatch):
    """取り込みの後で分類の規則が変わり、以前の発言が対象でなくなっても、黙って減らさない。"""
    conversation().write(logs)
    do_import(store, logs)
    before, classify = tree(store), devlog.classify
    monkeypatch.setattr(devlog, "classify", lambda row: ("injection", None) if row.get("uuid") == "u002" else classify(row))
    code, report = do_import(store, logs)
    assert code == 1 and "発言 1 件" in report["results"][0]["problems"][0] and tree(store) == before


def test_sidechain_rows_are_left_out(store, logs):
    log = conversation()
    log.user("サブエージェントへの指示", isSidechain=True)
    log.ai("サブエージェントの文", isSidechain=True)
    log.write(logs)
    code, report = do_import(store, logs)
    assert code == 0 and report["rows"]["sidechain"] == 2 and len(records(store)) == 7
    assert not any("サブエージェント" in r["content"] for r in records(store).values())


def test_queued_utterance_is_the_users(store, logs):
    conversation().write(logs)
    do_import(store, logs)
    queued = next(u["id"] for u in info_of(store)["utterances"] if u["kind"] == "user_queued")
    assert (records(store)[queued]["speaker"], records(store)[queued]["speaker_id"]) == ("user", None)


def test_windows_and_other_paths_are_kept_apart():
    project_map = devlog.ProjectMap([("/d/work", "posix"), ("D:\\work", "windows"), ("\\\\server\\work", "share")])
    expected = {"/d/work/x": "posix", "d:/WORK/x": "windows", "\\\\SERVER\\work\\x": "share", "/D/work/x": None, "/server/work/x": None}
    assert {k: project_map.project_for(k) for k in expected} == expected


def test_circular_links_end_and_are_reported(store, logs):
    log = Log()
    first = log.add("system", subtype="informational")
    log.add("system", subtype="informational")
    log.rows[0]["parentUuid"] = log.last  # 発言ではない行どうしの循環
    log.user("循環の後の発言")
    a, b = log.user("甲"), log.user("乙")
    log.rows[3]["parentUuid"] = b  # 発言どうしの循環
    log.write(logs)
    code, report = do_import(store, logs)
    items = {u["id"]: u for u in info_of(store)["utterances"]}
    assert code == 2 and report["missing_links"] == 1 and first not in items
    assert (items["u003"]["link"], items[a]["previous"], items[b]["previous"]) == ("missing", b, a)
    assert sorted(u["id"] for u in devlog.ordered(list(items.values()))) == ["u003", a, b]
    assert cli(store, "show", SID)[0] == 0


@pytest.mark.parametrize("step, position", [(1, "before"), (1, "after"), (3, "after"), (4, "before")])  # 発言3件と、4 は新しい版
def test_killed_import_of_added_utterances_is_completed(store, logs, step, position):
    log = conversation()
    log.write(logs)
    do_import(store, logs)
    before = tree(store)
    for text in ("続き1", "続き2", "続き3"):
        log.user(text)
    log.write(logs)
    done = subprocess.run([sys.executable, "-c", CRASH, str(step), position, str(store), str(logs)],
                          env={**os.environ, "PYTHONPATH": str(SRC)}, timeout=60)
    saved = min(step if position == "after" else step - 1, 3)
    assert done.returncode == 9 and len(records(store)) == 7 + saved and info_of(store)["revision"] == 1
    assert cli(store, "verify")[0] == (2 if saved else 0)
    code, report = do_import(store, logs)
    assert code == 0 and report["results"][0]["accepted"] == 3 - saved
    assert len(records(store)) == 10 and info_of(store)["revision"] == 2 and cli(store, "verify")[0] == 0
    assert before.items() <= tree(store).items()


def test_verify_finds_a_missing_parent_and_fewer_utterances(store, logs):
    """ハッシュは合っているが、中身のつじつまが合わない版。"""
    conversation().write(logs)
    do_import(store, logs)
    revisions, _ = devlog.read_revisions(store, SID)
    info = devlog._core(revisions[-1][1])
    gone = info["utterances"][1]["id"]
    devlog._write_revision(store, {**info, "utterances": [u for u in info["utterances"] if u["id"] != gone]}, revisions)
    code, text = cli(store, "verify", "--json")
    details = [e["detail"] for e in json.loads(text)["errors"]]
    assert code == 1 and any("発言が 1 件減っています" in d for d in details) and f"前の発言がありません: {gone}" in details
