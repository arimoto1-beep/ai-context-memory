"""MVP18：記録の自動更新（UserPromptSubmit フック）。delivery.py と context_cli の --on-prompt のテスト。AI は呼ばない。

セッション記録（transcript）は、Claude Code 2.1.348 の実際の記録と同じ形（uuid・parentUuid・promptId、
attachment.type=hook_success、compact_boundary）を最小限に作る。
"""

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ai_context_memory import context_cli as cli
from ai_context_memory import delivery

sys.path.insert(0, str(Path(__file__).parent))
from test_context import PROJECT, Clock, add, change, migrating_store, tree  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# 実際の設定と同じ形のフックのコマンド（セッション記録の attachment.command に残る）
ACM_HOOK_COMMAND = ('out=$("D:/py.exe" -m ai_context_memory.context_cli context --project P --store "D:/s/decisions.jsonl"'
                    ' --repo . --hook')
ACM_HOOK_TAIL = ") && printf '%s\\n' \"$out\" || printf '%s\\n' 'failed'; exit 0"


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    monkeypatch.delenv("ACM_PROJECT", raising=False)
    monkeypatch.delenv("ACM_DECISIONS_FILE", raising=False)


@pytest.fixture
def store(tmp_path):
    return migrating_store(tmp_path / "mem" / "decisions.jsonl")


def hook_block(store, *extra):
    """SessionStart フックと同じ出力（--hook）。"""
    out = io.StringIO()
    cli.main(["context", "--project", PROJECT, "--store", str(store), "--hook", *map(str, extra)], out=out, err=io.StringIO())
    return out.getvalue()


def on_prompt(store, hook_input, *extra):
    out = io.StringIO()
    stdin = io.StringIO(hook_input if isinstance(hook_input, str) else json.dumps(hook_input))
    code = cli.main(["context", "--project", PROJECT, "--store", str(store), "--hook", "--on-prompt", *map(str, extra)],
                    out=out, err=io.StringIO(), stdin=stdin)
    assert code == 0
    return out.getvalue()


class Transcript:
    """セッション記録を作る。各行は uuid と parentUuid でつながる。"""

    def __init__(self, path):
        self.path = Path(path)
        self.lines = []
        self.last = None
        self.n = 0

    def _uuid(self):
        self.n += 1
        return f"u{self.n:04d}"

    def entry(self, data, parent="last"):
        uuid = self._uuid()
        data = {"uuid": uuid, "parentUuid": self.last if parent == "last" else parent, **data}
        self.lines.append(json.dumps(data, ensure_ascii=False))
        self.last = uuid
        return uuid

    def hook(self, name, content, parent="last", command=None):
        event = name.split(":")[0]
        if command is None:
            command = ACM_HOOK_COMMAND + (" --on-prompt" if event == "UserPromptSubmit" else "") + ACM_HOOK_TAIL
        att = {"type": "hook_success", "hookName": name, "hookEvent": event, "content": content.rstrip("\n"),
               "stdout": content, "exitCode": 0, "command": command}
        return self.entry({"type": "attachment", "attachment": att}, parent)

    def prompt(self, prompt_id, text="質問", parent="last"):
        return self.entry({"type": "user", "promptId": prompt_id, "message": {"role": "user", "content": text}}, parent)

    def answer(self, text="回答"):
        uuid = self.entry({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}})
        self.turn_end()
        return uuid

    def turn_end(self, leaf=None):
        """ターンの終わりに Claude Code が書く last-prompt の行（次のプロンプトがつながる行）。"""
        self.lines.append(json.dumps({"type": "last-prompt", "lastPrompt": "質問", "leafUuid": leaf or self.last}))

    def compact(self):
        logical = self.last
        uuid = self._uuid()
        self.lines.append(json.dumps({"type": "system", "subtype": "compact_boundary", "uuid": uuid, "parentUuid": None,
                                      "logicalParentUuid": logical}))
        self.last = uuid
        return self.entry({"type": "user", "isCompactSummary": True, "message": {"role": "user", "content": "要約"}})

    def other(self, data):
        """uuid の無い行（Claude Code の内部の記録）。"""
        self.lines.append(json.dumps(data))

    def save(self):
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        return str(self.path)


def found(t, prompt_id):
    return delivery.latest_delivered_block(t.save(), prompt_id)


# --- delivery：文脈にある最新のブロック ---


def test_first_prompt_without_transcript_is_no_block(tmp_path):
    r = delivery.latest_delivered_block(str(tmp_path / "none.jsonl"), "p1")
    assert r["status"] == delivery.NO_BLOCK and not (tmp_path / "none.jsonl").exists()


@pytest.mark.parametrize("path, prompt_id", [(None, "p1"), ("x.jsonl", None), ("", "p1")])
def test_missing_hook_input_fields_are_unverifiable(path, prompt_id):
    assert delivery.latest_delivered_block(path, prompt_id)["status"] == delivery.UNVERIFIABLE


def test_finds_the_session_start_block_from_a_later_prompt(tmp_path, store):
    t = Transcript(tmp_path / "t.jsonl")
    t.other({"type": "session-owner"})
    t.hook("SessionStart:startup", hook_block(store), parent=None)
    t.prompt("p1")
    t.answer()
    t.prompt("p2")
    r = found(t, "p2")
    assert r["status"] == delivery.FOUND and r["hook"] == "SessionStart:startup"
    assert r["block"].startswith("<<<ACM-CONTEXT BEGIN outcome=obtained") and r["block"].endswith(">>>")


def test_the_newest_block_on_the_chain_wins(tmp_path, store):
    t = Transcript(tmp_path / "t.jsonl")
    t.hook("SessionStart:startup", "<<<ACM-CONTEXT BEGIN outcome=failed retrieval=store_missing>>>\n古い\n"
           "<<<ACM-CONTEXT END outcome=failed retrieval=store_missing>>>", parent=None)
    t.prompt("p1")
    t.hook("UserPromptSubmit", "理由の1行\n" + hook_block(store))
    t.answer()
    t.prompt("p2")
    t.hook("UserPromptSubmit", "忘れないAI: 確認しました（ブロックではない1行）")
    t.answer()
    t.prompt("p3")
    r = found(t, "p3")
    assert r["hook"] == "UserPromptSubmit" and "outcome=obtained" in r["block"]


@pytest.mark.parametrize("compact_hook", [False, True])
def test_blocks_before_a_compact_boundary_are_not_in_context(tmp_path, store, compact_hook):
    t = Transcript(tmp_path / "t.jsonl")
    t.hook("SessionStart:startup", hook_block(store), parent=None)
    t.prompt("p1")
    t.answer()
    t.compact()
    if compact_hook:
        t.hook("SessionStart:compact", hook_block(store))
    t.prompt("p2")
    r = found(t, "p2")
    if compact_hook:
        assert r["status"] == delivery.FOUND and r["hook"] == "SessionStart:compact"
    else:
        assert r["status"] == delivery.NO_BLOCK


def test_blocks_on_an_abandoned_branch_are_not_in_context(tmp_path, store):
    """巻き戻し・分岐：捨てられた枝にあるブロックは、今のプロンプトからたどれない。"""
    t = Transcript(tmp_path / "t.jsonl")
    root = t.prompt("p1", parent=None)
    t.hook("UserPromptSubmit", hook_block(store))
    t.answer()
    t.prompt("p2", parent=root)  # p1 の直後から分岐
    assert found(t, "p2")["status"] == delivery.NO_BLOCK


@pytest.mark.parametrize("damage", ["dangling", "broken_line_on_chain", "parent_not_a_string"])
def test_broken_chain_is_unverifiable(tmp_path, store, damage):
    t = Transcript(tmp_path / "t.jsonl")
    t.hook("SessionStart:startup", hook_block(store), parent=None)
    if damage == "dangling":
        t.prompt("p1", parent="missing-uuid")
    elif damage == "parent_not_a_string":  # 形の変更（parentUuid が文字列でない）
        t.prompt("p0")
        t.prompt("p1", parent=0)
    else:
        t.entry({"type": "assistant", "message": {"role": "assistant", "content": "回答"}})
        t.lines[-1] = t.lines[-1][:30]  # 書き込み途中で切れた行
        t.prompt("p1")
    assert found(t, "p1")["status"] == delivery.UNVERIFIABLE


def test_broken_lines_off_the_chain_are_ignored(tmp_path, store):
    t = Transcript(tmp_path / "t.jsonl")
    t.hook("SessionStart:startup", hook_block(store), parent=None)
    t.lines.append('{"type": "user", "uuid": "zz"')  # 連なりの外の壊れた行（末尾より前）
    t.prompt("p1")
    t.answer()
    assert found(t, "p2")["status"] == delivery.FOUND


def test_transcript_without_conversation_lines_is_unverifiable(tmp_path):
    """会話の行が1つも無い（内部の記録だけ）と、会話の末尾を特定できない。"""
    t = Transcript(tmp_path / "t.jsonl")
    t.other({"type": "session-owner"})
    t.other({"type": "queue-operation", "operation": "enqueue"})
    assert found(t, "p1")["status"] == delivery.UNVERIFIABLE


def test_current_prompt_not_yet_written_starts_from_the_last_leaf(tmp_path, store):
    """UserPromptSubmit の時点では、今のプロンプトはまだ書かれていない（実測）。last-prompt の leafUuid からたどる。"""
    t = Transcript(tmp_path / "t.jsonl")
    t.hook("SessionStart:startup", hook_block(store), parent=None)
    t.prompt("p1")
    t.answer()
    r = found(t, "p2")
    assert r["status"] == delivery.FOUND and r["hook"] == "SessionStart:startup"


def test_the_newest_leaf_is_used(tmp_path, store):
    """last-prompt が会話の行より後にあれば、その leafUuid が末尾。"""
    t = Transcript(tmp_path / "t.jsonl")
    first = t.prompt("p1", parent=None)
    t.answer()
    t.prompt("p2")
    t.hook("UserPromptSubmit", hook_block(store))
    t.answer()
    assert found(t, "p3")["status"] == delivery.FOUND
    t.turn_end(leaf=first)  # 末尾が、ブロックより前の行に戻った（巻き戻しで Claude Code が書き直した場合）
    assert found(t, "p3")["status"] == delivery.NO_BLOCK


def test_a_turn_without_last_prompt_still_counts(tmp_path, store):
    """実測：失敗のブロックを返したターンの後に last-prompt が書かれなかった。古い leafUuid でなく、最後の会話の行から。"""
    t = Transcript(tmp_path / "t.jsonl")
    t.prompt("p1", parent=None)
    t.hook("UserPromptSubmit", hook_block(store))
    t.answer()  # ここで last-prompt が書かれる
    t.prompt("p2")
    t.hook("UserPromptSubmit", hook_block(tmp_path / "none.jsonl"))  # 失敗のブロック
    t.entry({"type": "assistant", "message": {"role": "assistant", "content": "回答"}})  # last-prompt は書かれない
    r = found(t, "p3")
    assert r["status"] == delivery.FOUND and "outcome=failed" in r["block"]
    out = on_prompt(store, hook_input(t, "p3"))
    assert "<<<ACM-CONTEXT BEGIN outcome=obtained" in out and "内容は変わっていません" not in out


def test_sidechain_lines_are_not_the_end_of_the_conversation(tmp_path, store):
    t = Transcript(tmp_path / "t.jsonl")
    t.hook("SessionStart:startup", hook_block(store), parent=None)
    t.answer()
    t.entry({"type": "assistant", "isSidechain": True, "message": {"role": "assistant", "content": "サブエージェント"}},
            parent=None)
    assert found(t, "p2")["status"] == delivery.FOUND


def test_broken_line_after_the_end_is_unverifiable(tmp_path, store):
    """末尾の行が壊れている（書き込み途中・破損）と、本当の末尾が分からない。"""
    t = Transcript(tmp_path / "t.jsonl")
    t.hook("SessionStart:startup", hook_block(store), parent=None)
    t.prompt("p1")
    t.entry({"type": "assistant", "message": {"role": "assistant", "content": "回答"}})
    t.lines[-1] = t.lines[-1][:30]
    assert found(t, "p2")["status"] == delivery.UNVERIFIABLE


def test_leaf_pointing_to_a_missing_line_is_unverifiable(tmp_path, store):
    """セッション記録が消えて作り直された（末尾の行が残っていない）。"""
    t = Transcript(tmp_path / "t.jsonl")
    t.hook("SessionStart:startup", hook_block(store), parent=None)
    t.turn_end(leaf="deleted-uuid")
    assert found(t, "p1")["status"] == delivery.UNVERIFIABLE


def test_blocks_outside_hook_outputs_are_not_counted(tmp_path, store):
    """利用者の発言・ツールの結果・ほかのフックの出力に書かれたブロックは、届いた記録として数えない。"""
    block = hook_block(store)
    t = Transcript(tmp_path / "t.jsonl")
    t.prompt("p1", text=block, parent=None)
    t.entry({"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": block}]}})
    t.hook("PreToolUse:Bash", block)
    t.entry({"type": "attachment", "attachment": {"type": "hook_blocking_error", "hookName": "UserPromptSubmit",
                                                  "hookEvent": "UserPromptSubmit", "content": block}})
    t.prompt("p2")
    assert found(t, "p2")["status"] == delivery.NO_BLOCK


@pytest.mark.parametrize("name,command", [
    ("SessionStart:startup", "cat notes/acm-block.txt"),  # ファイルの内容を出すほかのフック
    ("UserPromptSubmit", "python log_prompt.py --echo"),  # プロンプトを出し直すほかのフック
    ("UserPromptSubmit", "python -m ai_context_memory.context_cli context --project P"),  # --hook の無い取得
    ("UserPromptSubmit", None),  # コマンドが記録に無い（形の変更）
])
def test_other_hooks_on_the_same_events_are_not_counted(tmp_path, store, name, command):
    """同じイベントでも、忘れないAIの取得コマンドでないフックの出力にある偽のブロックは数えない。"""
    real = hook_block(store)
    fake = real.replace("retrieval=complete>>>", "retrieval=partial>>>")  # 形は正しいが内容の違うブロック
    assert delivery.last_block(fake) not in ("", None, delivery.last_block(real))

    def other_hook(t, parent="last"):
        t.hook(name, fake, parent=parent, command="placeholder")
        line = json.loads(t.lines[-1])
        if command is None:
            del line["attachment"]["command"]
        else:
            line["attachment"]["command"] = command
        t.lines[-1] = json.dumps(line, ensure_ascii=False)

    t = Transcript(tmp_path / "t.jsonl")
    t.hook("SessionStart:startup", real, parent=None)
    t.prompt("p1")
    t.answer()
    other_hook(t)
    t.prompt("p2")
    r = found(t, "p2")
    assert r["status"] == delivery.FOUND and r["block"] == delivery.last_block(real)
    # 本物のブロックが無ければ、偽のブロックは数えられず「ブロックが無い」になる
    t2 = Transcript(tmp_path / "t2.jsonl")
    other_hook(t2, parent=None)
    t2.prompt("p1")
    assert found(t2, "p1")["status"] == delivery.NO_BLOCK


def test_the_actual_hook_commands_are_recognized():
    """適用する設定のコマンド（SessionStart は「--hook)」、UserPromptSubmit は「--hook --on-prompt)」）を認める。"""
    assert delivery.is_acm_command(ACM_HOOK_COMMAND + ACM_HOOK_TAIL)
    assert delivery.is_acm_command(ACM_HOOK_COMMAND + " --on-prompt" + ACM_HOOK_TAIL)
    assert delivery.is_acm_command("acm-context context --project P --store s --hook")
    assert not delivery.is_acm_command("acm-context context --project P --store s --hooks")
    assert not delivery.is_acm_command("echo --hook")
    assert not delivery.is_acm_command(None)


def _mutate_session_start(t, change):
    """最初の行（SessionStart のブロック）の形を変える。"""
    line = json.loads(t.lines[0])
    change(line)
    t.lines[0] = json.dumps(line, ensure_ascii=False)


FORMAT_CHANGES = {
    "attachment_type_renamed": lambda d: d.update(type="hook_attachment"),
    "hook_success_renamed": lambda d: d["attachment"].update(type="hook_output"),
    "content_fields_renamed": lambda d: d.update(attachment={
        **{k: v for k, v in d["attachment"].items() if k not in ("content", "stdout")}, "output": d["attachment"]["content"]}),
    "command_missing": lambda d: d["attachment"].pop("command"),
    "content_truncated": lambda d: d["attachment"].update(
        content=d["attachment"]["content"][:2000] + "…", stdout=d["attachment"]["stdout"][:2000] + "…"),
    "event_names_missing": lambda d: d.update(attachment={
        k: v for k, v in d["attachment"].items() if k not in ("hookEvent", "hookName")}),
    "uuid_renamed": lambda d: d.update(id=d.pop("uuid")),
}


@pytest.mark.parametrize("change_name", sorted(FORMAT_CHANGES))
def test_unknown_transcript_format_falls_back_to_the_full_record(tmp_path, store, change_name):
    """セッション記録の形が変わって届いたブロックを確かめられないときは、確認の1行ではなく記録の全体を渡す。"""
    t = session(tmp_path, store)
    _mutate_session_start(t, FORMAT_CHANGES[change_name])
    out = on_prompt(store, hook_input(t, "p2"))
    assert "内容は変わっていません" not in out
    assert out.startswith("忘れないAI: ") and "<<<ACM-CONTEXT END outcome=obtained retrieval=complete>>>" in out


@pytest.mark.parametrize("field", ["uuid", "parentUuid"])
def test_conversation_links_renamed_everywhere_falls_back_to_the_full_record(tmp_path, store, field):
    t = session(tmp_path, store)
    t.lines = [line.replace(f'"{field}"', f'"{field}V2"') for line in t.lines]
    out = on_prompt(store, hook_input(t, "p2"))
    assert "内容は変わっていません" not in out
    assert "<<<ACM-CONTEXT END outcome=obtained retrieval=complete>>>" in out


@pytest.mark.parametrize("content", [
    "<<<ACM-CONTEXT BEGIN outcome=obtained retrieval=complete>>>\n途中で切れた",
    "<<<ACM-CONTEXT BEGIN outcome=obtained retrieval=complete>>>\n<<<ACM-CONTEXT BEGIN outcome=obtained retrieval=complete>>>\n"
    "<<<ACM-CONTEXT END outcome=obtained retrieval=complete>>>",
    "<<<ACM-CONTEXT BEGIN outcome=obtained retrieval=complete>>>\nx\n<<<ACM-CONTEXT END outcome=failed retrieval=complete>>>",
    "<<<ACM-CONTEXT END outcome=obtained retrieval=complete>>>\n<<<ACM-CONTEXT BEGIN outcome=obtained retrieval=complete>>>",
])
def test_broken_latest_block_is_found_as_broken(tmp_path, content):
    t = Transcript(tmp_path / "t.jsonl")
    t.hook("SessionStart:startup", content, parent=None)
    t.prompt("p1")
    r = found(t, "p1")
    assert r["status"] == delivery.FOUND and r["block"] == ""


def test_crlf_content_is_normalized(tmp_path, store):
    t = Transcript(tmp_path / "t.jsonl")
    t.hook("SessionStart:startup", hook_block(store).replace("\n", "\r\n"), parent=None)
    t.prompt("p1")
    r = found(t, "p1")
    assert r["block"] and "\r" not in r["block"]


def test_too_large_transcript_is_unverifiable(tmp_path, store, monkeypatch):
    t = Transcript(tmp_path / "t.jsonl")
    t.hook("SessionStart:startup", hook_block(store), parent=None)
    t.prompt("p1")
    monkeypatch.setattr(delivery, "MAX_TRANSCRIPT_BYTES", 100)
    assert found(t, "p1")["status"] == delivery.UNVERIFIABLE


def test_loop_in_chain_is_unverifiable(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in [
        {"type": "assistant", "uuid": "a", "parentUuid": "b"},
        {"type": "user", "uuid": "b", "parentUuid": "a", "promptId": "p1"},
    ]), encoding="utf-8")
    assert delivery.latest_delivered_block(str(path), "p1")["status"] == delivery.UNVERIFIABLE


# --- 内容の指紋 ---


def test_fingerprint_line_is_in_the_block_and_matches_the_body(store):
    out = hook_block(store)
    stated = cli.stated_fingerprint(out)
    assert stated and stated == cli.content_fingerprint(out)
    lines = out.splitlines()
    assert lines[lines.index(next(x for x in lines if x.startswith("取得時点: "))) + 1] == f"内容の指紋: {stated}"


def test_fingerprint_ignores_retrieval_time_and_other_projects(store, tmp_path):
    first = cli.stated_fingerprint(hook_block(store))
    clock = Clock()
    add(store, "subaru", "subaru では src/new.py を使います。", "subaru では src/new.py を使う", clock)  # 別のプロジェクト
    assert cli.stated_fingerprint(hook_block(store)) == first


@pytest.mark.parametrize("modify", ["add", "end", "replace", "incomplete_tail"])
def test_fingerprint_changes_when_the_project_record_changes(store, modify):
    first = cli.stated_fingerprint(hook_block(store))
    clock = Clock()
    if modify == "add":
        add(store, PROJECT, "テストは pytest で書きます。", "テストは pytest で書く", clock)
    elif modify == "end":
        change(store, PROJECT, "d004 の方針はやめます。", "end", "d004", clock)
    elif modify == "replace":
        change(store, PROJECT, "d003 は残さないことにしました。", "replace", "d003", clock, statement="旧ファイルは残さない")
    else:
        store.write_bytes(store.read_bytes() + b'{"format": 1, "events": [')
    assert cli.stated_fingerprint(hook_block(store)) != first


def test_fingerprint_survives_the_output_limit(tmp_path):
    clock = Clock()
    path = tmp_path / "long.jsonl"
    for i in range(30):
        add(path, PROJECT, f"方針その{i}を決めます。" + "長い説明" * 40, f"方針その{i}" + "長い説明" * 40, clock)
    out = hook_block(path)
    assert cli.stated_fingerprint(out) == cli.content_fingerprint(out)
    assert cli.output_length(out) <= cli.MAX_TEXT_CHARS


# --- --on-prompt（UserPromptSubmit） ---


def session(tmp_path, store, prompts=("p1", "p2"), written=False):
    """SessionStart:startup のブロックが届いたセッション。最後のプロンプトが今のプロンプト。

    written=False（実際の Claude Code）: 今のプロンプトはまだ書かれていない。True: 書かれている場合。
    """
    t = Transcript(tmp_path / "t.jsonl")
    t.hook("SessionStart:startup", hook_block(store), parent=None)
    for n, pid in enumerate(prompts):
        if n < len(prompts) - 1:
            t.prompt(pid)
            t.answer()
        elif written:
            t.prompt(pid)
    return t


def hook_input(t, prompt_id):
    return {"session_id": "s1", "transcript_path": t.save(), "prompt_id": prompt_id, "hook_event_name": "UserPromptSubmit",
            "prompt": "質問"}


@pytest.mark.parametrize("written", [False, True])
def test_unchanged_record_gives_only_a_confirmation_line(tmp_path, store, written):
    t = session(tmp_path, store, written=written)
    out = on_prompt(store, hook_input(t, "p2"))
    assert "<<<ACM-CONTEXT" not in out and len(out.splitlines()) == 1
    assert "内容は変わっていません" in out and cli.stated_fingerprint(hook_block(store)) in out
    assert "取得結果: complete" in out


def test_changed_record_is_given_again_in_full(tmp_path, store):
    t = session(tmp_path, store)
    change(store, PROJECT, "d004 の方針はやめます。", "end", "d004", Clock())
    out = on_prompt(store, hook_input(t, "p2"))
    assert out.startswith("忘れないAI: 判断の記録が、文脈にある最新のブロック（取得時点")
    assert "<<<ACM-CONTEXT BEGIN outcome=obtained retrieval=complete>>>" in out
    assert "## 現在有効な判断（2 件中 2 件）" in out


def test_first_prompt_gives_the_full_record(tmp_path, store):
    out = on_prompt(store, {"transcript_path": str(tmp_path / "none.jsonl"), "prompt_id": "p1"})
    assert out.startswith("忘れないAI: 文脈に判断の記録が無いため（セッション記録がまだありません")
    assert "<<<ACM-CONTEXT END outcome=obtained retrieval=complete>>>" in out


@pytest.mark.parametrize("stdin", ["", "not json", "[1, 2]", json.dumps({"prompt_id": "p1"})])
def test_unreadable_hook_input_gives_the_full_record(store, stdin):
    out = on_prompt(store, stdin)
    assert "確かめられないため" in out and "<<<ACM-CONTEXT BEGIN outcome=obtained" in out


def test_retrieval_failure_is_always_given_even_if_an_old_success_is_in_context(tmp_path, store):
    t = session(tmp_path, store)
    out = on_prompt(tmp_path / "none.jsonl", hook_input(t, "p2"))
    assert out.startswith("<<<ACM-CONTEXT BEGIN outcome=failed retrieval=store_missing>>>")
    assert "内容は変わっていません" not in out


def test_tampered_block_in_context_is_given_again(tmp_path, store):
    """届いたブロックの本文が指紋と合わない（途中で変えられた・古い形式）なら、渡し直す。"""
    block = hook_block(store).replace("d004", "d999")
    t = Transcript(tmp_path / "t.jsonl")
    t.hook("SessionStart:startup", block, parent=None)
    t.turn_end()
    out = on_prompt(store, hook_input(t, "p1"))
    assert "指紋が無いか、本文と一致しません" in out and "<<<ACM-CONTEXT BEGIN" in out


def test_block_without_fingerprint_is_given_again(tmp_path, store):
    """MVP17 の形式（指紋の行が無い）のブロックしか文脈に無いときは、渡し直す。"""
    block = "\n".join(x for x in hook_block(store).splitlines() if not x.startswith("内容の指紋: "))
    t = Transcript(tmp_path / "t.jsonl")
    t.hook("SessionStart:startup", block, parent=None)
    t.turn_end()
    out = on_prompt(store, hook_input(t, "p1"))
    assert "指紋が無いか" in out and "<<<ACM-CONTEXT BEGIN" in out


def test_failed_block_in_context_is_replaced_when_retrieval_recovers(tmp_path, store):
    t = Transcript(tmp_path / "t.jsonl")
    t.hook("SessionStart:startup", hook_block(tmp_path / "none.jsonl"), parent=None)
    t.turn_end()
    out = on_prompt(store, hook_input(t, "p1"))
    assert "<<<ACM-CONTEXT BEGIN outcome=obtained retrieval=complete>>>" in out
    assert out.startswith("忘れないAI: 文脈にある最新のブロックは取得の失敗でしたが、今回は取得できたため")


def test_after_compact_the_compact_block_is_used(tmp_path, store):
    t = session(tmp_path, store, prompts=("p1", "p2"))
    t.compact()
    t.hook("SessionStart:compact", hook_block(store))
    t.turn_end()
    assert "内容は変わっていません" in on_prompt(store, hook_input(t, "p2"))


def test_on_prompt_requires_hook(store):
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(["context", "--project", PROJECT, "--store", str(store), "--on-prompt"], out=out, err=err,
                    stdin=io.StringIO("{}"))
    assert code == cli.EXIT_USAGE and "--on-prompt" in err.getvalue()


def test_on_prompt_reports_unknown_project_as_failure(tmp_path, store):
    t = session(tmp_path, store)
    out = io.StringIO()
    code = cli.main(["context", "--store", str(store), "--hook", "--on-prompt"], out=out, err=io.StringIO(),
                    stdin=io.StringIO(json.dumps(hook_input(t, "p2"))))
    assert code == 0 and "outcome=failed retrieval=project_unknown" in out.getvalue()


def test_on_prompt_does_not_change_any_file(tmp_path, store):
    t = session(tmp_path, store)
    inp = hook_input(t, "p2")
    before = tree(tmp_path)
    on_prompt(store, inp)
    on_prompt(store, {"transcript_path": str(tmp_path / "none.jsonl"), "prompt_id": "x"})
    on_prompt(tmp_path / "none.jsonl", inp)
    assert tree(tmp_path) == before


def test_delivery_does_not_import_the_ai_or_the_chat_session():
    code = ("import sys; import ai_context_memory.context_cli, ai_context_memory.delivery; "
            "bad=[m for m in ('ai_context_memory.llm','ai_context_memory.chat') if m in sys.modules]; print(bad)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                       env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
    assert r.stdout.strip() == "[]"


def test_real_hook_invocation_reads_stdin(tmp_path, store):
    """別プロセスとして起動し、stdin のフックの入力を読む（Claude Code の実際の呼び出し方）。"""
    t = session(tmp_path, store)
    env = {**__import__("os").environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([sys.executable, "-m", "ai_context_memory.context_cli", "context", "--project", PROJECT,
                        "--store", str(store), "--hook", "--on-prompt"],
                       input=json.dumps(hook_input(t, "p2")).encode("utf-8"), capture_output=True, env=env, timeout=60)
    assert r.returncode == 0 and "内容は変わっていません" in r.stdout.decode("utf-8")
