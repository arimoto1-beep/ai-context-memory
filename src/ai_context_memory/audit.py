"""記憶の点検（MVP19。Dreaming の第1段階）。AI を呼ばない、読み取り専用の機械的な点検。

    python -m ai_context_memory.audit --data-dir <記憶のディレクトリ> [--decisions <判断の記憶>] [--devlog <会話の保存先>] [--json]

点検は報告だけを行い、記憶を修正・削除・統合しない。ファイル・ディレクトリを作らず、書き換えない。
AI（llm）も、対話（chat）も import しない。

点検すること:
- ログの読み込み（壊れた行・書き込み途中の末尾・形式の不正・判断のイベントの再構成）
- 会話原文の出典の項目（発言 ID の重複・形の不正・セッション内の順序と欠番・1つのセッションでのプロジェクトの混在）
- 記憶の根拠（発言 ID の参照先があるか、参照先が利用者の発言か、根拠の文が参照先の本文にそのまま含まれるか、
  判断のプロジェクトと発言のプロジェクトが同じか）
- 発言 ID の無い記憶（MVP18 までの記憶）の根拠の候補（本文の一致で探すだけで、確定しない。候補の数で分類する）
- 会話から読み取った候補を人が承認した記録（MVP23）の出典（--devlog の会話の、その位置に、引用がそのままあるか）
- 完全一致する重複
- 長く残っている確認待ち・保留
- 一時的な判断（時期の表現や「一時的に」などの語がある有効な判断）の経過日数（期限が過ぎたかは判断しない）

機械的に確かめられないこと（意味の矛盾・意味の重複・要約が根拠の意味と合っているか・発言の内容が事実か・
一時的な判断が終わったか）は、検証済みとして扱わず、報告の「未検証」に明記する。

日時: 経過日数は --now（既定は実行時刻）と記録の日時から求める。記録の日時（登録・変更した日時）を、
現実の出来事の時期として扱わない。
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import decisions as decision_memory
from . import devlog, intake, sources
from .decisions import DecisionError
from .memory import MemoryStoreError, load_memories
from .structured_memory import (
    PENDING_STATUS_DISMISSED,
    PENDING_STATUS_UNRESOLVED,
    StructuredMemoryError,
    attribute_base,
    load_memory_pending,
    load_memory_state,
)
from . import events as primary
from .working_memory import PROJECT_FIELD as WORKING_PROJECT_FIELD
from .working_memory import WorkingMemoryError, load_working_memory, project_file_key, project_working_memory_paths

FILES = {
    "conversation": "conversation.jsonl",
    "memories": "memories.jsonl",
    "working_memory": "working_memory.json",
    "working_memory_history": "working_memory_history.jsonl",
    "memory_state": "long_term_memory_state.json",
    "memory_history": "long_term_memory_history.jsonl",
    "memory_pending": "long_term_memory_pending.json",
    "memory_confirmations": "long_term_memory_confirmations.jsonl",
    "memory_reverts": "long_term_memory_reverts.jsonl",
    "decisions": "decisions.jsonl",
}
JSONL_FILES = ("conversation", "memories", "working_memory_history", "memory_history", "memory_confirmations",
               "memory_reverts")

SEVERITY_ERROR = "error"  # 記録の不整合（参照先が無い・根拠が参照先に無い・ログが壊れているなど）
SEVERITY_WARNING = "warning"  # 確かめが必要なもの（重複・長い確認待ち・根拠が見つからないなど）
SEVERITY_INFO = "info"  # 状態の報告（古い形式の記録の数・一時的な判断の経過日数など）
SEVERITIES = (SEVERITY_ERROR, SEVERITY_WARNING, SEVERITY_INFO)

DEFAULT_STALE_DAYS = 14
# 一時的な判断を見つけるための語。判断の終了を決めるためではなく、経過日数を報告する対象を選ぶためだけに使う
TEMPORARY_EXPRESSIONS = (
    "一時的",
    "暫定",
    "当面",
    "当分",
    "しばらく",
    "今回だけ",
    "今回は",
    "今だけ",
    "期間限定",
    "仮に",
    "仮の",
    "それまで",
    "までは",
    "ができるまで",
    "が終わるまで",
)

# 根拠のつながりの分類
LINK_VERIFIED = "verified"  # 発言 ID の参照先があり、根拠の文が参照先の本文にそのまま含まれる
LINK_DANGLING = "dangling"  # 発言 ID の参照先が会話原文に無い
LINK_MISMATCH = "mismatch"  # 参照先はあるが、根拠の文が含まれない・発言者が利用者ではない・プロジェクトが違う
LINK_UNCHECKED = "unchecked"  # 発言 ID はあるが、会話原文を読めないため確かめられない
LINK_KINDS = (LINK_VERIFIED, LINK_DANGLING, LINK_MISMATCH, LINK_UNCHECKED)
LINK_APPROVED = "approved_input"  # 利用者が承認の画面で書いて登録した（当初の目的など）。照らす発言は無い
# 発言 ID の無い記憶は sources.MATCH_* で分類する（"legacy_none" など）

UNVERIFIED = (
    "記憶どうしの意味の矛盾（例：「東京在住」と「大阪在住」がどちらも現在の値になっている）",
    "意味の重複（言い回しの違う同じ内容）",
    "記憶の要約（text・value・判断の内容）が、根拠の発言の意味と合っているか（根拠の文がそのまま含まれるかだけを確かめた）",
    "発言の内容が現実に正しいか（会話原文は、そう述べた記録で、出来事の証拠ではない）",
    "一時的な判断・予定が、現実に終わった・実行されたか（経過日数を示すだけ）",
    "発言 ID の無い記憶の根拠（本文の一致で候補を示すだけで、確定しない）",
)


@dataclass
class Finding:
    check: str
    severity: str
    target: str
    detail: str

    def as_dict(self):
        return {"check": self.check, "severity": self.severity, "target": self.target, "detail": self.detail}


@dataclass
class JsonlFile:
    path: str
    exists: bool = True
    error: str = None
    rows: list = field(default_factory=list)  # (行番号, オブジェクト)
    broken_lines: list = field(default_factory=list)  # (行番号, 理由)
    incomplete_tail: bool = False


def read_jsonl(path):
    """JSONL を読む。壊れた行は記録して読み飛ばす（点検のため。通常の読み込みは壊れた行で止まる）。"""
    result = JsonlFile(path=str(path))
    try:
        raw = open(path, "rb").read()
    except FileNotFoundError:
        result.exists = False
        return result
    except OSError as e:
        result.error = f"読み込めませんでした ({e})"
        return result
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        result.error = f"UTF-8 として読めません ({e})"
        return result
    result.incomplete_tail = bool(text) and not text.endswith("\n")
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as e:
            result.broken_lines.append((number, e.msg))
            continue
        if not isinstance(data, dict):
            result.broken_lines.append((number, "JSON オブジェクトではありません"))
            continue
        result.rows.append((number, data))
    return result


def _days(now, value):
    moment = sources.parse_time(value)
    if moment is None:
        return None
    return (now - moment).total_seconds() / 86400


def _short(text, limit=60):
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


class Auditor:
    def __init__(self, paths, now=None, stale_days=DEFAULT_STALE_DAYS, project=None):
        self.paths = paths
        self.now = now or datetime.now().astimezone()
        self.stale_days = stale_days
        self.project = project  # 判断の点検を1つのプロジェクトに限る（None ならすべて）
        self.findings = []
        self.files = {}
        self.links = {}  # 記憶の層 → 分類 → 件数
        self.counts = {}
        self.conversation = None
        self.normalized_contents = None
        self.ids = {}  # 発言 ID → 会話原文の行（点検の間は1回だけ作る）

    def add(self, check, severity, target, detail):
        self.findings.append(Finding(check, severity, target, detail))

    # --- ファイル ---

    _unrecorded = {}
    _layer_counts = {}

    def _file_status(self, name, status, records=0, detail=None):
        self.files[name] = {"path": str(self.paths.get(name)), "status": status, "records": records, "detail": detail}

    def _read_jsonl(self, name):
        path = self.paths.get(name)
        if path is None:
            self._file_status(name, "not_given")
            return None
        data = read_jsonl(path)
        if not data.exists:
            self._file_status(name, "missing")
            return data
        if data.error:
            self._file_status(name, "unreadable", detail=data.error)
            self.add("log_integrity", SEVERITY_ERROR, name, data.error)
            return data
        for number, reason in data.broken_lines:
            self.add("log_integrity", SEVERITY_ERROR, f"{name}:{number}", f"読めない行です（{reason}）")
        if data.incomplete_tail:
            self.add("log_integrity", SEVERITY_WARNING, name, "最後の行に改行がありません（書き込み途中で止まった可能性）")
        status = "broken" if data.broken_lines else "ok"
        self._file_status(name, status, len(data.rows))
        return data

    def _load(self, name, loader):
        """既存の読み込み処理（形式の検証を含む）で読む。失敗したら None。"""
        path = self.paths.get(name)
        if path is None:
            self._file_status(name, "not_given")
            return None
        if not Path(path).exists():
            self._file_status(name, "missing")
            return None
        try:
            value = loader(Path(path))
        except (StructuredMemoryError, WorkingMemoryError, MemoryStoreError) as e:
            self._file_status(name, "invalid", detail=str(e))
            self.add("log_integrity", SEVERITY_ERROR, name, str(e))
            return None
        records = len(value) if isinstance(value, list) else sum(len(v) for v in value.values())
        self._file_status(name, "ok", records)
        return value

    # --- 会話原文 ---

    def check_conversation(self):
        path = self.paths.get("conversation")
        if path is None:
            self._file_status("conversation", "not_given")
            return
        log = sources.read_conversation(path)
        self.conversation = log
        if not log.exists:
            self._file_status("conversation", "missing")
            self.add("source", SEVERITY_WARNING, "conversation", "会話原文がありません。記憶の根拠を確かめられません")
            return
        if log.error:
            self._file_status("conversation", "unreadable", detail=log.error)
            self.add("log_integrity", SEVERITY_ERROR, "conversation", log.error)
            return
        broken = [p for p in log.problems if p["kind"] in ("broken_json", "invalid_record")]
        self._file_status("conversation", "broken" if broken else "ok", len(log.records))
        for problem in log.problems:
            severity = SEVERITY_ERROR if problem["kind"] in ("broken_json", "invalid_record") else SEVERITY_WARNING
            self.add("conversation_format", severity, f"conversation:{problem['line']}", problem["detail"])
        if log.incomplete_tail:
            self.add("log_integrity", SEVERITY_WARNING, "conversation", "最後の行に改行がありません（書き込み途中で止まった可能性）")
        legacy = [r for r in log.records if r.record_format == 1]
        current = [r for r in log.records if r.record_format == sources.RECORD_FORMAT]
        sessions = {}
        for record in current:
            if record.session_id:
                sessions.setdefault(record.session_id, []).append(record)
        self.counts["conversation"] = {
            "lines": len(log.records),
            "legacy_lines": len(legacy),
            "current_lines": len(current),
            "sessions": len(sessions),
            "projects": sorted({str(r.project) for r in current if r.project_known}),
        }
        if legacy:
            self.add(
                "conversation_format",
                SEVERITY_INFO,
                "conversation",
                f"出典の項目の無い古い形式の行が {len(legacy)} 行あります（発言 ID・日時・セッション・プロジェクトは不明のまま扱います）",
            )
        for uid, records in log.by_id().items():
            if len(records) > 1:
                lines = ", ".join(str(r.line) for r in records)
                self.add("conversation_ids", SEVERITY_ERROR, uid, f"同じ発言 ID の行が複数あります（{lines} 行目）")
        for session_id, records in sessions.items():
            seqs = [r.seq for r in records if r.seq is not None]
            if seqs != sorted(seqs) or len(set(seqs)) != len(seqs):
                self.add("conversation_order", SEVERITY_WARNING, session_id, "セッション内の通し番号（seq）が増える順になっていません")
            elif seqs and seqs[-1] - seqs[0] + 1 != len(seqs):
                missing = seqs[-1] - seqs[0] + 1 - len(seqs)
                self.add(
                    "conversation_order",
                    SEVERITY_INFO,
                    session_id,
                    f"セッション内の通し番号に {missing} 件の欠番があります（会話原文へ書けなかった行か、失われた行）",
                )
            turns = [r.turn for r in records if r.turn is not None]
            if turns != sorted(turns):
                self.add("conversation_order", SEVERITY_WARNING, session_id, "セッション内のターン番号が増える順になっていません")
            projects = {r.project for r in records if r.project_known}
            if len(projects) > 1:
                names = " / ".join(str(p) for p in sorted(projects, key=str))
                self.add("project_mixing", SEVERITY_ERROR, session_id, f"1つのセッションに複数のプロジェクトがあります（{names}）")
            for record in records:
                uttered, recorded = sources.parse_time(record.uttered_at), sources.parse_time(record.recorded_at)
                if uttered and recorded and recorded < uttered:
                    self.add(
                        "conversation_times",
                        SEVERITY_WARNING,
                        record.id or f"conversation:{record.line}",
                        "記録日時が発言日時より前です",
                    )
        self.normalized_contents = [(r, sources.normalize_text(r.content)) for r in log.records]
        self.ids = log.by_id()

    def _candidates(self, quote, speaker=sources.SPEAKER_USER):
        """発言 ID の無い記憶の根拠の候補を、本文の一致で探す（sources.find_candidates と同じ規則。正規化を1回にする）。"""
        needle = sources.normalize_text(quote or "")
        if not needle or not self.normalized_contents:
            return sources.MATCH_NONE, []
        found = [r for r, text in self.normalized_contents if r.effective_speaker == speaker and needle in text]
        if not found:
            return sources.MATCH_NONE, []
        if len(found) == 1:
            return sources.MATCH_UNIQUE, found
        if len({sources.normalize_text(r.content) for r in found}) == 1:
            return sources.MATCH_SAME_TEXT, found
        return sources.MATCH_MULTIPLE, found

    def _count_link(self, layer, kind):
        self.links.setdefault(layer, {})
        self.links[layer][kind] = self.links[layer].get(kind, 0) + 1

    def check_link(self, layer, target, utterance_id, quotes, project=None, full_text=None, memory_project=None):
        """記憶1件の根拠を確かめ、分類を返す。quotes は根拠の文（発言にそのまま含まれるはずの部分）。

        project を渡すと、参照先の発言のプロジェクトと比べる（判断の記憶）。full_text を渡すと、参照先の本文と一致するか比べる。
        memory_project は従来の記憶の行の project（MVP20。(値,) の形。未指定の null も比べるため）。
        """
        quotes = [q for q in quotes if isinstance(q, str) and q.strip()]
        log = self.conversation
        if utterance_id:
            if log is None or not log.readable:
                self._count_link(layer, LINK_UNCHECKED)
                return LINK_UNCHECKED
            records = self.ids.get(utterance_id)
            if not records:
                self._count_link(layer, LINK_DANGLING)
                self.add("source", SEVERITY_ERROR, target, f"根拠の発言 {utterance_id} が会話原文にありません")
                return LINK_DANGLING
            record = records[0]
            problems = []
            if record.effective_speaker != sources.SPEAKER_USER:
                problems.append(f"根拠の発言 {utterance_id} が利用者の発言ではありません（{record.speaker}）")
            content = sources.normalize_text(record.content)
            for quote in quotes:
                if sources.normalize_text(quote) not in content:
                    problems.append(f"根拠の文「{_short(quote)}」が、発言 {utterance_id} の本文にありません")
            if full_text is not None and sources.normalize_text(full_text) != content:
                problems.append(f"記録された発言の全文が、発言 {utterance_id} の本文と一致しません")
            if project is not None and record.project_known and record.project != project:
                problems.append(
                    f"判断のプロジェクト「{project}」と、発言 {utterance_id} のプロジェクト「{record.project}」が違います"
                )
            if memory_project is not None and record.project_known and record.project != memory_project[0]:
                problems.append(
                    f"記憶のプロジェクト「{memory_project[0]}」と、発言 {utterance_id} のプロジェクト「{record.project}」が違います"
                )
            if problems:
                self._count_link(layer, LINK_MISMATCH)
                for problem in problems:
                    check = "project_mixing" if "プロジェクト" in problem else "source"
                    self.add(check, SEVERITY_ERROR, target, problem)
                return LINK_MISMATCH
            self._count_link(layer, LINK_VERIFIED)
            return LINK_VERIFIED
        # 発言 ID の無い記憶（MVP18 まで）：本文の一致で候補を探すだけで、確定しない
        if log is None or not log.readable:
            self._count_link(layer, "legacy_unchecked")
            return "legacy_unchecked"
        quote = full_text or (quotes[0] if quotes else None)
        kind, found = self._candidates(quote)
        self._count_link(layer, f"legacy_{kind}")
        if kind == sources.MATCH_NONE:
            self.add("source", SEVERITY_WARNING, target, f"発言 ID が無く、根拠の文「{_short(quote)}」を含む発言も会話原文に見つかりません")
        elif kind in (sources.MATCH_SAME_TEXT, sources.MATCH_MULTIPLE):
            sessions = {r.session_id for r in found}
            note = "（複数のセッションにあります）" if len(sessions - {None}) > 1 else ""
            self.add(
                "source",
                SEVERITY_INFO,
                target,
                f"発言 ID が無く、根拠の文を含む発言が {len(found)} 行あり、どれが根拠かを特定できません{note}",
            )
        return f"legacy_{kind}"

    def _load_sayings(self):
        """取り込んだ会話（D1 の保存先）の発言 {(セッション ID, 発言 ID): 記録}。指定が無いか、保存先が無ければ None。"""
        path = self.paths.get("devlog")
        if path is None:
            self._file_status("devlog", "not_given")
            return None
        folder = Path(path) / devlog.INTAKE_DIR
        if not folder.is_dir():
            self._file_status("devlog", "missing")
            return None
        found = intake.scan(folder)
        records = {(r["session_id"], r["utterance_id"]): r for r in found.records if r["source"] == devlog.SOURCE}
        self._file_status("devlog", "broken" if found.problems else "ok", len(records))
        if found.problems:
            self.add("log_integrity", SEVERITY_ERROR, "devlog",
                     f"取り込んだ会話に、読めない記録が {len(found.problems)} 件あります（acm-devlog verify で確かめてください）")
        return records

    def _check_candidates(self, state):
        """会話の候補から承認した登録と終了の出典を、取り込んだ会話と照らす。指定が無ければ、確かめていないことを報告する。"""
        found = {d["id"]: d for d in state["decisions"].values() if d["candidate"] and d["status"] != decision_memory.STATUS_REVERTED}
        found.update((p["proposal_id"], p) for p in state["proposals"].values() if p.get("candidate"))
        found = {k: row for k, row in found.items() if self.project is None or row["project"] == self.project}
        sayings = self._load_sayings() if found or self.paths.get("devlog") else None
        for name, row in found.items():
            if sayings is None:
                self._count_link("decision_candidates", LINK_UNCHECKED)
            else:
                self.check_candidate(f"decisions.{name}", row, sayings)
        if found and sayings is None:
            self.add("source", SEVERITY_WARNING, "decisions",
                     f"会話の候補から承認した記録 {len(found)} 件の出典を、確かめていません（{'・'.join(list(found)[:5])}{' ほか' if len(found) > 5 else ''}。"
                     "--devlog に、acm-devlog import の保存先を指定してください）")

    def check_candidate(self, target, row, sayings):
        """候補から承認した記録1件の出典。引用が、同じプロジェクトの発言の、その位置にそのままあることを確かめる。"""
        candidate, found = row["candidate"], {}  # 見つかった問題 → 点検の名前
        either = (sources.SPEAKER_USER, sources.SPEAKER_ASSISTANT)
        quotes = [*((q, either[:1]) for q in candidate["evidence"]), *((q, either[1:]) for q in candidate["ai"])]
        if row.get("nature_basis"):
            quotes.append((row["nature_basis"], either))
        ids = dict.fromkeys([candidate["utterance_id"], *(q["utterance_id"] for q, _ in quotes)])
        records = {uid: sayings.get((candidate["session_id"], uid)) for uid in ids}
        lost = [uid for uid, record in records.items() if record is None]
        said = records[candidate["utterance_id"]]
        if said and sources.parse_time(said["uttered_at"]) != sources.parse_time(row.get("uttered_at")):
            found[f"述べた日時（{row.get('uttered_at')}）が、発言 {said['utterance_id']} の日時（{said['uttered_at']}）と違います"] = "source"
        for uid, record in records.items():
            if record and record["project"] != row["project"]:
                found[f"判断のプロジェクト「{row['project']}」と、発言 {uid} のプロジェクト「{record['project']}」が違います"] = "project_mixing"
        for quote, speakers in quotes:
            uid, record = quote["utterance_id"], records[quote["utterance_id"]]
            if record and record["content"][quote["start"]:quote["end"]] != quote["quote"]:
                found[f"引用「{_short(quote['quote'])}」が、発言 {uid} のその位置にありません"] = "source"
            if record and record["speaker"] not in speakers:
                found[f"引用「{_short(quote['quote'])}」の発言 {uid} の発言者が違います（{record['speaker']}）"] = "source"
        self._count_link("decision_candidates", LINK_DANGLING if lost else LINK_MISMATCH if found else LINK_VERIFIED)
        for uid in lost:
            self.add("source", SEVERITY_ERROR, target, f"出典の発言 {uid} が、取り込んだ会話にありません")
        for problem, check in found.items():
            self.add(check, SEVERITY_ERROR, target, problem)

    # --- 各層の記憶 ---

    def check_memories(self):
        data = self._read_jsonl("memories")
        if data is None or not data.exists or data.error:
            return
        if self.files["memories"]["status"] == "ok":
            try:
                load_memories(Path(self.paths["memories"]))
            except MemoryStoreError as e:
                self.files["memories"]["status"] = "invalid"
                self.add("log_integrity", SEVERITY_ERROR, "memories", str(e))
        seen = {}
        for number, row in data.rows:
            target = f"memories:{number}"
            text, evidence = row.get("text"), row.get("evidence")
            if not isinstance(text, str) or not isinstance(evidence, str):
                continue
            # MVP20: 行の project（記憶を作ったセッションのプロジェクト）は、根拠の発言のプロジェクトと同じはず
            memory_project = (row["project"],) if "project" in row else None
            self.check_link("memories", target, row.get("utterance_id"), [evidence], memory_project=memory_project)
            # 別のプロジェクトにある同じ本文の記憶は重複としない（MVP20 から、プロジェクトごとに保存する）
            scope = row.get("scope") if row.get("scope") is not None else row.get("project", "(項目なし)")
            seen.setdefault((repr(scope), sources.normalize_text(text)), []).append(number)
        for text, numbers in seen.items():
            if len(numbers) > 1:
                self.add(
                    "duplicate",
                    SEVERITY_WARNING,
                    f"memories:{numbers[0]}",
                    f"同じ内容の記憶が {len(numbers)} 行あります（{', '.join(map(str, numbers))} 行目）",
                )

    def _project_working_memory_sets(self):
        """プロジェクトごとの作業記憶のファイル（MVP21。working_memory.project_working_memory_paths）を見つけ、
        [(現在値の名前, 履歴の名前, プロジェクト名か None, ファイル名の key)] を返す。名前は self.paths に登録する。"""
        found = {}
        for base_name in ("working_memory", "working_memory_history"):
            base = self.paths.get(base_name)
            if base is None:
                continue
            base = Path(base)
            prefix = f"{base.stem}.project."
            if not base.parent.is_dir():
                continue
            for path in sorted(base.parent.iterdir()):
                if path.name.startswith(prefix) and path.name.endswith(base.suffix) and len(path.name) > len(prefix) + len(base.suffix):
                    key = path.name[len(prefix):len(path.name) - len(base.suffix)]
                    name = f"{base_name}[{key}]"
                    self.paths[name] = path
                    found.setdefault(key, {})[base_name] = name
        sets = []
        for key, names in sorted(found.items()):
            project = None
            if "working_memory" in names:
                try:
                    data = json.loads(Path(self.paths[names["working_memory"]]).read_text(encoding="utf-8-sig") or "{}")
                    project = data.get(WORKING_PROJECT_FIELD) if isinstance(data, dict) else None
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    project = None  # 読めないことは、下の読み込みで報告する
                if isinstance(project, str) and project_file_key(project) != key:
                    self.add("project", SEVERITY_ERROR, names["working_memory"],
                             f"ファイル名のプロジェクト（{key}）と、ファイルの中のプロジェクト（{project!r}）が一致しません")
            sets.append((names.get("working_memory"), names.get("working_memory_history"), project, key))
        return sets

    def check_working_memory(self):
        # MVP21: 所属の記録が無い作業記憶（指定されたファイル）と、プロジェクトごとの作業記憶を、同じ方法で点検する
        self._check_working_memory_set("working_memory", "working_memory_history", load_working_memory)
        for current_name, history_name, project, _key in self._project_working_memory_sets():
            def loader(path, project=project):
                if not isinstance(project, str):
                    raise WorkingMemoryError(f"プロジェクトごとの作業記憶に、プロジェクトの項目がありません: {path}")
                return load_working_memory(path, project=project)
            self._check_working_memory_set(current_name, history_name, loader)

    def _check_working_memory_set(self, current_name, history_name, loader):
        history = self._read_jsonl(history_name) if history_name else None
        current = self._load(current_name, loader) if current_name else None
        events = history.rows if history is not None and history.exists and not history.error else []
        for number, event in events:
            if event.get("operation") in ("add", "replace", "remove"):
                self.check_link("working_memory_history", f"{history_name}:{number}", event.get("utterance_id"),
                                [event.get("evidence")])
        if current is None:
            return
        # 現在の項目の根拠は、その項目を追加・置き換えた最後の変更履歴のイベントから求める（現在値のファイルには持たせない）
        latest = {}
        for number, event in events:
            if event.get("operation") in ("add", "replace"):
                latest[(event.get("field"), event.get("text"), event.get("evidence"))] = (number, event)
        for field_name, items in current.items():
            seen = {}
            for item in items:
                seen.setdefault(sources.normalize_text(item["text"]), 0)
                seen[sources.normalize_text(item["text"])] += 1
                origin = latest.get((field_name, item["text"], item["evidence"]))
                target = f"{current_name}.{field_name}「{_short(item['text'], 30)}」"
                if origin is None:
                    self._count_link("working_memory", "no_history_event")
                    self.add("source", SEVERITY_INFO, target, "この項目を追加した変更履歴のイベントがありません（根拠の発言をたどれません）")
                    continue
                self.check_link("working_memory", target, origin[1].get("utterance_id"), [item["evidence"]])
            for text, count in seen.items():
                if count > 1:
                    self.add("duplicate", SEVERITY_WARNING, f"{current_name}.{field_name}", f"同じ内容の項目が {count} 件あります（{_short(text, 30)}）")

    def check_structured(self):
        history = self._read_jsonl("memory_history")
        state = self._load("memory_state", load_memory_state)
        pending = self._load("memory_pending", load_memory_pending)
        self._read_jsonl("memory_confirmations")
        self._read_jsonl("memory_reverts")
        events = history.rows if history is not None and history.exists and not history.error else []
        pending_by_id = {p["id"]: p for p in pending or []}
        for number, event in events:
            if event.get("operation") not in ("add", "replace"):
                continue
            target = f"memory_history:{number}"
            uid = event.get("utterance_id")
            if not uid and event.get("pending_id") in pending_by_id:
                # 確認で確定した変更は、保留の根拠の発言をたどる（確認の回答そのものは確認ログと会話原文の confirmation_id）
                uid = pending_by_id[event["pending_id"]].get("utterance_id")
            self.check_link("memory_history", target, uid, [event.get("evidence")])
        # 現在値の根拠は、その値を書いた最後の変更履歴のイベントから求める。取り消した確認のイベントは、
        # 現在値の根拠にならないので除く（取り消しで戻した値の根拠は、その値を前に書いたイベント）
        reverted = {e.get("reverted_confirmation_id") for _, e in events if e.get("operation") == "revert"} - {None}
        latest = {}
        for number, event in events:
            if event.get("operation") in ("add", "replace") and event.get("confirmation_id") not in reverted:
                latest[(event.get("subject"), event.get("key"), event.get("value"))] = (number, event)
        for item in state or []:
            target = f"memory_state.{item['subject']}.{item['key']}"
            origin = latest.get((item["subject"], item["key"], item["value"]))
            if origin is None:
                self._count_link("memory_state", "no_history_event")
                self.add("source", SEVERITY_INFO, target, "現在値を書いた変更履歴のイベントがありません（根拠の発言をたどれません）")
            else:
                uid = origin[1].get("utterance_id")
                if not uid and origin[1].get("pending_id") in pending_by_id:
                    uid = pending_by_id[origin[1]["pending_id"]].get("utterance_id")
                self.check_link("memory_state", target, uid, [item["evidence"]])
            if sources.normalize_text(item["value"]) not in sources.normalize_text(item["evidence"]):
                self.add(
                    "content_evidence",
                    SEVERITY_INFO,
                    target,
                    f"値「{_short(item['value'], 30)}」が根拠の文にそのまま現れません（言い換えかもしれません。意味の対応は未検証）",
                )
        groups = {}
        for item in state or []:
            groups.setdefault((item["subject"], attribute_base(item["key"]), sources.normalize_text(item["value"])), []).append(item["key"])
        for (subject, base, value), keys in groups.items():
            if len(keys) > 1:
                self.add("duplicate", SEVERITY_WARNING, f"memory_state.{subject}.{base}", f"同じ値の現在値が複数の key にあります（{' / '.join(keys)}）")
        identities = {}
        for item in pending or []:
            target = f"memory_pending.{item['id']}"
            self.check_link("memory_pending", target, item.get("utterance_id"), [item.get("evidence")])
            if item["status"] != PENDING_STATUS_UNRESOLVED:
                continue
            identity = tuple(sources.normalize_text(item.get(k) or "") for k in ("subject", "target_key", "proposed_key", "proposed_value", "evidence"))
            identities.setdefault(identity, []).append(item["id"])
            age = _days(self.now, item.get("created_at"))
            if age is not None and age >= self.stale_days:
                self.add("stale_pending", SEVERITY_WARNING, target, f"未解決の保留が {age:.0f} 日残っています（{item.get('created_at')} から）")
        for ids in identities.values():
            if len(ids) > 1:
                self.add("duplicate", SEVERITY_WARNING, "memory_pending", f"同じ内容の未解決の保留があります（{' / '.join(ids)}）")

    def check_decisions(self):
        path = self.paths.get("decisions")
        if path is None:
            self._file_status("decisions", "not_given")
            return
        if not Path(path).exists():
            self._file_status("decisions", "missing")
            return
        try:
            log = decision_memory.read_log(path)
        except DecisionError as e:
            self._file_status("decisions", "unreadable", detail=str(e))
            self.add("log_integrity", SEVERITY_ERROR, "decisions", f"{e}（判断が無いのではなく、読めない状態です）")
            return
        if log["incomplete_tail"] is not None:
            self.add("log_integrity", SEVERITY_WARNING, "decisions", "末尾に書き込みが完了していない記録があります（適用せずに点検しました）")
        try:
            state = decision_memory.replay(log["events"])
        except DecisionError as e:
            self._file_status("decisions", "invalid", detail=str(e))
            self.add("log_integrity", SEVERITY_ERROR, "decisions", f"イベントを再構成できません: {e}")
            return
        self._file_status("decisions", "ok", log["transactions"])
        decisions = [d for d in state["decisions"].values() if self.project is None or d["project"] == self.project]
        statements = {}
        self._check_candidates(state)
        for decision in decisions:
            target = f"decisions.{decision['id']}"
            if decision["status"] == decision_memory.STATUS_REVERTED or decision["candidate"]:
                pass  # 候補から承認したものは、上で取り込んだ会話と照らした
            elif decision["mode"] == decision_memory.MODE_CONFIRMED and not decision.get("utterance_id"):
                self._count_link("decisions", LINK_APPROVED)
            else:
                self.check_link(
                    "decisions",
                    target,
                    decision.get("utterance_id"),
                    # 理由・対象は直前の発言から取ることがあるので、現在の発言にあるはずの根拠（evidence）と、
                    # 現在の発言から取った対象だけを照合する
                    [decision.get("evidence")]
                    + [s.get("target") for s in decision.get("target_sources") or [] if s.get("source") == "utterance"],
                    project=decision.get("project"),
                    full_text=decision.get("utterance"),
                )
            if decision["status"] in (decision_memory.STATUS_ACTIVE, decision_memory.STATUS_PENDING):
                key = (decision["project"], decision["kind"], sources.normalize_text(decision["statement"]))
                statements.setdefault(key, []).append(decision["id"])
            if decision["status"] == decision_memory.STATUS_ACTIVE:
                words = [w for w in TEMPORARY_EXPRESSIONS if w in decision["statement"] or w in (decision.get("utterance") or "")]
                if decision.get("effective_text") or words:
                    age = _days(self.now, decision.get("recorded_at"))
                    basis = f"時期の表現「{decision['effective_text']}」" if decision.get("effective_text") else f"「{words[0]}」"
                    self.add(
                        "temporary_decision",
                        SEVERITY_INFO,
                        target,
                        f"{basis}がある有効な判断です。登録から {age:.0f} 日" if age is not None else f"{basis}がある有効な判断です（登録日時が不明）",
                    )
        for (project, kind, _), ids in statements.items():
            if len(ids) > 1:
                self.add("duplicate", SEVERITY_WARNING, f"decisions[{project}]",
                         f"同じ内容の有効・確認待ちの{decision_memory.KIND_LABELS[kind]}があります（{' / '.join(ids)}）")
        for proposal in state["proposals"].values():
            if proposal["status"] != decision_memory.PROPOSAL_OPEN:
                continue
            if self.project is not None and proposal.get("project") != self.project:
                continue
            age = _days(self.now, proposal.get("timestamp"))
            if age is not None and age >= self.stale_days:
                self.add(
                    "stale_pending",
                    SEVERITY_WARNING,
                    f"decisions.{proposal['proposal_id']}",
                    f"確認待ちの変更が {age:.0f} 日残っています（{proposal.get('timestamp')} から。n は却下ではないため残り続けます。却下は /reject）",
                )
        counts = {}
        for decision in decisions:
            counts.setdefault(str(decision["project"]), {}).setdefault(decision["status"], 0)
            counts[str(decision["project"])][decision["status"]] += 1
        self.counts["decisions"] = counts

    # --- 一次記憶のイベント（MVP22） ---

    # 監査のファイルの名前 → 一次記憶の層の名前（events.LAYER_LOGS・LAYER_VALUES）
    LAYER_FILES = {"conversation": "conversation", "memories": "memories", "working_memory": "working_memory",
                   "working_memory_history": "working_memory_history", "memory_state": "memory_state",
                   "memory_history": "memory_history", "memory_pending": "pending",
                   "memory_confirmations": "confirmations", "memory_reverts": "reverts", "decisions": "decisions"}
    MIRROR_FILES = (("conversation", "conversation"), ("confirmations", "memory_confirmations"),
                    ("reverts", "memory_reverts"), ("decisions", "decisions"))

    def _mirror_rows(self):
        """従来のファイル（写し）を、状態を区別して読む。写しの種類 → events.read_jsonl_rows の結果（指定の無いものは無い）。

        読めないファイル・読めない行を、行が無いことにしない（呼び出し側が、state と broken を報告する）。
        """
        found = {}
        for name, file_name in self.MIRROR_FILES:
            path = self.paths.get(file_name)
            if path is not None:
                found[name] = primary.read_jsonl_rows(path)
        return found

    def _report_unreadable_mirrors(self, mirrors):
        """読めない写し・読めない行のある写しを、不整合として報告する。読めた行の中の、イベントを指す行の数を返す。"""
        pointing = 0
        for name, read in mirrors.items():
            if read["state"] == primary.STATE_UNREADABLE:
                self.add("event_mirror", SEVERITY_ERROR, name,
                         f"従来のファイルを読み込めないため、一次記憶のイベントと照合できません（{read['error']}）。"
                         "記録が無いこととは扱いません")
            if read["broken"]:
                self.add("event_mirror", SEVERITY_ERROR, name,
                         f"従来のファイルに、読めない行が {len(read['broken'])} 行あります（{read['broken'][:5]} 行目。"
                         "書き込み途中の形ではありません。破損の可能性）。その行の記録は、照合できません")
            pointing += sum(1 for _, r in read["rows"] if r.get("event_id"))
        return pointing

    def check_events(self):
        """イベントの鎖・台帳、従来のファイルの写しとの対応、各記憶層の完全性の基準、抽出の完了の記録が無い発言、
        旧版のコードとの互換性を点検する。読めないこと・確かめられないことを、正常として報告しない。"""
        folder = self.paths.get("events")
        if folder is None:
            self._file_status("events", "not_given")
            return
        mirrors = self._mirror_rows()
        try:
            store = primary.load_store(folder)
            orphans = primary.unknown_origins(folder, store)
        except primary.EventError as e:
            self._file_status("events", "unreadable", detail=str(e))
            self.add("event_integrity", SEVERITY_ERROR, "events", str(e))
            self._report_unreadable_mirrors(mirrors)
            return
        if store is None:
            self._file_status("events", "missing")
            if orphans:
                # store.json だけが失われた記憶ストアを、イベントを使っていない記憶ストアと取り違えない
                self.add("event_integrity", SEVERITY_ERROR, "events",
                         f"記憶ストアの識別（store.json）がありませんが、セッションの記録のフォルダが {len(orphans)} 個あります")
            pointing = self._report_unreadable_mirrors(mirrors)
            if pointing:
                # イベントのディレクトリごと失われた記憶ストアを、イベントを使っていない記憶ストアと取り違えない
                self.add("event_integrity", SEVERITY_ERROR, "events",
                         f"記憶ストアの識別（store.json）がありませんが、従来のファイルに、一次記憶のイベントを指す行が {pointing} 行あります"
                         "（イベントのディレクトリの欠落）")
            return
        self._report_unreadable_mirrors(mirrors)
        events, sessions = [], 0
        writers = []  # セッションの順の、それぞれが書きえた層（events.session_writer。対話の起動時と同じ照合にする）
        ordered = []  # 不整合の無いセッションのイベント（セッションの順）。完全性の基準に使う
        for name in orphans:
            self.add("event_integrity", SEVERITY_ERROR, f"events.{name}",
                     "unknown_origin: store.json に無い記憶ストアの記録のフォルダがあります")
        if store.get("restored"):
            self.add("event_integrity", SEVERITY_INFO, "events",
                     "記憶ストアの識別（store.json）は、作り直したものです（acm-events origin restore。失われた記録は戻っていません）")
        for origin_id in primary.store_origins(store):
            scan = primary.scan_origin(folder, origin_id)
            sessions += len(scan.sessions)
            for problem in scan.problems:
                # 利用者の承知の記録（ack）があっても、不整合のまま（承知は、直ったことではない）
                self.add("event_integrity", SEVERITY_ERROR, f"events.{problem.get('session_id')}",
                         f"{problem['kind']}: {problem.get('detail', '')}"
                         + ("（承知の記録あり。直ってはいません）" if problem.get("acknowledged") else ""))
            for notice in scan.notices:
                # 不整合は見つからないが、正常だとは確かめられない点（書き込み途中の断片として読み飛ばしている行など）
                self.add("event_integrity", SEVERITY_WARNING, f"events.{notice.get('session_id')}",
                         f"{notice['kind']}: {notice.get('detail', '')}（確かめられない点。正常だとは確かめていません）")
            for session_id in scan.unclosed:
                self.add("event_integrity", SEVERITY_WARNING, f"events.{session_id}",
                         "終了の記録が無いセッションです（動いている対話か、異常終了。次の起動で閉じます）")
            for session_id in primary.session_order(scan.ledger, scan.sessions):
                read = scan.sessions.get(session_id)
                writer = primary.session_writer(session_id, read, scan.ledger.get(session_id))
                if writer is not None:
                    writers.append(writer)
                if read is not None:
                    events += read.full_events()
                    if read.ok:
                        ordered += read.full_events()
        self._file_status("events", "ok", len(events))
        for notice in primary.open_repairs(ordered):
            self.add("event_integrity", SEVERITY_WARNING, f"events.{notice['session_id']}", notice["detail"])
        self._check_layers(ordered, writers)
        # 従来のファイルの写しとの対応
        known = {name: {} for name in primary.MIRRORS}
        for event in events:
            name = primary.mirror_name(event)
            if name:
                known[name][event["event_id"]] = event
        rows = {name: [] for name in primary.MIRRORS}
        unrecorded = {}

        def take(name, entries):
            """イベントを指す行と、イベントの ID を持つ行より後ろにある ID の無い行（一次記憶に記録の無い行）の件数。"""
            rows[name] = [(event_id, session) for event_id, session in entries if event_id]
            first = next((i for i, (event_id, _) in enumerate(entries) if event_id), None)
            count = 0 if first is None else sum(1 for event_id, _ in entries[first:] if not event_id)
            if count:
                unrecorded[name] = count

        rejected = dismissed = False
        for name, read in mirrors.items():
            take(name, [(r.get("event_id"), r.get("event_session") or r.get("session_id")) for _, r in read["rows"]])
            if name == "decisions":
                rejected = any(isinstance(e, dict) and e.get("event") == decision_memory.EVENT_REJECT
                               for _, r in read["rows"] for e in r.get("events") or [])
            seen = {}
            for event_id, _ in rows[name]:
                seen[event_id] = seen.get(event_id, 0) + 1
            repeated = sorted(k for k, v in seen.items() if v > 1)
            if name == "conversation":
                ids = {}
                for _, r in read["rows"]:
                    if isinstance(r.get("id"), str):
                        ids[r["id"]] = ids.get(r["id"], 0) + 1
                repeated += sorted(k for k, v in ids.items() if v > 1)
            if repeated:
                self.add("event_mirror", SEVERITY_ERROR, name,
                         f"従来のファイルに、同じ ID の記録が重複しています（{len(repeated)} 個の ID。例: {repeated[0]}）")
        path = self.paths.get("memory_pending")
        if path is not None:
            state, _, error = primary.read_raw(path)
            if state == primary.STATE_UNREADABLE:
                self.add("event_mirror", SEVERITY_ERROR, "pending", f"長期保留を読み込めないため、照合できません（{error}）")
            elif state != primary.STATE_ABSENT:
                try:
                    pending = load_memory_pending(path)
                    rows["pending"] = [(p["dismissal_event_id"], p.get("dismissal_event_session")) for p in pending
                                       if p.get("dismissal_event_id")]
                    dismissed = any(p["status"] == PENDING_STATUS_DISMISSED for p in pending)
                except StructuredMemoryError as e:
                    self.add("event_mirror", SEVERITY_ERROR, "pending", f"長期保留を読めないため、照合できません（{e}）")
        for name in primary.MIRRORS:
            have = set()
            for event_id, session_id in rows[name]:
                have.add(event_id)
                if event_id not in known[name]:
                    self.add("event_mirror", SEVERITY_ERROR, f"{name}.{event_id}",
                             "従来のファイルの記録が指す一次記憶のイベントがありません（イベントの欠落・切り詰めの可能性）")
            missing = [e for e in known[name] if e not in have]
            if missing:
                self.add("event_mirror", SEVERITY_WARNING, name,
                         f"一次記憶のイベントにあって、従来のファイルに無い記録が {len(missing)} 件あります"
                         "（写しを書く前に止まった記録は、次の起動で補います。途中の欠落は、対話の CLI の repair-mirrors で"
                         "確かめて修復できます。保存先を変えた場合も、ここに現れます。写し先の対応は、対話の起動時に確かめます）")
        if unrecorded:
            self.add("event_coverage", SEVERITY_WARNING, "events",
                     f"一次記憶のイベントに記録の無い行があります: {unrecorded}（イベントを使わない版のコードか、イベントの保存先なしで"
                     "書かれた期間の記録。その行自体が原始記録で、イベントは作りません）")
        self._unrecorded = unrecorded
        unprocessed = primary.unprocessed(events)
        if unprocessed:
            by_stage = {}
            for row in unprocessed:
                for stage in row["missing"]:
                    by_stage[stage] = by_stage.get(stage, 0) + 1
            self.add("unprocessed", SEVERITY_INFO, "events",
                     f"抽出の完了の記録が無い発言が {len(unprocessed)} 件あります（段階ごと: {by_stage}。再処理は未実装です。"
                     "完了の記録だけが失われた、反映済みの発言を含むことがあります）")
        # 旧版のコード（MVP21 以前）との互換性
        features = store["features"]
        if features:
            self.add("compatibility", SEVERITY_INFO, "events",
                     f"この記憶ストアは、MVP21 以前のコードでは読めない機能を使っています: {', '.join(features)}")
        for used, feature, label in ((rejected, primary.FEATURE_DECISION_REJECT, "判断のログに却下のイベント"),
                                     (dismissed, primary.FEATURE_PENDING_DISMISSED, "長期保留に却下済みの状態")):
            if used and feature not in features:
                self.add("compatibility", SEVERITY_WARNING, "events",
                         f"{label}がありますが、記憶ストアの識別（store.json）に機能 {feature} の記録がありません")
        self.counts["events"] = {"origin_id": store["origin_id"], "origins": len(store.get("origins", [])),
                                 "sessions": sessions, "events": len(events), "unprocessed": len(unprocessed),
                                 "unrecorded": self._unrecorded, "layers": self._layer_counts,
                                 "features": list(features)}

    def _check_layers(self, ordered, writers=None):
        """各記憶層のファイルを、一次記憶に記録した完全性の基準と照らす（events.check_layer。対話の起動時と同じ照合）。"""
        anchors = primary.layer_anchors(ordered)
        counts = {}
        paths = {layer: self.paths.get(file_name) for file_name, layer in self.LAYER_FILES.items()}
        # プロジェクトごとの作業記憶（層の名前に、プロジェクトが付いている）
        for name in anchors:
            kind, _, project = name.partition(":")
            if project and kind in ("working_memory", "working_memory_history") and self.paths.get("working_memory"):
                current, history = project_working_memory_paths(
                    self.paths["working_memory"], self.paths.get("working_memory_history"), project)
                paths[name] = current if kind == "working_memory" else history
        for name, path in paths.items():
            if path is None:
                continue
            check = primary.check_layer(name, anchors.get(name), path, writers=writers)
            status = check["status"]
            counts[status] = counts.get(status, 0) + 1
            label = primary.layer_label(name)
            if status == primary.CHECK_UNRECORDED:
                self.add("layer_integrity", SEVERITY_ERROR, name,
                         f"{label}は、検証済みの記憶として扱えません: {check['detail']}（イベントを使わない版のコードの使用か、"
                         "外部からの変更。区別できません。内容が正しいかは確かめられません。対話は、この層と、この層に依存する確定を止めます）")
            elif status in primary.CHECK_PROBLEMS:
                self.add("layer_integrity", SEVERITY_ERROR, name, f"{label}の完全性を確かめられません: {check['detail']}")
            elif status == primary.CHECK_UNVERIFIED:
                self.add("layer_integrity", SEVERITY_WARNING, name, f"{label}: {check['detail']}")
            elif status == primary.CHECK_NO_ANCHOR and check["state"] == primary.STATE_PRESENT:
                self.add("layer_integrity", SEVERITY_INFO, name,
                         f"{label}: 完全性の基準が、まだ記録されていません（これより前の欠落は、確かめられません）")
        # 過去のセッションの開始の記録に残っている、記録の無い追記・変更（見つかった事実として示す。その状態は、基準に
        # なっていない：正常に終了した時点の内容に戻るまで、上の照合にも現れ続ける）
        past = {}
        for event in ordered:
            if event["kind"] == primary.KIND_SESSION_START and isinstance(event["body"], dict):
                for name, note in (event["body"].get("layer_notes") or {}).items():
                    if isinstance(note, dict) and note.get("status") == primary.CHECK_UNRECORDED:
                        past.setdefault(name, []).append(event["session_id"])
        for name, found in past.items():
            self.add("event_coverage", SEVERITY_WARNING, name,
                     f"{primary.layer_label(name)}: 過去に、一次記憶のイベントに記録の無い追記・変更がありました"
                     f"（{len(found)} 回。見つけたセッション: {', '.join(found[:3])}{' ほか' if len(found) > 3 else ''}）")
        self._layer_counts = counts

    def run(self):
        started = time.perf_counter()
        self.check_conversation()
        self.check_memories()
        self.check_structured()
        self.check_working_memory()
        self.check_decisions()
        self.check_events()
        elapsed = time.perf_counter() - started
        summary = {s: sum(1 for f in self.findings if f.severity == s) for s in SEVERITIES}
        return {
            "audit_format": 1,
            "now": self.now.isoformat(timespec="seconds"),
            "stale_days": self.stale_days,
            "project": self.project,
            "files": self.files,
            "counts": self.counts,
            "links": self.links,
            "summary": summary,
            "findings": [f.as_dict() for f in self.findings],
            "unverified": list(UNVERIFIED),
            "elapsed_ms": round(elapsed * 1000),
        }


def audit(paths, now=None, stale_days=DEFAULT_STALE_DAYS, project=None):
    """paths（FILES の名前 → パス）の記憶を点検し、報告（辞書）を返す。何も書き換えない。"""
    return Auditor(paths, now=now, stale_days=stale_days, project=project).run()


def paths_in(data_dir, decisions=None, devlog_store=None):
    data_dir = Path(data_dir)
    paths = {name: data_dir / filename for name, filename in FILES.items()}
    paths["events"] = data_dir / "events"  # MVP22: 一次記憶のイベントのディレクトリ
    if decisions is not None:
        paths["decisions"] = Path(decisions)
    if devlog_store is not None:
        paths["devlog"] = Path(devlog_store)  # MVP23: 取り込んだ開発AIの会話（acm-devlog import の保存先）
    return paths


STATUS_LABELS = {
    "ok": "読めた",
    "missing": "無い",
    "not_given": "指定なし",
    "unreadable": "読めない",
    "broken": "読めない行あり",
    "invalid": "形式が不正",
}
LINK_LABELS = {
    LINK_VERIFIED: "発言 ID で確認",
    LINK_DANGLING: "参照先なし",
    LINK_MISMATCH: "参照先と不一致",
    LINK_UNCHECKED: "会話の記録を読めず未確認",
    LINK_APPROVED: "承認の画面で利用者が書いたもの（照らす発言は無い）",
    "legacy_unique": "ID なし・候補1行（未確定）",
    "legacy_same_text": "ID なし・同じ本文が複数（特定できない）",
    "legacy_multiple": "ID なし・候補が複数（特定できない）",
    "legacy_none": "ID なし・候補なし",
    "legacy_unchecked": "ID なし・会話原文が読めず未確認",
    "no_history_event": "変更履歴にイベントなし",
}


def format_report(report, max_findings=50):
    lines = ["# 忘れないAI：記憶の点検（読み取り専用。記憶は変更していません）", f"点検の時刻: {report['now']}"]
    if report["project"] is not None:
        lines.append(f"判断の点検の対象: プロジェクト {report['project']}")
    summary = report["summary"]
    lines.append(f"結果: 不整合 {summary['error']} 件 / 要確認 {summary['warning']} 件 / 報告 {summary['info']} 件")
    lines.append("")
    lines.append("## ファイル")
    for name, info in report["files"].items():
        detail = f"（{info['detail']}）" if info.get("detail") else ""
        lines.append(f"- {name}: {STATUS_LABELS.get(info['status'], info['status'])} {info['records']} 件{detail}")
    if "conversation" in report["counts"]:
        c = report["counts"]["conversation"]
        lines.append(
            f"- 会話原文: {c['lines']} 行（出典の項目あり {c['current_lines']} 行・古い形式 {c['legacy_lines']} 行、セッション {c['sessions']}）"
        )
    lines.append("")
    lines.append("## 記憶の根拠")
    if not report["links"]:
        lines.append("- 点検した記憶はありません")
    for layer, kinds in report["links"].items():
        text = "、".join(f"{LINK_LABELS.get(k, k)} {n}" for k, n in sorted(kinds.items()))
        lines.append(f"- {layer}: {text}")
    lines.append("")
    lines.append("## 見つかったこと")
    findings = sorted(report["findings"], key=lambda f: SEVERITIES.index(f["severity"]))
    if not findings:
        lines.append("- なし")
    for finding in findings[:max_findings]:
        label = {"error": "不整合", "warning": "要確認", "info": "報告"}[finding["severity"]]
        lines.append(f"- [{label}] {finding['check']} {finding['target']}: {finding['detail']}")
    if len(findings) > max_findings:
        lines.append(f"- ほかに {len(findings) - max_findings} 件（--json ですべて出せます）")
    lines.append("")
    lines.append("## 未検証（機械的に確かめられないため、検証済みとして扱いません）")
    for item in report["unverified"]:
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


def main(argv=None, out=None):
    out = out or sys.stdout
    parser = argparse.ArgumentParser(
        prog="python -m ai_context_memory.audit",
        description="記憶を AI を使わずに点検する（読み取り専用。報告だけで、記憶を変更しない）",
    )
    parser.add_argument("--data-dir", required=True, help="記憶のファイルがあるディレクトリ（既定値は無い）")
    parser.add_argument("--decisions", help="判断の記憶のファイル（既定は --data-dir の decisions.jsonl）")
    parser.add_argument("--devlog", help="取り込んだ開発AIの会話の保存先（acm-devlog import の --store）。会話の候補から承認した判断の出典を照らす")
    parser.add_argument("--project", help="判断の点検を1つのプロジェクトに限る")
    parser.add_argument("--now", help="経過日数の基準の日時（ISO 8601、タイムゾーンつき。既定は現在）")
    parser.add_argument("--stale-days", type=int, default=DEFAULT_STALE_DAYS, help="長く残っているとみなす日数")
    parser.add_argument("--json", action="store_true", help="JSON で出力する")
    parser.add_argument("--max-findings", type=int, default=50)
    args = parser.parse_args(argv)
    now = None
    if args.now:
        now = sources.parse_time(args.now)
        if now is None:
            parser.error("--now はタイムゾーンつきの ISO 8601 の日時で指定してください")
    if not Path(args.data_dir).is_dir():
        parser.error(f"--data-dir がディレクトリではありません: {args.data_dir}")
    report = audit(paths_in(args.data_dir, args.decisions, args.devlog), now=now, stale_days=args.stale_days, project=args.project)
    if args.json:
        out.write(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    else:
        out.write(format_report(report, args.max_findings))
    return 1 if report["summary"]["error"] else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
