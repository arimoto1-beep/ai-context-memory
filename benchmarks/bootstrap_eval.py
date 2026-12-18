"""初期学習の先行調査（MVP21。正式な実装は MVP26）。記憶ストアには書かない。

既存の登録済みの判断を AI に見せず、リポジトリの文書と Git の履歴だけから、設計判断とその理由をどこまで取り出せるかを測る。

    python -X utf8 -m benchmarks.bootstrap_eval corpus  --out <DIR> --commit <コミット> [--repo .] [--gold <正解>]
    python -X utf8 -m benchmarks.bootstrap_eval extract --out <DIR> --condition all --model <モデル> [--effort high] [--limit N] [--workers 3]
    python -X utf8 -m benchmarks.bootstrap_eval judge   --out <DIR> --condition all --model <モデル> [--effort high] --gold <正解>
    python -X utf8 -m benchmarks.bootstrap_eval report  --out <DIR> [--gold <正解>]

- 素材（corpus）: 指定したコミットの時点の、追跡されている Markdown（README・docs）と、そのコミットまでのコミットの説明文。
  作業ツリーではなく Git の中身（git show <コミット>:<パス>）から読む（同じ条件で再現するため）。
  CLAUDE.local.md・.claude/ など追跡されていないローカルの設定、記憶ストア、評価の結果は素材に入れない
- 秘密の除外: AI へ渡す前に、秘密の形の行（API キー・トークン・パスワードの代入、秘密鍵）を伏せ、利用者のホームディレクトリ名を
  <user> に置き換える。伏せた数を記録する（Git の履歴には、消した秘密が残りうるため）
- 条件: all（すべての素材）と no-copies（正解の判断の文をほぼそのまま含む段落と、判断の ID（d001 など）を書いた行を空にする。
  文書に写した判断の記録を読み写すだけで当たりになるのを避ける。正解は Python だけが使い、AI へは渡さない）
- 抽出（extract）: 素材の区切り（chunk）ごとに claude -p を1回呼ぶ。製品の llm.ClaudeCLI（API キーを渡さない、--safe-mode、
  道具なし）と、ai_eval.Recorder（解析より前に入出力を保存する、--effort を足す）を使う。claude の作業ディレクトリは
  出力のディレクトリ（リポジトリの外）。終わった区切りは飛ばす（中断・再開）。失敗した区切りは記録し、黙ってやり直さない
- 区別: AI に、各候補を explicit_decision（文書に判断として書かれている）・inferred_intent（AI の推測）・fact（確かめられる事実）
  に分けさせ、時期（current / past / unknown）を付けさせる。引用（ファイル・行・原文）は Python が素材と照らして確かめる
- 採点（judge）: 正解（再取得のコマンドの出力を保存したもの）の判断ごとに、AI に候補の一覧（文と理由だけ。素材は見せない）
  から同じ判断を選ばせる。Python の文字の重なりによる照合も並べて記録する
- 記録: モデル・effort・claude の版・コミット・素材のハッシュ・処理時間・トークン数（claude -p の usage）
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
import unicodedata
from datetime import datetime
from pathlib import Path

from . import ai_eval

CHUNK_CHARS = 9000  # 1回の抽出で渡す素材の文字数の目安（見出しの区切りで切る）
COMMITS_PER_CHUNK = 12
COPY_CONTAINMENT = 0.6  # 正解の文の文字3つ組のうち、段落に含まれる割合がこれ以上なら「写し」とみなす
CONDITIONS = ("all", "no-copies")
KINDS = ("explicit_decision", "inferred_intent", "fact")
STATUSES = ("current", "past", "unknown")

SECRET_LINE = re.compile(
    r"(sk-ant-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?i:(api[_-]?key|auth[_-]?token|secret|password|passwd)\s*[:=]\s*['\"]?[A-Za-z0-9_\-./+]{12,}))"
)
HOME_DIR = re.compile(r"(?i)([A-Z]:[\\/]+Users[\\/]+)([^\\/\s\"'`<>]+)")

EXTRACTION_PROMPT = """You read part of a software project's repository (documents or commit messages) and list the design decisions it records.

A design decision is a choice about how the system is built or operated, together with what it rules out (e.g. "the AI judges meaning; Python commits state transitions").
For each decision, return:
- statement: the decision in one sentence, in the language of the source (Japanese sources -> Japanese)
- reason: why it was decided, only if the source states the reason; otherwise null (never invent a reason)
- kind: "explicit_decision" if the source states it as a decision, policy or rule; "inferred_intent" if you infer it from what was built or changed; "fact" if it is only a verifiable description of the current code or behavior
- status: "current" if the source presents it as in force; "past" if the source says it was replaced, ended or was only temporary; "unknown" otherwise
- evidence: 1-3 citations, each {"line_start": n, "line_end": m, "quote": "..."} where the quote is copied verbatim from those numbered lines (a contiguous part of one line is enough)
- reason_evidence: citations for the reason in the same form, or [] when reason is null

Rules:
- Cite only the numbered lines you were given. Do not add knowledge from outside the given text.
- Do not list routine implementation details, test results, numbers of a single experiment, or future ideas that were not decided.
- Merge duplicates within this text. At most 25 decisions.
- Output only a JSON array, no prose."""

JUDGE_PROMPT = """You compare one reference design decision with a numbered list of candidate decisions that another process extracted.
Pick the candidates that state the same decision (the same choice and the same scope; a narrower or broader version counts only if the core choice is the same).
Then say whether any picked candidate also gives the same reason as the reference ("same", "partial", "none", or "no_reference_reason" when the reference has no reason).
Output only JSON: {"matches": [candidate numbers], "reason": "same" | "partial" | "none" | "no_reference_reason", "note": "one short sentence"}"""


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git(repo, *args):
    completed = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8", check=True)
    return completed.stdout


# --- 正解 ---


GOLD_LINE = re.compile(r"^- (d\d{3}) 「(.*)」$")
REASON_LINE = re.compile(r"^\s+理由: 「(.*?)」")


def load_gold(path):
    """再取得のコマンドの出力（判断の記録のブロック）から、現在有効な判断の ID・文・理由を読む。"""
    gold = []
    section = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            section = line
            continue
        if section is None or not section.startswith("## 現在有効な判断"):
            continue
        m = GOLD_LINE.match(line)
        if m:
            gold.append({"id": m.group(1), "statement": m.group(2), "reason": None})
            continue
        m = REASON_LINE.match(line)
        if m and gold:
            gold[-1]["reason"] = m.group(1)
    if not gold:
        raise SystemExit(f"正解の判断を読めません: {path}（再取得のコマンドの出力を保存したファイルを渡してください）")
    return gold


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", "", text)


def trigrams(text):
    text = normalize(text)
    return {text[i:i + 3] for i in range(len(text) - 2)}


def containment(needle, haystack_grams):
    grams = trigrams(needle)
    return len(grams & haystack_grams) / len(grams) if grams else 0.0


# --- 素材 ---


def sanitize(text, counts):
    """秘密の形の行を伏せ、ホームディレクトリ名を置き換える。"""
    lines = []
    for line in text.splitlines():
        if SECRET_LINE.search(line):
            counts["secret_lines"] += 1
            lines.append("[redacted: secret-like line]")
            continue
        replaced, n = HOME_DIR.subn(lambda m: m.group(1) + "<user>", line)
        counts["home_dirs"] += n
        lines.append(replaced)
    return lines


def split_sections(lines):
    """見出し（#）の行で区切った (開始行, 終了行) の並び。行番号は 1 から。"""
    starts = [i for i, line in enumerate(lines) if line.startswith("#")] or [0]
    if starts[0] != 0:
        starts.insert(0, 0)
    bounds = starts[1:] + [len(lines)]
    return [(s + 1, e) for s, e in zip(starts, bounds) if e > s]


def pieces(lines):
    """見出しで区切り、上限（CHUNK_CHARS）を超える節は空行の位置で分けた (開始行, 終了行) の並び。"""
    result = []
    for start, end in split_sections(lines):
        piece_start, size, last_blank = start, 0, None
        for number in range(start, end + 1):
            size += len(lines[number - 1]) + 1
            if not lines[number - 1].strip():
                last_blank = number
            if size > CHUNK_CHARS and number > piece_start:
                cut = last_blank if last_blank and last_blank > piece_start else number - 1
                result.append((piece_start, cut))
                piece_start = cut + 1
                size = sum(len(lines[n - 1]) + 1 for n in range(piece_start, number + 1))
                last_blank = None
        if piece_start <= end:
            result.append((piece_start, end))
    return result


def paragraphs(lines, start, end):
    """空行で区切った段落の (開始行, 終了行)。"""
    result, current = [], None
    for number in range(start, end + 1):
        if lines[number - 1].strip():
            current = [number, number] if current is None else [current[0], number]
        elif current is not None:
            result.append(tuple(current))
            current = None
    if current is not None:
        result.append(tuple(current))
    return result


DECISION_ID = re.compile(r"\bd0\d{2}\b")


def copied_lines(lines, gold, where, copies):
    """no-copies で除く行：正解の判断の文をほぼそのまま含む段落と、判断の ID（d001 など）を書いた行。

    判断の ID を書いた行は、記憶ストアの記録（フックの出力など）を文書へ写したもので、元の議論ではないため除く
    （ID を例として使った設計の説明も除かれる。厳しめの条件）。
    """
    excluded = set()
    for start, end in paragraphs(lines, 1, len(lines)):
        grams = trigrams("\n".join(lines[start - 1:end]))
        hit = [g["id"] for g in gold if containment(g["statement"], grams) >= COPY_CONTAINMENT]
        if hit:
            copies.append({"path": where, "line_start": start, "line_end": end, "gold": hit, "rule": "statement"})
            excluded.update(range(start, end + 1))
    for number, line in enumerate(lines, 1):
        if DECISION_ID.search(line) and number not in excluded:
            copies.append({"path": where, "line_start": number, "line_end": number, "gold": [], "rule": "decision_id"})
            excluded.add(number)
    return excluded


def build_corpus(repo, commit, out, gold_path=None):
    repo, out = Path(repo), Path(out)
    commit = git(repo, "rev-parse", commit).strip()
    out.mkdir(parents=True, exist_ok=True)
    gold = load_gold(gold_path) if gold_path else []
    counts = {"secret_lines": 0, "home_dirs": 0}
    files = []
    for entry in git(repo, "ls-tree", "-r", commit).splitlines():
        meta, path = entry.split("\t", 1)
        _, kind, blob = meta.split()
        if kind != "blob" or not path.endswith(".md"):
            continue
        text = git(repo, "show", f"{commit}:{path}")
        if not text.strip():
            continue
        files.append({"path": path, "blob": blob, "lines": sanitize(text, counts)})
    chunks = []
    copies = []
    for f in files:
        lines = f["lines"]
        excluded = copied_lines(lines, gold, f["path"], copies) if gold else set()
        current = None
        for start, end in pieces(lines):
            size = sum(len(line) + 1 for line in lines[start - 1:end])
            if current and current["chars"] + size > CHUNK_CHARS:
                chunks.append(current)
                current = None
            if current is None:
                current = {"source": "file", "path": f["path"], "blob": f["blob"], "line_start": start, "line_end": end, "chars": 0}
            current["line_end"] = end
            current["chars"] += size
        if current:
            chunks.append(current)
        for chunk in chunks:
            if chunk.get("path") == f["path"]:
                chunk["excluded_lines"] = sorted(n for n in excluded if chunk["line_start"] <= n <= chunk["line_end"])
    # コミットの説明文（古い順）。行は「commit <ハッシュ>」の行と、その説明文の行
    log = git(repo, "log", "--reverse", "--format=%H%x1f%aI%x1f%B%x1e", commit)
    commits = []
    for record in log.split("\x1e"):
        if not record.strip():
            continue
        sha, date, body = record.strip("\n").split("\x1f", 2)
        commits.append({"commit": sha, "date": date, "lines": sanitize(body.strip(), counts)})
    for i in range(0, len(commits), COMMITS_PER_CHUNK):
        group = commits[i:i + COMMITS_PER_CHUNK]
        lines, owners = [], []
        for c in group:
            lines.append(f"commit {c['commit'][:12]} ({c['date']})")
            owners.append(c["commit"])
            for line in c["lines"]:
                lines.append(line)
                owners.append(c["commit"])
            lines.append("")
            owners.append(c["commit"])
        excluded = copied_lines(lines, gold, "git-log", copies) if gold else set()
        chunks.append({"source": "commits", "lines": lines, "owners": owners, "line_start": 1, "line_end": len(lines),
                       "chars": sum(len(x) + 1 for x in lines), "excluded_lines": sorted(excluded)})
    by_path = {f["path"]: f["lines"] for f in files}
    for number, chunk in enumerate(chunks, 1):
        chunk["id"] = f"c{number:03d}"
        if chunk["source"] == "file":
            chunk["lines"] = by_path[chunk["path"]][chunk["line_start"] - 1:chunk["line_end"]]
        chunk["sha256"] = sha256("\n".join(chunk["lines"]))
    corpus = {
        "created_at": now(), "repo_commit": commit, "files": [{"path": f["path"], "blob": f["blob"], "lines": len(f["lines"])} for f in files],
        "commits": len(commits), "chunks": chunks, "sanitized": counts, "gold_used_for_copy_filter": bool(gold),
        "copies": copies, "copy_containment": COPY_CONTAINMENT, "chunk_chars": CHUNK_CHARS,
    }
    corpus["sha256"] = sha256(json.dumps([c["sha256"] for c in chunks]))
    (out / "corpus.json").write_text(json.dumps(corpus, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"素材: コミット {commit[:12]}、文書 {len(files)}、コミット {len(commits)}、区切り {len(chunks)}、"
          f"伏せた行 {counts['secret_lines']}、置き換えたホームディレクトリ {counts['home_dirs']}、写しの段落 {len(copies)}")
    return corpus


def chunk_text(chunk, condition):
    """AI へ渡す、行番号つきの素材。no-copies では写しの段落の行を空にする（行番号は保つ）。"""
    excluded = set(chunk.get("excluded_lines", [])) if condition == "no-copies" else set()
    offset = chunk["line_start"]
    header = (f"[source: file {chunk['path']}, lines {chunk['line_start']}-{chunk['line_end']}]" if chunk["source"] == "file"
              else "[source: commit messages]")
    body = []
    for i, line in enumerate(chunk["lines"]):
        number = offset + i
        body.append(f"{number}: " + ("" if number in excluded else line))
    return header + "\n" + "\n".join(body)


# --- 抽出 ---


def load_corpus(out):
    path = Path(out) / "corpus.json"
    if not path.exists():
        raise SystemExit("corpus.json がありません。先に corpus を実行してください")
    return json.loads(path.read_text(encoding="utf-8"))


def require_no_api_keys():
    present = [k for k in ai_eval.API_KEYS if os.environ.get(k)]
    if present:
        raise SystemExit(f"API キーの環境変数 {present} が設定されています。外してから実行してください（サブスクリプションで実行するため）")


class _ThreadRouter:
    """llm.subprocess の代わり。run だけを、スレッドごとに設定した記録つきの関数へ回す（ほかは subprocess のまま）。

    subprocess.run そのものを書き換えると、並列の呼び出しの記録が混ざり、ほかの処理（git など）も記録されるため。
    """

    def __init__(self, module):
        self._module = module
        self._local = threading.local()

    def __getattr__(self, name):
        if name == "run":
            return getattr(self._local, "run", None) or self._module.run
        return getattr(self._module, name)


class routed_llm:
    """抽出・採点の間だけ、llm.subprocess を _ThreadRouter にする（with で使う。スレッドを始める前に入る）。"""

    def __enter__(self):
        from ai_context_memory import llm

        self.llm = llm
        self.original = llm.subprocess
        llm.subprocess = _ThreadRouter(self.original)
        return self

    def __exit__(self, *exc):
        self.llm.subprocess = self.original


def call_claude(folder, system_prompt, prompt, role, model, effort, cwd):
    """claude -p を1回呼ぶ（製品の ClaudeCLI と ai_eval.Recorder）。(応答の本文, 呼び出しの記録) を返す。routed_llm の中で呼ぶ。"""
    from ai_context_memory import llm

    router = llm.subprocess
    if not isinstance(router, _ThreadRouter):
        raise RuntimeError("call_claude は routed_llm の中で呼んでください")
    recorder = ai_eval.Recorder(folder, subprocess.run, effort=effort)

    def run_in(command, **kwargs):
        kwargs.setdefault("cwd", cwd)  # claude の作業ディレクトリをリポジトリの外にする
        return recorder(command, **kwargs)

    client = llm.ClaudeCLI(model=model)
    router._local.run = run_in
    try:
        text = client._run(system_prompt, prompt, role)
        return text, client.calls[-1]
    except llm.LLMError as e:
        return None, {**(client.calls[-1] if client.calls else {}), "error": str(e)[:300]}
    finally:
        router._local.run = None


def extract_one(out, chunk, condition, model, effort):
    folder = Path(out) / condition / "chunks" / chunk["id"]
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    text, call = call_claude(folder / "calls", EXTRACTION_PROMPT, chunk_text(chunk, condition), "bootstrap_extract",
                             model, effort, Path(out))
    result = {"chunk": chunk["id"], "status": "error", "call": call, "elapsed_s": round(time.perf_counter() - started, 1),
              "finished_at": now(), "model": model, "effort": effort}
    if text is not None:
        try:
            items = json.loads(strip_fence(text))
            if not isinstance(items, list):
                raise ValueError("JSON の配列ではありません")
            result.update({"status": "ok", "candidates": [validate(item, chunk, condition) for item in items]})
        except (ValueError, json.JSONDecodeError) as e:
            result.update({"status": "unparsable", "error": str(e)[:300]})
    (folder / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result["status"]


def strip_fence(text):
    text = text.strip()
    m = re.match(r"^```[a-zA-Z]*\n(.*)\n```$", text, re.S)
    return m.group(1) if m else text


def check_citations(citations, chunk, condition):
    """引用を素材と照らす。[{..., "valid": bool, "problem": str|None, "commit": ...}]。"""
    excluded = set(chunk.get("excluded_lines", [])) if condition == "no-copies" else set()
    checked = []
    for c in citations if isinstance(citations, list) else []:
        row = {"line_start": c.get("line_start") if isinstance(c, dict) else None,
               "line_end": c.get("line_end") if isinstance(c, dict) else None,
               "quote": c.get("quote") if isinstance(c, dict) else None, "valid": False, "problem": None}
        start, end, quote = row["line_start"], row["line_end"] or row["line_start"], row["quote"]
        if not isinstance(start, int) or not isinstance(end, int) or not isinstance(quote, str) or not quote.strip():
            row["problem"] = "形式"
        elif not (chunk["line_start"] <= start <= end <= chunk["line_end"]):
            row["problem"] = "範囲外の行"
        elif any(n in excluded for n in range(start, end + 1)):
            row["problem"] = "除いた行"
        else:
            text = "".join(chunk["lines"][start - chunk["line_start"]:end - chunk["line_start"] + 1])
            if normalize(quote) in normalize(text):
                row["valid"] = True
            else:
                row["problem"] = "原文に無い"
            if chunk["source"] == "file":
                row["path"], row["blob"] = chunk["path"], chunk["blob"]
            else:
                row["commit"] = chunk["owners"][start - 1]
        checked.append(row)
    return checked


def validate(item, chunk, condition):
    if not isinstance(item, dict):
        return {"raw": repr(item)[:300], "valid": False, "problems": ["要素がオブジェクトではない"]}
    evidence = check_citations(item.get("evidence"), chunk, condition)
    reason_evidence = check_citations(item.get("reason_evidence"), chunk, condition)
    problems = []
    if not isinstance(item.get("statement"), str) or not item["statement"].strip():
        problems.append("statement が無い")
    if item.get("kind") not in KINDS:
        problems.append(f"kind が不正: {item.get('kind')}")
    if item.get("status") not in STATUSES:
        problems.append(f"status が不正: {item.get('status')}")
    if not evidence or not all(c["valid"] for c in evidence):
        problems.append("根拠の引用を確かめられない")
    if item.get("reason") and not (reason_evidence and all(c["valid"] for c in reason_evidence)):
        problems.append("理由の引用を確かめられない")
    return {"statement": item.get("statement"), "reason": item.get("reason"), "kind": item.get("kind"),
            "status": item.get("status"), "evidence": evidence, "reason_evidence": reason_evidence,
            "chunk": chunk["id"], "valid": not problems, "problems": problems}


def extract(out, condition, model, effort=None, limit=None, workers=3, only=None):
    require_no_api_keys()
    if condition not in CONDITIONS:
        raise SystemExit(f"--condition は {' / '.join(CONDITIONS)} のどれかです")
    corpus = load_corpus(out)
    if condition == "no-copies" and not corpus["gold_used_for_copy_filter"]:
        raise SystemExit("no-copies には、corpus を --gold つきで作る必要があります")
    chunks = corpus["chunks"]
    if only:
        chunks = [c for c in chunks if c["id"] in set(only)]
    if limit:
        chunks = chunks[:limit]
    todo = [c for c in chunks if not (Path(out) / condition / "chunks" / c["id"] / "result.json").exists()]
    run_dir = Path(out) / condition / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now().astimezone()
    (run_dir / f"{started.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps({
        "started_at": started.isoformat(timespec="seconds"), "condition": condition, "model": model,
        "effort": effort, "claude_version": ai_eval.claude_version(), "code": ai_eval.code_version(),
        "corpus_sha256": corpus["sha256"], "repo_commit": corpus["repo_commit"], "chunks": [c["id"] for c in todo],
        "workers": workers, "python": sys.version.split()[0], "platform": platform.platform(),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"抽出 {condition}: {len(todo)} 区切り（済み {len(chunks) - len(todo)}、モデル {model}、effort {effort or '未指定'}）", flush=True)
    with routed_llm(), concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(extract_one, out, c, condition, model, effort): c for c in todo}
        for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
            print(f"[{n}/{len(todo)}] {futures[future]['id']}: {future.result()}", flush=True)


# --- 採点 ---


def load_results(out, condition):
    results = []
    for path in sorted((Path(out) / condition / "chunks").glob("*/result.json")):
        results.append(json.loads(path.read_text(encoding="utf-8")))
    return results


def candidate_list(results):
    candidates = []
    for r in results:
        for c in r.get("candidates", []):
            if c.get("statement"):
                candidates.append(c)
    return candidates


def lexical_match(gold, candidates):
    """Python の照合：正解の文の文字3つ組を最も多く含む候補と、その割合。"""
    best = (None, 0.0)
    for number, c in enumerate(candidates, 1):
        score = containment(gold["statement"], trigrams(c["statement"] + " " + (c.get("reason") or "")))
        if score > best[1]:
            best = (number, score)
    return {"best": best[0], "containment": round(best[1], 3)}


def judge(out, condition, gold_path, model, effort=None):
    require_no_api_keys()
    gold = load_gold(gold_path)
    candidates = candidate_list(load_results(out, condition))
    if not candidates:
        raise SystemExit("候補がありません。先に extract を実行してください")
    listing = "\n".join(
        f"{n}. {c['statement']}" + (f" (reason: {c['reason']})" if c.get("reason") else "")
        for n, c in enumerate(candidates, 1)
    )
    folder = Path(out) / condition / "judge"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for g in gold:
        path = folder / f"{g['id']}.json"
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        prompt = (f"[reference decision]\n{g['statement']}\n[/reference decision]\n\n[reference reason]\n{g['reason'] or '(none)'}\n"
                  f"[/reference reason]\n\n[candidates]\n{listing}\n[/candidates]")
        with routed_llm():
            text, call = call_claude(folder / "calls" / g["id"], JUDGE_PROMPT, prompt, "bootstrap_judge", model, effort,
                                     Path(out))
        row = {"gold": g["id"], "status": "error", "call": call, "model": model, "effort": effort,
               "candidates": len(candidates), "lexical": lexical_match(g, candidates)}
        if text is not None:
            try:
                verdict = json.loads(strip_fence(text))
                matches = [m for m in verdict.get("matches", []) if isinstance(m, int) and 1 <= m <= len(candidates)]
                row.update({"status": "ok", "matches": matches, "reason": verdict.get("reason"), "note": verdict.get("note"),
                            "matched": [{k: candidates[m - 1].get(k) for k in ("statement", "kind", "status", "valid", "chunk")}
                                        for m in matches]})
            except (ValueError, json.JSONDecodeError, AttributeError) as e:
                row.update({"status": "unparsable", "error": str(e)[:300]})
        path.write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding="utf-8")
        rows.append(row)
        print(f"{g['id']}: {row['status']} {row.get('matches')}", flush=True)
    return rows


# --- 集計 ---


def usage_totals(calls):
    total = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    for call in calls:
        for key in total:
            total[key] += ((call or {}).get("usage") or {}).get(key) or 0
    return total


def summarize(out, condition, gold_path=None):
    results = load_results(out, condition)
    if not results:
        return None
    candidates = candidate_list(results)
    calls = [r.get("call") for r in results]
    summary = {
        "condition": condition,
        "chunks": len(results),
        "status": {s: sum(1 for r in results if r["status"] == s) for s in sorted({r["status"] for r in results})},
        "models": sorted({r.get("model") or "?" for r in results}),
        "efforts": sorted({r.get("effort") or "未指定" for r in results}),
        "candidates": len(candidates),
        "valid_citations": sum(1 for c in candidates if c.get("valid")),
        "kinds": {k: sum(1 for c in candidates if c.get("kind") == k) for k in KINDS},
        "statuses": {s: sum(1 for c in candidates if c.get("status") == s) for s in STATUSES},
        "with_reason": sum(1 for c in candidates if c.get("reason")),
        "extract_elapsed_s": round(sum(r.get("elapsed_s") or 0 for r in results), 1),
        "extract_usage": usage_totals(calls),
    }
    judged = sorted((Path(out) / condition / "judge").glob("d*.json"))
    if judged:
        rows = [json.loads(p.read_text(encoding="utf-8")) for p in judged]
        ok = [r for r in rows if r["status"] == "ok"]
        summary["judge"] = {
            "gold": len(rows), "judged": len(ok),
            "found": sum(1 for r in ok if r["matches"]),
            "found_valid": sum(1 for r in ok if any(m.get("valid") for m in r["matched"])),
            "found_explicit": sum(1 for r in ok if any(m.get("kind") == "explicit_decision" for m in r["matched"])),
            "reason": {v: sum(1 for r in ok if r.get("reason") == v) for v in ("same", "partial", "none", "no_reference_reason")},
            "per_gold": {r["gold"]: {"matches": r.get("matches"), "reason": r.get("reason"), "lexical": r["lexical"],
                                     "kinds": [m.get("kind") for m in r.get("matched", [])]} for r in rows},
            "judge_usage": usage_totals([r.get("call") for r in rows]),
        }
    return summary


def report(out, gold_path=None):
    corpus = load_corpus(out)
    summaries = {c: summarize(out, c, gold_path) for c in CONDITIONS}
    result = {"repo_commit": corpus["repo_commit"], "corpus_sha256": corpus["sha256"], "chunks_total": len(corpus["chunks"]),
              "sanitized": corpus["sanitized"], "copies": len(corpus["copies"]),
              "conditions": {c: s for c, s in summaries.items() if s}}
    (Path(out) / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m benchmarks.bootstrap_eval")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("corpus")
    p.add_argument("--out", required=True)
    p.add_argument("--repo", default=".")
    p.add_argument("--commit", required=True, help="素材にするコミット（固定する。HEAD のような動く名前は避ける）")
    p.add_argument("--gold", help="写しの段落を見つけるための正解（AI へは渡さない）")
    p = sub.add_parser("extract")
    p.add_argument("--out", required=True)
    p.add_argument("--condition", required=True, choices=CONDITIONS)
    p.add_argument("--model", required=True)
    p.add_argument("--effort", choices=ai_eval.EFFORTS)
    p.add_argument("--limit", type=int)
    p.add_argument("--only", nargs="*")
    p.add_argument("--workers", type=int, default=3)
    p = sub.add_parser("judge")
    p.add_argument("--out", required=True)
    p.add_argument("--condition", required=True, choices=CONDITIONS)
    p.add_argument("--gold", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--effort", choices=ai_eval.EFFORTS)
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    p.add_argument("--gold")
    args = parser.parse_args(argv)
    if args.command == "corpus":
        build_corpus(args.repo, args.commit, args.out, args.gold)
    elif args.command == "extract":
        extract(args.out, args.condition, args.model, args.effort, args.limit, args.workers, args.only)
    elif args.command == "judge":
        judge(args.out, args.condition, args.gold, args.model, args.effort)
    else:
        report(args.out, args.gold)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
