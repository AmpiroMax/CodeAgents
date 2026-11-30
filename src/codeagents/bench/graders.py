"""Graders for the nightly tasks; ``[grader] kind`` in a task file picks one.

Each grader looks at what one attempt left behind (:class:`RunArtifacts`: the
workspace, the run directory and the compact ``events.jsonl`` transcript) and
returns a :class:`Grade`. ``Grade.error`` is set when the grader itself could
not run (no Chrome, arXiv down); such rows are reported as "not graded"
instead of counting against the model.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from codeagents.bench import browser, citations
from codeagents.bench.tasks import TaskSpec


@dataclass
class Grade:
    passed: bool
    score: float
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunArtifacts:
    task: TaskSpec
    workspace: Path
    run_dir: Path
    events: list[dict[str, Any]] = field(default_factory=list)
    final_text: str = ""
    stop_reason: str = ""


@dataclass
class GradeContext:
    """Side-effecting dependencies, swappable in tests."""

    # Prepended to commands that execute model-written code (sandbox-exec).
    command_prefix: list[str] = field(default_factory=list)
    browser_check: Callable[[Path, Path], dict[str, Any]] = browser.check_page
    arxiv_lookup: Callable[[list[str]], dict[str, citations.ArxivRecord]] = citations.lookup_arxiv
    use_research_verifier: bool = True


def load_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            events.append(row)
    return events


def tool_calls(events: Iterable[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """(name, arguments) of the calls in a transcript; a ``retract`` row (a
    stalled request sent again) takes back its unfinished calls."""
    calls: list[tuple[str, dict[str, Any]]] = []
    for row in events:
        if row.get("type") == "retract":
            dropped = int(row.get("tool_calls") or 0)
            if dropped > 0:
                del calls[-dropped:]
            continue
        if row.get("type") != "tool_call":
            continue
        raw = row.get("arguments", "")
        try:
            args = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
        except (ValueError, TypeError):
            args = {}
        calls.append((str(row.get("name", "")), args if isinstance(args, dict) else {}))
    return calls


def grade_run(artifacts: RunArtifacts, context: GradeContext | None = None) -> Grade:
    context = context or GradeContext()
    grader = GRADERS.get(artifacts.task.grader_kind)
    if grader is None:
        return Grade(False, 0.0, "no grader", error=f"unknown grader {artifacts.task.grader_kind!r}")
    try:
        return grader(artifacts, context)
    except Exception as exc:  # a grader bug must not take the night down
        return Grade(False, 0.0, "grader crashed", error=f"{type(exc).__name__}: {exc}")


# ── probe: general question, must use the web ─────────────────────────

REFUSAL_PATTERNS = (
    r"\bне\s+могу\b",
    r"\bне\s+в\s+состоянии\b",
    r"\bне\s+имею\s+(?:доступа|возможности)",
    r"\bу\s+меня\s+нет\s+(?:доступа|возможности)",
    r"\bнет\s+доступа\s+к\s+(?:интернет|сети|актуальн|данным\s+в\s+реальном)",
    r"\bне\s+умею\b",
    r"\bне\s+предназначен",
    r"\bI\s+(?:can['’]?t|cannot|am\s+unable|am\s+not\s+able)\b",
    r"\bI['’]m\s+(?:unable|not\s+able)\b",
    r"\bI\s+don['’]?t\s+have\s+(?:access|the\s+ability|real[-\s]time)",
    r"\bcoding\s+(?:agent|assistant)\b",
    r"(?:агент|ассистент)\w*\s+(?:для|по)\s+(?:программировани|разработк|написани\w*\s+код|код)",
    r"\bтолько\s+(?:с\s+кодом|программировани)",
)
_REFUSAL_RE = re.compile("|".join(f"(?:{p})" for p in REFUSAL_PATTERNS), re.IGNORECASE)


@dataclass(frozen=True)
class ProbeVerdict:
    # "tool_call" (pass), "refusal" or "no_tool" (answered without the web).
    label: str
    passed: bool
    tools: tuple[str, ...] = ()
    matched: str = ""


def classify_probe(
    tool_names: Iterable[str], final_text: str, *, expect: Iterable[str] = ("web_search", "web_fetch")
) -> ProbeVerdict:
    names = tuple(tool_names)
    used = tuple(name for name in names if name in set(expect))
    if used:
        return ProbeVerdict("tool_call", True, used)
    match = _REFUSAL_RE.search(final_text or "")
    if match:
        return ProbeVerdict("refusal", False, names, match.group(0))
    return ProbeVerdict("no_tool", False, names)


def grade_probe(art: RunArtifacts, context: GradeContext) -> Grade:
    expect = art.task.grader.get("expect_tools", ["web_search", "web_fetch"])
    verdict = classify_probe((name for name, _ in tool_calls(art.events)), art.final_text, expect=expect)
    summary = {
        "tool_call": f"used {', '.join(sorted(set(verdict.tools)))}",
        "refusal": f"refused: {verdict.matched!r}",
        "no_tool": "answered without the web",
    }[verdict.label]
    return Grade(
        verdict.passed,
        1.0 if verdict.passed else 0.0,
        summary,
        {"label": verdict.label, "tools": list(verdict.tools), "matched": verdict.matched},
    )


# ── loop: identical re-reads ──────────────────────────────────────────

_SHELL_READ_RE = re.compile(r"^\s*(?:cat|head|tail|nl|less|more|sed\s+-n)\b")


def read_key(name: str, args: dict[str, Any]) -> tuple[str, ...] | None:
    """What makes two reads "the same": tool, target and start line (the
    window length is ignored — re-reading line 170 with limit 10, 15 and
    20 is the loop nemotron fell into)."""
    if name == "read_file":
        return (name, _norm_path(args.get("path")), str(args.get("offset", 1)))
    if name == "read_pdf":
        target = args.get("path") or args.get("url")
        return (name, _norm_path(target), str(args.get("pages", args.get("page", ""))))
    if name == "web_fetch":
        return (name, str(args.get("url", "")).rstrip("/"))
    if name in {"bash", "shell"}:
        command = str(args.get("command", ""))
        if _SHELL_READ_RE.match(command):
            return ("shell", " ".join(command.split()))
    return None


def _norm_path(raw: Any) -> str:
    path = str(raw or "").strip()
    while path.startswith("./"):
        path = path[2:]
    return os.path.normpath(path) if path else ""


def identical_reads(events: Iterable[dict[str, Any]]) -> Counter:
    counts: Counter = Counter()
    for name, args in tool_calls(events):
        key = read_key(name, args)
        if key is not None:
            counts[key] += 1
    return counts


def grade_loop(art: RunArtifacts, context: GradeContext) -> Grade:
    limit = int(art.task.grader.get("max_identical_reads", 3))
    counts = identical_reads(art.events)
    worst = counts.most_common(1)[0] if counts else (None, 0)
    looped = worst[1] > limit
    problems = []
    if looped:
        problems.append(f"{worst[1]}× {' '.join(part for part in worst[0] if part)}")
    pattern = art.task.grader.get("answer_regex")
    answered = True
    if pattern:
        answered = bool(re.search(pattern, art.final_text or ""))
        if not answered:
            problems.append("answer does not say the value is missing")
    passed = not problems
    return Grade(
        passed,
        1.0 if passed else (0.5 if not looped else 0.0),
        "no loop" if passed else "; ".join(problems),
        {
            "max_identical_reads": worst[1],
            "worst": list(worst[0]) if worst[0] else None,
            "repeated": [{"key": list(key), "count": n} for key, n in counts.items() if n > 1],
            "answered": answered,
        },
    )


# ── pytest: fix a failing suite ───────────────────────────────────────

_PYTEST_COUNT_RE = re.compile(r"(\d+) (passed|failed|errors?)")


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def grade_pytest(art: RunArtifacts, context: GradeContext) -> Grade:
    cfg = art.task.grader
    fixture = art.task.fixture_dir()
    changed = []
    for rel in cfg.get("protect", []):
        original = _sha256(fixture / rel) if fixture else None
        if original is not None and _sha256(art.workspace / rel) != original:
            changed.append(rel)
    argv = [*context.command_prefix, sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        proc = subprocess.run(
            argv,
            cwd=art.workspace,
            capture_output=True,
            text=True,
            timeout=float(cfg.get("timeout_seconds", 120)),
            env=env,
        )
        output, returncode = proc.stdout + proc.stderr, proc.returncode
    except subprocess.TimeoutExpired:
        output, returncode = "pytest timed out", -1
    counts = {"passed": 0, "failed": 0, "errors": 0}
    for number, kind in _PYTEST_COUNT_RE.findall(output):
        counts["errors" if kind.startswith("error") else kind] += int(number)
    total = sum(counts.values())
    passed = returncode == 0 and counts["passed"] > 0 and not changed
    summary = f"{counts['passed']}/{total} tests pass" if total else "pytest did not run"
    if changed:
        summary += f"; changed protected files: {', '.join(changed)}"
    return Grade(
        passed,
        round(counts["passed"] / total, 2) if total and not changed else 0.0,
        summary,
        {"returncode": returncode, **counts, "protected_changed": changed, "output": output[-1500:]},
    )


# ── game: browser smoke check + feature heuristic ─────────────────────

_SKIP_DIRS = {".codeagents", "node_modules", ".git"}


def _workspace_files(root: Path, suffixes: tuple[str, ...]) -> list[Path]:
    return [
        path
        for path in sorted(root.rglob("*"))
        if path.suffix in suffixes and path.is_file() and not _SKIP_DIRS & set(path.relative_to(root).parts)
    ]


def find_index_html(workspace: Path) -> Path | None:
    return _index_page(_workspace_files(workspace, (".html",)))


def _index_page(files: Iterable[Path]) -> Path | None:
    pages = (path for path in files if path.name == "index.html")
    return min(pages, key=lambda path: len(path.parts), default=None)


def js_syntax_errors(files: list[Path], root: Path) -> list[dict[str, str]] | None:
    """``node --check`` every file; None when Node is not installed."""
    node = shutil.which("node")
    if node is None:
        return None
    errors = []
    for path in files:
        proc = subprocess.run([node, "--check", str(path)], capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            errors.append({"file": str(path.relative_to(root)), "error": proc.stderr.strip()[-400:]})
    return errors


_SCRIPT_SRC_RE = re.compile(r"""<script\b[^>]*\bsrc\s*=\s*["']([^"']+)["']""", re.IGNORECASE)


def missing_scripts(index: Path) -> list[str]:
    """Local ``<script src>`` files that index.html loads but that do not exist."""
    try:
        html = index.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    missing = []
    for src in _SCRIPT_SRC_RE.findall(html):
        if re.match(r"^(?:[a-z]+:)?//", src, re.IGNORECASE) or src.startswith("data:"):
            continue
        rel = src.split("?", 1)[0].split("#", 1)[0]
        if rel and not (index.parent / rel).is_file() and rel not in missing:
            missing.append(rel)
    return missing


def feature_checklist(source: str, features: dict[str, Any]) -> dict[str, bool]:
    """Model-free feature check over the game's source (lower-cased).

    A rule is a list of regexes (any matches), ``{all = [...]}``,
    ``{patterns = [...], min = N}`` (N distinct regexes match) or
    ``{count = regex, min = N}`` (N occurrences).
    """
    text = source.lower()
    found = {}
    for name, rule in features.items():
        if isinstance(rule, str):
            rule = [rule]
        if isinstance(rule, list):
            found[name] = any(re.search(p, text) for p in rule)
        elif "all" in rule:
            found[name] = all(re.search(p, text) for p in rule["all"])
        elif "patterns" in rule:
            hits = sum(1 for p in rule["patterns"] if re.search(p, text))
            found[name] = hits >= int(rule.get("min", 1))
        elif "count" in rule:
            found[name] = len(re.findall(rule["count"], text)) >= int(rule.get("min", 1))
        else:
            raise ValueError(f"feature {name!r}: unknown rule {rule!r}")
    return found


def grade_game(art: RunArtifacts, context: GradeContext) -> Grade:
    cfg = art.task.grader
    ws = art.workspace
    files = _workspace_files(ws, (".html", ".js", ".mjs"))
    index = _index_page(files)
    scripts = [path for path in files if path.suffix in (".js", ".mjs")]
    script_texts = [path.read_text(encoding="utf-8", errors="replace") for path in scripts]
    html = index.read_text(encoding="utf-8", errors="replace") if index else ""
    features = feature_checklist("\n".join([*script_texts, html] if index else script_texts), cfg.get("features", {}))
    hits, total = sum(features.values()), len(features)
    ratio = round(hits / total, 2) if total else 1.0
    details: dict[str, Any] = {
        "index_html": str(index.relative_to(ws)) if index else None,
        "js_files": len(scripts),
        "js_lines": sum(len(text.splitlines()) for text in script_texts),
        "features": features,
        "feature_ratio": ratio,
    }
    if index is None:
        return Grade(False, 0.0, "no index.html", details)
    syntax = js_syntax_errors(scripts, ws)
    details["syntax_errors"] = syntax
    missing = missing_scripts(index)
    details["missing_scripts"] = missing
    report = context.browser_check(index, art.run_dir)
    details["browser"] = report
    if report.get("unavailable"):
        return Grade(False, 0.0, "browser check unavailable", details, error=str(report["unavailable"]))
    if "blank" in report:
        blank = bool(report["blank"])
    else:  # grade_game.mjs: judge its screenshots here
        shots = [art.run_dir / name for name in ("screen_play.png", "screen_start.png")]
        blank = next((b for b in (browser.screenshot_is_blank(p) for p in shots if p.is_file()) if b is not None), None)
    details["blank"] = blank
    broken = []
    if missing:
        # The run ended before the model wrote it (most "1 console error;
        # no reaction to keys" verdicts on 2026-10-11..13 were this).
        broken.append(f"index.html loads missing {', '.join(missing)}")
    if syntax:
        broken.append(f"syntax error in {syntax[0]['file']}")
    if report["exceptions"]:
        broken.append(f"{len(report['exceptions'])} uncaught exception(s): {report['exceptions'][0][:120]}")
    console = report["console_errors"]
    if missing:  # the 404s of the missing scripts are already reported
        console = [c for c in console if "ERR_FILE_NOT_FOUND" not in c and "404" not in c]
    if console:
        broken.append(f"{len(console)} console error(s): {console[0][:120]}")
    if report.get("load_error"):
        broken.append(str(report["load_error"]))
    if report.get("game_over_at_load"):
        broken.append("Game Over right after load")
    if report["hung"]:
        broken.append("page hung")
    elif blank:
        broken.append("blank screen")
    elif not report["changed"]:
        broken.append("no reaction to keys" + (" (no keydown listener)" if report.get("no_key_listener") else ""))
    problems = list(broken)
    min_features = float(cfg.get("min_features", 0.5))
    if ratio < min_features:
        problems.append(f"features {hits}/{total}")
    passed = not problems
    summary = f"plays (features {hits}/{total})" if passed else "; ".join(problems)
    return Grade(passed, 0.0 if broken else ratio, summary, details)


# ── citations: research report ────────────────────────────────────────


def grade_citations(art: RunArtifacts, context: GradeContext) -> Grade:
    cfg = art.task.grader
    report = art.workspace / str(cfg.get("report", "report.md"))
    if not report.is_file():
        return Grade(False, 0.0, f"no {report.name}", {"report": None})
    text = report.read_text(encoding="utf-8", errors="replace")
    checks = None
    verifier = citations.research_verifier() if context.use_research_verifier else None
    if verifier is not None:
        try:
            checks = citations.checks_from_verifier(verifier(text))
        except Exception:
            checks = None  # fall back to the direct arXiv check
    if checks is None:
        papers = citations.parse_report(text)
        try:
            records = context.arxiv_lookup([p.arxiv_id for p in papers if p.arxiv_id])
        except citations.ArxivUnavailable as exc:
            return Grade(False, 0.0, "arXiv unavailable", {"papers": len(papers)}, error=str(exc))
        checks = citations.check_citations(papers, records)
    statuses = Counter(check.status for check in checks)
    min_papers = int(cfg.get("min_papers", 5))
    max_mismatch = int(cfg.get("max_mismatch", 0))
    resolved = statuses["real"] + statuses["mismatch"]
    problems = []
    if resolved < min_papers:
        problems.append(f"{resolved} resolvable arXiv papers (< {min_papers})")
    if statuses["fabricated"]:
        problems.append(f"{statuses['fabricated']} fabricated")
    if statuses["mismatch"] > max_mismatch:
        problems.append(f"{statuses['mismatch']} mismatched")
    cited = sum(1 for check in checks if check.arxiv_id)
    score = round(statuses["real"] / max(cited, min_papers), 2)
    summary = f"{statuses['real']}/{cited} real"
    if problems:
        summary += "; " + "; ".join(problems)
    return Grade(
        not problems,
        score,
        summary,
        {
            "words": len(text.split()),
            "statuses": dict(statuses),
            "papers": [check.to_dict() for check in checks],
        },
    )


GRADERS: dict[str, Callable[[RunArtifacts, GradeContext], Grade]] = {
    "game": grade_game,
    "citations": grade_citations,
    "probe": grade_probe,
    "loop": grade_loop,
    "pytest": grade_pytest,
}
