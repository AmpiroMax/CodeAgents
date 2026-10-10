"""Nightly results: JSONL rows, the diff against the previous night, a
Markdown and a standalone HTML summary, and the macOS notification."""

from __future__ import annotations

import html
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from codeagents.bench.environment import pin_changes

RESULTS_FILE = "results.jsonl"
ENVIRONMENT_FILE = "environment.json"
# A graded score falling by at least this much is a regression too.
SCORE_DROP = 0.25
_GRADED = ("passed", "failed")


@dataclass
class ResultRow:
    night: str
    task: str
    model: str
    mode: str = "agent"
    family: str = ""
    # passed | failed | error (harness or grader problem) | skipped
    status: str = "failed"
    score: float = 0.0
    summary: str = ""
    error: str = ""
    chosen_attempt: int | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)
    wall_seconds: float = 0.0
    tokens_per_sec: float | None = None
    thermal_wait_seconds: float = 0.0

    @property
    def key(self) -> tuple[str, str]:
        return (self.task, self.model)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResultRow":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def write_results(path: Path, rows: Iterable[ResultRow]) -> None:
    path.write_text(
        "".join(json.dumps(row.to_dict(), ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def load_results(path: Path) -> list[ResultRow]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(ResultRow.from_dict(json.loads(line)))
    return rows


def find_previous_night(runs_root: Path, current: Path) -> Path | None:
    """The latest earlier ``*-nightly*`` directory that has results."""
    candidates = sorted(
        path
        for path in runs_root.glob("*-nightly*")
        if path.is_dir() and path.name < current.name and (path / RESULTS_FILE).is_file()
    )
    return candidates[-1] if candidates else None


@dataclass
class NightDiff:
    previous: str | None = None
    regressions: list[dict[str, Any]] = field(default_factory=list)
    improvements: list[dict[str, Any]] = field(default_factory=list)
    pin_changes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def diff_nights(
    previous: list[ResultRow],
    current: list[ResultRow],
    *,
    previous_name: str | None = None,
    previous_env: dict[str, Any] | None = None,
    current_env: dict[str, Any] | None = None,
) -> NightDiff:
    """Pass → fail (or a big score drop) per (task, model); rows that were
    not graded on either night (errors, skips) are left out."""
    diff = NightDiff(previous=previous_name)
    before = {row.key: row for row in previous}
    for row in current:
        old = before.get(row.key)
        if old is None or old.status not in _GRADED or row.status not in _GRADED:
            continue
        entry = {
            "task": row.task,
            "model": row.model,
            "before": old.status,
            "after": row.status,
            "score_before": old.score,
            "score_after": row.score,
            "summary": row.summary,
        }
        if old.status == "passed" and row.status == "failed":
            diff.regressions.append(entry)
        elif old.status == "failed" and row.status == "passed":
            diff.improvements.append(entry)
        elif old.score - row.score >= SCORE_DROP:
            diff.regressions.append(entry)
        elif row.score - old.score >= SCORE_DROP:
            diff.improvements.append(entry)
    if previous_env and current_env:
        diff.pin_changes = pin_changes(previous_env, current_env)
    return diff


# ── Rendering ─────────────────────────────────────────────────────────

_STATUS_MARK = {"passed": "PASS", "failed": "FAIL", "error": "ERROR", "skipped": "skip"}


def _minutes(seconds: float) -> str:
    return f"{seconds / 60:.1f}"


def _duration(seconds: float) -> str:
    hours, rest = divmod(int(seconds), 3600)
    return f"{hours}h {rest // 60:02d}m" if hours else f"{rest // 60}m {rest % 60:02d}s"


def _counts(rows: list[ResultRow]) -> dict[str, int]:
    counts = {status: 0 for status in _STATUS_MARK}
    for row in rows:
        counts[row.status] = counts.get(row.status, 0) + 1
    return counts


def _ordered(rows: list[ResultRow]) -> tuple[list[str], list[str]]:
    tasks: list[str] = []
    models: list[str] = []
    for row in rows:
        if row.task not in tasks:
            tasks.append(row.task)
        if row.model not in models:
            models.append(row.model)
    return tasks, models


def _cell(row: ResultRow | None) -> str:
    if row is None:
        return ""
    if row.status in _GRADED:
        return f"{_STATUS_MARK[row.status]} {row.score:.2f}"
    return _STATUS_MARK.get(row.status, row.status)


def _diff_line(entry: dict[str, Any]) -> str:
    return (
        f"{entry['task']} × {entry['model']}: {entry['before']} {entry['score_before']:.2f} → "
        f"{entry['after']} {entry['score_after']:.2f} ({entry['summary']})"
    )


def _title(meta: dict[str, Any]) -> str:
    # "2026-10-11-nightly" → "Nightly 2026-10-11"; reruns keep their suffix.
    return "Nightly " + str(meta.get("night", "")).replace("-nightly", "", 1)


def _headline(meta: dict[str, Any], rows: list[ResultRow], diff: NightDiff) -> list[str]:
    env = meta.get("environment") or {}
    git = env.get("git") or {}
    ollama = env.get("ollama") or {}
    counts = _counts(rows)
    lines = [
        f"Commit {str(git.get('commit', ''))[:10] or '?'} ({git.get('branch', '?')}"
        f"{', dirty' if git.get('dirty') else ''}) · Ollama {ollama.get('version') or '?'} · "
        f"{_duration(meta.get('wall_seconds', 0))} of {meta.get('budget_hours', 0):g} h budget · "
        f"attempts {meta.get('attempts', 1)}",
        f"{counts['passed']} passed, {counts['failed']} failed, {counts['error']} not graded, "
        f"{counts['skipped']} skipped · "
        + (
            f"{len(diff.regressions)} regression(s), {len(diff.improvements)} improvement(s) vs {diff.previous}"
            if diff.previous
            else "no previous night to compare with"
        ),
    ]
    if meta.get("aborted"):
        lines.append(f"Stopped early: {meta['aborted']}")
    return lines


def render_markdown(rows: list[ResultRow], diff: NightDiff, meta: dict[str, Any]) -> str:
    tasks, models = _ordered(rows)
    by_key = {row.key: row for row in rows}
    out = [f"# {_title(meta)}", ""]
    out += [f"{line}  " for line in _headline(meta, rows, diff)] + [""]
    if diff.regressions:
        out += ["## Regressions", ""] + [f"- {_diff_line(e)}" for e in diff.regressions] + [""]
    if diff.improvements:
        out += ["## Improvements", ""] + [f"- {_diff_line(e)}" for e in diff.improvements] + [""]
    if diff.pin_changes:
        out += ["## Environment changes", ""] + [f"- {change}" for change in diff.pin_changes] + [""]
    out += ["## Results", "", "| task | " + " | ".join(models) + " |", "|---" * (len(models) + 1) + "|"]
    for task in tasks:
        out.append(f"| {task} | " + " | ".join(_cell(by_key.get((task, m))) for m in models) + " |")
    out += [
        "",
        "## Details",
        "",
        "| task | model | status | score | summary | attempts | min | tok/s | thermal wait |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        summary = (row.summary or row.error).replace("|", "\\|").replace("\n", " ")
        out.append(
            f"| {row.task} | {row.model} | {row.status} | {row.score:.2f} | {summary} | "
            f"{len(row.attempts)} | {_minutes(row.wall_seconds)} | {row.tokens_per_sec or '–'} | "
            f"{_minutes(row.thermal_wait_seconds)} |"
        )
    out += ["", *_environment_markdown(meta)]
    return "\n".join(out).rstrip() + "\n"


def _environment_markdown(meta: dict[str, Any]) -> list[str]:
    ollama = (meta.get("environment") or {}).get("ollama") or {}
    lines = ["## Environment", "", "| model | digest | size | quantization |", "|---|---|---|---|"]
    for model, info in (ollama.get("models") or {}).items():
        size = f"{info['size'] / 1e9:.1f} GB" if info.get("size") else ""
        lines.append(f"| {model} | {str(info.get('digest', ''))[:12]} | {size} | {info.get('quantization') or ''} |")
    if ollama.get("missing"):
        lines += ["", f"Not installed: {', '.join(ollama['missing'])}"]
    return lines


_CSS = """
:root { color-scheme: light dark; --bg:#fff; --fg:#1d1d1f; --muted:#6e6e73; --line:#d2d2d7;
  --pass:#1a7f37; --fail:#cf222e; --warn:#9a6700; --skip:#6e6e73; --head:#f5f5f7; }
@media (prefers-color-scheme: dark) { :root { --bg:#161618; --fg:#f5f5f7; --muted:#a1a1a6;
  --line:#3a3a3c; --pass:#3fb950; --fail:#f85149; --warn:#d29922; --skip:#8b949e; --head:#232326; } }
body { background:var(--bg); color:var(--fg); margin:0 auto; max-width:1200px; padding:24px 16px;
  font:14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:17px; margin:28px 0 8px; }
.meta { color:var(--muted); margin:2px 0; }
.wrap { overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }
th, td { border-bottom:1px solid var(--line); padding:6px 8px; text-align:left; vertical-align:top; }
th { background:var(--head); font-weight:600; }
.passed { color:var(--pass); } .failed { color:var(--fail); } .error { color:var(--warn); }
.skipped { color:var(--skip); } .badge { font-weight:600; white-space:nowrap; }
ul { padding-left:20px; } code { font-size:12px; }
"""


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _html_cell(row: ResultRow | None) -> str:
    if row is None:
        return "<td></td>"
    score = f" {row.score:.2f}" if row.status in _GRADED else ""
    return (
        f'<td class="{_esc(row.status)}" title="{_esc(row.summary or row.error)}">'
        f'<span class="badge">{_esc(row.status)}{score}</span></td>'
    )


def render_html(rows: list[ResultRow], diff: NightDiff, meta: dict[str, Any]) -> str:
    tasks, models = _ordered(rows)
    by_key = {row.key: row for row in rows}
    title = _title(meta)
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{_esc(title)}</title><style>{_CSS}</style></head><body>",
        f"<h1>{_esc(title)}</h1>",
    ]
    parts += [f'<p class="meta">{_esc(line)}</p>' for line in _headline(meta, rows, diff)]
    for heading, entries, css in (
        ("Regressions", diff.regressions, "failed"),
        ("Improvements", diff.improvements, "passed"),
    ):
        if entries:
            parts.append(f"<h2>{heading}</h2><ul>")
            parts += [f'<li class="{css}">{_esc(_diff_line(e))}</li>' for e in entries]
            parts.append("</ul>")
    if diff.pin_changes:
        parts.append("<h2>Environment changes</h2><ul>")
        parts += [f"<li>{_esc(change)}</li>" for change in diff.pin_changes]
        parts.append("</ul>")
    parts.append('<h2>Results</h2><div class="wrap"><table><tr><th>task</th>')
    parts += [f"<th>{_esc(model)}</th>" for model in models]
    parts.append("</tr>")
    for task in tasks:
        parts.append(f"<tr><td>{_esc(task)}</td>")
        parts += [_html_cell(by_key.get((task, model))) for model in models]
        parts.append("</tr>")
    parts.append("</table></div>")
    parts.append(
        '<h2>Details</h2><div class="wrap"><table><tr><th>task</th><th>model</th><th>status</th>'
        "<th>score</th><th>summary</th><th>attempts</th><th>min</th><th>tok/s</th>"
        "<th>thermal wait, min</th></tr>"
    )
    for row in rows:
        attempts = ", ".join(
            f"#{a.get('attempt')}: {a.get('status', '')}" for a in row.attempts
        )
        parts.append(
            f"<tr><td>{_esc(row.task)}</td><td>{_esc(row.model)}</td>"
            f'<td class="{_esc(row.status)}">{_esc(row.status)}</td><td>{row.score:.2f}</td>'
            f"<td>{_esc(row.summary or row.error)}</td><td>{_esc(attempts)}</td>"
            f"<td>{_minutes(row.wall_seconds)}</td><td>{_esc(row.tokens_per_sec or '–')}</td>"
            f"<td>{_minutes(row.thermal_wait_seconds)}</td></tr>"
        )
    parts.append("</table></div>")
    ollama = (meta.get("environment") or {}).get("ollama") or {}
    parts.append(
        '<h2>Environment</h2><div class="wrap"><table><tr><th>model</th><th>digest</th>'
        "<th>size</th><th>quantization</th></tr>"
    )
    for model, info in (ollama.get("models") or {}).items():
        size = f"{info['size'] / 1e9:.1f} GB" if info.get("size") else ""
        parts.append(
            f"<tr><td>{_esc(model)}</td><td><code>{_esc(str(info.get('digest', ''))[:12])}</code></td>"
            f"<td>{_esc(size)}</td><td>{_esc(info.get('quantization') or '')}</td></tr>"
        )
    parts.append("</table></div>")
    if ollama.get("missing"):
        parts.append(f'<p class="meta">Not installed: {_esc(", ".join(ollama["missing"]))}</p>')
    parts.append("</body></html>")
    return "\n".join(parts) + "\n"


# ── Notification ──────────────────────────────────────────────────────


def _applescript_string(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def notify(
    title: str, message: str, *, run: Callable[..., Any] = subprocess.run, platform: str = sys.platform
) -> bool:
    """Post a macOS notification; False when that is not possible here."""
    if platform != "darwin" or (run is subprocess.run and shutil.which("osascript") is None):
        return False
    script = f"display notification {_applescript_string(message[:240])} with title {_applescript_string(title)}"
    try:
        run(["osascript", "-e", script], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return False
    return True
