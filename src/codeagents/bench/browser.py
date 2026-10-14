"""Browser smoke check for the game tasks.

:func:`check_page` loads a page headless, presses Enter/Space/arrows and
reports ``{exceptions, console_errors, hung, changed, screenshots}`` (the
contract of ``scripts/grade_game.mjs``). It runs the models' own
``browser_check`` (:func:`codeagents.tools.browser.check_page`: clicks the
canvas, measures idle vs. input change, sees key listeners, a blank canvas
and "Game Over" at load) and falls back to the Node script only when that
cannot start. Until 2026-10-14 the grader looked up ``browser_check(workspace,
args)`` by mistake, called it as ``(index, out_dir)``, failed and silently
used the script for every grade. Must run outside ``sandbox-exec``: Chrome
brings its own sandbox.

``{"unavailable": "..."}`` means the check could not run at all (no Node, no
Chrome), which is the grader's problem, not the model's.
"""

from __future__ import annotations

import importlib
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from codeagents.core.config import PROJECT_ROOT

GRADE_GAME_SCRIPT = PROJECT_ROOT / "scripts" / "grade_game.mjs"
# grade_game.mjs gives up on a hung page after 45 s; leave room for start-up.
CHECK_TIMEOUT_SECONDS = 150
# Share of one colour above which a screenshot counts as blank.
BLANK_THRESHOLD = 0.995
_INFRA_ERRORS = ("chrome-headless-shell not found", "devtools did not come up", "ENOENT")


def check_page(index_html: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tool = _browser_tool()
    if tool is not None:
        try:
            raw = tool.check_page(
                index_html,
                screenshot_dir=out_dir,
                screenshot_prefix="screen",
                display_root=index_html.parent,
            )
        except Exception:
            pass  # no Chrome/Node for the tool, or a tool bug: try the script
        else:
            return from_browser_check(raw, root=index_html.parent, formatter=getattr(tool, "_format_error", None))
    return run_grade_game(index_html, out_dir)


def _browser_tool() -> Any | None:
    """``codeagents.tools.browser`` (the models' ``browser_check``), if importable."""
    try:
        module = importlib.import_module("codeagents.tools.browser")
    except Exception:
        return None
    return module if callable(getattr(module, "check_page", None)) else None


def from_browser_check(
    raw: dict[str, Any], *, root: Path | None = None, formatter: Callable[..., str] | None = None
) -> dict[str, Any]:
    """Map :func:`codeagents.tools.browser.check_page` output onto the
    grader's report (plus ``blank``, ``no_key_listener``, ``problems``,
    ``warnings``)."""

    def text(entry: Any) -> str:
        if isinstance(entry, dict):
            if formatter is not None:
                try:
                    return formatter(entry, root)
                except Exception:
                    pass
            return str(entry.get("text") or entry)
        return str(entry)

    problems = [str(p) for p in raw.get("problems") or []]
    warnings = [str(w) for w in raw.get("warnings") or []]
    report: dict[str, Any] = {
        "exceptions": [text(e) for e in raw.get("exceptions") or []],
        "console_errors": [text(e) for e in raw.get("console_errors") or []],
        "hung": bool(raw.get("hung")),
        "changed": bool(raw.get("changed_after_keys")),
        "animates": raw.get("animates"),
        "blank": any("is blank" in p for p in problems),
        "no_key_listener": any("no keyboard listener" in w for w in warnings),
        "game_over_at_load": any("'Game Over' right after load" in p for p in problems),
        "load_error": next((p for p in problems if p.startswith(("page did not load", "the page never"))), ""),
        "problems": problems,
        "warnings": warnings,
        "screenshots": [Path(str(shot)).name for shot in raw.get("screenshots") or []],
        "engine": "browser_check",
    }
    return report


def run_grade_game(
    index_html: Path,
    out_dir: Path,
    *,
    script: Path = GRADE_GAME_SCRIPT,
    timeout: float = CHECK_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    node = shutil.which("node")
    if node is None:
        return {"unavailable": "node not found"}
    if not script.exists():
        return {"unavailable": f"{script.name} not found"}
    try:
        proc = subprocess.run(
            [node, str(script), str(index_html), str(out_dir)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return normalize_report({"hung": True, "error": f"grade_game.mjs timed out after {timeout:.0f} s"})
    lines = proc.stdout.strip().splitlines()
    try:
        report = json.loads(lines[-1])
    except (IndexError, ValueError):
        detail = (proc.stderr or proc.stdout).strip()[-500:]
        return {"unavailable": f"grade_game.mjs failed: {detail}"}
    return normalize_report(report)


def normalize_report(raw: Any) -> dict[str, Any]:
    """Coerce a browser-check result into the grade_game.mjs shape."""
    data = dict(raw) if isinstance(raw, dict) else dict(vars(raw))
    error = str(data.get("error") or "")
    if error and any(marker in error for marker in _INFRA_ERRORS):
        return {"unavailable": error}
    return {
        "exceptions": [str(item) for item in data.get("exceptions") or []],
        "console_errors": [str(item) for item in data.get("console_errors") or []],
        "hung": bool(data.get("hung")),
        "changed": bool(data.get("changed")),
        "screenshots": [str(item) for item in data.get("screenshots") or []],
        **({"error": error} if error else {}),
    }


def screenshot_is_blank(png: Path, *, threshold: float = BLANK_THRESHOLD) -> bool | None:
    """True when one colour covers ``threshold`` of the image (a blank page or
    an empty canvas); None when the image cannot be decoded here."""
    if not png.is_file():
        return None
    share = dominant_colour_share(png)
    return None if share is None else share >= threshold


def dominant_colour_share(png: Path, *, stride: int = 7) -> float | None:
    try:
        import pymupdf  # optional (pymupdf4llm pulls it in)
    except ImportError:
        try:
            import fitz as pymupdf  # PyMuPDF < 1.24
        except ImportError:
            return None
    try:
        pixmap = pymupdf.Pixmap(str(png))
    except Exception:
        return None
    channels = pixmap.n
    samples = pixmap.samples
    step = channels * stride
    colours = Counter(samples[i : i + 3] for i in range(0, len(samples) - channels + 1, step))
    total = sum(colours.values())
    if not total:
        return None
    return colours.most_common(1)[0][1] / total
