"""Browser smoke check for the game tasks.

:func:`check_page` loads a page headless, presses Enter/Space/arrows and
reports ``{exceptions, console_errors, hung, changed, screenshots}`` (the
contract of ``scripts/grade_game.mjs``). It prefers the in-process browser
tool (``codeagents.tools.browser``) when that exists and falls back to the
Node script. Must run outside ``sandbox-exec``: Chrome brings its own sandbox.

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
    api = _browser_tool()
    if api is not None:
        try:
            return normalize_report(api(index_html, out_dir))
        except Exception:
            pass  # fall back to the script
    return run_grade_game(index_html, out_dir)


def _browser_tool() -> Callable[[Path, Path], Any] | None:
    """The Python browser check from ``codeagents.tools.browser``, if installed."""
    try:
        module = importlib.import_module("codeagents.tools.browser")
    except Exception:
        return None
    for name in ("browser_check", "check_page"):
        fn = getattr(module, name, None)
        if callable(fn):
            return fn
    return None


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
