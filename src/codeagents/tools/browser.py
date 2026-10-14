"""``browser_check``: load a web page or browser game in headless Chrome.

Agents used to "verify" games with ``node --check`` only; in the overnight
benchmark 3 of 7 games crashed at load or on the first key and were all
reported as done. This tool loads the page for real (a workspace HTML file
or an ``http://localhost`` URL, e.g. a dev server started with ``bash``
``background: true``), lets it run, clicks it, presses keys and reports
what went wrong in a compact form.

The DevTools work happens in ``browser_check.mjs`` (Node, no npm deps);
this module finds Node and a Chrome binary, runs the script and turns its
output into a verdict. It also serves as the Python API for graders::

    from codeagents.tools.browser import check_page
    result = check_page("bench/tetris/index.html", screenshot_dir="out/")
    result["ok"], result["problems"], result["warnings"]

Chrome lookup order: ``$CODEAGENTS_CHROME``; Playwright's
``chrome-headless-shell`` (``$PLAYWRIGHT_BROWSERS_PATH``,
``~/Library/Caches/ms-playwright``, ``~/.cache/ms-playwright``); Google
Chrome / Chromium apps; ``google-chrome``/``chromium`` on ``PATH``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from codeagents.core.permissions import Permission
from codeagents.core.workspace import Workspace
from codeagents.tools._registry import ParamSpec, ToolRegistry, ToolSpec

CHECK_SCRIPT = Path(__file__).with_name("browser_check.mjs")
SCREENS_DIR = Path(".codeagents") / "screens"
DEFAULT_KEYS = "Enter Space ArrowRight ArrowDown ArrowLeft ArrowUp ArrowRight ArrowDown"
DEFAULT_WAIT_MS = 1500
DEFAULT_TIMEOUT_S = 45.0
# Seconds to wait for a localhost server to accept connections.
PORT_WAIT_S = 10.0
MAX_KEYS = 40
MAX_SCREENSHOTS = 40

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
# A page whose very first frame already says the game is lost (gpt-oss
# Pac-Man: ghosts win 0.13 s after load).
_GAME_OVER_RE = re.compile(
    r"game\s*over|you\s+(lose|lost|died)|игра\s+окончена|вы\s+проиграли", re.IGNORECASE
)
# Errors that mean "this page needs an HTTP server", not "this code is wrong".
_NEEDS_SERVER_RE = re.compile(
    r"CORS|cross origin|Cross-Origin|origin 'null'|file:// |Not allowed to load local resource",
    re.IGNORECASE,
)
# Pixel thresholds: share of the most common colour for "blank", share of
# changed pixels for "changed".
_BLANK_CANVAS = 0.998
_BLANK_PAGE = 0.999
_CHANGED = 0.0003


class BrowserUnavailable(RuntimeError):
    """Raised when Node or a Chrome binary cannot be found."""


# ── discovery ───────────────────────────────────────────────────────────


def _version_key(path: Path) -> int:
    match = re.search(r"-(\d+)$", path.name)
    return int(match.group(1)) if match else 0


def _executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _playwright_dirs() -> list[Path]:
    dirs = []
    env = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if env and env != "0":
        dirs.append(Path(env).expanduser())
    home = Path.home()
    dirs += [home / "Library" / "Caches" / "ms-playwright", home / ".cache" / "ms-playwright"]
    return [d for d in dirs if d.is_dir()]


def find_chrome() -> tuple[str, str] | None:
    """Return ``(binary, headless flag)`` or ``None`` if no Chrome is found."""
    env = os.environ.get("CODEAGENTS_CHROME", "").strip()
    candidates: list[Path] = [Path(env).expanduser()] if env else []
    for base in _playwright_dirs():
        for root in sorted(base.glob("chromium_headless_shell-*"), key=_version_key, reverse=True):
            candidates += sorted(root.glob("*/chrome-headless-shell"))
    for apps in (Path("/Applications"), Path.home() / "Applications"):
        candidates += [
            apps / "Google Chrome.app/Contents/MacOS/Google Chrome",
            apps / "Chromium.app/Contents/MacOS/Chromium",
            apps / "Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
        ]
    for base in _playwright_dirs():
        for root in sorted(base.glob("chromium-*"), key=_version_key, reverse=True):
            candidates += sorted(root.glob("chrome-*/*.app/Contents/MacOS/*"))
            candidates += sorted(root.glob("chrome-linux*/chrome"))
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for path in candidates:
        if _executable(path):
            # The headless shell is headless-only; full Chrome needs the flag.
            flag = "--headless" if "headless-shell" in path.name else "--headless=new"
            return str(path), flag
    return None


def find_node() -> str | None:
    """Node binary; apps started from Finder get a minimal PATH, so also
    look in the usual install places."""
    env = os.environ.get("CODEAGENTS_NODE", "").strip()
    candidates = [env] if env else []
    found = shutil.which("node")
    if found:
        candidates.append(found)
    candidates += ["/opt/homebrew/bin/node", "/usr/local/bin/node", str(Path.home() / ".volta/bin/node")]
    nvm = sorted((Path.home() / ".nvm/versions/node").glob("*/bin/node"), reverse=True)
    candidates += [str(p) for p in nvm]
    for candidate in candidates:
        if candidate and _executable(Path(candidate).expanduser()):
            return str(Path(candidate).expanduser())
    return None


def browser_available() -> bool:
    return find_chrome() is not None and find_node() is not None


# ── keys ────────────────────────────────────────────────────────────────

_NAMED_KEYS: dict[str, tuple[str, str, int, str | None]] = {
    # alias -> (key, code, keyCode, text)
    "enter": ("Enter", "Enter", 13, "\r"),
    "return": ("Enter", "Enter", 13, "\r"),
    "space": (" ", "Space", 32, " "),
    "spacebar": (" ", "Space", 32, " "),
    " ": (" ", "Space", 32, " "),
    "arrowleft": ("ArrowLeft", "ArrowLeft", 37, None),
    "left": ("ArrowLeft", "ArrowLeft", 37, None),
    "arrowup": ("ArrowUp", "ArrowUp", 38, None),
    "up": ("ArrowUp", "ArrowUp", 38, None),
    "arrowright": ("ArrowRight", "ArrowRight", 39, None),
    "right": ("ArrowRight", "ArrowRight", 39, None),
    "arrowdown": ("ArrowDown", "ArrowDown", 40, None),
    "down": ("ArrowDown", "ArrowDown", 40, None),
    "escape": ("Escape", "Escape", 27, None),
    "esc": ("Escape", "Escape", 27, None),
    "tab": ("Tab", "Tab", 9, None),
    "backspace": ("Backspace", "Backspace", 8, None),
}


def parse_keys(keys: Any) -> list[dict[str, Any]]:
    """Turn ``"Enter Space ArrowLeft p wait:500"`` (or a list) into key events.

    Names: Enter, Space, Arrow{Left,Right,Up,Down} (or Left/Right/Up/Down),
    Escape, Tab, Backspace, single characters (``p``, ``r``, ``1``) and
    ``wait:<ms>`` pauses.
    """
    if keys is None:
        keys = DEFAULT_KEYS
    if isinstance(keys, str):
        tokens = [t for t in re.split(r"[\s,]+", keys.strip()) if t]
    elif isinstance(keys, list):
        tokens = [str(t) if str(t) != "" else " " for t in keys]
    else:
        raise ValueError("keys must be a string like 'Enter Space ArrowLeft' or a list of key names")
    events: list[dict[str, Any]] = []
    for token in tokens[:MAX_KEYS]:
        wait = re.fullmatch(r"wait:?(\d+)(ms)?", token, re.IGNORECASE)
        if wait:
            events.append({"wait": min(int(wait.group(1)), 10_000)})
            continue
        named = _NAMED_KEYS.get(token.lower()) if token != " " else _NAMED_KEYS[" "]
        if named:
            key, code, key_code, text = named
            events.append({"key": key, "code": code, "keyCode": key_code, "text": text})
            continue
        if len(token) == 1 and token.isprintable():
            upper = token.upper()
            if upper.isalpha() and upper.isascii():
                code = f"Key{upper}"
            elif token.isdigit():
                code = f"Digit{token}"
            else:
                code = ""
            events.append({"key": token, "code": code, "keyCode": ord(upper), "text": token})
            continue
        raise ValueError(
            f"unknown key {token!r}: use Enter, Space, ArrowLeft/Right/Up/Down, Escape, Tab, "
            "Backspace, single characters or wait:<ms>"
        )
    return events


# ── target ──────────────────────────────────────────────────────────────


def resolve_target(target: str, *, base: Path | None = None) -> tuple[str, Path | None]:
    """Return ``(url, local file or None)``; only local pages are allowed."""
    raw = (target or "").strip()
    if not raw:
        raise ValueError("target is required: an HTML file (e.g. index.html) or http://localhost:PORT/")
    parsed = urlparse(raw)
    if parsed.scheme in ("http", "https"):
        host = (parsed.hostname or "").lower()
        if host not in _LOCAL_HOSTS:
            raise ValueError(
                f"browser_check only opens local pages (workspace files or http://localhost); got {host!r}"
            )
        if host == "0.0.0.0":
            raw = raw.replace(parsed.netloc, parsed.netloc.replace(parsed.hostname or "", "127.0.0.1", 1), 1)
        return raw, None
    if parsed.scheme == "file":
        path = Path(unquote(parsed.path))
    elif parsed.scheme and len(parsed.scheme) > 1:
        raise ValueError(f"unsupported URL scheme {parsed.scheme!r}: use a file path or http://localhost")
    else:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = (base or Path.cwd()) / path
    path = path.resolve()
    if path.is_dir():
        path = path / "index.html"
    if not path.is_file():
        raise ValueError(f"file not found: {target}")
    return path.as_uri(), path


# ── running ─────────────────────────────────────────────────────────────


def _run_script(node: str, cfg: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    proc = subprocess.Popen(
        [node, str(CHECK_SCRIPT), json.dumps(cfg)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        text=True,
        errors="replace",
        # Own process group: a timeout kills node *and* the browser.
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s + 15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        proc.communicate()
        return {"error": "timeout: the page check did not finish", "hung": True}
    finally:
        # The script kills its browser, but never leave one behind.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    for line in reversed((stdout or "").strip().splitlines()):
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return {"error": f"page check failed: {(stderr or stdout or 'no output').strip()[-400:]}"}


def check_page(
    target: str | Path,
    *,
    keys: Any = None,
    wait_ms: int = DEFAULT_WAIT_MS,
    screenshot_dir: str | Path | None = None,
    screenshot_prefix: str | None = None,
    base_dir: str | Path | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    click: bool = True,
    port_wait_s: float = PORT_WAIT_S,
    display_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load ``target`` in headless Chrome and return the full result.

    The result is the raw page-check data (``exceptions``, ``console_errors``,
    ``hung``/``hung_at``, ``start``/``after`` page info with pixel stats,
    ``change``, ``screenshots``) plus the verdict: ``ok`` (no problems),
    ``problems`` and ``warnings`` (lists of short sentences).

    ``display_root`` makes file paths in problems relative to it.

    Raises :class:`BrowserUnavailable` when Node or Chrome is missing (or the
    browser dies before loading anything) and :class:`ValueError` for a bad
    target or keys.
    """
    root = Path(display_root).resolve() if display_root else None
    explicit_keys = keys is not None
    url, path = resolve_target(str(target), base=Path(base_dir) if base_dir else None)
    key_events = parse_keys(keys)
    chrome = find_chrome()
    node = find_node()
    if chrome is None:
        raise BrowserUnavailable(
            "no Chrome found: set CODEAGENTS_CHROME or run `npx playwright install chromium-headless-shell`"
        )
    if node is None:
        raise BrowserUnavailable("node not found: install Node.js or set CODEAGENTS_NODE")
    if not CHECK_SCRIPT.is_file():  # pragma: no cover - packaging error
        raise BrowserUnavailable(f"missing {CHECK_SCRIPT}")

    if path is None:
        parsed = urlparse(url)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        from codeagents.tools.processes import wait_for_port

        waited = wait_for_port(port, host=parsed.hostname or "localhost", timeout=port_wait_s)
        if not waited["open"]:
            raw = {"url": url, "nav_error": f"connection refused: {waited['error']}"}
            return _with_verdict(raw, explicit_keys=explicit_keys, root=root)

    shots: dict[str, str] = {}
    if screenshot_dir is not None:
        out = Path(screenshot_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = screenshot_prefix or _shot_stem(path, url)
        shots = {"start": str(out / f"{stem}-start.png"), "after": str(out / f"{stem}-after.png")}

    binary, headless_flag = chrome
    no_sandbox = bool(os.environ.get("CODEAGENTS_CHROME_NO_SANDBOX")) or (
        sys.platform.startswith("linux") and hasattr(os, "geteuid") and os.geteuid() == 0
    )
    profile = tempfile.mkdtemp(prefix="codeagents-browser-")
    started = time.monotonic()
    try:
        cfg = {
            "browser": binary,
            "headless_flag": headless_flag,
            "no_sandbox": no_sandbox,
            "url": url,
            "profile": profile,
            "keys": key_events,
            "click": bool(click),
            "wait_ms": max(0, min(int(wait_ms), 10_000)),
            "timeout_ms": int(timeout_s * 1000),
            "shots": shots,
        }
        raw = _run_script(node, cfg, timeout_s)
        if raw.get("browser_exited") and raw.get("start") is None and not no_sandbox:
            # Chrome cannot use its own sandbox inside another one (macOS
            # sandbox-exec, some containers): retry without it.
            shutil.rmtree(profile, ignore_errors=True)
            profile = tempfile.mkdtemp(prefix="codeagents-browser-")
            raw = _run_script(node, {**cfg, "no_sandbox": True, "profile": profile}, timeout_s)
    finally:
        shutil.rmtree(profile, ignore_errors=True)
    if raw.get("browser_exited") and raw.get("start") is None and not raw.get("nav_error"):
        raise BrowserUnavailable(f"the browser did not start: {raw.get('error') or 'exited early'}")
    raw["url"] = url
    raw["seconds"] = round(time.monotonic() - started, 1)
    raw["keys"] = " ".join(_key_label(k) for k in key_events)
    return _with_verdict(raw, explicit_keys=explicit_keys, root=root)


def _shot_stem(path: Path | None, url: str) -> str:
    if path is not None:
        name = path.parent.name + "-" + path.stem if path.stem == "index" else path.stem
    else:
        parsed = urlparse(url)
        name = f"localhost-{parsed.port or 80}"
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "page"
    return f"{name[:40]}-{time.strftime('%Y%m%d-%H%M%S')}"


def _key_label(event: dict[str, Any]) -> str:
    if "wait" in event:
        return f"wait:{event['wait']}"
    return "Space" if event.get("key") == " " else str(event.get("key"))


# ── verdict ─────────────────────────────────────────────────────────────


def _short_url(url: str, root: Path | None = None) -> str:
    if not url:
        return ""
    if url.startswith("file://"):
        path = Path(unquote(urlparse(url).path))
        if root is not None:
            try:
                return str(path.relative_to(root))
            except ValueError:
                pass
        return path.name
    return url


def _where(entry: dict[str, Any], root: Path | None = None) -> str:
    url = _short_url(str(entry.get("url") or ""), root)
    line = entry.get("line") or 0
    where = f"{url}:{line}" if url and line else url
    if entry.get("column") and where and line:
        where += f":{entry['column']}"
    fn = entry.get("function")
    if fn:
        where += f" in {fn}()"
    return where


def _format_error(entry: dict[str, Any], root: Path | None = None) -> str:
    text = str(entry.get("text") or "").strip()
    if len(text) > 200:
        text = text[:197] + "…"
    where = _where(entry, root)
    out = f"{text} ({where})" if where else text
    phase = entry.get("phase")
    if phase == "input":
        out += " [after keys]"
    count = entry.get("count") or 1
    if count > 1:
        out += f" x{count}"
    return out


def _pixels(info: dict[str, Any] | None, area: str) -> dict[str, Any] | None:
    if not isinstance(info, dict):
        return None
    pixels = info.get("pixels")
    if not isinstance(pixels, dict):
        return None
    stats = pixels.get(area)
    return stats if isinstance(stats, dict) else None


def _is_blank(info: dict[str, Any] | None) -> str | None:
    """``"canvas"``/``"page"`` when that area is a single colour, else None."""
    canvas = _pixels(info, "canvas")
    if canvas is not None and canvas.get("dominant", 0) >= _BLANK_CANVAS:
        return "canvas"
    page = _pixels(info, "page")
    if page is not None and page.get("dominant", 0) >= _BLANK_PAGE:
        return "page"
    return None


def _visible_text(info: dict[str, Any] | None) -> str:
    if not isinstance(info, dict):
        return ""
    return " ".join([str(info.get("text") or ""), *[str(t) for t in info.get("canvas_text") or []]])


def _with_verdict(raw: dict[str, Any], *, explicit_keys: bool, root: Path | None = None) -> dict[str, Any]:
    problems: list[str] = []
    warnings: list[str] = []
    start = raw.get("start") if isinstance(raw.get("start"), dict) else None
    after = raw.get("after") if isinstance(raw.get("after"), dict) else None

    if raw.get("nav_error"):
        problems.append(f"page did not load: {raw['nav_error']}")
    elif raw.get("error") and start is None and not raw.get("hung"):
        problems.append(f"page check failed: {raw['error']}")
    if raw.get("crashed"):
        problems.append("the browser tab crashed")

    exceptions = raw.get("exceptions") or []
    console_errors = raw.get("console_errors") or []
    for entry in exceptions[:3]:
        when = "after the keys" if entry.get("phase") == "input" else "at load"
        problems.append(f"uncaught JS error {when}: {_format_error(entry, root)}")
    if len(exceptions) > 3:
        problems.append(f"+{len(exceptions) - 3} more uncaught JS errors")
    for entry in console_errors[:2]:
        problems.append(f"console error: {_format_error(entry, root)}")
    if len(console_errors) > 2:
        problems.append(f"+{len(console_errors) - 2} more console errors")
    if any(_NEEDS_SERVER_RE.search(str(e.get("text") or "")) for e in [*exceptions, *console_errors]):
        warnings.append(
            "the page seems to need an HTTP server (file:// blocks modules/fetch): start one with "
            'bash {"command": "python3 -m http.server 8000", "background": true} and check '
            "http://localhost:8000/ — or use plain <script src> tags"
        )

    if raw.get("hung"):
        stage = "after the keys" if raw.get("hung_stage") == "input" else "while loading"
        stack = [f for f in raw.get("hung_stack") or [raw.get("hung_at")] if isinstance(f, dict) and f.get("url")]
        where = " at " + " <- ".join(_where(f, root) for f in stack[:3]) if stack else ""
        problems.append(f"the page froze {stage} (infinite loop?){where}")
    elif start is not None and not raw.get("loaded"):
        problems.append("the page never finished loading")

    if start is not None:
        blank_start = _is_blank(start)
        blank_after = _is_blank(after) if after is not None else blank_start
        if blank_start and blank_after:
            what = "canvas" if blank_start == "canvas" else "page"
            problems.append(f"the {what} is blank (one solid colour): nothing is drawn")
        elif blank_start:
            warnings.append(f"the {blank_start} was blank until a key was pressed (no start screen?)")
        if _GAME_OVER_RE.search(_visible_text(start)):
            problems.append("the page shows 'Game Over' right after load, before any input")
        elif after is not None and _GAME_OVER_RE.search(_visible_text(after)):
            warnings.append("the page shows 'Game Over' a few seconds after the keys")
        if raw.get("dialogs"):
            first = raw["dialogs"][0]
            warnings.append(f"the page opened {first.get('type', 'a dialog')}(): {first.get('message', '')[:80]}")

    change = raw.get("change") if isinstance(raw.get("change"), dict) else {}
    idle = change.get("idle")
    moved = change.get("input")
    animates = idle is not None and idle > _CHANGED
    changed = moved is not None and moved > _CHANGED
    if after is not None and raw.get("keys"):
        has_canvas = bool(start and start.get("canvas"))
        if has_canvas and not (after.get("key_listeners") or 0) and not (start or {}).get("key_listeners"):
            warnings.append("no keyboard listener is registered, so keys do nothing")
        elif (has_canvas or explicit_keys) and not animates and not changed and not _is_blank(after):
            warnings.append("nothing on screen changed after the click and keys")

    raw["animates"] = animates if idle is not None else None
    raw["changed_after_keys"] = changed if moved is not None else None
    raw["problems"] = problems
    raw["warnings"] = warnings
    raw["ok"] = not problems
    return raw


def summarize(result: dict[str, Any], *, root: Path | None = None) -> dict[str, Any]:
    """Compact, model-facing view of :func:`check_page` (well under 1k tokens).

    Pass the same ``root`` as ``check_page(display_root=...)`` so paths are
    shown relative to it.
    """
    out: dict[str, Any] = {"ok": bool(result.get("ok")), "page": _short_url(str(result.get("url") or ""), root)}
    if result.get("problems"):
        out["problems"] = result["problems"][:8]
    if result.get("warnings"):
        out["warnings"] = result["warnings"][:5]
    start = result.get("start") if isinstance(result.get("start"), dict) else None
    after = result.get("after") if isinstance(result.get("after"), dict) else None
    view = after or start
    if view is not None:
        if view.get("title"):
            out["title"] = str(view["title"])[:80]
        text = str(view.get("text") or "")
        if text:
            out["text"] = text[:200] + ("…" if len(text) > 200 else "")
        canvas = view.get("canvas")
        if isinstance(canvas, dict):
            out["canvas"] = f"{canvas.get('width')}x{canvas.get('height')}"
            if view.get("canvas_text"):
                out["canvas_text"] = [str(t)[:60] for t in view["canvas_text"][:6]]
    if result.get("animates") is not None:
        out["animates"] = result["animates"]
    if result.get("changed_after_keys") is not None:
        out["changed_after_keys"] = result["changed_after_keys"]
    if result.get("keys"):
        out["keys"] = result["keys"]
    shots = result.get("screenshots") or []
    if shots:
        rendered = []
        for shot in shots:
            path = Path(shot)
            if root is not None:
                path = path.resolve()
                try:
                    path = path.relative_to(root)
                except ValueError:
                    pass
            rendered.append(str(path))
        out["screenshots"] = rendered
    if not out["ok"]:
        out["next"] = "The page is broken: the task is NOT done. Fix every problem, then run browser_check again."
    elif out.get("warnings"):
        out["next"] = "No errors, but read the warnings and the screenshots before calling it done."
    return out


# ── tool ────────────────────────────────────────────────────────────────


def _prune_screens(directory: Path) -> None:
    try:
        shots = sorted(directory.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return
    for old in shots[MAX_SCREENSHOTS:]:
        try:
            old.unlink()
        except OSError:
            pass


def _is_page(path: Path) -> bool:
    return path.is_file() or (path / "index.html").is_file()


def _local_target(workspace: Workspace, target: str) -> tuple[str, str]:
    """``(target, note)`` for a relative file path missing from the cwd: the
    one page the same path names from the workspace root or the cwd's
    parent, with a note saying so; otherwise ValueError naming the cwd.
    URLs, absolute paths and existing pages pass unchanged."""
    raw = target.strip()
    scheme = urlparse(raw).scheme
    if (scheme and len(scheme) > 1) or Path(raw).expanduser().is_absolute():
        return target, ""
    if _is_page(workspace.cwd / raw):
        return target, ""
    hint, alternative = workspace.missing_path_hint(raw, exists=_is_page)
    if alternative is None:
        raise ValueError(f"file not found: {raw} ({hint})")
    note = (
        f"{raw} is not under the cwd ({workspace.display_cwd()}); "
        f"checked {workspace.from_cwd(alternative)} instead."
    )
    return str(alternative), note


def browser_check(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    target = args.get("target") or args.get("url") or args.get("path")
    if not isinstance(target, str) or not target.strip():
        return {"error": "target is required: an HTML file (e.g. index.html) or http://localhost:PORT/"}
    wait_ms = args.get("wait_ms")
    try:
        wait = DEFAULT_WAIT_MS if wait_ms in (None, "") else int(wait_ms)
    except (TypeError, ValueError):
        return {"error": "wait_ms must be an integer (milliseconds)"}
    try:
        target, note = _local_target(workspace, target)
    except ValueError as exc:
        return {"error": str(exc)}
    screens = workspace.root / SCREENS_DIR
    try:
        result = check_page(
            target,
            keys=args.get("keys") or None,
            wait_ms=wait,
            screenshot_dir=screens,
            base_dir=workspace.cwd,
            display_root=workspace.root,
        )
    except BrowserUnavailable as exc:
        return {"error": f"browser_check is unavailable: {exc}", "status": "unavailable"}
    except ValueError as exc:
        return {"error": str(exc)}
    _prune_screens(screens)
    summary = summarize(result, root=workspace.root)
    if note:
        summary["note"] = note
    if result.get("nav_error") and urlparse(str(result.get("url"))).scheme in ("http", "https"):
        from codeagents.tools.processes import PROCESS_MANAGER

        procs = [p.describe(tail_lines=5) for p in PROCESS_MANAGER.list(workspace.chat_id or "")]
        if procs:
            summary["processes"] = procs[-3:]
        else:
            summary["hint"] = (
                'Nothing serves this URL. Start the server first: bash {"command": "...", '
                '"background": true}, then process {"action": "wait_for_port", "port": N}.'
            )
    return summary


BROWSER_CHECK_SPEC = ToolSpec(
    name="browser_check",
    kind="native",
    permission=Permission.READ_ONLY,
    description=(
        "Open a web page or browser game in a headless browser and check that it really works: "
        "JS errors and console errors (file:line), freezes (infinite loops), a blank page or "
        "canvas, 'Game Over' at load, and whether the screen changes after a click and keys. "
        "Saves start/after screenshots. ALWAYS run it after you build or change any web page "
        "or game, before saying it works: ok=false or any error means the task is NOT done — "
        "fix it and check again. node --check is not enough. For a dev server, start it with "
        "bash background=true and pass its http://localhost URL. Params: target (HTML file or "
        f"http://localhost URL), keys (default '{DEFAULT_KEYS}'; also letters, Escape, "
        "wait:500), wait_ms=1500 (time to run after load and after the keys).\n\n"
        'Example: browser_check {"target": "index.html"}\n'
        'Example: browser_check {"target": "http://localhost:5173/", "keys": "Space ArrowLeft p", '
        '"wait_ms": 3000}'
    ),
    params=(
        ParamSpec(name="target", description="HTML file in the workspace or http://localhost:PORT/ URL."),
        ParamSpec(
            name="keys",
            description="Space-separated keys to press after load (default: Enter, Space, arrows).",
            required=False,
        ),
        ParamSpec(
            name="wait_ms",
            type="integer",
            description="Milliseconds to let the page run after load and after the keys (default 1500).",
            required=False,
        ),
    ),
)


def register_browser_tools(registry: ToolRegistry, workspace: Workspace) -> None:
    registry.register(BROWSER_CHECK_SPEC, handler=lambda args: browser_check(workspace, args))


def main(argv: list[str] | None = None) -> int:
    """``python -m codeagents.tools.browser <page> [--keys ...] [--out DIR] [--full]``."""
    import argparse

    parser = argparse.ArgumentParser(description="Headless check of a web page or browser game.")
    parser.add_argument("target", help="HTML file or http://localhost URL")
    parser.add_argument("--keys", default=None, help=f"keys to press (default: {DEFAULT_KEYS})")
    parser.add_argument("--wait-ms", type=int, default=DEFAULT_WAIT_MS)
    parser.add_argument("--out", default=None, help="directory for screenshots")
    parser.add_argument("--full", action="store_true", help="print the full result, not the summary")
    ns = parser.parse_args(argv)
    try:
        result = check_page(ns.target, keys=ns.keys, wait_ms=ns.wait_ms, screenshot_dir=ns.out)
    except (BrowserUnavailable, ValueError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    print(json.dumps(result if ns.full else summarize(result), ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


__all__ = [
    "BROWSER_CHECK_SPEC",
    "BrowserUnavailable",
    "browser_available",
    "browser_check",
    "check_page",
    "find_chrome",
    "find_node",
    "parse_keys",
    "register_browser_tools",
    "resolve_target",
    "summarize",
]


if __name__ == "__main__":
    sys.exit(main())
