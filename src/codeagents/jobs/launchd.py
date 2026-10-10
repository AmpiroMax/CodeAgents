"""launchd agent that runs ``codeagents jobs run`` every 15 minutes.

``install`` writes ``~/Library/LaunchAgents/com.codeagents.jobs.plist`` and
loads it into the user's GUI session (``launchctl bootstrap gui/<uid>``,
falling back to ``launchctl load -w``). launchd does not fire timers while
the Mac sleeps; it runs the job once on wake (and at login, ``RunAtLoad``),
and ``jobs run`` catches up on what was missed. To have the Mac awake for
night jobs: ``sudo pmset repeat wakeorpoweron MTWRFSU 01:55:00``.

``AbandonProcessGroup`` keeps the detached ``jobs exec`` children alive
after the short-lived ``jobs run`` exits.
"""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from codeagents.core.config import PROJECT_ROOT

LABEL = "com.codeagents.jobs"
DEFAULT_INTERVAL = 900

Runner = Callable[..., subprocess.CompletedProcess]


def launch_agents_dir() -> Path:
    return Path.home() / "Library" / "LaunchAgents"


def plist_path(directory: Path | None = None) -> Path:
    return (directory or launch_agents_dir()) / f"{LABEL}.plist"


def build_plist(
    *,
    interval: int = DEFAULT_INTERVAL,
    python: str | None = None,
    project_root: Path = PROJECT_ROOT,
    state_dir: Path | None = None,
) -> dict[str, Any]:
    python = python or sys.executable
    state_dir = state_dir or project_root / ".codeagents" / "jobs"
    venv_bin = str(Path(python).parent)
    return {
        "Label": LABEL,
        "ProgramArguments": [python, "-m", "codeagents.cli", "jobs", "run"],
        "WorkingDirectory": str(project_root),
        "StartInterval": int(interval),
        "RunAtLoad": True,
        "AbandonProcessGroup": True,
        "StandardOutPath": str(state_dir / "launchd.log"),
        "StandardErrorPath": str(state_dir / "launchd.log"),
        "EnvironmentVariables": {
            "PATH": f"{venv_bin}:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "PYTHONPATH": str(project_root / "src"),
            "PYTHONUNBUFFERED": "1",
        },
    }


def _domain() -> str:
    return f"gui/{os.getuid()}"


def install(
    *,
    interval: int = DEFAULT_INTERVAL,
    directory: Path | None = None,
    run: Runner = subprocess.run,
    load: bool = True,
) -> dict[str, Any]:
    """Write the plist and (re)load it; returns what was done."""
    if sys.platform != "darwin" and load:
        raise RuntimeError("launchd is macOS-only; run `codeagents jobs run` from cron instead")
    if interval < 60:
        raise ValueError("interval must be at least 60 seconds")
    path = plist_path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = build_plist(interval=interval)
    Path(spec["StandardOutPath"]).parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(plistlib.dumps(spec))
    out: dict[str, Any] = {"plist": str(path), "loaded": False}
    if not load:
        return out
    # Replace a previously loaded copy so a new interval / venv takes effect.
    run(["launchctl", "bootout", f"{_domain()}/{LABEL}"], capture_output=True, text=True)
    result = run(["launchctl", "bootstrap", _domain(), str(path)], capture_output=True, text=True)
    if result.returncode != 0:
        legacy = run(["launchctl", "load", "-w", str(path)], capture_output=True, text=True)
        if legacy.returncode != 0:
            detail = (result.stderr or legacy.stderr or "").strip()
            raise RuntimeError(f"launchctl could not load {path}: {detail}")
    out["loaded"] = True
    return out


def uninstall(*, directory: Path | None = None, run: Runner = subprocess.run) -> dict[str, Any]:
    path = plist_path(directory)
    if sys.platform == "darwin":
        target = f"{_domain()}/{LABEL}"
        result = run(["launchctl", "bootout", target], capture_output=True, text=True)
        if result.returncode != 0 and path.exists():
            run(["launchctl", "unload", "-w", str(path)], capture_output=True, text=True)
    removed = path.exists()
    if removed:
        path.unlink()
    return {"plist": str(path), "removed": removed}


def agent_status(*, directory: Path | None = None, run: Runner = subprocess.run) -> dict[str, Any]:
    path = plist_path(directory)
    loaded = False
    if sys.platform == "darwin" and path.exists():
        try:
            target = f"{_domain()}/{LABEL}"
            result = run(["launchctl", "print", target], capture_output=True, text=True)
            loaded = result.returncode == 0
        except OSError:
            loaded = False
    interval = None
    if path.exists():
        try:
            interval = plistlib.loads(path.read_bytes()).get("StartInterval")
        except Exception:
            interval = None
    return {"plist": str(path), "installed": path.exists(), "loaded": loaded, "interval": interval}


__all__ = ["LABEL", "agent_status", "build_plist", "install", "plist_path", "uninstall"]
