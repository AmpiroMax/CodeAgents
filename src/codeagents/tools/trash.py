"""Move files to the Trash instead of deleting them (the rm tool).

Order of attempts:

1. ``CODEAGENTS_TRASH_DIR`` (tests, custom setups): move there.
2. macOS: ``NSFileManager trashItemAtURL`` through ``osascript`` (JXA). It
   picks the right Trash for the volume and needs no Finder automation
   permission.
3. macOS: rename into ``~/.Trash`` (same volume only).
4. Fallback everywhere: ``<workspace>/.codeagents/trash/``.

Nothing is ever deleted for good here.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

_JXA_TRASH = """
function run(argv) {
  ObjC.import("Foundation");
  var url = $.NSURL.fileURLWithPath(argv[0]);
  var ok = $.NSFileManager.defaultManager.trashItemAtURLResultingItemURLError(url, null, null);
  return ok ? "ok" : "fail";
}
"""


def _unique_target(directory: Path, name: str) -> Path:
    target = directory / name
    if not target.exists() and not target.is_symlink():
        return target
    stem, dot, suffix = name.partition(".")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for i in range(1000):
        extra = f" {stamp}" + (f"-{i}" if i else "")
        candidate = directory / (f"{stem}{extra}{dot}{suffix}" if dot else f"{name}{extra}")
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
    raise OSError(f"no free name for {name} in {directory}")


def _move_into(path: Path, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    target = _unique_target(directory, path.name)
    shutil.move(str(path), str(target))
    return target


def _macos_trash(path: Path) -> bool:
    try:
        completed = subprocess.run(
            ["osascript", "-l", "JavaScript", "-e", _JXA_TRASH, str(path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return (
        completed.returncode == 0
        and completed.stdout.strip() == "ok"
        and not path.exists()
        and not path.is_symlink()
    )


def _home_trash(path: Path) -> Path | None:
    trash = Path.home() / ".Trash"
    try:
        if not trash.is_dir() or os.stat(path, follow_symlinks=False).st_dev != trash.stat().st_dev:
            return None
        target = _unique_target(trash, path.name)
        os.rename(path, target)
        return target
    except OSError:
        return None


def move_to_trash(path: Path, *, workspace_root: Path) -> str:
    """Move ``path`` out of the way; return where it went (for the tool result)."""
    override = os.environ.get("CODEAGENTS_TRASH_DIR", "").strip()
    if override:
        return str(_move_into(path, Path(override).expanduser()))
    if sys.platform == "darwin":
        if _macos_trash(path):
            return "Trash"
        moved = _home_trash(path)
        if moved is not None:
            return str(moved)
    fallback = workspace_root / ".codeagents" / "trash" / time.strftime("%Y%m%d")
    return str(_move_into(path, fallback))


__all__ = ["move_to_trash"]
