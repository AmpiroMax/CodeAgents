"""Project instructions from ``AGENTS.md`` (``CLAUDE.md`` as a fallback).

AGENTS.md (agents.md) is the cross-tool convention for "how to work in this
repo": build/test commands, layout, style. It is included verbatim in the
system prompt so the agent does not have to rediscover it every chat.

The workspace root's file comes first; when the current directory is a
sub-project inside the workspace with its own file, that one is added too
(the closer file is the more specific one). Both share one size cap — the
section sits in the cached prompt prefix of every request.
"""

from __future__ import annotations

from pathlib import Path

INSTRUCTION_FILES = ("AGENTS.md", "CLAUDE.md")
MAX_INSTRUCTIONS_CHARS = 4000


def _first_existing(directory: Path) -> Path | None:
    for name in INSTRUCTION_FILES:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def find_instruction_files(root: Path | str, cwd: Path | str | None = None) -> list[Path]:
    """Instruction files that apply: the root's, then the cwd's (if inside root)."""
    root_path = Path(root).resolve()
    found: list[Path] = []
    top = _first_existing(root_path)
    if top is not None:
        found.append(top)
    if cwd is not None:
        cwd_path = Path(cwd).resolve()
        if cwd_path != root_path:
            try:
                cwd_path.relative_to(root_path)
            except ValueError:
                # Outside the trust boundary: not this project's instructions.
                return found
            local = _first_existing(cwd_path)
            if local is not None:
                found.append(local)
    return found


def project_instructions_section(
    root: Path | str, cwd: Path | str | None = None, *, max_chars: int = MAX_INSTRUCTIONS_CHARS
) -> str:
    """``## Project instructions`` block for the system prompt ("" if none)."""
    files = find_instruction_files(root, cwd)
    if not files:
        return ""
    root_path = Path(root).resolve()
    parts: list[str] = []
    budget = max_chars
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not text:
            continue
        try:
            label = path.relative_to(root_path).as_posix()
        except ValueError:
            label = str(path)
        if budget <= 0:
            parts.append(f"(also see {label})")
            continue
        if len(text) > budget:
            text = (
                f"{text[:budget].rstrip()}\n…[truncated; read_file {label} for the rest]"
            )
        budget -= len(text)
        parts.append(f"From {label}:\n{text}" if len(files) > 1 else text)
    if not parts:
        return ""
    label = files[0].name
    intro = f"The project's {label} — follow these conventions:"
    return "\n".join(["## Project instructions", intro, *parts])


__all__ = [
    "INSTRUCTION_FILES",
    "MAX_INSTRUCTIONS_CHARS",
    "find_instruction_files",
    "project_instructions_section",
]
