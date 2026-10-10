"""The bash tool and the subprocess helpers other native tools share.

Split out of ``native_code.py`` in the post-honest-refactor cleanup so the
file actually reads like a subsystem instead of a 3k-line monolith.
"""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path
from typing import Any

from codeagents.core.command_policy import RM_COMMAND_RE
from codeagents.core.workspace import Workspace
from codeagents.tools.sandbox import SANDBOX_HINT, build_sandbox, looks_sandbox_blocked


_CWD_MARKER = "__CODEAGENTS_CWD__="
# ``rm`` in any spelling (``/bin/rm``, ``\\rm``, ``sudo rm``, ``xargs rm``).
_RM_PATTERN = RM_COMMAND_RE


# ── Subprocess core ───────────────────────────────────────────────────


MAX_TIMEOUT_SECONDS = 1800
# Hard cap on captured output per stream; the agent loop trims further
# before anything reaches the model.
MAX_CAPTURE_CHARS = 200_000


def _clip(text: str | None) -> str:
    text = text or ""
    if len(text) <= MAX_CAPTURE_CHARS:
        return text
    return text[:MAX_CAPTURE_CHARS] + f"\n…[{len(text) - MAX_CAPTURE_CHARS} chars truncated]"


def _run(argv: list[str], *, cwd: Path, timeout: int = 60) -> dict[str, Any]:
    timeout = max(1, min(int(timeout), MAX_TIMEOUT_SECONDS))
    try:
        # Own process group so a timeout kills grandchildren too (servers,
        # watchers) instead of leaving them orphaned.
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            text=True,
            errors="replace",
            start_new_session=True,
        )
    except FileNotFoundError:
        return {
            "argv": argv,
            "exit_code": 127,
            "stdout": "",
            "stderr": f"Executable not found: {argv[0]}",
        }
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        stdout, stderr = proc.communicate()
        return {
            "argv": argv,
            "exit_code": 124,
            "stdout": _clip(stdout),
            "stderr": _clip(stderr) + f"\nCommand timed out after {timeout}s and was killed.",
        }
    return {
        "argv": argv,
        "exit_code": proc.returncode,
        "stdout": _clip(stdout),
        "stderr": _clip(stderr),
    }


def _command_cwd(workspace: Workspace, raw_cwd: Any) -> Path:
    if raw_cwd is None or raw_cwd == "":
        return workspace.cwd
    if not isinstance(raw_cwd, str):
        raise ValueError("cwd must be a workspace-relative string")
    cwd = workspace.resolve_inside(raw_cwd)
    if not cwd.exists():
        raise ValueError(f"cwd not found: {raw_cwd}")
    if not cwd.is_dir():
        raise ValueError(f"cwd is not a directory: {raw_cwd}")
    return cwd


# ── Pure-python search (grep fallback when rg is missing) ─────────────


def _python_search(
    workspace: Workspace,
    *,
    query: str,
    max_count: int,
    root: Path | None = None,
    ignore_case: bool = False,
) -> dict[str, Any]:
    matches: list[str] = []
    skip = {".git", ".codeagents", "__pycache__", "node_modules", ".venv", "target"}
    paths = [root] if root and root.is_file() else sorted((root or workspace.root).rglob("*"))
    needle = query.lower() if ignore_case else query
    for path in paths:
        if not path.is_file() or any(part in skip for part in path.parts):
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        for line_number, line in enumerate(lines, start=1):
            haystack = line.lower() if ignore_case else line
            if needle in haystack:
                relative = path.relative_to(workspace.root)
                matches.append(f"{relative}:{line_number}:{line}")
                if len(matches) >= max_count:
                    return {
                        "argv": ["python-search", query],
                        "exit_code": 0,
                        "stdout": "\n".join(matches) + "\n",
                        "stderr": "",
                    }
    return {
        "argv": ["python-search", query],
        "exit_code": 0 if matches else 1,
        "stdout": "\n".join(matches) + ("\n" if matches else ""),
        "stderr": "",
    }


# ── Tool handlers ─────────────────────────────────────────────────────


def bash_refusal(command: str) -> str | None:
    """Why the bash tool refuses ``command`` outright, or None."""
    if _RM_PATTERN.search(command):
        return (
            "bash refuses commands containing 'rm'. Use the dedicated "
            "rm tool (it has its own approval prompt and moves files to the Trash)."
        )
    return None


def wants_unsandboxed(args: dict[str, Any]) -> bool:
    """``sandbox=false`` — the user must approve such a call each time."""
    value = args.get("sandbox")
    return value is False or (isinstance(value, str) and value.strip().lower() in {"false", "0", "no"})


def dangerous_shell(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    """Run an arbitrary shell command. Confirmation is gated by PermissionPolicy at the agent level.

    The bash tool refuses any command that contains ``rm`` (including
    pipes, sub-shells and ``sudo rm``). Deletions must go through the
    dedicated ``rm`` tool so the user always sees a separate approval
    prompt for destructive ops. Commands run under the macOS sandbox
    (:mod:`codeagents.tools.sandbox`) unless ``sandbox=false`` was approved.
    """

    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        raise ValueError("Provide 'command' as a non-empty string")
    refusal = bash_refusal(command)
    if refusal:
        return {"error": refusal, "command": command}
    sandbox = None if wants_unsandboxed(args) else build_sandbox(workspace)
    if str(args.get("background", "")).lower() == "true":
        from codeagents.tools.processes import start_background

        # Same refusal, approval (destructive / sandbox=false prompts in the
        # orchestrator apply to the whole bash call) and sandbox as the
        # foreground path. The log file is written by this process, not by
        # the sandboxed command, so .codeagents/ staying read-only is fine.
        argv = ["/bin/bash", "-c", command]
        if sandbox is not None:
            argv = sandbox.wrap(argv)
        cwd = _command_cwd(workspace, args.get("cwd"))
        return start_background(workspace, argv, command=command, cwd=cwd)
    # Report the shell's final directory so `cd` inside a command persists
    # across calls, like an interactive terminal.
    wrapped = (
        f"{command}\n"
        "__ca_status=$?\n"
        f"printf '\\n{_CWD_MARKER}%s\\n' \"$PWD\"\n"
        "exit $__ca_status\n"
    )
    argv = ["/bin/bash", "-c", wrapped]
    if sandbox is not None:
        argv = sandbox.wrap(argv)
    result = _run(
        argv,
        cwd=_command_cwd(workspace, args.get("cwd")),
        timeout=int(args.get("timeout", 120)),
    )
    stdout = result.get("stdout", "")
    marker_at = stdout.rfind(_CWD_MARKER)
    if marker_at != -1:
        new_cwd = stdout[marker_at + len(_CWD_MARKER) :].strip()
        stdout = stdout[:marker_at].rstrip("\n")
        if new_cwd and Path(new_cwd).is_dir():
            workspace.cwd = Path(new_cwd).resolve()
    out = {
        "exit_code": result["exit_code"],
        "stdout": stdout,
        "stderr": result.get("stderr", ""),
        "cwd": str(workspace.cwd),
    }
    if sandbox is not None and looks_sandbox_blocked(out):
        out["sandbox"] = SANDBOX_HINT
    return out
