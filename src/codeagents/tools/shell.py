"""The bash tool and the subprocess helpers other native tools share.

Split out of ``native_code.py`` in the post-honest-refactor cleanup so the
file actually reads like a subsystem instead of a 3k-line monolith.
"""

from __future__ import annotations

import codecs
import io
import os
import re
import selectors
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import psutil

from codeagents.core.cancellation import run_cancelled
from codeagents.core.command_policy import RM_COMMAND_RE
from codeagents.core.shell_inspection import inspection_script
from codeagents.core.workspace import Workspace
from codeagents.tools.sandbox import SANDBOX_HINT, build_sandbox, looks_sandbox_blocked
from codeagents.tools.workspace_ctl import directory_status


# ``rm`` in any spelling (``/bin/rm``, ``\\rm``, ``sudo rm``, ``xargs rm``).
_RM_PATTERN = RM_COMMAND_RE


# ── Subprocess core ───────────────────────────────────────────────────


MAX_TIMEOUT_SECONDS = 1800
# Hard cap on captured output per stream; the agent loop trims further
# before anything reaches the model.
MAX_CAPTURE_CHARS = 200_000
_MAX_METADATA_BYTES = 65536


def _clip(text: str | None) -> str:
    text = text or ""
    if len(text) <= MAX_CAPTURE_CHARS:
        return text
    return text[:MAX_CAPTURE_CHARS] + f"\n…[{len(text) - MAX_CAPTURE_CHARS} chars truncated]"


class _OutputCapture:
    """Drain a stream while retaining only a prefix of normalized text."""

    def __init__(self, encoding: str) -> None:
        decoder = codecs.getincrementaldecoder(encoding)(errors="replace")
        self.decoder = io.IncrementalNewlineDecoder(decoder, translate=True)
        self.prefix = io.StringIO()
        self.omitted = 0

    def feed(self, data: bytes, *, final: bool = False) -> None:
        text = self.decoder.decode(data, final)
        available = MAX_CAPTURE_CHARS - self.prefix.tell()
        self.prefix.write(text[:available])
        self.omitted += max(0, len(text) - available)

    def finish(self) -> str:
        self.feed(b"", final=True)
        text = self.prefix.getvalue()
        if self.omitted:
            text += f"\n…[{self.omitted} chars truncated]"
        return text


def _leader_exited(pid: int) -> bool:
    # Do not reap yet: the kernel cannot reuse our session leader's PID/PGID
    # until all group signalling is finished. poll() would release that pin.
    if hasattr(os, "waitid"):
        return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    # Older macOS Python builds do not expose waitid.
    return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


def _has_remaining_member(pgid: int) -> bool:
    for pid in psutil.pids():
        if pid == pgid:
            continue
        try:
            if os.getpgid(pid) != pgid:
                continue
        except (ProcessLookupError, PermissionError):
            continue
        try:
            if psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            return True  # Membership is known even when the process state is hidden.
    return False


def _wait_group_empty(pgid: int) -> bool:
    deadline = time.monotonic() + 0.25
    while _has_remaining_member(pgid):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    return True


def _stop_remaining_group(pgid: int) -> str | None:
    advice = "For a persistent process use bash with background=true and its returned process_id."
    # Always sweep the pinned group: a short-lived member could have forked
    # and exited while we enumerated PIDs for the diagnostic.
    observed = _has_remaining_member(pgid)
    try:
        if observed:
            os.killpg(pgid, signal.SIGTERM)
            _wait_group_empty(pgid)
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        # Darwin may return EPERM when only the unreaped leader remains.
        if _has_remaining_member(pgid):
            return f"Foreground process group {pgid} still has processes; permission denied during cleanup. {advice}"
    if observed:
        if not _wait_group_empty(pgid):
            return f"Foreground process group {pgid} still has processes after SIGKILL. {advice}"
        return f"Cleaned up remaining processes in foreground process group {pgid} after the shell exited. {advice}"
    return None


def _abort_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        # Signal the owned child directly while its PID is still pinned.
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _run(argv: list[str], *, cwd: Path, timeout: int = 60) -> dict[str, Any]:
    timeout = max(1, min(int(timeout), MAX_TIMEOUT_SECONDS))
    cancelled = run_cancelled.get()
    if cancelled is not None and cancelled():
        return {"argv": argv, "exit_code": 130, "stdout": "", "stderr": "Command cancelled."}
    try:
        # Give this foreground invocation a private session and process group.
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
    deadline = time.monotonic() + timeout
    assert proc.stdout is not None and proc.stderr is not None
    stdout = _OutputCapture(proc.stdout.encoding)
    stderr = _OutputCapture(proc.stderr.encoding)
    hint = None
    note = ""
    forced_status = None
    with proc, selectors.DefaultSelector() as pipes:
        pipes.register(proc.stdout, selectors.EVENT_READ, stdout)
        pipes.register(proc.stderr, selectors.EVENT_READ, stderr)

        def read_ready(wait: float) -> bool:
            events = pipes.select(wait)
            for key, _ in events:
                data = os.read(key.fd, 65536)
                if data:
                    key.data.feed(data)
                else:
                    pipes.unregister(key.fd)
            return bool(events)

        try:
            # EOF and leader exit are independent: a grandchild can keep a
            # pipe open, or redirect both streams and outlive the shell.
            while not _leader_exited(proc.pid):
                interrupted = cancelled is not None and cancelled()
                remaining = deadline - time.monotonic()
                if interrupted or remaining <= 0:
                    _abort_group(proc.pid)
                    forced_status = 130 if interrupted else 124
                    note = "Command cancelled." if interrupted else f"Command timed out after {timeout}s and was killed."
                    break
                if pipes.get_map():
                    read_ready(min(remaining, 0.05))
                else:
                    time.sleep(min(remaining, 0.005))
            else:
                hint = _stop_remaining_group(proc.pid)
        except (ChildProcessError, psutil.NoSuchProcess):
            # An external reaper has removed the leader. Its numeric PGID
            # may already have been recycled; it is no longer ours to signal.
            raise
        except BaseException:
            _abort_group(proc.pid)
            raise
        status = proc.wait()

        # All output from the leader is buffered now. A process that left the
        # group may still own a writer; never wait on it or signal its group.
        drain_deadline = time.monotonic() + 0.25
        while pipes.get_map() and time.monotonic() < drain_deadline and read_ready(0):
            pass

    result = {"argv": argv, "exit_code": status, "stdout": stdout.finish(), "stderr": stderr.finish()}
    if forced_status is not None:
        result["exit_code"] = forced_status
        result["stderr"] += "\n" + note
    if hint:
        result["hint"] = hint
    return result


def _command_cwd(workspace: Workspace, raw_cwd: Any) -> Path:
    if raw_cwd is None or raw_cwd == "":
        return workspace.cwd
    if not isinstance(raw_cwd, str):
        raise ValueError("cwd must be a workspace-relative string")
    cwd = workspace.resolve_for_read(raw_cwd) if workspace.full_access else workspace.resolve_inside(raw_cwd)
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
    argv = ["python-search", query]
    try:
        pattern = re.compile(query, re.IGNORECASE if ignore_case else 0)
    except re.error as exc:
        return {"argv": argv, "exit_code": 2, "stdout": "", "stderr": f"Invalid regex: {exc}"}
    matches: list[str] = []
    output_size = 0
    skip = {".git", ".codeagents", "__pycache__", "node_modules", ".venv", "target"}
    target = root or workspace.root

    def files():
        if target.is_file():
            yield target
            return
        for directory, dirs, names in os.walk(target):
            dirs[:] = sorted(name for name in dirs if name not in skip)
            for name in sorted(names):
                yield Path(directory) / name

    for path in files():
        if max_count <= 0 or output_size > MAX_CAPTURE_CHARS:
            break
        if path.is_symlink() or not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        count = 0
        for line_number, line in enumerate(lines, start=1):
            if pattern.search(line):
                match = f"{workspace.display_path(path)}:{line_number}:{line}"
                matches.append(match)
                count += 1
                output_size += len(match) + 1
                if count >= max_count or output_size > MAX_CAPTURE_CHARS:
                    break
    return {
        "argv": argv,
        "exit_code": 0 if matches else 1,
        "stdout": _clip("\n".join(matches) + ("\n" if matches else "")),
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
    """Whether the command requests execution outside the sandbox."""
    value = args.get("sandbox")
    return value is False or (isinstance(value, str) and value.strip().lower() in {"false", "0", "no"})


def _parse_shell_metadata(raw: bytes) -> tuple[list[int], Path] | None:
    # NUL framing preserves embedded whitespace in directory names and lets
    # us ignore a partially written record when the shell is interrupted.
    fields = raw.split(b"\0", 2)
    if len(raw) > _MAX_METADATA_BYTES or len(fields) != 3 or fields[2] or not fields[1].endswith(b"\n"):
        return None
    codes = fields[0].split()
    if not codes or not all(code.isdigit() and len(code) <= 3 and int(code) <= 255 for code in codes):
        return None
    return [int(code) for code in codes], Path(os.fsdecode(fields[1][:-1]))


def dangerous_shell(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    """Run an arbitrary shell command. Confirmation is gated by PermissionPolicy at the agent level.

    The bash tool refuses any command that contains ``rm`` (including
    pipes, sub-shells and ``sudo rm``). Deletions must go through the
    dedicated ``rm`` tool. Commands run under the macOS sandbox
    (:mod:`codeagents.tools.sandbox`) by default. Full access or a one-time
    approval of ``sandbox=false`` allows unsandboxed execution.
    """

    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        raise ValueError("Provide 'command' as a non-empty string")
    refusal = bash_refusal(command)
    if refusal:
        return {"error": refusal, "command": command}
    if sys.platform == "darwin" and "screencapture" in command:
        from codeagents.tools.shell_background import invokes_screencapture
        from codeagents.tools.vision import screen_capture_permission_error

        if invokes_screencapture(command) and (error := screen_capture_permission_error()):
            return error
    background = str(args.get("background", "")).lower() == "true"
    if "&" in command and (background or "$!" in command or command.rstrip().endswith("&")):
        from codeagents.tools.shell_background import detached_launch_error

        refusal = detached_launch_error(command, background=background)
        if refusal:
            return {"error": refusal, "command": command}
    unsandboxed = workspace.full_access or wants_unsandboxed(args)
    sandbox = None if unsandboxed else build_sandbox(workspace)
    if background:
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
    # The private file keeps shell metadata independent of both output
    # streams and of redirections in the user's command.
    inspection = inspection_script(command) if not unsandboxed else None
    with tempfile.NamedTemporaryFile(prefix="codeagents-shell-") as metadata:
        wrapped = (
            f"{inspection or command}\n"
            '{\n'
            '    __ca_status=$? __ca_stages=("${PIPESTATUS[@]}")\n'
            "    { builtin printf '%s ' \"${__ca_stages[@]}\"; builtin printf '\\0'; "
            "builtin pwd -P && builtin printf '\\0'; } "
            f">| {shlex.quote(metadata.name)} || :\n"
            '} 2>/dev/null\n'
            'exit "$__ca_status"\n'
        )
        argv = ["/bin/bash", *(["-p"] if inspection else []), "-c", wrapped]
        if sandbox is not None:
            argv = sandbox.wrap(argv)
        result = _run(
            argv,
            cwd=_command_cwd(workspace, args.get("cwd")),
            timeout=int(args.get("timeout", 120)),
        )
        parsed = _parse_shell_metadata(metadata.read(_MAX_METADATA_BYTES + 1))
    stdout = result.get("stdout", "")
    stages = []
    previous_cwd = workspace.cwd
    if parsed is not None:
        stages, new_cwd = parsed
        stdout = stdout.rstrip("\n")
        if new_cwd.is_absolute() and new_cwd.is_dir():
            workspace.cwd = new_cwd.resolve()
    out = {
        "exit_code": result["exit_code"],
        "stdout": stdout,
        "stderr": result.get("stderr", ""),
        "cwd": str(workspace.cwd),
    }
    if workspace.cwd != previous_cwd and not workspace.is_inside_root():
        out.update(directory_status(workspace))
    if "hint" in result:
        out["hint"] = result["hint"]
    if len(stages) > 1:
        out["pipeline_exit_codes"] = stages
    if sandbox is not None and looks_sandbox_blocked(out):
        out["sandbox"] = SANDBOX_HINT
    return out
