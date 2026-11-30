"""Background processes the agent starts with ``bash`` + ``background: true``.

A foreground ``bash`` call is killed at its timeout, so the agent cannot run
a dev server and then check it. A background process keeps running in its
own process group; its stdout+stderr go to
``<workspace>/.codeagents/processes/<id>.log``. The ``process`` tool lists
them, tails their logs, kills them and waits for a TCP port to open. Logs
of finished processes are deleted after 7 days without output.

Processes belong to the chat that started them (``workspace.chat_id``) and
are killed when the chat is deleted, when its agent shuts down (pool
eviction, end of a headless run such as ``scripts/agent_bench.py``) and
when the server or the Python process exits.

Python API (also used by :mod:`codeagents.tools.browser`)::

    from codeagents.tools.processes import PROCESS_MANAGER, port_is_open, wait_for_port
"""

from __future__ import annotations

import atexit
import itertools
import os
import re
import shlex
import signal
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from codeagents.core.permissions import Permission
from codeagents.core.workspace import Workspace
from codeagents.tools._registry import ParamSpec, ToolRegistry, ToolSpec

LOG_DIR = Path(".codeagents") / "processes"
# A chatty dev server must not fill the disk: past this size the log keeps
# only its newest half.
MAX_LOG_BYTES = 2_000_000
# Logs of finished processes are deleted after this many days without output
# (at server start and whenever a process starts in that workspace).
LOG_MAX_AGE_DAYS = 7
MAX_RUNNING_PER_CHAT = 8
# How long ``start`` waits for first output (or an early exit) before
# returning, so a command that fails at once is reported as failed.
STARTUP_WAIT_SECONDS = 1.5
MAX_TAIL_LINES = 200
MAX_TAIL_CHARS = 6000
MAX_PORT_WAIT_SECONDS = 300

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07|\x1b[@-Z\\-_]")


def clean_log_text(text: str) -> str:
    """Drop ANSI colours and keep only the last state of ``\\r``-redrawn lines."""
    text = _ANSI_RE.sub("", text)
    lines = []
    for line in text.split("\n"):
        if "\r" in line:
            parts = [p for p in line.split("\r") if p.strip()]
            line = parts[-1] if parts else ""
        lines.append(line)
    return "\n".join(lines)


def _tail_text(path: Path, lines: int, *, max_chars: int = MAX_TAIL_CHARS) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 256_000))
            raw = handle.read()
    except OSError:
        return ""
    text = clean_log_text(raw.decode("utf-8", errors="replace"))
    out = "\n".join(text.rstrip("\n").split("\n")[-max(1, lines) :])
    if len(out) > max_chars:
        out = "…" + out[-max_chars:]
    return out


def _last_line(path: Path, limit: int = 300) -> str:
    """The last non-empty output line (cheap: reads the end of the log)."""
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - 8192))
            raw = handle.read()
    except OSError:
        return ""
    for line in reversed(clean_log_text(raw.decode("utf-8", errors="replace")).split("\n")):
        if line.strip():
            line = line.strip()
            return line if len(line) <= limit else line[: limit - 1] + "…"
    return ""


def _iso_time(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


@dataclass
class BackgroundProcess:
    id: str
    owner: str
    command: str
    cwd: Path
    root: Path
    log_path: Path
    popen: subprocess.Popen = field(repr=False)
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    exit_code: int | None = None
    killed: bool = False
    # Set once the process group is known to be gone; its id may then be
    # reused, so it is never signalled again.
    group_gone: bool = False
    pump: threading.Thread | None = field(default=None, repr=False)

    @property
    def pid(self) -> int:
        return self.popen.pid

    def poll(self) -> int | None:
        if self.exit_code is None:
            code = self.popen.poll()
            if code is not None:
                # A shell launcher can exit while its game or server keeps
                # running in the session we own. Keep the same task visible.
                if self._has_remaining_group():
                    return None
                self.group_gone = True
                self.exit_code = code
                self.ended_at = self.ended_at or time.time()
        return self.exit_code

    def _has_remaining_group(self) -> bool:
        if self.group_gone or not _group_alive(self.pid):
            return False
        # poll() has reaped our leader. A process now bearing that PID
        # belongs to a later launch.
        try:
            os.getpgid(self.pid)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        return False

    def member_pids(self) -> list[int]:
        import psutil

        if self.popen.poll() is None:
            try:
                parent = psutil.Process(self.pid)
                return [parent.pid, *(child.pid for child in parent.children(recursive=True))]
            except psutil.NoSuchProcess:
                pass
            except psutil.AccessDenied:
                return []
        if not self.running:
            return []
        # After reparenting, the original process group identifies the
        # remaining children even though their parent is gone.
        members = []
        for pid in psutil.pids():
            try:
                if os.getpgid(pid) == self.pid:
                    members.append(pid)
            except (ProcessLookupError, PermissionError):
                continue
        return members if self.running else []

    @property
    def running(self) -> bool:
        return self.poll() is None

    @property
    def status(self) -> str:
        if self.running:
            return "running"
        return "killed" if self.killed else "exited"

    def listening_ports(self) -> list[int]:
        """TCP ports the process (or its children) listen on; best effort."""
        if not self.running:
            return []
        try:
            import psutil

            ports: set[int] = set()
            for pid in self.member_pids():
                proc = psutil.Process(pid)
                conns = getattr(proc, "net_connections", None) or proc.connections
                for conn in conns(kind="tcp"):
                    if conn.status == psutil.CONN_LISTEN and conn.laddr:
                        ports.add(int(conn.laddr.port))
            return sorted(ports)
        except Exception:
            return []

    def describe(self, *, tail_lines: int = 0) -> dict[str, Any]:
        info: dict[str, Any] = {
            "id": self.id,
            "status": self.status,
            "pid": self.pid,
            "command": self.command if len(self.command) <= 160 else self.command[:157] + "…",
            "log": _display(self.log_path, self.root),
        }
        if self.cwd != self.root:
            info["cwd"] = _display(self.cwd, self.root)
        if self.running:
            info["uptime_s"] = round(time.time() - self.started_at, 1)
            ports = self.listening_ports()
            if ports:
                info["ports"] = ports
        else:
            info["exit_code"] = self.exit_code
        if tail_lines:
            info["output"] = _tail_text(self.log_path, tail_lines)
        return info


    def snapshot(self) -> dict[str, Any]:
        """Everything the GUI's «Процессы агентов» list shows (``GET /processes``)."""
        running = self.running
        return {
            "id": self.id,
            "chat_id": self.owner or None,
            "command": self.command,
            "cwd": str(self.cwd),
            "workspace": str(self.root),
            "pid": self.pid,
            "status": self.status,
            "running": running,
            "exit_code": None if running else self.exit_code,
            "ports": self.listening_ports() if running else [],
            "started": _iso_time(self.started_at),
            "ended": _iso_time(self.ended_at),
            "uptime_s": round((self.ended_at or time.time()) - self.started_at, 1),
            "last_line": _last_line(self.log_path),
            "log": str(self.log_path),
        }


def _display(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class ProcessManager:
    """Registry of background processes for this Python process (thread-safe)."""

    def __init__(self) -> None:
        self._procs: dict[str, BackgroundProcess] = {}
        self._lock = threading.Lock()
        self._ids = itertools.count(1)

    # ── start ───────────────────────────────────────────────────────────

    def start(
        self,
        argv: list[str],
        *,
        cwd: Path,
        root: Path,
        owner: str = "",
        command: str | None = None,
        env: dict[str, str] | None = None,
    ) -> BackgroundProcess:
        running = [p for p in self.list(owner) if p.running]
        if len(running) >= MAX_RUNNING_PER_CHAT:
            raise RuntimeError(
                f"{len(running)} background processes are already running in this chat; "
                "kill one first (process {\"action\": \"kill\", \"id\": ...})."
            )
        proc_id = f"p{next(self._ids)}"
        prune_process_logs(root, manager=self)
        log_dir = Path(root) / LOG_DIR
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{proc_id}.log"
        log_path.write_bytes(b"")
        full_env = {**os.environ, **(env or {})}
        # Dev servers must not pop up a browser window on the user's screen,
        # and Python servers would block-buffer their output into the pipe.
        full_env.setdefault("BROWSER", "none")
        full_env.setdefault("PYTHONUNBUFFERED", "1")
        popen = subprocess.Popen(
            argv,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=full_env,
            # Own process group: kill reaches the whole tree (npm -> node).
            start_new_session=True,
        )
        proc = BackgroundProcess(
            id=proc_id,
            owner=owner or "",
            command=command or shlex.join(argv),
            cwd=Path(cwd),
            root=Path(root),
            log_path=log_path,
            popen=popen,
        )
        proc.pump = threading.Thread(
            target=self._pump, args=(proc,), name=f"bg-log-{proc_id}", daemon=True
        )
        proc.pump.start()
        with self._lock:
            self._procs[proc_id] = proc
        return proc

    @staticmethod
    def _pump(proc: BackgroundProcess) -> None:
        """Copy the process output into its log file, capping the size.

        Output goes through a pipe rather than straight into the file so that
        a server process that dies without cleanup leaves writers with a
        broken pipe instead of an ever-growing log.
        """
        stream = proc.popen.stdout
        if stream is None:  # pragma: no cover - always piped
            return
        fd = stream.fileno()
        size = 0
        log = None
        try:
            log = proc.log_path.open("ab")
            while True:
                try:
                    chunk = os.read(fd, 65536)
                except OSError:
                    break
                if not chunk:
                    break
                log.write(chunk)
                log.flush()
                size += len(chunk)
                if size > MAX_LOG_BYTES:
                    log.close()
                    size = _trim_log(proc.log_path)
                    log = proc.log_path.open("ab")
        except OSError:
            pass
        finally:
            for handle in (log, stream):
                try:
                    if handle is not None:
                        handle.close()
                except OSError:
                    pass
        try:
            proc.popen.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        proc.poll()

    # ── queries ─────────────────────────────────────────────────────────

    def get(self, proc_id: str | int) -> BackgroundProcess | None:
        key = str(proc_id).strip()
        with self._lock:
            if key in self._procs:
                return self._procs[key]
            if key.isdigit():
                if f"p{key}" in self._procs:
                    return self._procs[f"p{key}"]
                for proc in self._procs.values():
                    if proc.pid == int(key):
                        return proc
        return None

    def list(self, owner: str | None = None) -> list[BackgroundProcess]:
        with self._lock:
            procs = list(self._procs.values())
        if owner is not None:
            procs = [p for p in procs if p.owner == owner]
        for proc in procs:
            proc.poll()
        return procs

    def tail(self, proc_id: str, lines: int = 40) -> str:
        proc = self.get(proc_id)
        return _tail_text(proc.log_path, lines) if proc else ""

    # ── stop ────────────────────────────────────────────────────────────

    def kill(self, proc_id: str, *, grace: float = 3.0) -> BackgroundProcess | None:
        proc = self.get(proc_id)
        if proc is None:
            return None
        self._terminate(proc, grace=grace)
        return proc

    def kill_owner(self, owner: str, *, grace: float = 2.0) -> int:
        return self._kill_many(self.list(owner), grace=grace)

    def kill_all(self, *, grace: float = 2.0) -> int:
        return self._kill_many(self.list(), grace=grace)

    def _kill_many(self, procs: list[BackgroundProcess], *, grace: float) -> int:
        live = [p for p in procs if not p.group_gone]
        threads = [threading.Thread(target=self._terminate, args=(p,), kwargs={"grace": grace}) for p in live]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(grace + 2)
        return sum(1 for p in live if p.killed)

    @staticmethod
    def _terminate(proc: BackgroundProcess, *, grace: float) -> None:
        """SIGTERM the whole process group, then SIGKILL what is left."""
        if proc.group_gone:
            return
        pgid = proc.pid
        was_running = proc.running
        if proc.group_gone:
            return
        if not _group_alive(pgid):
            proc.group_gone = True
            return
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            proc.group_gone = True
            return
        except PermissionError:
            return
        proc.killed = proc.killed or was_running
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            proc.poll()
            if not _group_alive(pgid):
                break
            time.sleep(0.05)
        else:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        try:
            proc.popen.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        proc.poll()
        proc.killed = proc.killed or was_running
        if not _group_alive(pgid):
            proc.group_gone = True


def prune_process_logs(
    root: Path,
    *,
    max_age_days: float = LOG_MAX_AGE_DAYS,
    now: float | None = None,
    manager: ProcessManager | None = None,
) -> int:
    """Delete ``<root>/.codeagents/processes/*.log`` not written to in
    ``max_age_days``, except logs of processes still running here. Logs of
    earlier server sessions are never read again (ids restart at p1)."""
    log_dir = Path(root) / LOG_DIR
    cutoff = (time.time() if now is None else now) - max_age_days * 86_400
    try:
        logs = list(log_dir.glob("*.log"))
    except OSError:
        return 0
    if not logs:
        return 0
    procs = (manager or PROCESS_MANAGER).list()
    live = {p.log_path.resolve() for p in procs if p.running}
    removed = 0
    for path in logs:
        try:
            if path.stat().st_mtime >= cutoff or path.resolve() in live:
                continue
            path.unlink()
        except OSError:
            continue
        removed += 1
    return removed


def _trim_log(path: Path) -> int:
    try:
        data = path.read_bytes()
        keep = data[-(MAX_LOG_BYTES // 2) :]
        cut = keep.find(b"\n")
        if 0 <= cut < 4096:
            keep = keep[cut + 1 :]
        path.write_bytes(b"[... older output trimmed ...]\n" + keep)
        return len(keep)
    except OSError:
        return 0


PROCESS_MANAGER = ProcessManager()
atexit.register(PROCESS_MANAGER.kill_all)


def kill_chat_processes(chat_id: str) -> int:
    """Kill every background process started by ``chat_id``."""
    return PROCESS_MANAGER.kill_owner(chat_id or "")


def kill_all_processes() -> int:
    """Kill every background process (server shutdown)."""
    return PROCESS_MANAGER.kill_all()


# ── ports ──────────────────────────────────────────────────────────────


def _hosts(host: str) -> list[str]:
    host = (host or "localhost").strip().strip("[]")
    if host in {"localhost", "0.0.0.0", "::"}:
        # Dev servers bound to "localhost" may listen on IPv6 only (Vite).
        return ["127.0.0.1", "::1"]
    return [host]


def port_is_open(port: int, host: str = "localhost") -> bool:
    for candidate in _hosts(host):
        try:
            with socket.create_connection((candidate, int(port)), timeout=0.5):
                return True
        except OSError:
            continue
    return False


def wait_for_port(
    port: int,
    *,
    host: str = "localhost",
    timeout: float = 30.0,
    proc: BackgroundProcess | None = None,
) -> dict[str, Any]:
    """Wait until ``host:port`` accepts TCP connections.

    Returns early when ``proc`` (the server expected to open the port) exits.
    """
    started = time.monotonic()
    deadline = started + max(0.0, min(float(timeout), MAX_PORT_WAIT_SECONDS))
    while True:
        if port_is_open(port, host):
            return {"open": True, "port": int(port), "waited_s": round(time.monotonic() - started, 1)}
        if proc is not None and not proc.running:
            return {
                "open": False,
                "port": int(port),
                "error": f"process {proc.id} exited with code {proc.exit_code} before port {port} opened",
            }
        if time.monotonic() >= deadline:
            return {
                "open": False,
                "port": int(port),
                "error": f"nothing is listening on port {port} after {timeout:g}s",
            }
        time.sleep(0.25)


# ── tool handlers ──────────────────────────────────────────────────────


def start_background(
    workspace: Workspace,
    argv: list[str],
    *,
    command: str,
    cwd: Path | None = None,
) -> dict[str, Any]:
    """Start ``argv`` in the background for the current chat (bash hook)."""
    try:
        proc = PROCESS_MANAGER.start(
            argv,
            cwd=cwd or workspace.cwd,
            root=workspace.root,
            owner=workspace.chat_id or "",
            command=command,
        )
    except (OSError, RuntimeError) as exc:
        return {"error": str(exc), "command": command}
    deadline = time.monotonic() + STARTUP_WAIT_SECONDS
    while time.monotonic() < deadline and proc.running:
        time.sleep(0.1)
    if not proc.running and proc.pump is not None:
        proc.pump.join(1.0)  # let the last output reach the log
    info = proc.describe(tail_lines=20)
    if proc.running:
        info["note"] = (
            "Runs in the background until killed or the chat ends. "
            f'Wait for a server: process {{"action": "wait_for_port", "port": N, "id": "{proc.id}"}}; '
            f'then browser_check the http://localhost:N/ page. Logs: process {{"action": "logs", "id": "{proc.id}"}}. '
            f'Stop: process {{"action": "kill", "id": "{proc.id}"}}.'
        )
    elif proc.exit_code:
        info["error"] = f"the background command exited at once with code {proc.exit_code}; see output"
    return info


_ACTIONS = ("list", "logs", "kill", "wait_for_port")


def process_tool(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    action = str(args.get("action") or "list").strip().lower()
    owner = workspace.chat_id or ""
    if action == "list":
        procs = PROCESS_MANAGER.list(owner)
        return {
            "processes": [p.describe(tail_lines=1) for p in procs[-20:]],
            "running": sum(1 for p in procs if p.running),
        }
    if action not in _ACTIONS:
        return {"error": f"unknown action {action!r}; use one of {', '.join(_ACTIONS)}"}
    proc = None
    raw_id = args.get("id")
    if raw_id not in (None, ""):
        proc = PROCESS_MANAGER.get(raw_id)
        # Other chats' processes are not this agent's business.
        if proc is None or proc.owner != owner:
            return {"error": f"no background process {raw_id!r} in this chat", "hint": 'process {"action": "list"}'}
    if action == "wait_for_port":
        try:
            port = int(args.get("port"))
            raw_timeout = args.get("timeout")
            timeout = 30.0 if raw_timeout in (None, "") else float(raw_timeout)
        except (TypeError, ValueError):
            return {"error": "wait_for_port needs port and timeout as integers"}
        result = wait_for_port(port, timeout=timeout, proc=proc)
        if not result["open"] and proc is not None:
            result["process"] = proc.describe(tail_lines=15)
        elif not result["open"]:
            running = [p.describe(tail_lines=3) for p in PROCESS_MANAGER.list(owner) if p.running]
            if running:
                result["processes"] = running[-5:]
            else:
                result["hint"] = 'Start the server first: bash {"command": "...", "background": true}'
        return result
    if proc is None:
        return {"error": f"{action} needs id (from bash background or process list)"}
    if action == "logs":
        lines = max(1, min(int(args.get("lines") or 40), MAX_TAIL_LINES))
        return proc.describe(tail_lines=lines)
    PROCESS_MANAGER.kill(proc.id)
    return proc.describe(tail_lines=5)


PROCESS_SPEC = ToolSpec(
    name="process",
    kind="native",
    permission=Permission.SHELL_SAFE,
    description=(
        "Manage background processes started with bash background=true (dev servers, "
        "watchers). action: list (status, ports, last output line) | logs (tail of the "
        "output; lines=40) | kill (stop it and its children) | wait_for_port (wait until a "
        "server accepts connections on port; timeout=30 s; with id it stops waiting if that "
        "process dies). Processes stop by themselves when the chat ends.\n\n"
        'Example: process {"action": "wait_for_port", "port": 8000, "id": "p1", "timeout": 30}\n'
        'Example: process {"action": "logs", "id": "p1", "lines": 40}\n'
        'Example: process {"action": "kill", "id": "p1"}'
    ),
    params=(
        ParamSpec(name="action", description="list, logs, kill or wait_for_port.", enum=_ACTIONS),
        ParamSpec(name="id", description="Process id from bash background (e.g. p1).", required=False),
        ParamSpec(name="lines", type="integer", description="logs: lines to show (default 40).", required=False),
        ParamSpec(name="port", type="integer", description="wait_for_port: TCP port.", required=False),
        ParamSpec(
            name="timeout",
            type="integer",
            description="wait_for_port: seconds to wait (default 30).",
            required=False,
        ),
    ),
)


def register_process_tools(registry: ToolRegistry, workspace: Workspace) -> None:
    registry.register(PROCESS_SPEC, handler=lambda args: process_tool(workspace, args))


__all__ = [
    "PROCESS_MANAGER",
    "PROCESS_SPEC",
    "BackgroundProcess",
    "ProcessManager",
    "clean_log_text",
    "kill_all_processes",
    "kill_chat_processes",
    "port_is_open",
    "process_tool",
    "register_process_tools",
    "start_background",
    "wait_for_port",
]
