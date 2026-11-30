"""Background processes: bash ``background: true`` + the ``process`` tool."""

from __future__ import annotations

import http.client
import json
import os
import socket
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest

from codeagents.core.orchestrator import AgentCore
from codeagents.core.permissions import PermissionPolicy
from codeagents.core.workspace import Workspace
from codeagents.tools import processes
from codeagents.tools.processes import (
    PROCESS_MANAGER,
    PROCESS_SPEC,
    clean_log_text,
    kill_chat_processes,
    port_is_open,
    process_tool,
    start_background,
    wait_for_port,
)


@pytest.fixture(autouse=True)
def _fast_start(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(processes, "STARTUP_WAIT_SECONDS", 0.3)
    yield
    PROCESS_MANAGER.kill_all(grace=0.5)


def _workspace(tmp_path: Path, chat_id: str | None = None) -> Workspace:
    # PROCESS_MANAGER is process-wide: a fresh chat id per test keeps the
    # processes of earlier tests out of this test's listings.
    ws = Workspace.from_path(tmp_path)
    ws.chat_id = chat_id or f"chat-{uuid.uuid4().hex[:8]}"
    return ws


def _bash(ws: Workspace, command: str) -> dict:
    return start_background(ws, ["/bin/bash", "-c", command], command=command)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still answers kill(0); ask ps for its state.
    import psutil

    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_background_process_runs_logs_and_is_killed(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    started = _bash(ws, "echo ready; sleep 30")
    assert started["status"] == "running", started
    assert started["id"].startswith("p")
    assert started["log"] == f".codeagents/processes/{started['id']}.log"
    assert "ready" in started["output"]
    assert "wait_for_port" in started["note"]

    listed = process_tool(ws, {"action": "list"})
    assert listed["running"] == 1
    assert listed["processes"][0]["id"] == started["id"]
    assert listed["processes"][0]["output"] == "ready"

    logs = process_tool(ws, {"action": "logs", "id": started["id"], "lines": 5})
    assert logs["output"] == "ready"

    killed = process_tool(ws, {"action": "kill", "id": started["id"]})
    assert killed["status"] == "killed"
    assert not _alive(started["pid"])


def test_failing_background_command_reports_exit_and_output(tmp_path: Path) -> None:
    out = _bash(_workspace(tmp_path), "echo 'Error: port in use' >&2; exit 3")
    assert out["status"] == "exited"
    assert out["exit_code"] == 3
    assert "port in use" in out["output"]
    assert "exited at once" in out["error"]


def test_owned_child_stays_visible_after_launcher_exits(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    started = _bash(ws, 'sleep 30 & echo "$!" > child.pid')
    child = int((tmp_path / "child.pid").read_text())
    proc = PROCESS_MANAGER.get(started["id"])
    assert proc is not None and proc.popen.poll() == 0
    assert started["status"] == "running"
    assert child in proc.member_pids()
    assert proc.snapshot()["ended"] is None
    assert process_tool(ws, {"action": "list"})["running"] == 1
    assert process_tool(ws, {"action": "kill", "id": proc.id})["status"] == "killed"
    assert _wait(lambda: not _alive(child))
    assert not proc.member_pids()


def test_kill_reaches_the_whole_process_group(tmp_path: Path) -> None:
    import psutil

    ws = _workspace(tmp_path)
    started = _bash(ws, "sleep 40 & sleep 41 & wait")
    assert _wait(lambda: len(psutil.Process(started["pid"]).children()) == 2)
    children = [c.pid for c in psutil.Process(started["pid"]).children()]
    process_tool(ws, {"action": "kill", "id": started["id"]})
    assert _wait(lambda: not any(_alive(pid) for pid in children))


def test_processes_are_scoped_to_their_chat(tmp_path: Path) -> None:
    mine = _workspace(tmp_path)
    other = _workspace(tmp_path)
    a = _bash(mine, "sleep 30")
    b = _bash(other, "sleep 30")
    assert [p["id"] for p in process_tool(mine, {"action": "list"})["processes"]] == [a["id"]]
    refused = process_tool(mine, {"action": "kill", "id": b["id"]})
    assert "no background process" in refused["error"]
    assert _alive(b["pid"])

    assert kill_chat_processes(other.chat_id) == 1
    assert not _alive(b["pid"]) and _alive(a["pid"])


def test_wait_for_port_open_closed_and_dead_server(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    port = _free_port()
    server = _bash(ws, f"{sys.executable} -m http.server {port} --bind 127.0.0.1")
    opened = process_tool(ws, {"action": "wait_for_port", "port": port, "id": server["id"], "timeout": 15})
    assert opened["open"] is True, opened
    assert port_is_open(port)
    assert _wait(lambda: port in (process_tool(ws, {"action": "list"})["processes"][0].get("ports") or []))

    closed = wait_for_port(_free_port(), timeout=0.5)
    assert closed["open"] is False and "nothing is listening" in closed["error"]

    dead = _bash(ws, "sleep 0.2; exit 1")
    started = time.monotonic()
    result = process_tool(ws, {"action": "wait_for_port", "port": _free_port(), "id": dead["id"], "timeout": 20})
    assert time.monotonic() - started < 5
    assert result["open"] is False and "exited with code 1" in result["error"]
    assert result["process"]["status"] == "exited"


def test_process_tool_argument_errors(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    assert "unknown action" in process_tool(ws, {"action": "restart"})["error"]
    assert "needs id" in process_tool(ws, {"action": "logs"})["error"]
    assert "needs port" in process_tool(ws, {"action": "wait_for_port"})["error"]
    assert "needs port" in process_tool(ws, {"action": "wait_for_port", "port": 1, "timeout": "x"})["error"]
    assert "no background process" in process_tool(ws, {"action": "kill", "id": "p999"})["error"]
    hint = process_tool(ws, {"action": "wait_for_port", "port": _free_port(), "timeout": 0})
    assert hint["open"] is False and "background" in hint["hint"]


def test_log_is_capped_and_cleaned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(processes, "MAX_LOG_BYTES", 20_000)
    ws = _workspace(tmp_path)
    out = _bash(ws, "for i in $(seq 1 3000); do echo line-$i-xxxxxxxxxxxxxxxx; done; sleep 30")
    log = tmp_path / out["log"]
    assert _wait(lambda: "line-3000" in log.read_text())
    assert log.stat().st_size <= 20_000 + 65536
    assert log.read_text().startswith("[... older output trimmed ...]")
    assert clean_log_text("\x1b[32mok\x1b[0m\nload 10%\rload 100%\n") == "ok\nload 100%\n"


def test_running_cap_per_chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(processes, "MAX_RUNNING_PER_CHAT", 1)
    ws = _workspace(tmp_path)
    _bash(ws, "sleep 30")
    second = _bash(ws, "sleep 30")
    assert "already running" in second["error"]


def test_bash_background_through_agent(tmp_path: Path) -> None:
    agent = AgentCore.from_workspace(tmp_path)
    agent.policy = PermissionPolicy(allow_shell_dangerous=True)
    agent.workspace.chat_id = f"chat-{uuid.uuid4().hex[:8]}"
    out = agent.call_tool("bash", {"command": "echo hi; sleep 30", "background": True}).result
    assert out["status"] == "running", out
    assert agent.call_tool("process", {"action": "list"}).result["running"] == 1
    # The rm filter applies to background commands too.
    refused = agent.call_tool("bash", {"command": "rm -rf build", "background": True}).result
    assert "refuses commands containing 'rm'" in refused["error"]
    # Foreground bash is unchanged.
    assert agent.call_tool("bash", {"command": "echo fg"}).result["stdout"] == "fg"
    # The chat's processes end with its agent.
    agent.shutdown()
    assert _wait(lambda: not _alive(out["pid"]))
    assert PROCESS_MANAGER.get(out["id"]).status == "killed"


@pytest.mark.parametrize(("background", "command", "refused"), [
    (True, 'cd build && ./game 2>&1 & echo "PID=$!"', True),
    (True, "./game&", True),
    (True, 'cd build && ./game >game.log 2>&1 & echo "PID=$!"; # started', True),
    (True, "./game & # launched", True),
    (True, "echo start\n./game &\necho done", False),
    (True, "cmd1 & cmd2 & wait", False),
    (True, 'worker & echo "PID=$!"; wait "$!"', False),
    (True, "if [[ -x ./game ]]; then ./game & fi; wait", False),
    (True, "if ready; then worker & fi; exec supervisor", False),
    (True, "{ ./game & echo $!; } >log", True),
    (True, "{ cmd1 & cmd2 & wait; } >log", False),
    (True, "{ worker & echo $!; } >pidfile; run_server", False),
    (True, "for job in a b; do worker \"$job\" & done; wait", False),
    (True, "worker & echo 'PID=$!'", False),
    (True, "build | tee log &", True),
    (True, "cat <<'END'\ngame &\nEND\n./game &", True),
    (True, './game 2>&1 && echo "&" && echo \\&', False),
    (True, "./game &>log && echo ok |& cat # &", False),
    (True, "(( bits & 3 )); ./game", False),
    (True, "bash -c 'worker & wait $!'", False),
    (True, "bash -c './game & echo $!'", True),
    (True, '(./game & echo "PID=$!")', True),
    (True, 'sh -c "echo $variable &"', False),
    (True, '(worker & wait); echo "$(worker & wait)"', False),
    (True, "cat <<'END'\n./game & echo $!\nEND", False),
    (False, 'nohup ./game > /tmp/my.log 2>&1 & echo "PID=$!"', True),
    (False, 'nohup ./game >/tmp/my.log 2>&1 &', True),
    (False, './game & echo "$!"', True),
    (False, 'cmd & wait $!', False),
    (False, 'cmd & echo "PID=$!"; wait $!', False),
    (False, 'cmd & echo \'PID=$!\'', False),
    (False, "cmd & echo PID=\"$!\";", True),
    (False, "cmd | tee log &", False),
    (False, 'prepare && ./game & echo "PID=$!"', False),
    (False, 'cmd "$(prepare)" & echo "PID=$!"', False),
    (False, 'cmd & echo "PID=$!" >pidfile', False),
    (False, "bash -c 'worker & wait $!'", False),
])
def test_bash_detached_launch(tmp_path, monkeypatch, background, command, refused):
    from unittest.mock import Mock

    from codeagents.tools import shell

    ws = _workspace(tmp_path)
    spawn = Mock(return_value={"id": "p1"})
    run = Mock(return_value={"exit_code": 0})
    monkeypatch.setattr(processes, "start_background", spawn)
    monkeypatch.setattr(shell, "_run", run)
    result = shell.dangerous_shell(ws, {"command": command, "background": background, "sandbox": False})
    if refused:
        assert 'bash(command="./game", background=true)' in result["error"]
        assert 'screenshot(process_id="p1")' in result["error"]
        spawn.assert_not_called()
        run.assert_not_called()
    elif background:
        spawn.assert_called_once_with(ws, ["/bin/bash", "-c", command], command=command, cwd=ws.cwd)
    else:
        run.assert_called_once()
        assert run.call_args.args[0][-1].startswith(command + "\n")


def test_deleting_a_chat_kills_its_processes(tmp_path: Path) -> None:
    from codeagents.core.runtime.service import LocalModelService
    from codeagents.observability.request_log import ServiceRequestLogger
    from codeagents.stores.chat import ChatStore
    from codeagents.surfaces.http.server import AgentRequestHandler, ReusableThreadingHTTPServer

    agent = AgentCore.from_workspace(tmp_path)

    class H(AgentRequestHandler):
        pass

    H.agent = agent
    H.model_service = LocalModelService()
    H.chat_store = ChatStore(agent.workspace.root)
    H.request_logger = ServiceRequestLogger()
    H.allowed_cors_origins = frozenset()
    server = ReusableThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def request(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        conn = http.client.HTTPConnection(*server.server_address[:2], timeout=5)
        conn.request(method, path, body=json.dumps(body).encode() if body else None,
                     headers={"Content-Type": "application/json"} if body else {})
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        return resp.status, json.loads(raw) if raw else {}

    try:
        _, created = request("POST", "/chats", {"title": "dev server"})
        chat_id = created["chat"]["id"]
        proc = _bash(_workspace(tmp_path, chat_id), "sleep 30")
        keep = _bash(_workspace(tmp_path), "sleep 30")
        status, _ = request("DELETE", f"/chats/{chat_id}")
        assert status == 200
        assert _wait(lambda: not _alive(proc["pid"]))
        assert _alive(keep["pid"])
    finally:
        server.shutdown()
        server.server_close()


def test_process_spec_examples_match_params() -> None:
    import re

    declared = {p.name for p in PROCESS_SPEC.params}
    used: set[str] = set()
    for raw in re.findall(r"Example:\s*process\s*(\{[^\n]*\})", PROCESS_SPEC.description):
        args = json.loads(raw)
        assert set(args) <= declared and "action" in args
        used |= set(args)
    assert used == declared


def test_process_and_bash_background_are_exposed_in_agent_mode(tmp_path: Path) -> None:
    from codeagents.core.modes import whitelist_for

    assert whitelist_for("agent") is None
    assert "process" not in whitelist_for("ask")
    agent = AgentCore.from_workspace(tmp_path)
    bash = agent.tools.get("bash")
    assert "background" in {p.name for p in bash.params}
    assert '"background": true' in bash.description
