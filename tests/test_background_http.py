"""HTTP API of the «Фоновые задачи» panel: /jobs* and /processes*.

Real jobs (short shell commands under ``codeagents jobs exec``) and real
background processes; only ``launchctl`` is replaced, because loading the
agent for real would replace the user's own scheduler.
"""

from __future__ import annotations

import functools
import http.client
import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from codeagents.core.orchestrator import AgentCore
from codeagents.core.runtime.service import LocalModelService
from codeagents.jobs import launchd
from codeagents.observability.request_log import ServiceRequestLogger
from codeagents.stores.chat import ChatStore
from codeagents.surfaces.http.server import AgentRequestHandler, ReusableThreadingHTTPServer
from codeagents.tools import NATIVE_TOOL_SPECS
from codeagents.tools.processes import PROCESS_MANAGER, wait_for_port

TOKEN = "bg-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
SEED = """\
[[job]]
name = "fetch"
description = "Fetch things"
command = "echo fetch"
every = "30m"
enabled = false
"""


@pytest.fixture()
def server(tmp_path: Path, monkeypatch):
    seed = tmp_path / "registry-jobs.toml"
    seed.write_text(SEED, encoding="utf-8")
    monkeypatch.setenv("CODEAGENTS_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("CODEAGENTS_JOBS_SEED", str(seed))
    monkeypatch.delenv("CODEAGENTS_JOBS_FILE", raising=False)
    (tmp_path / "ws").mkdir()
    agent = AgentCore.from_workspace(tmp_path / "ws")

    class H(AgentRequestHandler):
        pass

    H.agent = agent
    H.model_service = LocalModelService()
    H.chat_store = ChatStore(agent.workspace.root)
    H.request_logger = ServiceRequestLogger(path=tmp_path / "requests.jsonl")
    H.allowed_cors_origins = frozenset()
    H.api_token = TOKEN
    srv = ReusableThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, H, tmp_path
    srv.shutdown()
    srv.server_close()
    PROCESS_MANAGER.kill_all(grace=0.5)


def _call(srv, method: str, path: str, body: dict | None = None, *, auth: bool = True):
    host, port = srv.server_address[:2]
    conn = http.client.HTTPConnection(host, port, timeout=30)
    data = json.dumps(body).encode() if body is not None else (b"{}" if method in {"POST", "PATCH"} else None)
    headers = {"Content-Type": "application/json", **(AUTH if auth else {})}
    conn.request(method, path, body=data, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8")
    conn.close()
    return resp.status, json.loads(raw) if raw else {}


def _wait(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_every_endpoint_needs_the_token(server) -> None:
    srv, _, _ = server
    for method, path in (
        ("GET", "/jobs"),
        ("POST", "/jobs"),
        ("PATCH", "/jobs/fetch"),
        ("DELETE", "/jobs/fetch"),
        ("POST", "/jobs/fetch/run"),
        ("POST", "/jobs/fetch/stop"),
        ("GET", "/jobs/fetch/log"),
        ("GET", "/jobs/scheduler"),
        ("POST", "/jobs/scheduler"),
        ("GET", "/processes"),
        ("GET", "/processes/p1/log"),
        ("POST", "/processes/p1/kill"),
    ):
        status, body = _call(srv, method, path, {"installed": False}, auth=False)
        assert (status, body["error"]) == (401, "unauthorized"), (method, path)
    # Nothing changed behind the 401s.
    status, body = _call(srv, "GET", "/jobs")
    assert status == 200 and [j["name"] for j in body["jobs"]] == ["fetch"]


def test_jobs_crud_and_errors(server) -> None:
    srv, _, tmp_path = server
    status, body = _call(srv, "GET", "/jobs")
    assert status == 200 and body["running"] == 0
    # Seeded into the user's data dir; the news feed's fields are still there.
    assert body["file"] == str(tmp_path / "jobs" / "jobs.toml")
    fetch = body["jobs"][0]
    assert fetch["schedule"] == "every 30m" and fetch["status"] == "off"
    assert {"installed", "loaded", "plist"} <= set(body["launchd"])

    spec = {"name": "digest", "description": "Утренний дайджест", "command": "echo hi",
            "cron": "30 7 * * *", "timeout": "15m"}
    status, body = _call(srv, "POST", "/jobs", spec)
    assert status == 201 and body["job"]["cron"] == "30 7 * * *"
    assert body["job"]["status"] == "never" and body["job"]["next_run"]
    status, body = _call(srv, "POST", "/jobs", spec)
    assert status == 409 and body == {"error": "job_exists", "field": "name",
                                      "message": "a job named 'digest' already exists"}
    status, body = _call(srv, "POST", "/jobs", {**spec, "name": "bad name"})
    assert status == 400 and body["error"] == "invalid_job" and body["field"] == "name"
    status, body = _call(srv, "POST", "/jobs", {**spec, "name": "x", "cron": "99 * * * *"})
    assert status == 400 and body["field"] == "cron" and "out of range" in body["message"]

    status, body = _call(srv, "PATCH", "/jobs/digest", {"enabled": False, "every": "2h",
                                                        "cron": None})
    assert status == 200 and body["job"]["status"] == "off" and body["job"]["every"] == "2h"
    status, body = _call(srv, "PATCH", "/jobs/digest", {"timeout": "soon"})
    assert status == 400 and body["field"] == "timeout"
    status, body = _call(srv, "PATCH", "/jobs/nope", {"enabled": True})
    assert status == 404 and body["error"] == "job_not_found"
    status, body = _call(srv, "PATCH", "/jobs/digest", {})
    assert status == 400

    status, body = _call(srv, "DELETE", "/jobs/digest")
    assert status == 200 and body == {"deleted": "digest"}
    assert _call(srv, "DELETE", "/jobs/digest")[0] == 404
    assert [j["name"] for j in _call(srv, "GET", "/jobs")[1]["jobs"]] == ["fetch"]


def test_run_log_stop_over_http(server) -> None:
    srv, _, _ = server
    _call(srv, "POST", "/jobs", {"name": "sleepy", "command": "echo started-$CODEAGENTS_JOB; sleep 30",
                                 "every": "1h"})
    status, body = _call(srv, "POST", "/jobs/sleepy/run")
    assert status == 200 and body["pid"] > 0 and body["job"]["running"] is True
    status, body = _call(srv, "POST", "/jobs/sleepy/run")
    assert status == 409 and body["error"] == "job_running"
    status, body = _call(srv, "DELETE", "/jobs/sleepy")
    assert status == 409 and body["error"] == "job_running"
    status, body = _call(srv, "GET", "/jobs")
    assert body["running"] == 1
    row = next(j for j in body["jobs"] if j["name"] == "sleepy")
    assert row["status"] == "running" and row["pid"] and row["running_since"]

    assert _wait(lambda: "started-sleepy" in _call(srv, "GET", "/jobs/sleepy/log?lines=5")[1]["log"])
    status, body = _call(srv, "GET", "/jobs/sleepy/log?lines=5")
    assert status == 200 and body["running"] is True and body["path"].endswith("sleepy.log")
    assert _call(srv, "GET", "/jobs/sleepy/log?lines=x")[0] == 400
    assert _call(srv, "GET", "/jobs/nope/log")[0] == 404

    status, body = _call(srv, "POST", "/jobs/sleepy/stop")
    assert status == 200 and body["stopped"] is True
    assert body["job"]["status"] == "stopped" and body["job"]["running"] is False
    status, body = _call(srv, "POST", "/jobs/sleepy/stop")
    assert status == 409 and body["error"] == "job_not_running"
    assert _call(srv, "DELETE", "/jobs/sleepy")[0] == 200


def test_scheduler_toggle(server, monkeypatch) -> None:
    srv, _, tmp_path = server
    calls: list[list[str]] = []

    def fake_launchctl(argv, **kw):
        calls.append(argv)
        loaded = (tmp_path / "LaunchAgents" / f"{launchd.LABEL}.plist").exists()
        return subprocess.CompletedProcess(argv, 0 if argv[1] != "print" or loaded else 113, "", "")

    agents = tmp_path / "LaunchAgents"
    monkeypatch.setattr(launchd.sys, "platform", "darwin")
    for name in ("install", "uninstall", "agent_status"):
        monkeypatch.setattr(launchd, name, functools.partial(getattr(launchd, name),
                                                             directory=agents, run=fake_launchctl))
    status, body = _call(srv, "GET", "/jobs/scheduler")
    assert status == 200 and body["installed"] is False and body["loaded"] is False
    status, body = _call(srv, "POST", "/jobs/scheduler", {"installed": True})
    assert status == 200 and body["installed"] and body["loaded"] and body["interval"] == 900
    assert ["launchctl", "bootstrap"] in [c[:2] for c in calls]
    assert (agents / f"{launchd.LABEL}.plist").exists()
    status, body = _call(srv, "POST", "/jobs/scheduler", {"installed": True, "interval": 600})
    assert body["interval"] == 600
    status, body = _call(srv, "POST", "/jobs/scheduler", {"installed": False})
    assert status == 200 and body["installed"] is False
    assert _call(srv, "POST", "/jobs/scheduler", {"installed": "yes"})[0] == 400
    assert _call(srv, "POST", "/jobs/scheduler", {"installed": True, "interval": 5})[0] == 400


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_processes_list_log_and_kill(server) -> None:
    srv, handler, tmp_path = server
    chat = handler.chat_store.create(title="Dev server chat")
    port = _free_port()
    web = PROCESS_MANAGER.start(
        [sys.executable, "-u", "-m", "http.server", str(port), "--bind", "127.0.0.1"],
        cwd=tmp_path, root=tmp_path, owner=chat.id, command=f"python -m http.server {port}",
    )
    echo = PROCESS_MANAGER.start(["/bin/sh", "-c", "echo first; echo hello-proc; sleep 30"],
                                 cwd=tmp_path, root=tmp_path, owner="", command="echo; sleep")
    assert wait_for_port(port, timeout=10, proc=web)["open"]

    def rows() -> dict[str, dict]:
        return {r["id"]: r for r in _call(srv, "GET", "/processes")[1]["processes"]}

    assert _wait(lambda: rows()[echo.id]["last_line"] == "hello-proc")
    listed = rows()
    row = listed[web.id]
    assert row["chat_id"] == chat.id and row["chat_title"] == "Dev server chat"
    assert row["status"] == "running" and row["running"] and row["pid"] == web.pid
    assert row["ports"] == [port] and row["command"] == f"python -m http.server {port}"
    assert row["cwd"] == str(tmp_path) and row["started"] and row["exit_code"] is None
    assert listed[echo.id]["chat_id"] is None and listed[echo.id]["chat_title"] is None
    body = _call(srv, "GET", "/processes")[1]
    assert body["running"] >= 2

    status, body = _call(srv, "GET", f"/processes/{echo.id}/log?lines=1")
    assert status == 200 and body["log"] == "hello-proc" and body["running"] is True
    status, body = _call(srv, "GET", f"/processes/{echo.id}/log")
    assert body["log"] == "first\nhello-proc"
    assert _call(srv, "GET", "/processes/p999999/log")[0] == 404

    status, body = _call(srv, "POST", f"/processes/{web.id}/kill")
    assert status == 200 and body["process"]["status"] == "killed"
    assert body["process"]["ports"] == [] and not web.running
    assert _wait(lambda: not _port_open(port), 5)
    status, body = _call(srv, "POST", "/processes/p999999/kill")
    assert status == 404 and body["error"] == "process_not_found"
    # Exited / killed processes stay listed, below the running ones.
    order = [r["id"] for r in _call(srv, "GET", "/processes")[1]["processes"]]
    assert order.index(echo.id) < order.index(web.id)


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            return True
    except OSError:
        return False


def test_agents_get_no_job_tools() -> None:
    names = {spec.name for spec in NATIVE_TOOL_SPECS}
    assert not {n for n in names if "job" in n or "schedul" in n}
