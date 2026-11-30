"""CORS for browser GUI clients; CLI clients do not send ``Origin``."""

from __future__ import annotations

import http.client
import json
import threading
import time
from pathlib import Path

import pytest

from codeagents.core.orchestrator import AgentCore
from codeagents.stores.chat import ChatStore
from codeagents.core.runtime.service import LocalModelService
from codeagents.observability.request_log import ServiceRequestLogger
from codeagents.surfaces.http.server import AgentRequestHandler, ReusableThreadingHTTPServer, cors_origins_from_env


def test_cors_origins_from_env_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODEAGENTS_CORS_ORIGINS", "")
    assert cors_origins_from_env() == frozenset()


def test_cors_origins_from_env_custom(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "CODEAGENTS_CORS_ORIGINS",
        "http://a.example, http://b.example ",
    )
    assert cors_origins_from_env() == frozenset(
        {"http://a.example", "http://b.example"}
    )


def _start_test_server(tmp_path: Path, *, allowed: frozenset[str]) -> ReusableThreadingHTTPServer:
    agent = AgentCore.from_workspace(tmp_path)

    class H(AgentRequestHandler):
        pass

    H.agent = agent
    H.model_service = LocalModelService()
    H.chat_store = ChatStore(agent.workspace.root)
    H.request_logger = ServiceRequestLogger()
    H.allowed_cors_origins = allowed

    server = ReusableThreadingHTTPServer(("127.0.0.1", 0), H)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.05)
    return server


def test_options_preflight_sets_cors_headers(tmp_path: Path) -> None:
    origin = "http://localhost:5173"
    server = _start_test_server(tmp_path, allowed=frozenset({origin}))
    try:
        host, port = server.server_address[:2]
        conn = http.client.HTTPConnection(host, port, timeout=5)
        conn.request(
            "OPTIONS",
            "/health",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
            },
        )
        r = conn.getresponse()
        assert r.status == 204
        assert r.getheader("Access-Control-Allow-Origin") == origin
        assert "GET" in (r.getheader("Access-Control-Allow-Methods") or "")
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_get_health_reflects_origin_only_when_allowed(tmp_path: Path) -> None:
    allowed = "http://localhost:5173"
    server = _start_test_server(tmp_path, allowed=frozenset({allowed}))
    try:
        host, port = server.server_address[:2]
        conn = http.client.HTTPConnection(host, port, timeout=5)
        conn.request("GET", "/health", headers={"Origin": allowed})
        r = conn.getresponse()
        body = r.read()
        assert r.status == 200
        assert json.loads(body)["ok"] is True
        assert r.getheader("Access-Control-Allow-Origin") == allowed
        conn.close()

        # Foreign origins are refused outright (and never get CORS headers).
        conn2 = http.client.HTTPConnection(host, port, timeout=5)
        conn2.request("GET", "/health", headers={"Origin": "http://evil.test"})
        r2 = conn2.getresponse()
        r2.read()
        assert r2.status == 403
        assert r2.getheader("Access-Control-Allow-Origin") is None
        conn2.close()
    finally:
        server.shutdown()
        server.server_close()


def test_rejects_dns_rebinding_host_and_simple_csrf_bodies(tmp_path: Path) -> None:
    server = _start_test_server(tmp_path, allowed=frozenset())
    try:
        host, port = server.server_address[:2]
        # DNS rebinding: the page's own (attacker) hostname arrives in Host.
        conn = http.client.HTTPConnection(host, port, timeout=5)
        conn.request("GET", "/health", headers={"Host": f"evil.test:{port}"})
        r = conn.getresponse()
        r.read()
        assert r.status == 403
        conn.close()

        # Same-origin GUI requests keep working.
        conn = http.client.HTTPConnection(host, port, timeout=5)
        conn.request("GET", "/health", headers={"Origin": f"http://127.0.0.1:{port}"})
        r = conn.getresponse()
        r.read()
        assert r.status == 200
        conn.close()

        # A cross-site form/text POST needs no preflight — refuse it.
        conn = http.client.HTTPConnection(host, port, timeout=5)
        conn.request(
            "POST",
            "/tool",
            body='{"name": "ls", "arguments": {}}',
            headers={"Content-Type": "text/plain"},
        )
        r = conn.getresponse()
        r.read()
        assert r.status == 415
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def _start_light_server(tmp_path: Path, bind: str) -> ReusableThreadingHTTPServer:
    from types import SimpleNamespace

    from codeagents.core.workspace import Workspace

    class H(AgentRequestHandler):
        pass

    H.agent = SimpleNamespace(workspace=Workspace.from_path(tmp_path))  # type: ignore[assignment]
    H.chat_store = ChatStore(root=tmp_path / "chats")
    H.request_logger = ServiceRequestLogger(tmp_path / "requests.jsonl")
    H.allowed_cors_origins = frozenset()
    server = ReusableThreadingHTTPServer((bind, 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _status(
    port: int, method: str, path: str, headers: dict[str, str], body: str | None = None
) -> int:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    for key, value in headers.items():
        conn.putheader(key, value)
    data = body.encode() if body is not None else None
    if data is not None:
        conn.putheader("Content-Length", str(len(data)))
    conn.endheaders(data)
    resp = conn.getresponse()
    resp.read()
    conn.close()
    return resp.status


def test_same_origin_through_a_forwarded_port_is_allowed(tmp_path: Path) -> None:
    # VS Code Remote-SSH asExternalUri: the GUI iframe is served (and talks
    # to us) as http://localhost:<forwarded port>, not our own port.
    server = _start_light_server(tmp_path, "127.0.0.1")
    try:
        port = server.server_address[1]
        fwd = port + 7
        body = json.dumps({"title": "t"})

        def post(host: str, origin: str) -> int:
            headers = {"Host": host, "Origin": origin, "Content-Type": "application/json"}
            return _status(port, "POST", "/chats", headers, body)

        assert post(f"localhost:{fwd}", f"http://localhost:{fwd}") == 200
        assert post(f"127.0.0.1:{fwd}", f"http://127.0.0.1:{fwd}") == 200
        # Still refused: another local port's page, foreign or rebinding origins.
        assert post(f"localhost:{fwd}", f"http://localhost:{fwd + 1}") == 403
        assert post(f"localhost:{fwd}", "https://evil.example") == 403
        assert post(f"evil.example:{port}", f"http://evil.example:{port}") == 403
        assert post(f"localhost:{fwd}", f"ftp://localhost:{fwd}") == 403
    finally:
        server.shutdown()
        server.server_close()


def test_wildcard_bind_still_refuses_rebinding_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CODEAGENTS_ALLOWED_HOSTS", raising=False)
    server = _start_light_server(tmp_path, "0.0.0.0")
    try:
        port = server.server_address[1]
        assert _status(port, "GET", "/chats", {"Host": f"evil.example:{port}"}) == 403
        assert _status(port, "GET", "/chats", {"Host": f"192.168.1.5:{port}"}) == 403
        assert _status(port, "GET", "/chats", {"Host": f"127.0.0.1:{port}"}) == 200
        assert _status(port, "GET", "/chats", {"Host": f"localhost:{port}"}) == 200

        # LAN access is opt-in, and then the GUI's same-origin POSTs work.
        monkeypatch.setenv("CODEAGENTS_ALLOWED_HOSTS", "192.168.1.5")
        lan = {
            "Host": f"192.168.1.5:{port}",
            "Origin": f"http://192.168.1.5:{port}",
            "Content-Type": "application/json",
        }
        assert _status(port, "GET", "/chats", {"Host": f"192.168.1.5:{port}"}) == 200
        assert _status(port, "POST", "/chats", lan, json.dumps({"title": "t"})) == 200
        assert _status(port, "GET", "/chats", {"Host": f"evil.example:{port}"}) == 403
    finally:
        server.shutdown()
        server.server_close()
