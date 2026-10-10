"""chg-net: API token on the local HTTP API."""

from __future__ import annotations

import http.client
import json
import os
import stat
import threading
import time
from pathlib import Path

import pytest

from codeagents.core.orchestrator import AgentCore
from codeagents.core.runtime.service import LocalModelService
from codeagents.observability.request_log import ServiceRequestLogger
from codeagents.stores.chat import ChatStore
from codeagents.surfaces.http import auth
from codeagents.surfaces.http.server import AgentRequestHandler, ReusableThreadingHTTPServer

TOKEN = "test-token-123"


@pytest.fixture
def server(tmp_path: Path):
    agent = AgentCore.from_workspace(tmp_path)
    gui = tmp_path / "gui"
    gui.mkdir()
    (gui / "index.html").write_text(
        "<!doctype html><html><head><title>x</title></head><body></body></html>",
        encoding="utf-8",
    )
    (gui / "app.js").write_text("console.log(1)", encoding="utf-8")

    class H(AgentRequestHandler):
        pass

    H.agent = agent
    H.model_service = LocalModelService()
    H.chat_store = ChatStore(agent.workspace.root)
    H.request_logger = ServiceRequestLogger(tmp_path / "requests.jsonl")
    H.allowed_cors_origins = frozenset({"http://localhost:5173"})
    H.gui_static_dir = gui.resolve()
    H.api_token = TOKEN
    srv = ReusableThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.05)
    yield srv
    srv.shutdown()
    srv.server_close()


def _req(srv, method: str, path: str, headers: dict[str, str] | None = None, body: dict | None = None):
    host, port = srv.server_address[:2]
    conn = http.client.HTTPConnection(host, port, timeout=5)
    data = json.dumps(body).encode() if body is not None else None
    hdrs = dict(headers or {})
    if data is not None:
        hdrs.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=data, headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp, raw


def test_health_and_ui_are_public(server) -> None:
    resp, raw = _req(server, "GET", "/health")
    assert resp.status == 200 and json.loads(raw)["ok"] is True
    resp, _ = _req(server, "GET", "/ui/app.js")
    assert resp.status == 200


def test_other_endpoints_need_the_token(server) -> None:
    for method, path, body in (
        ("GET", "/chats", None),
        ("GET", "/version", None),
        ("GET", "/models", None),
        ("POST", "/chats", {"title": "x"}),
        ("POST", "/chat/confirm", {"decision_id": "x", "approved": True}),
        ("POST", "/tool", {"name": "bash", "arguments": {"command": "id"}}),
        ("DELETE", "/chats/abc", None),
        ("GET", "/news/status", None),
        ("GET", "/jobs", None),
        ("POST", "/news/fetch", {}),
        ("GET", "/some/future/endpoint", None),
    ):
        resp, raw = _req(server, method, path, body=body)
        assert resp.status == 401, (method, path)
        assert json.loads(raw)["error"] == "unauthorized"
    resp, _ = _req(server, "GET", "/chats", {"Authorization": "Bearer wrong"})
    assert resp.status == 401


def test_preview_files_use_their_own_url_token(server, tmp_path: Path) -> None:
    from codeagents.surfaces.http.preview import TOKENS

    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("<h1>game</h1>", encoding="utf-8")
    preview = TOKENS.issue(site)
    # The sandboxed iframe sends neither a header nor a cookie (Origin: null).
    resp, raw = _req(server, "GET", f"/preview/{preview}/index.html", {"Origin": "null"})
    assert resp.status == 200 and b"game" in raw
    resp, _ = _req(server, "GET", "/preview/not-a-token/index.html")
    assert resp.status == 404
    # Minting a preview URL still needs the API token; so does any non-GET.
    resp, _ = _req(server, "GET", "/chats/abc/preview")
    assert resp.status == 401
    resp, _ = _req(server, "POST", f"/preview/{preview}/index.html", body={})
    assert resp.status == 401


def test_token_accepted_via_header_cookie_or_get_query(server) -> None:
    for headers in (
        {"Authorization": f"Bearer {TOKEN}"},
        {"X-CodeAgents-Token": TOKEN},
        {"Cookie": f"other=1; {auth.COOKIE}={TOKEN}"},
    ):
        resp, _ = _req(server, "GET", "/chats", headers)
        assert resp.status == 200, headers
    resp, _ = _req(server, "GET", f"/chats?token={TOKEN}")
    assert resp.status == 200
    # ?token= only on GET (media URLs), never for state changes.
    resp, _ = _req(server, "POST", f"/chats?token={TOKEN}", body={"title": "x"})
    assert resp.status == 401


def test_ui_shell_hands_the_token_to_local_clients(server) -> None:
    resp, raw = _req(server, "GET", "/ui/")
    assert resp.status == 200
    html = raw.decode()
    assert f'<meta name="{auth.META_NAME}" content="{TOKEN}">' in html
    assert html.index(auth.META_NAME) < html.index("<title>")
    cookie = resp.getheader("Set-Cookie") or ""
    assert f"{auth.COOKIE}={TOKEN}" in cookie
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
    assert resp.getheader("Cache-Control") == "no-store"
    # Static assets carry nothing.
    resp, raw = _req(server, "GET", "/ui/app.js")
    assert TOKEN.encode() not in raw and resp.getheader("Set-Cookie") is None


def test_ui_shell_withholds_the_token_from_remote_clients(server, monkeypatch) -> None:
    monkeypatch.setattr(auth, "is_loopback_client", lambda address: False)
    resp, raw = _req(server, "GET", "/ui/")
    assert resp.status == 200
    assert TOKEN.encode() not in raw and resp.getheader("Set-Cookie") is None


def test_preflight_allows_auth_headers(server) -> None:
    resp, _ = _req(
        server,
        "OPTIONS",
        "/chats",
        {"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )
    assert resp.status == 204
    allowed = resp.getheader("Access-Control-Allow-Headers") or ""
    assert "Authorization" in allowed and auth.HEADER in allowed


def test_host_and_origin_checks_still_come_first(server) -> None:
    resp, raw = _req(server, "GET", "/chats", {"Host": "evil.example", "Authorization": f"Bearer {TOKEN}"})
    assert resp.status == 403 and json.loads(raw)["error"] == "host_not_allowed"


def test_token_is_not_logged(server, tmp_path: Path) -> None:
    _req(server, "GET", f"/chats?token={TOKEN}")
    log_path = tmp_path / "requests.jsonl"
    deadline = time.monotonic() + 3
    # The handler logs right after sending the response.
    while time.monotonic() < deadline and "redacted" not in (
        log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    ):
        time.sleep(0.02)
    log = log_path.read_text(encoding="utf-8")
    assert TOKEN not in log and "token=<redacted>" in log


def test_token_file_is_created_once_with_0600(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(auth.TOKEN_ENV, raising=False)
    path = tmp_path / "home" / ".codeagents" / "api_token"
    monkeypatch.setenv(auth.TOKEN_FILE_ENV, str(path))
    first = auth.load_or_create_token()
    assert len(first) >= 32
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert auth.load_or_create_token() == first
    os.chmod(path, 0o644)
    assert auth.load_or_create_token() == first
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_env_overrides_and_disable(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv(auth.TOKEN_FILE_ENV, str(tmp_path / "t"))
    monkeypatch.setenv(auth.TOKEN_ENV, "from-env")
    assert auth.server_token() == "from-env"
    assert not (tmp_path / "t").exists()
    monkeypatch.setenv(auth.DISABLED_ENV, "1")
    assert auth.server_token() is None


def test_presented_token_parsing() -> None:
    assert auth.presented_token({"Authorization": "bearer abc"}, "/x", "GET") == "abc"
    assert auth.presented_token({}, "/x?a=1&token=q", "GET") == "q"
    assert auth.presented_token({}, "/x?token=q", "POST") is None
    assert auth.redact_token("/a?x=1&token=secret&y=2") == "/a?x=1&token=<redacted>&y=2"
    assert auth.is_public_path("/health?x=1") and auth.is_public_path("/ui/assets/a.js")
    assert not auth.is_public_path("/healthz") and not auth.is_public_path("/uix")
