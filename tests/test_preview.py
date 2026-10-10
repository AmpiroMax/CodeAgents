"""Workspace page preview: page discovery, change stamp, and the strictly
workspace-scoped, sandboxed file endpoint."""

from __future__ import annotations

import http.client
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from codeagents.core.workspace import Workspace
from codeagents.surfaces.http.preview import (
    PreviewPathError,
    change_stamp,
    html_candidates,
    pick_page,
    preview_csp,
    resolve_in_root,
    safe_relpath,
)


def test_safe_relpath_refuses_traversal_and_hidden() -> None:
    assert safe_relpath("/game/index.html") == "game/index.html"
    assert safe_relpath("a/./b%20c.js") == "a/b c.js"
    for bad in ("../x", "a/../../x", "%2e%2e/x", ".env", "a/.git/config", ".codeagents/x"):
        with pytest.raises(PreviewPathError):
            safe_relpath(bad)


def test_resolve_in_root_refuses_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("s")
    (root / "link.txt").symlink_to(secret)
    with pytest.raises(PreviewPathError):
        resolve_in_root(root, "link.txt")
    (root / "ok.txt").write_text("ok")
    assert resolve_in_root(root, "ok.txt") == (root / "ok.txt").resolve()


def test_pick_page_order(tmp_path: Path) -> None:
    (tmp_path / "game").mkdir()
    (tmp_path / "game" / "index.html").write_text("g")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "report.html").write_text("r")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "junk.html").write_text("j")
    os.utime(tmp_path / "docs" / "report.html", (time.time() + 5, time.time() + 5))
    # Newest html when there is no index.html in cwd/root.
    assert pick_page(tmp_path, None) == "docs/report.html"
    # The chat's directory wins.
    assert pick_page(tmp_path, None, cwd=tmp_path / "game") == "game/index.html"
    # Root index.html beats the newest file.
    (tmp_path / "index.html").write_text("root")
    assert pick_page(tmp_path, None) == "index.html"
    # Explicit choice; a directory means its index.html.
    assert pick_page(tmp_path, "game") == "game/index.html"
    with pytest.raises(PreviewPathError):
        pick_page(tmp_path, "missing.html")
    # The agent's paths: relative to its directory, or absolute in the workspace.
    assert pick_page(tmp_path, "report.html", cwd=tmp_path / "docs") == "docs/report.html"
    assert pick_page(tmp_path, str(tmp_path / "game" / "index.html")) == "game/index.html"
    with pytest.raises(PreviewPathError):
        pick_page(tmp_path, str(tmp_path.parent))
    assert pick_page(tmp_path, "../game/index.html", cwd=tmp_path / "docs") == "game/index.html"
    with pytest.raises(PreviewPathError):
        pick_page(tmp_path, "../../x.html", cwd=tmp_path / "docs")
    with pytest.raises(PreviewPathError):
        pick_page(tmp_path, "../.env", cwd=tmp_path / "docs")
    assert "node_modules/junk.html" not in html_candidates(tmp_path)


def test_change_stamp_moves_when_folder_changes(tmp_path: Path) -> None:
    (tmp_path / "game").mkdir()
    page = tmp_path / "game" / "index.html"
    page.write_text("v1")
    before = change_stamp(tmp_path, "game/index.html")
    script = tmp_path / "game" / "app.js"
    script.write_text("x")
    os.utime(script, (before + 10, before + 10))
    assert change_stamp(tmp_path, "game/index.html") > before


def test_csp_sandboxes_and_blocks_foreign_connections() -> None:
    csp = preview_csp("http://127.0.0.1:8765", "frame-ancestors 'self'")
    assert csp.startswith("sandbox allow-scripts")
    assert "allow-same-origin" not in csp
    assert "connect-src 'self' http://127.0.0.1:8765;" in csp
    assert "object-src 'none'" in csp and "frame-ancestors 'self'" in csp


# ── HTTP ─────────────────────────────────────────────────────────────────


@pytest.fixture
def server(tmp_path: Path):
    from codeagents.observability.request_log import ServiceRequestLogger
    from codeagents.stores.chat import ChatStore
    from codeagents.stores.projects import ProjectStore
    from codeagents.surfaces.http.runs import AgentPool, EventBus, RunManager
    from codeagents.surfaces.http.server import AgentRequestHandler, ReusableThreadingHTTPServer

    root = tmp_path / "proj"
    (root / "game").mkdir(parents=True)
    (root / "game" / "index.html").write_text("<script type=module src=app.js></script>")
    (root / "game" / "app.js").write_text("console.log(1)")
    (root / ".env").write_text("SECRET=1")
    (tmp_path / "outside.txt").write_text("nope")
    store = ChatStore(root=tmp_path / "chats")
    projects = ProjectStore(tmp_path / "projects.json")

    class H(AgentRequestHandler):
        pass

    H.agent = SimpleNamespace(workspace=Workspace.from_path(tmp_path))  # type: ignore[assignment]
    H.chat_store = store
    H.project_store = projects
    H.request_logger = ServiceRequestLogger(tmp_path / "requests.jsonl")
    H.allowed_cors_origins = frozenset()
    H.run_manager = RunManager(
        chat_store=store,
        default_workspace=tmp_path,
        projects=projects,
        agent_pool=AgentPool(factory=lambda ws: None),  # type: ignore[arg-type]
        bus=EventBus(),
        indexer=None,
    )
    project = projects.create(root)
    chat = store.create(title="t", meta={"project_id": project.id, "cwd": str(root / "game")})
    srv = ReusableThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield SimpleNamespace(port=srv.server_address[1], chat_id=chat.id, root=root)
    H.run_manager.shutdown(timeout=1)
    srv.shutdown()
    srv.server_close()


def _get(port: int, path: str, headers: dict | None = None) -> tuple[int, dict, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", path, headers=headers or {})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, {k.lower(): v for k, v in resp.getheaders()}, data


def test_http_preview_flow(server: SimpleNamespace) -> None:
    status, _, raw = _get(server.port, f"/chats/{server.chat_id}/preview?list=1")
    assert status == 200
    body = json.loads(raw)
    assert body["path"] == "game/index.html"
    assert body["candidates"] == ["game/index.html"]
    url = body["url"]
    assert url.startswith("/preview/") and url.endswith("/game/index.html")

    status, headers, data = _get(server.port, url)
    assert status == 200 and b"<script" in data
    assert headers["content-security-policy"].startswith("sandbox allow-scripts")
    assert headers["cache-control"] == "no-store"
    assert headers["x-content-type-options"] == "nosniff"

    # The sandboxed page (Origin: null) may load its own module script.
    token_prefix = url.rsplit("/game/", 1)[0]
    status, headers, data = _get(server.port, f"{token_prefix}/game/app.js", {"Origin": "null"})
    assert status == 200 and headers["access-control-allow-origin"] == "null"
    assert headers["content-type"].startswith("text/javascript")
    # …but not the rest of the API.
    status, _, _ = _get(server.port, "/projects", {"Origin": "null"})
    assert status == 403

    # Strictly inside the workspace, no hidden files.
    for bad in ("/../outside.txt", "/game/../../outside.txt", "/.env", "/%2e%2e/outside.txt"):
        status, _, data = _get(server.port, f"{token_prefix}{bad}")
        assert status in (403, 404), bad
        assert b"nope" not in data and b"SECRET" not in data
    status, _, _ = _get(server.port, "/preview/not-a-token/game/index.html")
    assert status == 404

    # A folder redirects to its slash form, then serves index.html.
    status, headers, _ = _get(server.port, f"{token_prefix}/game")
    assert status == 301 and headers["location"].endswith("/game/")
    status, _, data = _get(server.port, f"{token_prefix}/game/")
    assert status == 200 and b"<script" in data

    # The stamp moves after a file in the page's folder changes.
    stamp = body["stamp"]
    js = server.root / "game" / "app.js"
    os.utime(js, (stamp + 30, stamp + 30))
    status, _, raw = _get(server.port, f"/chats/{server.chat_id}/preview?path=game/index.html")
    assert status == 200 and json.loads(raw)["stamp"] > stamp
    assert json.loads(raw)["url"] == url  # same token while valid


def test_http_preview_errors(server: SimpleNamespace) -> None:
    status, _, raw = _get(server.port, f"/chats/{server.chat_id}/preview?path=../outside.txt")
    assert status == 404 and json.loads(raw)["error"] == "not_found"
    status, _, raw = _get(server.port, f"/chats/{server.chat_id}/preview?path=nope.html")
    assert status == 404
    status, _, _ = _get(server.port, "/chats/no-such-chat/preview")
    assert status == 404
