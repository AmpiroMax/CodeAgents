"""Sessions API v2 over HTTP, end to end with a scripted fake agent."""

from __future__ import annotations

import http.client
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from codeagents.core.schemas import Chat, TextContent, UserMessage
from codeagents.core.sessions import with_inbox_message
from codeagents.core.workspace import Workspace
from codeagents.observability.request_log import ServiceRequestLogger
from codeagents.stores.chat import ChatStore
from codeagents.stores.projects import ProjectStore
from codeagents.surfaces.http import server as server_mod
from codeagents.surfaces.http.runs import AgentPool, EventBus, RunManager
from codeagents.surfaces.http.server import AgentRequestHandler, ReusableThreadingHTTPServer

from sessions_fakes import FakeAgent, FakeFactory, Gate, say, wait_for

SUMMARY_KEYS = {
    "id",
    "project_id",
    "title",
    "updated_at",
    "status",
    "mode",
    "last_model",
    "inbox_unread",
}


class Harness:
    def __init__(self, tmp_path: Path, factory: FakeFactory) -> None:
        self.ws = tmp_path / "pinned"
        self.ws.mkdir()
        self.factory = factory
        store = ChatStore(root=tmp_path / "chats")
        projects = ProjectStore(tmp_path / "projects.json")

        class H(AgentRequestHandler):
            pass

        H.agent = SimpleNamespace(workspace=Workspace.from_path(self.ws))  # type: ignore[assignment]
        H.chat_store = store
        H.project_store = projects
        H.request_logger = ServiceRequestLogger(tmp_path / "requests.jsonl")
        H.allowed_cors_origins = frozenset()
        H.sessions_ping_interval = 0.2
        H.run_manager = RunManager(
            chat_store=store,
            default_workspace=self.ws,
            projects=projects,
            agent_pool=AgentPool(factory=factory),
            bus=EventBus(),
            indexer=None,
            flush_interval=0.05,
        )
        self.handler = H
        self.store = store
        self.projects = projects
        self.runs = H.run_manager
        self.server = ReusableThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.host, self.port = self.server.server_address[:2]

    def request(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        return resp.status, (json.loads(raw) if raw else {})

    def stream(self, path: str, *, timeout: float = 10) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        conn.request("GET", path)
        return conn, conn.getresponse()

    def events(self, chat_id: str, after: int = 0) -> list[dict]:
        conn, resp = self.stream(f"/chats/{chat_id}/events?after={after}")
        assert resp.status == 200
        assert resp.getheader("Content-Type") == "application/x-ndjson"
        lines = [json.loads(line) for line in resp.read().decode().splitlines() if line.strip()]
        conn.close()
        return lines

    def close(self) -> None:
        self.runs.shutdown(timeout=2)
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def harness(tmp_path: Path):
    h = Harness(tmp_path, FakeFactory(say("Hi from the agent")))
    yield h
    h.close()


def test_projects_crud(harness: Harness, tmp_path: Path) -> None:
    status, body = harness.request("GET", "/projects")
    assert status == 200
    [pinned] = body["projects"]
    assert pinned["root"] == str(harness.ws.resolve())
    assert pinned["name"] == "pinned"
    assert set(pinned) == {"id", "name", "root", "created_at", "updated_at"}

    status, created = harness.request(
        "POST", "/projects", {"root": str(tmp_path / "newproj"), "name": "New"}
    )
    assert status == 200 and created["name"] == "New"
    assert (tmp_path / "newproj").is_dir()
    status, again = harness.request("POST", "/projects", {"root": str(tmp_path / "newproj")})
    assert again == created
    _, body = harness.request("GET", "/projects")
    assert [p["id"] for p in body["projects"]] == [created["id"], pinned["id"]]

    status, renamed = harness.request("PATCH", f"/projects/{created['id']}", {"name": "Renamed"})
    assert status == 200 and renamed["name"] == "Renamed"

    assert harness.request("POST", "/projects", {"root": "relative"})[0] == 400
    assert harness.request("POST", "/projects", {})[0] == 400
    assert harness.request("PATCH", "/projects/p_nope", {"name": "x"}) == (
        404,
        {"error": "project_not_found"},
    )
    assert harness.request("DELETE", "/projects/p_nope")[0] == 404
    assert harness.request("GET", "/projects/p_nope/chats")[0] == 404


def test_project_chats_and_filters(harness: Harness) -> None:
    _, body = harness.request("GET", "/projects")
    project = body["projects"][0]
    status, summary = harness.request(
        "POST", f"/projects/{project['id']}/chats", {"title": "Task A", "mode": "plan", "model": "m1"}
    )
    assert status == 200
    assert set(summary) == SUMMARY_KEYS
    assert summary["project_id"] == project["id"]
    assert summary["title"] == "Task A"
    assert summary["mode"] == "plan" and summary["last_model"] == "m1"
    assert summary["status"] == "idle" and summary["inbox_unread"] == 0
    stored = harness.store.load(summary["id"])
    assert stored.meta["workspace"] == project["root"]

    loose = harness.store.create(title="Loose")
    harness.store.update_meta(
        loose.id, meta=with_inbox_message({}, from_chat_id="x", from_title="X", text="hi")
    )

    _, listed = harness.request("GET", f"/projects/{project['id']}/chats")
    assert [c["id"] for c in listed["chats"]] == [summary["id"]]
    assert set(listed["chats"][0]) == SUMMARY_KEYS

    _, by_project = harness.request("GET", f"/chats?project_id={project['id']}")
    assert [c["id"] for c in by_project["chats"]] == [summary["id"]]
    _, none = harness.request("GET", "/chats?project_id=none")
    assert [c["id"] for c in none["chats"]] == [loose.id]
    assert none["chats"][0]["project_id"] is None
    assert none["chats"][0]["inbox_unread"] == 1
    _, everything = harness.request("GET", "/chats")
    assert len(everything["chats"]) == 2
    for row in everything["chats"]:
        assert SUMMARY_KEYS <= set(row)
        assert {"path", "message_count", "meta"} <= set(row)  # legacy fields kept

    assert harness.request("POST", f"/projects/{project['id']}/chats", {"mode": "yolo"})[0] == 400

    # Deleting the project keeps its chats, now project-less.
    assert harness.request("DELETE", f"/projects/{project['id']}") == (200, {"deleted": True})
    assert "project_id" not in harness.store.load(summary["id"]).meta
    _, none = harness.request("GET", "/chats?project_id=none")
    assert {c["id"] for c in none["chats"]} == {summary["id"], loose.id}


def test_message_run_events_and_history(harness: Harness) -> None:
    chat = harness.store.create(title="t")
    status, body = harness.request("POST", f"/chats/{chat.id}/messages", {"text": "hello", "model": "m2"})
    assert status == 202
    assert body["chat_id"] == chat.id and body["run_id"].startswith("r_")

    events = harness.events(chat.id)
    assert [e["type"] for e in events] == ["run_start", "model_info", "delta", "delta", "done", "run_end"]
    assert events[0]["user_text"] == "hello" and events[0]["model"] == "m2"
    assert all(e["run_id"] == body["run_id"] for e in events)
    assert events[-1]["status"] == "completed"

    _, detail = harness.request("GET", f"/chats/{chat.id}")
    messages = detail["chat"]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["content"][0]["text"] == "Hi from the agent"
    assert detail["chat"]["meta"]["last_model"] == "fake-model"

    tail = harness.events(chat.id, after=4)
    assert [e["seq"] for e in tail] == [5, 6]
    assert harness.events(chat.id, after=6) == [{"type": "idle", "seq": 6}]


def test_busy_cancel_and_errors(tmp_path: Path) -> None:
    gate = Gate()
    h = Harness(tmp_path, FakeFactory(gate.script))
    try:
        chat = h.store.create(title="t")
        assert h.request("POST", f"/chats/{chat.id}/messages", {"text": "go"})[0] == 202
        assert gate.reached.wait(5)
        assert h.request("POST", f"/chats/{chat.id}/messages", {"text": "again"}) == (
            409,
            {"error": "busy"},
        )
        _, listing = h.request("GET", "/chats")
        assert listing["chats"][0]["status"] == "running"

        # A watcher attached mid-run sees the cancellation.
        conn, resp = h.stream(f"/chats/{chat.id}/events?after=0")
        assert h.request("POST", f"/chats/{chat.id}/cancel") == (200, {"cancelled": True})
        gate.release.set()
        lines = [json.loads(x) for x in resp.read().decode().splitlines() if x.strip()]
        conn.close()
        assert lines[-1]["type"] == "run_end" and lines[-1]["status"] == "cancelled"
        assert h.request("POST", f"/chats/{chat.id}/cancel") == (200, {"cancelled": False})

        assert h.request("POST", "/chats/missing/messages", {"text": "x"}) == (
            404,
            {"error": "chat_not_found"},
        )
        assert h.request("GET", "/chats/missing/events")[0] == 404
        assert h.request("GET", "/chats/missing")[0] == 404
        assert h.request("POST", f"/chats/{chat.id}/messages", {})[0] == 400
        assert h.request("POST", f"/chats/{chat.id}/messages", {"text": "x", "mode": "bad"})[0] == 400
        assert h.request("GET", f"/chats/{chat.id}/events?after=abc")[0] == 400
        # Percent-encoded traversal is decoded, then rejected.
        assert h.request("GET", "/chats/..%2F..%2Fetc")[0] == 400
        assert h.request("POST", "/chats/..%2Fx/messages", {"text": "x"})[0] == 400
        assert h.request("DELETE", "/chats/..%2Fx")[0] == 400
    finally:
        gate.release.set()
        h.close()


def test_sessions_stream(harness: Harness) -> None:
    conn, resp = harness.stream("/sessions/stream", timeout=10)
    assert resp.status == 200
    seen: list[dict] = []
    done = threading.Event()

    def _read() -> None:
        try:
            while True:
                line = resp.readline()
                if not line:
                    break
                seen.append(json.loads(line))
                types = [e["type"] for e in seen]
                statuses = [e.get("status") for e in seen if e["type"] == "session_status"]
                if "ping" in types and "idle" in statuses and "chat_updated" in types:
                    break
        finally:
            done.set()

    threading.Thread(target=_read, daemon=True).start()
    time.sleep(0.1)  # let the subscription register
    chat = harness.store.create(title="streamed")
    assert harness.request("POST", f"/chats/{chat.id}/messages", {"text": "go"})[0] == 202
    assert done.wait(5), seen
    conn.close()

    status_events = [e for e in seen if e["type"] == "session_status"]
    assert [e["status"] for e in status_events] == ["running", "idle"]
    assert status_events[0] == {
        "type": "session_status",
        "chat_id": chat.id,
        "project_id": None,
        "status": "running",
    }
    assert any(e == {"type": "ping"} for e in seen)
    assert any(
        e["type"] == "chat_updated" and e["chat_id"] == chat.id and e["title"] == "streamed"
        for e in seen
    )


def test_legacy_chat_stream_still_works(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    agents: list[FakeAgent] = []

    def fake_agent_for(workspace: Path, chat_id: str) -> FakeAgent:
        agents.append(FakeAgent(workspace, say("legacy reply")))
        return agents[-1]

    monkeypatch.setattr(server_mod, "_agent_for", fake_agent_for)
    monkeypatch.setattr(server_mod, "index_new_messages_async", lambda chat, msgs: None)

    chat = harness.store.create(title="legacy")
    # Server-side inbox mail the legacy client doesn't know about.
    harness.store.update_meta(
        chat.id, meta=with_inbox_message({}, from_chat_id="a", from_title="A", text="note")
    )
    client_chat = Chat(
        id=chat.id,
        messages=[UserMessage(index=0, content=[TextContent(text="hi")])],
        meta={"title": "legacy", "mode": "agent"},
    )
    conn = http.client.HTTPConnection(harness.host, harness.port, timeout=10)
    conn.request(
        "POST",
        "/chat/stream",
        body=json.dumps({"chat": client_chat.model_dump(mode="json")}),
        headers={"Content-Type": "application/json"},
    )
    resp = conn.getresponse()
    assert resp.status == 200
    rows = []
    while True:
        line = resp.readline()
        if not line:
            break
        rows.append(json.loads(line))
        if rows[-1]["type"] == "done":
            break
    conn.close()
    assert [r["type"] for r in rows] == ["model_info", "delta", "delta", "done"]
    assert "seq" not in rows[0]  # legacy events are unchanged

    # ``done`` reaches the client just before the server's flush.
    wait_for(lambda: len(harness.store.load(chat.id).messages) == 2)
    saved = harness.store.load(chat.id)
    assert [m.role for m in saved.messages] == ["user", "assistant"]
    assert saved.messages[1].text() == "legacy reply"
    assert saved.meta["inbox"][0]["text"] == "note"  # not clobbered by client meta


def test_legacy_chat_stream_conflicts_with_active_run(tmp_path: Path) -> None:
    gate = Gate()
    h = Harness(tmp_path, FakeFactory(gate.script))
    try:
        chat = h.store.create(title="t")
        assert h.request("POST", f"/chats/{chat.id}/messages", {"text": "go"})[0] == 202
        assert gate.reached.wait(5)
        status, body = h.request(
            "POST",
            "/chat/stream",
            {"chat": {"id": chat.id, "messages": [], "meta": {}}},
        )
        assert (status, body) == (409, {"error": "busy"})
    finally:
        gate.release.set()
        h.close()


def test_upload_with_chat_id_lands_in_that_chats_workspace(harness: Harness, tmp_path: Path) -> None:
    import base64

    project_root = tmp_path / "projB"
    project_root.mkdir()
    _, project = harness.request("POST", "/projects", {"root": str(project_root)})
    _, chat = harness.request("POST", f"/projects/{project['id']}/chats", {"title": "x"})
    content = base64.b64encode(b"hello").decode()

    status, up = harness.request(
        "POST",
        "/chat/upload",
        {"filename": "notes.txt", "content_base64": content, "subdir": "uploads", "chat_id": chat["id"]},
    )
    assert status == 200, up
    assert up == {"saved": ".codeagents/uploads/notes.txt", "bytes": 5}
    assert (project_root / up["saved"]).read_bytes() == b"hello"
    assert not (harness.ws / up["saved"]).exists()

    # The agent of that chat runs in the same root, so the path resolves.
    status, _ = harness.request(
        "POST", f"/chats/{chat['id']}/messages", {"text": f"read {up['saved']}"}
    )
    assert status == 202
    assert harness.runs.wait_idle(chat["id"])
    agent = harness.factory.agents[-1]
    assert (agent.workspace.root / up["saved"]).is_file()

    # Without chat_id: the server's pinned workspace, as before.
    status, legacy = harness.request(
        "POST", "/chat/upload", {"filename": "old.txt", "content_base64": content}
    )
    assert status == 200 and (harness.ws / legacy["saved"]).read_bytes() == b"hello"

    # Unknown / malformed chat ids are errors, never a fallback location.
    assert harness.request(
        "POST", "/chat/upload", {"filename": "x.txt", "content_base64": content, "chat_id": "nochat"}
    )[0] == 404
    assert harness.request(
        "POST", "/chat/upload", {"filename": "x.txt", "content_base64": content, "chat_id": "../x"}
    )[0] == 400
    assert not (harness.ws / ".codeagents" / "uploads" / "x.txt").exists()
