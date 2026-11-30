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
from codeagents.core.stream_events import StreamInferenceProgressEvent
from codeagents.core.workspace import Workspace
from codeagents.observability.request_log import ServiceRequestLogger
from codeagents.stores.chat import ChatStore
from codeagents.stores.projects import ProjectStore
from codeagents.surfaces.http import server as server_mod
from codeagents.surfaces.http.runs import AgentPool, EventBus, RunManager
from codeagents.surfaces.http.server import AgentRequestHandler, ReusableThreadingHTTPServer

from sessions_fakes import FakeFactory, Gate, say, wait_for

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


def test_cancelled_inference_retains_its_last_sample(tmp_path: Path) -> None:
    sampling = threading.Event()
    release = threading.Event()

    def script(agent, chat, task):
        started = time.time_ns() // 1_000_000
        yield StreamInferenceProgressEvent(
            model="fake-model", phase="waiting", request_started_epoch_ms=started,
            estimated_prompt_tokens=4200, tool_schema_names=["read_file", "discover_tools"],
        )
        yield StreamInferenceProgressEvent(
            model="fake-model", phase="decoding", context_window=16384,
            request_started_epoch_ms=started,
            estimated_prompt_tokens=4200, estimated_output_tokens=100,
            prompt_breakdown={"user": 100, "system": 4100},
        )
        sampling.set()
        release.wait(5)

    api = Harness(tmp_path, FakeFactory(script))
    try:
        chat = api.store.create(title="Synthetic inference cancellation")
        path = f"/chats/{chat.id}"
        assert api.request("POST", path + "/messages", {"text": "Test"})[0] == 202
        assert sampling.wait(5)
        assert api.request("POST", path + "/cancel") == (200, {"cancelled": True})
        release.set()
        assert api.runs.wait_idle(chat.id)
        meta = api.store.load(chat.id).meta
        usage = meta["inference_history"]["usage"][0]["usage"]
        assert usage == meta["last_run"]["usage"]
        assert usage.pop("request_seconds") >= 0
        assert usage == {
            "prompt_tokens": 4200, "completion_tokens": 100, "total_tokens": 4300,
            "context_window": 16384, "estimated": True,
            "prompt_breakdown": {"user": 100, "system": 4100},
            "tool_schema_names": ["read_file", "discover_tools"],
        }
    finally:
        release.set()
        api.close()


def test_only_latest_usage_keeps_the_sent_schemas(tmp_path: Path) -> None:
    names = ["read_file", "discover_tools"]

    def script(agent, chat, task):
        for request, sent in enumerate([["bash"], names], 1):
            base = {"type": "inference_progress", "model": "test", "estimated_prompt_tokens": 265,
                    "request_started_epoch_ms": request}
            yield {**base, "phase": "waiting", "tool_schema_names": sent}
            yield {**base, "phase": "decoding"}
            yield {"type": "context_usage", "prompt_tokens": 265, "prompt_breakdown": {"tool_schemas": 265}}

    api = Harness(tmp_path, FakeFactory(script))
    try:
        chat = api.store.create(title="Schema fixture")
        assert api.request("POST", f"/chats/{chat.id}/messages", {"text": "Test"})[0] == 202
        assert api.runs.wait_idle(chat.id)
        meta = api.store.load(chat.id).meta
        first, last = meta["inference_history"]["usage"]
        assert "tool_schema_names" not in first["usage"]
        assert last["usage"] == meta["last_run"]["usage"]
        assert last["usage"]["tool_schema_names"] == names
    finally:
        api.close()


class Harness:
    def __init__(self, tmp_path: Path, factory: FakeFactory) -> None:
        self.ws = tmp_path / "pinned"
        self.ws.mkdir(exist_ok=True)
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


def test_picker_lists_only_verified_profiling_files(harness: Harness, tmp_path: Path, monkeypatch):
    from codeagents.core.config import load_app_config

    blob = tmp_path / "extensionless-blob"
    cfg_path = tmp_path / "models.toml"
    cfg_path.write_text(
        '[runtime]\ndefault_model="general"\n[models.general]\nname="ordinary"\n'
        '[providers.probe]\nkind="llama_activations"\n[providers.probe.quirks.models]\n'
        f'sampled={json.dumps(str(blob))}\n'
        '[models.profile]\nname="sampled"\nprovider="probe"\ncontext_tokens=8192\n'
    )
    monkeypatch.setattr(server_mod, "load_app_config", lambda: load_app_config(cfg_path))
    for header in (None, b"not GGUF", b"GGUF"):
        if header:
            blob.write_bytes(header)
        status, data = harness.request("GET", "/models")
        assert status == 200
        assert [m["key"] for m in data["models"]] == (
            ["general", "profile"] if header == b"GGUF" else ["general"]
        )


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


def test_named_project_allocates_transliterated_folder(harness, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    library = tmp_path / "Documents" / "CodeAgents"
    name = "Мой  Ёжик SFML 2.0"
    status, first = harness.request("POST", "/projects", {"name": name})
    assert status == 200
    assert first["name"] == "Мой Ёжик SFML 2.0"
    assert Path(first["root"]) == library / "moy-ezhik-sfml-2.0"
    assert Path(first["root"]).is_dir()
    (library / "moy-ezhik-sfml-2.0-2").write_text("occupied")
    status, second = harness.request("POST", "/projects", {"name": name})
    assert status == 200
    assert Path(second["root"]) == library / "moy-ezhik-sfml-2.0-3"
    assert second["id"] != first["id"]
    status, safe = harness.request("POST", "/projects", {"name": "../../🦔"})
    assert status == 200 and Path(safe["root"]) == library / "project"


def test_live_full_access_resumes_ordinary_call_but_keeps_destructive_prompt(tmp_path, monkeypatch):
    from test_agent_loop_characterization import Scenario, _agent, call, delta

    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    api = Harness(tmp_path, FakeFactory([]))
    ordinary = {"command": "printf first > built.txt"}
    following = {"command": "printf second >> built.txt"}
    destructive = {"command": "find . -name built.txt -delete"}
    turns = [[call("bash", args) for args in (ordinary, following, destructive)], [delta("done")]]
    agent, _, _ = _agent(api.ws, monkeypatch, Scenario("live permissions", turns))
    api.runs.agent_pool = AgentPool(factory=lambda _: agent)
    try:
        chat = api.store.create(title="Live permissions")
        path = f"/chats/{chat.id}"
        status, run = api.request("POST", path + "/messages", {"text": "build", "mode": "agent"})
        assert status == 202
        wait_for(lambda: api.runs.status(chat.id) == "awaiting_approval")
        update = {"permission_level": "full_access"}
        assert api.request("PATCH", path + "/runs/stale/permissions", update)[0] == 409
        endpoint = path + f"/runs/{run['run_id']}/permissions"
        assert api.request("PATCH", endpoint, {"permission_level": "invalid"})[0] == 400
        assert api.request("PATCH", endpoint, update) == (200, update)
        built = api.ws / "built.txt"
        state = api.runs._state(chat.id)

        def pending_delete():
            with state.cond:
                return next((e for e in state.events if e["type"] == "tool_pending"
                             and json.loads(e["arguments"]) == destructive), None)

        wait_for(pending_delete)
        assert built.read_text() == "firstsecond"
        status, _ = api.request("POST", "/chat/confirm", {
            "decision_id": pending_delete()["decision_id"], "approved": False,
        })
        assert status == 200
        assert api.runs.wait_idle(chat.id)
        assert built.exists()
        events = api.events(chat.id)
        assert [json.loads(e["arguments"]) for e in events if e["type"] == "tool_pending"] == [
            ordinary, destructive,
        ]
        assert any(e["type"] == "permissions_changed" and e["permission_level"] == "full_access" for e in events)
        assert api.store.load(chat.id).meta["last_run"]["permission_level"] == "full_access"
        assert api.request("PATCH", endpoint, update)[0] == 409
        assert agent.workspace.permission_level == "default"
    finally:
        api.close()
        agent.shutdown()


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

    _, compact = harness.request("GET", "/chats?view=summary")
    assert compact["chats"] == [{key: row[key] for key in SUMMARY_KEYS} for row in everything["chats"]]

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


def test_legacy_chat_stream_still_works(harness: Harness) -> None:
    harness.factory.script = say("legacy reply")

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


def test_after_and_parallel_over_http_with_recordings(tmp_path):
    import base64
    from test_message_rerun import wav_bytes

    gate = Gate()
    h = Harness(tmp_path, FakeFactory(gate.script))
    try:
        chat_id = h.store.create(title="follow-ups").id
        path = f"/chats/{chat_id}"
        status, first = h.request("POST", path + "/messages", {"text": "first", "when_busy": "after"})
        assert status == 202 and "queued" not in first
        assert gate.reached.wait(5)
        status, audio = h.request("POST", path + "/attachments", {
            "filename": "voice.wav", "content_base64": base64.b64encode(wav_bytes()).decode(),
        })
        assert status == 200
        attachment = audio["attachment_id"]
        assert h.request("POST", path + "/messages", {"when_busy": "after", "attachments": ["unknown"]})[0] == 400
        paths = {}
        for policy in ("after", "parallel"):
            status, upload = h.request("POST", "/chat/upload", {
                "chat_id": chat_id, "filename": "notes.txt", "subdir": f"uploads-{policy}",
                "content_base64": base64.b64encode(policy.encode()).decode(),
            })
            assert status == 200
            paths[policy] = upload["saved"]
        status, queued = h.request("POST", path + "/messages", {
            "when_busy": "after", "text": paths["after"], "attachments": [attachment],
        })
        assert status == 202 and queued == {"chat_id": chat_id, "run_id": queued["run_id"], "queued": True}
        _, removed = h.request("POST", path + "/messages", {"when_busy": "after", "text": "remove me"})
        status, fork = h.request("POST", path + "/messages", {
            "when_busy": "parallel", "text": paths["parallel"], "attachments": [attachment],
        })
        assert status == 202 and fork["chat_id"] != chat_id
        child = fork["chat_id"]
        assert h.request("POST", path + "/cancel", {"run_id": fork["run_id"]}) == (200, {"cancelled": False})
        assert h.request("POST", path + "/cancel", {"run_id": removed["run_id"]}) == (200, {"cancelled": True})
        assert h.request("POST", path + "/cancel", {"run_id": first["run_id"]}) == (200, {"cancelled": True})
        gate.release.set()
        assert h.runs.wait_idle(chat_id) and h.runs.wait_idle(child)
        parent_events = h.events(chat_id, after=1)
        assert parent_events[-1]["status"] == "cancelled"
        followup = h.events(chat_id, after=parent_events[-1]["seq"])
        assert followup[0]["run_id"] == queued["run_id"] and followup[-1]["status"] == "completed"
        assert followup[0]["attachments"] == [audio]
        child_events = h.events(child)
        assert child_events[0]["attachments"] == [audio] and child_events[-1]["status"] == "completed"
        for cid, policy in ((chat_id, "after"), (child, "parallel")):
            history = h.store.load(cid).messages
            assert [m.role for m in history] == ["user", "assistant", "user", "assistant"]
            file_path = history[2].content[0].text
            assert file_path == paths[policy] and (h.ws / file_path).read_text() == policy
            assert history[2].content[1].attachment_id == attachment
            conn, resp = h.stream(f"/chats/{cid}/attachments/{attachment}")
            assert resp.status == 200 and resp.read() == wav_bytes()
            conn.close()
    finally:
        gate.release.set()
        h.close()


@pytest.mark.parametrize(("legacy", "expected"), [
    ("quick", "ask"), ("research", "ask"), ("maintain", "agent"), ("general", "agent"),
])
def test_legacy_mode_reads_writes_and_runs(harness, legacy, expected):
    status, data = harness.request("POST", "/chats", {"meta": {"mode": legacy, "custom": 42}})
    assert status == 200
    chat = data["chat"]
    assert chat["meta"]["mode"] == expected
    # Simulate a pre-migration file. Both listing paths and detail normalize
    # on read; the following write persists the canonical mode.
    path = harness.store._path(chat["id"])
    raw = json.loads(path.read_text())
    raw["meta"]["mode"] = legacy
    path.write_text(json.dumps(raw))
    assert harness.request("GET", f"/chats/{chat['id']}")[1]["chat"]["meta"]["mode"] == expected
    row = harness.request("GET", "/chats")[1]["chats"][0]
    assert row["meta"]["mode"] == row["mode"] == expected
    assert json.loads(path.read_text())["meta"]["mode"] == legacy
    status, _ = harness.request("POST", f"/chats/{chat['id']}/messages", {"text": "hi", "mode": legacy})
    assert status == 202 and harness.runs.wait_idle(chat["id"])
    stored = json.loads(path.read_text())["meta"]
    assert stored["mode"] == expected and stored["custom"] == 42


def test_unknown_mode_rejected_before_public_writes(harness):
    chat = harness.store.create(meta={"mode": "ask"})
    for method, path, payload in [
        ("POST", "/chats", {"meta": {"mode": "admin"}}),
        ("PATCH", f"/chats/{chat.id}", {"meta": {"mode": "admin"}}),
        ("POST", "/chats/save", {"chat": {"id": chat.id, "messages": [], "meta": {"mode": "admin"}}}),
        ("POST", f"/chats/{chat.id}/messages", {"mode": "admin", "text": "hi"}),
        ("POST", "/chat/stream", {"mode": "admin", "chat": {"messages": []}}),
    ]:
        assert harness.request(method, path, payload)[0] == 400
    assert harness.store.load(chat.id).meta["mode"] == "ask"
    assert len(harness.store.list()) == 1


def test_research_routes_are_retired_without_removing_saved_reports(harness: Harness) -> None:
    chat = harness.store.create(title="Legacy report")
    report_dir = harness.store.root / chat.id / "research" / "report-1"
    report_dir.mkdir(parents=True)
    saved_files = {
        report_dir / "report.json": b'{"status": "drafted"}',
        report_dir / "report.md": b"# Saved report\n",
    }
    for path, body in saved_files.items():
        path.write_bytes(body)

    collection = f"/research/{chat.id}"
    detail = f"{collection}/report-1"
    for method, path in [("GET", collection), ("GET", detail), ("POST", f"{detail}/cancel")]:
        assert harness.request(method, path)[0] == 404

    assert harness.request("GET", f"/chats/{chat.id}")[0] == 200
    assert {path: path.read_bytes() for path in saved_files} == saved_files


def test_public_catalog_and_server_tool_permissions(harness):
    from codeagents.core.orchestrator import AgentCore

    agent = AgentCore.from_workspace(harness.ws)
    harness.handler.agent = agent
    modes = harness.request("GET", "/modes")[1]["modes"]
    assert {m["name"] for m in modes} == {"ask", "agent", "plan"}
    inventory = harness.request("GET", "/tools")[1]["modes"]
    assert set(inventory) == {"ask", "agent", "plan"}
    names = {mode: {tool["name"] for tool in tools} for mode, tools in inventory.items()}
    assert {"web_search", "web_fetch", "read_file"} <= names["ask"]
    forbidden = {"bash", "write_file", "edit_file", "send_to_session"}
    assert not names["ask"] & forbidden
    assert forbidden <= names["agent"]
    assert {"create_plan", "patch_plan", "list_plans", "mark_step", "write_file", "edit_file", "bash"} <= names["plan"]
    for tool in forbidden:
        assert harness.request("POST", "/tool", {"mode": "research", "name": tool})[0] == 403

    agent.policy.allow_workspace_write = False
    payload = {"name": "write_file", "arguments": {"path": "demo.txt", "content": "hello"}}
    for mode in ("plan", "agent"):
        status, result = harness.request("POST", "/tool", {**payload, "mode": mode})
        assert status == 200 and result["confirmation_required"]
    assert not (harness.ws / "demo.txt").exists()
    agent.policy.allow_workspace_write = True
    status, result = harness.request("POST", "/tool", {**payload, "mode": "plan"})
    assert status == 200 and not result["confirmation_required"]
    assert (harness.ws / "demo.txt").read_text() == "hello"


def test_interrupt_prepares_only_the_current_chats_plan(harness, monkeypatch):
    from codeagents.core.budget import params
    from codeagents.core.conversation.policies import WORKING_CHECKLIST_ADDENDUM
    from codeagents.core.orchestrator import AgentCore
    from codeagents.stores import chat as chat_module
    from codeagents.stores.plan import PlanStore

    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(harness.store.root))
    monkeypatch.delenv("CODEAGENTS_PLANS_DIR", raising=False)
    monkeypatch.setattr(params, "PARAMS_DIR", harness.ws / "model_params")
    monkeypatch.setattr(chat_module, "_GLOBAL_REGISTRY", harness.ws / "registry.jsonl")
    monkeypatch.setattr(chat_module, "_GLOBAL_DIR", harness.ws)
    chat = harness.store.create(title="interrupt")
    plans = PlanStore.global_default()
    for cid in (chat.id, "other"):
        plans.create(chat_id=cid, kind="checklist", title=cid, summary="", steps=[{"title": "one"}])

    agent = AgentCore.from_workspace(harness.ws)
    harness.runs.agent_pool = AgentPool(factory=lambda _: agent)
    ready = threading.Event()
    requests = []

    def stream(*, messages, **kwargs):
        requests.append(messages)
        if len(requests) == 1:
            yield {"type": "delta", "content": "partial"}
            ready.set()
            wait_for(agent.should_stop)
        yield {"type": "delta", "content": "ok"}

    monkeypatch.setattr(agent.runtime, "chat_stream", stream)
    monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _: None)
    monkeypatch.setattr(agent.router, "_installed_names", lambda *_: None)
    path = f"/chats/{chat.id}/messages"
    assert harness.request("POST", path, {"text": "first", "model": "general"})[0] == 202
    assert ready.wait(5)
    opened = []
    read_text = Path.read_text

    def record_read(path, *args, **kwargs):
        if path.parent.name == "plans" and path.suffix == ".json":
            opened.append(path.parent.parent.name)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", record_read)
    status, receipt = harness.request("POST", path, {"text": "next", "when_busy": "interrupt"})
    assert status == 202 and receipt["queued"]
    assert harness.runs.wait_idle(chat.id)
    assert len(requests) == 2
    assert WORKING_CHECKLIST_ADDENDUM.strip() in requests[1][0]["content"]
    assert "Saved working steps at turn start" in requests[1][-1]["content"]
    assert opened == [chat.id]


def test_full_access_is_explicit_and_scoped_to_the_agent_run(harness, monkeypatch, tmp_path):
    from codeagents.core.orchestrator import AgentCore
    from codeagents.core.permissions import NetworkMode, NetworkPolicy

    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(harness.store.root))
    monkeypatch.setenv("CODEAGENTS_DISABLE_MCP", "1")
    target = tmp_path / "outside.txt"
    target.write_text("before")
    marker = tmp_path / "shell.txt"
    network_calls = []
    agent = AgentCore.from_workspace(harness.ws)
    agent.policy.allow_workspace_write = False
    agent.policy.network = NetworkPolicy(mode=NetworkMode.NEVER)
    harness.runs.agent_pool = AgentPool(factory=lambda _: agent)
    monkeypatch.setitem(agent.tools._handlers, "web_fetch", lambda args: network_calls.append(args) or {"ok": True})

    def tool(name, **args):
        return {"type": "tool_call", "name": name, "arguments": json.dumps(args)}

    turns = iter([
        [
            tool("write_file", path=str(target), content="changed", ask_user_reason="Replace the file?"),
            tool("write_file", path="local.txt", content="local", ask_user_reason=""),
            tool("bash", command="printf shell > shell.txt", cwd=str(tmp_path)),
            tool("web_fetch", url="https://example.org"),
        ],
        [{"type": "delta", "content": "done"}],
        [tool("web_fetch", url="https://example.org")],
        [{"type": "delta", "content": "blocked"}],
        [tool("write_file", path=str(target), content="ask cannot write")],
        [{"type": "delta", "content": "blocked"}],
    ])

    def stream(**kwargs):
        yield from next(turns)
        yield {"type": "done"}

    monkeypatch.setattr(agent.runtime, "chat_stream", stream)
    monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _: None)
    monkeypatch.setattr(agent.runtime, "loaded_context_length", lambda _: None)
    monkeypatch.setattr(agent.router, "_installed_names", lambda *_: None)
    chat = harness.store.create(title="Permission test", meta={"permission_level": "full_access"})
    endpoint = f"/chats/{chat.id}/messages"

    assert harness.request("POST", endpoint, {"text": "invalid", "permission_level": "admin"})[0] == 400
    status, started = harness.request("POST", endpoint, {
        "text": "run", "mode": "agent", "permission_level": "full_access",
    })
    assert status == 202
    assert harness.runs.wait_idle(chat.id, timeout=5)
    events = harness.events(chat.id)
    assert all(e["type"] != "tool_pending" for e in events if e.get("run_id") == started["run_id"])
    assert target.read_text() == "changed"
    assert (harness.ws / "local.txt").read_text() == "local"
    assert marker.read_text() == "shell"
    assert len(network_calls) == 1
    assert not agent.workspace.full_access

    # A previously stored value has no authority over a later request.
    assert harness.request("POST", endpoint, {"text": "ordinary run", "mode": "agent"})[0] == 202
    assert harness.runs.wait_idle(chat.id, timeout=5)
    assert len(network_calls) == 1

    assert harness.request("POST", endpoint, {
        "text": "ask", "mode": "ask", "permission_level": "full_access",
    })[0] == 202
    assert harness.runs.wait_idle(chat.id, timeout=5)
    assert target.read_text() == "changed"


def test_full_access_followup_interrupts_default_approval(harness, monkeypatch):
    from codeagents.core.orchestrator import AgentCore

    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(harness.store.root))
    monkeypatch.setenv("CODEAGENTS_DISABLE_MCP", "1")
    agent = AgentCore.from_workspace(harness.ws)
    agent.policy.allow_workspace_write = False
    harness.runs.agent_pool = AgentPool(factory=lambda _: agent)
    targets = iter(("old.txt", "new.txt", None))

    def stream(**kwargs):
        if path := next(targets):
            yield {
                "type": "tool_call", "name": "write_file",
                "arguments": json.dumps({"path": path, "content": "written", "ask_user_reason": "Write?"}),
            }
        else:
            yield {"type": "delta", "content": "done"}
        yield {"type": "done"}

    monkeypatch.setattr(agent.runtime, "chat_stream", stream)
    monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _: None)
    monkeypatch.setattr(agent.runtime, "loaded_context_length", lambda _: None)
    monkeypatch.setattr(agent.router, "_installed_names", lambda *_: None)
    chat = harness.store.create(title="Interrupt an approval")
    endpoint = f"/chats/{chat.id}/messages"
    status, started = harness.request("POST", endpoint, {"text": "ordinary run", "mode": "agent"})
    assert status == 202
    wait_for(lambda: harness.runs.status(chat.id) == "awaiting_approval")

    conn, response = harness.stream(f"/chats/{chat.id}/events")
    try:
        assert response.status == 200
        start = json.loads(response.readline())
        assert start["run_id"] == started["run_id"]
        assert start["permission_level"] == "default"
        for line in response:
            event = json.loads(line)
            if event["type"] == "tool_pending":
                pending = event
                break
        else:
            pytest.fail("Default run did not publish a pending approval")

        status, queued = harness.request("POST", endpoint, {
            "text": "interrupt with full access", "mode": "agent", "when_busy": "interrupt",
            "permission_level": "full_access",
        })
        assert status == 202 and queued["queued"]
        live_tail = [json.loads(line) for line in response]
        end = live_tail[-1]
        assert end["type"] == "run_end" and end["status"] == "cancelled"
    finally:
        conn.close()

    assert harness.runs.wait_idle(chat.id, timeout=5)
    assert harness.events(chat.id, after=pending["seq"]) == live_tail
    assert [e["type"] for e in live_tail].count("run_end") == 1
    events = harness.events(chat.id, after=end["seq"])
    assert events[0]["run_id"] == queued["run_id"]
    assert events[0]["permission_level"] == "full_access"
    assert all(e["type"] != "tool_pending" for e in events)
    assert events[-1]["type"] == "run_end" and events[-1]["status"] == "completed"
    status, rejected = harness.request("POST", "/chat/confirm", {
        "decision_id": pending["decision_id"], "approved": True,
    })
    assert status == 410 and rejected["status"] == "cancelled"
    assert not (harness.ws / "old.txt").exists()
    assert (harness.ws / "new.txt").read_text() == "written"
    assert not agent.workspace.full_access
    assert harness.store.load(chat.id).meta["last_run"]["permission_level"] == "full_access"


def _record_session_grants(monkeypatch):
    from sessions_fakes import FakeAgent

    calls = []
    complete = FakeAgent.complete_chat_stream

    def record(agent, chat, *, task="general", **grants):
        calls.append(grants)
        yield from complete(agent, chat, task=task)

    monkeypatch.setattr(FakeAgent, "complete_chat_stream", record)
    return calls


def test_minimal_access_submission_rerun_and_inbox(harness, monkeypatch):
    calls = _record_session_grants(monkeypatch)
    chat = harness.store.create(title="Minimal access")
    path = f"/chats/{chat.id}"
    messages = path + "/messages"
    rerun = messages + "/0/rerun"

    def run(endpoint, body, level):
        status, receipt = harness.request("POST", endpoint, body)
        assert status == 202
        assert harness.runs.wait_idle(chat.id)
        start = next(e for e in harness.events(chat.id) if e["type"] == "run_start")
        assert start["run_id"] == receipt["run_id"]
        assert start["permission_level"] == level
        status, stored = harness.request("GET", path)
        assert status == 200
        assert stored["chat"]["meta"]["last_run"]["permission_level"] == level

    run(messages, {"text": "first", "permission_level": "minimal"}, "minimal")
    assert harness.request("POST", rerun, {"permission_level": None})[0] == 400
    run(rerun, {}, "minimal")
    run(rerun, {"permission_level": "default"}, "default")
    run(rerun, {"permission_level": "minimal"}, "minimal")

    saved = harness.store.load(chat.id)
    harness.store.update_meta(chat.id, meta=with_inbox_message(
        saved.meta, from_chat_id="source", from_title="Source", text="Follow up"
    ))
    inbox = harness.runs.start_inbox_run(chat.id)
    assert harness.runs.wait_idle(chat.id)
    last_run = harness.store.load(chat.id).meta["last_run"]
    assert last_run["run_id"] == inbox["run_id"]
    assert last_run["permission_level"] == "minimal"

    run(messages, {"text": "new prompt"}, "default")
    run(messages, {"text": "ask", "mode": "ask", "permission_level": "minimal"}, "default")
    run(messages, {"text": "plan", "mode": "plan", "permission_level": "minimal"}, "default")
    assert calls == [
        {"minimal_access": True}, {"minimal_access": True}, {},
        {"minimal_access": True}, {"minimal_access": True}, {}, {}, {},
    ]


@pytest.mark.parametrize("when_busy", ["after", "after_step", "interrupt", "parallel"])
def test_minimal_access_busy_submission(harness, monkeypatch, when_busy):
    calls = _record_session_grants(monkeypatch)
    gate = Gate()
    answer = say("Follow-up response")
    harness.factory.script = lambda agent, chat, task: (
        gate.script(agent, chat, task) if len(calls) == 1
        else answer(agent, chat, task)
    )
    chat = harness.store.create(title="Busy access")
    endpoint = f"/chats/{chat.id}/messages"
    try:
        status, first = harness.request("POST", endpoint, {"text": "initial"})
        assert status == 202 and gate.reached.wait(5)
        marker = harness.store.load(chat.id).meta["run_in_flight"]
        assert marker["permission_level"] == "default"
        status, following = harness.request("POST", endpoint, {
            "text": "follow-up", "permission_level": "minimal",
            "when_busy": when_busy, "expected_run_id": first["run_id"],
        })
        assert status == 202
        assert following.get("queued", False) == (when_busy != "parallel")
    finally:
        gate.release.set()

    target = following["chat_id"]
    assert harness.runs.wait_idle(chat.id)
    assert harness.runs.wait_idle(target)
    start = next(e for e in harness.events(target) if e["type"] == "run_start")
    assert start["run_id"] == following["run_id"]
    assert start["permission_level"] == "minimal"
    assert harness.store.load(target).meta["last_run"]["permission_level"] == "minimal"
    assert calls == [{}, {"minimal_access": True}]


@pytest.fixture
def isolated_plan_library(harness, tmp_path, monkeypatch):
    from codeagents.stores import chat as chat_module
    from codeagents.stores.plan import PlanStore

    monkeypatch.setattr(chat_module, "_GLOBAL_DIR", tmp_path)
    monkeypatch.setattr(chat_module, "_GLOBAL_REGISTRY", tmp_path / "registry.jsonl")
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(harness.store.root))
    monkeypatch.delenv("CODEAGENTS_PLANS_DIR", raising=False)
    store = PlanStore(chats_dir=harness.store.root)
    harness.handler.plan_store = store
    return store


def test_agent_written_plan_is_persisted_from_visible_answer(harness, isolated_plan_library):
    from codeagents.core.conversation.written_plan import save_written_plan

    text = "## План реализации (по шагам)\n1. **Сборка**: проверить SDK\n2. **Бой**: обработать ход\n\n## Вопросы\n1. Какие карты?"
    harness.factory.script = say(text)
    chat = harness.store.create(title="Game")
    store = isolated_plan_library
    formal = store.create(chat_id=chat.id, workspace=str(harness.ws), title="Formal plan", summary="",
                          steps=[{"title": "Review"}])
    assert harness.request("POST", f"/chats/{chat.id}/messages", {"text": "Plan a game"})[0] == 202
    assert harness.runs.wait_idle(chat.id)
    plan, = [p for p in store.list(chat_id=chat.id) if p.kind == "checklist"]
    assert store.load(formal.id).status == "draft"
    assert [(s.title, s.detail) for s in plan.steps] == [("Сборка", "проверить SDK"), ("Бой", "обработать ход")]
    original = harness.store.load(chat.id).messages[-1]
    assert save_written_plan(original, store, chat_id=chat.id, workspace=str(harness.ws)).id == plan.id
    status, history = harness.request("GET", f"/plans/{plan.id}/history")
    assert status == 200 and len(history["versions"]) == 1
    assert history["versions"][0]["message_index"] == original.index
    assert history["versions"][0]["snapshot"]["kind"] == "checklist"
    assert harness.request("GET", "/plans/not-present/history")[0] == 404


@pytest.mark.parametrize(("mode", "heading"), [("agent", "Next steps"), ("plan", "Working steps"), ("ask", "Working steps")])
def test_text_fallback_requires_an_explicit_agent_checklist(harness, isolated_plan_library, mode, heading):
    harness.factory.script = say(f"## {heading}\n1. Read the docs\n2. Try the example")
    chat = harness.store.create(title="Fallback fixture")
    assert harness.request("POST", f"/chats/{chat.id}/messages", {"text": "What next?", "mode": mode})[0] == 202
    assert harness.runs.wait_idle(chat.id)
    assert isolated_plan_library.list(chat_id=chat.id) == []


def test_legacy_stream_pins_agent_until_stream_error(harness, monkeypatch):
    pool = AgentPool(harness.factory, max_size=1)
    harness.runs.agent_pool = pool
    handler = object.__new__(harness.handler)
    handler._payload = {"chat": {"id": "legacy", "messages": []}}
    closed = []

    def stream(agent, chat, task):
        assert agent.workspace.chat_store_root == harness.store.root
        monkeypatch.setattr(agent, "shutdown", lambda: closed.append(chat.id))
        pool.get(harness.ws, "another", pin=True)
        assert closed == []
        raise ConnectionError("client left")

    handler._stream_ndjson = stream
    with pytest.raises(ConnectionError, match="client left"):
        handler._post_chat_stream()
    assert closed == ["legacy"]
    pool.release(harness.ws, "another")


def test_default_indexer_writes_to_run_managers_chat_library(harness, monkeypatch):
    indexed = threading.Event()
    observed = {}

    def capture(**kwargs):
        observed.update(kwargs)
        indexed.set()

    monkeypatch.setattr("codeagents.core.runtime.providers.registry.warm_embedding_runtime", lambda cfg: None)
    monkeypatch.setattr("codeagents.rag.chat_embeddings.index_pending_chat_messages", capture)
    runs = RunManager(chat_store=harness.store, default_workspace=harness.ws)
    try:
        chat = harness.store.create(title="index test")
        message = UserMessage(index=0, content=[TextContent(text="test")])
        runs.indexer(chat, [message])
        assert indexed.wait(5)
        assert observed["chat_dir"] == harness.store.root / chat.id
        assert observed["messages"] == [(0, "user", "test")]
    finally:
        runs.shutdown()


def test_partial_inference_event_cannot_leave_failed_chat_busy(harness: Harness) -> None:
    def fail_after_schema(agent, chat, task):
        yield {"type": "inference_progress", "model": "fake-model", "phase": "waiting",
               "tool_schema_names": ["read_file"]}
        raise RuntimeError("scripted provider failure")

    harness.factory.script = fail_after_schema
    chat = harness.store.create(title="early failure")
    send = f"/chats/{chat.id}/messages"
    assert harness.request("POST", send, {"text": "first"})[0] == 202
    assert harness.runs.wait_idle(chat.id, timeout=3)
    last_run = harness.store.load(chat.id).meta["last_run"]
    assert last_run["status"] == "error"
    assert last_run["usage"]["tool_schema_names"] == ["read_file"]
    harness.factory.script = say("recovered")
    assert harness.request("POST", send, {"text": "second"})[0] == 202
    assert harness.runs.wait_idle(chat.id, timeout=3)
    assert harness.store.load(chat.id).messages[-1].text() == "recovered"
