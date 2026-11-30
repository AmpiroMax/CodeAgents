"""Reviewing the agent's edits: accept, reject (revert), conflicts, pruning,
the agent's one-time note, and the chat-scoped HTTP endpoints."""

from __future__ import annotations

import http.client
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from codeagents.core import pending_edits as pe
from codeagents.core.pending_edits import (
    EditConflict,
    EditNotFound,
    decide,
    decisions_note,
    list_edits,
    pending_dir,
    prune,
)
from codeagents.core.workspace import Workspace
from codeagents.tools.filesystem import edit_file


def _edit(ws: Workspace, path: str, old: str, new: str) -> str:
    result = edit_file(ws, {"path": path, "old_text": old, "new_text": new})
    assert result["status"] == "edited", result
    return result["pending_edit_id"]


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    return Workspace.from_path(tmp_path)


def test_edit_file_records_root_relative_path_and_id_before_diff(ws: Workspace) -> None:
    ws.change_cwd(ws.root / "src")
    result = edit_file(ws, {"path": "app.py", "old_text": "x = 1", "new_text": "x = 10"})
    keys = list(result)
    assert keys.index("pending_edit_id") < keys.index("diff")
    meta = json.loads((pending_dir(ws.root) / f"{result['pending_edit_id']}.json").read_text())
    assert meta["path"] == "src/app.py"
    assert meta["absolute_path"] == str((ws.root / "src" / "app.py").resolve())


def test_accept_keeps_file_and_tells_the_agent_once(ws: Workspace) -> None:
    edit_id = _edit(ws, "src/app.py", "x = 1", "x = 10")
    assert list_edits(ws.root, [edit_id])[edit_id]["status"] == "pending"
    row = decide(ws.root, edit_id, "accept")
    assert row["status"] == "accepted"
    assert (ws.root / "src/app.py").read_text() == "x = 10\ny = 2\n"
    assert not (pending_dir(ws.root) / f"{edit_id}.json").exists()
    assert list_edits(ws.root, [edit_id])[edit_id]["status"] == "accepted"
    note = decisions_note(ws.root)
    assert "accepted: src/app.py" in note
    assert decisions_note(ws.root) == ""  # consumed
    # The GUI still knows the outcome after the agent consumed it.
    assert list_edits(ws.root, [edit_id])[edit_id]["status"] == "accepted"


def test_reject_reverts_the_file(ws: Workspace) -> None:
    edit_id = _edit(ws, "src/app.py", "x = 1", "x = 10")
    row = decide(ws.root, edit_id, "reject")
    assert row["status"] == "rejected"
    assert (ws.root / "src/app.py").read_text() == "x = 1\ny = 2\n"
    note = decisions_note(ws.root)
    assert "REJECTED and reverted: src/app.py" in note
    with pytest.raises(EditConflict, match="already rejected"):
        decide(ws.root, edit_id, "accept")


def test_reject_refused_when_file_changed_since(ws: Workspace) -> None:
    edit_id = _edit(ws, "src/app.py", "x = 1", "x = 10")
    (ws.root / "src/app.py").write_text("x = 10\ny = 2\nz = 3\n", encoding="utf-8")
    with pytest.raises(EditConflict, match="changed after this edit"):
        decide(ws.root, edit_id, "reject")
    assert (ws.root / "src/app.py").read_text().endswith("z = 3\n")  # untouched
    assert list_edits(ws.root, [edit_id])[edit_id]["status"] == "pending"


def test_later_edits_must_be_rejected_first(ws: Workspace) -> None:
    first = _edit(ws, "src/app.py", "x = 1", "x = 10")
    time.sleep(0.01)
    second = _edit(ws, "src/app.py", "y = 2", "y = 20")
    with pytest.raises(EditConflict, match="later edit"):
        decide(ws.root, first, "reject")
    decide(ws.root, second, "reject")
    decide(ws.root, first, "reject")
    assert (ws.root / "src/app.py").read_text() == "x = 1\ny = 2\n"


def test_reject_when_file_was_deleted(ws: Workspace) -> None:
    edit_id = _edit(ws, "src/app.py", "x = 1", "x = 10")
    (ws.root / "src/app.py").unlink()
    with pytest.raises(EditConflict, match="deleted"):
        decide(ws.root, edit_id, "reject")


def test_reject_never_writes_outside_the_workspace(ws: Workspace, tmp_path: Path) -> None:
    edit_id = _edit(ws, "src/app.py", "x = 1", "x = 10")
    meta_path = pending_dir(ws.root) / f"{edit_id}.json"
    meta = json.loads(meta_path.read_text())
    outside = tmp_path.parent / "victim.txt"
    meta["absolute_path"] = str(outside)
    meta["path"] = "../victim.txt"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(EditConflict, match="outside the workspace"):
        decide(ws.root, edit_id, "reject")
    assert not outside.exists()


def test_unknown_and_invalid_ids(ws: Workspace) -> None:
    with pytest.raises(EditNotFound):
        decide(ws.root, "0123456789abcdef", "accept")
    with pytest.raises(ValueError):
        decide(ws.root, "../../etc", "accept")
    assert list_edits(ws.root, ["0123456789abcdef"])["0123456789abcdef"]["status"] == "unknown"


def test_extension_markers_reach_the_agent_and_the_log(ws: Workspace) -> None:
    edit_id = _edit(ws, "src/app.py", "x = 1", "x = 10")
    directory = pending_dir(ws.root)
    # Reject a pending edit through its persisted decision marker.
    for suffix in (".json", ".original", ".proposed"):
        (directory / f"{edit_id}{suffix}").unlink()
    (directory / f"{edit_id}.rejected").write_text(
        json.dumps({"id": edit_id, "path": "src/app.py", "decision": "rejected", "decided_at": 1.0})
    )
    assert list_edits(ws.root, [edit_id])[edit_id]["status"] == "rejected"
    assert "REJECTED" in decisions_note(ws.root)
    assert not (directory / f"{edit_id}.rejected").exists()
    assert list_edits(ws.root, [edit_id])[edit_id]["status"] == "rejected"


def test_prune_drops_old_and_excess_entries(ws: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pe, "MAX_PENDING", 2)
    monkeypatch.setattr(pe, "MAX_LOG_LINES", 3)
    ids = []
    for i in range(4):
        ids.append(_edit(ws, "src/app.py", f"x = {i + 1}" if i == 0 else f"x = {i}0", f"x = {i + 1}0"))
        time.sleep(0.01)
    directory = pending_dir(ws.root)
    # edit_file prunes as it goes: only the newest MAX_PENDING stay.
    assert sorted(p.stem for p in directory.glob("*.json")) == sorted(ids[-2:])
    # Age: everything older than a week goes.
    prune(ws.root, now=time.time() + pe.MAX_AGE_SECONDS + 10)
    assert list(directory.glob("*.json")) == []
    # Orphan halves and an over-long log are cleaned up too.
    (directory / "deadbeefdeadbeef.original").write_text("x")
    (directory / pe.DECISIONS_LOG).write_text("".join(f'{{"id": "{i}"}}\n' for i in range(10)))
    prune(ws.root, now=time.time() + 3600)
    assert not (directory / "deadbeefdeadbeef.original").exists()
    assert len((directory / pe.DECISIONS_LOG).read_text().splitlines()) == 3


def test_agent_environment_note_carries_decisions(tmp_path: Path) -> None:
    from codeagents.core.orchestrator import AgentCore

    agent = AgentCore.from_workspace(tmp_path)
    try:
        (tmp_path / "a.py").write_text("v = 1\n", encoding="utf-8")
        edit_id = _edit(agent.workspace, "a.py", "v = 1", "v = 2")
        decide(tmp_path, edit_id, "reject")
        note = agent._environment_note()
        assert "REJECTED and reverted: a.py" in note and note.endswith("</environment>")
        assert "REJECTED" not in agent._environment_note()
    finally:
        agent.shutdown()


# ── HTTP ─────────────────────────────────────────────────────────────────


@pytest.fixture
def server(tmp_path: Path):
    from codeagents.observability.request_log import ServiceRequestLogger
    from codeagents.stores.chat import ChatStore
    from codeagents.stores.projects import ProjectStore
    from codeagents.surfaces.http.runs import AgentPool, EventBus, RunManager
    from codeagents.surfaces.http.server import AgentRequestHandler, ReusableThreadingHTTPServer

    project_root = tmp_path / "proj"
    project_root.mkdir()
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
    project = projects.create(project_root)
    chat = store.create(title="t", meta={"project_id": project.id})
    srv = ReusableThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield SimpleNamespace(port=srv.server_address[1], chat_id=chat.id, root=project_root.resolve())
    H.run_manager.shutdown(timeout=1)
    srv.shutdown()
    srv.server_close()


def _req(port: int, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Content-Type": "application/json"} if body is not None else {}
    conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, json.loads(raw) if raw else {}


def test_http_accept_reject_and_status(server: SimpleNamespace) -> None:
    root = server.root
    (root / "page.html").write_text("<h1>old</h1>\n", encoding="utf-8")
    ws = Workspace.from_path(root)
    first = _edit(ws, "page.html", "old", "new")
    base = f"/chats/{server.chat_id}/edits"

    status, body = _req(server.port, "GET", f"{base}?ids={first}")
    assert status == 200 and body["edits"][first]["status"] == "pending"
    assert body["edits"][first]["added"] == 1

    status, body = _req(server.port, "POST", f"{base}/{first}/reject", {})
    assert status == 200 and body["edit"]["status"] == "rejected"
    assert (root / "page.html").read_text() == "<h1>old</h1>\n"

    second = _edit(ws, "page.html", "old", "newer")
    (root / "page.html").write_text("hand edit\n", encoding="utf-8")
    status, body = _req(server.port, "POST", f"{base}/{second}/reject", {})
    assert status == 409 and body["error"] == "edit_conflict"
    assert "changed after this edit" in body["message"]

    status, body = _req(server.port, "POST", f"{base}/{second}/accept", {})
    assert status == 200 and body["edit"]["status"] == "accepted"

    status, body = _req(server.port, "POST", f"{base}/0123456789abcdef/accept", {})
    assert status == 404 and body["error"] == "edit_not_found"
    status, _ = _req(server.port, "GET", f"{base}?ids=../x")
    assert status == 400
    status, _ = _req(server.port, "GET", "/chats/nope-chat/edits")
    assert status == 404
