"""Addressable whole-line edits through the existing filesystem tools."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import pytest

from codeagents.core import pending_edits
from codeagents.core.orchestrator import AgentCore
from codeagents.core.workspace import Workspace, WorkspaceError
from codeagents.tools import filesystem as fs
from codeagents.tools.native_code import register_code_tools


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"head\nrepeat\nrepeat\ntail")
    return Workspace.from_path(tmp_path)


def select(ws, offset=2, limit=1, path="a.txt"):
    return fs.read_file(ws, {"path": path, "offset": offset, "limit": limit, "for_edit": True})


def replace(ws, selection, new_text, path="a.txt"):
    return fs.edit_file(ws, {"path": path, "selection_id": selection, "new_text": new_text})


def test_default_read_and_selected_read(ws):
    expected = {"path": "a.txt", "total_lines": 4, "content": "3|repeat\n4|tail"}
    plain = fs.read_file(ws, {"path": "a.txt", "offset": 3, "limit": 200})
    assert plain == expected
    selected = select(ws, 3, 200)
    token = selected.pop("selection_id")
    assert "ALL 2 selected lines (3-4)" in selected.pop("selection_scope")
    assert selected == expected
    assert len(token) < 32
    assert not (ws.root / ".codeagents").exists()
    assert replace(ws, token, "repeat\ntail") == {
        "status": "noop", "path": "a.txt", "edits_applied": 1, "diff": "",
    }


def test_conflict_returns_reviewable_current_lines_without_changing_file(ws):
    old = select(ws)["selection_id"]
    path = ws.root / "a.txt"
    path.write_text("head\nchanged\ntail\n")
    failure = replace(ws, old, "replacement")
    current = failure["current_selection"]
    assert current["content"] == "2|changed"
    assert current["selection_id"] != old
    assert path.read_text() == "head\nchanged\ntail\n"
    assert replace(ws, current["selection_id"], "replacement")["status"] == "edited"


def test_stale_selection_omits_large_preview(ws):
    old = select(ws)["selection_id"]
    (ws.root / "a.txt").write_text("head\n" + "x" * 3000)
    failure = replace(ws, old, "replacement")
    assert "stale" in failure["error"].lower()
    assert "current_selection" not in failure


def test_registered_edit_confirmation_checkpoint_diagnostics_and_rollback(ws):
    agent = AgentCore.from_workspace(ws.root)
    lsp = Mock()
    lsp.diagnostics.return_value = [{"message": "test diagnostic"}]
    register_code_tools(agent.tools, agent.workspace, lsp=lsp)
    read = agent.call_tool("read_file", {"path": "a.txt", "offset": 3, "limit": 1, "for_edit": True})
    assert not read.confirmation_required
    args = {"path": "a.txt", "selection_id": read.result["selection_id"], "new_text": "changed"}
    before = (ws.root / "a.txt").read_bytes()
    agent.policy.allow_workspace_write = False
    assert agent.call_tool("edit_file", args).confirmation_required
    assert (ws.root / "a.txt").read_bytes() == before
    assert not pending_edits.list_edits(ws.root)
    agent.approvals.approve_tool("edit_file", agent.tools.get("edit_file").permission)
    result = agent.call_tool("edit_file", args).result
    assert result["status"] == "edited" and result["edits_applied"] == 1
    assert "+changed" in result["diff"] and "-repeat" in result["diff"]
    assert result["diagnostics"] == lsp.diagnostics.return_value
    lsp.diagnostics.assert_called_once_with(ws.root / "a.txt")
    assert (ws.root / "a.txt").read_bytes() == b"head\nrepeat\nchanged\ntail"
    assert pending_edits.decide(ws.root, result["pending_edit_id"], "reject")["status"] == "rejected"
    assert (ws.root / "a.txt").read_bytes() == before


@pytest.mark.parametrize(("before", "offset", "limit", "replacement", "after"), [
    (b"h\r\ns\r\nt", 2, 1, "x\ny\n", b"h\r\nx\r\ny\r\nt"),
    (b"h\r\ns", 2, 1, "x\ny", b"h\r\nx\r\ny"),
    (b"h\rs\rt", 2, 1, "\n", b"h\r\rt"),
    (b"h\rs\r\nt\nu", 2, 2, "x\ny", b"h\rx\r\ny\nu"),
    (b"h\r\ns\r\nt", 2, 1, "", b"h\r\nt"),
    (b"s", 1, 1, "", b""),
    ("начало\nконец".encode(), 2, 1, "готово", "начало\nготово".encode()),
])
def test_line_boundaries_and_checkpoint_bytes(ws, before, offset, limit, replacement, after):
    path = ws.root / "a.txt"
    path.write_bytes(before)
    path.chmod(0o750)
    token = select(ws, offset, limit)["selection_id"]
    result = replace(ws, token, replacement)
    assert path.read_bytes() == after
    assert path.stat().st_mode & 0o777 == 0o750
    checkpoint = pending_edits.pending_dir(ws.root) / result["pending_edit_id"]
    assert checkpoint.with_suffix(".original").read_bytes() == before
    assert checkpoint.with_suffix(".proposed").read_bytes() == after


def test_stale_file_foreign_path_scope_and_range(ws):
    a = ws.root / "a.txt"
    other = ws.root / "b.txt"
    other.write_bytes(a.read_bytes())
    token = select(ws)["selection_id"]
    assert "error" in replace(ws, token, "bad", "b.txt")
    assert "error" in replace(ws, token.replace("2-2-", "3-3-"), "bad")
    foreign = Workspace(ws.root, chat_id="other-chat")
    assert "error" in replace(foreign, token, "bad")
    assert a.read_bytes() == other.read_bytes()
    for changed in [b"head\nother\nrepeat\ntail", b"head\r\nrepeat\nrepeat\ntail", b"\xff"]:
        a.write_bytes(changed)
        assert "stale" in replace(ws, token, "bad")["error"].lower()
        assert a.read_bytes() == changed
    assert not pending_edits.list_edits(ws.root)


def test_selection_takes_precedence_over_redundant_old_text(ws):
    args = {
        "path": "a.txt", "selection_id": select(ws, 3)["selection_id"],
        "old_text": "repeat", "new_text": "changed",
    }
    assert fs.edit_file(ws, args)["status"] == "edited"
    expected = b"head\nrepeat\nchanged\ntail"
    assert (ws.root / "a.txt").read_bytes() == expected
    assert "stale" in fs.edit_file(ws, args)["error"].lower()
    assert (ws.root / "a.txt").read_bytes() == expected


@pytest.mark.parametrize("extra", [{"edits": []}, {"new_text": None}])
def test_ambiguous_or_missing_replacement_fails_closed(ws, extra):
    token = select(ws)["selection_id"]
    args = {"path": "a.txt", "selection_id": token}
    for invalid in [args, {**args, "new_text": "bad", **extra}, {**args, "selection_id": "??", "new_text": ""}]:
        assert "error" in fs.edit_file(ws, invalid)
    assert (ws.root / "a.txt").read_bytes() == b"head\nrepeat\nrepeat\ntail"
    assert not pending_edits.list_edits(ws.root)


@pytest.mark.parametrize(("offset", "limit"), [(0, 2), (1, 0), (5, 2)])
def test_invalid_selection_range(ws, offset, limit):
    assert "error" in select(ws, offset, limit)


def test_workspace_checks_apply_to_selection(ws):
    token = select(ws)["selection_id"]
    for path in [".git/config", "../outside.txt"]:
        with pytest.raises(WorkspaceError):
            select(ws, path=path)
        with pytest.raises(WorkspaceError):
            replace(ws, token, "bad", path)


def test_atomic_write_failure_leaves_no_proposal(ws, monkeypatch):
    token = select(ws)["selection_id"]
    monkeypatch.setattr(pending_edits.os, "replace", Mock(side_effect=OSError("write failed")))
    with pytest.raises(OSError, match="write failed"):
        replace(ws, token, "changed")
    assert (ws.root / "a.txt").read_bytes() == b"head\nrepeat\nrepeat\ntail"
    assert not pending_edits.list_edits(ws.root)
    assert not list(ws.root.glob("*.tmp"))


@pytest.mark.parametrize("first_action", ["edit", "reject"])
def test_concurrent_agent_cannot_overwrite_commit(ws, monkeypatch, first_action):
    second_ws = Workspace(ws.root, chat_id="second")
    first_id = select(ws)["selection_id"]
    if first_action == "reject":
        edit_id = replace(ws, first_id, "under review")["pending_edit_id"]
    second_id = select(second_ws)["selection_id"]
    at_replace, at_second_lock, release = Event(), Event(), Event()
    os_replace, flock = pending_edits.os.replace, pending_edits.fcntl.flock

    def paused_commit(source, target):
        at_replace.set()
        assert release.wait(5)
        os_replace(source, target)

    def observed_lock(fd, operation):
        if at_replace.is_set():
            at_second_lock.set()
        return flock(fd, operation)

    monkeypatch.setattr(pending_edits.os, "replace", paused_commit)
    monkeypatch.setattr(pending_edits.fcntl, "flock", observed_lock)
    with ThreadPoolExecutor(2) as pool:
        if first_action == "reject":
            first = pool.submit(pending_edits.decide, ws.root, edit_id, "reject")
            expected_status, expected_line = "rejected", b"repeat"
        else:
            first = pool.submit(replace, ws, first_id, "agent one")
            expected_status, expected_line = "edited", b"agent one"
        try:
            assert at_replace.wait(5)
            second = pool.submit(replace, second_ws, second_id, "agent two")
            assert at_second_lock.wait(5)
        finally:
            release.set()
        assert first.result()["status"] == expected_status
        assert "stale" in second.result()["error"].lower()
    assert (ws.root / "a.txt").read_bytes() == b"head\n" + expected_line + b"\nrepeat\ntail"
    assert len(pending_edits.list_edits(ws.root)) == 1


def test_intervening_write_while_staging_aborts_without_checkpoint(ws, monkeypatch):
    token = select(ws)["selection_id"]
    copymode = pending_edits.shutil.copymode

    def intervening_write(source, temporary):
        copymode(source, temporary)
        source.write_bytes(b"another writer\r\n")

    monkeypatch.setattr(pending_edits.shutil, "copymode", intervening_write)
    assert "stale" in replace(ws, token, "late edit")["error"].lower()
    assert (ws.root / "a.txt").read_bytes() == b"another writer\r\n"
    assert not pending_edits.list_edits(ws.root)
    assert not list(ws.root.glob("*.tmp"))


def test_legacy_edit_and_batch_invalidate_prior_selection(ws):
    for alternative in [
        {"old_text": "head", "new_text": "heading"},
        {"edits": [{"line": 2, "old_lines": ["repeat"], "new_lines": ["new"]}]},
    ]:
        token = select(ws, 4)["selection_id"]
        assert fs.edit_file(ws, {"path": "a.txt", **alternative})["status"] == "edited"
        assert "stale" in replace(ws, token, "late edit")["error"].lower()
    assert (ws.root / "a.txt").read_bytes() == b"heading\nnew\nrepeat\ntail"


def test_reject_restores_crlf_byte_for_byte(ws):
    path = ws.root / "a.txt"
    before = b"head\r\nrepeat\r\ntail"
    path.write_bytes(before)
    path.chmod(0o750)
    result = replace(ws, select(ws)["selection_id"], "changed")
    pending_edits.decide(ws.root, result["pending_edit_id"], "reject")
    assert path.read_bytes() == before
    assert path.stat().st_mode & 0o777 == 0o750


def test_reject_preserves_later_line_ending_change(ws):
    path = ws.root / "a.txt"
    path.write_bytes(b"head\r\nsame\r\ntail")
    edit_id = replace(ws, select(ws)["selection_id"], "changed")["pending_edit_id"]
    later = b"head\nchanged\ntail"
    path.write_bytes(later)
    with pytest.raises(pending_edits.EditConflict, match="changed after this edit"):
        pending_edits.decide(ws.root, edit_id, "reject")
    assert path.read_bytes() == later
    assert pending_edits.list_edits(ws.root)[edit_id]["status"] == "pending"
