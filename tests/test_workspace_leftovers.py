"""What chats leave in a workspace: context spill dirs and background-process logs."""

from __future__ import annotations

import os
import time
from pathlib import Path

from sessions_fakes import FakeFactory
from test_sessions_http import Harness

from codeagents.core.conversation.compaction import prune_spill_dirs, spill, spill_dir
from codeagents.surfaces.http.server import prune_workspace_leftovers
from codeagents.tools.processes import LOG_DIR, ProcessManager, prune_process_logs

DAY = 86_400


def _age(path: Path, days: float) -> None:
    then = time.time() - days * DAY
    os.utime(path, (then, then))


def _spilled(root: Path, chat_id: str) -> Path:
    path = spill(spill_dir(root, chat_id), "call_1", '{"content": "long tool output"}')
    assert path is not None and path.is_file()
    return path.parent


# ── spill dirs ──────────────────────────────────────────────────────────


def test_deleting_a_chat_deletes_its_spill_dir(tmp_path: Path) -> None:
    h = Harness(tmp_path, FakeFactory())
    try:
        chat = h.store.create(title="t")
        other = h.store.create(title="other")
        mine = _spilled(h.ws, chat.id)
        theirs = _spilled(h.ws, other.id)
        status, body = h.request("DELETE", f"/chats/{chat.id}")
        assert (status, body) == (200, {"deleted": chat.id})
        assert not mine.exists()
        assert theirs.is_dir()
    finally:
        h.close()


def test_prune_spill_dirs_drops_only_stale_ones(tmp_path: Path) -> None:
    stale = _spilled(tmp_path, "old-chat")
    fresh = _spilled(tmp_path, "new-chat")
    _age(stale, 15)
    _age(fresh, 13)
    assert prune_spill_dirs(tmp_path) == 1
    assert not stale.exists() and fresh.is_dir()
    assert prune_spill_dirs(tmp_path / "no-such-workspace") == 0


# ── background-process logs ─────────────────────────────────────────────


def _log(root: Path, name: str, days: float) -> Path:
    path = root / LOG_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("output\n", encoding="utf-8")
    _age(path, days)
    return path


def test_prune_process_logs_keeps_fresh_and_running_ones(tmp_path: Path) -> None:
    manager = ProcessManager()
    proc = manager.start(["/bin/sleep", "5"], cwd=tmp_path, root=tmp_path, owner="c")
    try:
        _age(proc.log_path, 30)  # a silent server: old log, still running
        old = _log(tmp_path, "p77.log", 8)
        recent = _log(tmp_path, "p78.log", 6)
        assert prune_process_logs(tmp_path, manager=manager) == 1
        assert not old.exists()
        assert recent.is_file() and proc.log_path.is_file()
    finally:
        manager.kill_all(grace=0.5)


def test_starting_a_process_prunes_stale_logs_of_its_workspace(tmp_path: Path) -> None:
    old = _log(tmp_path, "p91.log", 10)
    manager = ProcessManager()
    try:
        manager.start(["/bin/echo", "hi"], cwd=tmp_path, root=tmp_path, owner="c")
        assert not old.exists()
    finally:
        manager.kill_all(grace=0.5)


def test_server_start_prunes_both_in_every_workspace(tmp_path: Path) -> None:
    roots = [tmp_path / "a", tmp_path / "b"]
    stale_spill = _spilled(roots[0], "gone")
    _age(stale_spill, 20)
    stale_log = _log(roots[1], "p5.log", 9)
    prune_workspace_leftovers([*roots, roots[0]])
    assert not stale_spill.exists()
    assert not stale_log.exists()
