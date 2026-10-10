"""chg-approve: exact/pattern "remember", destructive commands, rm → Trash."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from codeagents.core import routing
from codeagents.core.command_policy import (
    destructive_reason,
    pattern_matches,
    pattern_problem,
    suggest_pattern,
)
from codeagents.core.orchestrator import AgentCore
from codeagents.core.permissions import Permission, PermissionPolicy
from codeagents.core.stream_events import StreamToolPendingEvent, stream_event_to_json
from codeagents.core.workspace import Workspace
from codeagents.tools import trash
from codeagents.tools.filesystem import rm
from codeagents.tools.shell import bash_refusal, wants_unsandboxed


@pytest.mark.parametrize(
    "command",
    [
        "find . -name '*.pyc' -delete",
        "find build -type f -exec unlink {} +",
        "git clean -fdx",
        "git -C repo clean -f",
        "git reset --hard HEAD~3",
        "git checkout -- src/app.py",
        "git checkout .",
        "git restore src/",
        "git stash drop",
        "git branch -D feature",
        "git push --force origin main",
        "git push origin :old-branch",
        "git rm -r --cached x",
        "python3 -c \"import shutil; shutil.rmtree('build')\"",
        "python -c 'import os; os.remove(\"a.txt\")'",
        "python3 -c 'from pathlib import Path; Path(\"x\").unlink()'",
        "node -e \"require('fs').rmSync('dist', {recursive: true})\"",
        "npx rimraf dist",
        "rsync -a --delete src/ dst/",
        "dd if=/dev/zero of=disk.img bs=1m count=1",
        "rmdir build",
        "unlink link.txt",
        "ls | xargs unlink",
        "shred secret.txt",
        "truncate -s 0 app.log",
        "diskutil eraseDisk APFS X disk4",
    ],
)
def test_destructive_commands_are_detected(command: str) -> None:
    assert destructive_reason(command), command


@pytest.mark.parametrize(
    "command",
    [
        "python3 -m pytest -q",
        "npm install",
        "git status",
        "git commit -m 'remove old docs'",
        "git checkout -b feature",
        "git push origin main",
        "node --check game.js",
        "ls -la",
        "cat README.md",
        "echo firmware",
        "grep -rn delete src",
        "cargo build --release",
    ],
)
def test_benign_commands_are_not_destructive(command: str) -> None:
    assert destructive_reason(command) is None, command


@pytest.mark.parametrize(
    "command",
    ["rm -rf x", "/bin/rm x", "\\rm x", "sudo rm x", "ls | xargs rm", "command rm x", "'rm' -f x",
     "find . -exec rm {} \\;", "cd a && rm b"],
)
def test_bash_refuses_rm_in_any_spelling(command: str) -> None:
    assert bash_refusal(command)


def test_bash_does_not_refuse_rm_lookalikes() -> None:
    for command in ("npm run format", "echo farm", "rmdir x", "ls -R", "git log --format=%h"):
        assert bash_refusal(command) is None, command


def test_suggest_pattern() -> None:
    assert suggest_pattern(["python3", "-m", "pytest", "tests", "-q"]) == "python3 -m pytest *"
    assert suggest_pattern(["npm", "run", "build"]) == "npm run build *"
    assert suggest_pattern(["git", "status"]) == "git status *"
    assert suggest_pattern(["node", "--check", "game.js"]) == "node --check *"
    assert suggest_pattern(["ls", "-la", "src"]) == "ls *"
    for argv in (
        ["python3", "script.py"],
        ["python3", "-c", "print(1)"],
        ["node", "server.js"],
        ["bash", "-c", "x"],
        ["npm", "exec"],
        ["git", "-c", "core.pager=x", "log"],
        ["./run.sh"],
    ):
        assert suggest_pattern(argv) is None, argv


def test_pattern_problem_rejects_broad_patterns() -> None:
    for pattern in ("python3 *", "node -e *", "python3 -c *", "python3 -m *", "npm run *", "*",
                    "/usr/bin/python3 -m pytest *", "git *"):
        assert pattern_problem(pattern), pattern
    for pattern in ("python3 -m pytest *", "ls *", "git status *", "npm run build *", "echo hi"):
        assert pattern_problem(pattern) is None, pattern


def test_pattern_matching_is_token_prefix() -> None:
    assert pattern_matches("python3 -m pytest *", ["python3", "-m", "pytest"])
    assert pattern_matches("python3 -m pytest *", ["python3", "-m", "pytest", "-k", "x"])
    assert not pattern_matches("python3 -m pytest *", ["python3", "-m", "pytest_evil"])
    assert not pattern_matches("python3 -m pytest *", ["python3", "-c", "x"])
    assert pattern_matches("echo hi", ["echo", "hi"])
    assert not pattern_matches("echo hi", ["echo", "hi", "there"])


def _agent(tmp_path: Path, **policy: Any) -> AgentCore:
    return AgentCore(workspace=Workspace.from_path(tmp_path), policy=PermissionPolicy(**policy))


def test_destructive_commands_always_ask_and_are_never_remembered(tmp_path: Path) -> None:
    agent = _agent(tmp_path, allow_shell_dangerous=True)
    spec = agent.tools.get("bash")
    args = {"command": "git clean -fdx"}
    agent.approvals.approve_shell_command(["git", "clean", "-fdx"], spec.permission)
    needs, warning = agent._confirmation_requirements("bash", args, spec)
    assert needs is True and "destructive" in warning
    assert agent._remember_supported("bash", args) is False
    assert agent.call_tool("bash", args).confirmation_required is True
    # Plain dev commands follow the policy (allowed here).
    assert agent._confirmation_requirements("bash", {"command": "git status"}, spec) == (False, "")


def test_rm_in_bash_skips_the_prompt_because_bash_refuses_it(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    result = agent.call_tool("bash", {"command": "rm -rf src"})
    assert result.confirmation_required is False
    assert "rm tool" in result.result["error"]


def test_unsandboxed_run_needs_a_fresh_approval(tmp_path: Path) -> None:
    agent = _agent(tmp_path, allow_shell_dangerous=True)
    spec = agent.tools.get("bash")
    args = {"command": "touch ~/x", "sandbox": False}
    needs, warning = agent._confirmation_requirements("bash", args, spec)
    assert needs and "OUTSIDE the bash sandbox" in warning
    assert agent._remember_supported("bash", args) is False
    assert wants_unsandboxed({"sandbox": "false"}) and not wants_unsandboxed({"sandbox": True})


def test_remember_persists_exact_command_or_valid_pattern(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    spec = agent.tools.get("bash")
    args = {"command": "python3 -m pytest tests -q"}
    assert agent._suggested_remember_pattern("bash", args) == "python3 -m pytest *"

    # Too broad → falls back to the exact command.
    label = agent._persist_remembered_approval("bash", args, spec, pattern="python3 *")
    assert label == "shell command `python3 -m pytest tests -q`"
    assert agent._confirmation_requirements("bash", args, spec) == (False, "")
    other = {"command": "python3 -m pytest other"}
    assert agent._confirmation_requirements("bash", other, spec)[0] is True

    label = agent._persist_remembered_approval("bash", args, spec, pattern="python3 -m pytest *")
    assert label == "shell commands matching `python3 -m pytest *`"
    assert agent._confirmation_requirements("bash", other, spec) == (False, "")
    arbitrary = {"command": "python3 -c 'import os'"}
    assert agent._confirmation_requirements("bash", arbitrary, spec)[0] is True

    stored = json.loads((tmp_path / ".codeagents" / "approvals.json").read_text())
    assert "python3 -m pytest tests -q" in stored["shell_exact"]
    assert "python3 -m pytest *" in stored["shell_patterns"]


def test_pattern_that_does_not_cover_the_command_is_not_stored(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    spec = agent.tools.get("bash")
    label = agent._persist_remembered_approval(
        "bash", {"command": "npm test"}, spec, pattern="git status *"
    )
    assert label == "shell command `npm test`"


def test_confirmation_decision_carries_pattern() -> None:
    import queue

    q: queue.Queue = queue.Queue(maxsize=1)
    routing._PENDING_DECISIONS["d-pattern"] = q
    try:
        assert routing.submit_confirmation(
            "d-pattern", True, remember=True, remember_pattern=" python3 -m pytest * "
        )
        decision = q.get_nowait()
    finally:
        routing._PENDING_DECISIONS.pop("d-pattern", None)
    assert decision.remember and decision.remember_pattern == "python3 -m pytest *"


def test_pending_event_exposes_suggested_pattern() -> None:
    event = StreamToolPendingEvent(
        decision_id="d", name="bash", arguments="{}", remember_supported=True,
        remember_pattern="npm run build *",
    )
    assert stream_event_to_json(event)["remember_pattern"] == "npm run build *"
    plain = StreamToolPendingEvent(decision_id="d", name="bash", arguments="{}")
    assert "remember_pattern" not in stream_event_to_json(plain)


# ── rm → Trash ────────────────────────────────────────────────────────


def test_rm_moves_files_to_trash(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    (ws_root / "build").mkdir(parents=True)
    (ws_root / "build" / "out.js").write_text("x", encoding="utf-8")
    (ws_root / "notes.txt").write_text("keep me", encoding="utf-8")
    ws = Workspace.from_path(ws_root)
    trash_dir = Path(__import__("os").environ["CODEAGENTS_TRASH_DIR"])

    out = rm(ws, {"path": "notes.txt"})
    assert out["status"] == "removed" and not (ws_root / "notes.txt").exists()
    assert Path(out["moved_to"]).read_text(encoding="utf-8") == "keep me"
    assert Path(out["moved_to"]).parent == trash_dir

    (ws_root / "notes.txt").write_text("second", encoding="utf-8")
    second = rm(ws, {"path": "notes.txt"})
    assert second["moved_to"] != out["moved_to"]  # no clobbering in the Trash

    assert "Pass recursive=true" in rm(ws, {"path": "build"})["error"]
    out = rm(ws, {"path": "build", "recursive": True})
    assert out["kind"] == "directory" and (Path(out["moved_to"]) / "out.js").exists()


def test_trash_falls_back_to_workspace_dir_off_macos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CODEAGENTS_TRASH_DIR")
    monkeypatch.setattr(trash.sys, "platform", "linux")
    victim = tmp_path / "a.txt"
    victim.write_text("x", encoding="utf-8")
    where = trash.move_to_trash(victim, workspace_root=tmp_path)
    assert ".codeagents/trash" in where and Path(where).read_text(encoding="utf-8") == "x"


def test_trash_uses_nsfilemanager_on_macos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CODEAGENTS_TRASH_DIR")
    monkeypatch.setattr(trash.sys, "platform", "darwin")
    victim = tmp_path / "a.txt"
    victim.write_text("x", encoding="utf-8")
    fake_trash = tmp_path / "FakeTrash"
    fake_trash.mkdir()
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **_k: Any) -> subprocess.CompletedProcess:
        calls.append(argv)
        Path(argv[-1]).rename(fake_trash / Path(argv[-1]).name)
        return subprocess.CompletedProcess(argv, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(trash.subprocess, "run", fake_run)
    assert trash.move_to_trash(victim, workspace_root=tmp_path) == "Trash"
    assert calls and calls[0][:3] == ["osascript", "-l", "JavaScript"]
    assert (fake_trash / "a.txt").exists()


def test_rm_tool_needs_confirmation_and_moves_to_trash(tmp_path: Path) -> None:
    (tmp_path / "file.txt").write_text("hello\n", encoding="utf-8")
    agent = AgentCore.from_workspace(tmp_path)
    assert agent.call_tool("rm", {"path": "file.txt"}).confirmation_required is True
    agent.approvals.approve_tool("rm", Permission.SHELL_DANGEROUS)
    result = agent.call_tool("rm", {"path": "file.txt"})
    assert result.result["status"] == "removed" and result.result["moved_to"]
    assert not (tmp_path / "file.txt").exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Trash")
def test_trash_script_is_valid_jxa() -> None:
    # Syntax-check the JXA without trashing anything (a missing file → "fail").
    out = subprocess.run(
        ["osascript", "-l", "JavaScript", "-e", trash._JXA_TRASH, "/nonexistent/codeagents-x"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert out.returncode == 0 and out.stdout.strip() == "fail"
