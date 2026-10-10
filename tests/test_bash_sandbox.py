"""chg-approve: agent bash under macOS sandbox-exec.

The real-command tests need macOS; the profile/plumbing tests run anywhere.
"""

from __future__ import annotations

import json
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

from codeagents.core.permissions import PermissionPolicy, SandboxSettings
from codeagents.core.workspace import Workspace
from codeagents.tools import sandbox as sandbox_mod
from codeagents.tools import shell
from codeagents.tools.shell import dangerous_shell

needs_sandbox = pytest.mark.skipif(
    not sandbox_mod.sandbox_available(), reason="sandbox-exec is macOS-only"
)


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    root = tmp_path / "project"
    root.mkdir()
    return Workspace.from_path(root)


def test_sandbox_can_be_switched_off(monkeypatch: pytest.MonkeyPatch, ws: Workspace) -> None:
    monkeypatch.setenv("CODEAGENTS_BASH_SANDBOX", "0")
    assert sandbox_mod.build_sandbox(ws) is None
    monkeypatch.delenv("CODEAGENTS_BASH_SANDBOX")
    monkeypatch.setattr(
        "codeagents.core.permissions.load_default_policy",
        lambda: PermissionPolicy(sandbox=SandboxSettings(bash=False)),
    )
    assert sandbox_mod.sandbox_enabled() is False


def test_profile_lists_workspace_caches_and_protects_state(
    monkeypatch: pytest.MonkeyPatch, ws: Workspace, tmp_path: Path
) -> None:
    monkeypatch.setattr(sandbox_mod, "sandbox_available", lambda: True)
    monkeypatch.setenv("CODEAGENTS_BASH_SANDBOX", "1")
    extra = tmp_path / "extra"
    monkeypatch.setattr(
        "codeagents.core.permissions.load_default_policy",
        lambda: PermissionPolicy(sandbox=SandboxSettings(extra_writable=(str(extra),))),
    )
    box = sandbox_mod.build_sandbox(ws)
    assert box is not None
    root = str(ws.root.resolve())
    assert box.writable[0] == root
    assert "/private/tmp" in box.writable and "/private/var/folders" in box.writable
    assert str((Path.home() / ".npm").resolve()) in box.writable
    assert str((Path.home() / "Library/Caches").resolve()) in box.writable
    assert str(extra.resolve()) in box.writable
    assert f"{root}/.codeagents" in box.read_only
    argv = box.wrap(["/bin/bash", "-c", "true"])
    assert argv[0] == "sandbox-exec" and argv[-3:] == ["/bin/bash", "-c", "true"]
    assert f"W0={root}" in argv
    profile = box.profile()
    assert "(deny file-write*)" in profile and '(subpath (param "W0"))' in profile
    # The state dir deny comes after the allow so it wins.
    assert profile.index('(param "R0")') > profile.index('(param "W0")')


def test_git_worktree_dirs_are_writable_hooks_are_not(tmp_path: Path) -> None:
    main_git = tmp_path / "main" / ".git"
    (main_git / "hooks").mkdir(parents=True)
    wt_git = main_git / "worktrees" / "wt"
    wt_git.mkdir(parents=True)
    (wt_git / "commondir").write_text("../..\n", encoding="utf-8")
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / ".git").write_text(f"gitdir: {wt_git}\n", encoding="utf-8")
    writable, hooks = sandbox_mod._git_dirs(wt)
    assert str(wt_git.resolve()) in writable and str(main_git.resolve()) in writable
    assert hooks == [str((main_git / "hooks").resolve())]


def test_unsandboxed_flag_skips_the_wrapper(monkeypatch: pytest.MonkeyPatch, ws: Workspace) -> None:
    seen: list[list[str]] = []

    def fake_run(argv: list[str], **_k: Any) -> dict[str, Any]:
        seen.append(argv)
        return {"exit_code": 0, "stdout": "", "stderr": ""}

    monkeypatch.setattr(shell, "_run", fake_run)
    monkeypatch.setattr(
        shell, "build_sandbox", lambda _ws: sandbox_mod.BashSandbox(writable=("/w",), read_only=())
    )
    dangerous_shell(ws, {"command": "true"})
    dangerous_shell(ws, {"command": "true", "sandbox": False})
    assert seen[0][0] == "sandbox-exec"
    assert seen[1][0] == "/bin/bash"


def test_background_bash_is_refused_and_sandboxed_like_foreground(
    monkeypatch: pytest.MonkeyPatch, ws: Workspace
) -> None:
    from codeagents.tools import processes

    started: list[list[str]] = []

    def fake_start(_ws: Workspace, argv: list[str], **_k: Any) -> dict[str, Any]:
        started.append(argv)
        return {"id": "p1", "status": "running"}

    monkeypatch.setattr(processes, "start_background", fake_start)
    monkeypatch.setattr(
        shell, "build_sandbox", lambda _ws: sandbox_mod.BashSandbox(writable=("/w",), read_only=())
    )
    refused = dangerous_shell(ws, {"command": "sleep 1; rm -rf build", "background": True})
    assert "rm" in refused["error"] and not started
    dangerous_shell(ws, {"command": "python3 -m http.server 8000", "background": True})
    dangerous_shell(ws, {"command": "npm run dev", "background": True, "sandbox": False})
    assert started[0][0] == "sandbox-exec" and started[0][-1] == "python3 -m http.server 8000"
    assert started[1] == ["/bin/bash", "-c", "npm run dev"]


# ── real commands under sandbox-exec ──────────────────────────────────


def _bash(ws: Workspace, command: str, timeout: int = 180) -> dict[str, Any]:
    return dangerous_shell(ws, {"command": command, "timeout": timeout})


@needs_sandbox
def test_writes_outside_workspace_are_blocked_with_hint(ws: Workspace) -> None:
    probe = Path.home() / f".codeagents-sandbox-probe-{uuid.uuid4().hex[:8]}"
    try:
        out = _bash(ws, f"touch {probe}")
        assert out["exit_code"] != 0
        assert not probe.exists()
        assert "sandbox=false" in out["sandbox"]
    finally:
        probe.unlink(missing_ok=True)
    out = _bash(ws, "mkdir -p .codeagents && echo '{}' > .codeagents/approvals.json")
    assert out["exit_code"] != 0 and "sandbox" in out
    ok = _bash(ws, "mkdir -p src && echo hi > src/a.txt && cat src/a.txt")
    assert ok["exit_code"] == 0 and ok["stdout"].strip() == "hi" and "sandbox" not in ok


@needs_sandbox
def test_python_pytest_runs_in_sandbox(ws: Workspace) -> None:
    (ws.root / "test_ok.py").write_text("def test_ok():\n    assert 1 + 1 == 2\n", encoding="utf-8")
    out = _bash(ws, f"{sys.executable} -m pytest -q test_ok.py")
    assert out["exit_code"] == 0, out
    assert "1 passed" in out["stdout"]
    assert (ws.root / ".pytest_cache").exists()


@needs_sandbox
@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_status_and_commit_run_in_sandbox(ws: Workspace) -> None:
    (ws.root / "a.txt").write_text("a\n", encoding="utf-8")
    out = _bash(
        ws,
        "git init -q && git add a.txt && "
        "git -c user.name=t -c user.email=t@example.com commit -qm init && git status --short "
        "&& git log --oneline | wc -l",
    )
    assert out["exit_code"] == 0, out
    assert out["stdout"].strip().endswith("1")


@needs_sandbox
@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_node_check_runs_in_sandbox(ws: Workspace) -> None:
    (ws.root / "game.js").write_text("const x = 1;\nconsole.log(x);\n", encoding="utf-8")
    assert _bash(ws, "node --check game.js")["exit_code"] == 0
    (ws.root / "bad.js").write_text("const = ;\n", encoding="utf-8")
    bad = _bash(ws, "node --check bad.js")
    assert bad["exit_code"] != 0 and "sandbox" not in bad


@needs_sandbox
@pytest.mark.skipif(shutil.which("npm") is None, reason="npm not installed")
def test_npm_install_runs_in_sandbox(ws: Workspace) -> None:
    (ws.root / "package.json").write_text(
        json.dumps({"name": "demo", "version": "1.0.0", "private": True}), encoding="utf-8"
    )
    out = _bash(ws, "npm install --offline --no-audit --no-fund")
    assert out["exit_code"] == 0, out
    assert (ws.root / "package-lock.json").exists()
