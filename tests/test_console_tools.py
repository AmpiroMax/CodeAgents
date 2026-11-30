from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from codeagents.core.orchestrator import AgentCore
from codeagents.tools.native_code import (
    grep,
    ls,
    pwd,
    read_file,
    rm,
    write_file,
)
from codeagents.core.workspace import Workspace, WorkspaceError

# Hidden aliases removed from the registry (bash / read_file / write_file /
# web_fetch / web_search cover them). They must not come back.
REMOVED_TOOLS = {
    "cat", "head", "tail", "wc", "create_file", "list_directory", "search",
    "mkdir", "mv", "propose_patch", "shell", "safe_shell", "run_python",
    "python_module", "flake8", "pip_install", "run_tests", "conda_env_list",
    "conda_create", "conda_activate", "conda_deactivate", "conda_run",
    "git_diff", "git_status", "curl", "docs_search",
}


def _workspace(path: Path) -> Workspace:
    return Workspace.from_path(path)


def test_console_read_tools(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("one two\nneedle line\nlast line\n", encoding="utf-8")
    workspace = _workspace(tmp_path)

    assert pwd(workspace, {})["cwd"] == str(tmp_path)
    assert "notes.txt" in ls(workspace, {})["entries"]
    window = read_file(workspace, {"path": "notes.txt", "offset": 2, "limit": 1})
    assert window["content"] == "2|needle line"
    assert window["total_lines"] == 3


def test_grep_searches_inside_workspace(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def main():\n    return 'Needle'\n", encoding="utf-8")
    workspace = _workspace(tmp_path)

    result = grep(workspace, {"query": "needle", "path": "src", "ignore_case": True})

    assert result["exit_code"] == 0
    assert "src/app.py" in result["stdout"]
    assert "Needle" in result["stdout"]


def test_grep_without_rg_finds_regex_matches_per_file(tmp_path, monkeypatch):
    monkeypatch.setattr("codeagents.tools.filesystem.shutil.which", lambda _: None)
    workspace = _workspace(tmp_path)
    for name in ("game.cpp", "hud.cpp"):
        (tmp_path / name).write_text("int SCORE;\nint points;\n", encoding="utf-8")
    query = {"query": "score|очки|points", "ignore_case": True, "max_count": 1}
    assert grep(workspace, {**query, "path": "game.cpp"})["stdout"] == "game.cpp:1:int SCORE;\n"
    assert grep(workspace, query)["stdout"].splitlines() == ["game.cpp:1:int SCORE;", "hud.cpp:1:int SCORE;"]
    invalid = grep(workspace, {"query": "("})
    assert invalid["exit_code"] == 2 and invalid["stderr"]


def test_agent_exposes_console_tools(tmp_path: Path) -> None:
    (tmp_path / "file.txt").write_text("hello\n", encoding="utf-8")
    agent = AgentCore.from_workspace(tmp_path)

    names = {tool.name for tool in agent.tools.list(include_disabled=True)}
    assert {"pwd", "ls", "read_file", "grep", "glob_files", "rm", "bash", "web_fetch"}.issubset(names)
    assert not REMOVED_TOOLS & names
    # Every native tool is model-visible; nothing is registered-but-hidden.
    assert not [tool.name for tool in agent.tools.list(include_disabled=True) if not tool.enabled]

    result = agent.call_tool("read_file", {"path": "file.txt"})
    assert result.result["content"] == "1|hello"
    assert result.confirmation_required is False
    rm_spec = agent.tools.get("rm")
    pwd_spec = agent.tools.get("pwd")
    assert "Example:" in rm_spec.description
    assert "rm" in rm_spec.description.lower()
    assert "Example:" in pwd_spec.description

    rm_result = agent.call_tool("rm", {"path": "file.txt"})
    assert rm_result.confirmation_required is True
    assert rm_result.result["status"] == "confirmation_required"
    assert (tmp_path / "file.txt").exists()

    agent.approvals.approve_tool("rm", agent.tools.get("rm").permission)
    remembered_rm = agent.call_tool("rm", {"path": "file.txt"})
    assert remembered_rm.confirmation_required
    assert (tmp_path / "file.txt").exists()

    with pytest.raises(ValueError, match="Unknown tool"):
        agent.call_tool("mkdir", {"path": "created"})


def test_write_file_refuses_protected_paths_case_insensitively(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    for target in (
        ".codeagents/x",
        ".CodeAgents/approvals.json",
        "sub/.codeagents/approvals.json",
        ".git/hooks/pre-commit",
        ".Git/hooks/post-checkout",
        "vendor/lib/.git/config",
    ):
        with pytest.raises(WorkspaceError, match="protected path"):
            write_file(workspace, {"path": target, "content": "#!/bin/sh\nevil\n"})
    assert not any(tmp_path.rglob("*"))


def test_ordinary_write_runs_under_default_config(tmp_path: Path) -> None:
    agent = AgentCore.from_workspace(tmp_path)

    result = agent.call_tool("write_file", {"path": "new.txt", "content": "hello\n"})

    assert not result.confirmation_required
    assert (tmp_path / "new.txt").read_text() == "hello\n"


def test_tool_call_rejects_extra_arguments_before_confirmation(tmp_path: Path) -> None:
    agent = AgentCore.from_workspace(tmp_path)

    result = agent.call_tool(
        "write_file",
        {"path": "new.txt", "content": "x", "unexpected": "nope"},
    )

    assert result.confirmation_required is False
    assert result.result["status"] == "rejected_invalid_arguments"
    assert result.result["extra_arguments"] == ["unexpected"]
    assert "path" in result.result["allowed_arguments"]
    assert not (tmp_path / "new.txt").exists()


def test_tool_schema_disallows_additional_properties(tmp_path: Path) -> None:
    agent = AgentCore.from_workspace(tmp_path)

    specs = {spec.name: spec.to_json_schema() for spec in agent._agent_tools_as_specs()}

    assert specs["write_file"]["function"]["parameters"]["additionalProperties"] is False
    assert "web_fetch" in specs


def test_shell_approval_is_scoped_to_executable(tmp_path: Path) -> None:
    agent = AgentCore.from_workspace(tmp_path)
    permission = agent.tools.get("bash").permission

    # Exercise a workspace with mandatory approval even for inspection.
    agent.policy.allow_shell_inspection = False
    first = agent.call_tool("bash", {"command": "echo 123"})
    assert first.confirmation_required is True
    assert first.result["status"] == "confirmation_required"

    # "Remember" covers exactly the approved command line…
    agent.approvals.approve_shell_command(["echo", "123"], permission)
    remembered = agent.call_tool("bash", {"command": "echo 123"})
    assert remembered.confirmation_required is False
    assert remembered.result["exit_code"] == 0
    assert remembered.result["stdout"].strip() == "123"
    assert agent.call_tool("bash", {"command": "echo 456"}).confirmation_required is True

    compound = agent.call_tool("bash", {"command": "echo 123 && echo unsafe"})
    assert compound.confirmation_required is True
    assert compound.result["status"] == "confirmation_required"

    # …or an explicit pattern; approving one python3 command never allows
    # arbitrary python3 code.
    name = Path(sys.executable).name
    agent.approvals.approve_shell_command([name, "-c", "print(1)"], permission)
    assert agent.call_tool("bash", {"command": f"{name} -c 'print(2)'"}).confirmation_required
    agent.approvals.approve_shell_pattern(f"{name} -m json.tool *", permission)
    assert not agent.approvals.is_shell_command_approved([name, "-c", "x"], permission)
    assert agent.approvals.is_shell_command_approved([name, "-m", "json.tool", "a"], permission)
    pathed = agent.call_tool("bash", {"command": f"{sys.executable} -c 'print(1)'"})
    assert pathed.confirmation_required is True


def test_legacy_program_approvals_only_cover_read_only_programs(tmp_path: Path) -> None:
    agent = AgentCore.from_workspace(tmp_path)
    permission = agent.tools.get("bash").permission
    approvals = tmp_path / ".codeagents" / "approvals.json"
    approvals.parent.mkdir(parents=True, exist_ok=True)
    entry = {"permission": permission.value, "workspace": str(tmp_path.resolve()), "granted_at": 1}
    approvals.write_text(
        json.dumps({"version": 1, "shell_commands": {"python3": entry, "ls": entry}}),
        encoding="utf-8",
    )
    # Old approvals keyed on argv[0]: `python3` no longer means "any python3".
    assert agent.call_tool("bash", {"command": "python3 -c 'print(1)'"}).confirmation_required
    assert not agent.call_tool("bash", {"command": "ls -la"}).confirmation_required


def test_rm_removes_only_workspace_paths(tmp_path: Path) -> None:
    (tmp_path / "delete-me.txt").write_text("bye\n", encoding="utf-8")
    workspace = _workspace(tmp_path)

    removed = rm(workspace, {"path": "delete-me.txt"})

    assert removed["status"] == "removed"
    assert removed["kind"] == "file"
    assert not (tmp_path / "delete-me.txt").exists()
    assert "escapes workspace" in rm(workspace, {"path": "../outside.txt"})["error"]
    assert "workspace root" in rm(workspace, {"path": "."})["error"]


def test_rm_directory_requires_recursive(tmp_path: Path) -> None:
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "nested.txt").write_text("bye\n", encoding="utf-8")
    workspace = _workspace(tmp_path)

    rejected = rm(workspace, {"path": "old"})
    removed = rm(workspace, {"path": "old", "recursive": True})

    assert "recursive=true" in rejected["error"]
    assert removed["status"] == "removed"
    assert not (tmp_path / "old").exists()
