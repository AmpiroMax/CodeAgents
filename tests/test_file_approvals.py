"""Approval boundaries through the native tool and streaming entry points."""

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from codeagents.core import pending_edits
from codeagents.core.orchestrator import AgentCore
from codeagents.core.permissions import Permission, load_permission_policy
from codeagents.core.routing import submit_confirmation
from codeagents.core.schemas import Chat
from codeagents.tools import filesystem as fs


@pytest.fixture
def agent(tmp_path):
    return AgentCore.from_workspace(tmp_path)


@pytest.mark.parametrize("target", [
    "levels/map.json", "assets/player.svg", "shaders/light.frag", "CMakeLists.txt",
    "assets/sprites/.gdignore", "assets/new_format.unknown", "assets/secret-door.svg", "config/levels/tutorial.json",
])
def test_new_game_files_run_once_without_confirmation(agent, tmp_path, target):
    args = {"path": target, "content": "first"}
    assert agent.call_tool("write_file", args).result["status"] == "created"
    assert agent.call_tool("write_file", {**args, "content": "second"}).confirmation_required
    assert (tmp_path / target).read_text() == "first"


def test_auto_create_and_review_targeted_edit_from_cwd(agent, tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    agent.workspace.change_cwd(folder)
    assert agent.call_tool("write_file", {"path": "src/a.py", "content": "a\nb\n"}).result["status"] == "created"
    path = folder / "src/a.py"
    for args in (
        {"old_text": "a", "new_text": "x"},
        {"edits": [{"line": 1, "old_lines": ["a"], "new_lines": ["x"]}]},
        {"selection_id": agent.call_tool("read_file", {
            "path": "src/a.py", "for_edit": True, "limit": 1,
        }).result["selection_id"], "new_text": "changed"},
    ):
        result = agent.call_tool("edit_file", {"path": "src/a.py", **args})
        assert not result.confirmation_required and path.read_text() != "a\nb\n"
        pending_edits.decide(tmp_path, result.result["pending_edit_id"], "reject")
        assert path.read_text() == "a\nb\n"


@pytest.mark.parametrize("permissive", [False, True])
def test_destructive_changes_override_policy_and_legacy_remember(agent, tmp_path, permissive):
    agent.policy.allow_workspace_write = permissive
    agent.policy.allow_shell_dangerous = permissive
    path = tmp_path / "source.py"
    path.write_text("a\nb\n\n")
    selection = agent.call_tool("read_file", {"path": path.name, "for_edit": True}).result["selection_id"]
    for name, args in (
        ("rm", {}),
        ("write_file", {"content": ""}),
        ("write_file", {"content": "new"}),
        ("edit_file", {"old_text": "a\nb", "new_text": " \n"}),
        ("edit_file", {"selection_id": selection, "new_text": "new"}),
        ("edit_file", {"edits": [
            {"line": 2, "old_lines": ["b"], "new_lines": ["two"]},
            {"line": 1, "old_lines": ["a"], "new_lines": ["one"]},
        ]}),
    ):
        args = {"path": path.name, **args}
        spec = agent.tools.get(name)
        agent.approvals.approve_tool(name, spec.permission)
        assert agent.call_tool(name, args).confirmation_required
        assert not agent._remember_supported(name, args)
        with pytest.raises(ValueError, match="one-time"):
            agent._persist_remembered_approval(name, args, spec)
        assert path.read_text() == "a\nb\n\n"
        assert not pending_edits.list_edits(tmp_path)


@pytest.mark.parametrize("target", [
    "../outside.py", ".GiT/hooks/test.py", "nested/.CodeAgents/tool.py", ".env",
    ".github/workflows/build.py", "config/local.toml", "registry/permissions.toml",
    "src/app.config.ts", "AGENTS.md", "package.json", "linked.py", "src/../other.py",
])
def test_sensitive_paths_require_one_time_approval(agent, tmp_path, target):
    (tmp_path / "linked.py").symlink_to(tmp_path / "other.py")
    for tool, args in (("write_file", {"content": "unsafe"}), ("edit_file", {"old_text": "x", "new_text": "y"})):
        args["path"] = target
        agent.approvals.approve_tool(tool, Permission.WORKSPACE_WRITE)
        assert agent.call_tool(tool, args).confirmation_required
        assert not agent._remember_supported(tool, args)
    assert not (tmp_path / "other.py").exists()


def test_explicit_policy_and_other_workspace_tools(agent, tmp_path):
    spec = agent.tools.get("write_file")
    assert agent.policy.requires_confirmation(Permission.WORKSPACE_WRITE)
    policy_file = tmp_path / "permissions.toml"
    policy_file.write_text("[permissions]\nallow_workspace_write = false\n")
    agent.policy = load_permission_policy(policy_file)
    args = {"path": "a.py", "content": ""}
    assert agent.call_tool("write_file", args).confirmation_required
    assert agent._remember_supported("write_file", args)
    agent.approvals.approve_tool("write_file", spec.permission)
    assert agent.call_tool("write_file", args).result["status"] == "created"
    assert agent.call_tool("write_file", args).confirmation_required


def test_concurrent_auto_creates_never_clobber(agent, tmp_path, monkeypatch):
    barrier = Barrier(2)
    write_lock = pending_edits.write_lock

    def synchronize(path, **kwargs):
        barrier.wait(timeout=5)
        return write_lock(path, **kwargs)

    monkeypatch.setattr(pending_edits, "write_lock", synchronize)

    def write(value):
        return agent.call_tool("write_file", {"path": "race.py", "content": value})

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(write, ["one", "two"]))
    assert sorted(r.result["status"] for r in outcomes) == ["confirmation_required", "created"]
    winner = next(i for i, r in enumerate(outcomes) if not r.confirmation_required)
    assert (tmp_path / "race.py").read_text() == ["one", "two"][winner]


def test_auto_edit_needs_a_review_snapshot(agent, tmp_path, monkeypatch):
    path = tmp_path / "a.py"
    path.write_bytes(b"line1\r\nline2\r\n")
    monkeypatch.setattr(fs, "_publish_pending_edit", lambda **kwargs: None)
    result = agent.call_tool("edit_file", {"path": "a.py", "old_text": "1", "new_text": "3"})
    assert "error" in result.result
    assert path.read_bytes() == b"line1\r\nline2\r\n"


@pytest.mark.parametrize("action", ["approve", "reject", "changed"])
def test_stream_fresh_decision_even_if_client_requests_remember(tmp_path, monkeypatch, action):
    from test_agent_harness import _scripted_agent

    path = tmp_path / "app.py"
    path.write_text("keep")
    args = {"path": path.name, "content": ""}
    call = {"type": "tool_call", "name": "write_file", "arguments": json.dumps(args)}
    agent, _ = _scripted_agent(tmp_path, monkeypatch, [[call], [{"type": "delta", "content": "done"}]])
    pending = []
    for event in agent.complete_chat_stream(Chat.from_prompt("Update app.py", meta={"mode": "agent"})):
        if event.type == "tool_pending":
            pending.append(event)
            assert path.read_text() == "keep" and event.warning and not event.remember_supported
            if action == "changed":
                path.write_text("intervening change")
            assert submit_confirmation(event.decision_id, action != "reject", remember=True)
    assert len(pending) == 1
    assert path.read_text() == {"approve": "", "reject": "keep", "changed": "intervening change"}[action]
    assert not agent.approvals.is_tool_approved("write_file", Permission.WORKSPACE_WRITE)
    assert agent.call_tool("write_file", args).confirmation_required


def test_large_approved_write_keeps_a_short_continuation_and_the_original_prefix(tmp_path, monkeypatch):
    from test_agent_harness import _scripted_agent

    path = tmp_path / "app.py"
    path.write_text("before = True\n")
    source = "".join(f"variable_{i} = ({i * 13}, {i * 37})\n" for i in range(1400))
    arguments = json.dumps({"path": path.name, "content": source})
    call = {"type": "tool_call", "name": "write_file", "arguments": arguments}
    agent, requests = _scripted_agent(tmp_path, monkeypatch, [[call], [{"type": "delta", "content": "done"}]])
    approved = False
    for event in agent.complete_chat_stream(Chat.from_prompt("Update app.py", meta={"mode": "agent"})):
        if event.type == "tool_pending":
            assert json.loads(event.arguments)["content"] == source
            assert submit_confirmation(event.decision_id, True)
            approved = True

    assert approved and path.read_text() == source
    before, after = requests
    assert after[:len(before)] == before
    replay = after[-2]["tool_calls"][0]
    assert replay["function"]["name"] == "write_file"
    assert len(replay["function"]["arguments"]) < len(arguments) // 4
    assert replay["id"] == after[-1]["tool_call_id"]


@pytest.mark.skipif(shutil.which("make") is None, reason="requires make for the cwd regression")
@pytest.mark.parametrize("choice", ["cwd", "workspace_root"])
def test_write_target_draft_through_tool_events_after_cd_and_make(tmp_path, monkeypatch, choice):
    from test_agent_harness import _scripted_agent

    original = tmp_path / "src" / "main.cpp"
    original.parent.mkdir()
    original.write_text("int main() { return 1; }\n")
    build = tmp_path / "build"
    build.mkdir()
    (build / "Makefile").write_text("all:\n\t@echo mocked build\n")
    nested = build / "src" / "main.cpp"
    content = "// A saved draft\n" + "// " + "x" * 6_870 + "\nint main() { return 0; }\n"
    agent, requests = _scripted_agent(tmp_path, monkeypatch, [])
    monkeypatch.setattr(agent, "_inject_auto_recall", lambda _: None)
    monkeypatch.setattr(agent.router, "_installed_names", lambda *_: None)
    monkeypatch.setattr(agent.runtime, "count_prompt_tokens", lambda *_a, **_k: None)
    diagnostics = []

    class Lsp:
        def diagnostics(self, path):
            diagnostics.append(path)
            return []

    agent.tools.handler("write_file").lsp = Lsp()
    selected = nested if choice == "cwd" else original

    def call(name, **arguments):
        return {"type": "tool_call", "name": name, "arguments": json.dumps(arguments)}

    def fake_stream(*, messages, **kwargs):
        requests.append(messages.copy())
        if len(requests) == 1:
            yield call("bash", command="cd build && make")
        elif len(requests) == 2:
            shell = json.loads(messages[-1]["content"])
            assert shell["exit_code"] == 0 and shell["cwd"] == str(build)
            yield call("write_file", path="src/main.cpp", content=content)
        elif len(requests) == 3:
            draft = json.loads(messages[-1]["content"])
            assert draft["status"] == "target_selection_required"
            assert not nested.parent.exists() and original.read_text().endswith("return 1; }\n")
            assert diagnostics == []
            yield call("write_file", path=draft["targets"][choice], draft_id=draft["draft_id"])
        else:
            yield {"type": "delta", "content": "done"}
        yield {"type": "done"}

    monkeypatch.setattr(agent.runtime, "chat_stream", fake_stream)
    prompts = []
    results = []
    chat = Chat.from_prompt("Build and update the selected file.", meta={"mode": "agent"})
    chat.id = "write-target"
    try:
        for event in agent.complete_chat_stream(chat, task="general"):
            if event.type == "tool_pending":
                arguments = json.loads(event.arguments)
                prompts.append((event.name, arguments))
                if event.name == "write_file":
                    assert arguments["path"] == str(original) and "content" not in arguments
                    assert original.read_text().endswith("return 1; }\n")
                assert submit_confirmation(event.decision_id, True)
            if event.type == "tool_result" and event.name == "write_file":
                results.append(json.loads(event.result))
        assert len(requests) == 4
        assert [name for name, _ in prompts if name == "write_file"] == (
            ["write_file"] if choice == "workspace_root" else []
        )
        assert results[0]["status"] == "target_selection_required"
        assert results[1]["status"] == ("created" if choice == "cwd" else "overwritten")
        assert results[1]["path"] == str(selected)
        assert selected.read_text() == content and diagnostics == [selected]
        if choice == "cwd":
            assert original.read_text().endswith("return 1; }\n")
        else:
            assert not nested.parent.exists()
    finally:
        agent.shutdown()


def test_stream_rm_moves_only_the_approved_file_to_trash(tmp_path, monkeypatch):
    from test_agent_harness import _scripted_agent

    def remove(path):
        return {"type": "tool_call", "name": "rm", "arguments": json.dumps({"path": path})}

    for name in ("one.txt", "two.txt"):
        (tmp_path / name).write_text(name)
    agent, _ = _scripted_agent(tmp_path, monkeypatch, [
        [remove("one.txt")], [remove("two.txt")], [{"type": "delta", "content": "done"}],
    ])
    agent.approvals.approve_tool("rm", Permission.SHELL_DANGEROUS)
    prompts = []
    for event in agent.complete_chat_stream(Chat.from_prompt("Remove files", meta={"mode": "agent"})):
        if event.type == "tool_pending":
            prompts.append(json.loads(event.arguments)["path"])
            assert not event.remember_supported
            assert submit_confirmation(event.decision_id, len(prompts) == 1, remember=True)
    assert prompts == ["one.txt", "two.txt"]
    assert not (tmp_path / "one.txt").exists()
    assert (tmp_path / "two.txt").read_text() == "two.txt"


def test_model_can_request_consent_for_a_routine_game_asset(tmp_path, monkeypatch):
    from test_agent_harness import _scripted_agent

    args = {"path": "levels/finale.json", "content": "{}", "ask_user_reason": "Confirm release level"}
    call = {"type": "tool_call", "name": "write_file", "arguments": json.dumps(args)}
    agent, _ = _scripted_agent(tmp_path, monkeypatch, [[call], [{"type": "delta", "content": "done"}]])
    stream = agent.complete_chat_stream(Chat.from_prompt("Create a level", meta={"mode": "agent"}))
    pending = next(event for event in stream if event.type == "tool_pending")
    assert pending.warning == args["ask_user_reason"]
    assert not pending.remember_supported
    assert submit_confirmation(pending.decision_id, False)
    assert any(event.type == "tool_result" and "rejected_by_user" in event.result for event in stream)
    stream.close()
    assert not (tmp_path / "levels").exists()


def test_auto_create_does_not_follow_parent_swapped_to_a_symlink(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "assets").mkdir(parents=True)
    agent = AgentCore.from_workspace(root)
    write_lock = pending_edits.write_lock

    def swap_directory(path, **kwargs):
        (root / "assets").rename(root / "old-assets")
        (root / "assets").symlink_to(outside, target_is_directory=True)
        return write_lock(path, **kwargs)

    monkeypatch.setattr(pending_edits, "write_lock", swap_directory)
    with pytest.raises(OSError):
        agent.call_tool("write_file", {"path": "assets/new/sprite.svg", "content": "<svg/>"})
    assert not list(outside.iterdir())


@pytest.mark.parametrize("form", ["selection_id", "old_text", "edits"])
@pytest.mark.parametrize("replacement", ["", " \t"])
def test_fragment_deletion_requires_fresh_consent(agent, tmp_path, form, replacement):
    path = tmp_path / "game.py"
    body = ["def update():", "    tick()"]
    original = "before()\n" + "\n".join(body) + "\nafter()\n"
    path.write_text(original)
    args = {"path": path.name}
    if form == "selection_id":
        selected = agent.call_tool("read_file", {**args, "for_edit": True, "offset": 2, "limit": 2})
        args.update(selection_id=selected.result["selection_id"], new_text=replacement)
    elif form == "old_text":
        args.update(old_text="\n".join(body), new_text=replacement)
    else:
        args["edits"] = [
            {"line": 1, "old_lines": ["before()"], "new_lines": ["start()"]},
            {"line": 2, "old_lines": body, "new_lines": [replacement] if replacement else []},
        ]
    agent.policy.allow_workspace_write = True
    agent.approvals.approve_tool("edit_file", Permission.WORKSPACE_WRITE)
    assert agent.call_tool("edit_file", args).confirmation_required
    assert not agent._remember_supported("edit_file", args)
    assert path.read_text() == original
    assert not pending_edits.list_edits(tmp_path)


@pytest.mark.parametrize("form", ["selection_id", "old_text", "edits"])
def test_removing_only_a_blank_line_is_routine(agent, tmp_path, form):
    path = tmp_path / "game.py"
    path.write_text("before()\n \t\nafter()\n")
    args = {"path": path.name}
    if form == "selection_id":
        selected = agent.call_tool("read_file", {**args, "for_edit": True, "offset": 2, "limit": 1})
        args.update(selection_id=selected.result["selection_id"], new_text="")
    elif form == "old_text":
        args.update(old_text=" \t\n", new_text="")
    else:
        args["edits"] = [{"line": 2, "old_lines": [" \t"], "new_lines": []}]
    result = agent.call_tool("edit_file", args)
    assert not result.confirmation_required and result.result["pending_edit_id"]
    assert path.read_text() == "before()\nafter()\n"
