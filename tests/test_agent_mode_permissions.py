from __future__ import annotations

from codeagents.core.orchestrator import _allowed_permissions_for_mode
from codeagents.core.permissions import Permission


def test_allowed_permissions_ask_read_only() -> None:
    # NETWORK reaches only the whitelisted web tools; [network] policy gates them.
    perms = _allowed_permissions_for_mode("ask")
    assert perms == {Permission.READ_ONLY, Permission.NETWORK}


def test_allowed_permissions_plan_includes_propose() -> None:
    perms = _allowed_permissions_for_mode("plan")
    assert perms == set(Permission)


def test_allowed_permissions_agent_includes_confirmed_shell() -> None:
    # bash (SHELL_DANGEROUS) is part of the coding mode; it still goes
    # through the confirmation prompt at execution time.
    perms = _allowed_permissions_for_mode("agent")
    assert perms is not None
    assert Permission.SHELL_DANGEROUS in perms
    assert Permission.WORKSPACE_WRITE in perms
    assert _allowed_permissions_for_mode("general") == perms


def test_legacy_ask_rejects_model_requested_writes_shell_and_messages(tmp_path, monkeypatch):
    import json

    from codeagents.core.schemas import Chat, FunctionSpec
    from test_agent_harness import _scripted_agent

    arguments = {
        "write_file": {"path": "denied.txt", "content": "no"},
        "bash": {"cmd": "echo denied"},
        "send_to_session": {"chat_id": "peer", "message": "denied"},
    }
    calls = [{"type": "tool_call", "name": name, "arguments": json.dumps(args)}
             for name, args in arguments.items()]
    agent, _ = _scripted_agent(tmp_path, monkeypatch, [calls, [{"type": "delta", "content": "done"}]])
    chat = Chat.from_prompt("hello", meta={"mode": "quick"})
    chat.functions = [FunctionSpec(name=name) for name in arguments]
    results = {event.name: json.loads(event.result)["error"]
               for event in agent.complete_chat_stream(chat) if event.type == "tool_result"}
    assert results == dict.fromkeys(arguments, "unknown_tool")
    assert not (tmp_path / "denied.txt").exists()


def test_full_shell_skips_routine_approval_but_checks_destructive_commands(tmp_path, monkeypatch):
    import json

    from codeagents.core.routing import submit_confirmation
    from codeagents.core.schemas import Chat
    from test_agent_loop_characterization import Scenario, _agent, call, delta

    calls = [
        call("bash", {"command": "printf ordinary > built.txt", "sandbox": False}),
        call("bash", {"command": "find . -name built.txt -delete"}),
    ]
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    agent, _, _ = _agent(tmp_path, monkeypatch, Scenario("shell", [calls, [delta("done")]]))
    try:
        events = []
        for event in agent.complete_chat_stream(Chat.from_prompt("build", meta={"mode": "agent"}), full_access=True):
            if event.type == "tool_pending":
                assert not event.remember_supported
                assert submit_confirmation(event.decision_id, False)
            events.append(event)
        assert [json.loads(e.arguments)["command"] for e in events if e.type == "tool_pending"] == [
            "find . -name built.txt -delete"
        ]
        assert (tmp_path / "built.txt").read_text() == "ordinary"
    finally:
        agent.shutdown()
