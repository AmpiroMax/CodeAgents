"""The ``task`` tool: sub-agents in an isolated context (scripted fake runtime)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from codeagents.capabilities.subagents import SUBAGENT_MODES, run_subagent
from codeagents.core.orchestrator import AgentCore
from codeagents.core.schemas import Chat, TextContent, UserMessage

CHILD_MARKER = "CHILD_ONLY_FILE_CONTENT_7f3a"
EXPLORER_HEAD = "You are an explorer sub-agent"


def drain(gen):
    """Run a progress generator to completion and return its result."""
    while True:
        try:
            next(gen)
        except StopIteration as stop:
            return stop.value


def _call(name: str, **args: Any) -> dict[str, Any]:
    return {"type": "tool_call", "name": name, "arguments": json.dumps(args)}


def _say(text: str) -> dict[str, Any]:
    return {"type": "delta", "content": text}


def _schemas(*names: str) -> list[dict[str, Any]]:
    return [
        {"type": "function", "function": {"name": n, "description": "", "parameters": {}}}
        for n in names
    ]


class _ScriptedModel:
    """Fake ``chat_stream``: the parent and the child each get their own script."""

    def __init__(self, parent: list[list[dict]], child: list[list[dict]]) -> None:
        self.parent = iter(parent)
        self.child = iter(child)
        self.parent_requests: list[dict[str, Any]] = []
        self.child_requests: list[dict[str, Any]] = []

    def __call__(self, *, model: Any, messages: list[dict], tool_schemas=None, **_: Any):
        request = {"messages": json.loads(json.dumps(messages)), "tools": tool_schemas}
        if str(messages[0].get("content", "")).startswith(EXPLORER_HEAD):
            self.child_requests.append(request)
            events = next(self.child)
        else:
            self.parent_requests.append(request)
            events = next(self.parent)
        yield from events
        yield {"type": "done"}


def _agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake: _ScriptedModel) -> AgentCore:
    monkeypatch.setenv("CODEAGENTS_USER_SKILLS_DIR", str(tmp_path / "_user_skills"))
    agent = AgentCore.from_workspace(tmp_path)
    # AgentCore.runtime is a RoutedRuntime facade: patching its methods
    # intercepts every provider call.
    monkeypatch.setattr(agent.runtime, "chat_stream", fake)
    monkeypatch.setattr(agent.runtime, "loaded_context_length", lambda _m: None)
    monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _m: None)
    return agent


def _run(agent: AgentCore, text: str, mode: str = "agent") -> list[Any]:
    chat = Chat(
        messages=[UserMessage(index=0, content=[TextContent(text=text)])],
        meta={"mode": mode},
    )
    return list(agent.complete_chat_stream(chat, task="general"))


def test_task_runs_child_in_isolated_context(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "secret.txt").write_text(f"{CHILD_MARKER}\nFOO = 1\n", encoding="utf-8")
    fake = _ScriptedModel(
        parent=[
            [_call("task", description="find FOO", prompt="Where is FOO defined?")],
            [_say("FOO lives in secret.txt.")],
        ],
        child=[
            [_call("read_file", path="secret.txt")],
            [_say("FOO is defined in secret.txt:2.")],
        ],
    )
    agent = _agent(tmp_path, monkeypatch, fake)
    events = _run(agent, "PARENT_ONLY_REQUEST: find FOO via a sub-agent")

    # The child started from a fresh context: its system prompt + the prompt.
    first_child = fake.child_requests[0]["messages"]
    assert [m["role"] for m in first_child] == ["system", "user"]
    assert first_child[1]["content"] == "Where is FOO defined?"
    assert "PARENT_ONLY_REQUEST" not in json.dumps(fake.child_requests)
    # ... and saw the file it read.
    assert CHILD_MARKER in json.dumps(fake.child_requests[1]["messages"])

    # The parent got only the child's final answer, never its tool output.
    parent_after = fake.parent_requests[1]["messages"]
    assert CHILD_MARKER not in json.dumps(parent_after)
    task_result = json.loads(parent_after[-1]["content"])
    assert parent_after[-1]["role"] == "tool"
    assert task_result["status"] == "completed"
    assert task_result["answer"] == "FOO is defined in secret.txt:2."
    assert task_result["tool_calls"] == 1

    # Client events: progress as notices, one tool_result (the task itself).
    tool_results = [e for e in events if e.type == "tool_result"]
    assert [e.name for e in tool_results] == ["task"]
    assert CHILD_MARKER not in tool_results[0].result
    notices = [e.message for e in events if e.type == "notice"]
    assert any(n.startswith("[task] explore: find FOO") for n in notices)
    assert "[task] read_file secret.txt" in notices
    assert events[-1].type == "done" and events[-1].stop_reason == "completed"


def test_child_toolbox_is_read_only_without_task(tmp_path: Path, monkeypatch) -> None:
    fake = _ScriptedModel(
        parent=[[_call("task", description="look", prompt="Look around.")], [_say("ok")]],
        child=[
            # Recursion attempt and a write attempt: both refused, not run.
            [_call("task", description="nested", prompt="again")],
            [_call("write_file", path="pwned.txt", content="x")],
            [_say("Nothing to report.")],
        ],
    )
    agent = _agent(tmp_path, monkeypatch, fake)
    _run(agent, "go")

    child_tools = {t["function"]["name"] for t in fake.child_requests[0]["tools"]}
    assert child_tools <= set(SUBAGENT_MODES["explore"].tools)
    assert {"read_file", "grep", "glob_files", "ls"} <= child_tools
    assert not child_tools & {"task", "write_file", "edit_file", "bash", "rm"}
    # Only one level of sub-agents ever ran.
    assert len(fake.child_requests) == 3
    refusals = [m for m in fake.child_requests[1]["messages"] if m["role"] == "tool"]
    assert "cannot start sub-agents" in refusals[-1]["content"]
    assert not (tmp_path / "pwned.txt").exists()


def test_task_outside_agent_loop_and_in_other_modes(tmp_path: Path, monkeypatch) -> None:
    fake = _ScriptedModel(
        parent=[[_call("task", description="x", prompt="y")], [_say("fine")]],
        child=[],
    )
    agent = _agent(tmp_path, monkeypatch, fake)
    # ask mode has no task tool: rejected at dispatch, no child runs.
    events = _run(agent, "try", mode="ask")
    results = [e for e in events if e.type == "tool_result"]
    assert "unknown_tool" in results[0].result
    assert fake.child_requests == []
    # A direct call (CLI / HTTP /tools/call) has no chat model to run on.
    assert "error" in agent.call_tool("task", {"description": "x", "prompt": "y"}).result


def test_task_rejects_unknown_mode_and_empty_prompt(tmp_path: Path, monkeypatch) -> None:
    fake = _ScriptedModel(
        parent=[
            [_call("task", description="x", prompt="y", mode="review")],
            [_call("task", description="x", prompt="  ")],
            [_say("done")],
        ],
        child=[],
    )
    agent = _agent(tmp_path, monkeypatch, fake)
    events = _run(agent, "go")
    results = [json.loads(e.result) for e in events if e.type == "tool_result"]
    assert "Unknown sub-agent mode" in results[0]["error"]
    assert "non-empty prompt" in results[1]["error"]
    assert fake.child_requests == []


# ── run_subagent (pure loop) ────────────────────────────────────────────


def _loop_stream(script: list[list[dict]], seen: list[list[dict]]):
    turns = iter(script)

    def stream(messages, tool_schemas):
        seen.append(json.loads(json.dumps(messages)))
        yield from next(turns)

    return stream


def test_budget_is_enforced_then_answer_is_requested() -> None:
    executed: list[str] = []
    seen: list[list[dict]] = []
    script = [[_call("grep", query=f"q{i}")] for i in range(3)]
    # Over budget: two calls in one turn, the second must not run.
    script[2] = [_call("grep", query="q2"), _call("grep", query="q3")]
    script.append([_say("Found it in a.py:3.")])
    loop = run_subagent(
        chat_stream=_loop_stream(script, seen),
        system_prompt="sys",
        prompt="find",
        tool_schemas=_schemas("grep"),
        execute_tool=lambda name, args: executed.append(args["query"]) or "{}",
        max_tool_calls=3,
    )
    result = drain(loop)
    assert executed == ["q0", "q1", "q2"]
    assert result == {"status": "budget_exhausted", "answer": "Found it in a.py:3.", "tool_calls": 3}
    last_request = seen[-1]
    assert "Tool budget exhausted" in last_request[-2]["content"]  # q3 refused
    assert "whole tool budget" in last_request[-1]["content"]  # answer-now nudge


def test_loop_stops_when_model_never_answers() -> None:
    executed: list[str] = []
    seen: list[list[dict]] = []
    script = [[_call("ls", path=".")] for _ in range(50)]
    result = drain(
        run_subagent(
            chat_stream=_loop_stream(script, seen),
            system_prompt="sys",
            prompt="list",
            tool_schemas=_schemas("ls"),
            execute_tool=lambda name, args: executed.append(name) or "[]",
            max_tool_calls=2,
        )
    )
    assert len(executed) == 2
    assert result["status"] == "budget_exhausted"
    assert "without a final answer" in result["answer"]
    assert len(seen) < 10  # bounded, not 50 turns


def test_answer_is_capped_and_text_tool_calls_are_recovered() -> None:
    from codeagents.core.orchestrator import _parse_text_tool_calls

    executed: list[dict] = []
    script = [
        [_say('{"name": "read_file", "arguments": {"path": "a.py"}}')],
        [_say("A" * 5000)],
    ]
    result = drain(
        run_subagent(
            chat_stream=_loop_stream(script, []),
            system_prompt="sys",
            prompt="read",
            tool_schemas=_schemas("read_file"),
            execute_tool=lambda name, args: executed.append(args) or "{}",
            max_tool_calls=5,
            max_answer_chars=2000,
            recover_text_calls=_parse_text_tool_calls,
        )
    )
    assert executed == [{"path": "a.py"}]
    assert len(result["answer"]) < 2100 and result["answer"].endswith("truncated]")


def test_progress_notices_name_the_tool_and_target() -> None:
    script = [[_call("read_file", path="src/x.py", offset=40)], [_say("done")]]
    loop = run_subagent(
        chat_stream=_loop_stream(script, []),
        system_prompt="sys",
        prompt="p",
        tool_schemas=_schemas("read_file"),
        execute_tool=lambda name, args: "{}",
        max_tool_calls=5,
    )
    notices = []
    try:
        while True:
            notices.append(next(loop))
    except StopIteration as stop:
        assert stop.value["status"] == "completed"
    assert [n.message for n in notices] == ["[task] read_file src/x.py @40"]
    assert all(n.type == "notice" for n in notices)


def test_stop_breaks_a_child_generation_and_closes_its_stream() -> None:
    produced: list[int] = []
    closed: list[bool] = []
    stop = {"now": False}

    def endless_generation(messages, tool_schemas):
        try:
            for i in range(10_000):
                produced.append(i)
                if i == 5:
                    stop["now"] = True  # the user pressed Stop mid-generation
                yield _say("x")
        finally:
            closed.append(True)

    executed: list[str] = []
    result = drain(
        run_subagent(
            chat_stream=endless_generation,
            system_prompt="sys",
            prompt="p",
            tool_schemas=_schemas("ls"),
            execute_tool=lambda name, args: executed.append(name) or "[]",
            max_tool_calls=5,
            should_stop=lambda: stop["now"],
        )
    )
    assert result["status"] == "cancelled" and result["tool_calls"] == 0
    assert len(produced) == 6  # stopped at the next event, not after 10k
    assert closed == [True]  # the runtime request is ended too
    assert executed == []


def test_stop_between_child_tool_calls() -> None:
    executed: list[str] = []
    stop = {"now": False}

    def execute(name: str, args: dict) -> str:
        executed.append(args["path"])
        stop["now"] = True
        return "[]"

    script = [[_call("ls", path="a"), _call("ls", path="b")], [_say("never")]]
    result = drain(
        run_subagent(
            chat_stream=_loop_stream(script, []),
            system_prompt="sys",
            prompt="p",
            tool_schemas=_schemas("ls"),
            execute_tool=execute,
            max_tool_calls=5,
            should_stop=lambda: stop["now"],
        )
    )
    assert executed == ["a"]
    assert result["status"] == "cancelled" and result["tool_calls"] == 1


def test_stop_reaches_a_task_subagent_of_a_server_run(tmp_path: Path, monkeypatch) -> None:
    # The run thread sees Stop only between the events the agent yields; a
    # child generation yields none, so Stop used to wait for the whole
    # child turn (minutes on a local model).
    import threading
    import time

    from codeagents.stores.chat import ChatStore
    from codeagents.surfaces.http.runs import AgentPool, EventBus, RunManager

    monkeypatch.setenv("CODEAGENTS_USER_SKILLS_DIR", str(tmp_path / "_user_skills"))
    child_started = threading.Event()
    child_tokens = {"n": 0}

    def fake_stream(*, model, messages, tool_schemas=None, **_: Any):
        if str(messages[0].get("content", "")).startswith(EXPLORER_HEAD):
            child_started.set()
            for _ in range(200):  # a 10 s child generation, token by token
                time.sleep(0.05)
                child_tokens["n"] += 1
                yield _say("x")
        elif not any(m.get("role") == "tool" for m in messages):
            yield _call("task", description="look", prompt="Where is X?")
        else:
            yield _say("done")
        yield {"type": "done"}

    agents: list[AgentCore] = []

    def factory(root: Path) -> AgentCore:
        agent = AgentCore.from_workspace(root)
        monkeypatch.setattr(agent.runtime, "chat_stream", fake_stream)
        monkeypatch.setattr(agent.runtime, "loaded_context_length", lambda _m: None)
        monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _m: None)
        agents.append(agent)
        return agent

    ws = tmp_path / "ws"
    ws.mkdir()
    manager = RunManager(
        chat_store=ChatStore(root=tmp_path / "chats"),
        default_workspace=ws,
        projects=None,
        agent_pool=AgentPool(factory=factory),
        bus=EventBus(),
        indexer=None,
        flush_interval=0.05,
    )
    chat = manager.chat_store.create(title="t")
    manager.start_run(chat.id, text="go", mode="agent")
    assert child_started.wait(10)
    time.sleep(0.2)
    at_cancel = child_tokens["n"]
    started = time.monotonic()
    assert manager.cancel(chat.id)
    assert manager.wait_idle(chat.id, timeout=5)
    assert time.monotonic() - started < 2.0
    assert child_tokens["n"] - at_cancel < 20  # not the remaining ~190
    assert agents[0].should_stop is None  # not left set for a later turn


@pytest.mark.parametrize("turn", [[], [_say("  ")], [{"type": "thinking", "content": "hmm"}]])
def test_empty_child_turn_stops_after_one_request(turn):
    seen = []
    result = drain(run_subagent(
        chat_stream=_loop_stream([turn], seen), system_prompt="sys", prompt="go",
        tool_schemas=[], execute_tool=lambda *_: pytest.fail("unexpected call"), max_tool_calls=2,
    ))
    assert result["status"] == "empty_response"
    assert len(seen) == 1


def test_empty_child_after_a_tool_returns_control_to_parent(tmp_path, monkeypatch) -> None:
    fake = _ScriptedModel(
        parent=[[_call("task", description="list files", prompt="List files.")], [_say("I will check.")]],
        child=[[_call("ls", path=".")], [{"type": "context_usage"}]],
    )
    events = _run(_agent(tmp_path, monkeypatch, fake), "go")
    assert len(fake.child_requests) == 2 and len(fake.parent_requests) == 2
    result = json.loads(fake.parent_requests[-1]["messages"][-1]["content"])
    assert result["status"] == "empty_response" and result["tool_calls"] == 1
    assert events[-1].stop_reason == "completed"


@pytest.mark.parametrize("message", ["", "Runtime interrupted. " * 100], ids=["empty", "long"])
def test_child_runtime_error_returns_a_bounded_diagnostic(message) -> None:
    seen = []
    result = drain(run_subagent(
        chat_stream=_loop_stream([[{"type": "error", "message": message}]], seen),
        system_prompt="sys", prompt="go", tool_schemas=[], max_tool_calls=2,
        execute_tool=lambda *_: pytest.fail("unexpected call"), max_answer_chars=80,
    ))
    assert len(seen) == 1 and result["status"] == "error"
    assert 0 < len(result["answer"]) < 120
    if message:
        assert result["answer"].startswith("Runtime interrupted.")


def test_minimal_requires_individual_discovery_task_and_child_decisions(tmp_path, monkeypatch):
    from codeagents.core.routing import submit_confirmation
    from codeagents.core.stream_events import stream_event_to_json
    from codeagents.surfaces.http.persistence import messages_from_events

    (tmp_path / "data.txt").write_text(CHILD_MARKER)
    fake = _ScriptedModel(
        parent=[[_call("discover_tools", query="task")], [_call("task", description="inspect data", prompt="Read data.txt")], [_say("done")]],
        child=[[_call("read_file", path="data.txt")], [_say("read refused")]],
    )
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    agent = _agent(tmp_path, monkeypatch, fake)
    pending = []
    wire = []
    try:
        for event in agent.complete_chat_stream(Chat.from_prompt("inspect", meta={"mode": "agent"}), minimal_access=True):
            wire.append(stream_event_to_json(event))
            if event.type == "tool_pending":
                pending.append(event.name)
                assert not event.remember_supported
                assert submit_confirmation(event.decision_id, event.name != "read_file", remember=True)
        assert pending == ["discover_tools", "task", "read_file"]
        child_result = fake.child_requests[-1]["messages"][-1]["content"]
        assert json.loads(child_result)["status"] == "rejected_by_user"
        assert CHILD_MARKER not in str(fake.parent_requests) + str(fake.child_requests)
        messages, _ = messages_from_events(wire, start_index=0)
        assert [m.name for m in messages if m.role == "function"] == ["discover_tools", "task"]
        assert agent.workspace.permission_level == "default"
    finally:
        agent.shutdown()
