"""Drive the prepared model request and the approval card through the streaming loop."""

import json

import pytest
from test_agent_loop_characterization import Scenario, _agent, call, delta

from codeagents.core.permissions import NetworkMode, NetworkPolicy
from codeagents.core.routing import decision_status, submit_confirmation
from codeagents.core.schemas import Chat, FunctionSpec

FIELD = "ask_user_reason"
REASON = "Проверить назначение файла перед действием."


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEAGENTS_DISABLE_MCP", "1")
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    agents = []

    def start(calls, *, mode="agent", functions=None, allow_write=True, discover=None):
        turns = [calls, [delta("done")], [delta("blocked")]]
        if discover is not None:
            turns.insert(0, [call("discover_tools", {"query": discover})])
        agent, provider, _ = _agent(tmp_path, monkeypatch, Scenario(
            "approval", turns, allow_write=allow_write
        ))
        agents.append(agent)
        # Exercise the shipped prompt and model appendix, including supplied tool lists.
        monkeypatch.delattr(agent, "_ensure_system_prompt")
        requests = []

        def stream(**request):
            requests.append({"tool_schemas": request["tool_schemas"],
                             "messages": json.loads(json.dumps(request["messages"]))})
            yield from provider.chat_stream(**request)

        monkeypatch.setattr(agent.runtime, "chat_stream", stream)
        chat = Chat.from_prompt("inspect the workspace", meta={"mode": mode})
        chat.functions = functions
        return agent, agent.complete_chat_stream(chat), requests

    yield start
    for agent in agents:
        agent.shutdown()


def results(events):
    return [json.loads(e.result) for e in events if e.type == "tool_result"]


@pytest.mark.parametrize("mode", ["agent", "plan"])
def test_prepared_request_and_one_time_read(session, monkeypatch, mode):
    tool = "web_fetch" if mode == "agent" else "ls"
    original = {"url": "https://example.org/"} if mode == "agent" else {"path": ".", "all": "true"}
    expected = original if mode == "agent" else {"path": ".", "all": True}
    agent, stream, requests = session(
        [call(tool, {**original, FIELD: REASON})], mode=mode,
        discover=tool if mode == "agent" else None,
    )
    seen = []
    monkeypatch.setitem(agent.tools._handlers, tool, lambda args: seen.append(args) or {"ok": True})
    pending = next(e for e in stream if e.type == "tool_pending")
    if mode == "agent":
        initial = {t["function"]["name"] for t in requests[0]["tool_schemas"]}
        assert "discover_tools" in initial and "web_fetch" not in initial
        assert json.loads(requests[1]["messages"][-1]["content"]) == {"matches": ["web_fetch"]}
    call_request_index = len(requests) - 1
    request = requests[call_request_index]
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in request["tool_schemas"]}
    for name in ("ls", "bash", "write_file", "edit_file", "web_fetch"):
        assert schemas[name]["properties"][FIELD]["type"] == "string"
        assert FIELD not in schemas[name]["required"]
    assert FIELD in request["messages"][0]["content"]
    assert not seen
    assert (pending.warning, pending.remember_supported, pending.remember_pattern) == (REASON, False, None)
    assert pending.name == tool and json.loads(pending.arguments) == expected
    assert submit_confirmation(pending.decision_id, True, remember=True)
    assert results(stream) == [{"ok": True}]
    assert seen == [expected]
    assert not agent.approvals.is_tool_approved(tool, agent.tools.get(tool).permission)
    recorded = requests[call_request_index + 1]["messages"][-2]["tool_calls"][0]
    assert recorded["id"] == pending.tool_call_id
    assert json.loads(recorded["function"]["arguments"])[FIELD] == REASON


def test_supplied_tool_schema_and_timeout(session, monkeypatch):
    monkeypatch.setattr("codeagents.core.loop.tool_exec.APPROVAL_TIMEOUT", 0)
    agent, stream, requests = session([call("pwd", {FIELD: REASON})], functions=[FunctionSpec(name="pwd")])
    monkeypatch.setitem(agent.tools._handlers, "pwd", lambda _: pytest.fail("expired call executed"))
    events = list(stream)
    pending, = (e for e in events if e.type == "tool_pending")
    assert FIELD in requests[0]["tool_schemas"][0]["function"]["parameters"]["properties"]
    assert results(events)[0]["status"] == "rejected_by_user"
    assert decision_status(pending.decision_id) == "expired"
    assert not submit_confirmation(pending.decision_id, True)


def test_combined_policy_and_model_decision(session, tmp_path):
    target = tmp_path / "keep.txt"
    target.write_text("keep")
    agent, stream, _ = session([call("rm", {"path": "keep.txt", FIELD: REASON})])
    pending = next(e for e in stream if e.type == "tool_pending")
    warning = agent._confirmation_warning("rm", {"path": "keep.txt"})
    assert warning and warning in pending.warning and REASON in pending.warning
    assert not pending.remember_supported and pending.remember_pattern is None
    assert submit_confirmation(pending.decision_id, False)
    tail = list(stream)
    assert not any(e.type == "tool_pending" for e in tail)
    assert results(tail)[0]["status"] == "rejected_by_user" and target.read_text() == "keep"


def test_approval_runs_policy_gated_write_once(session, tmp_path):
    agent, stream, _ = session([call("write_file", {"file": "new.txt", "content": "ok", FIELD: REASON})],
                               allow_write=False)
    target = tmp_path / "new.txt"
    pending = next(e for e in stream if e.type == "tool_pending")
    assert not target.exists() and json.loads(pending.arguments) == {"path": "new.txt", "content": "ok"}
    assert submit_confirmation(pending.decision_id, True, remember=True)
    assert all(e.type != "tool_pending" for e in stream)
    assert target.read_text() == "ok"
    assert not agent.approvals.is_tool_approved("write_file", agent.tools.get("write_file").permission)


@pytest.mark.parametrize("reason", ["", "  ", None, [], 123])
def test_invalid_reason_cannot_disappear_in_repair(session, reason, tmp_path):
    _, stream, _ = session([call("write_file", {"file": "bad.txt", "content": "bad", FIELD: reason})])
    events = list(stream)
    assert not any(e.type == "tool_pending" for e in events)
    assert results(events)[0]["error"] == "invalid_tool_arguments"
    assert not (tmp_path / "bad.txt").exists()


def test_parallel_fetch_batch_waits_for_exact_call(session, monkeypatch):
    url = "https://example.org/"
    agent, stream, _ = session([
        call("web_fetch", {"url": url + "private", FIELD: REASON}),
        call("web_fetch", {"url": url + "public"}),
    ])
    seen = []
    monkeypatch.setitem(agent.tools._handlers, "web_fetch", lambda args: seen.append(args) or args)
    pending = next(e for e in stream if e.type == "tool_pending")
    assert not seen and json.loads(pending.arguments) == {"url": url + "private"}
    assert submit_confirmation(pending.decision_id, False)
    first, second = results(stream)
    assert first["status"] == "rejected_by_user"
    assert seen == [second] == [{"url": url + "public"}]


@pytest.mark.parametrize("change_while_waiting", [False, True])
def test_network_deny_wins(session, monkeypatch, change_while_waiting):
    args = {"url": "https://example.org/", FIELD: REASON}
    agent, stream, _ = session([call("web_fetch", args)])
    monkeypatch.setitem(agent.tools._handlers, "web_fetch", lambda _: pytest.fail("denied fetch executed"))
    if change_while_waiting:
        agent.policy.network = NetworkPolicy(mode=NetworkMode.ASK)
        pending = next(e for e in stream if e.type == "tool_pending")
        assert submit_confirmation(pending.decision_id, True)
    agent.policy.network = NetworkPolicy(mode=NetworkMode.NEVER)
    events = list(stream)
    assert not any(e.type == "tool_pending" for e in events)
    assert results(events)[0]["status"] == "blocked_by_policy"


@pytest.mark.parametrize(("mode", "error"), [
    ("ask", "unknown_tool"), ("plan", "Save the plan"), ("agent", "invalid_tool_arguments"),
])
def test_reason_cannot_widen_authority_or_hide_invalid_args(session, tmp_path, mode, error):
    args = {"path": "no.txt", "content": "no", FIELD: REASON}
    if mode == "agent":
        args["typo"] = "x"
    _, stream, _ = session([call("write_file", args)], mode=mode)
    events = list(stream)
    assert not any(e.type == "tool_pending" for e in events)
    assert error in results(events)[0]["error"]
    assert not (tmp_path / "no.txt").exists()


def test_remembered_shell_permission_still_waits(session, monkeypatch):
    command = "printf hello"
    agent, stream, _ = session([call("bash", {"cmd": command, FIELD: REASON})])
    spec = agent.tools.get("bash")
    agent.approvals.approve_shell_command(["printf", "hello"], spec.permission)
    assert not agent._confirmation_requirements("bash", {"command": command}, spec)[0]
    monkeypatch.setitem(agent.tools._handlers, "bash", lambda _: pytest.fail("rejected command ran"))
    pending = next(e for e in stream if e.type == "tool_pending")
    assert json.loads(pending.arguments) == {"command": command}
    assert not pending.remember_supported and pending.remember_pattern is None
    assert submit_confirmation(pending.decision_id, False)
    assert results(stream)[0]["status"] == "rejected_by_user"


@pytest.mark.parametrize("preserve", [False, True])
def test_constrained_repair_preserves_opt_in_or_rejects_call(session, monkeypatch, preserve):
    raw = '{"ask_user_reason":"review target","path":'
    agent, stream, _ = session([call("ls", raw)])

    def complete(**request):
        assert FIELD in request["schema"]["properties"]
        return json.dumps({"path": ".", **({FIELD: "review target"} if preserve else {})})

    monkeypatch.setattr(agent.runtime, "complete_json", complete)
    monkeypatch.setitem(agent.tools._handlers, "ls", lambda _: pytest.fail("unapproved ls ran"))
    if preserve:
        pending = next(e for e in stream if e.type == "tool_pending")
        assert pending.warning == "review target"
        assert submit_confirmation(pending.decision_id, False)
        assert results(stream)[0]["status"] == "rejected_by_user"
    else:
        events = list(stream)
        assert not any(e.type == "tool_pending" for e in events)
        assert results(events)[0]["error"] == "invalid_tool_arguments"


def test_switching_run_grant_refreshes_native_approval_schemas(tmp_path, monkeypatch):
    agent, _, _ = _agent(tmp_path, monkeypatch, Scenario("grant", []))
    sent = []

    def stream(*, tool_schemas, **kwargs):
        sent.append(tool_schemas)
        yield delta("OK")
        yield {"type": "done"}

    monkeypatch.setattr(agent.runtime, "chat_stream", stream)
    chat = Chat.from_prompt("inspect")
    # Simulate a client sending its earlier catalog under a different grant.
    chat.functions = [s for s in agent._agent_tools_as_specs(mode="agent") if s.name == "read_file"]
    try:
        for full_access in (False, True, False):
            list(agent.complete_chat_stream(chat, full_access=full_access))
        normal, full, restored = sent
        assert normal == restored
        assert FIELD in normal[0]["function"]["parameters"]["properties"]
        assert FIELD not in full[0]["function"]["parameters"]["properties"]
    finally:
        agent.shutdown()
