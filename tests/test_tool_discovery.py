from __future__ import annotations

import json

from test_agent_loop_characterization import Scenario, _agent, _run, call, delta

from codeagents.core.schemas import Chat, FunctionSpec


def scripted(tmp_path, monkeypatch, turns, *, functions=None, task="general", decisions=None,
             mode="agent", on_first_request=None):
    monkeypatch.setenv("CODEAGENTS_DISABLE_MCP", "1")
    agent, provider, _ = _agent(tmp_path, monkeypatch, Scenario("discovery", turns))
    requests = []

    def stream(**request):
        if not requests and on_first_request is not None:
            on_first_request(agent)
        requests.append({s["function"]["name"]: s["function"] for s in request["tool_schemas"] or []})
        yield from provider.chat_stream(**request)

    monkeypatch.setattr(agent.runtime, "chat_stream", stream)
    chat = Chat.from_prompt("inspect the workspace", meta={"mode": mode})
    chat.functions = functions
    try:
        run, _ = _run(agent, chat, task, decisions or [], start_index=1)
        results = [json.loads(e["result"]) for e in run["events"] if e["event"] == "StreamToolResultEvent"]
        return requests, results
    finally:
        agent.shutdown()


def test_maintenance_discovers_then_calls_pwd(tmp_path, monkeypatch):
    requests, results = scripted(tmp_path, monkeypatch, [
        [delta('{"name":"discover_tools","arguments":{"query":"pwd"}}')],
        [call("pwd", {})],
        [delta("done")],
    ], task="maintenance")
    assert {"read_file", "edit_file", "bash", "use_skill", "discover_tools"} <= requests[0].keys()
    assert not {"pwd", "task", "list_sessions", "web_search", "web_fetch"} & requests[0].keys()
    assert results[0]["matches"] == ["pwd"]
    assert list(requests[1])[:len(requests[0])] == list(requests[0])
    assert "pwd" in requests[1]
    assert results[1]["cwd"] == str(tmp_path)


def test_discover_by_description_keeps_required_approval(tmp_path, monkeypatch):
    target = tmp_path / "keep.txt"
    target.write_text("keep")
    requests, results = scripted(tmp_path, monkeypatch, [
        [call("discover_tools", {"query": "Trash"})],
        [call("rm", {"path": target.name})],
        [delta("done")],
    ], decisions=[{"approved": False}])
    assert "rm" not in requests[0] and "rm" in requests[1]
    removal = requests[1]["rm"]["parameters"]
    assert removal["properties"]["ask_user_reason"]["type"] == "string"
    assert "ask_user_reason" not in removal["required"]
    assert "rm" in results[0]["matches"]
    assert results[1]["status"] == "rejected_by_user" and target.read_text() == "keep"


def test_explicit_tool_list_cannot_widen_permissions(tmp_path, monkeypatch):
    requests, results = scripted(tmp_path, monkeypatch, [
        [call("read_file", {"path": "file.txt"})], [delta("done")],
    ], functions=[FunctionSpec(name="pwd", description="Caller description"), FunctionSpec(name="unregistered")])
    assert set(requests[0]) == {"pwd"}
    assert requests[0]["pwd"]["description"] == "Caller description"
    assert results[0]["error"] == "unknown_tool"


def test_ask_remains_outside_schema_discovery(tmp_path, monkeypatch):
    requests, results = scripted(tmp_path, monkeypatch, [
        [call("discover_tools", {"query": "bash"})], [delta("done")],
    ], mode="ask")
    assert "discover_tools" not in requests[0]
    assert results[0]["error"] == "unknown_tool"


def test_discovery_sees_mcp_published_during_run(tmp_path, monkeypatch):
    from test_mcp_adapter_and_bridge import _demo_config, _get_tool_inventory
    from codeagents.surfaces.mcp import bridge

    host = bridge._MCPHost()
    monkeypatch.setattr(bridge, "_HOST", host)
    name = "mcp__demo__echo_text"

    def refresh(agent):
        agent.tools.servers = bridge.load_mcp_specs(_demo_config(tmp_path))
        inventory = _get_tool_inventory(agent, "/tools?refresh=1")
        assert name in {s["name"] for s in inventory["modes"]["agent"]}

    try:
        requests, results = scripted(tmp_path, monkeypatch, [
            [call("discover_tools", {"query": name})],
            [call(name, {"text": "hello"})],
            [delta("done")],
        ], on_first_request=refresh)
    finally:
        host.close()

    assert name not in requests[0]
    assert results[0]["matches"][0] == name
    assert requests[1][name]["parameters"]["required"] == ["text"]
    assert results[1] == {"isError": False, "content": "hello"}


def test_skill_prompt_respects_explicit_agent_functions(tmp_path, monkeypatch):
    from codeagents.core.orchestrator import AgentCore

    monkeypatch.setenv("CODEAGENTS_DISABLE_MCP", "1")
    agent = AgentCore.from_workspace(tmp_path)
    try:
        chat = Chat.from_prompt("help")
        chat.functions = [FunctionSpec(name="pwd")]
        assert "\n## Skills\n" not in agent._ensure_system_prompt(chat, mode="agent").messages[0].text()
        chat.functions.append(FunctionSpec(name="use_skill"))
        assert "\n## Skills\n" in agent._ensure_system_prompt(chat, mode="agent").messages[0].text()
    finally:
        agent.shutdown()


def test_focused_coding_prefix_survives_searches_and_restores_its_wire_order():
    from codeagents.core.loop.discovery import CODING_FOCUS, ToolDiscovery

    # write_file is outside this caller's catalog.
    names = ["read_file", "edit_file", "bash", *(f"fixture_{n}" for n in range(10))]
    specs = [FunctionSpec(name=name) for name in names]
    discovery = ToolDiscovery(lambda: specs, maintenance=False, supplied=None)
    prefix = discovery.focus(CODING_FOCUS)
    assert [s["function"]["name"] for s in prefix] == ["read_file", "discover_tools", "edit_file", "bash"]
    for name in ["bash", *names[3:]]:
        discovery.discover({"query": name})
        assert discovery.schemas()[:len(prefix)] == prefix
    saved = discovery.focused_extras
    assert saved[:2] == ("edit_file", "bash") and len(saved) == 10
    replay = ToolDiscovery(lambda: specs, maintenance=False, supplied=None)
    assert replay.focus(saved) == discovery.schemas()
    assert [s["function"]["name"] for s in replay.focus()] == ["read_file", "discover_tools"]
    # Older focused snapshots may put a coding tool after an ordinary search.
    assert [s["function"]["name"] for s in replay.focus(("fixture_7", "bash"))] == [
        "read_file", "discover_tools", "fixture_7", "bash",
    ]


def test_agent_start_schemas_are_compact_and_search_uses_filtered_catalog():
    from codeagents.core.loop.discovery import ToolDiscovery

    initial = {
        "bash", "edit_file", "grep", "ls", "read_file", "repo_map", "screenshot",
        "use_skill", "view_image", "write_file",
    }
    deferred = {"browser_check", "glob_files", "read_pdf", "search_code", "task", "web_search"}
    specs = [FunctionSpec(name=name) for name in sorted(initial | deferred)]
    discovery = ToolDiscovery(lambda: specs, maintenance=False, supplied=None)
    start = discovery.schemas()
    assert {spec["function"]["name"] for spec in start} == initial | {"discover_tools"}
    assert discovery.discover({"query": "read_pdf"}) == {"matches": ["read_pdf"]}
    assert discovery.schemas()[:len(start)] == start
    assert discovery.schemas()[-1]["function"]["name"] == "read_pdf"
    assert "web_fetch" not in discovery.discover({"query": "web_fetch"})["matches"]
    assert "web_fetch" not in discovery.allowed_names()


def test_restore_stops_after_filling_the_visible_tool_list(monkeypatch):
    from codeagents.core.loop.discovery import DISCOVER, ToolDiscovery
    from codeagents.core.schemas import FunctionContent, FunctionMessage

    names = [f"tool_{i}" for i in range(8)]
    specs = [FunctionSpec(name=name) for name in ["bash", *names]]
    history = ["unreachable", names[:4], [names[4], names[4], "bash", "removed"], names[5:]]
    chat = Chat(messages=[
        FunctionMessage(name=DISCOVER.name, content=[FunctionContent(function=json.dumps({"matches": group}))])
        for group in history
    ])
    original = FunctionMessage.text

    def read(message):
        assert message is not chat.messages[0], "Earlier searches can no longer affect the list"
        return original(message)

    monkeypatch.setattr(FunctionMessage, "text", read)
    discovery = ToolDiscovery(lambda: specs, maintenance=False, supplied=None)
    discovery.restore(chat)
    assert [schema["function"]["name"] for schema in discovery.schemas()] == ["bash", DISCOVER.name, *names]
