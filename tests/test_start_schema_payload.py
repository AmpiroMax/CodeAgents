"""Inspect the serialized Ollama request from the ordinary AgentCore entry point."""
import json
from unittest.mock import Mock

import pytest
from test_inference_gateway import FakeOpener, FakeResponse

from codeagents.core import orchestrator
from codeagents.core.budget import params
from codeagents.core.budget.context_overrides import set_context_preferences
from codeagents.core.budget.token_counter import MIN_CALIBRATION_SAMPLES
from codeagents.core.orchestrator import AgentCore
from codeagents.core.schemas import AssistantMessage, Chat, FunctionSpec, TextContent, UserMessage
from codeagents.observability.prompt_metrics import prompt_prepared

MINIMAL = ["read_file", "view_image", "discover_tools"]
CODING = [*MINIMAL, "edit_file", "write_file", "bash"]


@pytest.mark.parametrize("case", [
    "short", "schema_pressure", "total_pressure", "restored_history", "cold_cancelled_history",
    "small_window", "huge_schema", "large_instruction", "overflow", "ask", "explicit_tools",
])
def test_start_schema_payload(tmp_path, monkeypatch, record_property, case):
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    monkeypatch.setattr(params, "PARAMS_DIR", tmp_path / "params")
    window = 100_000
    restored = case in {"restored_history", "cold_cancelled_history"}
    if restored:
        window = 32_768
    ceiling = 4096 if case == "small_window" else window
    set_context_preferences("code", {"context_window": ceiling, "safe_max_tokens": ceiling})
    agent = AgentCore.from_workspace(tmp_path)
    model = agent.config.models["code"]
    provider = agent.runtime.provider_for(model)
    reply = {"message": {"role": "assistant", "content": "OK"}, "done": True}
    responses = [reply]
    if case == "overflow":
        responses.insert(0, {"done": True, "done_reason": "length", "prompt_eval_count": 3_000,
                             "eval_count": window - 3_000})
    if restored:
        (tmp_path / "check.py").write_text("print('ready')\n")
        responses.insert(0, {
            "message": {"role": "assistant", "tool_calls": [
                {"function": {"name": "read_file", "arguments": {"path": "check.py"}}},
            ]},
            "done": True,
        })
    transport = FakeOpener({
        "/api/ps": FakeResponse(body={"models": [{"name": model.name, "context_length": window}]}),
        "/api/tags": FakeResponse(body={"models": [{"name": model.name}]}),
        "/api/show": FakeResponse(body={"capabilities": ["tools", "vision"]}),
        "/api/chat": lambda: FakeResponse(lines=[json.dumps(responses.pop(0))]),
    })
    monkeypatch.setattr(provider, "opener", transport)
    monkeypatch.setattr(agent, "_inject_auto_recall", lambda _: None)
    if case == "huge_schema":
        catalog = agent._agent_tools_as_specs

        def huge_bash(**kwargs):
            return [s.model_copy(update={"description": "parameter detail " * 6_000}) if s.name == "bash" else s
                    for s in catalog(**kwargs)]

        monkeypatch.setattr(agent, "_agent_tools_as_specs", huge_bash)
    text = "Inspect this workspace."
    if restored or case in {"schema_pressure", "overflow"}:
        # A warm tokenizer calibration pushes the regular catalog above 4k.
        for _ in range(MIN_CALIBRATION_SAMPLES):
            agent.token_budget.record(model=model.name, predicted=1_000, actual=1_600)
    if case == "total_pressure":
        # Keep the threshold fixture independent of the checkout path, local
        # skills and project instructions. The mode prompt and schemas are real.
        monkeypatch.setattr(orchestrator, "capability_prompt_sections", lambda *args, **kwargs: "")
        monkeypatch.setattr(agent, "_environment_block", lambda: "## Environment\nWorkspace root: /fixture")
        monkeypatch.setattr(
            agent, "_environment_note",
            lambda: "<environment>\nCurrent directory: /fixture\n</environment>",
        )
        startup_check = Mock(wraps=agent._start_schema_pressure)
        monkeypatch.setattr(agent, "_start_schema_pressure", startup_check)
        text += " detail" * 7_250
    if case == "large_instruction":
        text += " detail" * 8_000
    chat = Chat.from_prompt(text, meta={"mode": "ask" if case == "ask" else "agent"})
    if restored:
        chat = Chat(id="restored", messages=[
            UserMessage(index=0, content=[TextContent(text="Inspect the previous build.")]),
            AssistantMessage(index=1, content=[TextContent(text="historical detail " * 6_500)]),
            UserMessage(index=2, content=[TextContent(text=text)]),
        ], meta={
            "mode": "agent",
            "last_run": {
                "status": "cancelled" if case == "cold_cancelled_history" else "completed",
                "model": model.name,
            },
        })
    if case == "explicit_tools":
        chat.functions = [FunctionSpec(name="read_file", description="Read a file")]
    try:
        events = list(agent.complete_chat_stream(chat, task="code"))
        assert events[-1].stop_reason == "completed"
        requests = [r for r in transport.requests if r["url"].endswith("/api/chat")]
        assert len(requests) == (2 if restored or case == "overflow" else 1)
        if case == "overflow":
            assert [s["function"]["name"] for s in requests[1]["body"]["tools"]] == MINIMAL
        payload = requests[0]["body"]
        if restored:
            assert requests[1]["body"]["tools"] == payload["tools"]
            assert requests[1]["body"]["messages"][-1]["role"] == "tool"
        metrics = prompt_prepared(payload, requests[0]["url"])
        record_property("schema_tokens", metrics["parts"][0].counts["tool_schemas"])
        names = [schema["function"]["name"] for schema in payload["tools"]]
        assert payload["options"]["num_ctx"] == ceiling
        if case == "ask":
            assert not {"discover_tools", "edit_file", "write_file", "bash"}.intersection(names)
            assert "view_image" in names
        elif case == "explicit_tools":
            assert names == ["read_file"]
        elif case == "short":
            assert set(CODING) <= set(names)
        elif restored or case in {"total_pressure", "schema_pressure", "overflow"}:
            assert names == CODING
            schema_tokens, other = agent.token_budget.estimate_raw_parts(
                messages=payload["messages"], tools=payload["tools"],
            )
            assert agent.token_budget.calibrated(model.name, schema_tokens) <= 4_000
            assert agent.token_budget.calibrated(model.name, schema_tokens + other) <= 10_000
            if case == "total_pressure":
                startup_check.assert_called_once()
                full_tools, full_text = agent.token_budget.estimate_raw_parts(
                    messages=startup_check.call_args.args[0],
                    tools=startup_check.call_args.kwargs["tool_schemas"],
                )
                assert agent.token_budget.calibrated(model.name, full_tools) <= 4_000
                assert agent.token_budget.calibrated(model.name, full_tools + full_text) > 10_000
            props = {s["function"]["name"]: s["function"]["parameters"]["properties"] for s in payload["tools"]}
            assert {"path", "selection_id", "new_text"} <= props["edit_file"].keys()
            assert {"path", "content"} <= props["write_file"].keys()
            assert "command" in props["bash"]
            if restored:
                assert "historical detail " * 6_500 not in json.dumps(payload["messages"])
                assert text in payload["messages"][-1]["content"]
                assert any(e.type == "notice" and "context" in e.message for e in events)
        elif case == "small_window":
            assert names == CODING
        else:
            assert names == MINIMAL
    finally:
        agent.shutdown()
