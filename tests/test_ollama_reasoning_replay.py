"""The native Ollama replay policy, through prepare, fit, and the wire payload."""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from codeagents.core.budget.params import prompt_budget
from codeagents.core.config import AppConfig, ModelProfile, ProviderConfig, RuntimeConfig
from codeagents.core.loop.model_call import _report_usage
from codeagents.core.loop.prepare import fit_turn_context, prepare_run
from codeagents.core.loop.state import RunState, TurnOutput
from codeagents.core.orchestrator import AgentCore
from codeagents.core.runtime.providers.base import pop_reasoning
from codeagents.core.runtime.providers.ollama import OllamaNativeProvider
from codeagents.core.runtime.providers.registry import RoutedRuntime
from codeagents.core.schemas import (
    AssistantMessage,
    Chat,
    FunctionCall,
    FunctionCallContent,
    FunctionContent,
    FunctionMessage,
    SystemMessage,
    TextContent,
    ThinkingContent,
    UserMessage,
)
from codeagents.core.workspace import Workspace

from test_inference_gateway import FakeOpener, FakeResponse, fixed_params

NAMED_QWEN = "qwen3.5:35b"
SAGE = "maternion/sage-a1.5:35b"
QWEN_SHOW = {
    "renderer": "qwen3.5", "parser": "qwen3.5", "capabilities": ["completion", "thinking", "tools"],
}
TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
RUNTIME = RuntimeConfig(base_url="http://127.0.0.1:9", api_key=None, default_model="general")


def _profile(model_name):
    return ModelProfile(key="general", name=model_name, role="general", context_tokens=32768, temperature=0)


def _build(provider, model, messages, *, tools=TOOLS):
    return provider._build_payload(
        model=model, messages=messages, temperature=None, max_tokens=None,
        reasoning_effort=model.reasoning_effort, tool_schemas=tools,
    )


def _assistant(index, call_id, thinking):
    return AssistantMessage(index=index, content=[
        ThinkingContent(thinking=thinking),
        FunctionCallContent(function_call=FunctionCall(id=call_id, name="read_file", arguments={"path": "check.py"})),
    ])


def _result(index, call_id):
    return FunctionMessage(index=index, name="read_file", function_call_id=call_id,
                           content=[FunctionContent(function="found")])


def test_renderer_alias_and_named_qwen_keep_the_same_prepared_and_fitted_tool_prefix(
    tmp_path, monkeypatch, fixed_params,
):
    outputs = []
    for name in (NAMED_QWEN, SAGE):
        model = _profile(name)
        config = AppConfig(runtime=replace(RUNTIME, kind="ollama"), models={model.key: model})
        agent = AgentCore(workspace=Workspace.from_path(tmp_path), config=config)
        provider = agent.runtime.provider_for(model)
        opener = FakeOpener({"/api/show": lambda: FakeResponse(body=QWEN_SHOW)})
        monkeypatch.setattr(provider, "opener", opener)
        monkeypatch.setattr(agent.runtime, "chat_stream", Mock(side_effect=AssertionError("generation")))
        monkeypatch.setattr(agent.router, "_installed_names", lambda *_: None)
        monkeypatch.setattr(agent, "_ensure_system_prompt", lambda chat, **_: chat)
        monkeypatch.setattr(agent, "_environment_note", lambda: "<environment/>")
        monkeypatch.setattr(agent, "_inject_auto_recall", lambda _: None)
        chat = Chat(id="fixture", messages=[
            UserMessage(index=0, content=[TextContent(text="Inspect the file.")]),
            _assistant(1, "read1", "Reasoning before the first tool."),
            _result(2, "read1"),
        ])
        with pytest.raises(StopIteration) as prepared:
            preparation = prepare_run(agent, chat, task=model.key)
            while True:
                next(preparation)
        state = prepared.value.value
        assert state.messages[-2].get("reasoning_content") == "Reasoning before the first tool.", name

        first, _ = agent._fit_context(state.messages, model=model, model_name=name, tool_schemas=TOOLS)
        batch = [
            _assistant(3, "read2", "Reasoning before the second tool.").to_openai(preserve_reasoning=True),
            _result(4, "read2").to_openai(),
        ]
        second, _ = agent._fit_context([*first, *batch], model=model, model_name=name, tool_schemas=TOOLS)
        request = agent._request_messages(second)
        assert agent._last_raw_estimate == agent.token_budget.estimate_raw(
            messages=request, tools=TOOLS,
            extra_text="Reasoning before the first tool.\nReasoning before the second tool.",
        )
        first_payload = _build(provider, model, agent._request_messages(first))
        next_payload = _build(provider, model, request)
        assert first_payload["messages"] == next_payload["messages"][:len(first_payload["messages"])]
        assert [m["thinking"] for m in next_payload["messages"] if "thinking" in m] == [
            "Reasoning before the first tool.", "Reasoning before the second tool.",
        ]
        assert json.dumps(next_payload) == json.dumps(_build(provider, model, request))
        assert [(req["method"], req["body"]) for req in opener.requests] == [("POST", {"model": name})]
        agent.runtime.chat_stream.assert_not_called()
        outputs.append([
            {key: value for key, value in payload.items() if key != "model"}
            for payload in (first_payload, next_payload)
        ])
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("renderer", ["qwen3.5", "qwen3.8"])
@pytest.mark.parametrize("previous_status", ["interrupted", "completed"])
def test_previous_reasoning_keeps_its_first_wire_render_across_a_tool_batch(
    tmp_path, monkeypatch, fixed_params, renderer, previous_status,
):
    model = _profile(SAGE)
    config = AppConfig(runtime=replace(RUNTIME, kind="ollama"), models={model.key: model})
    agent = AgentCore(workspace=Workspace.from_path(tmp_path), config=config)
    provider = agent.runtime.provider_for(model)
    provider.opener = FakeOpener({"/api/show": lambda: FakeResponse(body={
        **QWEN_SHOW, "renderer": renderer, "thinking": {"values": [False, True]},
    })})
    monkeypatch.setattr(agent.router, "_installed_names", lambda *_: None)
    monkeypatch.setattr(agent.runtime, "chat_stream", Mock(side_effect=AssertionError("generation")))
    monkeypatch.setattr(agent, "_ensure_system_prompt", lambda chat, **_: chat)
    monkeypatch.setattr(agent, "_environment_note", lambda: "<environment/>")
    monkeypatch.setattr(agent, "_inject_auto_recall", lambda _: None)
    monkeypatch.setattr(agent, "_summarise_corpus", Mock(side_effect=AssertionError("generation")))
    older_reasoning = "This older reasoning must stay off the wire."
    previous_reply = "The earlier build completed and reports are ready to review."
    previous_reasoning = "Carry forward the last bounded finding. " + "previous detail " * 8_000
    reasoning_prefix = "\n\n[Partial reasoning]\n"
    reasoning_suffix = "\n[/Partial reasoning]"
    if previous_status == "completed":
        # Match the sizes of the recorded Sage reply without copying the conversation.
        reasoning_length = 4661 - len(previous_reply + reasoning_prefix + reasoning_suffix)
        previous_reasoning = previous_reasoning[:reasoning_length]
    previous_thinking = ThinkingContent(
        thinking=previous_reasoning,
        meta={"interrupted": True} if previous_status == "interrupted" else None,
    )
    chat = Chat(id="previous-reasoning", messages=[
        SystemMessage(index=0, content=[TextContent(text="Inspect the workspace.")]),
        UserMessage(index=1, content=[TextContent(text="Start.")]),
        AssistantMessage(index=2, content=[ThinkingContent(thinking=older_reasoning)]),
        UserMessage(index=3, content=[TextContent(text="Check the build.")]),
        AssistantMessage(index=4, content=[previous_thinking, TextContent(text=previous_reply)]),
        UserMessage(index=5, content=[TextContent(text="Read the result.")]),
    ], meta={
        "reasoning_effort": {model.key: "none"},
        "last_run": {"status": "completed", "model": model.name} if previous_status == "completed" else None,
    })

    def prepare_and_fit(chat):
        with pytest.raises(StopIteration) as stopped:
            preparation = prepare_run(agent, chat, task=model.key)
            while True:
                next(preparation)
        state = stopped.value.value
        assert state.model.reasoning_effort == "none"
        return state.model, fit(state.messages, state.model)

    def fit(messages, profile):
        fitted, _ = agent._fit_context(messages, model=profile, model_name=profile.name, tool_schemas=TOOLS)
        return fitted

    routed, first = prepare_and_fit(chat)
    wire = _build(provider, routed, agent._request_messages(first))
    assert len(wire["messages"]) == 6
    previous = wire["messages"][4]
    field = "content" if renderer == "qwen3.5" else "thinking"
    assert "Carry forward the last bounded finding." in previous[field]
    assert ("[Partial reasoning]" in previous["content"]) == (renderer == "qwen3.5")
    if previous_status == "interrupted":
        assert "Original reasoning saved:" in previous[field]
        assert len(previous[field]) < 2_000
    elif renderer == "qwen3.5":
        assert previous["content"] == previous_reply + reasoning_prefix + previous_reasoning + reasoning_suffix
        assert (len(previous["content"]), len(previous_reply)) == (4661, 60)
    else:
        assert previous["content"] == previous_reply
        assert previous["thinking"] == previous_reasoning
    assert older_reasoning not in json.dumps(wire)
    assert wire["think"] is False

    current_call = _assistant(6, "read1", "Reasoning for this tool.")
    current_result = _result(7, "read1")
    second = fit(
        [*first, current_call.to_openai(preserve_reasoning=True), current_result.to_openai()], routed,
    )
    continued = _build(provider, routed, agent._request_messages(second))
    assert len(continued["messages"]) == 8
    assert continued["options"] == wire["options"] and continued["tools"] == wire["tools"]
    assert continued["think"] == wire["think"]
    assert json.dumps(continued["messages"][:len(wire["messages"])]) == json.dumps(wire["messages"])
    assert continued["messages"][-2]["thinking"] == "Reasoning for this tool."
    assert older_reasoning not in json.dumps(continued)
    if previous_status == "interrupted":
        assert previous_reasoning not in json.dumps(continued)
    assert chat.messages[4].content[0].thinking == previous_reasoning

    # Force ordinary elision of old tool results, without dropping the
    # earlier reply. Once the prefix is compacted it no longer pins reasoning.
    more = [*second]
    for i in range(24):
        more.extend([
            _assistant(8 + 2 * i, f"extra{i}", "").to_openai(),
            FunctionMessage(
                index=9 + 2 * i, function_call_id=f"extra{i}",
                content=[FunctionContent(function="result " * 1_300)],
            ).to_openai(),
        ])
    compacted, notices = agent._fit_context(more, model=routed, model_name=routed.name, tool_schemas=TOOLS)
    assert any("elided" in notice for notice in notices)
    compacted_wire = _build(provider, routed, agent._request_messages(compacted))
    assert {"role": "assistant", "content": previous_reply} in compacted_wire["messages"]
    assert "Carry forward the last bounded finding." not in json.dumps(compacted_wire)

    followup = chat.model_copy(update={"messages": [
        *chat.messages, current_call, current_result,
        UserMessage(index=8, content=[TextContent(text="Next user turn.")]),
    ]})
    _, third = prepare_and_fit(followup)
    response = _build(provider, routed, agent._request_messages(third))
    assert "Carry forward the last bounded finding." not in json.dumps(response)
    assert provider.opener.requests[0]["url"].endswith("/api/show")
    assert len(provider.opener.requests) == 1
    agent.runtime.chat_stream.assert_not_called()


@pytest.mark.parametrize("phase", [
    "rolling", "at-budget", "over-budget", "small-window", "overflow-retry", "cold-followup", "interrupt-restore",
])
def test_sage_long_tool_reasoning_uses_the_rolling_input_budget(tmp_path, monkeypatch, fixed_params, phase):
    model = _profile("fixture/sage:35b")
    config = AppConfig(runtime=replace(RUNTIME, kind="ollama"), models={model.key: model})
    agent = AgentCore(workspace=Workspace.from_path(tmp_path), config=config)
    provider = agent.runtime.provider_for(model)
    provider.opener = FakeOpener({"/api/show": lambda: FakeResponse(body=QWEN_SHOW)})
    monkeypatch.setattr(agent.runtime, "chat_stream", Mock(side_effect=AssertionError("generation")))
    monkeypatch.setattr(agent, "_summarise_corpus", Mock(side_effect=AssertionError("generation")))
    monkeypatch.setattr(agent.runtime, "count_prompt_tokens", lambda *a, **kw: None)
    fixed_params.num_ctx = 32_768
    tools = [*TOOLS, {"type": "function", "function": {
        "name": "edit_file", "parameters": {"type": "object"},
    }}]

    initial = [
        {"role": "system", "content": "Reference " * 3_000},
        {"role": "user", "content": "Check the invariant."},
    ]
    agent._start_compaction_state(Chat.from_prompt("Check the invariant."), initial, "agent")
    state = RunState(agent, model, model.name, "agent", {"read_file", "edit_file"}, tools, initial)

    def fit():
        assert not any(getattr(event, "level", None) == "warn" for event in fit_turn_context(state))

    def wire():
        agent._context.mark_dispatched(state.messages)
        return _build(provider, model, agent._request_messages(state.messages), tools=tools)

    fit()
    for index, size in ((2, 4_800), (4, 1_200)):
        call_id = f"read{index}"
        state.messages.extend([
            _assistant(index, call_id, "Find the calculation.").to_openai(preserve_reasoning=True),
            {**_result(index + 1, call_id).to_openai(), "content": "value " * size},
        ])
        fit()
    usage = list(_report_usage(state, TurnOutput(), {
        "prompt_tokens": 9_115, "completion_tokens": 9_034,
        "context_window": 32_768, "runtime_context_window": 32_768, "cached_prompt_tokens": 8_701,
    }))[0]
    assert (usage.prompt_tokens, usage.completion_tokens) == (9_115, 9_034)
    previous = state.messages.copy()
    first_wire = wire()
    assert len(first_wire["messages"]) == 6
    invariant = "The recorded maximum never decreases."
    # Match the recorded length and frequency without retaining any logged content.
    reasoning = ("datum " * 250 + "x, " * 240 + invariant + "\n") * 8
    reasoning += ("datum " * 6_000)[:33_511 - len(reasoning)]
    assert len(reasoning) == 33_511 and reasoning.count(invariant) == 8
    assert invariant not in reasoning[:630] and invariant not in reasoning[-270:]
    current = _assistant(6, "edit", reasoning).to_openai(preserve_reasoning=True)
    current["tool_calls"][0]["function"]["name"] = "edit_file"
    result = {**_result(7, "edit").to_openai(), "name": "edit_file", "content": ("updated " * 50)[:393]}

    if phase in {"cold-followup", "interrupt-restore"}:
        latest = {"role": "user", "content": "Check the next input."}
        state.messages = [{**m} for m in previous] + [current, result, latest]
        restore = phase == "interrupt-restore"
        chat = Chat.from_prompt(latest["content"], meta={
            "last_run": {"status": "cancelled" if restore else "completed", "model": model.name},
        })
        agent._start_compaction_state(chat, state.messages, "agent")
        assert agent._context.resuming_interruption is restore
    else:
        state.messages = [*previous, current, result]

    request = agent._request_messages(state.messages)
    thinking = "\n".join(reason for m in request if (reason := pop_reasoning(m)[1]))
    uncut_tokens = agent.token_budget.estimate(model=model.name, messages=request, tools=tools, extra_text=thinking)
    if phase in {"rolling", "at-budget", "over-budget"}:
        assert 17_000 < uncut_tokens < 20_000
    if phase in {"at-budget", "over-budget"}:
        budget = uncut_tokens - int(phase == "over-budget")
        window = 4 * budget // 3
        assert prompt_budget(window) == budget
        agent.token_budget.observe_context_window(model.name, window)
    elif phase == "small-window":
        agent.token_budget.observe_context_window(model.name, 12_288)

    if phase == "overflow-retry":
        state.messages, _ = agent._fit_context(
            state.messages, model=model, model_name=model.name, tool_schemas=tools, recovering=True,
        )
    else:
        fit()
    final_wire = wire()
    wire_edit = next(m for m in final_wire["messages"] if m.get("tool_calls") and
                     m["tool_calls"][0]["function"]["name"] == "edit_file")
    if phase in {"rolling", "at-budget"}:
        assert final_wire["messages"][:-2] == first_wire["messages"]
        assert final_wire["options"] == first_wire["options"] and final_wire["tools"] == first_wire["tools"]
        assert wire_edit["thinking"] == reasoning, len(wire_edit["thinking"])
        assert agent._last_estimate == uncut_tokens <= prompt_budget(agent._last_context_window)
        state.messages.extend([
            _assistant(8, "check", "Verify the updated result.").to_openai(preserve_reasoning=True),
            _result(9, "check").to_openai(),
        ])
        if phase == "at-budget":
            agent.token_budget.observe_context_window(model.name, 32_768)
        fit()
        again = wire()
        assert again["messages"][:-2] == final_wire["messages"]
    else:
        bounded = wire_edit.get("thinking", "") + wire_edit["content"]
        assert "32611 chars omitted" in bounded and invariant not in bounded
        if phase in {"cold-followup", "small-window", "overflow-retry"}:
            assert agent._last_estimate <= 10_000
        if phase == "interrupt-restore":
            assert all(old is new for old, new in zip(previous, state.messages))
    agent.runtime.chat_stream.assert_not_called()


@pytest.mark.parametrize(
    "name, show, override, expected, reads",
    [
        (SAGE, QWEN_SHOW, None, "thinking", 1),
        (SAGE, QWEN_SHOW, False, None, 0),
        (SAGE, QWEN_SHOW, True, "thinking", 0),
        (NAMED_QWEN, None, None, "thinking", 1),
        (SAGE, None, None, None, 1),
        (NAMED_QWEN, {"capabilities": ["thinking"]}, None, "thinking", 1),
        (SAGE, {"parser": "qwen3.5", "capabilities": ["thinking"]}, None, None, 1),
        (NAMED_QWEN, {"renderer": "inkling2", "parser": "qwen3.5"}, None, None, 1),
        (SAGE, {"renderer": "qwen3.8", "parser": "qwen3.5"}, None, "thinking", 1),
        (SAGE, {"renderer": "custom-qwen3.5"}, None, None, 1),
    ],
)
def test_native_payload_reasoning_policy(name, show, override, expected, reads, fixed_params):
    quirks = {} if override is None else {"send_back_reasoning": override}
    provider = OllamaNativeProvider(ProviderConfig(
        id="native", kind="ollama", base_url=RUNTIME.base_url, quirks=quirks,
    ))
    routes = {} if show is None else {"/api/show": lambda: FakeResponse(body=show)}
    provider.opener = FakeOpener(routes)
    model = _profile(name)
    messages = [
        {"role": "user", "content": "Inspect"},
        {"role": "assistant", "content": "", "reasoning_content": "recent thinking"},
    ]
    payload = _build(provider, model, messages)
    assert payload["messages"][-1].get("thinking") == ("recent thinking" if expected else None)
    assert _build(provider, model, messages) == payload
    assert len(provider.opener.requests) == reads
    assert all(req["url"].endswith("/api/show") for req in provider.opener.requests)


def test_qwen_renderer_keeps_its_variant_when_the_parser_has_a_different_name(fixed_params):
    provider = OllamaNativeProvider(ProviderConfig(id="native", kind="ollama", base_url=RUNTIME.base_url))
    provider.opener = FakeOpener({
        "/api/show": lambda: FakeResponse(body={"renderer": "qwen3.8", "parser": "qwen3.5"}),
    })
    messages = [
        {"role": "user", "content": "Inspect"},
        {"role": "assistant", "content": "", "reasoning_content": "Retained reasoning"},
        {"role": "user", "content": "Continue"},
    ]
    payload = _build(provider, _profile(SAGE), messages)
    assert payload["messages"][1] == {"role": "assistant", "content": "", "thinking": "Retained reasoning"}


def test_compatible_gateway_keeps_configured_replay_without_using_ollama_metadata():
    model = replace(_profile(SAGE), provider="compat")
    provider = ProviderConfig(id="compat", quirks={"server": "ollama"})
    config = AppConfig(runtime=RUNTIME, models={model.key: model}, providers={provider.id: provider})
    runtime = RoutedRuntime(config)
    adapter = runtime.provider_for(model)
    adapter.opener = FakeOpener({"/api/show": lambda: FakeResponse(body=QWEN_SHOW)})
    replay = runtime.reasoning_replay(model)
    assert not replay.latest and not replay.qwen_variant and not replay.history_model
    assert adapter.opener.requests == []


def test_measurement_of_another_layout_keeps_the_qwen_prefix_snapshot(tmp_path):
    from codeagents.core.conversation.context_request import RequestContext
    from codeagents.core.runtime.reasoning import OLLAMA_PREVIOUS_REASONING

    assistant = {"role": "assistant", "content": "Previous reply", "reasoning_content": "Previous reasoning"}
    user = {"role": "user", "content": "Continue"}
    context = RequestContext(restore_latest_reasoning=True, keep_tool_reasoning=True)
    context.render([assistant, user], remember_previous_reasoning="thinking")
    followup = [assistant, user, {"role": "assistant", "content": "Tool step"}]
    request = context.render(followup)
    assert request[0][OLLAMA_PREVIOUS_REASONING] == "thinking"

    context.history_evidence = tmp_path / "alternate.jsonl"
    context.render(followup)
    context.history_evidence = None
    assert context.render(followup) == request
