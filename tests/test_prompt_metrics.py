import json

from codeagents.observability.prompt_metrics import describe_prompt, prompt_prepared


def test_estimates_the_wire_prompt_by_source_and_diff():
    messages = [
        {"role": "system", "content": "Stay concise.\n<compacted-history>Earlier request</compacted-history>"},
        {"role": "user", "content": "Check src/app.py.\n\n<environment>Local workspace</environment>"},
        {"role": "assistant", "content": "I will read it.\n[Partial reasoning]A thought.[/Partial reasoning]",
         "tool_calls": [{"function": {"name": "read_file", "arguments": '{"path":"src/app.py"}'}}]},
        {"role": "tool", "content": "def main(): pass"},
    ]
    request = {"model": "local", "messages": messages, "tools": [{"function": {"name": "read_file"}}],
               "options": {"num_ctx": 16384}}
    first = prompt_prepared(request, "http://test.invalid")
    assert first["tool_schema_names"] == ["read_file"]
    assert "src/app.py" not in repr(first)
    counts, delta = describe_prompt(first["parts"], None)
    assert set(counts) == {
        "system", "summary", "user", "assistant", "reasoning", "tool_schemas", "tool_calls",
        "tool_results", "overhead",
    }
    assert not delta

    next_request = {**request, "messages": [*messages, {"role": "user", "content": "Proceed."}]}
    after = prompt_prepared(next_request, "http://test.invalid")
    assert after["scope"] == first["scope"]
    updated, delta = describe_prompt(after["parts"], first["parts"])
    assert delta["common_prefix_tokens"] == delta["previous_tokens"] == sum(counts.values())
    assert delta["new_user"] == updated["user"] - counts["user"]
    assert delta["new_tokens"] == delta["new_user"] + delta["new_overhead"]
    assert json.loads(json.dumps(updated)) == updated

    moved_window = prompt_prepared({**next_request, "options": {"num_ctx": 32768}}, "http://test.invalid")
    assert moved_window["scope"] != after["scope"]


def test_schema_names_use_only_bounded_final_definitions():
    from codeagents.observability.prompt_metrics import MAX_TOOL_SCHEMA_NAMES

    payload = {"messages": [{"role": "tool", "name": "not_in_schema"}]}
    assert "tool_schema_names" not in prompt_prepared(payload, "test")
    tools = [{"name": "search", "input_schema": {}}, {"function": {"name": "discover_tools"}},
             {"name": "a" * 129}, {"function": None}, {"name": "bad\nname"}]
    tools += [{"name": f"tool_{i}"} for i in range(100)]
    names = prompt_prepared({**payload, "tools": tools}, "test")["tool_schema_names"]
    assert names == ["search", "discover_tools", *(f"tool_{i}" for i in range(MAX_TOOL_SCHEMA_NAMES - 5))]


def test_stream_announces_wire_names_once_before_decode():
    from types import SimpleNamespace
    from codeagents.core.loop.model_call import stream_turn
    from codeagents.core.loop.state import RunState
    from codeagents.core.stream_events import stream_event_to_json
    from codeagents.observability.inference_progress import publish_inference_progress

    sent = ["read_file", "discover_tools"]
    def stream(**kwargs):
        assert len(kwargs["tool_schemas"]) == 3
        yield prompt_prepared({"tools": kwargs["tool_schemas"][:2]}, "fixture")
        for text in ("one", "two"):
            yield {"type": "delta", "content": text}

    agent = SimpleNamespace(runtime=SimpleNamespace(chat_stream=stream), _last_context_window=8192,
                            _last_estimate=265, _request_messages=lambda m: m, _turn_limits=dict,
                            last_prompt_snapshot=None, workspace=SimpleNamespace(chat_id="test"),
                            token_budget=SimpleNamespace(_count_tokens=len))
    names = [*sent, "bash"]
    state = RunState(agent=agent, model="fixture", model_name="fixture", mode="agent", messages=[],
                     allowed_tool_names=set(names), tool_schemas=[{"function": {"name": n}} for n in names])
    token = publish_inference_progress.set(True)
    try:
        rows = [stream_event_to_json(event) for event in stream_turn(state)]
    finally:
        publish_inference_progress.reset(token)
    announced, = [r for r in rows if "tool_schema_names" in r]
    assert announced["phase"] == "waiting" and announced["tool_schema_names"] == sent
    first_decode = next(i for i, r in enumerate(rows) if r.get("phase") == "decoding")
    assert rows.index(announced) < first_decode
