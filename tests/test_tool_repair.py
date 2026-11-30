"""Tool-call repair: malformed JSON, near-miss arguments, example calls, constrained re-ask."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from codeagents.core.budget.params import ModelParams
from codeagents.core.config import ModelProfile, ProviderConfig
from codeagents.core.conversation.tool_repair import (
    coerce_arguments,
    example_call,
    parse_arguments,
    schema_problems,
    tool_json_schema,
)
from codeagents.core.orchestrator import AgentCore
from codeagents.core.permissions import Permission
from codeagents.core.runtime.providers import ollama as ollama_mod
from codeagents.core.runtime.providers import openai_compat as openai_mod
from codeagents.core.runtime.providers.ollama import OllamaNativeProvider
from codeagents.core.runtime.providers.openai_compat import OpenAICompatProvider
from codeagents.core.schemas import Chat, TextContent, UserMessage
from codeagents.core.stream_events import stream_event_to_json
from codeagents.core.workspace import Workspace
from codeagents.tools import ToolSpec, build_native_registry


@pytest.fixture(scope="module")
def tools(tmp_path_factory: pytest.TempPathFactory):
    return build_native_registry(Workspace.from_path(tmp_path_factory.mktemp("ws")))


# ── parsing ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('{"path": "a.txt", "limit": 5}', {"path": "a.txt", "limit": 5}),
        ('{"path": "a.txt",}', {"path": "a.txt"}),  # trailing comma
        ("{'path': 'a.txt'}", {"path": "a.txt"}),  # single quotes
        ('{"path": "C:\\Users\\me\\a.txt"}', {"path": "C:\\Users\\me\\a.txt"}),  # raw backslashes
        ('{"content": "line1\nline2", "path": "a"}', {"content": "line1\nline2", "path": "a"}),
        ('"{\\"path\\": \\"a.txt\\"}"', {"path": "a.txt"}),  # double-encoded
    ],
)
def test_parse_arguments_repairs_small_breakage(raw: str, expected: dict[str, Any]) -> None:
    value, _repaired = parse_arguments(raw)
    assert value == expected


def test_parse_arguments_never_completes_a_cut_off_object() -> None:
    # A reply cut off mid-write_file must not become a truncated file.
    assert parse_arguments('{"path": "a.js", "content": "function f() {\\n  ret')[0] is None
    assert parse_arguments("not json at all")[0] is None
    assert parse_arguments("")[0] == {} and parse_arguments(None)[0] == {}
    assert parse_arguments("[1, 2]")[0] == [1, 2]  # parsed; rejected later as non-object


# ── near misses ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("value", ["3", 3, None])
def test_repair_preserves_values_for_union_schema(value) -> None:
    spec = ToolSpec("lookup", "mcp", Permission.READ_ONLY, "", mcp_input_schema={
        "properties": {"key": {"type": ["string", "integer", "null"]}},
    })
    assert coerce_arguments(spec, {"key": value}) == ({"key": value}, [])


def test_aliases_types_and_empty_extras_are_fixed(tools) -> None:
    args, fixes = coerce_arguments(
        tools.get("edit_file"), {"file": "tetris.js", "old_text": "a", "new_text": "b"}
    )
    assert args == {"path": "tetris.js", "old_text": "a", "new_text": "b"}
    assert fixes == ["file → path"]

    args, fixes = coerce_arguments(
        tools.get("read_file"), {"path": "a.txt", "offset": "10", "limit": 20.0}
    )
    assert args == {"path": "a.txt", "offset": 10, "limit": 20}

    args, _ = coerce_arguments(tools.get("ls"), {"path": ".", "all": "true", "long": 0})
    assert args["all"] is True and args["long"] is False

    edits = [{"line": 1, "old_lines": ["a"], "new_lines": ["b"]}]
    args, _ = coerce_arguments(tools.get("edit_file"), {"path": "a", "edits": json.dumps(edits)})
    assert args["edits"] == edits

    # gpt-oss: list_plans {"query": ""} — an empty unknown argument is noise.
    args, fixes = coerce_arguments(tools.get("list_plans"), {"query": ""})
    assert args == {} and fixes == ["dropped empty query"]
    # A non-empty unknown argument is intent; it stays (and is rejected).
    assert coerce_arguments(tools.get("web_search"), {"query": "q", "url": "x"})[0]["url"] == "x"


def test_declared_names_are_never_aliased(tools) -> None:
    # use_skill has its own `file` parameter.
    args, fixes = coerce_arguments(tools.get("use_skill"), {"name": "pdf", "file": "a.md"})
    assert args == {"name": "pdf", "file": "a.md"} and fixes == []


def test_shell_query_heredoc_repair_preserves_approval_and_contents(tools):
    payload = "cat > game.cpp <<'CPP'\n" + "/* Дудлик */\n" * 1000 + "CPP\n"
    args = {"query": payload, "ask_user_reason": "Replace the complete file?"}
    repaired, changes = coerce_arguments(tools.get("bash"), args)
    assert changes == ["query → command"]
    assert repaired == {"command": payload, "ask_user_reason": args["ask_user_reason"]}
    conflicting = {**args, "command": "pwd"}
    assert coerce_arguments(tools.get("bash"), conflicting)[0] == conflicting


def test_schema_problems_and_example_calls(tools) -> None:
    edit = tools.get("edit_file")
    missing, wrong = schema_problems(edit, {"edits": [{"line": 1, "path": "a"}]})
    assert missing == ["path"] and wrong == []
    assert schema_problems(tools.get("read_file"), {"path": "a", "limit": "x"})[1] == [
        "limit: expected integer, got str"
    ]
    # An empty string is a value (an empty __init__.py), not a missing one.
    assert schema_problems(tools.get("write_file"), {"path": "pkg/__init__.py", "content": ""}) == ([], [])
    # The example closest to what the model tried.
    assert example_call(edit, {"path": "a", "old_text": "x"}).startswith(
        'edit_file {"path":"README.md","old_text"'
    )
    assert '"edits"' in example_call(edit, {"edits": []})
    # No Example: line in the description — built from the schema.
    fetch = replace(tools.get("web_fetch"), description="Fetch a URL.")
    assert example_call(fetch) == 'web_fetch {"url": "<url>"}'
    schema = tool_json_schema(tools.get("read_file"))
    assert schema["required"] == ["path"] and schema["properties"]["limit"] == {"type": "integer"}


def test_strict_validation_returns_an_example(tmp_path: Path) -> None:
    agent = AgentCore.from_workspace(tmp_path)
    spec = agent.tools.get("edit_file")
    error = agent._invalid_tool_arguments(
        "edit_file", {"edits": [{"line": 48, "path": "t.js"}]}, spec, strict=True
    )
    assert error["missing_arguments"] == ["path"]
    assert "edit_file {" in error["example"] and error["example"] in error["message_to_model"]
    # Lenient callers (MCP, sub-agents) keep the handlers' own defaults.
    assert agent._invalid_tool_arguments("edit_file", {"edits": []}, spec) is None
    unparsable = agent._invalid_tool_arguments("edit_file", None, spec)
    assert unparsable["reason"] == "The arguments are not valid JSON."
    extra = agent._invalid_tool_arguments(
        "read_file", {"path": "d", "nope": 1}, agent.tools.get("read_file")
    )
    assert extra["extra_arguments"] == ["nope"] and extra["example"].startswith("read_file {")


# ── through the agent loop ──────────────────────────────────────────────


def _agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, turns: list[list[dict[str, Any]]]):
    agent = AgentCore.from_workspace(tmp_path)
    agent.policy.allow_workspace_write = True
    script = iter(turns)
    requests: list[list[dict[str, Any]]] = []

    def fake_stream(*, model, messages, tool_schemas=None, **_: Any):
        requests.append(json.loads(json.dumps(messages)))
        yield from next(script)
        yield {"type": "done"}

    monkeypatch.setattr(agent.runtime, "chat_stream", fake_stream)
    monkeypatch.setattr(agent.runtime, "loaded_context_length", lambda _m: None)
    monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _m: None)
    monkeypatch.setattr(agent.runtime, "complete_json", lambda **_k: None)
    return agent, requests


def _rows(agent: AgentCore) -> list[dict[str, Any]]:
    chat = Chat(messages=[UserMessage(index=0, content=[TextContent(text="go")])])
    return [stream_event_to_json(e) for e in agent.complete_chat_stream(chat, task="general")]


def _call(name: str, arguments: str) -> dict[str, Any]:
    return {"type": "tool_call", "name": name, "arguments": arguments}


def test_gpt_oss_near_misses_run_after_repair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "tetris.js").write_text("const color = '#FFF';\n", encoding="utf-8")
    agent, requests = _agent(
        tmp_path,
        monkeypatch,
        [
            [_call("edit_file", '{"file":"tetris.js","old_text":"#FFF","new_text":"#000"}')],
            [_call("read_file", "{'path': 'tetris.js', 'limit': '5',}")],
            [{"type": "delta", "content": "done"}],
        ],
    )
    rows = _rows(agent)
    assert (tmp_path / "tetris.js").read_text(encoding="utf-8") == "const color = '#000';\n"
    calls = [r for r in rows if r["type"] == "tool_call"]
    # The announced (and persisted) call is the repaired one.
    assert json.loads(calls[0]["arguments"])["path"] == "tetris.js"
    assert json.loads(calls[1]["arguments"]) == {"path": "tetris.js", "limit": 5}
    notices = [r["message"] for r in rows if r["type"] == "notice"]
    assert "Repaired edit_file arguments: file → path." in notices
    assert any(n.startswith("Repaired read_file arguments: fixed malformed JSON") for n in notices)
    results = [r["result"] for r in rows if r["type"] == "tool_result"]
    assert "error" not in json.loads(results[0]) and "#000" in results[1]
    # The model's history shows the repaired call too.
    assert json.loads(requests[1][-2]["tool_calls"][0]["function"]["arguments"])["path"] == "tetris.js"


def test_unrepairable_call_gets_an_error_with_an_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, _ = _agent(
        tmp_path,
        monkeypatch,
        [[_call("write_file", '{"path": "a.js", "content": "x')], [{"type": "delta", "content": "ok"}]],
    )
    rows = _rows(agent)
    result = json.loads(next(r for r in rows if r["type"] == "tool_result")["result"])
    assert result["reason"] == "The arguments are not valid JSON."
    assert result["example"].startswith("write_file {")
    assert not (tmp_path / "a.js").exists()
    # The call is still announced (after the failed re-ask), so history is complete.
    assert [r["type"] for r in rows].count("tool_call") == 1


def test_missing_required_argument_is_rejected_before_the_tool_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, _ = _agent(
        tmp_path,
        monkeypatch,
        [
            [_call("edit_file", '{"edits":[{"line":1,"old_lines":["a"],"new_lines":["b"],"path":"t.js"}]}')],
            [{"type": "delta", "content": "ok"}],
        ],
    )
    result = json.loads(next(r for r in _rows(agent) if r["type"] == "tool_result")["result"])
    assert result["missing_arguments"] == ["path"]
    assert "at the top level" in result["message_to_model"]


def test_unparsable_arguments_get_one_constrained_reask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    agent, _ = _agent(
        tmp_path,
        monkeypatch,
        [[_call("read_file", '{"path": a.txt')], [{"type": "delta", "content": "ok"}]],
    )
    asked: list[dict[str, Any]] = []

    def complete_json(*, model, messages, schema, **_: Any) -> str:
        asked.append({"messages": messages, "schema": schema})
        return '{"path": "a.txt"}'

    monkeypatch.setattr(agent.runtime, "complete_json", complete_json)
    rows = _rows(agent)
    assert len(asked) == 1
    assert asked[0]["schema"]["required"] == ["path"]
    assert '{"path": a.txt' in asked[0]["messages"][-1]["content"]
    call = next(r for r in rows if r["type"] == "tool_call")
    assert json.loads(call["arguments"]) == {"path": "a.txt"}
    assert "hello" in next(r for r in rows if r["type"] == "tool_result")["result"]
    assert any("re-asked the model" in r["message"] for r in rows if r["type"] == "notice")


def test_reask_approval_field_is_local_to_the_request(tmp_path, monkeypatch):
    from codeagents.core.model_confirmation import ASK_USER_REASON

    agent, _ = _agent(tmp_path, monkeypatch, [])
    schemas = []
    monkeypatch.setattr(agent.runtime, "complete_json", lambda **kw: schemas.append(kw["schema"]))
    for full_access in (False, True):
        agent.workspace.full_access = full_access
        call = _call("web_fetch", '{"url":')
        list(agent._reask_call_arguments(call, model=None, mode="agent"))
    assert [ASK_USER_REASON in schema["properties"] for schema in schemas] == [True, False]
    assert ASK_USER_REASON not in agent.tools.get("web_fetch").mcp_input_schema["properties"]


def test_no_reask_when_the_reply_was_cut_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from codeagents.core.runtime.providers.base import OUTPUT_LIMIT_MESSAGE

    agent, _ = _agent(
        tmp_path,
        monkeypatch,
        [
            [_call("write_file", '{"path": "a.js", "content": "x'),
             {"type": "error", "message": OUTPUT_LIMIT_MESSAGE}],
            [{"type": "delta", "content": "ok"}],
        ],
    )
    monkeypatch.setattr(
        agent.runtime, "complete_json", lambda **_k: pytest.fail("must not re-ask")  # type: ignore[arg-type]
    )
    rows = _rows(agent)
    assert json.loads(next(r for r in rows if r["type"] == "tool_result")["result"])["error"]


# ── providers ───────────────────────────────────────────────────────────


def test_reasoning_exhausting_output_budget_does_not_repeat_generation(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, monkeypatch, [[
        {"type": "thinking", "content": "planning"},
        {"type": "error", "code": "output_limit", "message": "Output limit reached"},
    ]])
    rows = _rows(agent)
    assert rows[-1]["stop_reason"] == "output_limit"
    assert not any(row["type"] == "notice" and "Auto-continue" in row["message"] for row in rows)


class _Response:
    def __init__(self, body: Any) -> None:
        self.body = body

    def read(self) -> bytes:
        return json.dumps(self.body).encode()

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *_: Any) -> bool:
        return False


class _Opener:
    def __init__(self, body: Any) -> None:
        self.body = body
        self.sent: list[dict[str, Any]] = []

    def open(self, request: Any, timeout: float | None = None) -> _Response:
        self.sent.append({"url": request.full_url, "body": json.loads(request.data)})
        return _Response(self.body)


@pytest.fixture
def fixed_params(monkeypatch: pytest.MonkeyPatch) -> None:
    params = ModelParams(num_ctx=8192)
    for mod in (ollama_mod, openai_mod):
        monkeypatch.setattr(mod, "load_params", lambda *_a, **_k: params)


PROFILE = ModelProfile(key="m", name="m:1b", role="general", context_tokens=8192, temperature=0.2)
SCHEMA = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}


def test_native_ollama_constrains_with_format(fixed_params: None) -> None:
    provider = OllamaNativeProvider(ProviderConfig(id="p", kind="ollama", base_url="http://127.0.0.1:9"))
    provider.opener = _Opener({"message": {"role": "assistant", "content": '{"path": "a"}'}})
    out = provider.complete_json(model=PROFILE, messages=[{"role": "user", "content": "x"}], schema=SCHEMA)
    assert out == '{"path": "a"}'
    body = provider.opener.sent[0]["body"]
    assert provider.opener.sent[0]["url"].endswith("/api/chat")
    assert body["format"] == SCHEMA and body["stream"] is False and "tools" not in body


def test_openai_compat_constrains_with_response_format(fixed_params: None) -> None:
    provider = OpenAICompatProvider(ProviderConfig(id="p", base_url="http://127.0.0.1:9/v1"))
    provider.opener = _Opener({"choices": [{"message": {"content": '{"path": "a"}'}}]})
    assert provider.complete_json(model=PROFILE, messages=[], schema=SCHEMA) == '{"path": "a"}'
    body = provider.opener.sent[0]["body"]
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA
    assert "stream" not in body and "tools" not in body
    off = OpenAICompatProvider(
        ProviderConfig(id="p", base_url="http://x/v1", quirks={"supports_json_schema": False})
    )
    assert off.complete_json(model=PROFILE, messages=[], schema=SCHEMA) is None


def test_edit_schema_describes_nested_lines_for_generation_and_repair(tools, tmp_path, monkeypatch):
    monkeypatch.setenv("CODEAGENTS_DISABLE_MCP", "1")
    agent = AgentCore.from_workspace(tmp_path)
    try:
        edit = next(tool for tool in agent._agent_tools_as_specs(mode="maintain") if tool.name == "edit_file")
        schema = edit.to_json_schema()["function"]["parameters"]
        items = schema["properties"]["edits"]["items"]
        assert items == tool_json_schema(tools.get("edit_file"))["properties"]["edits"]["items"]
        assert set(items["required"]) == {"line", "old_lines", "new_lines"}
        assert items["properties"]["new_lines"] == {"type": "array", "items": {"type": "string"}}
    finally:
        agent.shutdown()
