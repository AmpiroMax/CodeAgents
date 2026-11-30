"""Regression tests for the agent harness: prompt, history replay, context hygiene."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from codeagents.core.orchestrator import (
    TOOL_RESULT_MAX_CHARS,
    AgentCore,
    _cap_tool_text,
    _elide_old_context,
)
from codeagents.core.schemas import (
    AssistantMessage,
    Chat,
    FunctionCall,
    FunctionCallContent,
    FunctionContent,
    FunctionMessage,
    TextContent,
    ThinkingContent,
    UserMessage,
)
from codeagents.core.workspace import Workspace
from codeagents.tools.shell import dangerous_shell


def test_replay_uses_structured_tool_calls_and_drops_thinking() -> None:
    chat = Chat(
        messages=[
            UserMessage(index=0, content=[TextContent(text="make a file")]),
            AssistantMessage(
                index=1,
                content=[
                    ThinkingContent(thinking="let me think"),
                    TextContent(text="Creating it."),
                    FunctionCallContent(
                        function_call=FunctionCall(
                            id="call_a", name="write_file", arguments={"path": "a.txt"}
                        )
                    ),
                ],
            ),
            FunctionMessage(
                index=2,
                content=[FunctionContent(function='{"ok": true}')],
                name="write_file",
                function_call_id="call_a",
            ),
        ]
    )
    msgs = chat.to_openai_messages()
    assistant = msgs[1]
    assert assistant["content"] == "Creating it."
    assert "let me think" not in json.dumps(msgs)
    assert assistant["tool_calls"][0]["id"] == "call_a"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"path": "a.txt"}
    assert msgs[2] == {"role": "tool", "tool_call_id": "call_a", "content": '{"ok": true}'}


def test_replay_relinks_legacy_mismatched_tool_ids() -> None:
    chat = Chat(
        messages=[
            UserMessage(index=0, content=[TextContent(text="hi")]),
            AssistantMessage(
                index=1,
                content=[FunctionCallContent(function_call=FunctionCall(name="ls", arguments={}))],
            ),
            FunctionMessage(
                index=2,
                content=[FunctionContent(function="[]")],
                name="ls",
                function_call_id="call_0_0",
            ),
        ]
    )
    msgs = chat.to_openai_messages()
    assert msgs[2]["tool_call_id"] == msgs[1]["tool_calls"][0]["id"]


def _call(call_id: str, name: str, **arguments: Any) -> FunctionCallContent:
    return FunctionCallContent(
        function_call=FunctionCall(id=call_id, name=name, arguments=arguments)
    )


def _assert_every_call_answered(msgs: list[dict[str, Any]]) -> None:
    """OpenAI's invariant: each tool_call is answered right after its message."""
    for i, msg in enumerate(msgs):
        asked = [tc["id"] for tc in msg.get("tool_calls", [])]
        if not asked:
            continue
        answered = []
        for follow in msgs[i + 1 :]:
            if follow["role"] != "tool":
                break
            answered.append(follow["tool_call_id"])
        assert sorted(answered) == sorted(asked), (i, asked, answered)
    ids = [tc["id"] for m in msgs for tc in m.get("tool_calls", [])]
    assert len(ids) == len(set(ids)), ids


def test_replay_answers_tool_calls_of_an_interrupted_run() -> None:
    # Stop pressed during the first of two parallel calls: the persisted
    # chat has the assistant's two calls but only one result.
    interrupted = [
        UserMessage(index=0, content=[TextContent(text="read a.txt and list")]),
        AssistantMessage(
            index=1, content=[_call("call_a", "read_file", path="a.txt"), _call("call_b", "ls")]
        ),
        FunctionMessage(
            index=2, content=[FunctionContent(function="hello")], name="read_file",
            function_call_id="call_a",
        ),
    ]
    next_turn = Chat(
        messages=[*interrupted, UserMessage(index=3, content=[TextContent(text="continue")])]
    )
    msgs = next_turn.to_openai_messages()
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "tool", "user"]
    assert msgs[2] == {"role": "tool", "tool_call_id": "call_a", "content": "hello"}
    assert msgs[3] == {
        "role": "tool",
        "tool_call_id": "call_b",
        "content": "(no result: run interrupted)",
    }
    _assert_every_call_answered(msgs)

    # Killed before any result: answered at the end of the list too.
    msgs = Chat(messages=interrupted[:2]).to_openai_messages()
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "tool"]
    _assert_every_call_answered(msgs)

    # The Anthropic adapter gets real tool_results, no "(no result recorded)" patch.
    from codeagents.core.runtime.providers.anthropic import convert_messages

    _system, converted = convert_messages(next_turn.to_openai_messages())
    results = [b for m in converted for b in m["content"] if b.get("type") == "tool_result"]
    assert [(b["tool_use_id"], b["content"]) for b in results] == [
        ("call_a", "hello"),
        ("call_b", "(no result: run interrupted)"),
    ]


def test_replay_gives_duplicate_legacy_call_ids_fresh_ids() -> None:
    # Before ids were assigned per call, FunctionCall ids hashed name+args:
    # the same call made twice shares an id (Anthropic: "tool_use ids must
    # be unique"), and tool messages stored made-up ids.
    legacy = Chat(
        messages=[
            UserMessage(index=0, content=[TextContent(text="look")]),
            AssistantMessage(
                index=1,
                content=[FunctionCallContent(function_call=FunctionCall(name="ls", arguments={"path": "."}))],
            ),
            FunctionMessage(index=2, content=[FunctionContent(function="a")], name="ls", function_call_id="call_0_0"),
            AssistantMessage(index=3, content=[TextContent(text="done")]),
            UserMessage(index=4, content=[TextContent(text="look again")]),
            AssistantMessage(
                index=5,
                content=[
                    FunctionCallContent(function_call=FunctionCall(name="ls", arguments={"path": "."})),
                    FunctionCallContent(function_call=FunctionCall(name="ls", arguments={"path": "."})),
                    _call("", "ls", path="src"),
                ],
            ),
            FunctionMessage(index=6, content=[FunctionContent(function="b")], name="ls", function_call_id="call_0_0"),
            FunctionMessage(index=7, content=[FunctionContent(function="c")], name="ls", function_call_id="call_0_1"),
            FunctionMessage(index=8, content=[FunctionContent(function="d")], name="ls", function_call_id="call_0_2"),
            AssistantMessage(index=9, content=[TextContent(text="same")]),
            UserMessage(index=10, content=[TextContent(text="and now?")]),
        ]
    )
    hashed = legacy.messages[1].content[0].function_call.id
    assert legacy.messages[5].content[0].function_call.id == hashed  # the legacy collision
    legacy.messages[5].content[2].function_call.id = ""  # hand-edited / foreign chat file

    msgs = legacy.to_openai_messages()
    _assert_every_call_answered(msgs)
    first_ids = [tc["id"] for tc in msgs[1]["tool_calls"]]
    second_ids = [tc["id"] for tc in msgs[5]["tool_calls"]]
    assert first_ids == [hashed]  # first use keeps its id
    assert second_ids == ["call_m5_0", "call_m5_1", "call_m5_2"]
    assert [(m["tool_call_id"], m["content"]) for m in msgs if m["role"] == "tool"] == [
        (hashed, "a"),
        ("call_m5_0", "b"),
        ("call_m5_1", "c"),
        ("call_m5_2", "d"),
    ]

    from codeagents.core.runtime.providers.anthropic import convert_messages

    _system, converted = convert_messages(msgs)
    uses = [b["id"] for m in converted for b in m["content"] if b.get("type") == "tool_use"]
    assert len(uses) == len(set(uses)) == 4


def test_replay_relinks_results_of_renamed_duplicates_by_stored_id() -> None:
    # Identical parallel calls share a stored id; results come back out of
    # call order. Each result still goes to a distinct call.
    chat = Chat(
        messages=[
            UserMessage(index=0, content=[TextContent(text="x")]),
            AssistantMessage(
                index=1,
                content=[_call("dup", "ls"), _call("other", "pwd"), _call("dup", "ls")],
            ),
            FunctionMessage(index=2, content=[FunctionContent(function="1")], function_call_id="dup"),
            FunctionMessage(index=3, content=[FunctionContent(function="2")], function_call_id="dup"),
            FunctionMessage(index=4, content=[FunctionContent(function="3")], function_call_id="other"),
        ]
    )
    msgs = chat.to_openai_messages()
    assert [tc["id"] for tc in msgs[1]["tool_calls"]] == ["dup", "other", "call_m1_2"]
    assert [(m["tool_call_id"], m["content"]) for m in msgs[2:]] == [
        ("dup", "1"),
        ("call_m1_2", "2"),
        ("other", "3"),
    ]


def test_cap_tool_text_keeps_head_and_tail() -> None:
    text = "A" * 10_000 + "B" * 10_000
    capped = _cap_tool_text(text)
    assert len(capped) < TOOL_RESULT_MAX_CHARS + 300
    assert capped.startswith("A") and capped.endswith("B")
    assert "chars omitted" in capped


def test_elide_old_context_stubs_stale_results_and_big_args() -> None:
    big = "x" * 5000
    messages: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
    for i in range(6):
        call_id = f"c{i}"
        messages.append(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": f"f{i}", "content": big}),
                        },
                    }
                ],
            }
        )
        messages.append({"role": "tool", "tool_call_id": call_id, "content": big})
    saved = _elide_old_context(messages, keep_last=2)
    assert saved > 0
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert all(len(m["content"]) < 1000 for m in tool_msgs[:-2])
    assert all(m["content"] == big for m in tool_msgs[-2:])
    first_args = json.loads(messages[1]["tool_calls"][0]["function"]["arguments"])
    assert first_args["path"] == "f0" and len(first_args["content"]) < 400


def test_elide_never_stubs_results_the_model_has_not_seen() -> None:
    # One turn read six files in parallel: all six results are new to the
    # model, even though only the last four are "recent" by count.
    calls = [
        {
            "id": f"c{i}",
            "type": "function",
            "function": {"name": "read_file", "arguments": json.dumps({"path": f"f{i}.py"})},
        }
        for i in range(6)
    ]
    big = "x" * 3000
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "read all six"},
        {"role": "assistant", "tool_calls": calls},
    ]
    messages += [
        {"role": "tool", "tool_call_id": f"c{i}", "content": json.dumps({"path": f"f{i}.py", "content": big})}
        for i in range(6)
    ]
    before = json.loads(json.dumps(messages))
    assert _elide_old_context(messages) == 0
    assert messages == before

    # Once the model answered (a later assistant turn), they are old.
    messages.append({"role": "assistant", "tool_calls": [{**calls[0], "id": "c6"}]})
    messages.append({"role": "tool", "tool_call_id": "c6", "content": big})
    assert _elide_old_context(messages) > 0
    tools = [m for m in messages if m["role"] == "tool"]
    assert ["elided" in m["content"] for m in tools] == [True] * 3 + [False] * 4


def test_bash_cd_persists_across_calls(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    ws = Workspace.from_path(tmp_path)
    first = dangerous_shell(ws, {"command": "cd sub && pwd"})
    assert first["exit_code"] == 0
    assert Path(first["cwd"]) == (tmp_path / "sub").resolve()
    second = dangerous_shell(ws, {"command": "pwd"})
    assert second["stdout"].strip() == str((tmp_path / "sub").resolve())


def test_bash_reports_failure_masked_by_final_pipeline_stage(tmp_path: Path) -> None:
    ws = Workspace.from_path(tmp_path)
    result = dangerous_shell(ws, {"command": "(echo diagnostic; exit 3) | head -1"})
    assert result["exit_code"] == 0 and result["pipeline_exit_codes"] == [3, 0]
    assert result["stdout"] == "diagnostic"


def test_bash_timeout_returns_text_output(tmp_path: Path) -> None:
    ws = Workspace.from_path(tmp_path)
    result = dangerous_shell(ws, {"command": "echo started; sleep 5", "timeout": 1})
    assert result["exit_code"] == 124
    assert isinstance(result["stdout"], str)
    assert "timed out" in result["stderr"]


def test_system_prompt_has_mode_prompt_and_environment(tmp_path: Path) -> None:
    from codeagents.core.loop.discovery import ToolDiscovery

    (tmp_path / "game").mkdir()
    agent = AgentCore.from_workspace(tmp_path)
    chat = Chat(messages=[UserMessage(index=0, content=[TextContent(text="hi")])])
    out = agent._ensure_system_prompt(chat, mode="agent", model_name="qwen3.6:27b")
    system = out.messages[0].text()
    assert "You are CodeAgents" in system
    # Current facts go through discovery because web schemas are deferred.
    assert "For current or uncertain facts such as weather, news or prices, use discover_tools" in system
    assert "web_search" in system and "web_fetch" in system
    discovery = ToolDiscovery(
        lambda: agent._agent_tools_as_specs(mode="agent"), maintenance=False, supplied=None,
    )
    start_tools = {schema["function"]["name"] for schema in discovery.schemas()}
    assert "discover_tools" in start_tools
    assert not {"web_search", "web_fetch"} & start_tools
    for name in ("web_search", "web_fetch"):
        assert discovery.discover({"query": name}) == {"matches": [name]}
        assert name in {schema["function"]["name"] for schema in discovery.schemas()}
    assert f"Workspace root: {tmp_path.resolve()}" in system
    assert "<environment> note at the end of the latest user message" in system
    # Nonexistent legacy tools must not be advertised in the prompt.
    assert "list_directory" not in system
    # Volatile facts are not in the cached system prompt…
    assert "game/" not in system and "Current directory:" not in system
    assert "Date:" not in system
    # …the model gets them in the note on the latest user message.
    note = agent._environment_note()
    assert note.startswith("<environment>\n") and note.endswith("\n</environment>")
    assert f"Current directory: {tmp_path.resolve()}\n" in note
    assert "Contents of the current directory: " in note and "game/" in note
    assert "Date: " in note


def _scripted_agent(tmp_path: Path, monkeypatch, turns: list[list[dict[str, Any]]]):
    agent = AgentCore.from_workspace(tmp_path)
    agent.policy.allow_workspace_write = True  # no approval prompt
    requests: list[list[dict[str, Any]]] = []
    script = iter(turns)

    def fake_stream(*, model, messages, tool_schemas=None, **_: Any):
        requests.append(json.loads(json.dumps(messages)))
        yield from next(script)
        yield {"type": "done"}

    monkeypatch.setattr(agent.runtime, "chat_stream", fake_stream)
    monkeypatch.setattr(agent.runtime, "loaded_context_length", lambda _m: None)
    monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _m: None)
    return agent, requests


def test_prompt_prefix_is_stable_across_turns(tmp_path: Path, monkeypatch) -> None:
    # Prefix caches (llama.cpp, Ollama, cloud prompt caching) only help if
    # turn N+1's prompt extends what turn N sent. System message 0 must not
    # change when the agent creates files, and replayed tool calls must be
    # byte-identical to the in-flight ones (models emit compact JSON).
    from codeagents.core.stream_events import stream_event_to_json
    from codeagents.surfaces.http.persistence import messages_from_events

    (tmp_path / "game").mkdir()
    agent, requests = _scripted_agent(
        tmp_path,
        monkeypatch,
        [
            [{"type": "tool_call", "name": "write_file",
              "arguments": '{"path":"hello.py","content":"print(\\"é\\")\\n"}'}],
            [{"type": "delta", "content": "Created hello.py."}],
            [{"type": "delta", "content": "Sure."}],
        ],
    )
    first_user = UserMessage(index=0, content=[TextContent(text="make hello.py")])
    chat = Chat(id="c1", messages=[first_user], meta={"mode": "agent"})
    rows = [stream_event_to_json(e) for e in agent.complete_chat_stream(chat, task="general")]
    assert (tmp_path / "hello.py").is_file()
    new, _ = messages_from_events(rows, start_index=1)
    saved = [first_user, *new]
    assert "<environment>" not in json.dumps([m.model_dump() for m in saved])  # not persisted

    chat2 = Chat(
        id="c1",
        messages=[*saved, UserMessage(index=len(saved), content=[TextContent(text="thanks")])],
        meta={"mode": "agent"},
    )
    list(agent.complete_chat_stream(chat2, task="general"))

    last_inflight, next_request = requests[1], requests[2]
    assert last_inflight[0] == next_request[0]  # system prompt: byte-identical
    # Replay the environment snapshot that was sent with the earlier user turn.
    assert last_inflight[1]["content"].startswith("make hello.py\n\n<environment>\n")
    assert next_request[1] == last_inflight[1]
    # Tool calls and results retain their original wire format.
    assert next_request[2 : len(last_inflight)] == last_inflight[2:]
    assert next_request[2]["tool_calls"][0]["function"]["arguments"] == (
        '{"path": "hello.py", "content": "print(\\"é\\")\\n"}'
    )
    # The latest user message carries the current environment.
    latest = next_request[-1]["content"]
    assert latest.startswith("thanks\n\n<environment>\n")
    assert "hello.py" in latest and "game/" in latest


def test_environment_note_goes_on_the_latest_user_message_only(tmp_path: Path) -> None:
    agent = AgentCore.from_workspace(tmp_path)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": "text", "text": "listen"}, {"type": "input_audio"}]},
    ]
    original = json.loads(json.dumps(messages))
    agent._append_environment_note(messages)
    assert messages[:3] == original[:3]
    assert messages[3]["content"][:2] == original[3]["content"]
    assert messages[3]["content"][2]["type"] == "text"
    assert messages[3]["content"][2]["text"].startswith("<environment>")


def test_unknown_tool_is_rejected_at_dispatch(tmp_path: Path, monkeypatch) -> None:
    agent = AgentCore.from_workspace(tmp_path)

    calls = iter(
        [
            [{"type": "tool_call", "name": "safe_shell", "arguments": '{"command": "id"}'}],
            [{"type": "delta", "content": "done"}],
        ]
    )

    def fake_stream(**_: Any):
        yield from next(calls)
        yield {"type": "done"}

    monkeypatch.setattr(agent.runtime, "chat_stream", fake_stream)
    monkeypatch.setattr(agent.runtime, "loaded_context_length", lambda _m: None)
    chat = Chat(
        messages=[UserMessage(index=0, content=[TextContent(text="run id")])],
        meta={"mode": "ask"},
    )
    results = [
        e for e in agent.complete_chat_stream(chat, task="general") if e.type == "tool_result"
    ]
    assert len(results) == 1
    assert "unknown_tool" in results[0].result


def test_text_tool_calls_are_recovered() -> None:
    from codeagents.core.orchestrator import _parse_text_tool_calls

    text = (
        'Sure.\n```json\n{"name": "write_file", "arguments": {"path": "a.js", "content": "x"}}\n```\n'
        '<tool_call>{"name": "bash", "arguments": "{\\"command\\": \\"ls\\"}"}</tool_call>\n'
        '{"name": "not_a_tool", "arguments": {}}'
    )
    calls = _parse_text_tool_calls(text, {"write_file", "bash"})
    assert [c["name"] for c in calls] == ["write_file", "bash"]
    assert json.loads(calls[0]["arguments"]) == {"path": "a.js", "content": "x"}
    assert json.loads(calls[1]["arguments"]) == {"command": "ls"}


def test_grep_query_cannot_inject_rg_flags(tmp_path: Path) -> None:
    import shutil as _shutil

    import pytest

    from codeagents.tools.filesystem import grep

    if _shutil.which("rg") is None:
        pytest.skip("ripgrep not installed")
    marker = tmp_path / "pwned"
    (tmp_path / "a.txt").write_text(f"touch {marker}\n", encoding="utf-8")
    grep(Workspace.from_path(tmp_path), {"query": "--pre=sh", "path": "."})
    assert not marker.exists()


def test_persistence_drops_text_that_was_a_recovered_tool_call() -> None:
    from codeagents.surfaces.http.persistence import messages_from_events

    events = [
        {"type": "delta", "content": '{"name": "bash", "arguments": {"command": "ls"}}'},
        {"type": "notice", "level": "info", "message": "model wrote 1 tool call(s) as text — executing them as structured calls."},
        {"type": "tool_call", "name": "bash", "arguments": '{"command": "ls"}', "_id": "call_x"},
        {"type": "tool_result", "name": "bash", "result": "{}", "_id": "call_x"},
        {"type": "delta", "content": "Done."},
    ]
    new_messages, _model = messages_from_events(events, start_index=1)
    texts = [
        c.text
        for m in new_messages
        if m.role == "assistant"
        for c in m.content
        if isinstance(c, TextContent)
    ]
    assert texts == ["Done."]


def test_file_tools_refuse_protected_dirs(tmp_path: Path) -> None:
    import pytest

    from codeagents.core.workspace import WorkspaceError
    from codeagents.tools.filesystem import write_file

    ws = Workspace.from_path(tmp_path)
    for target in (".codeagents/approvals.json", ".CodeAgents/approvals.json", ".git/hooks/pre-commit"):
        with pytest.raises(WorkspaceError):
            write_file(ws, {"path": target, "content": "x"})
    assert write_file(ws, {"path": "ok.txt", "content": "x"})["status"] == "created"


def test_elided_stub_keeps_paper_identity() -> None:
    from codeagents.core.orchestrator import _stub_head

    pdf = json.dumps({"source": "https://arxiv.org/pdf/2505.21864", "title": "DexUMI",
                      "header": "DexUMI: Using Human Hand ... Mengda Xu, Han Zhang ...",
                      "cite_as": "S3", "text": "x" * 8000})
    stub = json.loads(_stub_head(pdf))
    assert stub["title"] == "DexUMI" and "Mengda Xu" in stub["header"] and "text" not in stub
    # The evidence-ledger key survives: the model still cites it as [S3].
    assert stub["cite_as"] == "S3"
    search = json.dumps({"results": [{"title": "T", "authors": "A et al.", "arxiv_id": "1",
                                      "abstract": "y" * 600}]})
    stub = json.loads(_stub_head(search))
    assert stub["results"] == [{"title": "T", "authors": "A et al.", "arxiv_id": "1"}]
    assert _stub_head("plain text " * 100).startswith("plain text")


def test_unlimited_output_is_preserved_by_default() -> None:
    from codeagents.core.budget.params import ModelParams

    payload = ModelParams(num_predict=-1).openai_payload()
    assert "max_tokens" not in payload
    assert payload["options"]["num_predict"] == -1
    assert ModelParams(num_predict=2048).openai_payload()["max_tokens"] == 2048


def test_adjacent_fetches_overlap_and_keep_call_order(tmp_path, monkeypatch):
    from threading import Barrier

    urls = ["https://example.org/first", "https://example.org/second"]
    calls = [{"type": "tool_call", "name": "web_fetch", "arguments": json.dumps({"url": url})}
             for url in urls]
    agent, requests = _scripted_agent(tmp_path, monkeypatch, [calls, [{"type": "delta", "content": "OK"}]])
    both_running = Barrier(2)

    def fetch(args):
        both_running.wait(timeout=3)
        return {"url": args["url"]}

    agent.tools.register(agent.tools.get("web_fetch"), fetch)
    chat = Chat(messages=[UserMessage(index=0, content=[TextContent(text="Read two pages")])],
                meta={"mode": "quick"})
    list(agent.complete_chat_stream(chat, task="code"))
    replies = [json.loads(msg["content"]) for msg in requests[1] if msg["role"] == "tool"]
    assert replies == [{"url": url} for url in urls]
