import json
import threading

import pytest
from sessions_fakes import wait_for
from test_sessions_http import Harness

from codeagents.core.orchestrator import AgentCore


@pytest.mark.parametrize("focused", [False, True])
def test_bonsai_interrupt_extends_the_prior_prompt(tmp_path, monkeypatch, focused):
    requests = []
    recalls = []
    thinking = threading.Event()
    partial = "Checking the prior step. " * 96
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))

    def factory(root):
        agent = AgentCore.from_workspace(root)
        monkeypatch.setattr(agent.router, "_installed_names", lambda *_: None)
        monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _: None)
        monkeypatch.setattr(agent, "_inject_auto_recall", lambda _: recalls.append("queried"))
        if focused:
            monkeypatch.setattr(agent, "_start_schema_pressure", lambda *_a, **_k: True)

        def stream(*, model, messages, tool_schemas, max_tokens=None):
            provider = agent.runtime.provider_for(model)
            payload, _ = provider._build_payload(
                model=model, messages=messages, tool_schemas=tool_schemas,
                temperature=None, reasoning_effort=model.reasoning_effort,
                max_tokens=max_tokens, stream=True,
            )
            requests.append(payload)
            if len(requests) == 1:
                yield {"type": "thinking", "content": "Find a tool."}
                yield {"type": "tool_call", "name": "discover_tools",
                       "arguments": json.dumps({"query": "pwd"})}
            elif len(requests) == 2:
                yield {"type": "thinking", "content": partial}
                thinking.set()
                wait_for(agent.should_stop)
            else:
                yield {"type": "delta", "content": "OK"}
            yield {"type": "done"}

        monkeypatch.setattr(agent.runtime, "chat_stream", stream)
        return agent

    api = Harness(tmp_path, factory)
    try:
        chat = api.store.create(title="synthetic")
        endpoint = f"/chats/{chat.id}/messages"
        assert api.request("POST", endpoint, {"text": "Inspect.", "model": "bonsai25_mtp"})[0] == 202
        assert thinking.wait(5)
        (api.ws / "new-file").touch()
        assert api.request("POST", endpoint, {"text": "Continue.", "when_busy": "interrupt"})[0] == 202
        assert api.runs.wait_idle(chat.id)
        assert len(requests) == 3
        assert recalls == ["queried"]
        first, interrupted, resumed = requests
        assert "pwd" not in [tool["function"]["name"] for tool in first["tools"]]
        assert "pwd" in [tool["function"]["name"] for tool in interrupted["tools"]]
        assert resumed["tools"] == interrupted["tools"]
        if focused:
            assert [t["function"]["name"] for t in first["tools"]] == [
                "read_file", "discover_tools", "edit_file", "write_file", "bash",
            ]
            assert interrupted["tools"][:len(first["tools"])] == first["tools"]
        prior = interrupted["messages"]
        assert prior[2]["reasoning_content"] == "Find a tool."
        expected_prefix = [dict(message) for message in prior]
        expected_prefix[2].pop("reasoning_content")
        assert resumed["messages"][:len(prior)] == expected_prefix
        assert resumed["messages"][-2] == {
            "role": "assistant", "content": "", "reasoning_content": partial,
        }
        assert "new-file" not in prior[1]["content"]
        assert "new-file" in resumed["messages"][-1]["content"]
    finally:
        api.close()


def test_ollama_reuses_earlier_environment_note_on_followup(tmp_path, monkeypatch):
    requests = []
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))

    def factory(root):
        agent = AgentCore.from_workspace(root)
        monkeypatch.setattr(agent.router, "_installed_names", lambda *_: None)
        monkeypatch.setattr(agent, "_inject_auto_recall", lambda _: None)

        def stream(*, messages, **kwargs):
            requests.append(messages)
            yield {"type": "delta", "content": "OK"}

        monkeypatch.setattr(agent.runtime, "chat_stream", stream)
        return agent

    api = Harness(tmp_path, factory)
    try:
        chat = api.store.create(title="Synthetic continuation")
        endpoint = f"/chats/{chat.id}/messages"
        assert api.request("POST", endpoint, {"text": "Inspect.", "model": "general"})[0] == 202
        assert api.runs.wait_idle(chat.id)
        (api.ws / "new-file").touch()
        assert api.request("POST", endpoint, {"text": "Continue.", "model": "general"})[0] == 202
        assert api.runs.wait_idle(chat.id)
        assert len(requests) == 2
        first, resumed = requests
        assert resumed[:len(first)] == first
        assert "new-file" in resumed[-1]["content"]
        assert "new-file" not in resumed[1]["content"]
    finally:
        api.close()


@pytest.mark.parametrize("multipart", [False, True])
def test_followup_keeps_turn_notes_on_large_text_and_attachments(tmp_path, monkeypatch, multipart):
    from codeagents.core.conversation.auto_recall import AutoRecallResult
    from codeagents.core.loop.prepare import prepare_run
    from codeagents.core.schemas import Chat, ImageContent, TextContent, UserMessage

    agent = AgentCore.from_workspace(tmp_path)
    monkeypatch.setattr(agent.router, "_installed_names", lambda *_: None)
    monkeypatch.setattr(agent, "_ensure_system_prompt", lambda chat, **_: chat)
    environment = iter(["first environment", "next environment", "edited environment"])
    monkeypatch.setattr(agent, "_environment_note", lambda: next(environment))
    monkeypatch.setattr("codeagents.core.conversation.auto_recall.maybe_recall",
                        lambda **_: AutoRecallResult("some recall", 1, 1, 11))
    data = "Z" * 100_000
    first = UserMessage(index=0, content=[ImageContent(image="data:image/png;base64," + data)]
                        if multipart else [TextContent(text=data)])
    chat = Chat(id="synthetic", messages=[first])

    def prepare():
        with pytest.raises(StopIteration) as stopped:
            events = prepare_run(agent, chat, task="general")
            while True:
                next(events)
        return stopped.value.value.messages

    try:
        original = prepare()[0]
        assert data not in repr(agent.user_prompt_cache)
        chat.messages.append(UserMessage(index=1, content=[TextContent(text="continue")]))
        resumed = prepare()
        assert resumed[0] == original
        assert "next environment" in resumed[-1]["content"]
        chat.messages[0] = UserMessage(index=0, content=[TextContent(text="edited")])
        assert prepare()[0] == {"role": "user", "content": "edited"}
    finally:
        agent.shutdown()
