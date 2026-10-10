"""Research LLM sub-calls run on the chat's model, not a hard-coded profile."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from codeagents.core.workspace import Workspace
from codeagents.tools import research as R


class _RecordingRuntime:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.models: list[Any] = []

    def chat_stream(self, *, model, messages):
        self.models.append(model)
        yield {"type": "delta", "content": self.reply}


class _Cfg:
    class runtime:  # noqa: N801 - mimics AppConfig.runtime
        default_model = "configured-default"

    models: dict[str, Any] = {}


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Workspace:
    chats = tmp_path / "chats"
    chats.mkdir()
    monkeypatch.setattr("codeagents.stores.chat.default_chats_dir", lambda: chats)
    w = Workspace.from_path(tmp_path)
    w.chat_id = "chat-1"
    yield w
    R.reset_runtime_factory()


def _runtime(reply: str) -> _RecordingRuntime:
    rt = _RecordingRuntime(reply)
    R.set_runtime_factory(lambda: (rt, _Cfg()))
    return rt


def test_sub_calls_use_the_chat_model(ws: Workspace) -> None:
    chat_model = object()
    ws.chat_model = chat_model
    rt = _runtime(json.dumps({"queries": ["a", "b"]}))
    R.expand_query(ws, {"subgoal": "tactile sensing", "n": 2})
    R.plan_research(ws, {"query": "tactile sensing"})
    assert rt.models == [chat_model, chat_model]


def test_without_a_chat_model_the_configured_default_is_used(ws: Workspace) -> None:
    rt = _runtime(json.dumps({"queries": ["a"]}))
    R.expand_query(ws, {"subgoal": "x", "n": 1})
    (model,) = rt.models
    # No stale hard-coded fallback such as "qwen3:30b".
    assert model.name == "configured-default"


def test_orchestrator_pins_the_chat_model_on_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codeagents.core.orchestrator import AgentCore
    from codeagents.core.schemas import Chat, TextContent, UserMessage

    agent = AgentCore.from_workspace(tmp_path)

    def fake_stream(*, model, messages, tool_schemas=None, **_: Any):
        yield {"type": "delta", "content": "ok"}
        yield {"type": "done"}

    monkeypatch.setattr(agent.runtime, "chat_stream", fake_stream)
    monkeypatch.setattr(agent.runtime, "loaded_context_length", lambda _m: None)
    monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _m: None)
    chat = Chat(
        id="c1",
        messages=[UserMessage(index=0, content=[TextContent(text="hi")])],
        meta={"mode": "research"},
    )
    list(agent.complete_chat_stream(chat, task="my-local-model:27b"))
    assert agent.workspace.chat_model.name == "my-local-model:27b"
