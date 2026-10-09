"""Inference Gateway over HTTP (/providers, /models) and inside the agent loop.

No network: provider discovery is monkeypatched and the agent's provider
stream is faked.
"""

from __future__ import annotations

import http.client
import json
import textwrap
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from codeagents.core.config import AppConfig, load_app_config
from codeagents.core.orchestrator import AgentCore
from codeagents.core.runtime.providers.openai_compat import OpenAICompatProvider
from codeagents.core.runtime.service import LocalModelService
from codeagents.core.schemas import Chat, TextContent, UserMessage
from codeagents.core.workspace import Workspace
from codeagents.observability.request_log import ServiceRequestLogger
from codeagents.stores.chat import ChatStore
from codeagents.surfaces.http import server as server_mod
from codeagents.surfaces.http.server import AgentRequestHandler, ReusableThreadingHTTPServer

CONFIG = """
[runtime]
base_url = "http://localhost:11434/v1"
default_model = "general"

[providers.cloud]
base_url = "https://api.example-llm.com/v1"
api_key_env = "TEST_CLOUD_KEY"

[models.general]
name = "gemma4:31b"
context_tokens = 32768

[models.big]
name = "big-model-1"
provider = "cloud"
context_tokens = 1000000
"""


def _config(tmp_path: Path) -> AppConfig:
    path = tmp_path / "models.toml"
    path.write_text(textwrap.dedent(CONFIG), encoding="utf-8")
    return load_app_config(path)


def _start_server(tmp_path: Path) -> ReusableThreadingHTTPServer:
    agent = AgentCore.from_workspace(tmp_path)

    class H(AgentRequestHandler):
        pass

    H.agent = agent
    H.model_service = LocalModelService()
    H.chat_store = ChatStore(agent.workspace.root)
    H.request_logger = ServiceRequestLogger()
    H.allowed_cors_origins = frozenset()
    server = ReusableThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(0.05)
    return server


def _request(server: ReusableThreadingHTTPServer, method: str, path: str) -> tuple[int, str]:
    host, port = server.server_address[:2]
    conn = http.client.HTTPConnection(host, port, timeout=5)
    conn.request(method, path, body=b"{}" if method == "POST" else None)
    response = conn.getresponse()
    raw = response.read().decode("utf-8")
    conn.close()
    return response.status, raw


def test_providers_and_models_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_CLOUD_KEY", "very-secret-key")
    cfg = _config(tmp_path)
    monkeypatch.setattr(server_mod, "load_app_config", lambda: cfg)
    monkeypatch.setattr(OpenAICompatProvider, "list_models", lambda self: [f"{self.config.id}-m"])
    server = _start_server(tmp_path)
    try:
        status, raw = _request(server, "GET", "/providers")
        assert status == 200
        assert "very-secret-key" not in raw
        rows = {r["id"]: r for r in json.loads(raw)["providers"]}
        assert set(rows) == {"default", "cloud"}
        assert rows["cloud"]["has_key"] is True
        assert rows["cloud"]["locality"] == "cloud"
        assert rows["cloud"]["kind"] == "openai_compat"
        assert rows["cloud"]["base_url"] == "https://api.example-llm.com/v1"
        assert "healthy" not in rows["cloud"]

        status, raw = _request(server, "GET", "/providers?health=1")
        rows = {r["id"]: r for r in json.loads(raw)["providers"]}
        assert rows["cloud"]["healthy"] is True and rows["default"]["healthy"] is True

        status, raw = _request(server, "POST", "/providers/cloud/test")
        body = json.loads(raw)
        assert status == 200 and body["ok"] is True and body["models"] == ["cloud-m"]

        status, raw = _request(server, "POST", "/providers/nope/test")
        assert status == 404

        status, raw = _request(server, "GET", "/models")
        models = {m["key"]: m for m in json.loads(raw)["models"]}
        assert models["big"]["provider"] == "cloud" and models["big"]["locality"] == "cloud"
        assert models["general"]["provider"] == "default"
        # Existing fields stay for the GUI.
        assert models["general"]["name"] == "gemma4:31b"
        assert models["general"]["context_tokens"] == 32768
    finally:
        server.shutdown()
        server.server_close()


def test_agent_routes_by_model_and_keeps_reasoning_for_tool_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = AgentCore(workspace=Workspace.from_path(tmp_path), config=_config(tmp_path))
    cloud = agent.runtime.providers.get("cloud")
    default = agent.runtime.providers.get("default")
    turns = iter(
        [
            [
                {"type": "thinking", "content": "need "},
                {"type": "thinking", "content": "a tool"},
                {"type": "tool_call", "name": "safe_shell", "arguments": '{"command": "id"}'},
            ],
            [{"type": "delta", "content": "done"}],
        ]
    )
    seen: list[list[dict[str, Any]]] = []

    def fake_stream(**kwargs: Any):
        seen.append([dict(m) for m in kwargs["messages"]])
        yield from next(turns)
        yield {"type": "done"}

    def must_not_be_called(**_: Any):
        raise AssertionError("default provider used for a cloud model")

    monkeypatch.setattr(cloud, "chat_stream", fake_stream)
    monkeypatch.setattr(default, "chat_stream", must_not_be_called)
    chat = Chat(
        messages=[UserMessage(index=0, content=[TextContent(text="run id")])],
        meta={"mode": "ask"},
    )
    events = list(agent.complete_chat_stream(chat, task="big"))
    assert events[-1].type == "done"
    assert len(seen) == 2
    assistant = next(m for m in seen[1] if m.get("role") == "assistant" and m.get("tool_calls"))
    assert assistant["reasoning_content"] == "need a tool"
    # The configured 1M window is used from the first turn, not the 8k fallback.
    assert agent.token_budget.context_window("big-model-1") == 1000000
