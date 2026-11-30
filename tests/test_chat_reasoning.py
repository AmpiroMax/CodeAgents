from __future__ import annotations

import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from codeagents.core.config import ProviderConfig, load_app_config
from codeagents.core.orchestrator import AgentCore
from codeagents.core.runtime.providers.anthropic import AnthropicProvider
from codeagents.core.runtime.providers.openai_compat import OpenAICompatProvider
from codeagents.core.runtime.providers.registry import RoutedRuntime
from codeagents.core.workspace import Workspace
from codeagents.observability import runtime_log

from test_sessions_http import Harness


def test_reasoning_selection_persists_and_reaches_native_ollama(tmp_path, monkeypatch):
    requests = []
    started = threading.Event()
    release = threading.Event()
    pause_for_tool = threading.Event()
    reports = {
        "levels": {"values": [False, "low", "medium", "xhigh", "Deep"], "default": "medium"},
        "toggle": {"values": [False, True], "default": True},
        "no-thinking": {"values": [False], "default": False},
    }

    class Ollama(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/api/show":
                response = {"thinking": reports[body["model"]]} if body["model"] in reports else {}
            elif self.path == "/api/chat":
                requests.append(body)
                response = {"message": {"role": "assistant", "content": "Fixture response."},
                            "done": True, "done_reason": "stop"}
                if pause_for_tool.is_set():
                    pause_for_tool.clear()
                    started.set()
                    if not release.wait(8):
                        self.send_error(504)
                        return
                    response["message"] = {"role": "assistant", "tool_calls": [
                        {"function": {"name": "read_file", "arguments": {"path": "marker.txt"}}}
                    ]}
            else:
                self.send_error(404)
                return
            data = (json.dumps(response) + "\n").encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Ollama)
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(runtime_log, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    config_file = tmp_path / "models.toml"
    config_file.write_text(f'''
[runtime]
kind = "ollama"
base_url = "http://127.0.0.1:{upstream.server_port}"
default_model = "general"
[runtime.quirks]
activity_probe = false
[models.general]
name = "levels"
context_tokens = 8192
reasoning_effort = "low"
[models.deep]
name = "levels"
context_tokens = 8192
reasoning_effort = "high"
[models.middle]
name = "toggle"
context_tokens = 8192
''')
    cfg = load_app_config(config_file)

    def make_agent(workspace: Path):
        return AgentCore(workspace=Workspace.from_path(workspace), config=cfg)

    api = Harness(tmp_path, make_agent)
    api.handler.model_service = SimpleNamespace(app_config=cfg, runtime=RoutedRuntime(cfg))
    try:
        assert api.request("GET", "/models/reasoning?model=deep") == (200, {
            "key": "deep", "levels": ["none", "low", "medium", "xhigh", "deep"], "default": "xhigh",
        })
        assert api.request("GET", "/models/reasoning?model=middle")[1]["levels"] == ["none", "on"]
        for model in ("auto", "no-thinking", "unknown"):
            assert api.request("GET", f"/models/reasoning?model={model}")[1]["levels"] == []

        project = api.projects.create(api.ws)
        status, chat = api.request("POST", f"/projects/{project.id}/chats", {
            "mode": "ask", "model": "deep", "reasoning_effort": "deep",
        })
        assert status == 200
        path = f"/chats/{chat['id']}"

        def send(model=None):
            body = {"text": "Say hello."}
            if model:
                body["model"] = model
            assert api.request("POST", path + "/messages", body)[0] == 202
            assert api.events(chat["id"])[-1]["status"] == "completed"

        send()
        assert requests[-1]["model"] == "levels" and requests[-1]["think"] == "Deep"
        saved = api.request("GET", path)[1]["chat"]["meta"]
        assert saved["last_model"] == "deep"
        assert saved["reasoning_effort"] == {"deep": "deep"}

        assert api.request("PATCH", path + "/reasoning", {"model": "deep", "reasoning_effort": "high"})[0] == 400
        assert api.request("PATCH", path + "/reasoning", {"model": "middle", "reasoning_effort": "on"})[0] == 200
        send("middle")
        assert requests[-1]["think"] is True
        assert api.request("PATCH", path + "/reasoning", {"model": "middle", "reasoning_effort": "none"})[0] == 200
        send()
        assert requests[-1]["think"] is False
        assert api.request("PATCH", path + "/reasoning", {"model": "deep", "reasoning_effort": None})[0] == 200
        send("deep")
        assert requests[-1]["think"] == "xhigh"
        assert api.request("GET", path)[1]["chat"]["meta"]["reasoning_effort"] == {"middle": "none"}
        assert api.request("PATCH", path + "/reasoning", {"model": "middle", "reasoning_effort": None})[0] == 200
        send()
        assert requests[-1]["think"] == "xhigh"
        assert api.request("GET", path)[1]["chat"]["meta"]["last_model"] == "deep"

        # Change the setting while the engine holds an open stream. The
        # only following inference in this run must be the tool continuation.
        (api.ws / "marker.txt").write_text("tool-marker")
        monkeypatch.setenv("CODEAGENTS_DISABLE_MCP", "1")
        start_index = len(requests)
        pause_for_tool.set()
        assert api.request("POST", path + "/messages", {"text": "Read marker.txt", "mode": "ask"})[0] == 202
        assert started.wait(5)
        assert api.request("PATCH", path + "/reasoning", {"model": "deep", "reasoning_effort": "low"})[0] == 200
        release.set()
        assert api.events(chat["id"])[-1]["status"] == "completed"
        first, continuation = requests[start_index:]
        assert first["think"] == "xhigh" and continuation["think"] == "low"
        assert continuation["messages"][-1]["role"] == "tool"
        assert "tool-marker" in continuation["messages"][-1]["content"]
        assert sum(m["role"] == "user" for m in first["messages"]) == sum(
            m["role"] == "user" for m in continuation["messages"]
        )
    finally:
        release.set()
        api.close()
        upstream.shutdown()
        upstream.server_close()
        thread.join(timeout=2)


def test_managed_llama_reasoning_payloads(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_log, "PROJECT_ROOT", tmp_path)
    config = load_app_config()
    provider = OpenAICompatProvider(config.provider("llamacpp"))
    bonsai = config.models["bonsai25_mtp"]
    qwen = replace(bonsai, name="qwen-test", reasoning_values=(False, True), reasoning_effort="on")
    assert provider.reasoning_options(bonsai).choices() == ("none", "low", "medium", "xhigh")
    assert provider.reasoning_options(qwen).choices() == ("none", "on")

    def payload(model, effort):
        body, _ = provider._build_payload(
            model=model, messages=[], stream=True, temperature=None, max_tokens=4096,
            reasoning_effort=effort, tool_schemas=None,
        )
        return body

    assert payload(bonsai, "xhigh")["reasoning_effort"] == "xhigh"
    off = payload(bonsai, "none")
    assert off["reasoning_effort"] == "none"
    assert off["chat_template_kwargs"]["enable_thinking"] is False
    on = payload(qwen, "on")
    assert "reasoning_effort" not in on
    assert on["chat_template_kwargs"]["enable_thinking"] is True


def test_provider_metadata_and_anthropic_reasoning_payloads(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_log, "PROJECT_ROOT", tmp_path)
    profile = load_app_config().models["general"]
    model = replace(profile, name="adaptive-model")
    provider = AnthropicProvider(ProviderConfig(
        id="claude", kind="anthropic", base_url="https://api.anthropic.com",
        quirks={"reasoning_values": {model.name: [False, "low", "medium", "high", "xhigh", "max"]}},
    ))
    assert provider.reasoning_options(model).choices() == ("none", "low", "medium", "high", "xhigh", "max")
    adaptive = provider.build_payload(model=model, messages=[], reasoning_effort="max")
    assert adaptive["thinking"] == {"type": "adaptive"}
    assert adaptive["output_config"] == {"effort": "max"}
    off = provider.build_payload(model=model, messages=[], reasoning_effort="none")
    assert off["thinking"] == {"type": "disabled"}
    assert "output_config" not in off
    assert provider.reasoning_options(replace(model, name="other")).choices() == ()

    llama = OpenAICompatProvider(ProviderConfig(
        id="llama", base_url="http://localhost:9999/v1", quirks={"server": "llama.cpp"},
    ))
    calls = []

    def props(url, *, timeout):
        calls.append(url)
        return {"model_alias": model.name, "chat_template_caps": {"reasoning_effort_levels": ["medium", "xhigh"]}}

    monkeypatch.setattr(llama, "_get_json", props)
    assert llama.reasoning_options(model).choices() == ("medium", "xhigh")
    assert calls[-1].endswith("/props?model=adaptive-model&autoload=false")
    assert llama.reasoning_options(replace(model, name="another-model")).choices() == ()
