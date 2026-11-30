import http.client
import io
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from codeagents.core.budget import context_overrides, params
from codeagents.core.budget.context_overrides import MAX_CONTEXT, context_preferences, set_context_preferences
from codeagents.core.config import load_app_config
from codeagents.core.orchestrator import AgentCore
from codeagents.core.runtime import service
from codeagents.core.runtime.model_usage import RequestModel, RuntimeModelBusy, model_request
from codeagents.core.runtime.providers.registry import build_provider
from codeagents.core.schemas import Chat
from codeagents.core.workspace import Workspace
from codeagents.observability.inference_log import InferenceLogger
from codeagents.observability.request_log import ServiceRequestLogger
from codeagents.observability.runtime_log import RuntimeRequestLogger
from codeagents.platform.filelock import try_lock
from codeagents.stores.chat import ChatStore
from codeagents.stores.projects import ProjectStore
from codeagents.surfaces.http.server import AgentRequestHandler, ReusableThreadingHTTPServer


def test_default_runtime_log_is_isolated_in_pytest_and_children(tmp_path):
    expected = Path(os.environ["CODEAGENTS_RUNTIME_LOG_PATH"])
    assert expected.parent.name.startswith("codeagents-pytest-runtime-")
    assert RuntimeRequestLogger().path == expected
    assert RuntimeRequestLogger(tmp_path / "explicit.jsonl").path == tmp_path / "explicit.jsonl"
    child = subprocess.check_output([
        sys.executable, "-c",
        "from codeagents.observability.runtime_log import RuntimeRequestLogger; print(RuntimeRequestLogger().path)",
    ], text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert Path(child.strip()) == expected


@pytest.mark.parametrize(("model_format", "nominal", "provider_cap", "engine_cap", "absolute", "source"), [
    ("gguf", 32768, 0, 32768, 32768, "ollama_engine"),
    ("gguf", 32768, 16384, 32768, 16384, "provider"),
    ("safetensors", 32768, 0, None, 32768, "model_metadata"),
    (None, None, 0, None, MAX_CONTEXT, "codeagents"),
])
def test_runtime_routes_keep_requested_and_observed_windows_separate(
    tmp_path, monkeypatch, model_format, nominal, provider_cap, engine_cap, absolute, source,
):
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    monkeypatch.setattr(params, "PARAMS_DIR", tmp_path / "params")
    config_file = tmp_path / "models.toml"
    config_file.write_text(f'''
[runtime]
base_url = "http://localhost:11434/v1"
kind = "ollama"
default_model = "code"
[runtime.quirks]
max_num_ctx = {provider_cap}
[providers.compat]
kind = "openai_compat"
base_url = "http://localhost:11434/v1"
[providers.compat.quirks]
server = "ollama"
[models.code]
name = "demo-10b-a2b"
[models.reasoning]
name = "demo-10b-a2b"
[models.compat]
name = "demo-10b-a2b"
provider = "compat"
''')
    config = load_app_config(config_file)
    monkeypatch.setattr(service, "load_app_config", lambda: config)
    backend = service.LocalModelService()
    backend.logger = InferenceLogger(tmp_path / "inference.jsonl")

    class Ollama:
        loaded = True
        unloads = 0
        sent_window = None

        def open(self, request, *, timeout):
            path = urlsplit(request.full_url).path
            if path == "/api/ps":
                payload = {"models": [
                    {"name": "demo-10b-a2b:latest", "size": 100_000, "context_length": 2048},
                    {"model": "DEMO-10B-A2B", "context_length": 65536},
                    {},
                ] if self.loaded else []}
            elif path == "/api/tags":
                payload = {"models": [{"name": "demo-10b-a2b:latest", "size": 50_000}]}
            elif path == "/api/show":
                payload = {"details": {"format": model_format}, "model_info": {
                    "general.architecture": "demo", "general.parameter_count": 10_000_000_000,
                    "demo.context_length": nominal, "demo.block_count": 1,
                    "demo.attention.head_count_kv": 1, "demo.attention.key_length": 8,
                }}
            elif path == "/api/chat":
                self.sent_window = json.loads(request.data)["options"]["num_ctx"]
                return io.BytesIO(b'{"message":{"content":"ok"},"done":true,"done_reason":"stop"}\n')
            else:
                assert path == "/api/generate"
                assert json.loads(request.data) == {"model": "demo-10b-a2b:latest", "keep_alive": 0}
                self.unloads += 1
                self.loaded = False
                payload = {"done": True, "done_reason": "unload"}
            return io.BytesIO(json.dumps(payload).encode())

    upstream = Ollama()
    backend.telemetry.providers.get("default").opener = upstream
    backend.telemetry.providers.get("compat").opener = upstream
    inference_provider = backend.runtime.providers.get("default")
    inference_provider.opener = upstream
    inference_provider.logger = RuntimeRequestLogger(tmp_path / "runtime.jsonl")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)

    class Handler(AgentRequestHandler):
        model_service = backend
        api_token = "test-token"
        chat_store = ChatStore(tmp_path / "chats")
        project_store = ProjectStore(tmp_path / "projects.json")
        request_logger = ServiceRequestLogger(tmp_path / "requests.jsonl")

    with ReusableThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()

        def request(path, data=None, *, authenticate=True):
            conn = http.client.HTTPConnection(*server.server_address, timeout=3)
            headers = {"Content-Type": "application/json"}
            if authenticate:
                headers["Authorization"] = "Bearer test-token"
            try:
                conn.request("GET" if data is None else "POST", path,
                             json.dumps(data) if data is not None else None, headers)
                response = conn.getresponse()
                return response.status, json.load(response)
            finally:
                conn.close()

        try:
            assert request("/runtime/models", authenticate=False)[0] == 401
            status, inventory = request("/runtime/models?model=code")
            assert status == 200 and len(inventory["models"]) == 1
            row = inventory["selected"]
            assert inventory["models"][0]["architecture"] == row["architecture"]
            assert row["architecture"]["arch"] == "demo"
            assert row["architecture"]["source"] == "ollama_show"
            assert row["architecture"]["attention_head_count_kv"] == 1
            assert row["architecture"]["expert_count"] is None
            assert row["can_unload"] and row["context"]["effective_tokens"] == 2048
            assert row["context"]["max_tokens"] == row["context"]["absolute_max_tokens"] == absolute
            assert row["context"]["absolute_max_source"] == source
            assert row["context"]["nominal_tokens"] == nominal
            assert row["context"]["engine_max_tokens"] == engine_cap
            assert row["context"]["safe_max_tokens"] is None
            assert row["context"]["override_tokens"] is None
            assert row["context"]["default_tokens"] == row["context"]["requested_tokens"]
            assert row["context"]["source"] == ("ollama_ps_mlx" if model_format == "safetensors" else "ollama_ps")
            assert row["memory"]["total"]["kind"] == "exact"
            assert row["memory"]["weights"]["kind"] == "estimate"
            assert row["memory"]["kv_cache"]["kind"] == "estimate"
            assert row["memory"]["input"]["value"] is None
            assert row["parameters"]["active"]["value"] == 2_000_000_000

            status, inventory = request("/runtime/models?model=compat")
            row = inventory["selected"]["context"]
            assert status == 200 and not row["editable"] and row["absolute_max_tokens"] is None
            assert row["nominal_tokens"] == nominal and row["engine_max_tokens"] == engine_cap
            assert request("/runtime/context", {"model": "compat", "context_window": 4096})[0] == 409
            assert request("/runtime/context", {"model": "compat", "safe_max_tokens": 4096})[0] == 409
            assert request("/runtime/context", {"model": "code"})[0] == 400

            context = {"model": "code", "context_window": 4096}
            status, row = request("/runtime/context", context)
            assert status == 200 and row["context"]["requested_tokens"] == 4096
            assert row["context"]["effective_tokens"] == 2048
            assert request("/runtime/context", {**context, "context_window": True})[0] == 400
            config_provider = config.provider("default")
            assert config_provider.quirks["max_num_ctx"] == provider_cap
            provider = build_provider(config_provider)
            assert provider.context_window_hint(config.model("code")) == 4096
            assert provider.context_window_hint(config.model("reasoning")) != 4096
            payload = provider._build_payload(model=config.model("code"), messages=[], temperature=None,
                                              max_tokens=None, reasoning_effort=None, tool_schemas=None)
            assert payload["options"]["num_ctx"] == 4096

            status, row = request("/runtime/context", {**context, "context_window": absolute})
            assert status == 200 and row["context"]["requested_tokens"] == absolute
            assert request("/runtime/context", {**context, "context_window": absolute + 1})[0] == 400
            assert request("/runtime/models?model=code")[1]["selected"]["context"]["requested_tokens"] == absolute
            assert request("/runtime/context", {"model": "code", "safe_max_tokens": absolute + 1})[0] == 400

            safe = {"model": "code", "safe_max_tokens": 3072}
            status, row = request("/runtime/context", safe)
            assert status == 200
            window = row["context"]
            assert window["requested_tokens"] == window["override_tokens"] == absolute
            assert window["next_request_tokens"] == window["safe_max_tokens"] == window["max_tokens"] == 3072
            assert window["effective_tokens"] == 2048 and window["absolute_max_tokens"] == absolute
            prefs_path = tmp_path / "context_windows.json"
            assert json.loads(prefs_path.read_text()) == {
                "code": {"context_window": absolute, "safe_max_tokens": 3072},
            }
            assert request("/runtime/models?model=reasoning")[1]["selected"]["context"]["safe_max_tokens"] is None
            payload = provider._build_payload(model=config.model("code"), messages=[], temperature=None,
                                              max_tokens=None, reasoning_effort=None, tool_schemas=None)
            assert payload["options"]["num_ctx"] == provider.context_window_hint(config.model("code")) == 3072
            status, reply = request("/inference/chat", {
                "model": "code", "chat": Chat.from_prompt("test").model_dump(mode="json"),
            })
            assert status == 200 and reply["assistant"]["content"][0]["text"] == "ok"
            assert upstream.sent_window == 3072

            unchanged = prefs_path.read_bytes()
            for invalid in (
                {**safe, "safe_max_tokens": False}, {**safe, "safe_max_tokens": 2.5},
                {**safe, "safe_max_tokens": 255}, {**safe, "safe_max_tokens": "3072"},
                context, {**safe, "context_window": 4096}, {**safe, "context_window": True},
            ):
                assert request("/runtime/context", invalid)[0] == 400
                assert prefs_path.read_bytes() == unchanged

            alias = replace(config_provider, base_url="http://127.0.0.1:11434")
            unload = {"provider": "default", "model": "demo-10b-a2b:latest"}
            with model_request(RequestModel(alias, "ollama", "demo-10b-a2b"), reserve_run=True):
                assert request("/runtime/unload", unload)[0] == 409
                assert request("/models/unload", {"model": "demo-10b-a2b"})[0] == 409
                assert request("/runtime/context", context)[0] == 409
                assert request("/runtime/context", {**safe, "safe_max_tokens": None})[0] == 409
                assert request("/runtime/context", {**safe, "context_window": 2048})[0] == 409
                with model_request(RequestModel(config_provider, "ollama", "demo-10b-a2b:latest")):
                    status, inventory = request("/runtime/models?model=code")
                    assert status == 200 and len(inventory["models"]) == 1
                    assert inventory["models"][0]["active_requests"] == 2
                    assert inventory["selected"]["active_requests"] == 2
                    assert inventory["selected"]["context"]["busy"]
                assert prefs_path.read_bytes() == unchanged
                assert upstream.unloads == 0

            if model_format is None:
                with try_lock(prefs_path.with_suffix(".lock")):
                    status, response = request("/runtime/context", {**safe, "context_window": 2048})
                    assert status == 409 and response["error"] == "context_config_busy"
                assert prefs_path.read_bytes() == unchanged

            status, row = request("/runtime/context", {**safe, "safe_max_tokens": None})
            assert status == 200 and row["context"]["requested_tokens"] == absolute
            assert row["context"]["next_request_tokens"] == absolute
            assert row["context"]["safe_max_tokens"] is None
            status, row = request("/runtime/context", {**safe, "context_window": 2048})
            assert status == 200 and row["context"]["next_request_tokens"] == 2048
            assert request("/runtime/unload", unload) == (200, {"unloaded": unload["model"]})
            assert request("/runtime/unload", unload)[0] == 200 and upstream.unloads == 1
            assert request("/runtime/models?model=code")[1]["models"] == []
            status, row = request("/runtime/context", {**context, "context_window": None})
            window = row["context"]
            assert status == 200 and window["requested_tokens"] == window["default_tokens"]
            assert window["safe_max_tokens"] == 3072 and window["next_request_tokens"] == 3072
            assert window["override_tokens"] is None and window["effective_tokens"] is None
            status, row = request("/runtime/context", {**safe, "safe_max_tokens": None})
            assert status == 200 and row["context"]["safe_max_tokens"] is None
            assert json.loads(prefs_path.read_text()) == {}
        finally:
            server.shutdown()
            thread.join()
            backend.close()


def test_context_preferences_concurrent_updates_and_atomic_replace(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    path = tmp_path / "context_windows.json"
    path.write_text('{"one": 8192, "two": 4096}')
    assert context_preferences("one").context_window == 8192
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(set_context_preferences, "one", {"safe_max_tokens": 2048})
        second = pool.submit(set_context_preferences, "two", {"context_window": None, "safe_max_tokens": 1024})
        first.result()
        second.result()
    assert context_preferences("one").request(4096) == 2048
    assert context_preferences("two").request(4096) == 1024
    assert context_preferences("two").context_window is None
    before = path.read_bytes()

    def fail_replace(*_):
        raise OSError("simulated replace failure")

    with monkeypatch.context() as patch:
        patch.setattr(context_overrides.os, "replace", fail_replace)
        with pytest.raises(OSError, match="simulated replace failure"):
            set_context_preferences("one", {"context_window": 512, "safe_max_tokens": 1024})
    assert path.read_bytes() == before
    assert set(tmp_path.iterdir()) == {path, path.with_suffix(".lock")}
    set_context_preferences("one", {"safe_max_tokens": None})
    assert context_preferences("one").request(4096) == 8192
    assert json.loads(path.read_text())["one"] == 8192


def test_llama_context_ceiling_applies_at_start_and_blocks_edit_during_launch(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    config_file = tmp_path / "models.toml"
    config_file.write_text('''
[runtime]
default_model = "code"
[providers.local]
base_url = "http://localhost:18080/v1"
quirks = {server = "llama.cpp"}
[models.code]
name = "demo"
context_tokens = 8192
provider = "local"
''')
    config = load_app_config(config_file)
    monkeypatch.setattr(service, "load_app_config", lambda: config)
    backend = service.LocalModelService()
    monkeypatch.setattr(service, "local_gguf", lambda *_: tmp_path / "weights.gguf")
    monkeypatch.setattr(backend.telemetry, "_poll_all", lambda _: {})

    def start(_provider, profile, _weights, *, model_key):
        with pytest.raises(RuntimeModelBusy):
            backend.telemetry.set_context(model_key, {"safe_max_tokens": None})
        return {"window": profile.context_tokens}

    monkeypatch.setattr(backend.llama_server, "start", start)
    assert backend.start("code") == {"window": 8192}
    window = backend.telemetry.set_context("code", {"context_window": 6144, "safe_max_tokens": 6144})
    assert window["context"]["next_request_tokens"] == 6144
    window = backend.telemetry.set_context("code", {"safe_max_tokens": 2048})["context"]
    assert window["effective_tokens"] is None
    assert window["next_request_tokens"] == 2048
    assert backend.start("code") == {"window": 2048}
    with model_request(RequestModel(config.provider("local"), "llama.cpp", "other"), reserve_run=True):
        assert backend.telemetry.inventory("code")["selected"]["context"]["busy"]
        with pytest.raises(RuntimeModelBusy):
            backend.telemetry.set_context("code", {"safe_max_tokens": None})
    backend.telemetry.set_context("code", {"safe_max_tokens": None})
    assert backend.start("code") == {"window": 6144}


def test_prompt_budget_respects_ceiling_after_engine_reports_a_larger_window(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    monkeypatch.setattr("codeagents.core.orchestrator.configured_output_cap", lambda _: 32000)
    config_file = tmp_path / "models.toml"
    config_file.write_text('''
[runtime]
kind = "ollama"
base_url = "http://localhost:11434/v1"
default_model = "code"
[models.code]
name = "demo"
''')
    config = load_app_config(config_file)
    agent = AgentCore(workspace=Workspace.from_path(tmp_path), config=config)
    model = config.model("code")
    messages = [{"role": "user", "content": "hello"}]
    agent.token_budget.observe_context_window(model.name, 32768)
    set_context_preferences(model.key, {"safe_max_tokens": 2048})
    agent._fit_context(messages, tool_schemas=None, model=model, model_name=model.name)
    assert agent._last_context_window == 2048
    assert 0 < agent._turn_max_tokens < 2048
    assert agent.token_budget.context_window(model.name) == 32768
