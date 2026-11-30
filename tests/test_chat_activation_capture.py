from __future__ import annotations

import json
import multiprocessing
import threading
from types import SimpleNamespace

import pytest

from codeagents.core.conversation.context_request import RequestContext
from codeagents.core.config import load_app_config
from codeagents.core.loop.model_call import stream_turn
from codeagents.core.loop.state import RunState
from codeagents.core.runtime import instrumentation, llama_server
from codeagents.core.runtime.providers import llama_activations
from codeagents.core.runtime.providers.llama_activations import LlamaActivationProvider
from codeagents.core.runtime.providers.registry import RoutedRuntime

from test_sessions_http import FakeFactory, Harness, say


@pytest.fixture
def config(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    weights.write_bytes(b"GGUF")
    resolve = llama_server.local_gguf
    monkeypatch.setattr(
        llama_server, "local_gguf",
        lambda name, path="": resolve(name, str(weights) if name == "library/sage:latest" else path),
    )
    monkeypatch.setattr(
        "codeagents.surfaces.http.models_api.gguf_model_info",
        lambda _: {"general.architecture": "test", "test.block_count": 4, "test.nextn_predict_layers": 1},
    )
    monkeypatch.setattr(LlamaActivationProvider, "dependency_issue", staticmethod(lambda: None))
    monkeypatch.setattr(llama_activations, "_device_probe", None)
    monkeypatch.setattr(llama_activations, "_retry_device_probe_at", 0)
    monkeypatch.setattr(llama_activations, "_probe_auto_device", lambda: "metal")
    path = tmp_path / "models.toml"
    path.write_text(
        '[runtime]\nkind="ollama"\ndefault_model="general"\n'
        '[models.general]\nname="sage"\n'
        '[models.inkling]\nname="inkling"\nprovider="mlx"\n'
        '[models.profile]\nname="sage-profile"\nprovider="profile"\nrole="profiling"\n'
        '[models.missing]\nname="missing"\nprovider="profile"\nrole="profiling"\n'
        '[providers.mlx]\nkind="openai_compat"\nbase_url="http://127.0.0.1:8081/v1"\n'
        '[providers.profile]\nkind="llama_activations"\n'
        '[providers.profile.quirks]\nlayer=1\n'
        '[providers.profile.quirks.models]\n"sage-profile"="ollama:library/sage:latest"\n'
        f'missing={json.dumps(str(tmp_path / "missing"))}\n'
    )
    return load_app_config(path)


def test_activation_api_preferences_and_explicit_gguf_alternatives(tmp_path, monkeypatch, config):
    api = Harness(tmp_path, FakeFactory(say("fixture")))
    api.handler.model_service = SimpleNamespace(app_config=config)
    try:
        chat = api.store.create(title="Activation settings")
        other = api.store.create(title="Separate chat")
        route = f"/chats/{chat.id}/activation-capture"
        status, state = api.request("GET", route + "?model=general")
        assert status == 200
        assert state["enabled"] is state["supported"] is state["effective"] is False
        assert state["reason_code"] == "runtime_unsupported"
        assert state["applies_to"] == "next_model_request"
        assert state["gguf_profiles"] == [{
            "key": "profile", "name": "sage-profile", "provider_kind": "llama_activations",
            "device": "metal", "source_model": "library/sage:latest", "matches_source_model": True,
        }]
        mlx = api.request("GET", route + "?model=inkling")[1]
        assert mlx["reason_code"] == "runtime_unsupported"
        assert mlx["gguf_profiles"][0]["matches_source_model"] is False
        assert api.request("GET", route + "?model=auto")[1]["reason_code"] == "model_not_selected"
        assert api.request("GET", route + "?model=missing")[1]["reason_code"] == "gguf_unavailable"

        profile = route + "?model=profile"
        state = api.request("GET", profile)[1]
        assert state["supported"] and state["layer_count"] == 3
        assert state["layer"] is None and state["default_layer"] == state["effective_layer"] == 1
        for body in ({}, {"enabled": "true"}, {"layer": False}, {"layer": -1}, {"layer": 3}, {"layer": 1.0}):
            assert api.request("PATCH", profile, body)[0] == 400
        status, state = api.request("PATCH", route + "?model=inkling", {"enabled": True, "layer": 2})
        assert status == 200 and state["enabled"] and not state["effective"]
        assert api.store.load(chat.id).meta.get("last_model") is None
        assert api.request("GET", f"/chats/{other.id}/activation-capture")[1]["enabled"] is False
        state = api.request("GET", profile)[1]
        assert state["effective"] and state["effective_layer"] == state["layer"] == 2
        state = api.request("PATCH", profile, {"layer": None})[1]
        assert state["effective"] and state["layer"] is None and state["effective_layer"] == 1
        state = api.request("PATCH", profile, {"enabled": False})[1]
        assert not state["effective"] and state["supported"]
        assert api.request("PATCH", route + "?model=inkling", {"enabled": True, "layer": 3})[0] == 200
        state = api.request("GET", profile)[1]
        assert state["supported"] and not state["effective"]
        assert state["reason_code"] == "layer_out_of_range" and state["effective_layer"] is None

        config.providers["profile"].quirks["device"] = "cpu"
        assert api.request("GET", profile)[1]["gguf_profiles"][0]["device"] == "cpu"
        config.providers["profile"].quirks["device"] = "metal"
        assert api.request("GET", profile)[1]["reason_code"] == "profiling_config_invalid"

        monkeypatch.setattr(
            LlamaActivationProvider, "dependency_issue", staticmethod(lambda: "Missing profiling wheel."),
        )
        state = api.request("GET", profile)[1]
        assert state["reason_code"] == "profiling_dependency_unavailable"
        assert state["gguf_profiles"] == []
    finally:
        api.close()


def test_device_probe_failure_retries_and_forced_cpu_skips_probe(monkeypatch, config):
    calls = []

    def probe():
        calls.append(None)
        if len(calls) == 1:
            raise OSError("temporarily unavailable")
        return "gpu"

    monkeypatch.setattr(llama_activations, "_probe_auto_device", probe)
    config.providers["profile"].quirks["device"] = "cpu"
    provider = LlamaActivationProvider(config.providers["profile"])
    assert provider.display_device() == "cpu" and not calls
    config.providers["profile"].quirks["device"] = "auto"
    assert provider.display_device() == provider.display_device() == "auto"
    assert len(calls) == 1
    monkeypatch.setattr(llama_activations, "_retry_device_probe_at", 0)
    assert provider.display_device() == provider.display_device() == "gpu"
    assert len(calls) == 2


def test_busy_probe_resolves_on_later_status_without_a_second_probe(monkeypatch, config):
    release = threading.Event()
    calls = []

    def probe():
        calls.append(None)
        assert release.wait(5)
        return "metal"

    monkeypatch.setattr(llama_activations, "_probe_auto_device", probe)
    monkeypatch.setattr(llama_activations, "_FIRST_PROBE_WAIT", 0)
    provider = LlamaActivationProvider(config.providers["profile"])
    try:
        assert provider.display_device() == provider.display_device() == "auto"
    finally:
        release.set()
    assert llama_activations._device_probe.result(timeout=5) == provider.display_device() == "metal"
    assert len(calls) == 1


def test_patch_during_active_run_targets_next_worker_request(tmp_path, monkeypatch, config):
    worker_requests = []
    started = threading.Event()
    release = threading.Event()

    class Pipe:
        def poll(self, _timeout):
            assert release.wait(timeout=5)
            return True

        def recv(self):
            return {"type": "done"}

        def close(self):
            pass

    class Spawn:
        def Pipe(self, *, duplex):
            return Pipe(), Pipe()

        def Process(self, *, target, args, daemon):
            assert target is instrumentation.run_worker

            def start():
                worker_requests.append(args[1])
                started.set()

            return SimpleNamespace(start=start, pid=None, close=lambda: None)

    monkeypatch.setattr(multiprocessing, "get_context", lambda _: Spawn())

    class Agent:
        def __init__(self, _root):
            self.config = config
            self.runtime = RoutedRuntime(config)
            self._context = RequestContext()
            self._last_context_window = 8192
            self._last_estimate = 1

        def _request_messages(self, messages):
            return messages

        def _turn_limits(self):
            return {}

        def complete_chat_stream(self, chat, *, task):
            state = RunState(
                self, config.model(task), "sage-profile", "ask", set(), None,
                [{"role": "user", "content": "Test"}],
            )
            yield from stream_turn(state)
            yield from stream_turn(state)
            yield {"type": "done"}

    api = Harness(tmp_path, Agent)
    api.handler.model_service = SimpleNamespace(app_config=config)
    try:
        chat = api.store.create(title="Worker request boundary")
        path = f"/chats/{chat.id}"
        capture = path + "/activation-capture?model=profile"
        assert api.request("POST", path + "/messages", {"text": "Test", "model": "profile"})[0] == 202
        assert started.wait(timeout=5)
        assert worker_requests[0]["activation_capture"] is False
        assert "layer" not in worker_requests[0]
        assert api.request("PATCH", capture, {"enabled": True, "layer": 2})[1]["effective"]
        assert worker_requests[0]["activation_capture"] is False
        release.set()
        assert api.runs.wait_idle(chat.id, timeout=5)
        assert len(worker_requests) == 2
        assert worker_requests[1]["activation_capture"] is True and worker_requests[1]["layer"] == 2
        assert api.request("GET", capture)[1]["effective_layer"] == 2
        release.clear()
        started.clear()
        assert api.request("POST", path + "/messages", {"text": "Follow-up", "model": "profile"})[0] == 202
        assert started.wait(timeout=5)
        assert worker_requests[2]["activation_capture"] is True and worker_requests[2]["layer"] == 2
        assert not api.request("PATCH", capture, {"enabled": False})[1]["effective"]
        release.set()
        assert api.runs.wait_idle(chat.id, timeout=5)
        assert worker_requests[2]["activation_capture"] is True
        assert worker_requests[3]["activation_capture"] is False
        assert all(req["device"] == "auto" for req in worker_requests)
    finally:
        release.set()
        api.close()


@pytest.mark.parametrize(("device", "supports_gpu", "layers"), [
    ("cpu", True, 0), ("auto", False, 0), ("auto", True, -1),
])
def test_worker_without_capture_has_no_tensor_hooks(monkeypatch, device, supports_gpu, layers):
    import sys

    def unexpected(*_args):
        pytest.fail("activation hook used with capture disabled")

    monkeypatch.setattr(instrumentation, "_ggml_api", unexpected)
    monkeypatch.setattr(instrumentation, "ActivationSampler", unexpected)
    api = SimpleNamespace(
        ggml_backend_sched_eval_callback=unexpected, llama_vocab_is_eog=lambda _vocab, token: token == 0,
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(llama_cpp=api))

    class Llama:
        def __init__(self, **kwargs):
            assert kwargs["n_gpu_layers"] == layers
            assert kwargs["offload_kqv"] == (layers != 0)
            assert kwargs["op_offload"] is (None if layers else False)
            self.context_params = SimpleNamespace()
            self.n_tokens = 0
            self._model = SimpleNamespace(vocab=None)

        def eval(self, tokens):
            self.n_tokens += len(tokens)

        def generate(self):
            yield 1
            yield 0

        def create_chat_completion(self, **_kwargs):
            assert not hasattr(self.context_params, "cb_eval")
            self.eval([1, 2, 3])
            assert list(self.generate()) == [1, 0]
            yield {"choices": [{"delta": {"content": "fixture"}, "finish_reason": "stop"}]}

        def n_ctx(self):
            return 32

        def close(self):
            pass

    rows = []
    instrumentation._complete(
        SimpleNamespace(
            Llama=Llama, llama_supports_gpu_offload=unexpected if device == "cpu" else lambda: supports_gpu,
            llama_print_system_info=lambda: b"MTL : EMBED_LIBRARY = 1",
        ),
        {
            "path": "stub", "window": 32, "chat_format": None, "messages": [], "tools": None,
            "temperature": 0, "max_tokens": None, "activation_capture": False, "device": device,
        },
        rows.append,
    )
    assert rows == [
        {"type": "delta", "content": "fixture"},
        {
            "type": "context_usage", "prompt_tokens": 3, "completion_tokens": 1,
            "total_tokens": 4, "context_window": 32, "runtime_context_window": 32,
        },
    ]


def test_worker_rejects_layer_in_mtp_tail():
    sampler = instrumentation.ActivationSampler(None, 3, lambda _: None)
    with pytest.raises(ValueError, match="layer 3 is outside the 3 decoder layers"):
        sampler.configure_layers(
            {"general.architecture": "test", "test.block_count": "4", "test.nextn_predict_layers": "1"},
            False,
        )
