import json
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from codeagents.core.budget import params
from codeagents.core.config import AppConfig, ModelProfile, ProviderConfig, RuntimeConfig
from codeagents.core.runtime.providers import RoutedRuntime, llama_preflight
from codeagents.observability import runtime_log


@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(params, "PARAMS_DIR", tmp_path / "params")
    monkeypatch.setattr(runtime_log, "PROJECT_ROOT", tmp_path)
    prompt = "<s>привет\n<|assistant|>"
    replies = {
        "/native/apply-template": (200, {"prompt": prompt}),
        "/native/tokenize": (200, {"tokens": [1, 100, 27]}),
    }
    requests = []
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body, self.headers.get("Authorization")))
            status, data = replies.get(self.path, (404, {}))
            if data is None:
                return  # Connection closed before the HTTP response.
            if data is release:
                release.wait(3)
                return
            self.send_response(status)
            if status == 307:
                self.send_header("Location", "/redirect-target")
            self.end_headers()
            self.wfile.write(data if isinstance(data, bytes) else json.dumps(data).encode())

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/native/v1/"
        provider = ProviderConfig(
            id="selected", base_url=url, api_key="test-key", quirks={
                "server": "llama.cpp", "preserve_reasoning_models": ["profile"],
                "tool_choice": "auto", "extra_body": {"chat_template_kwargs": {"locale": "ru"}},
            },
        )
        model = ModelProfile("profile", "alias", "chat", 4096, 0.2, provider="selected")
        config = AppConfig(RuntimeConfig(url, None, model.key), {model.key: model},
                           providers={provider.id: provider})
        try:
            yield RoutedRuntime(config), model, requests, replies, release
        finally:
            release.set()
            server.shutdown()
            thread.join()


@pytest.mark.parametrize(
    "preserve, effort, with_tools", [(True, "none", True), (False, "high", False)]
)
def test_counts_the_selected_chat_payload(endpoint, preserve, effort, with_tools):
    runtime, model, requests, replies, _ = endpoint
    model = replace(model, key="profile" if preserve else "other", reasoning_effort=effort)
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    call = {"id": "c", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    messages = [
        {"role": "system", "content": "one"},
        {"role": "user", "content": [{"type": "text", "text": "привет"}]},
        {"role": "assistant", "thinking": "thought", "tool_calls": [call], "content": None},
        {"role": "tool", "tool_call_id": "c", "content": "result"},
        {"role": "system", "content": "two"},
    ]
    count = runtime.count_prompt_tokens(
        model, messages=messages, tool_schemas=tools if with_tools else None,
    )
    assert count == 3
    assert [path for path, _, _ in requests] == ["/native/apply-template", "/native/tokenize"]
    (_, payload, auth), (_, tokenizer, tokenizer_auth) = requests
    assert auth == tokenizer_auth == "Bearer test-key"
    assert payload["model"] == model.name
    assert payload["messages"] == [
        {"role": "system", "content": "one\n\ntwo"}, messages[1],
        {"role": "assistant", "content": None, "tool_calls": [call],
         **({"reasoning_content": "thought"} if preserve else {})}, messages[3],
    ]
    assert messages[2]["thinking"] == "thought"
    assert payload["reasoning_effort"] == effort
    expected_kwargs = {"locale": "ru"}
    if effort == "none":
        expected_kwargs["enable_thinking"] = False
    assert payload["chat_template_kwargs"] == expected_kwargs
    if with_tools:
        assert payload["tools"] == tools
        assert payload["tool_choice"] == "auto"
    else:
        assert "tools" not in payload and "tool_choice" not in payload
    assert tokenizer == {
        "model": model.name, "content": replies["/native/apply-template"][1]["prompt"],
        "add_special": True, "parse_special": True,
    }


@pytest.mark.parametrize("part", ["image_url", "input_audio", "input_video", "unknown"])
def test_skips_multimodal_and_unrecognized_parts(endpoint, part):
    runtime, model, requests, _, _ = endpoint
    messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": part}]}]
    assert runtime.count_prompt_tokens(model, messages=messages, tool_schemas=None) is None
    assert not requests


@pytest.mark.parametrize("override", [
    {"locality": "cloud"}, {"kind": "anthropic"}, {"kind": "ollama"},
    {"quirks": {"server": "generic"}}, {"base_url": "http://192.0.2.1/v1"},
    {"base_url": "http://localhost.example/v1"},
])
def test_skips_other_providers_before_http(endpoint, override, monkeypatch):
    runtime, model, requests, _, _ = endpoint
    config = runtime.app_config
    provider = replace(config.provider(model.provider), **override)
    runtime = RoutedRuntime(replace(config, providers={provider.id: provider}))
    monkeypatch.setattr(
        llama_preflight.httpx, "Client", lambda **kw: pytest.fail("unexpected HTTP")
    )
    assert runtime.count_prompt_tokens(model, messages=[], tool_schemas=None) is None
    assert not requests


@pytest.mark.parametrize("route, status, response", [
    ("apply-template", 404, {}), ("apply-template", 400, {"error": "tools require Jinja"}),
    ("apply-template", 307, {}), ("apply-template", 200, {"prompt": []}),
    ("apply-template", 200, b"invalid JSON"), ("tokenize", 503, {}),
    ("tokenize", 0, None),
    ("tokenize", 200, []), ("tokenize", 200, {}), ("tokenize", 200, {"tokens": [True]}),
])
def test_unavailable_count(endpoint, route, status, response):
    runtime, model, requests, replies, _ = endpoint
    replies[f"/native/{route}"] = (status, response)
    assert runtime.count_prompt_tokens(model, messages=[], tool_schemas=None) is None
    expected = ["/native/apply-template"]
    if route == "tokenize":
        expected.append("/native/tokenize")
    assert [path for path, _, _ in requests] == expected


@pytest.mark.parametrize("route", ["apply-template", "tokenize"])
def test_slow_endpoint_times_out(endpoint, route, monkeypatch):
    runtime, model, requests, replies, release = endpoint
    monkeypatch.setattr(llama_preflight, "_TIMEOUT_SECONDS", 0.25)
    replies[f"/native/{route}"] = (200, release)
    started = time.monotonic()
    assert runtime.count_prompt_tokens(model, messages=[], tool_schemas=None) is None
    assert requests[-1][0] == f"/native/{route}"
    assert time.monotonic() - started < 2
