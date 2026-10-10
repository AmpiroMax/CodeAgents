"""Inference Gateway: provider config, routing and adapters (mocked HTTP only)."""

from __future__ import annotations

import json
import subprocess
import textwrap
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from codeagents.core import secrets as secrets_mod
from codeagents.core.budget.params import ModelParams
from codeagents.core.config import (
    PROJECT_ROOT,
    AppConfig,
    ModelProfile,
    ProviderConfig,
    RuntimeConfig,
    load_app_config,
    split_provider_prefix,
)
from codeagents.core.runtime.openai_client import OpenAICompatibleRuntime
from codeagents.core.runtime.providers import (
    ProviderRegistry,
    RoutedRuntime,
    describe_providers,
    probe_provider,
)
from codeagents.core.runtime.providers import anthropic as anthropic_mod
from codeagents.core.runtime.providers import ollama as ollama_mod
from codeagents.core.runtime.providers import openai_compat as openai_mod
from codeagents.core.runtime.providers.anthropic import (
    AnthropicProvider,
    convert_messages,
    convert_tools,
)
from codeagents.core.runtime.providers.base import auth_headers
from codeagents.core.runtime.providers.ollama import OllamaNativeProvider
from codeagents.core.runtime.providers.openai_compat import OpenAICompatProvider
from codeagents.core.runtime.router import ModelRouter


# ── helpers ─────────────────────────────────────────────────────────────


def _write_config(tmp_path: Path, body: str) -> AppConfig:
    path = tmp_path / "models.toml"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return load_app_config(path)


BASE_TOML = """
[runtime]
base_url = "http://localhost:11434/v1"
default_model = "general"
embedding_model = "embeddinggemma:300m"

[models.general]
name = "gemma4:31b"
context_tokens = 32768
"""

PROVIDERS_TOML = BASE_TOML + """
[providers.ollama]
kind = "ollama"
base_url = "http://127.0.0.1:11434"
keep_alive = "30m"

[providers.openrouter]
base_url = "https://openrouter.ai/api/v1"
api_key_keychain = { service = "codeagents", account = "openrouter" }
headers = { "X-Title" = "CodeAgents" }
quirks = { reasoning_field = "reasoning" }

[providers.meta]
kind = "openai_compat"
base_url = "https://api.meta.ai/v1"
api_key_env = "TEST_META_KEY"

[providers.yandex]
base_url = "https://ai.api.cloud.yandex.net/v1"
api_key_env = "TEST_YANDEX_KEY"
auth_scheme = "api-key"

[providers.claude]
kind = "anthropic"
api_key_env = "TEST_ANTHROPIC_KEY"

[models.glimmer]
name = "muse-glimmer:30b-mlx"
provider = "ollama"
context_tokens = 131072

[models.spark]
name = "muse-spark-1.3"
provider = "meta"
context_tokens = 1048576
"""


def _profile(name: str = "qwen3:8b", provider: str | None = "p", ctx: int = 32768) -> ModelProfile:
    return ModelProfile(
        key=name, name=name, role="general", context_tokens=ctx, temperature=0.2, provider=provider
    )


class _NullLogger:
    def record(self, _entry: Any) -> None:
        pass


class FakeResponse:
    def __init__(self, *, lines: list[str] | None = None, body: Any = None) -> None:
        self._lines = [(line + "\n").encode("utf-8") for line in (lines or [])]
        self._body = body

    def __iter__(self):
        return iter(self._lines)

    def read(self) -> bytes:
        return json.dumps(self._body).encode("utf-8")

    def close(self) -> None:
        pass

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *_: Any) -> bool:
        return False


class FakeOpener:
    """Routes requests by URL suffix; records url/method/headers/body."""

    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.requests: list[dict[str, Any]] = []

    def open(self, request: Any, timeout: float | None = None) -> FakeResponse:
        url = request.full_url
        self.requests.append(
            {
                "url": url,
                "method": request.get_method(),
                "headers": {k.lower(): v for k, v in request.header_items()},
                "body": json.loads(request.data) if request.data else None,
            }
        )
        for suffix, response in self.routes.items():
            if url.endswith(suffix):
                return response() if callable(response) else response
        raise urllib.error.URLError(f"no fake route for {url}")


def _provider(cls: type, opener: FakeOpener, **config: Any):
    config.setdefault("base_url", "http://127.0.0.1:9999")
    provider = cls(ProviderConfig(id="p", **config))
    provider.opener = opener
    provider.logger = _NullLogger()
    return provider


@pytest.fixture
def fixed_params(monkeypatch: pytest.MonkeyPatch) -> ModelParams:
    """Keep adapters away from registry/model_params on disk."""
    params = ModelParams(temperature=0.3, num_ctx=16384)
    for mod in (ollama_mod, anthropic_mod, openai_mod):
        monkeypatch.setattr(mod, "load_params", lambda *_a, **_k: params)
    return params


# ── config ──────────────────────────────────────────────────────────────


def test_runtime_only_config_is_backward_compatible(tmp_path: Path) -> None:
    cfg = _write_config(tmp_path, BASE_TOML)
    assert cfg.providers == {}
    assert cfg.provider_ids() == ["default"]
    assert cfg.runtime.default_provider == "default"
    assert cfg.models["general"].provider is None
    default = cfg.provider("default")
    assert default.kind == "openai_compat"
    assert default.base_url == "http://localhost:11434/v1"
    assert default.locality == "local"
    # The facade's default provider is the same OpenAI-compatible Ollama client.
    runtime = RoutedRuntime(cfg)
    provider = runtime.provider_for(cfg.models["general"])
    assert isinstance(provider, OpenAICompatibleRuntime)
    assert provider.is_ollama
    assert runtime.config.base_url == "http://localhost:11434/v1"
    # The old constructor signature still works.
    legacy = OpenAICompatibleRuntime(cfg.runtime)
    assert legacy.config.base_url == cfg.runtime.base_url


def test_repo_models_toml_still_loads() -> None:
    cfg = load_app_config()
    assert "general" in cfg.models
    assert "default" in cfg.provider_ids()


def test_providers_are_parsed(tmp_path: Path) -> None:
    cfg = _write_config(tmp_path, PROVIDERS_TOML)
    assert cfg.provider_ids() == ["default", "claude", "meta", "ollama", "openrouter", "yandex"]
    ollama = cfg.providers["ollama"]
    assert (ollama.kind, ollama.locality, ollama.keep_alive) == ("ollama", "local", "30m")
    router = cfg.providers["openrouter"]
    assert router.kind == "openai_compat" and router.locality == "cloud"
    assert router.api_key_keychain == "codeagents" and router.api_key_account == "openrouter"
    assert router.headers == {"X-Title": "CodeAgents"}
    assert router.quirks == {"reasoning_field": "reasoning"}
    assert cfg.providers["yandex"].auth_scheme == "api-key"
    claude = cfg.providers["claude"]
    assert claude.base_url == "https://api.anthropic.com"
    assert claude.auth_scheme == "x-api-key"
    assert cfg.models["spark"].provider == "meta"
    assert cfg.provider_for(cfg.models["spark"]).base_url == "https://api.meta.ai/v1"
    assert cfg.provider_for(cfg.models["general"]).id == "default"


@pytest.mark.parametrize(
    "extra, message",
    [
        ('[providers.default]\nbase_url = "http://x"\n', "reserved"),
        ('[providers.x]\nkind = "grpc"\nbase_url = "http://x"\n', "kind must be"),
        ('[providers.x]\nbase_url = "http://x"\nauth_scheme = "basic"\n', "auth_scheme"),
        ('[models.y]\nname = "m"\nprovider = "nope"\n', "unknown provider"),
    ],
)
def test_invalid_provider_config_fails_fast(tmp_path: Path, extra: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _write_config(tmp_path, BASE_TOML + extra)


def test_example_presets_parse() -> None:
    cfg = load_app_config(PROJECT_ROOT / "config" / "providers.example.toml")
    assert {"ollama", "llamacpp", "lmstudio", "mlx", "openrouter", "meta", "groq",
            "deepseek", "gemini", "yandex", "anthropic"} <= set(cfg.providers)
    assert cfg.models["glimmer"].name == "muse-glimmer:30b-mlx"
    assert cfg.models["glimmer"].provider == "ollama"
    assert cfg.models["spark"].provider == "meta"
    assert cfg.models["spark"].context_tokens == 1048576
    assert cfg.providers["meta"].base_url == "https://api.meta.ai/v1"
    assert cfg.providers["yandex"].auth_scheme == "api-key"
    assert cfg.providers["deepseek"].quirks["send_back_reasoning"] is True


# ── routing ─────────────────────────────────────────────────────────────


def test_split_provider_prefix_only_for_configured_ids() -> None:
    ids = ["default", "openrouter", "meta"]
    assert split_provider_prefix("openrouter/meta/muse-spark-1.3", ids) == (
        "openrouter",
        "meta/muse-spark-1.3",
    )
    assert split_provider_prefix("qwen/qwen3-coder", ids) == (None, "qwen/qwen3-coder")
    assert split_provider_prefix("gemma4:31b", ids) == (None, "gemma4:31b")
    assert split_provider_prefix("meta/", ids) == (None, "meta/")


def test_router_resolves_provider_prefixes(tmp_path: Path) -> None:
    cfg = _write_config(tmp_path, PROVIDERS_TOML + '\n[providers.openrouter2]\nbase_url = "https://x.io/v1"\n')
    router = ModelRouter(cfg)
    m = router.for_task("openrouter/meta/muse-spark-1.3")
    assert (m.provider, m.name) == ("openrouter", "meta/muse-spark-1.3")
    m = router.for_task("meta/muse-spark-1.3")
    assert (m.provider, m.name) == ("meta", "muse-spark-1.3")
    # Unknown prefix: a plain (Ollama / HF-style) name on the default provider.
    m = router.for_task("hf.co/unsloth/model:Q4")
    assert (m.provider, m.name) == (None, "hf.co/unsloth/model:Q4")
    # A profile's runtime name pinned to another provider resolves to it.
    assert router.for_task("muse-glimmer:30b-mlx").provider == "ollama"
    # Plain names behave as before.
    m = router.for_task("qwen2.5:14b")
    assert m.provider is None and m.notes.startswith("Direct Ollama model")


def test_routed_runtime_dispatches_per_model(tmp_path: Path) -> None:
    cfg = _write_config(tmp_path, PROVIDERS_TOML)
    runtime = RoutedRuntime(cfg)
    assert isinstance(runtime.provider_for(cfg.models["glimmer"]), OllamaNativeProvider)
    assert runtime.provider_for(cfg.models["spark"]).config.id == "meta"
    assert runtime.provider_for(cfg.models["general"]).config.id == "default"
    assert isinstance(runtime.provider_for("claude/claude-x"), AnthropicProvider)
    # Same instance is reused per provider.
    assert runtime.provider_for(cfg.models["spark"]) is runtime.providers.get("meta")
    # Name-only lookups use the last profile seen with that name, even when
    # the name looks like a provider prefix.
    via_router = ModelRouter(cfg).for_task("openrouter/meta/muse-spark-1.3")
    runtime.provider_for(via_router)
    assert runtime.provider_for("meta/muse-spark-1.3").config.id == "openrouter"
    # Cloud models report their configured window instead of guessing.
    assert runtime.loaded_context_length(cfg.models["spark"]) == 1048576
    assert runtime.context_window_hint(cfg.models["spark"]) == 1048576


def test_default_provider_and_embedding_provider(tmp_path: Path) -> None:
    cfg = _write_config(
        tmp_path,
        PROVIDERS_TOML.replace(
            'embedding_model = "embeddinggemma:300m"',
            'embedding_model = "embeddinggemma:300m"\ndefault_provider = "ollama"',
        ),
    )
    runtime = RoutedRuntime(cfg)
    assert isinstance(runtime.provider_for(cfg.models["general"]), OllamaNativeProvider)
    assert isinstance(runtime.provider_for("qwen3:8b"), OllamaNativeProvider)
    # Embeddings stay on [runtime] unless configured.
    assert runtime.providers.embedding_provider().config.id == "default"


@pytest.mark.parametrize("kind", ["openai_compat", "ollama"])
def test_embedding_provider_uses_its_own_embedding_model(tmp_path: Path, kind: str) -> None:
    from codeagents.core.runtime.providers import embedding_runtime

    cfg = _write_config(
        tmp_path,
        BASE_TOML.replace(
            'embedding_model = "embeddinggemma:300m"',
            'embedding_model = "embeddinggemma:300m"\nembedding_provider = "cloud"',
        )
        + textwrap.dedent(
            f"""
            [providers.cloud]
            kind = "{kind}"
            base_url = "https://embeddings.example/v1"
            embedding_model = "text-embedding-004"
            """
        ),
    )
    body = {"data": [{"embedding": [0.5]}], "embeddings": [[0.5]]}
    opener = FakeOpener({"/embeddings": FakeResponse(body=body), "/api/embed": FakeResponse(body=body)})

    # Every call site passes [runtime].embedding_model, the local model.
    routed = RoutedRuntime(cfg)
    provider = routed.providers.embedding_provider()
    provider.opener, provider.logger = opener, _NullLogger()
    assert routed.embed(["q"], model=cfg.runtime.embedding_model) == [[0.5]]
    direct = embedding_runtime(cfg)
    direct.opener, direct.logger = opener, _NullLogger()
    assert direct.embed(["q"], model=cfg.runtime.embedding_model) == [[0.5]]
    assert [r["body"]["model"] for r in opener.requests] == ["text-embedding-004"] * 2

    # Without its own model the provider falls back to the one passed in.
    import dataclasses

    provider.config = dataclasses.replace(provider.config, embedding_model=None)
    routed.embed(["q"], model=cfg.runtime.embedding_model)
    assert opener.requests[-1]["body"]["model"] == "embeddinggemma:300m"


def test_routed_stream_reports_bad_provider_as_error(tmp_path: Path) -> None:
    cfg = _write_config(tmp_path, BASE_TOML)
    events = list(RoutedRuntime(cfg).chat_stream(model=_profile(provider="nope"), messages=[]))
    assert events[0]["type"] == "error" and "nope" in events[0]["message"]
    assert events[-1] == {"type": "done"}


# ── auth & secrets ──────────────────────────────────────────────────────


def test_auth_header_schemes() -> None:
    assert auth_headers("bearer", "k") == {"Authorization": "Bearer k"}
    assert auth_headers("api-key", "k") == {"Authorization": "Api-Key k"}
    assert auth_headers("x-api-key", "k") == {"x-api-key": "k"}
    assert auth_headers("none", "k") == {}
    assert auth_headers("bearer", None) == {}


def test_provider_headers_resolve_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_YANDEX_KEY", "ya-secret")
    provider = OpenAICompatProvider(
        ProviderConfig(
            id="yandex",
            base_url="https://ai.api.cloud.yandex.net/v1",
            locality="cloud",
            api_key_env="TEST_YANDEX_KEY",
            auth_scheme="api-key",
            headers={"OpenAI-Project": "folder1"},
        )
    )
    headers = provider._headers()
    assert headers["Authorization"] == "Api-Key ya-secret"
    assert headers["OpenAI-Project"] == "folder1"
    monkeypatch.delenv("TEST_YANDEX_KEY")
    assert "Authorization" not in provider._headers()


def _fake_security(monkeypatch: pytest.MonkeyPatch, *, returncode: int, stdout: str) -> list[list[str]]:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_: Any) -> subprocess.CompletedProcess:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr="")

    monkeypatch.setattr(secrets_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(secrets_mod, "sys", SimpleNamespace(platform="darwin"))
    secrets_mod.clear_secret_cache()
    return calls


def test_keychain_lookup_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_security(monkeypatch, returncode=0, stdout="sk-or-secret\n")
    cfg = ProviderConfig(
        id="openrouter", api_key_keychain="codeagents", api_key_account="openrouter"
    )
    assert cfg.resolve_api_key() == "sk-or-secret"
    assert cfg.resolve_api_key() == "sk-or-secret"
    assert calls == [
        ["security", "find-generic-password", "-s", "codeagents", "-a", "openrouter", "-w"]
    ]
    assert "sk-or-secret" not in repr(cfg)
    secrets_mod.clear_secret_cache()


def test_keychain_missing_item_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_security(monkeypatch, returncode=44, stdout="")
    assert secrets_mod.read_keychain_secret("codeagents") is None
    assert secrets_mod.read_keychain_secret("codeagents") is None  # negative cache
    assert calls == [["security", "find-generic-password", "-s", "codeagents", "-w"]]
    secrets_mod.clear_secret_cache()


def test_keychain_is_skipped_off_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_security(monkeypatch, returncode=0, stdout="x")
    monkeypatch.setattr(secrets_mod, "sys", SimpleNamespace(platform="linux"))
    assert secrets_mod.read_keychain_secret("codeagents") is None
    assert calls == []
    secrets_mod.clear_secret_cache()


def test_describe_providers_never_leaks_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_security(monkeypatch, returncode=0, stdout="sk-or-secret")
    monkeypatch.setenv("TEST_META_KEY", "meta-secret")
    monkeypatch.delenv("TEST_ANTHROPIC_KEY", raising=False)
    cfg = _write_config(tmp_path, PROVIDERS_TOML)
    rows = {row["id"]: row for row in describe_providers(cfg)}
    assert rows["openrouter"]["has_key"] is True
    assert rows["openrouter"]["key_source"] == "keychain"
    assert rows["meta"]["has_key"] is True and rows["meta"]["key_source"] == "env:TEST_META_KEY"
    assert rows["claude"]["has_key"] is False
    assert rows["default"]["default"] is True and rows["default"]["embeddings"] is True
    assert rows["meta"]["models"] == ["spark"]
    assert rows["ollama"]["locality"] == "local" and rows["meta"]["locality"] == "cloud"
    blob = json.dumps(rows)
    assert "sk-or-secret" not in blob and "meta-secret" not in blob
    secrets_mod.clear_secret_cache()


# ── openai_compat ───────────────────────────────────────────────────────


def test_openai_compat_sends_ollama_options_only_to_ollama(fixed_params: ModelParams) -> None:
    sse = ['data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}', "data: [DONE]"]
    for base_url, server, expect_options in (
        ("http://localhost:11434/v1", "ollama", True),
        ("http://127.0.0.1:8080/v1", "generic", False),
    ):
        opener = FakeOpener({"/chat/completions": lambda: FakeResponse(lines=sse)})
        provider = _provider(OpenAICompatProvider, opener, base_url=base_url)
        assert provider.server == server
        events = list(provider.chat_stream(model=_profile(), messages=[{"role": "user", "content": "x"}]))
        assert [e["type"] for e in events] == ["delta", "done"]
        body = opener.requests[0]["body"]
        assert ("options" in body) is expect_options
        assert body["stream_options"] == {"include_usage": True}


def test_openai_compat_llama_cpp_sampling_and_context(fixed_params: ModelParams) -> None:
    sse = [
        'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}',
        'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}',
        'data: {"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":5,"total_tokens":55}}',
        "data: [DONE]",
    ]
    opener = FakeOpener(
        {
            "/chat/completions": lambda: FakeResponse(lines=sse),
            "/props": lambda: FakeResponse(body={"default_generation_settings": {"n_ctx": 65536}}),
        }
    )
    provider = _provider(
        OpenAICompatProvider, opener, base_url="http://127.0.0.1:8080/v1",
        quirks={"server": "llama.cpp"},
    )
    events = list(provider.chat_stream(model=_profile(), messages=[{"role": "user", "content": "x"}]))
    body = opener.requests[0]["body"]
    assert "options" not in body and body["top_k"] == fixed_params.top_k
    assert events[0] == {"type": "thinking", "content": "think"}
    usage = next(e for e in events if e["type"] == "context_usage")
    assert usage["prompt_tokens"] == 50 and usage["context_window"] == 65536
    assert opener.requests[-1]["url"] == "http://127.0.0.1:8080/props"


def test_openai_compat_reasoning_quirks(fixed_params: ModelParams) -> None:
    sse = [
        'data: {"choices":[{"delta":{"reasoning":"r1"}}]}',
        'data: {"choices":[{"delta":{"content":"a"},"finish_reason":"stop"}]}',
        'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":1,"total_tokens":8}}',
    ]
    opener = FakeOpener({"/chat/completions": lambda: FakeResponse(lines=sse)})
    provider = _provider(
        OpenAICompatProvider, opener, base_url="https://openrouter.ai/api/v1", locality="cloud",
        quirks={"reasoning_field": "reasoning", "send_back_reasoning": True,
                "tool_choice": "auto", "extra_body": {"provider": {"sort": "price"}}},
    )
    messages = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "reasoning_content": "earlier", "tool_calls": []},
    ]
    events = list(
        provider.chat_stream(
            model=_profile(ctx=200000), messages=messages,
            tool_schemas=[{"type": "function", "function": {"name": "t", "parameters": {}}}],
        )
    )
    body = opener.requests[0]["body"]
    assert body["messages"][1] == {"role": "assistant", "content": "", "reasoning": "earlier", "tool_calls": []}
    assert body["tool_choice"] == "auto" and body["provider"] == {"sort": "price"}
    assert events[0] == {"type": "thinking", "content": "r1"}
    usage = next(e for e in events if e["type"] == "context_usage")
    assert usage["context_window"] == 200000  # cloud: the profile's window
    # The caller's list is untouched; default providers strip reasoning.
    assert messages[1]["reasoning_content"] == "earlier"
    plain = _provider(OpenAICompatProvider, FakeOpener({}))
    assert "reasoning_content" not in plain._prepare_messages(messages)[1]


def test_openai_compat_stream_error_chunk(fixed_params: ModelParams) -> None:
    sse = ['data: {"error":{"message":"rate limited"}}']
    opener = FakeOpener({"/chat/completions": lambda: FakeResponse(lines=sse)})
    provider = _provider(OpenAICompatProvider, opener)
    events = list(provider.chat_stream(model=_profile(), messages=[]))
    assert events == [{"type": "error", "message": "rate limited"}, {"type": "done"}]


# ── ollama native ───────────────────────────────────────────────────────


OLLAMA_NDJSON = [
    '{"model":"qwen3:8b","message":{"role":"assistant","content":"","thinking":"Let me look."},"done":false}',
    '{"model":"qwen3:8b","message":{"role":"assistant","content":"Reading"},"done":false}',
    '{"model":"qwen3:8b","message":{"role":"assistant","content":"","tool_calls":[{"function":'
    '{"name":"read_file","arguments":{"path":"src/main.py","limit":200}}}]},"done":false}',
    '{"model":"qwen3:8b","message":{"role":"assistant","content":""},"done":true,'
    '"done_reason":"stop","prompt_eval_count":1200,"eval_count":34}',
]


def test_ollama_native_stream_parsing(fixed_params: ModelParams) -> None:
    opener = FakeOpener(
        {
            "/api/chat": lambda: FakeResponse(lines=OLLAMA_NDJSON),
            "/api/ps": lambda: FakeResponse(body={"models": []}),
        }
    )
    provider = _provider(
        OllamaNativeProvider, opener, kind="ollama", base_url="http://127.0.0.1:11434/v1",
        keep_alive="30m",
    )
    events = list(provider.chat_stream(model=_profile(), messages=[{"role": "user", "content": "x"}]))
    types = [e["type"] for e in events]
    assert types[:3] == ["thinking", "delta", "tool_call_start"]
    assert events[0]["content"] == "Let me look." and events[1]["content"] == "Reading"
    assert events[2] == {"type": "tool_call_start", "index": 0, "name": "read_file"}
    streamed = "".join(e["delta"] for e in events if e["type"] == "tool_call_delta")
    call = next(e for e in events if e["type"] == "tool_call")
    assert call["name"] == "read_file"
    assert json.loads(call["arguments"]) == {"path": "src/main.py", "limit": 200}
    assert streamed == call["arguments"]
    usage = next(e for e in events if e["type"] == "context_usage")
    assert usage == {
        "type": "context_usage",
        "prompt_tokens": 1200,
        "completion_tokens": 34,
        "total_tokens": 1234,
        "context_window": 16384,
    }
    assert types[-1] == "done"
    req = opener.requests[0]
    assert req["url"] == "http://127.0.0.1:11434/api/chat"
    body = req["body"]
    assert body["stream"] is True and body["keep_alive"] == "30m"
    assert body["options"]["num_ctx"] == 16384
    assert body["options"]["temperature"] == 0.3
    assert "think" not in body  # model default unless asked


def test_ollama_native_payload_mapping(fixed_params: ModelParams) -> None:
    opener = FakeOpener({"/api/chat": lambda: FakeResponse(lines=[]), "/api/ps": lambda: FakeResponse(body={})})
    provider = _provider(
        OllamaNativeProvider, opener, kind="ollama", quirks={"max_num_ctx": 8192, "options": {"num_gpu": 99}}
    )
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
        ]},
        {"role": "assistant", "content": "", "reasoning_content": "hidden", "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"},
    ]
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
    list(provider.chat_stream(model=_profile(), messages=messages, tool_schemas=tools,
                              reasoning_effort="high", max_tokens=256))
    # /api/show (thinking levels) is probed first; it has no route here.
    body = next(r for r in opener.requests if r["url"].endswith("/api/chat"))["body"]
    assert body["think"] is True
    assert body["tools"] == tools
    assert body["options"]["num_ctx"] == 8192  # capped
    assert body["options"]["num_predict"] == 256 and body["options"]["num_gpu"] == 99
    sent = body["messages"]
    assert sent[1] == {"role": "user", "content": "what is this", "images": ["QUJD"]}
    assert sent[2] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "a.py"}}}],
    }
    assert sent[3] == {"role": "tool", "content": "print(1)", "tool_name": "read_file"}
    assert provider.context_window_hint(_profile()) == 8192


@pytest.mark.parametrize(
    "model_name, effort, expected",
    [
        ("gpt-oss:20b", "high", "high"),
        ("qwen3:8b", "low", True),
        ("qwen3:8b", "none", False),
        ("qwen3:8b", None, None),
    ],
)
def test_ollama_think_mapping(model_name: str, effort: str | None, expected: Any) -> None:
    provider = _provider(OllamaNativeProvider, FakeOpener({}), kind="ollama")
    assert provider._think(model_name, effort) == expected


def test_ollama_native_error_and_discovery(fixed_params: ModelParams) -> None:
    opener = FakeOpener(
        {
            "/api/chat": lambda: FakeResponse(lines=['{"error":"model \\"x\\" not found"}']),
            "/api/tags": lambda: FakeResponse(body={"models": [{"name": "b:1"}, {"name": "a:2"}]}),
            "/api/ps": lambda: FakeResponse(
                body={"models": [{"name": "qwen3:8b", "context_length": 40960}]}
            ),
            "/api/embed": lambda: FakeResponse(body={"embeddings": [[0.1, 0.2]]}),
        }
    )
    provider = _provider(OllamaNativeProvider, opener, kind="ollama")
    events = list(provider.chat_stream(model=_profile(), messages=[]))
    assert events[0]["type"] == "error" and "not found" in events[0]["message"]
    assert provider.list_models() == ["a:2", "b:1"]
    assert provider.loaded_context_length("qwen3:8b") == 40960
    assert provider.embed(["hello"], model="embeddinggemma:300m") == [[0.1, 0.2]]
    assert provider.health()["ok"] is True


# ── anthropic ───────────────────────────────────────────────────────────


def _sse(*events: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for event in events:
        lines += [f"event: {event['type']}", f"data: {json.dumps(event)}", ""]
    return lines


ANTHROPIC_STREAM = _sse(
    {"type": "message_start", "message": {"id": "msg_1", "usage": {
        "input_tokens": 10, "cache_read_input_tokens": 90, "cache_creation_input_tokens": 5,
        "output_tokens": 1}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Plan."}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig123"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Reading it."}},
    {"type": "content_block_stop", "index": 1},
    {"type": "ping"},
    {"type": "content_block_start", "index": 2, "content_block": {
        "type": "tool_use", "id": "toolu_01", "name": "read_file", "input": {}}},
    {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": ""}},
    {"type": "content_block_delta", "index": 2, "delta": {
        "type": "input_json_delta", "partial_json": '{"path": "src/'}},
    {"type": "content_block_delta", "index": 2, "delta": {
        "type": "input_json_delta", "partial_json": 'main.py", "limit": 50}'}},
    {"type": "content_block_stop", "index": 2},
    {"type": "content_block_start", "index": 3, "content_block": {
        "type": "tool_use", "id": "toolu_02", "name": "list_dir", "input": {}}},
    {"type": "content_block_stop", "index": 3},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 42}},
    {"type": "message_stop"},
)


def test_anthropic_stream_parsing_and_tool_json_accumulation(
    fixed_params: ModelParams, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "sk-ant-test")
    opener = FakeOpener({"/v1/messages": lambda: FakeResponse(lines=ANTHROPIC_STREAM)})
    provider = _provider(
        AnthropicProvider, opener, kind="anthropic", base_url="https://api.anthropic.com",
        locality="cloud", api_key_env="TEST_ANTHROPIC_KEY", auth_scheme="x-api-key",
        quirks={"thinking": "enabled", "thinking_budget": 2048},
    )
    events = list(
        provider.chat_stream(
            model=_profile("claude-x", ctx=200000),
            messages=[{"role": "system", "content": "be brief"}, {"role": "user", "content": "go"}],
            tool_schemas=[{"type": "function", "function": {
                "name": "read_file", "description": "Read", "parameters": {"type": "object"}}}],
        )
    )
    assert events[0] == {"type": "thinking", "content": "Plan."}
    assert events[1] == {"type": "delta", "content": "Reading it."}
    assert events[2] == {"type": "tool_call_start", "index": 0, "name": "read_file"}
    streamed = "".join(e["delta"] for e in events if e["type"] == "tool_call_delta" and e["index"] == 0)
    calls = [e for e in events if e["type"] == "tool_call"]
    assert [c["name"] for c in calls] == ["read_file", "list_dir"]
    assert json.loads(calls[0]["arguments"]) == {"path": "src/main.py", "limit": 50}
    assert streamed == calls[0]["arguments"]
    assert calls[1]["arguments"] == "{}"
    usage = next(e for e in events if e["type"] == "context_usage")
    assert usage["prompt_tokens"] == 105 and usage["completion_tokens"] == 42
    assert usage["context_window"] == 200000
    assert events[-1] == {"type": "done"}

    req = opener.requests[0]
    assert req["url"] == "https://api.anthropic.com/v1/messages"
    assert req["headers"]["x-api-key"] == "sk-ant-test"
    assert req["headers"]["anthropic-version"] == "2023-06-01"
    assert "authorization" not in req["headers"]
    body = req["body"]
    assert body["system"][0]["text"] == "be brief"
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert body["max_tokens"] > 2048 and "temperature" not in body
    assert body["tools"][0]["input_schema"] == {"type": "object"}

    # Next request of the tool loop replays the signed thinking block first.
    follow_up = provider.build_payload(
        model=_profile("claude-x"),
        messages=[
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "Reading it.", "tool_calls": [
                {"id": "call_a", "type": "function", "function": {
                    "name": "read_file", "arguments": calls[0]["arguments"]}},
                {"id": "call_b", "type": "function", "function": {
                    "name": "list_dir", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "call_a", "content": "print(1)"},
            {"role": "tool", "tool_call_id": "call_b", "content": "a.py"},
        ],
    )
    assistant = follow_up["messages"][1]["content"]
    assert assistant[0] == {"type": "thinking", "thinking": "Plan.", "signature": "sig123"}
    assert [b["type"] for b in assistant] == ["thinking", "text", "tool_use", "tool_use"]


def test_anthropic_stream_error_event(fixed_params: ModelParams) -> None:
    lines = _sse({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
    opener = FakeOpener({"/messages": lambda: FakeResponse(lines=lines)})
    provider = _provider(AnthropicProvider, opener, kind="anthropic", base_url="https://api.meta.ai/v1")
    events = list(provider.chat_stream(model=_profile(), messages=[{"role": "user", "content": "x"}]))
    assert events[0] == {"type": "error", "message": "overloaded_error: Overloaded"}
    assert opener.requests[0]["url"] == "https://api.meta.ai/v1/messages"
    # No prompt-cache markers for non-Anthropic hosts unless asked for.
    assert "cache_control" not in json.dumps(opener.requests[0]["body"])


def test_anthropic_message_conversion() -> None:
    system, messages = convert_messages(
        [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": "fix it"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call.1", "type": "function",
                 "function": {"name": "bash", "arguments": '{"command": "ls"}'}},
                {"id": "call_2", "type": "function",
                 "function": {"name": "bash", "arguments": "not json"}},
            ]},
            {"role": "tool", "tool_call_id": "call.1", "content": "a.py"},
            {"role": "assistant", "content": ""},  # empty nudge turn: dropped
            {"role": "system", "content": "recalled context"},
            {"role": "user", "content": "continue"},
        ]
    )
    assert system == "You are an agent."
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    tool_uses = messages[1]["content"]
    assert tool_uses[0] == {"type": "tool_use", "id": "call_1", "name": "bash", "input": {"command": "ls"}}
    assert tool_uses[1]["input"] == {"_raw": "not json"}
    follow = messages[2]["content"]
    # Results first (the missing one is filled in), then the later text.
    assert follow[0]["type"] == "tool_result" and follow[0]["tool_use_id"] == "call_2"
    assert follow[1] == {"type": "tool_result", "tool_use_id": "call_1", "content": "a.py"}
    assert "recalled context" in follow[2]["text"] and follow[3]["text"] == "continue"

    _, leading_assistant = convert_messages([{"role": "assistant", "content": "hi"}])
    assert leading_assistant[0]["role"] == "user"

    tools = convert_tools([{"type": "function", "function": {"name": "t", "description": "d"}}])
    assert tools == [{"name": "t", "input_schema": {"type": "object", "properties": {}}, "description": "d"}]


# ── provider probe / health ─────────────────────────────────────────────


def test_probe_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _write_config(tmp_path, PROVIDERS_TOML)
    monkeypatch.setattr(OpenAICompatProvider, "list_models", lambda self: ["m1", "m2"])
    result = probe_provider(cfg, "meta")
    assert result["ok"] is True and result["models"] == ["m1", "m2"]
    with pytest.raises(KeyError):
        probe_provider(cfg, "missing")

    def boom(self: Any) -> list[str]:
        raise RuntimeError("401 unauthorized")

    monkeypatch.setattr(OpenAICompatProvider, "list_models", boom)
    monkeypatch.setattr(OllamaNativeProvider, "list_models", lambda self: ["glimmer"])
    monkeypatch.setattr(AnthropicProvider, "list_models", lambda self: [])
    registry = ProviderRegistry(cfg)
    result = probe_provider(cfg, "meta", registry=registry)
    assert result["ok"] is False and "401" in result["error"]
    rows = describe_providers(cfg, health=True, registry=registry)
    assert {r["id"]: r["healthy"] for r in rows}["meta"] is False


def test_prefixed_name_reuses_matching_profile() -> None:
    cfg = load_app_config(PROJECT_ROOT / "config" / "providers.example.toml")
    m = ModelRouter(cfg).for_task("openrouter/meta/muse-spark-1.3")
    assert m.key == "spark_openrouter" and m.context_tokens == 1048576
    m = ModelRouter(cfg).for_task("meta/muse-spark-1.3")
    assert m.key == "spark" and m.provider == "meta"


def test_runtime_quirks_mark_ollama_on_custom_port(tmp_path: Path) -> None:
    cfg = _write_config(
        tmp_path,
        BASE_TOML.replace(
            'base_url = "http://localhost:11434/v1"',
            'base_url = "http://10.0.0.5:8000/v1"\nquirks = { server = "ollama" }',
        ),
    )
    assert "s3cr3t" not in repr(RuntimeConfig(base_url="x", api_key="s3cr3t", default_model="g"))
    provider = RoutedRuntime(cfg).providers.get(None)
    assert provider.is_ollama and provider.config.locality == "local"
