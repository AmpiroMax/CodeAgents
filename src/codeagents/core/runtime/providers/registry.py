"""Provider registry and the per-model routing facade used by the agent.

``RoutedRuntime`` is a drop-in for the old single-endpoint
``OpenAICompatibleRuntime``: same methods, but every call is dispatched to the
provider of the model it is made for, so different chats (and different
models in one chat) can use different providers at the same time.
"""

from __future__ import annotations

import threading
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from codeagents.core.audio import AudioCaps
from codeagents.core.config import (
    DEFAULT_PROVIDER_ID,
    AppConfig,
    ModelProfile,
    ProviderConfig,
    split_provider_prefix,
)
from codeagents.core.runtime.providers import llama_preflight
from codeagents.core.runtime.model_usage import (
    BackgroundEmbeddingDeferred, RequestModel, active_requests, background_embedding_batch,
)
from codeagents.core.runtime.providers.anthropic import AnthropicProvider
from codeagents.core.runtime.providers.base import BaseProvider, ChatResult
from codeagents.core.runtime.providers.llama_activations import LlamaActivationProvider
from codeagents.core.runtime.providers.ollama import OllamaNativeProvider, ollama_reasoning_replay
from codeagents.core.runtime.providers.openai_compat import (
    OpenAICompatProvider, can_start_local, history_reasoning_model,
)
from codeagents.core.runtime.reasoning import ReasoningOptions, ReasoningReplay
from codeagents.core.schemas import Chat, InferenceResponse

PROVIDER_CLASSES: dict[str, type[BaseProvider]] = {
    "openai_compat": OpenAICompatProvider,
    "ollama": OllamaNativeProvider,
    "anthropic": AnthropicProvider,
    "llama_activations": LlamaActivationProvider,
}


def build_provider(config: ProviderConfig) -> BaseProvider:
    try:
        cls = PROVIDER_CLASSES[config.kind]
    except KeyError as exc:
        raise ValueError(f"Unsupported provider kind '{config.kind}' for '{config.id}'") from exc
    return cls(config)


def configured_reasoning_replay(config: ProviderConfig, model: ModelProfile) -> ReasoningReplay:
    """Replay behavior for runtimes without renderer discovery."""
    send_back = config.quirks.get("send_back_reasoning")
    if config.kind == "ollama":
        return ollama_reasoning_replay(model.name, send_back)
    return ReasoningReplay(
        send_back=bool(send_back), history_model=history_reasoning_model(config, model),
    )


class ProviderRegistry:
    """Lazily-built provider instances keyed by provider id."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._providers: dict[str, BaseProvider] = {}
        self._lock = threading.Lock()

    def ids(self) -> list[str]:
        return self.config.provider_ids()

    def get(self, provider_id: str | None = None) -> BaseProvider:
        selected = provider_id or self.config.runtime.default_provider or DEFAULT_PROVIDER_ID
        with self._lock:
            provider = self._providers.get(selected)
            if provider is None:
                provider = build_provider(self.config.provider(selected))
                self._providers[selected] = provider
            return provider

    def for_model(self, model: ModelProfile) -> BaseProvider:
        return self.get(model.provider)

    def embedding_provider(self) -> BaseProvider:
        return self.get(self.config.runtime.embedding_provider or DEFAULT_PROVIDER_ID)


class RoutedRuntime:
    """Per-model provider dispatch with the ``OpenAICompatibleRuntime`` API."""

    def __init__(self, config: AppConfig, registry: ProviderRegistry | None = None) -> None:
        self.app_config = config
        self.providers = registry or ProviderRegistry(config)
        # Profiles seen in calls, by runtime name — lets name-only calls such
        # as ``loaded_context_length("meta/muse-spark-1.3")`` find the right
        # provider even when the name itself looks like a provider prefix.
        self._recent: dict[str, ModelProfile] = {}

    @property
    def config(self) -> ProviderConfig:
        """The ``[runtime]`` endpoint (kept for callers of the old API)."""
        return self.app_config.provider(DEFAULT_PROVIDER_ID)

    def provider_for(self, model: ModelProfile | str | None) -> BaseProvider:
        if isinstance(model, ModelProfile):
            self._recent[model.name] = model
            return self.providers.for_model(model)
        name = model or ""
        recent = self._recent.get(name)
        if recent is not None:
            return self.providers.for_model(recent)
        provider_id, _ = split_provider_prefix(name, self.providers.ids())
        if provider_id is not None:
            return self.providers.get(provider_id)
        for profile in self.app_config.models.values():
            if profile.name == name and profile.provider:
                return self.providers.get(profile.provider)
        return self.providers.get(None)

    def reasoning_options(self, model: ModelProfile) -> ReasoningOptions:
        return self.provider_for(model).reasoning_options(model)

    def reasoning_replay(self, model: ModelProfile) -> ReasoningReplay:
        provider = self.provider_for(model)
        if isinstance(provider, OllamaNativeProvider):
            return provider.reasoning_replay(model)
        return configured_reasoning_replay(provider.config, model)

    # Chat ──────────────────────────────────────────────────────────────
    # A profile's ``reasoning_effort`` applies when the caller passes none
    # (titles and transcription pass "none" explicitly).

    def chat(
        self, *, model: ModelProfile, chat: Chat, reasoning_effort: str | None = None
    ) -> str:
        return self.provider_for(model).chat(
            model=model, chat=chat, reasoning_effort=_effort(model, reasoning_effort)
        )

    def chat_with_metrics(self, *, model: ModelProfile, chat: Chat, **kwargs: Any) -> ChatResult:
        _apply_effort(model, kwargs)
        return self.provider_for(model).chat_with_metrics(model=model, chat=chat, **kwargs)

    def count_prompt_tokens(
        self, model: ModelProfile, *, messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]] | None,
    ) -> int | None:
        """Count the prepared chat input when supported. Call on evidence of context pressure."""
        try:
            return llama_preflight.count_prompt_tokens(
                self.provider_for(model), model, messages=messages, tool_schemas=tool_schemas,
            )
        except Exception:
            # Best effort, including routing, provider configuration and endpoint failures.
            return None

    def chat_stream(self, *, model: ModelProfile, **kwargs: Any) -> Generator[dict[str, Any], None, None]:
        try:
            provider = self.provider_for(model)
        except Exception as exc:  # unknown provider id, bad config, ...
            yield {"type": "error", "message": str(exc)}
            yield {"type": "done"}
            return
        _apply_effort(model, kwargs)
        yield from provider.chat_stream(model=model, **kwargs)

    def complete_json(self, *, model: ModelProfile, **kwargs: Any) -> str | None:
        """Schema-constrained reply (tool-call repair); None if unsupported."""
        return self.provider_for(model).complete_json(model=model, **kwargs)

    def infer(self, *, model: ModelProfile, chat: Chat, **kwargs: Any) -> InferenceResponse:
        return self.provider_for(model).infer(model=model, chat=chat, **kwargs)

    # Embeddings / discovery ────────────────────────────────────────────

    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        """Embed on ``[runtime].embedding_provider``.

        That provider's own ``embedding_model`` wins over ``model`` (call
        sites pass ``[runtime].embedding_model``); ``model`` is the fallback.
        """
        return self.providers.embedding_provider().embed(texts, model=model)

    def list_models(self) -> list[str]:
        """Models of the ``[runtime]`` endpoint (what ``/inference/models`` lists)."""
        return self.providers.get(DEFAULT_PROVIDER_ID).list_models()

    def loaded_context_length(self, model: ModelProfile | str) -> int | None:
        provider = self.provider_for(model)
        name = model.name if isinstance(model, ModelProfile) else model
        observed = provider.loaded_context_length(name)
        if observed:
            return observed
        profile = model if isinstance(model, ModelProfile) else self._recent.get(name)
        return provider.context_window_hint(profile) if profile is not None else None

    def context_window_hint(self, model: ModelProfile) -> int | None:
        provider = self.provider_for(model)
        if isinstance(provider, OpenAICompatProvider) and provider.server in {"llama.cpp", "ollama"}:
            return provider.loaded_context_length(model.name) or provider.context_window_hint(model)
        return provider.context_window_hint(model)

    # Audio ─────────────────────────────────────────────────────────────

    def audio_caps(self, model: ModelProfile) -> AudioCaps:
        return self.provider_for(model).audio_caps(model)

    def supports_audio(self, model: ModelProfile) -> bool:
        return self.audio_caps(model).can_listen

    def supports_vision(self, model: ModelProfile) -> bool:
        return self.provider_for(model).supports_vision(model)

    def remote_model_host(self, model: ModelProfile) -> str | None:
        return self.provider_for(model).remote_model_host(model)

    def health(self) -> dict[str, Any]:
        return self.providers.get(None).health()


def _effort(model: ModelProfile, given: str | None) -> str | None:
    return given if given is not None else getattr(model, "reasoning_effort", None)


def _apply_effort(model: ModelProfile, kwargs: dict[str, Any]) -> None:
    effort = _effort(model, kwargs.get("reasoning_effort"))
    if effort is not None:
        kwargs["reasoning_effort"] = effort


def embedding_runtime(config: AppConfig) -> BaseProvider:
    """Provider that serves embeddings (``[runtime].embedding_provider``)."""
    return ProviderRegistry(config).embedding_provider()


class _ResidentEmbedder:
    """Check residency under a batch lease; the next batch may run much later."""

    def __init__(self, provider: BaseProvider, model: str) -> None:
        self.provider = provider
        self.target = RequestModel(provider.config, getattr(provider, "server", provider.config.kind), model)

    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        with background_embedding_batch(self.target):
            if not self.provider.loaded_context_length(self.target.name):
                raise BackgroundEmbeddingDeferred("The embedding model is no longer resident.")
            return self.provider.embed(texts, model=self.target.name)


def warm_embedding_runtime(
    config: AppConfig, registry: ProviderRegistry | None = None,
) -> BaseProvider | _ResidentEmbedder | None:
    """Automatic indexing and recall may only reuse a verified resident local model."""
    provider = (registry or ProviderRegistry(config)).embedding_provider()
    if provider.config.locality != "local":
        return provider
    if any(request.config.locality == "local" for request in active_requests()):
        return None
    if (
        isinstance(provider, OllamaNativeProvider)
        or isinstance(provider, OpenAICompatProvider) and provider.is_ollama
    ):
        model = provider.config.embedding_model or config.runtime.embedding_model
        if model and provider.loaded_context_length(model):
            return _ResidentEmbedder(provider, model)
    return None


# ── HTTP views ──────────────────────────────────────────────────────────


def describe_providers(
    config: AppConfig,
    *,
    health: bool = False,
    registry: ProviderRegistry | None = None,
) -> list[dict[str, Any]]:
    """``GET /providers`` rows. Never includes secrets — only ``has_key``."""
    registry = registry or ProviderRegistry(config)
    default_id = config.runtime.default_provider or DEFAULT_PROVIDER_ID
    rows: list[dict[str, Any]] = []
    for provider_id in config.provider_ids():
        pc = config.provider(provider_id)
        rows.append(
            {
                "id": provider_id,
                "kind": pc.kind,
                "base_url": pc.base_url,
                "locality": pc.locality,
                "auth_scheme": pc.auth_scheme,
                "key_source": pc.key_source,
                "can_start_local": can_start_local(pc),
                "has_key": bool(pc.resolve_api_key()),
                "default": provider_id == default_id,
                "embeddings": provider_id
                == (config.runtime.embedding_provider or DEFAULT_PROVIDER_ID),
                "models": [
                    key
                    for key, profile in config.models.items()
                    if (profile.provider or default_id) == provider_id
                ],
            }
        )
    if health:
        with ThreadPoolExecutor(max_workers=min(8, len(rows) or 1)) as pool:
            results = list(pool.map(lambda row: _safe_health(registry, row["id"]), rows))
        for row, result in zip(rows, results):
            row["healthy"] = bool(result.get("ok"))
            if result.get("error"):
                row["error"] = result["error"]
    return rows


def probe_provider(
    config: AppConfig, provider_id: str, *, registry: ProviderRegistry | None = None
) -> dict[str, Any]:
    """``POST /providers/{id}/test``: list models as a cheap reachability + auth check."""
    if provider_id not in config.provider_ids():
        raise KeyError(provider_id)
    result = _safe_health(registry or ProviderRegistry(config), provider_id)
    models = result.get("models") or []
    out: dict[str, Any] = {
        "id": provider_id,
        "ok": bool(result.get("ok")),
        "elapsed_ms": result.get("elapsed_ms"),
        "model_count": len(models),
        "models": models[:200],
    }
    if result.get("error"):
        out["error"] = result["error"]
    return out


def _safe_health(registry: ProviderRegistry, provider_id: str) -> dict[str, Any]:
    try:
        return registry.get(provider_id).health()
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:400]}


__all__ = [
    "PROVIDER_CLASSES",
    "ProviderRegistry",
    "RoutedRuntime",
    "build_provider",
    "describe_providers",
    "embedding_runtime",
    "probe_provider",
]
