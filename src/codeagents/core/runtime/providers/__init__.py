"""Inference Gateway: provider adapters behind one normalized event stream.

* :mod:`.openai_compat` — ``/chat/completions`` (Ollama ``/v1``, llama.cpp,
  LM Studio, mlx_lm, vllm-mlx, OpenRouter, Meta, Groq, DeepSeek, Gemini, Yandex);
* :mod:`.ollama` — native ``/api/chat`` (real ``num_ctx`` / ``keep_alive`` / ``think``);
* :mod:`.anthropic` — Messages API;
* :mod:`.registry` — :class:`ProviderRegistry` and the per-model
  :class:`RoutedRuntime` facade the agent uses.

Configure providers in ``config/models.toml`` (``[providers.<id>]``); see
``config/providers.example.toml``.
"""

from codeagents.core.runtime.providers.base import (
    BaseProvider,
    ChatResult,
    Provider,
    RuntimeErrorWithHint,
)
from codeagents.core.runtime.providers.registry import (
    PROVIDER_CLASSES,
    ProviderRegistry,
    RoutedRuntime,
    build_provider,
    describe_providers,
    embedding_runtime,
    probe_provider,
)

__all__ = [
    "BaseProvider",
    "ChatResult",
    "PROVIDER_CLASSES",
    "Provider",
    "ProviderRegistry",
    "RoutedRuntime",
    "RuntimeErrorWithHint",
    "build_provider",
    "describe_providers",
    "embedding_runtime",
    "probe_provider",
]
