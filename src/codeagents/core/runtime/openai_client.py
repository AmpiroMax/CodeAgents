"""Backward-compatible home of the OpenAI-compatible runtime.

The implementation lives in :mod:`codeagents.core.runtime.providers` (the
Inference Gateway). ``OpenAICompatibleRuntime`` is the OpenAI-compatible
provider; it still accepts a :class:`RuntimeConfig` (the ``[runtime]``
endpoint) as before, or a :class:`ProviderConfig`. Code that should follow
per-model provider routing uses :class:`RoutedRuntime` instead.
"""

from __future__ import annotations

from codeagents.core.runtime.providers.base import (
    ChatResult,
    RuntimeErrorWithHint,
    emit_tool_calls as _emit_tool_calls,
    humanize_runtime_error as _humanize_runtime_error,
    parse_embedding_response as _parse_embedding_response,
    rechunk_for_animation as _rechunk_for_animation,
)
from codeagents.core.runtime.providers.openai_compat import OpenAICompatProvider
from codeagents.core.runtime.providers.registry import RoutedRuntime

OpenAICompatibleRuntime = OpenAICompatProvider

__all__ = [
    "ChatResult",
    "OpenAICompatibleRuntime",
    "RoutedRuntime",
    "RuntimeErrorWithHint",
    "_emit_tool_calls",
    "_humanize_runtime_error",
    "_parse_embedding_response",
    "_rechunk_for_animation",
]
