"""Exact text-chat preflight against the selected loopback llama.cpp server."""

from __future__ import annotations

import ipaddress
import json
import time
from typing import Any

import httpx

from codeagents.core.config import ModelProfile
from codeagents.core.runtime.providers.base import BaseProvider
from codeagents.core.runtime.providers.openai_compat import OpenAICompatProvider

_TIMEOUT_SECONDS = 1.0


def _text_only(messages: list[dict[str, Any]]) -> bool:
    for message in messages:
        content = message.get("content")
        if content is None or isinstance(content, str):
            continue
        if not isinstance(content, list) or not all(
            isinstance(part, dict) and part.get("type") == "text" for part in content
        ):
            return False
    return True


def _post(client: httpx.Client, path: str, body: dict[str, Any], deadline: float) -> dict[str, Any]:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    with client.stream("POST", path, json=body, timeout=remaining) as response:
        response.raise_for_status()
        # The socket timeout covers inactivity. Also bound a trickling response.
        data = bytearray()
        for chunk in response.iter_bytes():
            if time.monotonic() >= deadline:
                raise TimeoutError
            data.extend(chunk)
    return json.loads(data)


def count_prompt_tokens(
    provider: BaseProvider, model: ModelProfile, *, messages: list[dict[str, Any]],
    tool_schemas: list[dict[str, Any]] | None,
) -> int | None:
    if not isinstance(provider, OpenAICompatProvider) or provider.server != "llama.cpp":
        return None
    if provider.config.locality != "local":
        return None
    root = httpx.URL(provider._root)
    if root.scheme not in {"http", "https"} or root.query or root.fragment:
        return None
    if root.host != "localhost":
        try:
            if not ipaddress.ip_address(root.host).is_loopback:
                return None
        except ValueError:
            return None

    payload, _ = provider._build_payload(
        model=model, messages=messages, stream=True, temperature=None, max_tokens=None,
        reasoning_effort=model.reasoning_effort, tool_schemas=tool_schemas,
    )
    # Check the wire messages, including any provider extra_body override.
    if not _text_only(payload["messages"]):
        return None
    deadline = time.monotonic() + _TIMEOUT_SECONDS
    with httpx.Client(
        base_url=root, headers=provider._headers(), trust_env=False, follow_redirects=False,
    ) as client:
        rendered = _post(client, "apply-template", payload, deadline)
        prompt = rendered.get("prompt")
        if not isinstance(prompt, str):
            return None
        # llama.cpp tokenizes a rendered text completion with (true, true):
        # the vocabulary controls BOS/EOS insertion and template markers parse as tokens.
        tokenize_body = {
            "model": payload["model"],
            "content": prompt,
            "add_special": True,
            "parse_special": True,
        }
        tokenized = _post(client, "tokenize", tokenize_body, deadline)
    tokens = tokenized.get("tokens")
    if not isinstance(tokens, list) or not all(type(t) is int and t >= 0 for t in tokens):
        return None
    return len(tokens)
