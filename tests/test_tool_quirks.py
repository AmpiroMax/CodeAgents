"""Gemma 4 can address a read range or a unique substring with flat arguments."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from codeagents.core.config import ModelProfile, ProviderConfig
from codeagents.core.runtime.providers.ollama import OllamaNativeProvider
from codeagents.core.runtime.providers.tool_quirks import adapt_tool_schemas, is_gemma4
from codeagents.tools._native_specs import NATIVE_TOOL_SPECS


def _schema(name: str) -> dict[str, Any]:
    spec = next(s for s in NATIVE_TOOL_SPECS if s.name == name)
    props = {p.name: {"type": p.type, "description": p.description} for p in spec.params}
    required = [p.name for p in spec.params if p.required]
    return {"type": "function", "function": {"name": name, "description": spec.description,
            "parameters": {"type": "object", "properties": props, "required": required}}}


def test_gemma4_gets_edit_file_without_the_edits_array() -> None:
    schemas = [_schema("edit_file"), _schema("read_file")]
    original = deepcopy(schemas)
    adapted = adapt_tool_schemas("gemma4:31b", schemas)
    edit = adapted[0]["function"]
    assert set(edit["parameters"]["properties"]) == {"path", "selection_id", "old_text", "new_text"}
    assert edit["parameters"]["required"] == ["path", "new_text"]
    assert "for_edit=true" in edit["description"] and "selection_id" in edit["description"]
    assert "old_text" in edit["description"] and "edits" not in edit["description"]
    assert adapted[1] == schemas[1]
    # The original schemas (shared by every request) are untouched.
    assert schemas == original


def test_legacy_gemma4_catalog_requires_old_text() -> None:
    schema = _schema("edit_file")
    del schema["function"]["parameters"]["properties"]["selection_id"]
    edit = adapt_tool_schemas("gemma4:31b", [schema])[0]["function"]
    assert edit["parameters"]["required"] == ["path", "old_text", "new_text"]
    assert "selection_id" not in edit["description"]


def test_other_models_keep_the_schema() -> None:
    schemas = [_schema("edit_file")]
    for name in ("qwen3.8:27b-mlx", "gemma3:12b", "gpt-oss:20b"):
        assert adapt_tool_schemas(name, schemas) is schemas
    assert is_gemma4("gemma4:e4b-mlx-bf16") and is_gemma4("library/gemma4:31b")


def test_native_payload_for_gemma4_uses_the_flat_edit_file(monkeypatch) -> None:
    from codeagents.core.budget.params import ModelParams
    from codeagents.core.runtime.providers import ollama as ollama_mod

    monkeypatch.setattr(ollama_mod, "load_params", lambda *_a, **_k: ModelParams(num_ctx=8192))
    provider = OllamaNativeProvider(ProviderConfig(id="p", kind="ollama", base_url="http://127.0.0.1:9"))
    monkeypatch.setattr(provider, "_think", lambda *_args, **_kwargs: None)
    profile = ModelProfile(key="general", name="gemma4:31b", role="general", context_tokens=8192, temperature=1.0)
    payload = provider._build_payload(
        model=profile, messages=[{"role": "user", "content": "x"}], temperature=None,
        max_tokens=None, reasoning_effort=None, tool_schemas=[_schema("edit_file")],
    )
    params = payload["tools"][0]["function"]["parameters"]
    assert set(params["properties"]) == {"path", "selection_id", "old_text", "new_text"}
    assert params["required"] == ["path", "new_text"]
    json.dumps(payload)  # still serialisable
