"""System prompt resolver.

Each mode owns one JSON file at ``registry/prompts/modes/<mode>.json``::

    {
      "default": "<full system prompt for this mode>",
      "models": {
        "qwen3.6":   "<a few model-specific lines>",
        "qwen3.6:27b": "<more specific lines for one tag>"
      }
    }

Per-model entries are appendices, not copies of the prompt: the resolved
system message is ``default`` plus a ``## Model profile`` section holding
the first non-empty match of

  1. ``models[<exact name with tag>]``
  2. ``models[<family>]`` — family is the part of the name before ``':'``
  3. The repository basename, then its longest configured hyphen-delimited
     family (e.g. ``org/Qwen3.6-35B-A3B:latest`` matches ``qwen3.6``).

and just ``default`` when no entry matches.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from codeagents.core.config import PROJECT_ROOT

_PROMPTS_DIR = PROJECT_ROOT / "registry" / "prompts" / "modes"
MODEL_PROFILE_HEADING = "## Model profile"


def _prompts_dir() -> Path:
    raw = os.environ.get("CODEAGENTS_PROMPTS_DIR", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return _PROMPTS_DIR


@lru_cache(maxsize=8)
def _load_mode_file(mode: str) -> dict[str, Any]:
    path = _prompts_dir() / f"{mode}.json"
    if not path.exists():
        return {"default": "", "models": {}}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"default": "", "models": {}}
    if not isinstance(raw, dict):
        return {"default": "", "models": {}}
    raw.setdefault("default", "")
    raw.setdefault("models", {})
    if not isinstance(raw["models"], dict):
        raw["models"] = {}
    if not isinstance(raw["default"], str):
        raw["default"] = ""
    return raw


def reload_prompts() -> None:
    """Drop the cache so the next lookup re-reads the JSON files."""
    _load_mode_file.cache_clear()


def _family(model_name: str) -> str:
    """``qwen3-coder:480b`` → ``qwen3-coder``."""
    return (model_name or "").split(":", 1)[0].strip().lower()


def _mode_key(mode: str | None) -> str:
    from codeagents.core.modes import normalize_mode

    return normalize_mode(mode, fallback="agent")


def _model_appendix(data: dict[str, Any], model: str | None) -> str:
    """The ``models`` entry for the exact name, else for its family."""
    models = data.get("models") or {}
    name = (model or "").strip()
    for key in (name, _family(name)):
        value = models.get(key) if key else None
        if isinstance(value, str) and value.strip():
            return value.strip()
    basename = _family(name.rsplit("/", 1)[-1])
    while basename:
        value = models.get(basename)
        if isinstance(value, str) and value.strip():
            return value.strip()
        basename = basename.rpartition("-")[0]
    return ""


def resolve_prompt(mode: str, model: str | None, *, permission_level: str = "default") -> str:
    """Return the full system prompt for ``mode`` and ``model``.

    ``mode`` defaults to ``'agent'`` if empty/unknown.
    """
    data = _load_mode_file(_mode_key(mode))
    default = data.get("default") or ""
    permissions = data.get("permissions")
    if isinstance(permissions, dict) and isinstance(instruction := permissions.get(permission_level), str):
        default = f"{default}\n\n{instruction}" if default else instruction
    addendum = system_prompt_addendum(model, mode)
    if not addendum:
        return default
    return f"{default}\n\n{addendum}" if default.strip() else addendum


def system_prompt_addendum(model_name: str | None, mode: str) -> str:
    """Return the ``## Model profile`` section for ``model_name`` in ``mode``.

    This is what :func:`resolve_prompt` appends to the mode's ``default``;
    empty when the mode file has no entry for the model or its family.
    """
    appendix = _model_appendix(_load_mode_file(_mode_key(mode)), model_name)
    return f"{MODEL_PROFILE_HEADING}\n{appendix}" if appendix else ""


__all__ = ["resolve_prompt", "reload_prompts", "system_prompt_addendum"]
