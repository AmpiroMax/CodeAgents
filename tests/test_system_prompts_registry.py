"""Tests for the per-mode system-prompt registry.

Each mode owns its own JSON file at ``registry/prompts/modes/<mode>.json``
with a ``default`` string and a ``models`` map. ``resolve_prompt(mode, model)``
returns the FULL system message: the default plus, when the model (or its
family) has an entry, a ``## Model profile`` section with that appendix.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from codeagents.core.modes.prompts import (
    MODEL_PROFILE_HEADING,
    reload_prompts,
    resolve_prompt,
    system_prompt_addendum,
)

_SHIPPED_FAMILIES = ("qwen3.6", "qwen3.8", "qwen2.5-coder", "gpt-oss", "gemma4")
# Profiles for families with no configured model were dropped.
_DROPPED_FAMILIES = (
    "deepseek-coder", "llama3.1", "mistral", "phi", "granite4", "nemotron3", "qwen3-coder",
)


@pytest.fixture(autouse=True)
def _fresh_prompt_cache():
    # The loader caches per mode; don't leak a tmp prompts dir into other tests.
    reload_prompts()
    yield
    reload_prompts()


def _write_mode(dir_: Path, mode: str, default: str, models: dict[str, str]) -> None:
    (dir_ / f"{mode}.json").write_text(
        json.dumps({"default": default, "models": models}),
        encoding="utf-8",
    )


def _patch_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CODEAGENTS_PROMPTS_DIR", str(tmp_path))
    reload_prompts()
    return tmp_path


def test_exact_model_wins_over_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_dir(tmp_path, monkeypatch)
    _write_mode(
        tmp_path,
        "agent",
        default="DEF-AGENT",
        models={
            "qwen3.6:27b-coding-nvfp4": "EXACT-AGENT",
            "qwen3.6": "FAM-AGENT",
        },
    )
    assert resolve_prompt("agent", "qwen3.6:27b-coding-nvfp4") == (
        "DEF-AGENT\n\n## Model profile\nEXACT-AGENT"
    )


def test_family_fallback_then_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_dir(tmp_path, monkeypatch)
    _write_mode(
        tmp_path, "agent",
        default="DEF-AGENT",
        models={"qwen3.6": "FAM-AGENT"},
    )
    _write_mode(tmp_path, "plan", default="DEF-PLAN", models={})

    assert resolve_prompt("agent", "qwen3.6:27b-coding-nvfp4") == (
        "DEF-AGENT\n\n## Model profile\nFAM-AGENT"
    )
    assert resolve_prompt("plan", "qwen3.6:27b-coding-nvfp4") == "DEF-PLAN"
    assert system_prompt_addendum("qwen3.6:27b-coding-nvfp4", "agent") == (
        "## Model profile\nFAM-AGENT"
    )
    assert system_prompt_addendum("qwen3.6:27b-coding-nvfp4", "plan") == ""


def test_quantized_repository_uses_most_specific_family(tmp_path, monkeypatch):
    _patch_dir(tmp_path, monkeypatch)
    _write_mode(tmp_path, "agent", default="DEF", models={
        "qwen3.6": "FAMILY", "qwen3.6-35b": "SIZE",
        "org/Qwen3.6-35B-A3B:q4": "EXACT",
    })
    assert system_prompt_addendum("org/Qwen3.6-35B-A3B:q4", "agent").endswith("EXACT")
    assert system_prompt_addendum("org/Qwen3.6-35B-A3B:latest", "agent").endswith("SIZE")
    assert system_prompt_addendum("org/Qwen3.6-27B:q4", "agent").endswith("FAMILY")
    assert system_prompt_addendum("org/Qwen3.60-35B:q4", "agent") == ""


def test_unknown_model_falls_to_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_dir(tmp_path, monkeypatch)
    _write_mode(tmp_path, "agent", default="ONLY-DEF", models={})
    assert resolve_prompt("agent", "unheard-model:7b") == "ONLY-DEF"


def test_missing_dir_returns_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEAGENTS_PROMPTS_DIR", str(tmp_path / "nope"))
    reload_prompts()
    assert resolve_prompt("agent", "anything") == ""


def test_unknown_mode_falls_back_to_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_dir(tmp_path, monkeypatch)
    _write_mode(tmp_path, "agent", default="AGENT-DEF", models={})
    assert resolve_prompt("totally-bogus", "anything") == "AGENT-DEF"


def test_real_registry_has_default_for_every_mode() -> None:
    """The shipped per-mode JSONs must each ship a non-empty ``default``."""
    reload_prompts()
    for mode in ("agent", "plan", "ask"):
        prompt = resolve_prompt(mode, "totally-unknown-model:1b")
        assert prompt and isinstance(prompt, str), f"{mode}: empty default"


def test_real_registry_has_known_model_entries() -> None:
    """Per-model entries shipped in agent.json/plan.json/ask.json are
    appended to the default under a ``## Model profile`` heading."""
    for mode in ("agent", "plan", "ask"):
        default = resolve_prompt(mode, "totally-unknown-model:1b")
        for fam in _SHIPPED_FAMILIES:
            prompt = resolve_prompt(mode, f"{fam}:27b")
            assert prompt.startswith(default + "\n\n" + MODEL_PROFILE_HEADING + "\n"), (fam, mode)
            assert len(prompt) > len(default) + len(MODEL_PROFILE_HEADING) + 2, (fam, mode)
        for fam in _DROPPED_FAMILIES:
            assert resolve_prompt(mode, f"{fam}:7b") == default, (fam, mode)


def test_real_registry_entries_are_appendices_not_copies() -> None:
    root = Path(__file__).resolve().parents[1] / "registry" / "prompts" / "modes"
    for path in sorted(root.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for name, appendix in (data.get("models") or {}).items():
            assert MODEL_PROFILE_HEADING not in appendix, (path.name, name)
            assert "You are CodeAgents" not in appendix, (path.name, name)
            assert len(appendix) < 600, f"{path.name}:{name} looks like a full prompt copy"


def test_gemma4_edits_with_old_text_not_the_edits_array() -> None:
    """Ollama's gemma4 parser failed on all 12 of gemma's edit_file calls
    with an ``edits`` array on 2026-10-10..13 ("gemma4 tool call parsing
    failed": ``old_lines":[...]``); each was dropped as an empty turn, and
    bugfix ended with no fix. Flat old_text/new_text strings parse."""
    reload_prompts()
    prompt = resolve_prompt("agent", "gemma4:31b")
    default, gemma = prompt.split(MODEL_PROFILE_HEADING, 1)
    assert all(word in default for word in ("for_edit=true", "selection_id", "new_text"))
    assert "selection_id" in gemma and "old_text" in gemma
    assert "do not use the edits array" in prompt


def test_agent_permission_instruction_matches_selected_grant() -> None:

    assert "ask_user_reason" in resolve_prompt("agent", "sage")
    full = resolve_prompt("agent", "sage", permission_level="full_access")
    assert "ask_user_reason" not in full
    assert "Use the Trash tool" in full
    assert "before each call" in resolve_prompt("agent", "sage", permission_level="minimal")
