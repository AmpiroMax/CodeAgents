"""Honest context size: one window per model, output reserve, native Ollama default."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

import pytest

from codeagents.core.budget import params as params_mod
from codeagents.core.budget.params import (
    DEFAULT_LOCAL_NUM_CTX,
    MAX_DEFAULT_OUTPUT_RESERVE,
    MIN_OUTPUT_TOKENS,
    configured_num_ctx,
    context_window_for,
    output_reserve,
    output_room,
    prompt_budget,
)
from codeagents.core.config import load_app_config
from codeagents.core.orchestrator import (
    ELIDE_FRACTION,
    TOOL_RESULT_MAX_CHARS,
    AgentCore,
    tool_result_max_chars,
)
from codeagents.core.runtime.providers import RoutedRuntime
from codeagents.core.runtime.providers.ollama import OllamaNativeProvider
from codeagents.core.schemas import Chat, TextContent, UserMessage


@pytest.fixture
def params_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point registry/model_params at a temp dir."""
    d = tmp_path / "model_params"
    d.mkdir()
    monkeypatch.setattr(params_mod, "PARAMS_DIR", d)
    return d


def _write_params(d: Path, name: str, num_ctx: int, extra: str = "") -> None:
    fname = name.replace(":", "-").replace("/", "_") + ".toml"
    (d / fname).write_text(f"[generation]\nnum_ctx = {num_ctx}\n{extra}", encoding="utf-8")


# ── budget math ─────────────────────────────────────────────────────────


def test_output_reserve_and_prompt_budget() -> None:
    # A quarter of the window, never more than the per-turn output cap.
    assert output_reserve(32768) == 8192
    assert prompt_budget(32768) == 24576
    assert output_reserve(65536) == MAX_DEFAULT_OUTPUT_RESERVE
    assert output_reserve(1_000_000) == MAX_DEFAULT_OUTPUT_RESERVE
    assert output_reserve(32768, output_cap=2048) == 2048
    assert output_reserve(0) == 0 and prompt_budget(0) == 0


def test_output_room_keeps_prompt_plus_reply_inside_the_window() -> None:
    # Small prompt: the per-turn cap is the limit.
    assert output_room(65536, 10_000) == -1
    assert output_room(32768, 40_000, 256) == 256
    assert output_room(65536, 10_000, 16384) == MAX_DEFAULT_OUTPUT_RESERVE
    # Big prompt: the reply gets what is left minus a 5% safety margin.
    room = output_room(32768, 24_000, 16384)
    assert room == 32768 - 24_000 - int(32768 * 0.05)
    assert 24_000 + room < 32768
    # Overfull prompt: still ask for a minimal reply rather than zero.
    assert output_room(32768, 40_000, 16384) == MIN_OUTPUT_TOKENS


def test_tool_result_cap_scales_with_the_window() -> None:
    assert tool_result_max_chars(0) == TOOL_RESULT_MAX_CHARS
    assert tool_result_max_chars(8192) == 3072
    assert tool_result_max_chars(16384) == 6144
    assert tool_result_max_chars(32768) == 12288
    assert tool_result_max_chars(65536) == 24576
    assert tool_result_max_chars(1_000_000) == 48_000


# ── one source of truth ─────────────────────────────────────────────────


def test_context_window_for_reads_params_then_capped_family_default(params_dir: Path) -> None:
    _write_params(params_dir, "gemma4:31b", 65536)
    assert configured_num_ctx("gemma4:31b") == 65536
    assert context_window_for("gemma4:31b") == 65536
    # No file: the family's 128k+ is capped to what a local runtime gets.
    assert configured_num_ctx("qwen3:8b") is None
    assert context_window_for("qwen3:8b") == DEFAULT_LOCAL_NUM_CTX
    assert not list(params_dir.glob("qwen3*"))  # reading never creates files


def test_new_params_files_get_a_memory_safe_window(params_dir: Path) -> None:
    path = params_mod.ensure_params_file("qwen3-coder:30b")
    assert "num_ctx = 32768" in path.read_text(encoding="utf-8")


def test_preset_creation_preserves_a_concurrent_writer(params_dir, monkeypatch):
    def seed_elsewhere(name):
        _write_params(params_dir, name, 12345)
        return DEFAULT_LOCAL_NUM_CTX

    monkeypatch.setattr(params_mod, "_default_num_ctx_for", seed_elsewhere)
    params_mod.ensure_params_file("custom")
    assert configured_num_ctx("custom") == 12345


def test_auto_bumped_windows_are_lowered_but_hand_set_ones_kept(params_dir: Path) -> None:
    bumped = params_dir / "granite4-30b.toml"
    bumped.write_text(
        "[generation]\nnum_ctx = 131072  # auto-bumped from 8192 to family default\n",
        encoding="utf-8",
    )
    params_mod.ensure_for_models(["granite4:30b"])
    assert configured_num_ctx("granite4:30b") == DEFAULT_LOCAL_NUM_CTX
    _write_params(params_dir, "big:1b", 131072)
    params_mod.ensure_for_models(["big:1b"])
    assert configured_num_ctx("big:1b") == 131072
    # A plain 8192 is a deliberate window (FIM, embeddings), never bumped.
    _write_params(params_dir, "qwen2.5-coder:1.5b-base", 8192)
    params_mod.ensure_for_models(["qwen2.5-coder:1.5b-base"])
    assert configured_num_ctx("qwen2.5-coder:1.5b-base") == 8192


def test_local_profiles_take_their_window_from_params(
    tmp_path: Path, params_dir: Path
) -> None:
    _write_params(params_dir, "gemma4:31b", 65536)
    cfg_path = tmp_path / "models.toml"
    cfg_path.write_text(
        textwrap.dedent(
            """
            [runtime]
            base_url = "http://localhost:11434/v1"
            kind = "ollama"
            stall_timeout = 120
            default_model = "general"

            [providers.cloud]
            base_url = "https://api.example.com/v1"

            [models.general]
            name = "gemma4:31b"

            [models.pinned]
            name = "gemma4:31b"
            context_tokens = 8192

            [models.big]
            name = "big-model"
            provider = "cloud"
            context_tokens = 1000000
            """
        ),
        encoding="utf-8",
    )
    cfg = load_app_config(cfg_path)
    assert cfg.models["general"].context_tokens == 65536
    assert cfg.models["pinned"].context_tokens == 8192  # explicit value kept
    assert cfg.models["big"].context_tokens == 1000000
    default = cfg.provider("default")
    assert default.kind == "ollama" and default.stall_timeout == 120
    assert isinstance(RoutedRuntime(cfg).provider_for(cfg.models["general"]), OllamaNativeProvider)


def test_runtime_kind_is_validated(tmp_path: Path) -> None:
    cfg_path = tmp_path / "models.toml"
    cfg_path.write_text(
        '[runtime]\nbase_url = "http://x/v1"\nkind = "grpc"\n[models.general]\nname = "m"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="kind must be"):
        load_app_config(cfg_path)


def test_repo_config_sends_the_window_it_budgets() -> None:
    cfg = load_app_config()
    # The default runtime is native Ollama: /v1 ignores num_ctx.
    assert cfg.provider("default").kind == "ollama"
    for profile in cfg.models.values():
        provider = cfg.provider_for(profile)
        if provider.locality != "local":
            continue
        if provider.kind == "ollama":
            assert profile.context_tokens == context_window_for(profile.name), profile.key
        elif provider.quirks.get("server") == "llama.cpp":
            assert RoutedRuntime(cfg).context_window_hint(profile) == profile.context_tokens, profile.key
    assert cfg.models["general"].context_tokens == 65536  # gemma4:31b, long reads
    assert cfg.models["code"].context_tokens == 32768
    assert cfg.models["reasoning"].context_tokens == 32768  # gpt-oss was 16k


# ── the agent loop ──────────────────────────────────────────────────────


def _agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, turns: list[list[dict[str, Any]]]):
    agent = AgentCore.from_workspace(tmp_path)
    calls: list[dict[str, Any]] = []
    script = iter(turns)

    def fake_stream(*, model, messages, tool_schemas=None, **kwargs: Any):
        calls.append({"messages": json.loads(json.dumps(messages)), **kwargs})
        yield from next(script)
        yield {"type": "done"}

    monkeypatch.setattr(agent.runtime, "chat_stream", fake_stream)
    monkeypatch.setattr(agent.runtime, "loaded_context_length", lambda _m: None)
    monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _m: None)
    return agent, calls


def test_max_tokens_is_lowered_only_when_the_window_is_tight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, calls = _agent(
        tmp_path, monkeypatch, [[{"type": "delta", "content": answer}] for answer in ("a", "b", "c")]
    )
    model_name = agent.router.for_task("general").name
    chat = Chat(messages=[UserMessage(index=0, content=[TextContent(text="hi")])])
    list(agent.complete_chat_stream(chat, task="general"))
    assert "max_tokens" not in calls[0]

    # An unlimited generation stays unlimited even in a small context.
    agent.token_budget.observe_context_window(model_name, 12_000)
    list(agent.complete_chat_stream(chat, task="general"))
    assert "max_tokens" not in calls[1]
    monkeypatch.setattr("codeagents.core.orchestrator.configured_output_cap", lambda _: 32_000)
    list(agent.complete_chat_stream(chat, task="general"))
    assert calls[2]["max_tokens"] == output_room(12_000, agent._last_estimate, 32_000)


def test_compaction_starts_before_the_output_reserve_is_touched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, _calls = _agent(tmp_path, monkeypatch, [])
    model = agent.router.for_task("general")
    agent.token_budget.observe_context_window(model.name, 32768)
    big = " ".join(f"alpha{j}" for j in range(600))  # ~1.2k tokens
    messages: list[dict[str, Any]] = [{"role": "system", "content": "s"}, {"role": "user", "content": "go"}]
    for i in range(16):
        messages.append(
            {"role": "assistant", "tool_calls": [{"id": f"c{i}", "type": "function",
                                                  "function": {"name": "read_file", "arguments": "{}"}}]}
        )
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": big})
    messages.append({"role": "assistant", "content": "ok"})
    before = agent.token_budget.estimate(model=model.name, messages=messages)
    # Below the old trigger (65% of the full window) but above the share of
    # the prompt budget (window minus reserve): elision must already run.
    assert int(prompt_budget(32768) * ELIDE_FRACTION) < before < int(32768 * 0.65)
    fitted, notices = agent._fit_context(messages, tool_schemas=None, model=model, model_name=model.name)
    assert any("elided" in n for n in notices)
    assert agent.token_budget.estimate(model=model.name, messages=fitted) < before


def test_bonsai_budget_counts_replayed_reasoning_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, _ = _agent(tmp_path, monkeypatch, [])
    model = agent.config.models["bonsai25_mtp"]
    raw_count = agent.token_budget.estimate_raw
    messages = [{"role": "assistant", "content": "", "reasoning_content": "partial reasoning " * 50},
                {"role": "user", "content": "change the design"}]
    agent._fit_context(messages, model=model, model_name=model.name, tool_schemas=None)
    assert agent._last_raw_estimate == raw_count(messages=messages, extra_text=messages[0]["reasoning_content"])
