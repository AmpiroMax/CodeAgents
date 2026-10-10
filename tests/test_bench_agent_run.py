"""One attempt through the real agent loop, with a scripted model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from codeagents.bench.agent_run import AttemptRun, MeteredRuntime, ScriptedRuntime, run_agent
from codeagents.bench.tasks import load_tasks


@pytest.fixture(autouse=True)
def _isolated_state(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    monkeypatch.setenv("CODEAGENTS_DISABLE_MCP", "1")


class _Inner:
    def __init__(self) -> None:
        self.kwargs: list[dict[str, Any]] = []

    def chat_stream(self, **kwargs: Any):
        self.kwargs.append(kwargs)
        yield {"type": "delta", "content": "hi"}
        yield {"type": "context_usage", "completion_tokens": 50}

    def loaded_context_length(self, model: Any) -> int:
        return 4096


def test_metered_runtime_forces_temperature_and_counts_tokens(monkeypatch) -> None:
    ticks = iter([10.0, 12.0])
    monkeypatch.setattr("codeagents.bench.agent_run.time.monotonic", lambda: next(ticks))
    inner = _Inner()
    metered = MeteredRuntime(inner, temperature=0.7)
    assert list(metered.chat_stream(model="m", messages=[])) == [
        {"type": "delta", "content": "hi"},
        {"type": "context_usage", "completion_tokens": 50},
    ]
    assert inner.kwargs[0]["temperature"] == 0.7
    assert metered.tokens_per_sec == 25.0
    # Everything else passes through to the wrapped runtime.
    assert metered.loaded_context_length("m") == 4096


def test_metered_runtime_keeps_an_explicit_temperature() -> None:
    inner = _Inner()
    list(MeteredRuntime(inner, temperature=0.7).chat_stream(model="m", temperature=0.0))
    assert inner.kwargs[0]["temperature"] == 0.0
    assert MeteredRuntime(inner).tokens_per_sec is None


def test_scripted_runtime_plays_turns_then_finishes() -> None:
    runtime = ScriptedRuntime([{"tool": "ls", "arguments": {"path": "."}}, {"text": "done"}])
    first = list(runtime.chat_stream())
    assert first[0] == {"type": "tool_call", "name": "ls", "arguments": '{"path": "."}'}
    assert list(runtime.chat_stream())[0] == {"type": "delta", "content": "done"}
    assert list(runtime.chat_stream())[0]["type"] == "delta"


def test_run_agent_with_the_fake_model_fixes_the_bug(tmp_path: Path) -> None:
    (task,) = load_tasks(only=["bugfix"])
    ws = task.prepare_workspace(tmp_path / "workspace")
    run = run_agent(task, "fake", workspace=ws, run_dir=tmp_path)
    assert run.stop_reason == "completed" and not run.error
    assert run.tool_counts == {"edit_file": 2} and run.tool_errors == 0
    assert "median" in run.final_text
    assert "ordered[mid - 1] + ordered[mid]" in (ws / "textstats" / "stats.py").read_text()
    saved = AttemptRun.from_dict(json.loads((tmp_path / "run.json").read_text()))
    assert saved == run
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [e["name"] for e in events if e["type"] == "tool_call"] == ["edit_file", "edit_file"]


def test_run_agent_stops_at_the_tool_budget(tmp_path: Path) -> None:
    (task,) = load_tasks(only=["loop_trap"])
    ws = task.prepare_workspace(tmp_path / "workspace")
    reads = [{"tool": "read_file", "arguments": {"path": "config/service.toml"}}] * 10

    run = run_agent(
        task,
        "scripted",
        workspace=ws,
        run_dir=tmp_path,
        max_tool_calls=3,
        temperature=0.7,
        runtime_factory=lambda inner: ScriptedRuntime(reads),
    )
    assert run.stop_reason == "tool_limit" and run.tool_calls == 3
    assert run.temperature == 0.7
