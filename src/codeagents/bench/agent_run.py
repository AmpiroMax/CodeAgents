"""Run one task attempt through the real agent loop, in this process.

The loop is :meth:`AgentCore.complete_chat_stream` with every tool
confirmation auto-approved (the nightly runner puts the whole process under
``sandbox-exec``, see :mod:`codeagents.bench.nightly`). The run stops when the
model finishes, or at the task's tool-call or wall-clock budget. Adapted from
``scripts/agent_bench.py``; on top of it this measures decode speed
(tokens/sec) and can force a sampling temperature (best-of-n).

Outputs in ``run_dir``: ``events.jsonl`` (compact transcript) and
``run.json`` (:class:`AttemptRun`).
"""

from __future__ import annotations

import json
import queue
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from codeagents.bench.environment import is_fake_model
from codeagents.bench.tasks import TaskSpec

# Read-like tool arguments are kept whole so the loop grader can parse them.
_FULL_ARGUMENT_TOOLS = {"read_file", "read_pdf", "web_fetch", "web_search", "bash", "ls", "grep"}


@dataclass
class AttemptRun:
    task: str
    model: str
    attempt: int = 1
    temperature: float | None = None
    stop_reason: str = ""
    wall_seconds: float = 0.0
    tool_calls: int = 0
    tool_counts: dict[str, int] = field(default_factory=dict)
    tool_errors: int = 0
    llm_requests: int = 0
    max_prompt_tokens: int = 0
    completion_tokens: int = 0
    generation_seconds: float = 0.0
    tokens_per_sec: float | None = None
    runtime_errors: int = 0
    final_text: str = ""
    # Set when the harness itself failed (crash, killed), not the model.
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AttemptRun":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


class MeteredRuntime:
    """Wraps the agent's runtime: forces a sampling temperature and times
    every streamed generation (first token → end of stream) for tokens/sec."""

    def __init__(self, inner: Any, *, temperature: float | None = None) -> None:
        self._inner = inner
        self.temperature = temperature
        self.completion_tokens = 0
        self.generation_seconds = 0.0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def chat_stream(self, *args: Any, **kwargs: Any) -> Iterator[dict[str, Any]]:
        if self.temperature is not None and kwargs.get("temperature") is None:
            kwargs["temperature"] = self.temperature
        first: float | None = None
        tokens = 0
        for event in self._inner.chat_stream(*args, **kwargs):
            etype = event.get("type")
            if first is None and etype in {"delta", "thinking", "tool_call_start", "tool_call"}:
                first = time.monotonic()
            if etype == "context_usage":
                tokens = int(event.get("completion_tokens") or 0)
            yield event
        if tokens and first is not None:
            self.completion_tokens += tokens
            self.generation_seconds += max(time.monotonic() - first, 1e-3)

    @property
    def tokens_per_sec(self) -> float | None:
        if not self.completion_tokens or not self.generation_seconds:
            return None
        return round(self.completion_tokens / self.generation_seconds, 1)


class ScriptedRuntime:
    """Model stand-in for ``--models fake`` dry runs and tests: plays the
    task's ``[[fake.turns]]`` (a tool call or a final text each)."""

    def __init__(self, turns: Sequence[dict[str, Any]], *, tokens_per_turn: int = 40) -> None:
        self.turns = list(turns) or [{"text": "Dry run: no model was called."}]
        self.tokens_per_turn = tokens_per_turn
        self._next = 0

    def chat_stream(self, *, model: Any = None, messages: Any = None, **_: Any) -> Iterator[dict[str, Any]]:
        turn = self.turns[self._next] if self._next < len(self.turns) else {"text": "Done."}
        self._next += 1
        if "tool" in turn:
            yield {
                "type": "tool_call",
                "name": str(turn["tool"]),
                "arguments": json.dumps(turn.get("arguments", {}), ensure_ascii=False),
            }
        else:
            yield {"type": "delta", "content": str(turn.get("text", ""))}
        yield {
            "type": "context_usage",
            "prompt_tokens": 1000,
            "completion_tokens": self.tokens_per_turn,
            "total_tokens": 1000 + self.tokens_per_turn,
            "context_window": 32768,
        }

    def chat(self, *, model: Any = None, chat: Any = None, **_: Any) -> str:
        return "Dry run."

    def context_window_hint(self, model: Any) -> int:
        return 32768

    def loaded_context_length(self, model: Any) -> int:
        return 0

    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        raise RuntimeError("no embeddings in a dry run")


def ollama_stop(model: str) -> None:
    """Abort an in-flight generation so the next run gets the GPU."""
    if is_fake_model(model):
        return
    try:
        subprocess.run(["ollama", "stop", model], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        pass


def run_agent(
    task: TaskSpec,
    model: str,
    *,
    workspace: Path,
    run_dir: Path,
    attempt: int = 1,
    temperature: float | None = None,
    max_minutes: float | None = None,
    max_tool_calls: int | None = None,
    runtime_factory: Callable[[Any], Any] | None = None,
) -> AttemptRun:
    """One attempt of ``task`` with ``model`` in an already prepared
    ``workspace``. ``runtime_factory`` replaces the model runtime (dry runs,
    tests); by default a ``fake`` model plays the task's scripted turns."""
    from codeagents.core.orchestrator import AgentCore
    from codeagents.core.routing import submit_confirmation
    from codeagents.core.schemas import Chat, TextContent, UserMessage
    from codeagents.core.stream_events import stream_event_to_json
    from codeagents.core.workspace import Workspace

    run_dir.mkdir(parents=True, exist_ok=True)
    max_minutes = task.max_minutes if max_minutes is None else max_minutes
    max_tool_calls = task.max_tool_calls if max_tool_calls is None else max_tool_calls
    result = AttemptRun(task=task.id, model=model, attempt=attempt, temperature=temperature)

    agent = AgentCore(workspace=Workspace.from_path(workspace))
    inner = agent.runtime
    if runtime_factory is not None:
        inner = runtime_factory(inner)
    elif is_fake_model(model):
        inner = ScriptedRuntime(task.fake_turns)
    metered = MeteredRuntime(inner, temperature=temperature)
    agent.runtime = metered
    chat = Chat(
        id=f"bench-{task.id}-{slug(model)}-{attempt}"[:64].replace(".", "-"),
        messages=[UserMessage(index=0, content=[TextContent(text=task.prompt)])],
        meta={"mode": task.mode},
    )
    events_q: queue.Queue = queue.Queue(maxsize=10_000)
    stop_flag = threading.Event()
    # Sub-agents and long tool calls check this between steps.
    agent.should_stop = stop_flag.is_set

    def worker() -> None:
        gen = agent.complete_chat_stream(chat, task=model)
        try:
            for event in gen:
                if stop_flag.is_set():
                    break
                row = stream_event_to_json(event)
                if row.get("type") == "tool_pending":
                    submit_confirmation(str(row.get("decision_id", "")), True)
                events_q.put(row)
        except Exception as exc:  # surface crashes in the transcript
            events_q.put({"type": "error", "message": f"harness crash: {exc!r}"})
        finally:
            gen.close()
            events_q.put({"type": "__end__"})

    started = time.monotonic()
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    deadline = started + max_minutes * 60
    text_buf: list[str] = []
    last_text = ""
    with (run_dir / "events.jsonl").open("w", encoding="utf-8") as log:

        def emit(row: dict[str, Any]) -> None:
            log.write(json.dumps({"t": round(time.monotonic() - started, 1), **row}, ensure_ascii=False) + "\n")
            log.flush()

        def flush_text() -> None:
            nonlocal last_text
            if text_buf:
                last_text = "".join(text_buf)
                emit({"type": "text", "content": last_text[-4000:]})
                text_buf.clear()

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                result.stop_reason = "time_limit"
                break
            try:
                row = events_q.get(timeout=min(remaining, 30))
            except queue.Empty:
                continue
            etype = row.get("type")
            if etype == "__end__":
                result.stop_reason = result.stop_reason or "ended"
                break
            if etype == "delta":
                text_buf.append(str(row.get("content", "")))
                continue
            if etype in ("thinking", "tool_call_start", "tool_call_delta"):
                continue
            flush_text()
            if etype == "tool_call":
                result.tool_calls += 1
                name = str(row.get("name", ""))
                result.tool_counts[name] = result.tool_counts.get(name, 0) + 1
                limit = 4000 if name in _FULL_ARGUMENT_TOOLS else 1500
                emit({"type": "tool_call", "name": name, "arguments": str(row.get("arguments", ""))[:limit]})
            elif etype == "tool_result":
                res = str(row.get("result", ""))
                if '"error"' in res[:200]:
                    result.tool_errors += 1
                emit({"type": "tool_result", "name": row.get("name"), "result": res[:1500]})
                if result.tool_calls >= max_tool_calls:
                    result.stop_reason = "tool_limit"
                    break
            elif etype == "context_usage":
                result.llm_requests += 1
                result.max_prompt_tokens = max(result.max_prompt_tokens, int(row.get("prompt_tokens", 0) or 0))
                result.completion_tokens += int(row.get("completion_tokens", 0) or 0)
                emit(row)
            elif etype == "done":
                result.stop_reason = str(row.get("stop_reason", "completed"))
                emit(row)
            elif etype == "error":
                result.runtime_errors += 1
                message = str(row.get("message", ""))
                if message.startswith("harness crash"):
                    result.error = message[:500]
                emit(row)
            else:
                emit(row)
        flush_text()

    stop_flag.set()
    result.wall_seconds = round(time.monotonic() - started, 1)
    if thread.is_alive():
        ollama_stop(model)
        thread.join(timeout=120)
    result.final_text = last_text[-3000:]
    result.generation_seconds = round(metered.generation_seconds, 1)
    result.tokens_per_sec = metered.tokens_per_sec
    (run_dir / "run.json").write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    agent.shutdown()
    return result
