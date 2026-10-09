"""Test doubles for the Sessions API v2 tests (never talks to an LLM).

``FakeAgent`` mimics the slice of ``AgentCore`` the run manager uses:
``workspace`` and ``complete_chat_stream(chat, task=...)``. What a turn
yields is scripted per test with a generator function.
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from codeagents.core.routing import ConfirmationDecision, _PENDING_DECISIONS
from codeagents.core.schemas import Chat
from codeagents.core.stream_events import (
    StreamDeltaEvent,
    StreamDoneEvent,
    StreamModelInfoEvent,
    StreamToolPendingEvent,
    StreamToolResultEvent,
)
from codeagents.core.workspace import Workspace
from codeagents.stores.chat import ChatStore
from codeagents.surfaces.http.runs import AgentPool, EventBus, RunManager

Script = Callable[["FakeAgent", Chat, str], Iterator[Any]]


def say(text: str = "Hello", model: str = "fake-model") -> Script:
    def _script(agent: "FakeAgent", chat: Chat, task: str) -> Iterator[Any]:
        yield StreamModelInfoEvent(model=model)
        for part in (text[: len(text) // 2], text[len(text) // 2 :]):
            yield StreamDeltaEvent(content=part)
        yield StreamDoneEvent(model=model)

    return _script


class Gate:
    """A script that streams one delta, then blocks until released."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.reached = threading.Event()
        self.closed = threading.Event()  # GeneratorExit / finally ran

    def script(self, agent: "FakeAgent", chat: Chat, task: str) -> Iterator[Any]:
        try:
            yield StreamModelInfoEvent(model="fake-model")
            yield StreamDeltaEvent(content="working")
            self.reached.set()
            self.release.wait(10)
            yield StreamDeltaEvent(content=" more")
            yield StreamDeltaEvent(content=" and more")
            yield StreamDoneEvent(model="fake-model")
        finally:
            self.closed.set()


class Approval:
    """A script that asks for a tool approval exactly like the agent loop."""

    def __init__(self) -> None:
        self.decision: ConfirmationDecision | None = None
        self.pending = threading.Event()

    def script(self, agent: "FakeAgent", chat: Chat, task: str) -> Iterator[Any]:
        yield StreamModelInfoEvent(model="fake-model")
        decision_id = uuid.uuid4().hex
        q: queue.Queue = queue.Queue(maxsize=1)
        _PENDING_DECISIONS[decision_id] = q
        yield StreamToolPendingEvent(
            decision_id=decision_id, name="bash", arguments='{"command": "ls"}'
        )
        self.pending.set()
        try:
            self.decision = q.get(timeout=10)
        finally:
            _PENDING_DECISIONS.pop(decision_id, None)
        status = "ok" if self.decision.approved else "rejected_by_user"
        yield StreamToolResultEvent(name="bash", result=f'{{"status": "{status}"}}')
        yield StreamDeltaEvent(content="after tool")
        yield StreamDoneEvent(model="fake-model")


def boom(agent: "FakeAgent", chat: Chat, task: str) -> Iterator[Any]:
    yield StreamModelInfoEvent(model="fake-model")
    raise RuntimeError("model exploded")


class FakeAgent:
    def __init__(self, root: Path, script: Script) -> None:
        self.workspace = Workspace.from_path(root)
        self.script = script
        self.calls: list[tuple[Chat, str]] = []

    def complete_chat_stream(self, chat: Chat, *, task: str | None = "general") -> Iterator[Any]:
        self.workspace.chat_id = chat.id
        self.calls.append((chat, str(task)))
        yield from self.script(self, chat, str(task))

    def shutdown(self) -> None:
        pass


class FakeFactory:
    """Builds FakeAgents; ``script`` can be swapped between runs."""

    def __init__(self, script: Script | None = None) -> None:
        self.script: Script = script or say()
        self.agents: list[FakeAgent] = []

    def __call__(self, root: Path) -> FakeAgent:
        agent = FakeAgent(root, lambda a, c, t: self.script(a, c, t))
        self.agents.append(agent)
        return agent


def make_manager(
    tmp_path: Path,
    factory: FakeFactory,
    *,
    projects: Any | None = None,
    max_events: int = 20_000,
    max_idle_buffers: int = 32,
) -> RunManager:
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    return RunManager(
        chat_store=ChatStore(root=tmp_path / "chats"),
        default_workspace=workspace,
        projects=projects,
        agent_pool=AgentPool(factory=factory),
        bus=EventBus(),
        indexer=None,  # never embed (would call the local model runtime)
        max_events=max_events,
        max_idle_buffers=max_idle_buffers,
        flush_interval=0.05,
    )


def collect(manager: RunManager, chat_id: str, after: int = 0, timeout: float = 10.0) -> list[dict]:
    """Drain ``iter_events`` on a thread so a hang fails instead of blocking."""
    out: list[dict] = []
    done = threading.Event()

    def _run() -> None:
        for event in manager.iter_events(chat_id, after, poll=0.05):
            out.append(event)
        done.set()

    threading.Thread(target=_run, daemon=True).start()
    assert done.wait(timeout), f"event stream did not finish; got {out}"
    return out


def wait_for(predicate: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met in time")
