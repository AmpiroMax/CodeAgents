"""Server-owned runs: RunManager with a scripted fake agent (no LLM)."""

from __future__ import annotations

import queue
import threading
from pathlib import Path

import pytest

from codeagents.core.schemas import AssistantMessage, UserMessage
from codeagents.core.sessions import ChatBusyError, with_inbox_message
from codeagents.stores.chat import ChatNotFoundError
from codeagents.stores.projects import ProjectStore

from sessions_fakes import Approval, FakeFactory, Gate, boom, collect, make_manager, say, wait_for


def _types(events: list[dict]) -> list[str]:
    return [e["type"] for e in events]


def test_run_streams_events_with_seq_and_persists(tmp_path: Path) -> None:
    factory = FakeFactory(say("Hello world"))
    manager = make_manager(tmp_path, factory)
    chat = manager.chat_store.create(title="t")

    started = manager.start_run(chat.id, text="hi there", mode="plan", model="qwen-x")
    assert started["chat_id"] == chat.id and started["run_id"].startswith("r_")
    events = collect(manager, chat.id)

    assert _types(events) == ["run_start", "model_info", "delta", "delta", "done", "run_end"]
    assert [e["seq"] for e in events] == list(range(1, 7))
    assert {e["run_id"] for e in events} == {started["run_id"]}
    assert events[0] == {
        "seq": 1,
        "run_id": started["run_id"],
        "type": "run_start",
        "user_text": "hi there",
        "mode": "plan",
        "model": "qwen-x",
    }
    assert events[-1]["status"] == "completed"
    assert manager.status(chat.id) == "idle"

    # The model name is passed as the router task; the mode rides in meta.
    agent_chat, task = factory.agents[0].calls[0]
    assert task == "qwen-x"
    assert agent_chat.meta["mode"] == "plan"

    saved = manager.chat_store.load(chat.id)
    assert isinstance(saved.messages[0], UserMessage)
    assert saved.messages[0].text() == "hi there"
    assert isinstance(saved.messages[1], AssistantMessage)
    assert saved.messages[1].text() == "Hello world"
    assert saved.meta["mode"] == "plan"
    assert saved.meta["last_model"] == "fake-model"
    assert saved.meta["workspace"] == str((tmp_path / "ws").resolve())
    assert saved.meta["cwd"] == str((tmp_path / "ws").resolve())
    assert saved.meta["title"] == "t"


def test_mode_and_model_default_to_chat_meta(tmp_path: Path) -> None:
    factory = FakeFactory()
    manager = make_manager(tmp_path, factory)
    chat = manager.chat_store.create(title="t", meta={"mode": "ask", "last_model": "m1"})
    manager.start_run(chat.id, text="q")
    events = collect(manager, chat.id)
    assert events[0]["mode"] == "ask" and events[0]["model"] == "m1"
    assert factory.agents[0].calls[0][1] == "m1"


def test_replay_after_and_idle(tmp_path: Path) -> None:
    manager = make_manager(tmp_path, FakeFactory())
    chat = manager.chat_store.create(title="t")
    # Never ran on this server: idle at seq 0.
    assert collect(manager, chat.id) == [{"type": "idle", "seq": 0}]

    manager.start_run(chat.id, text="go")
    full = collect(manager, chat.id)
    tail = collect(manager, chat.id, after=3)
    assert tail == [e for e in full if e["seq"] > 3]
    # Caught up with a finished run: idle with the latest seq.
    assert collect(manager, chat.id, after=full[-1]["seq"]) == [
        {"type": "idle", "seq": full[-1]["seq"]}
    ]
    # A cursor from before a server restart (beyond our seq) is stale.
    assert collect(manager, chat.id, after=10_000) == [{"type": "idle", "seq": full[-1]["seq"]}]


def test_replay_finishes_previous_run_before_next(tmp_path: Path) -> None:
    manager = make_manager(tmp_path, FakeFactory())
    chat = manager.chat_store.create(title="t")
    manager.start_run(chat.id, text="one")
    first = collect(manager, chat.id)
    manager.start_run(chat.id, text="two")
    second = collect(manager, chat.id, after=first[-1]["seq"])
    assert second[0]["type"] == "run_start" and second[0]["user_text"] == "two"

    # A client that saw only half of run one gets the rest of it, ending
    # with its run_end — not run two's events.
    resumed = collect(manager, chat.id, after=2)
    assert resumed == first[2:]
    # From scratch: the most recent run only.
    assert collect(manager, chat.id) == second


def test_live_follow_from_another_window(tmp_path: Path) -> None:
    gate = Gate()
    manager = make_manager(tmp_path, FakeFactory(gate.script))
    chat = manager.chat_store.create(title="t")
    manager.start_run(chat.id, text="go")
    assert gate.reached.wait(5)
    assert manager.status(chat.id) == "running"

    received: list[dict] = []
    import threading

    done = threading.Event()

    def _watch() -> None:
        for event in manager.iter_events(chat.id, 0, poll=0.05):
            received.append(event)
        done.set()

    threading.Thread(target=_watch, daemon=True).start()
    wait_for(lambda: len(received) >= 3)  # run_start, model_info, delta replayed
    assert not done.is_set()  # still following the live run
    gate.release.set()
    assert done.wait(5)
    assert _types(received)[-1] == "run_end"
    assert "".join(e.get("content", "") for e in received if e["type"] == "delta") == (
        "working more and more"
    )


def test_busy_while_running(tmp_path: Path) -> None:
    gate = Gate()
    manager = make_manager(tmp_path, FakeFactory(gate.script))
    chat = manager.chat_store.create(title="t")
    manager.start_run(chat.id, text="first")
    with pytest.raises(ChatBusyError):
        manager.start_run(chat.id, text="second")
    gate.release.set()
    assert manager.wait_idle(chat.id)
    # The rejected message was not appended.
    texts = [m.text() for m in manager.chat_store.load(chat.id).messages if m.role == "user"]
    assert texts == ["first"]
    manager.start_run(chat.id, text="third")
    assert manager.wait_idle(chat.id)


def test_cancel_closes_generator(tmp_path: Path) -> None:
    gate = Gate()
    manager = make_manager(tmp_path, FakeFactory(gate.script))
    chat = manager.chat_store.create(title="t")
    manager.start_run(chat.id, text="go")
    assert gate.reached.wait(5)
    assert manager.cancel(chat.id) is True
    gate.release.set()  # the run notices the flag at its next event
    assert manager.wait_idle(chat.id)
    assert gate.closed.is_set()
    events = collect(manager, chat.id)
    assert events[-1]["type"] == "run_end" and events[-1]["status"] == "cancelled"
    assert "done" not in _types(events)
    assert manager.status(chat.id) == "idle"
    assert manager.cancel(chat.id) is False  # nothing left to cancel
    # Partial output was persisted.
    saved = manager.chat_store.load(chat.id)
    assert saved.messages[-1].text().startswith("working")


def test_awaiting_approval_status_and_cancel_rejects(tmp_path: Path) -> None:
    approval = Approval()
    manager = make_manager(tmp_path, FakeFactory(approval.script))
    sub = manager.bus.subscribe()
    chat = manager.chat_store.create(title="t")
    manager.start_run(chat.id, text="go")
    assert approval.pending.wait(5)
    wait_for(lambda: manager.status(chat.id) == "awaiting_approval")
    assert manager.cancel(chat.id) is True
    assert manager.wait_idle(chat.id)
    assert approval.decision is not None and approval.decision.approved is False
    events = collect(manager, chat.id)
    assert events[-1]["status"] == "cancelled"

    statuses = []
    while True:
        try:
            item = sub.get_nowait()
        except queue.Empty:
            break
        if item["type"] == "session_status":
            statuses.append(item["status"])
    assert statuses[:3] == ["running", "awaiting_approval", "running"]
    assert statuses[-1] == "idle"


def test_approval_answered_returns_to_running(tmp_path: Path) -> None:
    from codeagents.core.routing import submit_confirmation

    approval = Approval()
    manager = make_manager(tmp_path, FakeFactory(approval.script))
    chat = manager.chat_store.create(title="t")
    manager.start_run(chat.id, text="go")
    assert approval.pending.wait(5)
    pending = [e for e in collect_until(manager, chat.id, "tool_pending")]
    assert submit_confirmation(pending[-1]["decision_id"], True)
    assert manager.wait_idle(chat.id)
    events = collect(manager, chat.id)
    assert events[-1]["status"] == "completed"
    assert manager.status(chat.id) == "idle"


def test_submit_confirmation_never_blocks_on_an_answered_decision() -> None:
    from codeagents.core.routing import _PENDING_DECISIONS, submit_confirmation

    q: queue.Queue = queue.Queue(maxsize=1)
    _PENDING_DECISIONS["already-answered"] = q
    try:
        assert submit_confirmation("already-answered", False) is True
        second: list[bool] = []
        t = threading.Thread(
            target=lambda: second.append(submit_confirmation("already-answered", True)),
            daemon=True,
        )
        t.start()
        t.join(2)
        assert not t.is_alive(), "a second answer blocked the caller"
        assert second == [False]
        assert q.get_nowait().approved is False  # the first answer wins
    finally:
        _PENDING_DECISIONS.pop("already-answered", None)


def test_cancel_racing_an_approval_prompt_does_not_deadlock(tmp_path: Path) -> None:
    approval = Approval()
    manager = make_manager(tmp_path, FakeFactory(approval.script))
    chat = manager.chat_store.create(title="t")
    original_emit = manager._emit
    raced: list[bool] = []

    def emit(state, run, row):
        if row.get("type") != "tool_pending" or raced:
            return original_emit(state, run, row)
        raced.append(True)
        cond = state.cond

        class StopRightAfterUnlock:
            # The user presses Stop the moment _emit releases the chat lock
            # after recording the approval prompt.
            def __enter__(self):
                return cond.__enter__()

            def __exit__(self, *exc):
                released = cond.__exit__(*exc)
                state.cond = cond
                stopper = threading.Thread(target=manager.cancel, args=(run.chat_id,))
                stopper.start()
                stopper.join(5)
                return released

            def __getattr__(self, name):
                return getattr(cond, name)

        state.cond = StopRightAfterUnlock()
        return original_emit(state, run, row)

    manager._emit = emit
    manager.start_run(chat.id, text="go")
    assert manager.wait_idle(chat.id, timeout=5), "run thread deadlocked answering twice"
    assert raced
    events = collect(manager, chat.id)
    assert events[-1]["type"] == "run_end" and events[-1]["status"] == "cancelled"
    assert manager.status(chat.id) == "idle"
    manager.start_run(chat.id, text="again")  # the chat is not stuck busy
    wait_for(lambda: manager.status(chat.id) == "awaiting_approval")
    assert manager.cancel(chat.id) is True
    assert manager.wait_idle(chat.id, timeout=5)


def test_cancel_before_the_approval_prompt_is_answered_by_the_run(tmp_path: Path) -> None:
    # Stop lands after the agent decided to ask but before _emit recorded
    # the prompt: cancel() can't see it, so _emit rejects it itself.
    from codeagents.core.routing import _PENDING_DECISIONS
    from codeagents.core.stream_events import StreamModelInfoEvent, StreamToolPendingEvent

    answered: list[bool] = []
    manager_ref: list = []

    def script(agent, chat, task):
        yield StreamModelInfoEvent(model="fake-model")
        manager_ref[0].cancel(chat.id)
        q: queue.Queue = queue.Queue(maxsize=1)
        _PENDING_DECISIONS["early-stop"] = q
        try:
            yield StreamToolPendingEvent(decision_id="early-stop", name="bash", arguments="{}")
        finally:
            answered.append(not q.empty() and q.get_nowait().approved is False)
            _PENDING_DECISIONS.pop("early-stop", None)

    manager = make_manager(tmp_path, FakeFactory(script))
    manager_ref.append(manager)
    chat = manager.chat_store.create(title="t")
    manager.start_run(chat.id, text="go")
    assert manager.wait_idle(chat.id, timeout=5)
    assert answered == [True]
    assert collect(manager, chat.id)[-1]["status"] == "cancelled"


def collect_until(manager, chat_id: str, etype: str) -> list[dict]:
    out: list[dict] = []
    for event in manager.iter_events(chat_id, 0, poll=0.05):
        out.append(event)
        if event["type"] == etype:
            break
    return out


def test_exception_marks_error(tmp_path: Path) -> None:
    factory = FakeFactory(boom)
    manager = make_manager(tmp_path, factory)
    chat = manager.chat_store.create(title="t")
    manager.start_run(chat.id, text="go")
    events = collect(manager, chat.id)
    assert _types(events)[-2:] == ["error", "run_end"]
    assert events[-2]["message"] == "model exploded"
    assert events[-1]["status"] == "error"
    assert manager.status(chat.id) == "error"
    # The next successful run clears the error state.
    factory.script = say()
    manager.start_run(chat.id, text="again")
    assert manager.wait_idle(chat.id)
    assert manager.status(chat.id) == "idle"


def test_validation_errors(tmp_path: Path) -> None:
    manager = make_manager(tmp_path, FakeFactory())
    chat = manager.chat_store.create(title="t")
    with pytest.raises(ChatNotFoundError):
        manager.start_run("doesnotexist", text="x")
    with pytest.raises(ValueError):
        manager.start_run("../evil", text="x")
    with pytest.raises(ValueError):
        manager.start_run(chat.id, text="x", mode="yolo")
    with pytest.raises(ValueError):
        manager.start_run(chat.id, text="   ")
    # Failed starts release the slot.
    assert not manager.is_active(chat.id)
    manager.start_run(chat.id, text="ok")
    assert manager.wait_idle(chat.id)


def test_inbox_delivered_before_user_message(tmp_path: Path) -> None:
    factory = FakeFactory()
    manager = make_manager(tmp_path, factory)
    chat = manager.chat_store.create(title="target")
    manager.chat_store.update_meta(
        chat.id,
        meta=with_inbox_message(
            manager.chat_store.load(chat.id).meta,
            from_chat_id="abc123",
            from_title="Researcher",
            text="The API lives in src/api.py",
        ),
    )
    manager.start_run(chat.id, text="continue")
    events = collect(manager, chat.id)
    assert events[0]["inbox"] == [
        {"from_chat_id": "abc123", "from_title": "Researcher", "text": "The API lives in src/api.py"}
    ]

    sent_chat = factory.agents[0].calls[0][0]
    users = [m for m in sent_chat.messages if isinstance(m, UserMessage)]
    assert users[0].text() == (
        "[Message from session «Researcher» (abc123)]\nThe API lives in src/api.py"
    )
    assert users[1].text() == "continue"
    saved = manager.chat_store.load(chat.id)
    assert all(item["read"] for item in saved.meta["inbox"])

    # Delivered once only.
    manager.start_run(chat.id, text="next")
    events = collect(manager, chat.id)
    assert "inbox" not in events[0]


def test_inbox_only_run(tmp_path: Path) -> None:
    factory = FakeFactory()
    manager = make_manager(tmp_path, factory)
    chat = manager.chat_store.create(title="target")
    manager.chat_store.update_meta(
        chat.id,
        meta=with_inbox_message({}, from_chat_id="abc", from_title="A", text="ping"),
    )
    manager.start_inbox_run(chat.id)
    events = collect(manager, chat.id)
    assert events[0]["user_text"].endswith("\nping")
    with pytest.raises(ValueError):
        manager.start_inbox_run(chat.id)  # nothing unread any more


def test_rename_during_run_survives_persistence(tmp_path: Path) -> None:
    gate = Gate()
    manager = make_manager(tmp_path, FakeFactory(gate.script))
    chat = manager.chat_store.create(title="old")
    manager.start_run(chat.id, text="go")
    assert gate.reached.wait(5)
    manager.chat_store.update_meta(chat.id, title="Renamed mid-run")
    gate.release.set()
    assert manager.wait_idle(chat.id)
    saved = manager.chat_store.load(chat.id)
    assert saved.meta["title"] == "Renamed mid-run"
    assert saved.messages[-1].text() == "working more and more"


def test_incremental_persistence_during_run(tmp_path: Path) -> None:
    import threading
    import time

    from codeagents.core.stream_events import StreamDeltaEvent, StreamDoneEvent

    release, reached = threading.Event(), threading.Event()

    def slow(agent, chat, task):
        yield StreamDeltaEvent(content="partial answer")
        time.sleep(0.15)  # longer than the manager's flush interval
        yield StreamDeltaEvent(content="!")
        reached.set()
        release.wait(10)
        yield StreamDoneEvent(model="fake-model")

    manager = make_manager(tmp_path, FakeFactory(slow))
    chat = manager.chat_store.create(title="t")
    manager.start_run(chat.id, text="go")
    assert reached.wait(5)
    # The run is blocked mid-turn, yet the partial answer is on disk.
    saved = manager.chat_store.load(chat.id)
    assert saved.messages[-1].role == "assistant"
    assert saved.messages[-1].text() == "partial answer!"
    release.set()
    assert manager.wait_idle(chat.id)


def test_deleted_chat_is_not_resurrected(tmp_path: Path) -> None:
    gate = Gate()
    manager = make_manager(tmp_path, FakeFactory(gate.script))
    chat = manager.chat_store.create(title="t")
    manager.start_run(chat.id, text="go")
    assert gate.reached.wait(5)
    manager.cancel(chat.id)
    assert manager.chat_store.delete(chat.id)
    gate.release.set()
    assert manager.wait_idle(chat.id)
    assert not manager.chat_store.exists(chat.id)


def test_event_cap_keeps_run_start(tmp_path: Path) -> None:
    def chatty(agent, chat, task):
        from codeagents.core.stream_events import StreamDeltaEvent, StreamDoneEvent

        for i in range(500):
            yield StreamDeltaEvent(content=str(i % 10))
        yield StreamDoneEvent(model="fake-model")

    manager = make_manager(tmp_path, FakeFactory(chatty), max_events=100)
    chat = manager.chat_store.create(title="t")
    manager.start_run(chat.id, text="go")
    assert manager.wait_idle(chat.id)
    events = collect(manager, chat.id)  # replay of what the buffer kept
    assert events[0]["type"] == "run_start" and events[0]["seq"] == 1
    assert events[-1]["type"] == "run_end"
    assert len(events) <= 101
    seqs = [e["seq"] for e in events[1:]]
    assert seqs == sorted(seqs) and seqs[0] > 2  # early deltas were trimmed
    # Persistence is independent of the replay buffer.
    saved = manager.chat_store.load(chat.id)
    assert len(saved.messages[-1].text()) == 500


def _deltas(count: int):
    def script(agent, chat, task):
        from codeagents.core.stream_events import StreamDeltaEvent, StreamDoneEvent

        for _ in range(count):
            yield StreamDeltaEvent(content="x")
        yield StreamDoneEvent(model="fake-model")

    return script


def test_cursor_in_a_trimmed_previous_run_continues_with_the_latest(tmp_path: Path) -> None:
    # A client disconnected inside run one; run two was long enough to push
    # the rest of run one out of the buffer. The replay used to be empty —
    # no run_end, no idle — and clients reconnected with the same cursor
    # forever.
    factory = FakeFactory(_deltas(10))
    manager = make_manager(tmp_path, factory, max_events=100)
    chat = manager.chat_store.create(title="t")
    manager.start_run(chat.id, text="one")
    assert manager.wait_idle(chat.id)
    factory.script = _deltas(150)
    second = manager.start_run(chat.id, text="two")
    assert manager.wait_idle(chat.id)

    for _ in range(2):  # stable across reconnects
        events = collect(manager, chat.id, after=3)
        assert events[0]["type"] == "run_start" and events[0]["user_text"] == "two"
        assert events[-1]["type"] == "run_end" and events[-1]["status"] == "completed"
        assert {e["run_id"] for e in events} == {second["run_id"]}
        assert collect(manager, chat.id, after=events[-1]["seq"]) == [
            {"type": "idle", "seq": events[-1]["seq"]}
        ]


def test_cursor_in_a_trimmed_previous_run_follows_a_live_latest_run(tmp_path: Path) -> None:
    gate = Gate()
    factory = FakeFactory(_deltas(10))
    manager = make_manager(tmp_path, factory, max_events=100)
    chat = manager.chat_store.create(title="t")
    manager.start_run(chat.id, text="one")
    assert manager.wait_idle(chat.id)

    def chatty_then_wait(agent, chat, task):
        from codeagents.core.stream_events import StreamDeltaEvent

        for _ in range(150):
            yield StreamDeltaEvent(content="x")
        yield from gate.script(agent, chat, task)

    factory.script = chatty_then_wait
    manager.start_run(chat.id, text="two")
    assert gate.reached.wait(5)
    received: list[dict] = []
    done = threading.Event()

    def _watch() -> None:
        for event in manager.iter_events(chat.id, 3, poll=0.05):
            received.append(event)
        done.set()

    threading.Thread(target=_watch, daemon=True).start()
    wait_for(lambda: any(e.get("content") == "working" for e in received))
    assert not done.is_set()  # following run two live, not idle
    gate.release.set()
    assert done.wait(5)
    assert received[0]["type"] == "run_start" and received[0]["user_text"] == "two"
    assert received[-1]["type"] == "run_end"


def test_old_idle_buffers_are_retired(tmp_path: Path) -> None:
    manager = make_manager(tmp_path, FakeFactory(), max_idle_buffers=1)
    first = manager.chat_store.create(title="a")
    second = manager.chat_store.create(title="b")
    manager.start_run(first.id, text="go")
    assert manager.wait_idle(first.id)
    assert collect(manager, first.id)[0]["type"] == "run_start"
    manager.start_run(second.id, text="go")
    assert manager.wait_idle(second.id)
    # The older idle chat lost its replay buffer but kept its seq counter.
    assert collect(manager, first.id) == [{"type": "idle", "seq": 6}]
    assert collect(manager, second.id)[0]["type"] == "run_start"
    # And it can run again, continuing its seq.
    manager.start_run(first.id, text="again")
    assert manager.wait_idle(first.id)
    assert collect(manager, first.id)[0]["seq"] == 7


def test_status_events_and_chat_updated(tmp_path: Path) -> None:
    projects = ProjectStore(tmp_path / "projects.json")
    project = projects.create(tmp_path / "ws_p")
    manager = make_manager(tmp_path, FakeFactory(), projects=projects)
    sub = manager.bus.subscribe()
    chat = manager.chat_store.create(title="t", meta={"project_id": project.id})
    manager.start_run(chat.id, text="go")
    assert manager.wait_idle(chat.id)
    seen = []
    while True:
        try:
            seen.append(sub.get_nowait())
        except queue.Empty:
            break
    status = [e for e in seen if e["type"] == "session_status"]
    assert [e["status"] for e in status] == ["running", "idle"]
    assert all(e["project_id"] == project.id for e in status)
    updated = [e for e in seen if e["type"] == "chat_updated"]
    assert updated and updated[-1] == {
        "type": "chat_updated",
        "chat_id": chat.id,
        "project_id": project.id,
        "title": "t",
    }
    # The run used the project's root as its workspace.
    assert manager.chat_store.load(chat.id).meta["workspace"] == project.root
