"""Exercise a server-owned run across a real process exit, without inference."""

import json
import multiprocessing
import signal
import threading

import pytest
from sessions_fakes import FakeFactory, Gate, make_manager, say
from test_sessions_http import Harness

from codeagents.core.orchestrator import AgentCore
from codeagents.core.sessions import ChatBusyError
from codeagents.stores import chat as chat_store_module

SELECTOR = "sage35b_profile"
SAGE = "sage-a1.5-35b-gguf-profile"
CONTEXT_WINDOW = 4096
PARTIAL = "Checking the next step."
EARLIER_REQUESTS = tuple(f"Inspect recorded case {case}." for case in range(12))
ORPHAN_REQUEST = "Inspect the next case."
RESUME_REQUEST = "Continue the inspection."
TOOL_OUTPUT = json.dumps({
    "exit_code": 0,
    "stdout": "Input checksum matched. Output value was accepted.\n" * 60,
})


def _serve_until_killed(root, ready):
    chat_store_module._register_global = lambda **_: None
    answer = say("The test found stable results in the first case. " * 40, SAGE)

    def complete(agent, chat, task):
        call_id = f"synthetic-call-{chat.messages[-1].index}"
        yield {"type": "tool_call", "_id": call_id, "name": "bash", "arguments": "{}"}
        yield {"type": "tool_result", "_id": call_id, "name": "bash", "result": TOOL_OUTPUT}
        yield from answer(agent, chat, task)

    factory = FakeFactory(complete)
    api = Harness(root, factory)
    chat = api.store.create(title="Synthetic Sage session")
    endpoint = f"/chats/{chat.id}/messages"
    # First-pass compaction preserves new user turns verbatim. Put context
    # pressure in completed tool results and assistant turns.
    for request in EARLIER_REQUESTS:
        status, finished = api.request("POST", endpoint, {"model": SELECTOR, "text": request})
        assert status == 202 and api.runs.wait_idle(chat.id)
    last_run = api.store.load(chat.id).meta["last_run"]
    assert last_run["run_id"] == finished["run_id"]

    persisted = threading.Event()

    def think(agent, chat, task):
        yield {"type": "model_info", "model": SAGE}
        yield {"type": "thinking", "content": PARTIAL}
        # Flush immediately after thinking, without a done or a run_end.
        yield {"type": "context_usage", "prompt_tokens": 123, "completion_tokens": 4}
        assert api.store.load(chat.id).messages[-1].content[0].thinking == PARTIAL
        persisted.set()
        threading.Event().wait(30)

    factory.script = think
    status, orphan = api.request("POST", endpoint, {"text": ORPHAN_REQUEST})
    assert status == 202 and persisted.wait(10)
    ready.send((chat.id, orphan["run_id"], last_run))
    # The parent kills this process while the stream is blocked.
    ready.recv()


@pytest.mark.parametrize("has_marker", [True, False], ids=["recover", "legacy-control"])
def test_post_after_api_death(tmp_path, monkeypatch, has_marker):
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    monkeypatch.setattr(chat_store_module, "_register_global", lambda **_: None)
    calls = []
    previous_runs = []
    finalized_during_continuation = []

    def factory(root):
        agent = AgentCore.from_workspace(root)
        monkeypatch.setattr(agent.router, "_installed_names", lambda *_: None)
        monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _: None)
        monkeypatch.setattr(agent.runtime, "count_prompt_tokens", lambda *a, **kw: None)
        monkeypatch.setattr(agent, "_inject_auto_recall", lambda _: None)
        monkeypatch.setattr(agent, "_effective_context_window", lambda _: CONTEXT_WINDOW)
        agent.token_budget.observe_context_window(SAGE, CONTEXT_WINDOW)
        start_compaction = agent._start_compaction_state

        def observe(chat, messages, mode, **kwargs):
            previous_runs.append(chat.meta["last_run"])
            finalized_during_continuation.append(reopened.store.load(chat.id).meta["last_run"])
            return start_compaction(chat, messages, mode, **kwargs)

        monkeypatch.setattr(agent, "_start_compaction_state", observe)

        def stream(*, model, messages, **kwargs):
            calls.append((model.name, messages))
            yield {"type": "delta", "content": "Recorded answer."}
            yield {"type": "done"}

        monkeypatch.setattr(agent.runtime, "chat_stream", stream)
        return agent

    ctx = multiprocessing.get_context("spawn")
    recv, send = ctx.Pipe()
    owner = ctx.Process(target=_serve_until_killed, args=(tmp_path, send))
    owner.start()
    send.close()
    reopened = None
    try:
        assert recv.poll(10), "owner failed to save partial thinking"
        chat_id, orphan_id, last_run = recv.recv()
        reopened = Harness(tmp_path, factory)
        endpoint = f"/chats/{chat_id}/messages"
        partial = reopened.store.load(chat_id)
        stored_users = [message.text() for message in partial.messages if message.role == "user"]
        assert stored_users == [*EARLIER_REQUESTS, ORPHAN_REQUEST]
        stored_results = [message for message in partial.messages if message.role == "function"]
        assert [message.text() for message in stored_results] == [TOOL_OUTPUT] * len(EARLIER_REQUESTS)
        assert partial.meta["last_run"] == last_run
        assert last_run["status"] == "completed"
        marker = partial.meta["run_in_flight"]
        assert marker["run_id"] == orphan_id != last_run["run_id"]
        assert marker["model"] == SAGE
        assert partial.messages[-1].content[0].thinking == PARTIAL
        assert reopened.request("POST", endpoint, {"text": "Too early."})[0] == 409
        assert reopened.request("POST", "/chat/stream", {"chat": partial.model_dump(mode="json")})[0] == 409
        assert reopened.store.load(chat_id) == partial

        owner.kill()
        owner.join(5)
        assert owner.exitcode == -signal.SIGKILL
        reopened.close()
        reopened = Harness(tmp_path, factory)
        assert reopened.runs.status(chat_id) == "idle"
        assert reopened.store.load(chat_id) == partial
        if not has_marker:
            # Older on-disk chats lack enough information to identify an orphan.
            partial.meta.pop("run_in_flight")
            reopened.store.save(partial)

        assert reopened.request("POST", endpoint, {})[0] == 400
        assert reopened.store.load(chat_id) == partial
        status, resumed = reopened.request("POST", endpoint, {"text": RESUME_REQUEST})
        assert status == 202 and reopened.runs.wait_idle(chat_id)
        saved = reopened.store.load(chat_id)
        assert "run_in_flight" not in saved.meta
        assert saved.meta["last_run"]["run_id"] == resumed["run_id"]
        assert saved.meta["last_run"]["status"] == "completed", [e for e in reopened.events(chat_id) if e.get("type") == "error"]
        assert finalized_during_continuation == [last_run]
        assert saved.messages[:len(partial.messages) - 1] == partial.messages[:-1]
        thought, = saved.messages[len(partial.messages) - 1].content
        assert thought.thinking == PARTIAL
        if has_marker:
            assert thought.meta["interrupted"] is True
            assert previous_runs == [{"run_id": marker["run_id"], "model": SAGE, "status": "cancelled"}]
            assert len(calls) == 1
        else:
            assert previous_runs == [last_run]
            assert len(calls) == 2
            assert "Summarise this coding session" in calls[0][1][0]["content"]
        assert all(model == SAGE for model, _ in calls)
        prompt = calls[-1][1]
        assert sum(
            message["role"] == "tool" and message["content"] == TOOL_OUTPUT for message in prompt
        ) < len(stored_results)
        prompt_users = [message["content"] for message in prompt if message["role"] == "user"]
        assert prompt_users[:-1] == stored_users
        # The runtime appends an environment note to the current instruction.
        assert prompt_users[-1].split("\n\n", 1)[0] == RESUME_REQUEST
        assert [message.text() for message in saved.messages if message.role == "user"] == [
            *stored_users, RESUME_REQUEST,
        ]
        events = reopened.events(chat_id)
        assert {event["run_id"] for event in events} == {resumed["run_id"]}
        orphan_usage = [row for row in saved.meta["inference_history"]["usage"] if row["run_id"] == orphan_id]
        assert [row["usage"]["prompt_tokens"] for row in orphan_usage] == [123]
    finally:
        if owner.is_alive():
            owner.kill()
        owner.join(5)
        recv.close()
        if reopened is not None:
            reopened.close()


def test_two_run_managers_in_one_process_share_the_run_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(chat_store_module, "_register_global", lambda **_: None)
    gate = Gate()
    owner = make_manager(tmp_path, FakeFactory(gate.script))
    other = make_manager(tmp_path, FakeFactory())
    chat = owner.chat_store.create()
    try:
        started = owner.start_run(chat.id, text="Start.")
        assert gate.reached.wait(5)
        with pytest.raises(ChatBusyError):
            other.start_run(chat.id, text="Too early.")
        gate.release.set()
        assert owner.wait_idle(chat.id)
        assert owner.chat_store.load(chat.id).meta["last_run"]["run_id"] == started["run_id"]
        other.start_run(chat.id, text="Continue after completion.")
        assert other.wait_idle(chat.id)
        assert other.chat_store.load(chat.id).messages[1].content[0].meta is None
    finally:
        gate.release.set()
        owner.shutdown()
        other.shutdown()
