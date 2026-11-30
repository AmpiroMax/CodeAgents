"""Sessions handoff at a real tool-batch boundary, with a scripted model."""
import json
import threading

import pytest
from sessions_fakes import FakeFactory, Gate

from codeagents.core.budget import params
from codeagents.stores import chat as chat_store
from test_agent_loop_characterization import Scenario, _agent, call, delta, think
from test_sessions_http import Harness


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    monkeypatch.setattr(chat_store, "_GLOBAL_DIR", tmp_path)
    monkeypatch.setattr(chat_store, "_GLOBAL_REGISTRY", tmp_path / "registry.jsonl")
    monkeypatch.setattr(params, "PARAMS_DIR", tmp_path / "params")


@pytest.mark.parametrize("cancel_queued", [False, True], ids=["handoff", "withdraw"])
def test_after_step_preserves_batch_and_next_prompt(tmp_path, monkeypatch, cancel_queued):
    forming_call, finish_call = threading.Event(), threading.Event()
    first_result, finish_batch = threading.Event(), threading.Event()
    next_request, finish_reply = threading.Event(), threading.Event()
    prompts = []

    def stream(*, messages, **kwargs):
        prompts.append(list(messages))
        if len(prompts) == 1:
            yield think("I will write two files.")
            yield {"type": "tool_call_start", "index": 0, "name": "write_file"}
            yield {"type": "tool_call_delta", "index": 0, "delta": '{"path":'}
            forming_call.set()
            assert finish_call.wait(6)
            for filename in ("one.txt", "two.txt"):
                yield call("write_file", {"path": filename, "content": filename})
        else:
            next_request.set()
            assert finish_reply.wait(6)
            yield delta("Finished.")
        yield {"type": "done"}

    def factory(root):
        agent, _, _ = _agent(root, monkeypatch, Scenario("after_step", []))
        monkeypatch.setattr(agent, "_inject_auto_recall", lambda _: None)
        monkeypatch.setattr(agent.runtime, "chat_stream", stream)
        return agent

    api = Harness(tmp_path, factory)
    emit = api.runs._emit

    def pause_after_first_result(state, run, row):
        emit(state, run, row)
        if row["type"] == "tool_result" and not first_result.is_set():
            first_result.set()
            assert finish_batch.wait(6)

    monkeypatch.setattr(api.runs, "_emit", pause_after_first_result)
    try:
        chat_id = api.store.create(title="Isolated tool batch").id
        path = f"/chats/{chat_id}"

        def send(text, **options):
            return api.request("POST", path + "/messages", {"text": text, **options})

        status, started = send("Write both files.", model="general", permission_level="full_access")
        assert status == 202 and forming_call.wait(5)
        run_id = started["run_id"]

        connection, response = api.stream(path + "/events")
        try:
            assert response.status == 200
            live = []
            for line in response:
                event = json.loads(line)
                live.append(event)
                if event["type"] == "tool_call_delta":
                    break
            assert [(e["type"], e["index"]) for e in live[-2:]] == [
                ("tool_call_start", 0), ("tool_call_delta", 0),
            ]
            assert live[-1]["delta"] == '{"path":'
        finally:
            connection.close()
        stale = (409, {"error": "stale_run"})
        assert send("Wrong run", when_busy="after_step", expected_run_id="older") == stale
        status, receipt = send("Change direction.", when_busy="after_step", expected_run_id=run_id)
        assert status == 202 and receipt == {"chat_id": chat_id, "run_id": receipt["run_id"], "queued": True}
        # A plain 'after' in the same queue must neither request a handoff nor disappear.
        status, tail = send("Last message.", when_busy="after")
        assert status == 202 and tail["queued"]
        finish_call.set()
        assert first_result.wait(5)
        assert (api.ws / "one.txt").read_text() == "one.txt"
        assert not (api.ws / "two.txt").exists() and len(prompts) == 1
        if cancel_queued:
            assert api.request("POST", path + "/cancel", {"run_id": receipt["run_id"]}) == (
                200, {"cancelled": True},
            )
        finish_batch.set()
        assert next_request.wait(5)
        assert (api.ws / "two.txt").read_text() == "two.txt"
        history = api.store.load(chat_id).messages
        calls = [b.function_call for m in history for b in m.content if b.type == "function_call"]
        ids = [c.id for c in calls]
        assert len(set(ids)) == 2 and [c.arguments["path"] for c in calls] == ["one.txt", "two.txt"]
        results = [m for m in history if m.role == "function"]
        assert [m.function_call_id for m in results] == ids
        tool_messages = [m for m in prompts[1] if m["role"] == "tool"]
        assert [m["tool_call_id"] for m in tool_messages] == ids
        assert [m["content"] for m in tool_messages] == [m.content[0].function for m in results]
        assert any(b.type == "thinking" and b.thinking == "I will write two files."
                   for m in history for b in m.content)
        if cancel_queued:
            assert prompts[1][-1]["role"] == "tool"
        else:
            assert prompts[1][-1]["role"] == "user" and "Change direction." in prompts[1][-1]["content"]
            assert send("Late request", when_busy="after_step", expected_run_id=run_id) == stale
            old = api.events(chat_id, after=1)
            replay = api.events(chat_id, after=live[-1]["seq"])
            assert replay == [e for e in old if e["seq"] > live[-1]["seq"]]
            assert [e["_id"] for e in replay if e["type"] == "tool_call"] == ids
            assert [e["_id"] for e in replay if e["type"] == "tool_result"] == ids
            assert [(e["type"], e.get("stop_reason")) for e in old[-2:]] == [
                ("done", "after_step"), ("run_end", None),
            ]
            assert old[-1]["status"] == "completed" and old[-1]["run_id"] == run_id
        finish_reply.set()
        assert api.runs.wait_idle(chat_id)
        assert len(prompts) == 3
        assert send("Idle retry", when_busy="after_step", expected_run_id=run_id) == stale
        saved = api.store.load(chat_id)
        users = [m.content[0].text for m in saved.messages if m.role == "user"]
        expected = ["Write both files.", "Last message."]
        if not cancel_queued:
            expected.insert(1, "Change direction.")
        assert users == expected and saved.meta["last_run"]["run_id"] == tail["run_id"]
    finally:
        finish_call.set()
        finish_batch.set()
        finish_reply.set()
        api.close()


def test_after_step_without_tools_waits_for_the_reply(tmp_path):
    gate = Gate()
    api = Harness(tmp_path, FakeFactory(gate.script))
    try:
        chat_id = api.store.create(title="Isolated text handoff").id
        endpoint = f"/chats/{chat_id}/messages"
        status, first = api.request("POST", endpoint, {"text": "First", "when_busy": "after_step"})
        assert status == 202 and "queued" not in first and gate.reached.wait(5)
        status, next_run = api.request("POST", endpoint, {"text": "Next", "when_busy": "after_step"})
        assert status == 202 and next_run["queued"]
        gate.release.set()
        assert api.runs.wait_idle(chat_id)
        history = api.store.load(chat_id).messages
        assert [m.content[0].text for m in history] == [
            "First", "working more and more", "Next", "working more and more",
        ]
        events = api.events(chat_id, after=1)
        assert events[-1]["run_id"] == first["run_id"] and events[-1]["status"] == "completed"
        assert events[-2]["type"] == "done" and events[-2].get("stop_reason") != "after_step"
    finally:
        gate.release.set()
        api.close()
