"""Plan-mode runs use the persisted checklist as their execution state."""

from __future__ import annotations

import json

from codeagents.core.orchestrator import AgentCore
from codeagents.core.schemas import Chat, TextContent, UserMessage
from codeagents.stores.plan import PlanStore


def tool(name, **args):
    return {"type": "tool_call", "name": name, "arguments": json.dumps(args)}


def answer(text):
    return {"type": "delta", "content": text}


def run(tmp_path, monkeypatch, chat_id, turns, text="Do the work", *, mode="plan"):
    """Use a fresh agent with no cached conversation or plan state."""
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    monkeypatch.delenv("CODEAGENTS_PLANS_DIR", raising=False)
    agent = AgentCore.from_workspace(tmp_path)
    requests = []
    script = iter(turns)

    def stream(*, messages, tool_schemas, **kwargs):
        requests.append(json.loads(json.dumps(messages)))
        names = {t["function"]["name"] for t in tool_schemas}
        if mode == "plan":
            assert {"create_plan", "mark_step", "write_file"} <= names
        elif len(requests) == 2:
            assert {"create_plan", "mark_step", "patch_plan"} <= names
        reply = next(script)
        yield from reply(messages) if callable(reply) else reply
        yield {"type": "done"}

    monkeypatch.setattr(agent.runtime, "chat_stream", stream)
    monkeypatch.setattr(agent.runtime, "loaded_context_length", lambda _: None)
    monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _: None)
    monkeypatch.setattr(agent.router, "_installed_names", lambda *_: None)
    monkeypatch.setattr(agent, "_inject_auto_recall", lambda _: None)
    agent.policy.allow_workspace_write = True
    chat = Chat(
        id=chat_id,
        messages=[UserMessage(index=0, content=[TextContent(text=text)])],
        meta={"mode": mode, "mcp_servers_enabled": False},
    )
    try:
        events = list(agent.complete_chat_stream(chat, task="general"))
    finally:
        agent.shutdown()
    assert list(script) == []
    return requests, events


def test_plan_runs_save_execute_resume_and_verify_the_final_step(tmp_path, monkeypatch):
    create = tool(
        "create_plan",
        title="Write two files",
        summary="Prepare two outputs.",
        steps=[
            {"title": "Write A", "detail": "Create a.txt"},
            {"title": "Write B", "detail": "Create b.txt"},
        ],
    )
    plan_id = ""

    def start(messages):
        nonlocal plan_id
        plan_id = json.loads(messages[-1]["content"])["id"]
        return [mark(1, "in_progress")]

    def mark(n, status, note=""):
        return tool("mark_step", plan_id=plan_id, step_n=n, status=status, note=note)

    _, events = run(
        tmp_path,
        monkeypatch,
        "chat-a",
        [
            [create],
            start,
            [tool("write_file", path="a.txt", content="first")],
            lambda _: [mark(1, "done", "Created a.txt"), mark(2, "in_progress")],
            [answer("Finished everything.")],
            [answer("Waiting for the second input.")],
        ],
    )
    store = PlanStore.global_default()
    assert events[-1].stop_reason == "error"
    assert (tmp_path / "a.txt").read_text() == "first"
    assert not (tmp_path / "b.txt").exists()
    saved = store.load(plan_id)
    assert saved.status == "building" and saved.done_steps == 1
    assert saved.steps[1].status == "in_progress"

    other = store.create(
        chat_id="chat-b",
        workspace=str(tmp_path),
        title="Other chat",
        summary="PRIVATE OTHER PLAN",
        steps=[{"title": "Other work"}],
    )
    requests, events = run(
        tmp_path,
        monkeypatch,
        "chat-a",
        [
            [create],
            [
                tool("write_file", path="b.txt", content="second"),
                mark(2, "done", "I expect the write to work"),
            ],
            [mark(2, "done", "Verified b.txt was written")],
            [answer("Both files written.")],
        ],
        text="Continue",
    )
    assert plan_id in requests[0][0]["content"] and "Created a.txt" in requests[0][0]["content"]
    assert "PRIVATE OTHER PLAN" not in requests[0][0]["content"]
    reused = json.loads(requests[1][-1]["content"])
    assert reused["id"] == plan_id and "Created a.txt" in reused["markdown"]
    assert "Inspect the tool results" in json.loads(requests[2][-1]["content"])["error"]
    assert json.loads(requests[3][-1]["content"])["status"] == "completed"
    assert events[-1].stop_reason == "completed"
    assert (tmp_path / "b.txt").read_text() == "second"
    assert [p.id for p in store.list() if p.chat_id == "chat-a"] == [plan_id]
    assert store.load(plan_id).steps[1].note == "Verified b.txt was written"
    assert store.load(other.id).status == "draft"


def test_text_only_plan_cannot_complete_without_a_saved_plan(tmp_path, monkeypatch):
    requests, events = run(
        tmp_path,
        monkeypatch,
        "chat-c",
        [
            [answer("Here is the plan.")],
            [answer("It is complete.")],
        ],
    )
    assert len(requests) == 2
    assert "create_plan" in requests[-1][-1]["content"]
    assert events[-1].stop_reason == "error"
    assert not PlanStore.global_default().list()


def test_plan_finishes_in_the_creating_run_after_real_work(tmp_path, monkeypatch):
    plan_id = ""

    def begin(messages):
        nonlocal plan_id
        plan_id = json.loads(messages[-1]["content"])["id"]
        return [tool("mark_step", plan_id=plan_id, step_n=1, status="in_progress")]

    _, events = run(
        tmp_path,
        monkeypatch,
        "single-run",
        [
            [
                tool(
                    "create_plan",
                    title="Save result",
                    summary="Produce the requested file",
                    steps=[{"title": "Save output", "detail": "Write outcome.txt"}],
                )
            ],
            begin,
            [tool("write_file", path="outcome.txt", content="verified")],
            [tool("read_file", path="outcome.txt")],
            lambda messages: [
                tool(
                    "mark_step",
                    plan_id=plan_id,
                    step_n=1,
                    status="done",
                    note=json.loads(messages[-1]["content"])["content"],
                )
            ],
            [answer("Saved and checked outcome.txt.")],
        ],
    )
    assert events[-1].stop_reason == "completed"
    plan = PlanStore.global_default().load(plan_id)
    assert plan.status == "completed"
    assert plan.steps[0].note == "1|verified"
    assert (tmp_path / "outcome.txt").read_text() == "verified"

def test_agent_discovers_plan_records_evidence_and_resumes_after_restart(tmp_path, monkeypatch):
    info = {}
    def mark_first(messages):
        info["id"] = json.loads(messages[-1]["content"])["id"]
        return [tool("mark_step", plan_id=info["id"], step_n=1, status="done", note="SDK at /tmp/sdk")]

    run(tmp_path, monkeypatch, "game", [
        [tool("discover_tools", query="plan")],
        [tool("create_plan", title="Build window", steps=[{"title": "Locate SDK"}, {"title": "Compile"}])],
        mark_first,
        [answer("SDK located")],
    ], mode="agent")
    resumed, _ = run(tmp_path, monkeypatch, "game", [[answer("Continue from compilation")]], mode="agent")
    snapshot = json.dumps(resumed[0])
    assert info["id"] in snapshot and "SDK at /tmp/sdk" in snapshot and "[pending] Compile" in snapshot


def test_agent_applies_direct_checklist_changes_and_can_finish_with_steps_left(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    monkeypatch.delenv("CODEAGENTS_PLANS_DIR", raising=False)
    store = PlanStore.global_default()
    check = store.create(
        kind="checklist", chat_id="same-chat", workspace=str(tmp_path), title="Original direction", summary="",
        steps=[{"title": "Verify SDK", "detail": "Check local headers"}, {"title": "Publish"}, {"title": "Build"}],
    )
    store.mark_step(check.id, 1, "done", note="Verified headers")
    formal = store.create(
        chat_id="same-chat", workspace=str(tmp_path), title="Separate formal work", summary="",
        steps=[{"title": "Deploy"}],
    )

    def check_revised(messages):
        result = json.loads(messages[-1]["content"])
        assert result["id"] == check.id and result["kind"] == "checklist"
        assert "1. [done] Check SDK version — Verified headers" in result["checklist"]
        assert "2. [pending] Build" in result["checklist"]
        assert "3. [pending] Write notes" in result["checklist"]
        assert "Publish" not in result["checklist"]
        return [answer("I updated the working steps.")]

    requests, events = run(
        tmp_path, monkeypatch, "same-chat",
        [
            [tool("discover_tools", query="plan")],
            [tool("patch_plan", plan_id=check.id, title="Local build", steps=[
                {"title": "Check SDK version", "previous_step_n": 1},
                {"title": "Build"},
                {"title": "Write notes"},
            ])],
            check_revised,
        ],
        text="Rename the SDK step, remove Publish, and add Write notes after Build. Just update the checklist.",
        mode="agent",
    )
    assert events[-1].stop_reason == "completed"
    assert "latest user instruction" in requests[0][0]["content"]
    assert check.id in requests[0][-1]["content"] and formal.id not in json.dumps(requests[0])
    assert store.load(check.id).steps[0].detail == "Check local headers"
    assert store.load(formal.id).status == "draft"
    assert not (tmp_path / "notes.txt").exists()


def test_plan_ignores_agent_checklist_and_uses_formal_execution_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    monkeypatch.delenv("CODEAGENTS_PLANS_DIR", raising=False)
    store = PlanStore.global_default()
    check = store.create(
        kind="checklist", chat_id="shared", workspace=str(tmp_path), title="Working steps", summary="",
        steps=[{"title": "Checklist-only task"}],
    )

    def create_formal(messages):
        assert "Save the plan" in json.loads(messages[-1]["content"])["error"]
        return [tool("create_plan", title="Formal execution", steps=[{"title": "Document evidence"}])]

    requests, events = run(
        tmp_path, monkeypatch, "shared",
        [
            [tool("write_file", path="too-early.txt", content="blocked")],
            create_formal,
            [answer("Incomplete.")],
            [answer("Still incomplete.")],
        ],
    )
    assert check.id not in json.dumps(requests[0])
    result = json.loads(requests[2][-1]["content"])
    assert result["kind"] == "plan" and result["id"] != check.id
    assert not (tmp_path / "too-early.txt").exists()
    assert store.load(check.id).status == "draft"
    assert events[-1].stop_reason == "error"


def test_plan_can_reorder_unfinished_steps_and_enforces_the_revised_order(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    monkeypatch.delenv("CODEAGENTS_PLANS_DIR", raising=False)
    store = PlanStore.global_default()
    plan = store.create(
        chat_id="formal-edit", workspace=str(tmp_path), title="Formal execution", summary="",
        steps=[{"title": "Inspect"}, {"title": "Build"}, {"title": "Write notes"}],
    )
    store.mark_step(plan.id, 1, "done", note="SDK verified")

    def mark(n, status, note=""):
        return tool("mark_step", plan_id=plan.id, step_n=n, status=status, note=note)

    requests, events = run(
        tmp_path, monkeypatch, "formal-edit",
        [
            [tool("patch_plan", plan_id=plan.id, steps=[
                {"title": "Verify SDK", "previous_step_n": 1},
                {"title": "Write notes"},
                {"title": "Build"},
            ])],
            [mark(3, "in_progress")],
            [mark(2, "in_progress")],
            [mark(2, "done", "Wrote notes"), mark(3, "skipped", "Build waived by user")],
            [answer("Notes written.")],
        ],
        text="Put the notes before the build, then skip the build after writing the notes.",
    )
    assert "first unfinished step, 2" in json.loads(requests[2][-1]["content"])["error"]
    assert events[-1].stop_reason == "completed"
    updated = store.load(plan.id)
    assert [(s.title, s.status) for s in updated.steps] == [
        ("Verify SDK", "done"), ("Write notes", "done"), ("Build", "skipped"),
    ]
    assert updated.steps[0].note == "SDK verified"
