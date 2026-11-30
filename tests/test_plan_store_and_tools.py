"""Tests for the Plans subsystem (plan_store + native plan tools)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from codeagents.stores.plan import (
    MAX_ACTIVE_PLANS,
    Plan,
    PlanLimitError,
    PlanNotFoundError,
    PlanStore,
    PlanStep,
    default_plans_dir,
)
from codeagents.tools.native_code import (
    create_plan_tool,
    list_plans_tool,
    mark_step_tool,
    patch_plan_tool,
)
from codeagents.tools import ToolRegistry
from codeagents.tools.native_code import register_code_tools
from codeagents.tools.plans import plan_tool_scope
from codeagents.core.workspace import Workspace


@pytest.fixture()
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PlanStore:
    monkeypatch.setenv("CODEAGENTS_PLANS_DIR", str(tmp_path / "plans"))
    return PlanStore.global_default()


@pytest.fixture()
def workspace(tmp_path: Path) -> Workspace:
    root = tmp_path / "ws"
    root.mkdir()
    return Workspace(root=root, cwd=root)


def test_default_plans_dir_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODEAGENTS_PLANS_DIR", str(tmp_path / "p"))
    assert default_plans_dir() == (tmp_path / "p").resolve()


def test_per_chat_layout_writes_under_chats_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without CODEAGENTS_PLANS_DIR, plans must land in
    ``<chats_dir>/<chat_id>/plans/`` so they live next to their chat file."""
    monkeypatch.delenv("CODEAGENTS_PLANS_DIR", raising=False)
    chats = tmp_path / "chats"
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(chats))
    store = PlanStore.global_default()
    plan = store.create(
        title="Per-chat",
        summary="x",
        steps=[{"title": "a"}],
        chat_id="abc123",
    )
    expected = chats / "abc123" / "plans" / f"{plan.id}.json"
    assert expected.exists(), expected
    # Listing must find it.
    ids = {p.id for p in store.list()}
    assert plan.id in ids
    # And it survives a round-trip load by id (no chat_id needed).
    assert store.load(plan.id).title == "Per-chat"


def test_per_chat_layout_orphan_bucket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CODEAGENTS_PLANS_DIR", raising=False)
    chats = tmp_path / "chats"
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(chats))
    store = PlanStore.global_default()
    plan = store.create(title="Orphan", summary="x", steps=[{"title": "a"}])
    assert (chats / "_orphans" / "plans" / f"{plan.id}.json").exists()


def test_create_and_load_plan(store: PlanStore) -> None:
    plan = store.create(
        title="Add audit log",
        summary="Persist tool calls.",
        steps=[
            {"title": "Design schema", "detail": "JSONL fields"},
            {"title": "Wire writer"},
        ],
        workspace="/tmp/ws",
        chat_id="c1",
    )
    assert plan.id and plan.title == "Add audit log"
    assert plan.total_steps == 2
    assert plan.steps[0].n == 1 and plan.steps[1].n == 2
    assert plan.steps[0].status == "pending"
    assert plan.status == "draft"
    again = store.load(plan.id)
    assert again.title == plan.title
    # Markdown sibling is best-effort but should be present (legacy flat layout
    # — tests pin CODEAGENTS_PLANS_DIR so the store keeps everything in one
    # directory next to the JSON).
    assert store.flat_root is not None
    assert (store.flat_root / f"{plan.id}.md").exists()


def test_active_limit(store: PlanStore) -> None:
    for i in range(MAX_ACTIVE_PLANS):
        store.create(
            title=f"Plan {i}",
            summary="x",
            steps=[{"title": "do"}],
        )
    with pytest.raises(PlanLimitError):
        store.create(title="overflow", summary="x", steps=[{"title": "y"}])


def test_active_limit_is_per_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chat hitting its own MAX_ACTIVE_PLANS cap must NOT block creation in
    a different chat. Pre-fix the cap was global and any active plan from a
    long-forgotten chat would refuse new plans everywhere else."""
    monkeypatch.delenv("CODEAGENTS_PLANS_DIR", raising=False)
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    store = PlanStore.global_default()
    for i in range(MAX_ACTIVE_PLANS):
        store.create(
            title=f"chat-A {i}",
            summary="x",
            steps=[{"title": "do"}],
            chat_id="chatA",
        )
    with pytest.raises(PlanLimitError):
        store.create(
            title="overflow A",
            summary="x",
            steps=[{"title": "y"}],
            chat_id="chatA",
        )
    # Second chat starts with a fresh quota.
    other = store.create(
        title="first in chat B",
        summary="x",
        steps=[{"title": "y"}],
        chat_id="chatB",
    )
    assert other.chat_id == "chatB"


def test_mark_step_progresses_status(store: PlanStore) -> None:
    plan = store.create(
        title="T",
        summary="s",
        steps=[{"title": "a"}, {"title": "b"}],
    )
    started = store.mark_step(plan.id, 1, "in_progress")
    assert started.status == "building"
    done1 = store.mark_step(plan.id, 1, "done")
    assert done1.steps[0].status == "done"
    assert done1.status == "building"  # not yet complete
    done2 = store.mark_step(plan.id, 2, "done")
    assert done2.status == "completed"
    assert done2.is_complete


def test_patch_plan_preserves_existing_step_status(store: PlanStore) -> None:
    plan = store.create(
        title="T",
        summary="s",
        steps=[{"title": "alpha"}, {"title": "beta"}],
    )
    store.mark_step(plan.id, 1, "done")
    patched = store.patch(
        plan.id,
        steps=[{"title": "alpha"}, {"title": "gamma"}, {"title": "beta"}],
    )
    by_title = {s.title: s for s in patched.steps}
    assert by_title["alpha"].status == "done"
    assert by_title["gamma"].status == "pending"
    assert by_title["beta"].status == "pending"
    assert [s.n for s in patched.steps] == [1, 2, 3]


def test_reject_marks_status(store: PlanStore) -> None:
    plan = store.create(title="T", summary="s", steps=[{"title": "a"}])
    rejected = store.reject(plan.id)
    assert rejected.status == "rejected"


def test_delete_plan_removes_files(store: PlanStore) -> None:
    plan = store.create(title="T", summary="s", steps=[{"title": "a"}])
    assert store.delete(plan.id) is True
    with pytest.raises(PlanNotFoundError):
        store.load(plan.id)


def test_create_plan_tool_via_handler(workspace: Workspace, store: PlanStore) -> None:
    out = create_plan_tool(
        workspace,
        {
            "title": "Plan from tool",
            "summary": "Backend test of the agent-facing handler.",
            "steps": [
                {"title": "Step 1", "detail": "do A"},
                {"title": "Step 2", "detail": "do B"},
            ],
            "chat_id": "chat-x",
        },
    )
    assert "error" not in out, out
    assert out["title"] == "Plan from tool"
    assert out["total_steps"] == 2
    assert "markdown" in out
    plan = store.load(out["id"])
    assert plan.chat_id == "chat-x"


def test_plan_tools_expose_full_json_schema(workspace: Workspace) -> None:
    # Regression: without an ``mcp_input_schema`` the agent's argument validator
    # treats every plan-tool call as "extra args" and rejects it before the
    # handler runs (see chat def6d2354e5e47559431b57b: 3× rejected create_plan).
    registry = ToolRegistry()
    register_code_tools(registry, workspace)
    expected = {
        "create_plan": {"title", "summary", "steps"},
        "patch_plan": {"plan_id"},
        "mark_step": {"plan_id", "step_n", "status"},
        "list_plans": set(),
    }
    for name, required in expected.items():
        spec = registry.get(name)
        assert spec is not None, f"{name} not registered"
        schema = spec.mcp_input_schema or {}
        props = set((schema.get("properties") or {}).keys())
        assert required.issubset(props), (
            f"{name} schema missing required props: {required - props}"
        )


def test_create_plan_tool_validation(workspace: Workspace, store: PlanStore) -> None:
    bad = create_plan_tool(workspace, {"title": "T", "summary": "s", "steps": []})
    assert "error" in bad
    bad2 = create_plan_tool(
        workspace, {"title": "T", "summary": "s", "steps": [{"detail": "no title"}]}
    )
    assert "error" in bad2


def test_mark_step_tool_validates_status(workspace: Workspace, store: PlanStore) -> None:
    plan = store.create(title="T", summary="s", steps=[{"title": "a"}])
    bad = mark_step_tool(
        workspace, {"plan_id": plan.id, "step_n": 1, "status": "weird"}
    )
    assert "error" in bad
    ok = mark_step_tool(
        workspace, {"plan_id": plan.id, "step_n": 1, "status": "done"}
    )
    assert ok["status"] == "completed"


def test_patch_plan_tool_requires_a_field(workspace: Workspace, store: PlanStore) -> None:
    plan = store.create(title="T", summary="s", steps=[{"title": "a"}])
    bad = patch_plan_tool(workspace, {"plan_id": plan.id})
    assert "error" in bad


def test_list_plans_tool_filters(workspace: Workspace, store: PlanStore) -> None:
    p1 = store.create(title="A", summary="s", steps=[{"title": "x"}])
    p2 = store.create(title="B", summary="s", steps=[{"title": "y"}])
    store.reject(p2.id)
    out_all = list_plans_tool(workspace, {"status": "all"})
    assert len(out_all["plans"]) == 2
    out_active = list_plans_tool(workspace, {"status": "active"})
    ids = {p["id"] for p in out_active["plans"]}
    assert p1.id in ids and p2.id not in ids
    out_rej = list_plans_tool(workspace, {"status": "rejected"})
    assert {p["id"] for p in out_rej["plans"]} == {p2.id}


def test_plan_markdown_renders_steps(store: PlanStore) -> None:
    plan = store.create(
        title="My plan",
        summary="One paragraph of context.",
        steps=[{"title": "First", "detail": "Do the thing"}],
    )
    md = plan.to_markdown()
    assert "# My plan" in md
    assert "1. [ ] **First**" in md
    assert "Do the thing" in md

def test_short_agent_plan_scoped_and_resumable(workspace, store):
    workspace.chat_id = "current-chat"
    steps = [{"title": f"Step {i}"} for i in range(7)]
    assert "error" in create_plan_tool(workspace, {"title": "Too long", "steps": steps * 2})
    with plan_tool_scope("checklist"):
        created = create_plan_tool(workspace, {"title": "Build the game", "steps": steps})
    plan_id = created["id"]
    assert "error" in patch_plan_tool(workspace, {"plan_id": plan_id, "steps": steps * 2})
    args = {"plan_id": plan_id, "step_n": 1, "status": "done", "note": "Found SDK in /tmp/sdk"}
    marked = mark_step_tool(workspace, args)
    assert "/tmp/sdk" in marked["checklist"] and "[pending] Step 1" in marked["checklist"]
    from codeagents.core.orchestrator import AgentCore
    agent = AgentCore.from_workspace(workspace.root)
    try:
        agent.workspace.chat_id = workspace.chat_id
        messages = [{"role": "user", "content": "Continue"}]
        agent._append_environment_note(messages, mode="agent")
        assert plan_id in messages[0]["content"] and "/tmp/sdk" in messages[0]["content"]
        assert "[done]" in agent._active_plan_digest()
    finally:
        agent.shutdown()
    workspace.chat_id = "another-chat"
    assert "error" in mark_step_tool(workspace, args)
    assert "error" in patch_plan_tool(workspace, {"plan_id": plan_id, "title": "Other"})


def test_versions_survive_restart_and_keep_removed_steps(store):
    plan = store.create(title="Game", summary="First milestone", steps=[
        {"title": "Find SDK", "detail": "Locate headers"}, {"title": "Build"},
    ])
    store.mark_step(plan.id, 1, "in_progress")
    store.mark_step(plan.id, 1, "done", note="/lib/sdk")
    store.mark_step(plan.id, 1, "done", note="/lib/sdk")
    store.patch(plan.id, title="Game window", steps=[{"title": "Build"}])
    store.reject(plan.id)
    reopened = PlanStore(root=store.flat_root)
    history = reopened.history(plan.id)
    assert [v["action"] for v in history] == ["created", "step", "step", "edited", "rejected"]
    assert history[1]["snapshot"]["steps"][0]["status"] == "in_progress"
    assert history[2]["snapshot"]["steps"][0]["note"] == "/lib/sdk"
    assert history[2]["snapshot"]["steps"][0]["detail"] == "Locate headers"
    assert history[2]["step_n"] == 1
    assert history[3]["snapshot"]["title"] == "Game window"
    assert [s["title"] for s in history[3]["snapshot"]["steps"]] == ["Build"]
    assert history[-1]["snapshot"] == reopened.load(plan.id).to_dict()
    times = [v["snapshot"]["updated_at"] for v in history]
    assert times == sorted(times) and all(times)


def test_legacy_plan_history_starts_at_last_known_state(store):
    import json
    plan = store.create(title="Legacy", summary="", steps=[{"title": "A"}])
    path = store.flat_root / f"{plan.id}.json"
    path.write_text(json.dumps({k: v for k, v in plan.to_dict().items() if k != "kind"}))
    assert store.load(plan.id).kind == "plan"
    original = store.history(plan.id)
    assert original == [{"action": "baseline", "snapshot": plan.to_dict()}]
    store.mark_step(plan.id, 1, "done", note="verified")
    assert store.history(plan.id)[:-1] == original


def test_checklist_can_reopen_completed_work_and_clear_steps(workspace, store):
    workspace.chat_id = "checklist"
    args = {"title": "Verify output", "steps": [{"title": "Verify"}]}
    formal_id = create_plan_tool(workspace, args)["id"]
    with plan_tool_scope("checklist"):
        checklist = create_plan_tool(workspace, args)
        checklist_id = checklist["id"]
        assert checklist_id != formal_id
        assert create_plan_tool(workspace, args)["id"] == checklist_id
        assert "error" in patch_plan_tool(workspace, {"plan_id": formal_id, "steps": []})
        assert mark_step_tool(workspace, {
            "plan_id": checklist_id, "step_n": 1, "status": "done", "note": "old output verified",
        })["status"] == "completed"
        assert mark_step_tool(workspace, {
            "plan_id": checklist_id, "step_n": 1, "status": "pending",
        })["status"] == "building"
        assert store.load(checklist_id).steps[0].note == ""
        invalid = patch_plan_tool(workspace, {"plan_id": checklist_id, "steps": [
            {"title": "A", "previous_step_n": 1}, {"title": "B", "previous_step_n": 1},
        ]})
        assert "error" in invalid
        assert store.load(checklist_id).steps[0].title == "Verify"
        assert patch_plan_tool(workspace, {"plan_id": checklist_id, "steps": []})["status"] == "completed"
        [listed] = list_plans_tool(workspace, {"status": "completed"})["plans"]
        assert listed["id"] == checklist_id and listed["total_steps"] == 0
    with plan_tool_scope("plan"):
        assert "error" in mark_step_tool(workspace, {"plan_id": checklist_id, "step_n": 1, "status": "done"})
        assert "error" in patch_plan_tool(workspace, {"plan_id": formal_id, "steps": []})
        assert [p["id"] for p in list_plans_tool(workspace, {})["plans"]] == [formal_id]


def test_concurrent_step_updates_each_get_a_revision(store):
    from concurrent.futures import ThreadPoolExecutor
    plan = store.create(title="Build", summary="", steps=[{"title": n} for n in ["A", "B"]])
    def mark(n):
        PlanStore(root=store.flat_root).mark_step(plan.id, n, "done")
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(mark, (1, 2)))
    rows = store.history(plan.id)
    assert {r["step_n"] for r in rows[1:]} == {1, 2}
    assert rows[-1]["snapshot"]["status"] == "completed"


def test_pre_kind_working_steps_reopen_in_agent_with_same_history(store):
    plan = store.create(title="Working steps", summary="", steps=[{"title": "Build"}],
                        chat_id="fixture", source_message=12)
    path = store._find_path(plan.id)
    raw = json.loads(path.read_text())
    del raw["kind"]
    for revision in raw["history"]:
        revision["snapshot"].pop("kind", None)
    path.write_text(json.dumps(raw))

    assert store.active(chat_id="fixture")[0].kind == "checklist"
    store.patch(plan.id, steps=[{"title": "Check cards"}], kind="checklist")
    assert store.load(plan.id).steps[0].title == "Check cards"
    assert store.history(plan.id)[0]["message_index"] == 12


def test_per_chat_lookup_keeps_exact_names_and_bucket_order(tmp_path):
    store = PlanStore(chats_dir=tmp_path)
    for chat_id in ("first", "second"):
        bucket = tmp_path / chat_id / "plans"
        bucket.mkdir(parents=True)
        payload = {"id": "PlanA", "chat_id": chat_id, "title": chat_id}
        (bucket / "PlanA.json").write_text(json.dumps(payload), encoding="utf-8")
    first = next(tmp_path.iterdir()).name
    assert store.load("PlanA").chat_id == first
    with pytest.raises(PlanNotFoundError):
        store.load("plana")

    dotfile = tmp_path / first / "plans" / ".json"
    dotfile.write_text('{"id": ".json", "title": "legacy"}', encoding="utf-8")
    assert store.load(".json").title == "legacy"
