"""Compaction tests use synthetic history and a sandbox-sized temporary workspace."""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from codeagents.core.config import ProviderConfig
from codeagents.core.conversation.compaction import (
    PromptTooLarge,
    apply_saved_summary,
    archive_history,
    delete_spill_dir,
    prune_spill_dirs,
    spill,
    spill_dir,
    spill_pointer,
)
from codeagents.core.orchestrator import AgentCore
from codeagents.core.schemas import AssistantMessage, Chat, TextContent, ThinkingContent, UserMessage


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "isolated-chats"))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    agent = AgentCore.from_workspace(workspace)
    agent.workspace.chat_id = "synthetic-chat"
    monkeypatch.setattr(agent.runtime, "count_prompt_tokens", lambda *args, **kwargs: None)
    monkeypatch.setattr(agent.runtime, "chat_stream", Mock(side_effect=AssertionError("live inference")))
    return agent


def _use_provider(agent, provider):
    config = replace(agent.config, providers={**agent.config.providers, provider.id: provider})
    agent.config = agent.runtime.app_config = agent.runtime.providers.config = config
    return agent.runtime.providers.get(provider.id)


def _archive_chain(system_text: str) -> list[dict]:
    pointer = re.search(r"(?:Compacted history evidence[^\n]*?|Original (?:reasoning|arguments) saved:)"
                        r"\s*read_file (\{[^\n]*\})\.", system_text)
    assert pointer is not None
    path = json.loads(pointer[1])["path"]
    messages = []
    while path:
        header, *rows = (json.loads(row) for row in Path(path).read_text().splitlines())
        chunks = defaultdict(list)
        for row in rows:
            chunks[row["message"]].append(row["json"])
        messages.extend(json.loads("".join(parts)) for parts in chunks.values())
        path = header["previous"]
    return messages


def _tool_batch(i, *, reasoning="", body="OK", arguments="{}"):
    ids = [f"call_{i}_a", f"call_{i}_b"]
    assistant = {
        "role": "assistant",
        "tool_calls": [
            {"id": ids[0], "type": "function", "function": {
                "name": "read_file", "arguments": arguments,
            }},
            {"id": ids[1], "type": "function", "function": {
                "name": "checks", "arguments": "{}",
            }},
        ],
    }
    if reasoning:
        assistant["reasoning_content"] = reasoning
    return [assistant, *[
        {"role": "tool", "tool_call_id": call_id, "content": content}
        for call_id, content in zip(ids, [body, "checks passed"])
    ]]


def test_tiered_evidence_covers_the_active_tool_chain_and_keeps_fresh_batch(agent, monkeypatch):
    model = agent.router.for_task("general")
    agent.token_budget.observe_context_window(model.name, 8192)
    raw_file = "line one\n" + "raw HTML <div> " * 900 + "exact middle evidence" + " tail " * 900
    raw_path = spill(spill_dir(agent.workspace.root, agent.workspace.chat_id), "call_0_a", raw_file)
    assert raw_path is not None
    capped = (
        'Title: Measurements from sample A\n' + "x" * 4000 + "\n" + spill_pointer(raw_path)
        + "\nExit status: 0"
    )
    raw_reasoning = "Decision: compare both measurements. " + "reasoning filler " * 1000
    call_args = json.dumps({"path": "measurements.html", "body": "argument " * 7000})
    old_batch = _tool_batch(0, reasoning=raw_reasoning, body=capped, arguments=call_args)
    log = "log start\n" + "filler " * 1000 + "raw log midpoint" + "filler " * 1000 + "\nlog end"
    logged_batch = _tool_batch(1, body=json.dumps({"exit_code": 2, "path": "check.log", "stderr": log}))
    fresh_batch = _tool_batch(9, reasoning="Use the fresh result.", body="exact recent result")
    original_request = {"role": "user", "content": "Read the measurements"}
    instruction = {"role": "user", "content": [
        {"type": "text", "text": "Use sample A only"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,c3ludGhldGlj"}},
    ]}
    messages = [
        {"role": "system", "content": "System instructions"}, original_request,
        {"role": "assistant", "content": "Which sample? " + "Previous answer. " * 2400},
        instruction, *old_batch, *logged_batch,
        *(message for i in range(2, 9) for message in _tool_batch(i)), *fresh_batch,
    ]
    agent._start_compaction_state(Chat.from_prompt("synthetic"), messages, "agent")
    # A harness-generated user-role message follows the real instruction.
    messages.extend([{"role": "assistant", "content": "Continuing."},
                     {"role": "user", "content": "Finish the current step."}])
    summariser = Mock(return_value="Sample A is the only valid source.")
    monkeypatch.setattr(agent, "_summarise_corpus", summariser)

    fitted, _ = agent._fit_context(messages, model=model, model_name=model.name, tool_schemas=None)
    request = agent._request_messages(fitted)
    summariser.assert_called_once()
    corpus = summariser.call_args.args[0]
    assert "call_0_a" in corpus and "call_0_b" in corpus
    assert "checks passed" in corpus and "read_file" in corpus
    assert "measurements.html" in corpus and str(raw_path) in corpus
    assert "Decision: compare both measurements." in corpus
    assert '"exit_code": 2' in corpus and '"path": "check.log"' in corpus
    assert "log start" in corpus and "log end" in corpus and "raw log midpoint" not in corpus
    assert raw_reasoning not in corpus and "argument " * 100 not in corpus and raw_file not in corpus
    assert len(corpus) < 8000
    assert any(message is instruction for message in request)
    fresh_call = {k: v for k, v in fresh_batch[0].items() if k != "reasoning_content"}
    assert request[-5:-2] == [fresh_call, *fresh_batch[1:]] and request[-1] == messages[-1]
    assert [m["role"] for m in request].count("system") == 1
    pending = []
    for message in request:
        if message["role"] == "tool":
            assert message["tool_call_id"] in pending
            pending.remove(message["tool_call_id"])
        else:
            assert not pending
            pending = [call["id"] for call in message.get("tool_calls", [])]
    assert not pending
    evidence = _archive_chain(request[0]["content"])
    assert all(message in evidence for message in [*old_batch, *logged_batch])
    assert "exact middle evidence" in raw_path.read_text()


def test_omitted_persisted_thinking_reaches_local_compaction_and_survives_pruning(agent):
    model = agent.router.for_task("general")
    agent.token_budget.observe_context_window(model.name, 2048)
    reasoning = "Stored decision: test the second endpoint. " + "background " * 1000
    chat = Chat(messages=[
        UserMessage(index=0, content=[TextContent(text="Check endpoints")]),
        AssistantMessage(index=1, content=[
            TextContent(text="Old answer " * 3000), ThinkingContent(thinking=reasoning),
        ]),
        AssistantMessage(index=2, content=[TextContent(text="Opened the test runner.")]),
        UserMessage(index=3, content=[TextContent(text="Surface any failure")]),
    ], meta={"last_run": {"status": "cancelled"}})
    messages = chat.to_openai_messages()
    assert all("reasoning_content" not in m for m in messages)
    agent._start_compaction_state(chat, messages, "agent")
    fitted, _ = agent._fit_context(messages, model=model, model_name=model.name, tool_schemas=None)
    request = agent._request_messages(fitted)
    agent.runtime.chat_stream.assert_not_called()
    assert request[-1] is messages[-1]
    saved = _archive_chain(request[0]["content"])
    assert {**messages[1], "reasoning_content": reasoning} in saved
    assert "Stored decision: test the second endpoint." in request[0]["content"]
    assert reasoning not in request[0]["content"]

    directory = spill_dir(agent.workspace.root, agent.workspace.chat_id)
    os.utime(directory, (0, 0))
    assert prune_spill_dirs(agent.workspace.root) == 0
    assert _archive_chain(request[0]["content"]) == saved
    assert delete_spill_dir(agent.workspace.root, agent.workspace.chat_id)
    assert not directory.exists()


def test_summary_replay_rejects_interior_changes_or_ambiguous_coverage(tmp_path):
    batch = _tool_batch(0, reasoning="comparison selected")
    messages = [{"role": "user", "content": "Start"}, *batch,
                {"role": "user", "content": "Continue"}]
    evidence = archive_history(tmp_path, batch, previous=None)
    assert evidence is not None
    # Fingerprints from the legacy writer, before checkpoints stored seen_users.
    record = {
        "text": "[summary v1] comparison",
        "start_key": "call:call_0_a",
        "end_key": "tool:call_0_b",
        "kind": "conversation",
        "evidence": str(evidence),
        "history_keys": [
            "282d485d205cbe94165a0f8e4f73990bf196d1b20ea2a9e81e54b8c0620eaca6",
            "4c4f41a598aa86b84a2c793f32e7150fd81e9f273f53fad32461b3280a5fe8e9",
            "1561ba2e72b46ceea759867fda8175aee56c9b1b1efbe42ee654059ff47fcda0",
        ],
    }
    assert apply_saved_summary(messages, record) is not None
    changed = [*messages[:2], {**batch[1], "content": "different result"}, *messages[3:]]
    assert apply_saved_summary(changed, record) is None
    assert apply_saved_summary([messages[0], *batch, *batch, messages[-1]], record) is None


def test_archive_failure_preserves_history_and_refuses_overflow(agent, monkeypatch):
    model = agent.router.for_task("general")
    agent.token_budget.observe_context_window(model.name, 2048)
    messages = [{"role": "user", "content": "Previous task"},
                {"role": "assistant", "content": "unrecoverable if removed " * 5000},
                {"role": "user", "content": "New instruction"}]
    monkeypatch.setattr("codeagents.core.orchestrator.archive_history", Mock(return_value=None))
    with pytest.raises(PromptTooLarge):
        agent._fit_context(messages, model=model, model_name=model.name, tool_schemas=None)
    assert "unrecoverable if removed" in messages[1]["content"]
    agent.runtime.chat_stream.assert_not_called()


def test_interrupt_extends_the_compacted_prefix(agent):
    model = agent.router.for_task("general")
    messages = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Previous task"},
        {"role": "assistant", "content": "Old information " * 4_000},
        {"role": "user", "content": "Current task"},
    ]
    agent._start_compaction_state(Chat.from_prompt("synthetic"), messages, "agent")
    fitted, _ = agent._fit_context(messages, model=model, model_name=model.name, tool_schemas=None)
    agent._context.mark_dispatched(fitted)
    wire = agent._request_messages(fitted)
    assert len(fitted) < len(messages)
    assert agent._last_estimate <= 10_000

    latest = {"role": "user", "content": "Steer the agent."}
    continued = [{**message} for message in messages] + [
        {"role": "assistant", "content": "Partial response."},
        latest,
    ]
    chat = Chat.from_prompt("synthetic")
    chat.meta["last_run"] = {"status": "cancelled"}
    agent._start_compaction_state(chat, continued, "agent")
    resumed, notices = agent._fit_context(continued, model=model, model_name=model.name, tool_schemas=None)
    assert agent._request_messages(resumed) == [*wire, *continued[-2:]]
    assert resumed[-1] is latest
    assert not notices
    agent.runtime.chat_stream.assert_not_called()


def test_cancelled_chat_after_restart_uses_the_normal_start_budget(agent):
    model = agent.router.for_task("general")
    agent.token_budget.observe_context_window(model.name, 100_000)
    latest = {"role": "user", "content": "Continue from here."}
    messages = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Previous task"},
        {"role": "assistant", "content": "Old information " * 8_000},
        latest,
    ]
    chat = Chat.from_prompt("synthetic", meta={"last_run": {"status": "cancelled", "model": model.name}})
    agent._start_compaction_state(chat, messages, "agent")
    fitted, _ = agent._fit_context(messages, model=model, model_name=model.name, tool_schemas=None)
    assert fitted[-1] is latest
    assert agent._last_estimate <= 10_000


def test_cancelled_history_on_another_model_is_fitted_before_the_first_request(agent):
    model = agent.router.for_task("maternion/sage-a1.5:35b")
    agent.token_budget.observe_context_window(model.name, 32_768)
    agent._last_model = "inkling-2-mini:26b-a5b-nvfp4"
    latest = {"role": "user", "content": "Continue with the current task."}
    messages = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Read the source."},
        {"role": "assistant", "content": "historical " * 23_950},
        latest,
    ]
    chat = Chat.from_prompt("synthetic", meta={
        "last_run": {"status": "cancelled", "model": agent._last_model},
    })
    agent._start_compaction_state(chat, messages, "agent")
    fitted, _ = agent._fit_context(messages, model=model, model_name=model.name, tool_schemas=None)
    first = agent._request_messages(fitted)
    first_tokens = agent._last_estimate
    followup = _tool_batch(1, body="New result")
    fitted, _ = agent._fit_context([*fitted, *followup], model=model, model_name=model.name, tool_schemas=None)
    second = agent._request_messages(fitted)
    assert first_tokens <= 10_000, (first_tokens, agent._last_estimate)
    assert second[:len(first)] == first
    assert latest in second
    agent.runtime.chat_stream.assert_not_called()


def test_compaction_keeps_the_sent_plan_and_summary_during_the_next_tool_call(agent, monkeypatch):
    model = agent.router.for_task("general")
    agent.token_budget.observe_context_window(model.name, 32_768)
    plan = Mock(return_value="Initial checklist")
    monkeypatch.setattr(agent, "_active_plan_digest", plan)
    monkeypatch.setattr(agent, "_summarise_corpus", Mock(return_value="Previous findings"))
    messages = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Inspect the workspace."},
        {"role": "assistant", "content": "historical " * 25_000},
        {"role": "user", "content": "Check the remaining files."},
    ]
    agent._start_compaction_state(Chat.from_prompt("synthetic"), messages, "agent")
    fitted, _ = agent._fit_context(messages, model=model, model_name=model.name, tool_schemas=None)
    first = agent._request_messages(fitted)
    assert "Initial checklist" in first[0]["content"]
    plan.return_value = "Checklist updated by a tool"
    fitted, notices = agent._fit_context(
        [*fitted, *_tool_batch(1, body="Plan updated")], model=model, model_name=model.name, tool_schemas=None,
    )
    assert agent._request_messages(fitted)[:len(first)] == first
    assert not notices


def test_completed_followup_reuses_the_local_fit_when_the_raw_history_matches(agent):
    model = agent.router.for_task("general")
    agent.token_budget.observe_context_window(model.name, 32_768)
    messages = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Read the source."},
        {"role": "assistant", "content": "historical " * 23_950},
        {"role": "user", "content": "Check the remaining files."},
    ]
    interrupted = Chat.from_prompt("synthetic", meta={"last_run": {"status": "cancelled"}})
    agent._start_compaction_state(interrupted, messages, "agent")
    fitted, _ = agent._fit_context(messages, model=model, model_name=model.name, tool_schemas=None)
    agent._context.mark_dispatched(fitted)
    first = agent._request_messages(fitted)
    assert "Compacted history evidence" in first[0]["content"] and agent.context_summary_meta is None

    tail = [
        {"role": "assistant", "content": "The checks passed."},
        {"role": "user", "content": "Show the remaining work. " + "more " * 11_000},
    ]
    restored = [{**message} for message in messages] + tail
    completed = Chat.from_prompt("synthetic", meta={"last_run": {"status": "completed", "model": model.name}})
    agent._start_compaction_state(completed, restored, "agent")
    fitted, notices = agent._fit_context(restored, model=model, model_name=model.name, tool_schemas=None)
    assert agent._request_messages(fitted) == [*first, *tail]
    assert 10_000 < agent._last_estimate < 24_576 and not notices
    agent.runtime.chat_stream.assert_not_called()


def test_tool_share_keeps_an_entire_fresh_batch_when_the_window_has_room(agent):
    model = agent.router.for_task("general")
    agent.token_budget.observe_context_window(model.name, 32768)
    batches = [_tool_batch(i, body=f'{{"path": "sample-{i}", "stdout": "' + "sample " * 1800 + '"}')
               for i in range(3)]
    # The three results are parallel calls in one assistant turn.
    calls = [b[0]["tool_calls"][0] for b in batches]
    results = [b[1] for b in batches]
    messages = [{"role": "system", "content": "System"}, {"role": "user", "content": "Inspect"},
                {"role": "assistant", "tool_calls": calls}, *results]
    before_tools, before_other = agent.token_budget.estimate_raw_parts(messages=messages)
    assert before_tools > 4_000 and before_tools + before_other < 10_000

    fitted, _ = agent._fit_context(messages, tool_schemas=None, model=model, model_name=model.name)
    request = agent._request_messages(fitted)
    assert request[-4:] == [messages[-4], *results]
    agent.runtime.chat_stream.assert_not_called()


def test_window_pressure_archives_a_fresh_batch_and_indexes_each_result(agent):
    model = agent.router.for_task("general")
    agent.token_budget.observe_context_window(model.name, 6_144)
    batches = [_tool_batch(i, body=f'{{"path": "sample-{i}", "selection_id": "selection-{i}", "stdout": "'
                            + "sample " * 2900 + '"}') for i in range(3)]
    calls = [batch[0]["tool_calls"][0] for batch in batches]
    results = [batch[1] for batch in batches]
    messages = [{"role": "system", "content": "System"}, {"role": "user", "content": "Inspect"},
                {"role": "assistant", "tool_calls": calls}, *results]

    fitted, _ = agent._fit_context(messages, tool_schemas=None, model=model, model_name=model.name)
    request = agent._request_messages(fitted)
    assert agent._last_estimate < 6_144
    assert request[-4]["tool_calls"] == calls
    assert [m["tool_call_id"] for m in request[-3:]] == [c["id"] for c in calls]
    assert all(f'"selection_id": "selection-{i}"' in row["content"] for i, row in enumerate(request[-3:]))
    assert all(result in _archive_chain(request[0]["content"]) for result in results)
    archive = next(spill_dir(agent.workspace.root, agent.workspace.chat_id).glob("history-*.jsonl"))
    header, *rows = map(json.loads, archive.read_text().splitlines())
    assert header["tool_results"] == 3
    outcomes = {row["call_id"]: row["outcome"] for row in rows if "outcome" in row}
    assert set(outcomes) == {c["id"] for c in calls}
    assert all(f'"path": "sample-{i}"' in outcomes[c["id"]] for i, c in enumerate(calls))
    agent.runtime.chat_stream.assert_not_called()


def test_read_for_edit_payload_survives_the_first_model_request(agent):
    model = agent.router.for_task("general")
    agent.token_budget.observe_context_window(model.name, 32_768)
    selection = "1-80-current-file-hash"
    body = json.dumps({
        "path": "game.cpp", "selection_id": selection, "total_lines": 80,
        "loop_guard": "Use this selection and change approach instead of repeating the read.",
        "content": "\n".join(f"{i:3}|    update_player({5 * i}, {7 * i});" for i in range(1, 81)),
    })
    call, result, _ = _tool_batch(0, body=body)
    call["tool_calls"][0]["function"] = {
        "name": "read_file", "arguments": '{"path":"game.cpp","offset":1,"limit":80,"for_edit":true}',
    }
    schemas = [{"type": "function", "function": {"name": "read_file", "description": "detail " * 3300}}]
    messages = [{"role": "system", "content": "System"}, {"role": "user", "content": "Update game.cpp"}, call, result]
    tools, other = agent.token_budget.estimate_raw_parts(messages=messages, tools=schemas)
    assert 4_000 < tools < tools + other < 10_000

    fitted, _ = agent._fit_context(messages, tool_schemas=schemas, model=model, model_name=model.name)
    wire = agent._request_messages(fitted)
    assert wire[-2:] == [call, result]
    assert json.loads(wire[-1]["content"])["selection_id"] == selection

    next_call, next_result, _ = _tool_batch(1, body='{"exit_code": 0, "stdout": "compiled successfully"}')
    fitted, _ = agent._fit_context([*fitted, next_call, next_result], tool_schemas=schemas,
                                   model=model, model_name=model.name)
    assert agent._request_messages(fitted)[-4:] == [call, result, next_call, next_result]


@pytest.mark.parametrize("oversized", [False, True])
@pytest.mark.parametrize("name", ["qwen3.6:synthetic", "fixture/sage:35b"])
def test_native_qwen_budgets_latest_reasoning_and_keeps_the_original_transcript(
    agent, monkeypatch, oversized, name,
):
    fixture = ProviderConfig(id="fixture", kind="ollama")
    model = replace(agent.router.for_task("general"), name=name, provider=fixture.id)
    adapter = _use_provider(agent, fixture)
    metadata = {"renderer": "qwen3.5"} if name == "fixture/sage:35b" else {}
    monkeypatch.setattr(adapter, "_ollama_metadata", lambda _: metadata)
    agent.token_budget.observe_context_window(model.name, 32768)
    recent = "Inspect the newest result. " * (2400 if oversized else 30)
    chat = Chat(messages=[
        UserMessage(index=0, content=[TextContent(text="Check results")]),
        AssistantMessage(index=1, content=[ThinkingContent(thinking="Old private reasoning.")]),
        AssistantMessage(index=2, content=[ThinkingContent(thinking=recent)]),
        UserMessage(index=3, content=[TextContent(text="Continue")]),
    ])
    messages = chat.to_openai_messages()
    agent._start_compaction_state(chat, messages, "agent")
    fitted, _ = agent._fit_context(messages, tool_schemas=None, model=model, model_name=model.name)
    request = agent._request_messages(fitted)
    replayed = [m["reasoning_content"] for m in request if "reasoning_content" in m]
    assert len(replayed) == 1
    assert "Old private reasoning." not in str(request)
    assert agent._last_raw_estimate == agent.token_budget.estimate_raw(messages=request, extra_text=replayed[0])
    assert chat.messages[1].content[0].thinking == "Old private reasoning."
    assert chat.messages[2].content[0].thinking == recent
    if oversized:
        archive = _archive_chain(replayed[0])
        assert archive[0]["reasoning_content"] == recent
        assert agent._last_estimate < 6_000
    else:
        assert replayed == [recent]


@pytest.mark.parametrize("kind", ["anthropic", "ollama"])
def test_large_completed_arguments_keep_pairing_and_signed_inputs(agent, kind):
    fixture = ProviderConfig(id="fixture", kind=kind)
    model = replace(agent.router.for_task("general"), provider=fixture.id)
    _use_provider(agent, fixture)
    agent.token_budget.observe_context_window(model.name, 32768)
    arguments = json.dumps({"path": "sample.py", "content": "new source line\n" * 1800})
    message, result, check = _tool_batch(0, arguments=arguments)
    prefix = [{"role": "system", "content": "System"}, {"role": "user", "content": "Update sample.py"}]
    messages = [*prefix, message, result, check]
    fitted, _ = agent._fit_context(messages, tool_schemas=None, model=model, model_name=model.name)
    request = agent._request_messages(fitted)
    call = request[-3]["tool_calls"][0]
    assert call["id"] == result["tool_call_id"]
    assert call["function"]["name"] == "read_file"
    assert request[:2] == prefix and request[-2:] == [result, check]
    if kind == "anthropic":
        assert call == message["tool_calls"][0]
    else:
        preview = json.loads(call["function"]["arguments"])
        assert preview["path"] == "sample.py" and "content" not in preview
        assert _archive_chain(preview["_codeagents_evidence"])[0]["tool_calls"] == [message["tool_calls"][0]]
    agent.runtime.chat_stream.assert_not_called()


def test_execution_cap_keeps_exact_results_until_chat_deletion(agent):
    model = agent.router.for_task("general")
    agent.token_budget.observe_context_window(model.name, 2048)
    raw = json.dumps({"exit_code": 2, "stderr": "fail\r\n" * 2400 + "end\u00a0"}, ensure_ascii=False)
    capped = agent._cap_result(raw, "call_0", model.name)
    assert raw not in capped and "Exact output:" in capped
    directory = spill_dir(agent.workspace.root, agent.workspace.chat_id)
    exact, = directory.glob("call_0-result-*.raw")
    assert exact.read_bytes() == raw.encode()
    os.utime(directory, (0, 0))
    assert prune_spill_dirs(agent.workspace.root) == 0
    assert delete_spill_dir(agent.workspace.root, agent.workspace.chat_id)


def test_refused_shell_draft_is_recoverable_without_repeating_it_in_the_prompt(agent):
    model = agent.router.for_task("general")
    command = "rm -f demo.cpp && cat > demo.cpp <<'EOF'\n" + "// пример\r\n" * 1500 + "EOF\n"
    refusal = "bash refuses commands containing 'rm'."
    raw = json.dumps({"error": refusal, "command": command}, ensure_ascii=False)
    shown = json.loads(agent._cap_result(raw, "call_0", model.name, tool_name="bash"))
    assert shown["error"] == refusal and len(json.dumps(shown)) < 1000
    draft = Path(shown["command_path"])
    assert draft.parent == spill_dir(agent.workspace.root, agent.workspace.chat_id)
    assert draft.read_bytes() == command.encode()
    assert draft.stat().st_mode & 0o111 == 0
    short = json.dumps({"error": refusal, "command": "rm tiny"})
    assert agent._cap_result(short, "call_1", model.name, tool_name="bash") == short


def test_shell_binary_and_verbose_output_stay_pageable_outside_the_prompt(agent):
    model = agent.router.for_task("general")
    agent.token_budget.observe_context_window(model.name, 100_000)
    for stdout in ("game: Mach-O executable\n" + "\0\0\ufffd\x01" * 4000 + "\nDONE",
                   "game: compiler log\n" + "compiled a unit\n" * 4000 + "DONE"):
        raw = json.dumps({"exit_code": 1, "cwd": "/workspace", "stdout": stdout,
                          "stderr": "E23 missing library"}, ensure_ascii=False)
        capped = agent._cap_result(raw, "call_a", model.name, tool_name="bash")
        shown = json.loads(capped)
        assert len(capped) < 7000 and "\0" not in shown["stdout"]
        assert shown["stdout"].startswith("game:") and shown["stdout"].endswith("DONE")
        assert shown["exit_code"] == 1 and shown["stderr"] == "E23 missing library"
        assert shown["cwd"] == "/workspace"
        assert Path(shown["exact_output_path"]).read_bytes() == raw.encode()
        assert Path(shown["output_path"]).is_file()
        assert agent._cap_result(raw, "call_b", model.name, tool_name="bash") == capped
    small = json.dumps({"exit_code": 0, "stdout": "working", "stderr": ""})
    assert agent._cap_result(small, "call_c", model.name, tool_name="bash") == small


@pytest.mark.parametrize("cached", [0, 9_000])
def test_warm_tool_prefix_survives_small_steps_until_working_budget_is_full(agent, cached):
    model = agent.router.for_task("maternion/sage-a1.5:35b")
    agent.token_budget.observe_context_window(model.name, 32_768)
    limit = 24_576
    messages = [{"role": "system", "content": "System"}, {"role": "user", "content": "Inspect."}]
    agent._start_compaction_state(Chat.from_prompt("Inspect."), messages, "agent")
    fitted, _ = agent._fit_context(messages, tool_schemas=None, model=model, model_name=model.name)
    previous = agent._request_messages(fitted)
    rollovers = []
    for i in range(70):
        agent._cached_prompt_tokens = min(agent._last_estimate, cached)
        file = "check.py" if i % 2 else "make_probe.py"
        batch = _tool_batch(i, body=f"{file} read {i}: " + "sample " * 650)
        extended = [*fitted, *batch]
        size = agent.token_budget.estimate(model=model.name, messages=agent._request_messages(extended))
        fitted, notices = agent._fit_context(extended, tool_schemas=None, model=model, model_name=model.name)
        wire = agent._request_messages(fitted)
        if size > limit:
            assert notices and 15_000 < agent._last_estimate <= limit
            retained = [m["content"] for m in wire if m["role"] == "tool"]
            assert all(m["content"] in retained for m in previous[-12:] if m["role"] == "tool")
            rollovers.append(i)
        else:
            assert wire[:len(previous)] == previous and not notices, (size, notices)
        previous = wire
        if len(rollovers) == 2:
            break
    assert len(rollovers) == 2 and rollovers[1] - rollovers[0] >= 8, rollovers


def test_qwen_reuses_reasoning_across_related_tool_calls(agent):
    provider = ProviderConfig(id="local-qwen", kind="ollama")
    model = replace(agent.router.for_task("general"), provider=provider.id, name="qwen3.6:fixture")
    adapter = _use_provider(agent, provider)
    initial = [{"role": "system", "content": "System"}, {"role": "user", "content": "Fix the build."}]
    agent.token_budget.observe_context_window(model.name, 32768)
    agent._start_compaction_state(Chat.from_prompt("Fix the build."), initial, "agent")
    messages = initial
    previous = []
    for i in range(3):
        reasoning = f"The lookup in step {i} found its target."
        messages, _ = agent._fit_context([*messages, *_tool_batch(i, reasoning=reasoning)], tool_schemas=None,
                                         model=model, model_name=model.name)
        request = agent._request_messages(messages)
        wire = adapter._convert_messages(request, model_name=model.name)
        assert wire[:len(previous)] == previous
        assert len([m for m in wire if m.get("thinking")]) == i + 1
        assert wire[-3]["thinking"] == reasoning
        previous = wire


def test_compaction_keeps_observed_reused_build_paths_across_rollovers(agent):
    from codeagents.core.conversation.summarisation import collapse_messages

    root = "/opt/vendor SDK/v7"
    wrong = "/opt/guess/wrong"
    scan, found, _ = _tool_batch(0, body=json.dumps({"exit_code": 0, "stdout":
        f"{root}/include/vendor/Graphics.hpp\n{root}/lib/libgraphics.so"}))
    scan["tool_calls"] = [scan["tool_calls"][0]]
    scan["tool_calls"][0]["function"] = {"name": "bash", "arguments": '{"command":"find /opt"}'}
    build, error, _ = _tool_batch(1, body=json.dumps({"exit_code": 1, "stderr": "game.cpp:8: bad type"}))
    build["tool_calls"] = [build["tool_calls"][0]]
    build["tool_calls"][0]["function"] = {"name": "bash", "arguments": json.dumps({
        "command": f"c++ -I'{root}/include' -L'{root}/lib' -I{wrong} game.cpp"})}
    history = [{"role":"system","content":"System"},{"role":"user","content":"Fix build"},
               scan, found, build, error, *_tool_batch(2)]
    for i in range(3):
        compacted = collapse_messages(history, summarise=lambda _: "Fix game.cpp", keep_tail=3)
        assert compacted.applied
        summary = compacted.new_messages[compacted.head_idx]["content"]
        assert f"{root}/include" in summary and f"{root}/lib" in summary
        assert wrong not in summary
        history = [*compacted.new_messages, *_tool_batch(i + 3)]


def test_fitted_request_keeps_file_edit_after_stale_summary_and_many_reads(agent, monkeypatch):
    model = agent.router.for_task("general")
    agent.token_budget.observe_context_window(model.name, 8192)
    edit, result, _ = _tool_batch(0, body=json.dumps({"path": "src/main.cpp", "status": "edited"}))
    edit["tool_calls"] = [edit["tool_calls"][0]]
    edit["tool_calls"][0]["function"]["name"] = "edit_file"
    messages = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Repair the game"},
        edit, result,
        *(m for i in range(1, 46) for m in _tool_batch(i, body="test log " * 120)),
        {"role": "user", "content": "Continue work on the root source"},
    ]
    agent._start_compaction_state(Chat.from_prompt("synthetic"), messages, "agent")
    monkeypatch.setattr(agent, "_summarise_corpus", lambda *a, **kw: "Copy the old build source.")
    fitted, _ = agent._fit_context(messages, model=model, model_name=model.name, tool_schemas=None)
    system = agent._request_messages(fitted)[0]["content"]
    assert "Latest file writes reported by tools" in system
    assert '{"path": "src/main.cpp", "status": "edited"}' in system
    assert agent._request_messages(fitted)[-1]["content"] == "Continue work on the root source"


def test_user_turns_rotate_once_per_checkpoint_after_cold_replay(tmp_path):
    from copy import deepcopy

    from codeagents.core.conversation.compaction import checkpoint_record, render_compacted_prompt, smaller_prompts
    from codeagents.core.conversation.summarisation import collapse_messages

    def user(text):
        return {"role": "user", "content": text}

    def answer(text):
        return {"role": "assistant", "content": text}

    repeated = "  Проверить\n\n```cpp\n  return 1;\n```\n"
    attachment = user([{"type": "text", "text": "\nне менять  "}, {"type": "image_url", "image_url": {"url": "file:fixture.png"}}])
    original = [
        {"role": "system", "content": "system"}, user("first"), answer("Scanned files"),
        user(repeated), answer("Compiled"), attachment, answer("Test failed"),
        user("retry"), answer("Running"), answer("Result"),
    ]
    evidence = tmp_path / "archive"
    evidence.touch()

    def compact(history, raw):
        result = collapse_messages(history, summarise=None, keep_tail=2)
        assert result.applied
        saved = checkpoint_record(
            raw, result.new_messages, head=result.head_idx, tail_size=len(history) - result.tail_start,
            source=lambda m: m, kind="code", evidence=evidence,
        )
        assert saved
        restored = apply_saved_summary(deepcopy(raw), json.loads(json.dumps(saved)))
        assert restored == result.new_messages
        return saved, restored

    saved, first = compact(original, original)
    assert [m for m in first if m["role"] == "user"] == [m for m in original if m["role"] == "user"]
    assert all("seen_users" not in m for m in render_compacted_prompt(first, ""))
    assert not collapse_messages(first, summarise=None, keep_tail=2).applied

    new = [user(repeated), answer("Retrieved results"), user("compare\nthis\t"), answer("Inspected")]
    raw = deepcopy(original + new)
    replay = apply_saved_summary(raw, saved)
    assert replay == first + new
    second_saved, second = compact(replay, raw)
    assert [m for m in second if m["role"] == "user"] == new[::2]
    assert "Earlier requests and corrections" in second_saved["text"]
    assert "Test failed" in second_saved["text"] and "retry" in second_saved["text"]
    assert all([m for m in candidate if m["role"] == "user"] == new[::2]
               for candidate in smaller_prompts(second, pinned_user=second[-2]))
    edited = deepcopy(raw)
    edited[3]["content"] += " "
    assert apply_saved_summary(edited, second_saved) is None


def test_cold_run_keeps_only_current_generation_of_requests_verbatim(agent, monkeypatch):
    from copy import deepcopy

    model = agent.router.for_task("general")
    agent.token_budget.observe_context_window(model.name, 12_000)
    monkeypatch.setattr(agent, "_summarise_corpus", lambda *args, **kwargs: "Inspected the project.")
    history = [{"role": "system", "content": "System"}]
    turns = ["First task", "  Keep formatting\n\n    x = 1\n", "Same request", "Same request"]
    for text in turns:
        history.extend([{"role": "user", "content": text}, {"role": "assistant", "content": "old log " * 3500}])
    history.append({"role": "user", "content": "Finish the first part."})

    def fit(meta):
        raw = deepcopy(history)
        agent._context.last_fit = None  # API restart; only the persisted chat and checkpoint are available.
        chat = Chat.from_prompt("fixture", meta=meta)
        agent._start_compaction_state(chat, raw, "agent")
        fitted, _ = agent._fit_context(raw, model=model, model_name=model.name, tool_schemas=None)
        return [m["content"] for m in agent._request_messages(fitted) if m["role"] == "user"]

    assert fit({}) == [*turns, "Finish the first part."]
    saved = json.loads(json.dumps(agent.context_summary_meta))
    new = ["Same request", "  Пересобери\n\n\tпотом покажи лог.\n"]
    history.extend([{"role": "assistant", "content": "New work " * 3200}, {"role": "user", "content": new[0]}])
    history.extend([{"role": "assistant", "content": "More steps " * 7000}, {"role": "user", "content": new[1]}])
    assert fit({"context_summary": saved}) == new
    assert agent.context_summary_meta["text"].startswith("[summary v2]")


def test_unsent_fit_does_not_replace_the_warm_prefix():
    from codeagents.core.conversation.context_request import RequestContext

    context = RequestContext(start_fit_pending=True)
    original = [{"role": "system", "content": "System"}, {"role": "user", "content": "First"}]
    scope = ("fixture",)
    context.begin_fit(original)
    context.stage_fit(original, scope)
    context.mark_dispatched(original)

    candidate = [*original, {"role": "assistant", "content": "An unsent candidate"}]
    context.begin_fit(candidate)
    context.stage_fit(candidate, scope)
    context.mark_dispatched(candidate.copy())  # a different request was dispatched

    followup = [*original, {"role": "user", "content": "Resume"}]
    resumed, warm, _ = context.restore(followup, scope=scope, budget=8192, start_target=10_000, interrupted=True)
    assert warm
    assert resumed == followup and resumed[0] is original[0]
