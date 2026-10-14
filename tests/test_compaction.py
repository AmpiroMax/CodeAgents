"""Compaction without losing facts: spill files, saved summaries, task-aware prompts, pinned goal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from codeagents.core.conversation.compaction import (
    GOAL_NOTE_TAG,
    apply_saved_summary,
    goal_note,
    message_key,
    readable_text,
    spill,
    spill_dir,
    summary_record,
    with_goal_note,
)
from codeagents.core.conversation.summarisation import (
    summary_kind,
    summary_prompt,
    summary_target_tokens,
)
from codeagents.core.orchestrator import AgentCore, _elide_old_context
from codeagents.core.schemas import AssistantMessage, Chat, TextContent, UserMessage
from codeagents.surfaces.http.persistence import run_meta

WORDS = " ".join(f"alpha{j}" for j in range(500))  # ~1k tokens


# ── spill files ─────────────────────────────────────────────────────────


def test_spill_writes_pageable_text_once(tmp_path: Path) -> None:
    pdf = json.dumps({"source": "https://arxiv.org/pdf/2505.21864", "title": "DexUMI",
                      "text": "Mengda Xu, Han Zhang\n" + "x" * 5000})
    text = readable_text(pdf)
    assert 'title: "DexUMI"' in text and "--- text ---\nMengda Xu, Han Zhang" in text
    assert max(len(line) for line in text.splitlines()) <= 2000  # read_file pages by line

    directory = spill_dir(tmp_path, "chat/../1")
    assert directory == tmp_path / ".codeagents" / "spill" / "chat_1"
    path = spill(directory, "call_abc", pdf)
    assert path is not None and path.read_text(encoding="utf-8") == text
    path.write_text("kept", encoding="utf-8")
    assert spill(directory, "call_abc", pdf) == path and path.read_text() == "kept"


def test_elided_results_point_at_their_full_text(tmp_path: Path) -> None:
    body = json.dumps({"path": "game.js", "content": "line\n" * 400})
    messages: list[dict[str, Any]] = [{"role": "system", "content": "s"}]
    for i in range(6):
        messages.append({"role": "assistant", "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]})
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": body})
    messages.append({"role": "assistant", "content": "ok"})

    def spill_it(message: dict[str, Any]) -> str:
        path = spill(tmp_path, message["tool_call_id"], message["content"])
        return f'Full text saved: read_file {{"path": "{path}"}} (use offset/limit to page through it).'

    assert _elide_old_context(messages, keep_last=2, spill=spill_it) > 0
    stub = messages[2]["content"]
    assert '"path": "game.js"' in stub and '"preview": "line\\nline' in stub
    assert f'read_file {{"path": "{tmp_path / "c0.txt"}"}}' in stub
    assert (tmp_path / "c0.txt").read_text().count("line\n") == 400
    # A second pass leaves stubs alone (they would lose their identity fields).
    snapshot = json.dumps(messages)
    _elide_old_context(messages, keep_last=2, spill=spill_it)
    assert json.dumps(messages) == snapshot


def _agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, turns: list[list[dict[str, Any]]],
           summary: str = "- goal: build X") -> tuple[AgentCore, list[list[dict[str, Any]]], list[str]]:
    agent = AgentCore.from_workspace(tmp_path)
    script = iter(turns)
    requests: list[list[dict[str, Any]]] = []
    summary_prompts: list[str] = []

    def fake_stream(*, model, messages, tool_schemas=None, **_: Any):
        if str(messages[0].get("content", "")).startswith("Summarise this"):
            summary_prompts.append(messages[0]["content"])
            yield {"type": "delta", "content": summary}
        else:
            requests.append(json.loads(json.dumps(messages)))
            yield from next(script)
        yield {"type": "done"}

    monkeypatch.setattr(agent.runtime, "chat_stream", fake_stream)
    monkeypatch.setattr(agent.runtime, "loaded_context_length", lambda _m: None)
    monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _m: None)
    model = agent.router.for_task("general")
    agent.token_budget.observe_context_window(model.name, 32768)
    return agent, requests, summary_prompts


def test_capped_results_spill_their_full_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    big = "\n".join(f"row {i}: " + "v" * 60 for i in range(600))  # ~40k chars
    (tmp_path / "big.txt").write_text(big, encoding="utf-8")
    agent, _, _ = _agent(tmp_path, monkeypatch, [
        [{"type": "tool_call", "name": "read_file", "arguments": '{"path": "big.txt", "limit": 600}'}],
        [{"type": "delta", "content": "ok"}],
    ])
    chat = Chat(id="c9", messages=[UserMessage(index=0, content=[TextContent(text="read it")])])
    rows = [e for e in agent.complete_chat_stream(chat, task="general") if e.type == "tool_result"]
    result = rows[0].result
    assert "chars omitted from this tool result. Full text saved: read_file" in result
    saved = tmp_path / ".codeagents" / "spill" / "c9" / f"{rows[0].tool_call_id}.txt"
    assert "row 599: " in saved.read_text(encoding="utf-8")


# ── saved summaries ─────────────────────────────────────────────────────


def _long_history(n_pairs: int = 10) -> list[Any]:
    messages: list[Any] = [UserMessage(index=0, content=[TextContent(text="Build X. Keep it fast.")])]
    for i in range(n_pairs):
        messages.append(AssistantMessage(index=len(messages), content=[TextContent(text=f"a{i} {WORDS}")]))
        messages.append(UserMessage(index=len(messages), content=[TextContent(text=f"u{i} {WORDS}")]))
    return messages


def test_summary_is_saved_with_the_chat_and_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, requests, summary_prompts = _agent(
        tmp_path, monkeypatch,
        [[{"type": "delta", "content": "ok"}], [{"type": "delta", "content": "fine"}]],
    )
    history = _long_history()
    rows = list(agent.complete_chat_stream(Chat(id="c1", messages=history), task="general"))
    assert len(summary_prompts) == 1
    record = agent.context_summary_meta
    assert record["text"].startswith("[summary v1] - goal: build X")
    assert record["kind"] == "conversation" and record["start_key"] and record["end_key"]
    assert run_meta(agent, None)["context_summary"] == record  # persisted with the chat
    assert any("summary" in getattr(e, "message", "") for e in rows if e.type == "notice")

    # Next request: the history comes back from disk, plus the new turn.
    chat2 = Chat(
        id="c1",
        messages=[
            *history,
            AssistantMessage(index=len(history), content=[TextContent(text="ok")]),
            UserMessage(index=len(history) + 1, content=[TextContent(text="and the tests?")]),
        ],
        meta={"context_summary": record},
    )
    rows = list(agent.complete_chat_stream(chat2, task="general"))
    assert len(summary_prompts) == 1  # no second summary call
    sent = requests[-1]
    assert sent[2] == {"role": "system", "content": record["text"]}
    assert any("reused the saved summary" in getattr(e, "message", "") for e in rows)
    # The same prefix the previous request ended with (cache-friendly).
    assert requests[0][:3] == sent[:3]


def test_summary_call_skips_thinking_and_is_capped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nightly 2026-10-13: qwen3.6 thought through two summaries for 15 and
    14.5 min (16k-token turn cap, default thinking) and ran out of time."""
    agent = AgentCore.from_workspace(tmp_path)
    calls: list[dict[str, Any]] = []

    def fake_stream(*, model, messages, **kwargs: Any):
        calls.append(kwargs)
        yield {"type": "delta", "content": "- goal: build X"}
        yield {"type": "done"}

    monkeypatch.setattr(agent.runtime, "chat_stream", fake_stream)
    text = agent._summarise_corpus("corpus", model=agent.router.for_task("general"), target=900)
    assert text == "- goal: build X"
    assert calls == [{"reasoning_effort": "none", "max_tokens": 2 * 900 + 512}]


def test_saved_summary_is_ignored_when_the_history_changed() -> None:
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "one"},
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": "three"},
        {"role": "user", "content": "now"},
    ]
    record = summary_record(messages[2:4], "[summary v1] x", previous=None, kind="code")
    applied = apply_saved_summary(messages, record)
    assert applied == [messages[0], messages[1], {"role": "system", "content": "[summary v1] x"},
                       *messages[4:]]
    edited = [*messages[:3], {"role": "user", "content": "TWO (edited)"}, *messages[4:]]
    assert apply_saved_summary(edited, record) is None
    # Never summarise away the request being answered.
    assert apply_saved_summary(messages[:4], record) is None


def test_saved_summary_never_orphans_tool_results() -> None:
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "x"},
        {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "ls"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "[]"},
        {"role": "user", "content": "now"},
    ]
    record = {"text": "[summary v1] s", "start_key": message_key(messages[2]),
              "end_key": message_key(messages[3])}
    assert apply_saved_summary(messages, record) is None


def test_message_keys_survive_replay_without_the_environment_note() -> None:
    plain = {"role": "user", "content": "fix it"}
    noted = {"role": "user", "content": "fix it\n\n<environment>\nDate: 2026-10-10\n</environment>"}
    assert message_key(plain) == message_key(noted)
    assert message_key({"role": "tool", "tool_call_id": "call_1", "content": "a"}) == "tool:call_1"


# ── task-aware summary ──────────────────────────────────────────────────


def _calls(*names: str) -> list[dict[str, Any]]:
    return [{"role": "assistant", "tool_calls": [{"id": n, "function": {"name": n}}]} for n in names]


def test_summary_kind_follows_the_task() -> None:
    assert summary_kind("research", []) == "research"
    assert summary_kind("agent", _calls("read_file", "edit_file")) == "code"
    assert summary_kind("agent", _calls("paper_search", "read_pdf")) == "research"
    assert summary_kind("ask", []) == "conversation"


def test_summary_prompts_keep_numbers_names_and_sources() -> None:
    research = summary_prompt("research", 900)
    assert "authors" in research and "arXiv/DOI" in research and "read in full" in research
    assert "copy exact values verbatim" in research and "Never invent" in research
    assert "Full text saved" in research and "at most 900 tokens" in research
    assert "Files changed" in summary_prompt("code", 400)
    assert summary_target_tokens(32768) == 983 and summary_target_tokens(8192) == 400
    assert summary_target_tokens(1_000_000) == 1500


# ── pinned goal ─────────────────────────────────────────────────────────


def test_goal_note_and_where_it_goes() -> None:
    note = goal_note("Build X. Keep it fast.", "and the tests?", "Ship X (1/3 done)\n1. [x] spec")
    assert note.startswith(GOAL_NOTE_TAG) and "Build X. Keep it fast." in note
    assert "Latest user message: and the tests?" in note and "1. [x] spec" in note
    assert "Latest user message" not in goal_note("same", "same")
    tool_last = [{"role": "user", "content": "go"}, {"role": "tool", "tool_call_id": "c", "content": "r"}]
    pinned = with_goal_note(tool_last, note)
    assert pinned[-1]["content"].startswith("r\n\n<task-reminder>") and tool_last[-1]["content"] == "r"
    assert with_goal_note([{"role": "assistant", "content": "a"}], note)[-1]["role"] == "user"


def test_goal_is_pinned_only_after_compaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, requests, _ = _agent(
        tmp_path, monkeypatch,
        [[{"type": "delta", "content": "short"}], [{"type": "delta", "content": "long"}]],
    )
    short = Chat(messages=[UserMessage(index=0, content=[TextContent(text="Build X.")])])
    list(agent.complete_chat_stream(short, task="general"))
    assert GOAL_NOTE_TAG not in json.dumps(requests[0])

    list(agent.complete_chat_stream(Chat(messages=_long_history()), task="general"))
    last = requests[1][-1]["content"]
    assert GOAL_NOTE_TAG in last and "Build X. Keep it fast." in last.split(GOAL_NOTE_TAG)[1]
