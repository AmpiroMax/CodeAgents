"""Compaction without losing facts: spill files, saved summaries, task-aware prompts, pinned goal."""

from __future__ import annotations

import hashlib
import json
import stat
from pathlib import Path
from typing import Any

import pytest

from codeagents.core.conversation import compaction
from codeagents.core.conversation.compaction import (
    GOAL_NOTE_TAG,
    apply_saved_summary,
    goal_note,
    message_key,
    readable_text,
    render_compacted_prompt,
    spill,
    spill_dir,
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


def test_archive_encoding_hash_and_cached_publication(tmp_path, monkeypatch) -> None:
    messages = [
        {"role": "user", "content": 'é你好 ☃ "\\' * 80},
        {"role": "tool", "tool_call_id": "fixture", "content": "output\n" * 40},
    ]
    path = compaction.archive_history(tmp_path, messages, previous=Path("previous.jsonl"))
    assert path is not None
    body = path.read_bytes()
    assert path.name == f"history-{hashlib.sha256(body).hexdigest()}.jsonl"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    header, *rows = [json.loads(line) for line in body.splitlines()]
    assert header["previous"] == "previous.jsonl" and header["tool_results"] == 1
    for number, message in enumerate(messages, 1):
        chunks = [row for row in rows if row["message"] == number]
        assert json.loads("".join(row["json"] for row in chunks)) == message
        assert all(len(row["json"]) <= 150 for row in chunks)
        assert all("call_id" not in row for row in chunks[1:])
    exact = compaction.spill_exact(tmp_path, "fixture", "é\n")
    assert exact is not None and exact.read_bytes() == "é\n".encode()
    def unexpected_write(*args, **kwargs):
        pytest.fail("cached evidence must not open a temporary file")
    monkeypatch.setattr(compaction.tempfile, "NamedTemporaryFile", unexpected_write)
    assert compaction.archive_history(tmp_path, messages, previous=Path("previous.jsonl")) == path
    assert compaction.spill_exact(tmp_path, "fixture", "é\n") == exact


@pytest.mark.parametrize("operation", ["fsync", "link"])
def test_archive_write_failure_leaves_no_partial_file(tmp_path, monkeypatch, operation) -> None:
    def fail(*args, **kwargs):
        raise OSError("synthetic publication failure")

    monkeypatch.setattr(compaction.os, operation, fail)
    assert compaction.archive_history(tmp_path, [{"role": "user", "content": "fixture"}], previous=None) is None
    assert list(tmp_path.iterdir()) == []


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
    assert sent[0]["role"] == "system" and record["text"] in sent[0]["content"]
    assert record["evidence"] in sent[0]["content"]
    assert any("reused the saved summary" in getattr(e, "message", "") for e in rows)
    assert requests[0][0]["content"].partition(GOAL_NOTE_TAG)[0] == (
        sent[0]["content"].partition(GOAL_NOTE_TAG)[0]
    )
    # The 5k target can leave fewer than two historical messages. Check the
    # complete conversational prefix that was actually sent on the first run.
    assert requests[0][1:] == sent[1:len(requests[0])]


def test_interrupted_followup_directly_requests_reply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, requests, summaries = _agent(tmp_path, monkeypatch, [[{"type": "delta", "content": "ok"}]])
    history = _long_history(14)
    history.extend([
        AssistantMessage(index=len(history), content=[TextContent(text="partially written")]),
        UserMessage(index=len(history) + 1, content=[TextContent(text="change direction")]),
    ])
    chat = Chat(messages=history, meta={"last_run": {"status": "cancelled"}})
    list(agent.complete_chat_stream(chat, task="general"))
    assert summaries == [] and len(requests) == 1
    assert requests[0][-2]["content"] == "partially written"
    assert "change direction" in requests[0][-1]["content"]
    assert agent.context_summary_meta["seen_users"]


def test_interrupt_during_summary_never_starts_main_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import CancelledError

    agent, _, _ = _agent(tmp_path, monkeypatch, [])
    calls = []

    def cancelled_stream(*, messages, **kwargs):
        calls.append(messages)
        raise CancelledError()

    monkeypatch.setattr(agent.runtime, "chat_stream", cancelled_stream)
    with pytest.raises(CancelledError):
        list(agent.complete_chat_stream(Chat(messages=_long_history()), task="general"))
    assert len(calls) == 1 and calls[0][0]["content"].startswith("Summarise this")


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
    # Older saved summaries recorded only the two boundary keys.
    record = {"text": "[summary v1] x", "start_key": "assistant:fe05bcdcdc492801",
              "end_key": "user:ad782ecdac770fc6", "kind": "code"}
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
    retained = [{"role": "user", "content": "and the tests?"}]
    note = goal_note("Build X. Keep it fast.", retained, "Ship X (1/3 done)\n1. [x] spec")
    assert note.startswith(GOAL_NOTE_TAG) and "Build X. Keep it fast." in note
    assert "historical context" in note and "and the tests?" not in note and "1. [x] spec" in note
    assert goal_note("and the tests?", retained) == ""
    assert "Active plan:" in goal_note("and the tests?", retained, "Finish the test")
    tool_last = [{"role": "user", "content": "go"}, {"role": "tool", "tool_call_id": "c", "content": "r"}]
    system = {"role": "system", "content": "System"}
    pinned = render_compacted_prompt([system, *tool_last], note)
    assert pinned == [{"role": "system", "content": f"System\n\n{note}"}, *tool_last]
    assert system["content"] == "System" and tool_last[-1]["content"] == "r"


def test_retained_goal_needs_no_duplicate_reminder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, requests, _ = _agent(
        tmp_path, monkeypatch,
        [[{"type": "delta", "content": "short"}], [{"type": "delta", "content": "long"}]],
    )
    short = Chat(messages=[UserMessage(index=0, content=[TextContent(text="Build X.")])])
    list(agent.complete_chat_stream(short, task="general"))
    assert GOAL_NOTE_TAG not in json.dumps(requests[0])

    list(agent.complete_chat_stream(Chat(messages=_long_history()), task="general"))
    system = requests[1][0]["content"]
    assert GOAL_NOTE_TAG not in system
    assert any(m["role"] == "user" and m["content"] == "Build X. Keep it fast." for m in requests[1])
    assert any(m["role"] == "user" and m["content"].startswith(f"u9 {WORDS}") for m in requests[1])
