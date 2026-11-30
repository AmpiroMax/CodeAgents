"""Characterization tests for the agent loop (``AgentCore.complete_chat_stream``).

Each scenario drives the real loop with a scripted fake provider and records
everything the loop does that a client, the model or the chat store sees:

* every stream event, in order, with its full payload (``None`` fields too);
* every request sent to the model: the messages, whether tools were offered
  and the extra ``chat_stream`` kwargs (``max_tokens``);
* the messages a run persists (``persistence.messages_from_events``), the
  audit log and the context summary handed to the chat meta;

and compares the record with ``tests/fixtures/agent_loop/<scenario>.json``.

The goldens were recorded before the loop was split into stages
(``codeagents.core.loop``), so they pin its behaviour byte for byte. Only
what is not the loop's business is held still: the system prompt (its own
tests cover it), the token estimate (chars / 4, so tool descriptions don't
move the thresholds) and random ids, paths, the date and the model name,
which are normalized. After an intended behaviour change, regenerate with
``CODEAGENTS_UPDATE_GOLDEN=1 pytest tests/test_agent_loop_characterization.py``
and review the diff.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from codeagents.core.orchestrator import AgentCore
from codeagents.core.routing import submit_confirmation
from codeagents.core.runtime.providers.base import OUTPUT_LIMIT_MESSAGE
from codeagents.core.schemas import Chat, SystemMessage, TextContent, UserMessage
from codeagents.core.stream_events import stream_event_to_json
from codeagents.surfaces.http.persistence import messages_from_events

GOLDEN_DIR = Path(__file__).parent / "fixtures" / "agent_loop"
UPDATE = os.environ.get("CODEAGENTS_UPDATE_GOLDEN") == "1"
# Longer strings are stored as length + hash + head: exact, but compact.
_LONG = 1000


# ── scripted model output ───────────────────────────────────────────────


def delta(text: str) -> dict[str, Any]:
    return {"type": "delta", "content": text}


def think(text: str) -> dict[str, Any]:
    return {"type": "thinking", "content": text}


def call(name: str, arguments: Any) -> dict[str, Any]:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"type": "tool_call", "name": name, "arguments": raw}


def usage(prompt: int, completion: int, *, tps: float | None = None) -> dict[str, Any]:
    event: dict[str, Any] = {
        "type": "context_usage",
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "context_window": 32768,
    }
    if tps is not None:
        event["tokens_per_second"] = tps
        event["prompt_tokens_per_second"] = 400.0
    return event


STALL = {
    "type": "error",
    "stalled": True,
    "message": "Model stalled: no output for 300s (mid-reply); request cancelled.",
}
JSON_ERROR = {
    "type": "error",
    "message": 'HTTP 500: {"error":"model produced invalid JSON in a tool call"}',
}


@dataclass
class Scenario:
    name: str
    turns: list[list[dict[str, Any]]]
    text: str = "go"
    mode: str = "agent"
    task: str = "general"
    files: dict[str, str] = field(default_factory=dict)
    # Answers to tool_pending events, in order.
    decisions: list[dict[str, Any]] = field(default_factory=list)
    window: int = 32768
    allow_write: bool = True
    # Replies of the schema-constrained re-ask (None: the provider can't).
    complete_json: list[str | None] | None = None
    # A second user message on the persisted history of the first run.
    followup: str | None = None
    followup_turns: list[list[dict[str, Any]]] = field(default_factory=list)
    setup: Callable[[AgentCore], None] | None = None
    verify: Callable[[dict[str, Any], Path], None] | None = None


def _lines(prefix: str, n: int, width: int = 72) -> str:
    return "".join(f"{prefix} {i:04d} " + "x" * (width - len(prefix) - 7) + "\n" for i in range(n))


def _fake_research_tool(agent: AgentCore) -> None:
    agent.tools._handlers["expand_query"] = lambda args: {
        "report_id": "r1",
        "status": "queries_ready",
        "count": 2,
        "queries": [f"{args.get('subgoal')} 2026", f"{args.get('subgoal')} review"],
    }


def _verify_elision(record: dict[str, Any], workspace: Path) -> None:
    _, after_read, after_batch, after_followup = record["requests"]
    original = after_read["messages"][-1]
    assert original in after_batch["messages"]
    stub = next(
        m for m in after_followup["messages"] if m.get("tool_call_id") == original["tool_call_id"]
    )
    pointer = re.search(r'Full text saved: read_file (\{[^}]+\})', stub["content"])
    assert pointer and pointer.group() in original["content"]
    assert f"older tool output elided ({len(original['content'])} chars)" in stub["content"]
    path = workspace / json.loads(pointer[1])["path"]
    # A line from the omitted middle must still be pageable after elision.
    line = "101|" + (workspace / "big.txt").read_text(encoding="utf-8").splitlines()[100]
    assert line not in original["content"] and line in path.read_text(encoding="utf-8").splitlines()
    assert after_followup["messages"][-1]["content"] == record["runs"][0]["events"][
        max(i for i, e in enumerate(record["runs"][0]["events"]) if e["type"] == "tool_result")
    ]["result"]


def _verify_saved_summary(record: dict[str, Any], workspace: Path) -> None:
    first, followup = record["runs"]
    summary = first["context_summary"]
    assert summary["text"].startswith("[summary v1]")
    answer, final = record["requests"][-2:]
    assert answer["tools"] and summary["text"] in answer["messages"][0]["content"]
    assert any("reused" in e.get("message", "") for e in followup["events"])
    system = final["messages"][0]
    assert system["role"] == "system" and summary["text"] in system["content"]
    assert all(message["role"] != "system" for message in final["messages"][1:])
    assert summary["evidence"] in system["content"]
    assert Path(summary["evidence"]).is_relative_to(workspace) and Path(summary["evidence"]).is_file()
    assert "<task-reminder>" not in system["content"]
    assert final["messages"][1]["content"].startswith("read every file")
    assert "thanks, what was in m0?" in final["messages"][-1]["content"]


SCENARIOS: list[Scenario] = [
    Scenario(
        "plain_answer",
        [[
            think("The user greets me."),
            {"type": "notice", "level": "warn", "message": "audio sent as a placeholder"},
            delta("Hello"),
            delta(" there."),
            {"type": "notice", "level": "warn", "message": "audio sent as a placeholder"},
            {"type": "notice", "level": "bogus", "message": "odd level"},
            usage(120, 5, tps=30.0),
        ]],
        text="hi",
    ),
    Scenario(
        "tool_call",
        [
            [
                {"type": "tool_call_start", "index": 0, "name": "read_file"},
                {"type": "tool_call_delta", "index": 0, "name": "read_file", "delta": '{"path": '},
                {"type": "tool_call_delta", "index": 0, "name": "read_file", "delta": '"a.txt"}'},
                call("read_file", {"path": "a.txt"}),
                usage(300, 12, tps=25.0),
            ],
            # No completion count: no speed to report.
            [delta("The file says hello."), usage(380, 0)],
        ],
        files={"a.txt": "hello\n"},
        text="what is in a.txt?",
    ),
    Scenario(
        "parallel_tool_calls",
        [
            [
                think("Two files to compare."),
                delta("Let me look at both."),
                call("read_file", {"path": "a.txt"}),
                call("read_file", {"path": "b.txt"}),
                call("ls", {"path": "."}),
            ],
            [delta("a has 1 line, b has 2.")],
        ],
        files={"a.txt": "one\n", "b.txt": "one\ntwo\n"},
    ),
    Scenario(
        "repaired_call",
        [
            [call("edit_file", '{"file":"t.js","old_text":"#FFF","new_text":"#000"}')],
            [call("read_file", "{'path': 't.js', 'limit': '5',}")],
            [delta("done")],
        ],
        files={"t.js": "const color = '#FFF';\n"},
    ),
    Scenario(
        "schema_rejection",
        [
            # "path" inside the edit instead of at the top level.
            [call("edit_file", {"edits": [{"line": 1, "old_lines": ["a"], "new_lines": ["b"],
                                           "path": "t.js"}]})],
            [call("read_file", {"path": "t.js", "bogus": 1})],
            [delta("ok")],
        ],
        files={"t.js": "a\n"},
    ),
    Scenario(
        "unparsable_call_reasked",
        [[call("read_file", '{"path": a.txt')], [delta("ok")]],
        files={"a.txt": "hello\n"},
        complete_json=['{"path": "a.txt"}'],
    ),
    Scenario(
        "unparsable_call_unfixable",
        [[call("write_file", '{"path": "a.js", "content": "x')], [delta("ok")]],
        complete_json=[None],
    ),
    Scenario(
        "output_limit_truncation",
        [
            [
                delta("Writing the file."),
                call("write_file", '{"path": "big.js", "content": "line1\\nline2'),
                {"type": "error", "code": "output_limit", "message": OUTPUT_LIMIT_MESSAGE},
            ],
            [
                delta("A long answer that was cut"),
                {"type": "error", "code": "output_limit", "message": OUTPUT_LIMIT_MESSAGE},
            ],
        ],
        complete_json=['{"path": "big.js", "content": "never asked"}'],
    ),
    Scenario(
        "rejected_tool",
        [[call("bash", {"command": "find . -name '*.tmp' -delete"})], [delta("Left them alone.")]],
        allow_write=False,
        decisions=[{"approved": False}],
    ),
    Scenario(
        "approval_confirmed_and_remembered",
        [
            [call("write_file", {"path": "a.txt", "content": "one\n"})],
            [call("write_file", {"path": "b.txt", "content": "two\n"})],
            [delta("Wrote both.")],
        ],
        allow_write=False,
        decisions=[{"approved": True, "remember": True}],
    ),
    Scenario(
        "approval_confirmed_once",
        [
            [call("write_file", {"path": "a.txt", "content": "one\n"})],
            [call("write_file", {"path": "b.txt", "content": "two\n"})],
            [delta("Wrote both.")],
        ],
        allow_write=False,
        decisions=[{"approved": True}, {"approved": False}],
    ),
    Scenario(
        "loop_guard_nudge_and_stop",
        [[call("read_file", {"path": "game.js", "offset": 10, "limit": 5})]] * 4,
        files={"game.js": "const a = 1;\n" * 30},
        text="fix game.js",
    ),
    Scenario(
        "loop_guard_unknown_tool",
        [[call("open_browser", {})]] * 3,
    ),
    Scenario(
        "unknown_tool_in_ask_mode",
        [
            [call("write_file", {"path": "a.txt", "content": "x"})],
            [delta("I can't write in ask mode.")],
        ],
        mode="ask",
    ),
    Scenario("stall_then_retry", [[STALL], [delta("Hello")]]),
    Scenario("stall_twice", [[STALL], [STALL]]),
    Scenario(
        # The partial reply streamed before the stall is retracted: the
        # retry streams the whole reply again.
        "stall_mid_reply_then_retry",
        [[think("Let me"), delta("Hel"), STALL], [delta("Hello")]],
    ),
    Scenario(
        "stall_after_tool_calls",
        [[call("read_file", {"path": "a.txt"}), STALL], [delta("ok")]],
        files={"a.txt": "hello\n"},
    ),
    Scenario(
        "stall_counter_resets",
        [[STALL], [call("read_file", {"path": "a.txt"})], [STALL], [delta("done")]],
        files={"a.txt": "hello\n"},
    ),
    Scenario(
        "thinking_without_answer",
        [[think("Hmm.")]],
    ),
    Scenario("empty_response", [[]]),
    Scenario(
        "runtime_error_auto_continue",
        [
            [JSON_ERROR],
            [{"type": "error", "message": "Runtime stream interrupted: reset by peer"}],
            [call("read_file", {"path": "a.txt"})],
            [JSON_ERROR],
            [delta("ok")],
        ],
        files={"a.txt": "hello\n"},
    ),
    Scenario("runtime_errors_exhausted", [[JSON_ERROR]] * 4),
    Scenario(
        "text_tool_call_recovered",
        [
            [delta('Sure.\n```json\n{"name": "read_file", "arguments": {"path": "a.txt"}}\n```')],
            [delta("It says hello.")],
        ],
        files={"a.txt": "hello\n"},
    ),
    Scenario(
        "speed_drop_notice",
        [
            [call("read_file", {"path": f"f{i}.txt"}), usage(200 + i, 100, tps=tps)]
            for i, tps in enumerate([40.0, 42.0, 41.0, 12.0, 10.0])
        ]
        + [[delta("done"), usage(400, 100, tps=9.0)]],
        files={f"f{i}.txt": f"file {i}\n" for i in range(5)},
    ),
    Scenario(
        "elision_and_spill_small_window",
        [
            [call("read_file", {"path": "big.txt"})],
            # Two recent batches remain available together. The following
            # call lets the oldest result be elided under pressure.
            [call("read_file", {"path": f"s{i}.txt"}) for i in range(5)],
            [call("read_file", {"path": "extra.txt"})],
            [delta("Summarised the big file.")],
        ],
        files={
            "big.txt": _lines("big", 200),
            "extra.txt": _lines("extra", 28),
            **{f"s{i}.txt": _lines(f"s{i}", 28) for i in range(5)},
        },
        window=6144,
        verify=_verify_elision,
    ),
    Scenario(
        "summary_goal_note_and_saved_summary",
        [
            *[[call("read_file", {"path": f"s{i}.txt"})] for i in range(5)],
            # A partial report plus four fresh, individually uncapped reads
            # pressure both the live prompt and its persisted replay.
            [
                delta(_lines("partial report", 125)),
                *[call("read_file", {"path": f"m{i}.txt"}) for i in range(4)],
            ],
            [delta("All files read.")],
        ],
        files={
            **{f"s{i}.txt": f"small {i}\n" for i in range(5)},
            **{f"m{i}.txt": _lines(f"m{i}", 37) for i in range(4)},
        },
        window=8192,
        text="read every file",
        followup="thanks, what was in m0?",
        # Replay the local checkpoint without another summarisation call.
        followup_turns=[[delta("Lines of x.")]],
        verify=_verify_saved_summary,
    ),
    Scenario(
        "research_progress",
        [[call("expand_query", {"subgoal": "solar"})], [delta("Queries ready.")]],
        mode="agent",
        setup=_fake_research_tool,
    ),
    Scenario(
        "subagent_task",
        [
            [call("task", {"prompt": "Find where hello is printed.", "description": "find hello"})],
            [call("grep", {"pattern": "hello"})],
            [delta("hello is printed in a.py:1.")],
            [delta("It is in a.py, line 1.")],
        ],
        files={"a.py": "print('hello')\n"},
    ),
    Scenario(
        "auto_routing",
        [[delta("Fixed.")]],
        task="auto",
        text="fix the bug in game.js",
    ),
]


# ── harness ─────────────────────────────────────────────────────────────


class _ScriptedModel:
    def __init__(self, turns: list[list[dict[str, Any]]]) -> None:
        self.turns = list(turns)
        self.requests: list[dict[str, Any]] = []

    def chat_stream(
        self, *, model: Any, messages: list[dict[str, Any]], tool_schemas=None, **kwargs: Any
    ):
        self.requests.append(
            {
                "messages": json.loads(json.dumps(messages, ensure_ascii=False)),
                "tools": tool_schemas is not None,
                "kwargs": kwargs,
            }
        )
        if not self.turns:
            raise AssertionError("the scripted model has no turn left")
        yield from json.loads(json.dumps(self.turns.pop(0)))
        yield {"type": "done"}


def _fake_system_prompt(chat: Chat, *, mode: str = "agent", **kwargs: Any) -> Chat:
    sys_msg = SystemMessage(index=0, content=[TextContent(text=f"<system prompt for {mode} mode>")])
    return Chat(
        id=chat.id, messages=[sys_msg, *chat.messages], meta=chat.meta, functions=chat.functions
    )


def _agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sc: Scenario
) -> tuple[AgentCore, _ScriptedModel, list[Any]]:
    for rel, text in sc.files.items():
        (tmp_path / rel).write_text(text, encoding="utf-8")
    agent = AgentCore.from_workspace(tmp_path)
    if agent.lsp is not None:  # hermetic toolbox
        agent.lsp.shutdown_all()
        agent.lsp = None
        agent._tool_specs_cache.clear()
    agent.policy.allow_workspace_write = sc.allow_write
    model = _ScriptedModel(sc.turns)
    monkeypatch.setattr(agent.runtime, "chat_stream", model.chat_stream)
    monkeypatch.setattr(agent.runtime, "loaded_context_length", lambda _m: None)
    monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _m: None)
    monkeypatch.setattr(agent.router, "_installed_names", lambda *_a: None)
    reasks: list[Any] = []
    replies = list(sc.complete_json or [])

    def complete_json(*, model: Any, messages: Any, schema: Any, **_: Any) -> str | None:
        reasks.append(schema.get("required"))
        return replies.pop(0) if replies else None

    monkeypatch.setattr(
        agent.runtime, "complete_json", None if sc.complete_json is None else complete_json
    )
    monkeypatch.setattr(agent, "_ensure_system_prompt", _fake_system_prompt)

    def estimate_raw(*, messages=None, tools=None, extra_text: str = "") -> int:
        # Temp directory names also occur in the environment and spill pointers.
        prompt = json.dumps(messages or [], ensure_ascii=False).replace(str(tmp_path), "<ws>")
        return len(prompt) // 4

    def estimate(*, model: str, messages=None, tools=None, extra_text: str = "") -> int:
        return estimate_raw(messages=messages)

    monkeypatch.setattr(agent.token_budget, "estimate_raw", estimate_raw)
    monkeypatch.setattr(agent.token_budget, "estimate_raw_parts", lambda **kwargs: (0, estimate_raw(**kwargs)))
    monkeypatch.setattr(agent.token_budget, "estimate", estimate)
    if sc.setup is not None:
        sc.setup(agent)
    return agent, model, reasks


# These optional fields are absent on the wire when the UI telemetry is off.
_OPTIONAL_TELEMETRY_FIELDS = {
    "category", "prompt_processed_tokens", "cached_prompt_tokens", "prefill_seconds",
    "model_load_seconds", "first_text_seconds", "request_seconds",
    "context_fit_seconds", "model_prepare_seconds", "prompt_breakdown", "prompt_change",
}


def _run(
    agent: AgentCore, chat: Chat, task: str, decisions: list[dict[str, Any]], *, start_index: int
) -> tuple[dict[str, Any], list[Any]]:
    """One complete_chat_stream call: its events and what a server persists."""
    events = []
    for event in agent.complete_chat_stream(chat, task=task):
        events.append(event)
        if event.type == "tool_pending":
            assert decisions, "unexpected approval prompt"
            answer = decisions.pop(0)
            assert submit_confirmation(
                event.decision_id,
                answer["approved"],
                remember=answer.get("remember", False),
                remember_pattern=answer.get("pattern"),
            )
    wire = [stream_event_to_json(e) for e in events]
    new, _ = messages_from_events(wire, start_index=start_index)
    return (
        {
            "events": [
                {
                    "event": type(e).__name__,
                    **{
                        key: value
                        for key, value in e.model_dump(mode="json", by_alias=True).items()
                        if value is not None or key not in _OPTIONAL_TELEMETRY_FIELDS
                    },
                }
                for e in events
            ],
            "persisted": [m.model_dump(mode="json", exclude={"id"}) for m in new],
            "context_summary": agent.context_summary_meta,
        },
        new,
    )


def _record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sc: Scenario) -> dict[str, Any]:
    agent, model, reasks = _agent(tmp_path, monkeypatch, sc)
    agent.token_budget.observe_context_window(agent.router.for_task("general").name, sc.window)
    decisions = list(sc.decisions)
    first_user = UserMessage(index=0, content=[TextContent(text=sc.text)])
    chat = Chat(messages=[first_user], meta={"mode": sc.mode})
    run, new = _run(agent, chat, sc.task, decisions, start_index=1)
    runs = [run]
    if sc.followup is not None:
        model.turns.extend(sc.followup_turns)
        saved = [first_user, *new]
        followup = UserMessage(index=len(saved), content=[TextContent(text=sc.followup)])
        chat2 = Chat(
            id=chat.id,
            messages=[*saved, followup],
            meta={"mode": sc.mode, "context_summary": agent.context_summary_meta},
        )
        runs.append(_run(agent, chat2, sc.task, decisions, start_index=len(saved) + 1)[0])
    assert not decisions, "approval prompts that never came"
    assert not model.turns, "scripted turns the loop never asked for"
    audit_path = tmp_path / ".codeagents" / "audit.jsonl"
    audit = []
    if audit_path.is_file():
        for line in audit_path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            audit.append({k: entry[k] for k in ("tool_name", "permission", "arguments",
                                                 "result_summary", "confirmation_required")})
    spill_root = tmp_path / ".codeagents" / "spill"
    record = {
        "runs": runs,
        "requests": model.requests,
        "reasks": reasks,
        "audit": audit,
        "spilled": sorted(str(p.relative_to(spill_root)) for p in spill_root.rglob("*.txt")),
    }
    served = next(e["model"] for e in runs[0]["events"] if e["type"] == "model_info")
    if sc.verify:
        sc.verify(record, tmp_path)
    return _normalize(record, tmp_path=tmp_path, model_name=served)


def _normalize(record: dict[str, Any], *, tmp_path: Path, model_name: str) -> dict[str, Any]:
    for run in record["runs"]:
        for event in run["events"]:
            if event.get("first_token_seconds") is not None:
                assert event["first_token_seconds"] >= 0
                event["first_token_seconds"] = "<elapsed>"
    text = json.dumps(record, ensure_ascii=False)
    # The length embedded in an elided stub includes the absolute spill path.
    # _verify_elision checks the exact count against the original tool result.
    text = re.sub(
        r"older tool output elided \(\d+ chars\)", "older tool output elided (<length> chars)", text
    )
    text = re.sub(r"elided ~\d+ chars", "elided ~<length> chars", text)
    for path in sorted({str(tmp_path.resolve()), str(tmp_path)}, key=len, reverse=True):
        text = text.replace(path, "<ws>")
    text = text.replace(model_name, "<model>").replace(date.today().isoformat(), "<today>")

    def number(prefix: str) -> Callable[[re.Match[str]], str]:
        seen: dict[str, str] = {}
        return lambda m: seen.setdefault(m.group(0), f"{prefix}{len(seen) + 1}")

    text = re.sub(r"call_[0-9a-f]{16}", number("call_#"), text)
    text = re.sub(r"history-[0-9a-f]{64}\.jsonl", number("history_#"), text)
    text = re.sub(r'(?<=")[0-9a-f]{64}(?=")', number("fingerprint_#"), text)
    text = re.sub(r'(?<="decision_id": ")[0-9a-f]{32}', number("decision_#"), text)
    text = re.sub(r'(?<=pending_edit_id\\": \\")[0-9a-f]{16}', number("edit_#"), text)
    # The mode's toolbox changes with every new tool; the loop only joins it.
    text = re.sub(r"Use only these tools: [a-z0-9_, ]+\.", "Use only these tools: <tools>.", text)
    return _shorten(json.loads(text))


def _shorten(value: Any) -> Any:
    if isinstance(value, str) and len(value) > _LONG:
        digest = hashlib.sha256(value.encode()).hexdigest()[:16]
        return f"<{len(value)} chars sha256:{digest}> {value[:200]}…"
    if isinstance(value, list):
        return [_shorten(v) for v in value]
    if isinstance(value, dict):
        return {k: _shorten(v) for k, v in value.items()}
    return value


@pytest.mark.parametrize("sc", SCENARIOS, ids=[sc.name for sc in SCENARIOS])
def test_agent_loop_matches_golden(
    sc: Scenario, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    actual = _record(tmp_path, monkeypatch, sc)
    golden = GOLDEN_DIR / f"{sc.name}.json"
    rendered = json.dumps(actual, ensure_ascii=False, indent=1) + "\n"
    if UPDATE:
        golden.parent.mkdir(parents=True, exist_ok=True)
        golden.write_text(rendered, encoding="utf-8")
        return
    assert golden.is_file(), f"no golden for {sc.name}; run with CODEAGENTS_UPDATE_GOLDEN=1"
    expected = golden.read_text(encoding="utf-8")
    if rendered != expected:
        diff = "".join(
            difflib.unified_diff(
                expected.splitlines(keepends=True),
                rendered.splitlines(keepends=True),
                fromfile=f"golden/{sc.name}.json",
                tofile="actual",
                n=2,
            )
        )
        pytest.fail(f"agent loop behaviour changed for {sc.name}:\n{diff[:12000]}")


def test_every_golden_has_a_scenario() -> None:
    names = {sc.name for sc in SCENARIOS}
    stale = sorted(p.stem for p in GOLDEN_DIR.glob("*.json") if p.stem not in names)
    assert not stale, f"goldens without a scenario: {stale}"
