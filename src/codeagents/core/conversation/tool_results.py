"""Prompt limits, evidence links and previews for tool results."""

import json
import re
from collections.abc import Callable
from itertools import islice
from typing import Any

TOOL_RESULT_MAX_CHARS = 12_000
ELIDE_KEEP_LAST_TOOL_RESULTS = 4
_ELIDE_MIN_CHARS = 600
_ELIDE_ARG_MIN_CHARS = 400


def tool_result_max_chars(ctx_window: int) -> int:
    """Per-result cap for a model with ``ctx_window`` tokens (~10% of it)."""
    if ctx_window <= 0:
        return TOOL_RESULT_MAX_CHARS
    return max(512, min(48_000, int(ctx_window * 0.375)))


def cap_tool_text(
    text: str, limit: int = TOOL_RESULT_MAX_CHARS, *, spill_note: str = "", kind: str = "this tool result",
) -> str:
    """Keep both ends of a long result and point to the omitted text."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head
    how = spill_note or (
        "Re-run with a narrower scope (offset/limit, a more specific pattern or path) "
        "to see the rest."
    )
    return (
        f"{text[:head]}\n…[{len(text) - limit} chars omitted from {kind}. {how}]…\n"
        f"{text[-tail:]}"
    )


# Preserve citation and retrieval fields when the full result leaves the prompt.
_STUB_KEYS = ("status", "error", "source", "url", "path", "title", "authors", "year",
              "arxiv_id", "doi", "cite_as", "header", "exit_code")
# The bulk of a result; its first lines stay in the stub as a preview.
_STUB_BODY_KEYS = ("text", "content", "markdown", "stdout", "output", "body", "result")
ELIDED_MARK = "…[older tool output elided"
# A pointer a capped result already carries (no need to spill it twice).
_SPILL_POINTER_RE = re.compile(r"Full text saved: read_file \{[^}]*\} \(use offset/limit[^)]*\)\.")


def stub_head(content: str) -> str:
    """The part of an elided tool result to keep: identity fields if JSON."""
    try:
        value = json.loads(content)
    except (ValueError, TypeError):
        return content[:300]
    if not isinstance(value, dict):
        return content[:300]
    kept: dict[str, Any] = {}
    for key in _STUB_KEYS:
        v = value.get(key)
        if isinstance(v, (str, int, float)) and v != "":
            kept[key] = v[:300] if isinstance(v, str) else v
    for key in _STUB_BODY_KEYS:
        v = value.get(key)
        if isinstance(v, str) and v.strip():
            kept["preview"] = v[:300]
            break
    results = value.get("results")
    if isinstance(results, list):
        kept["results"] = [
            {k: r[k] for k in ("title", "authors", "year", "arxiv_id", "url") if k in r}
            for r in results[:10]
            if isinstance(r, dict)
        ]
    return json.dumps(kept, ensure_ascii=False)[:1500] if kept else content[:300]


def elide_old_context(
    messages: list[dict[str, Any]],
    *,
    keep_last: int = ELIDE_KEEP_LAST_TOOL_RESULTS,
    spill: Callable[[dict[str, Any]], str] | None = None,
    keep_arguments: bool = False,
    enough: Callable[[str, str], bool] | None = None,
) -> int:
    """Replace older results in place, keeping all replies from the current tool batch."""
    last_assistant = next((i for i in reversed(range(len(messages))) if messages[i].get("role") == "assistant"), -1)
    tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    stale = [
        i for i in (tool_idx[:-keep_last] if keep_last else tool_idx) if i < last_assistant
    ]
    saved = 0
    for i in stale:
        content = messages[i].get("content")
        if (
            isinstance(content, str)
            and len(content) > _ELIDE_MIN_CHARS
            and ELIDED_MARK not in content
        ):
            already = _SPILL_POINTER_RE.search(content)
            pointer = already.group(0) if already else (spill(messages[i]) if spill else "")
            stub = (
                f"{stub_head(content)}\n{ELIDED_MARK} ({len(content)} chars) to "
                f"free context. {pointer or 'Re-run the tool if you need it again.'}]"
            )
            saved += len(content) - len(stub)
            messages[i] = {**messages[i], "content": stub}
            if enough is not None and enough(content, stub):
                break
    if not stale or keep_arguments:
        return saved
    for i, m in enumerate(islice(messages, stale[-1])):
        calls = m.get("tool_calls") if m.get("role") == "assistant" else None
        if not calls:
            continue
        new_calls = []
        for call in calls:
            fn = call.get("function", {})
            raw = fn.get("arguments", "")
            if not isinstance(raw, str) or len(raw) <= _ELIDE_ARG_MIN_CHARS:
                new_calls.append(call)
                continue
            try:
                args = json.loads(raw)
            except (ValueError, TypeError):
                args = None
            if isinstance(args, dict):
                short = {
                    k: (
                        v[:200] + f"…[{len(v) - 200} chars elided]"
                        if isinstance(v, str) and len(v) > _ELIDE_ARG_MIN_CHARS
                        else v
                    )
                    for k, v in args.items()
                }
                new_raw = json.dumps(short, ensure_ascii=False)
            else:
                new_raw = "{}"
            saved += len(raw) - len(new_raw)
            new_calls.append({**call, "function": {**fn, "arguments": new_raw}})
        messages[i] = {**m, "tool_calls": new_calls}
    return saved
