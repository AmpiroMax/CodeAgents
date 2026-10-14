"""Context compaction that keeps facts recoverable.

Overnight, qwen confabulated the authors of the four papers it read first:
their PDF text had been elided from the 32k context before it wrote the
report. Compaction now loses less:

* **Spill files.** Before a long tool result is cut (at execution, past the
  per-result cap) or stubbed (older results, past 75% of the prompt
  budget), its full text is written to
  ``<workspace>/.codeagents/spill/<chat_id>/<tool_call_id>.txt`` in a
  line-pageable form; the prompt keeps a short head and a pointer the
  model can ``read_file``. They go with the chat when it is deleted, and
  dirs untouched for 14 days are pruned when the server starts.
* **Saved summaries.** The LLM summary of older messages is stored with the
  chat (``meta.context_summary``) together with the first and last message
  it covers, so later requests reuse it instead of summarising again — and
  send the same prompt prefix the previous request ended with.
* **Pinned goal.** After any compaction, the user's request (and the active
  plan) is repeated at the end of the prompt, where small models attend.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

from codeagents.core.conversation.summarisation import is_summary_block

SPILL_DIRNAME = "spill"
# read_file pages by line; a 20k-char line would defeat offset/limit.
_SPILL_LINE_WRAP = 2_000
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")
_ENV_NOTE_RE = re.compile(r"\n*<environment>.*?</environment>\s*$", re.S)
GOAL_NOTE_TAG = "<task-reminder>"
_GOAL_MAX_CHARS = 1_500


# ── spill files ─────────────────────────────────────────────────────────


def spill_dir(workspace_root: Path, chat_id: str) -> Path:
    name = _SAFE_NAME_RE.sub("_", chat_id or "") or "_"
    return Path(workspace_root) / ".codeagents" / SPILL_DIRNAME / name


# A chat's spill files outlive it by this much when nothing deletes them
# (chats removed outside the server, other machines' chats): see
# :func:`prune_spill_dirs`.
SPILL_MAX_AGE_DAYS = 14


def delete_spill_dir(workspace_root: Path, chat_id: str) -> bool:
    """Remove the spill files of a deleted chat; True if there were any."""
    if not chat_id:
        return False
    directory = spill_dir(workspace_root, chat_id)
    if not directory.is_dir():
        return False
    shutil.rmtree(directory, ignore_errors=True)
    return True


def prune_spill_dirs(
    workspace_root: Path, *, max_age_days: float = SPILL_MAX_AGE_DAYS, now: float | None = None
) -> int:
    """Remove per-chat spill dirs nothing was written to in ``max_age_days``
    (a dir's mtime moves with every new file). Returns how many went."""
    base = Path(workspace_root) / ".codeagents" / SPILL_DIRNAME
    cutoff = (time.time() if now is None else now) - max_age_days * 86_400
    removed = 0
    try:
        entries = list(base.iterdir())
    except OSError:
        return 0
    for entry in entries:
        try:
            if entry.is_symlink() or not entry.is_dir() or entry.stat().st_mtime >= cutoff:
                continue
        except OSError:
            continue
        shutil.rmtree(entry, ignore_errors=True)
        removed += 1
    return removed


def readable_text(content: str) -> str:
    """A tool result as pageable text: JSON string fields unescaped into
    their own sections, very long lines wrapped."""
    try:
        value = json.loads(content)
    except (ValueError, TypeError):
        value = None
    if isinstance(value, dict):
        parts: list[str] = []
        for key, item in value.items():
            if isinstance(item, str) and ("\n" in item or len(item) > 200):
                parts.append(f"--- {key} ---\n{item}")
            else:
                parts.append(f"{key}: {json.dumps(item, ensure_ascii=False)}")
        text = "\n".join(parts)
    elif isinstance(value, list):
        text = json.dumps(value, ensure_ascii=False, indent=1)
    else:
        text = content
    lines: list[str] = []
    for line in text.splitlines():
        while len(line) > _SPILL_LINE_WRAP:
            lines.append(line[:_SPILL_LINE_WRAP])
            line = line[_SPILL_LINE_WRAP:]
        lines.append(line)
    return "\n".join(lines) + "\n"


def spill(directory: Path, key: str, content: str) -> Path | None:
    """Write ``content`` (readable form) once; returns the file or None."""
    name = _SAFE_NAME_RE.sub("_", key) or hashlib.sha1(content.encode()).hexdigest()[:16]
    path = directory / f"{name}.txt"
    try:
        if not path.exists():
            directory.mkdir(parents=True, exist_ok=True)
            path.write_text(readable_text(content), encoding="utf-8")
    except OSError:
        return None
    return path


def spill_pointer(path: Path) -> str:
    return (
        f'Full text saved: read_file {{"path": "{path}"}} (use offset/limit to page '
        "through it)."
    )


# ── saved summaries ─────────────────────────────────────────────────────


def _text_of(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    text = content if isinstance(content, str) else ""
    return _ENV_NOTE_RE.sub("", text) if message.get("role") == "user" else text


def message_key(message: dict[str, Any]) -> str:
    """A key for ``message`` that survives replaying the chat from disk.

    Tool results and tool-calling turns are keyed by their call ids (stored
    with the chat); other messages by a hash of their text, minus the
    per-request environment note.
    """
    role = str(message.get("role", ""))
    if role == "tool" and message.get("tool_call_id"):
        return f"tool:{message['tool_call_id']}"
    calls = message.get("tool_calls")
    if role == "assistant" and calls:
        return f"call:{calls[0].get('id', '')}"
    digest = hashlib.sha1(_text_of(message).encode("utf-8", errors="replace")).hexdigest()
    return f"{role}:{digest[:16]}"


def summary_record(
    middle: list[dict[str, Any]],
    summary_text: str,
    *,
    previous: dict[str, Any] | None,
    kind: str,
) -> dict[str, Any] | None:
    """What to store for a summary that replaced ``middle``."""
    covered = [m for m in middle if not is_summary_block(m)]
    if not covered:
        return None
    if is_summary_block(middle[0]):
        # Rolled forward from an earlier summary: the range starts where
        # that one did (unknown → don't save a range that would resurrect it).
        start_key = (previous or {}).get("start_key")
    else:
        start_key = message_key(covered[0])
    if not start_key:
        return None
    return {
        "text": summary_text,
        "start_key": start_key,
        "end_key": message_key(covered[-1]),
        "kind": kind,
    }


def apply_saved_summary(
    messages: list[dict[str, Any]], saved: dict[str, Any]
) -> list[dict[str, Any]] | None:
    """``messages`` with the range ``saved`` covers replaced by its summary.

    None when the range is not found intact (history edited), would orphan
    tool results, or would swallow the latest user message.
    """
    text, start, end = saved.get("text"), saved.get("start_key"), saved.get("end_key")
    if not (isinstance(text, str) and text and isinstance(start, str) and isinstance(end, str)):
        return None
    keys = [message_key(m) for m in messages]
    try:
        i = keys.index(start, 1)
        j = keys.index(end, i)
    except ValueError:
        return None
    if j + 1 < len(messages) and messages[j + 1].get("role") == "tool":
        return None
    last_user = max((k for k, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    if last_user <= j:
        return None
    return [*messages[:i], {"role": "system", "content": text}, *messages[j + 1 :]]


# ── pinned goal ─────────────────────────────────────────────────────────


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def user_requests(messages: list[dict[str, Any]]) -> list[str]:
    """``[first, latest]`` user texts of a request's messages (taken before
    the harness adds its own user-role nudges)."""
    users = [_text_of(m) for m in messages if m.get("role") == "user" and _text_of(m).strip()]
    return [users[0], users[-1]] if users else []


def goal_note(first: str, latest: str = "", plan: str = "") -> str:
    """Reminder of the task for the end of a compacted prompt."""
    if not first.strip() and not plan:
        return ""
    lines = [
        GOAL_NOTE_TAG,
        "Older context was compacted to fit the window (summaries and saved-file "
        "pointers above). Keep working on the user's task:",
    ]
    if first.strip():
        lines.append(_clip(first, _GOAL_MAX_CHARS))
    if latest.strip() and latest.strip() != first.strip():
        lines.append(f"Latest user message: {_clip(latest, _GOAL_MAX_CHARS // 2)}")
    if plan:
        lines.append(f"Active plan:\n{plan}")
    lines.append("</task-reminder>")
    return "\n".join(lines)


def with_goal_note(messages: list[dict[str, Any]], note: str) -> list[dict[str, Any]]:
    """A copy of ``messages`` with ``note`` on the last message (this request
    only: never persisted, so earlier requests stay a cacheable prefix)."""
    if not note or not messages:
        return messages
    last = messages[-1]
    content = last.get("content")
    if last.get("role") in {"tool", "user"} and isinstance(content, str):
        return [*messages[:-1], {**last, "content": f"{content}\n\n{note}"}]
    return [*messages, {"role": "user", "content": note}]


__all__ = [
    "GOAL_NOTE_TAG",
    "SPILL_MAX_AGE_DAYS",
    "apply_saved_summary",
    "delete_spill_dir",
    "goal_note",
    "message_key",
    "prune_spill_dirs",
    "readable_text",
    "spill",
    "spill_dir",
    "spill_pointer",
    "summary_record",
    "user_requests",
    "with_goal_note",
]
