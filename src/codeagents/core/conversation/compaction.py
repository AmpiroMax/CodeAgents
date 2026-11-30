"""Context compaction that keeps facts recoverable.

Overnight, qwen confabulated the authors of the four papers it read first:
their PDF text had been elided from the 32k context before it wrote the
report. Compaction now loses less:

* **Evidence.** Compacted messages go into a pageable archive under
  ``<workspace>/.codeagents/spill/<chat_id>/``. It links to earlier passes
  and keeps references to any full-text tool spills. The chat owns the
  archive and its spills until deletion.
* **Saved summaries.** A generated synopsis can be reused when the whole
  covered range matches the saved fingerprints and its archive exists.
* **Pinned goal.** The latest instruction stays in the prompt verbatim.
  Recovery links and the task reminder travel in the leading system block.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import compress
from pathlib import Path
from typing import Any

from codeagents.core.conversation.history_keys import history_key, message_text, tool_results_end
from codeagents.core.conversation.summarisation import is_summary_block, tool_preview
from codeagents.core.conversation.tool_images import without_tool_image

SPILL_DIRNAME = "spill"
# read_file pages by line; a 20k-char line would defeat offset/limit.
_SPILL_LINE_WRAP = 2_000
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")
GOAL_NOTE_TAG = "<task-reminder>"
_GOAL_MAX_CHARS = 1_500
_HISTORY_GLOB = "history-*.jsonl"
_EXACT_RESULT_GLOB = "*-result-*.raw"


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
    """Remove old transient spill directories, keeping exact chat evidence."""
    base = Path(workspace_root) / ".codeagents" / SPILL_DIRNAME
    cutoff = (time.time() if now is None else now) - max_age_days * 86_400
    removed = 0
    try:
        entries = list(base.iterdir())
    except OSError:
        return 0
    for entry in entries:
        try:
            if (entry.is_symlink() or not entry.is_dir() or entry.stat().st_mtime >= cutoff
                    or next(entry.glob(_HISTORY_GLOB), None) is not None
                    or next(entry.glob(_EXACT_RESULT_GLOB), None) is not None):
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
    lines = [
        line[start:start + _SPILL_LINE_WRAP]
        for line in text.splitlines()
        for start in range(0, max(1, len(line)), _SPILL_LINE_WRAP)
    ]
    if not lines:
        return "\n"
    lines.append("")
    return "\n".join(lines)


def spill(directory: Path, key: str, content: str) -> Path | None:
    """Write ``content`` (readable form) once; returns the file or None."""
    name = _SAFE_NAME_RE.sub("_", key) or hashlib.sha1(content.encode()).hexdigest()[:16]
    path = directory / f"{name}.txt"
    return path if path.is_file() or _write_once(path, readable_text(content)) else None


def spill_exact(directory: Path, key: str, content: str) -> Path | None:
    """Store exact evidence under a content-specific name alongside pageable previews."""
    name = _SAFE_NAME_RE.sub("_", key)[:90]
    try:
        body: str | bytes = content.encode("utf-8")
    except UnicodeEncodeError:
        # Keep the legacy digest and strict publication behavior for surrogates.
        body = content
        encoded = content.encode("utf-8", errors="surrogatepass")
    else:
        encoded = body
    digest = hashlib.sha256(encoded).hexdigest()[:24]
    path = directory / f"{name}-{digest}.raw"
    return path if _write_once(path, body) else None


_BINARY_CONTROL = re.compile(r"[\x00-\x08\x0e-\x1a\x1c-\x1f]")


def _shell_text(text: str) -> str:
    if "\0\0" not in text and not ("\ufffd" in text and _BINARY_CONTROL.search(text)):
        return text
    # Shell pipelines can mix file names, diagnostics and executable bytes.
    lines = []
    marker = "[binary output omitted]"
    for line in text.split("\n"):
        if _BINARY_CONTROL.search(line) or "\ufffd" in line:
            if not lines or lines[-1] != marker:
                lines.append(marker)
        else:
            lines.append(line)
    return "\n".join(lines)


def shell_prompt_result(directory: Path, content: str, limit: int) -> str | None:
    """Keep diagnostics and a pageable record of noisy foreground commands."""
    try:
        value = json.loads(content)
    except ValueError:
        return None
    # Pre-execution refusals echo the entire command, which may contain a
    # complete source file in a heredoc. Keep its exact text recoverable.
    if isinstance(value, dict) and value.keys() == {"error", "command"}:
        command = value["command"]
        if isinstance(value["error"], str) and isinstance(command, str) and len(command) > min(limit, 6000):
            path = spill_exact(directory, "bash-command-result", command)
            if path is not None:
                return json.dumps({
                    "error": value["error"],
                    "command_path": str(path),
                    "note": "Your original command is saved verbatim as text, including any source code. "
                            "Read the draft from command_path to reuse it.",
                }, ensure_ascii=False)
    if not isinstance(value, dict) or not all(isinstance(value.get(k), str) for k in ("stdout", "stderr")):
        return None
    streams = {k: _shell_text(value[k]) for k in ("stdout", "stderr")}
    limit = min(limit, 6000)
    for key, other in (("stdout", "stderr"), ("stderr", "stdout")):
        room = limit - min(limit // 2, len(streams[other]))
        text = streams[key]
        if len(text) > room:
            head = room // 2
            streams[key] = f"{text[:head]}\n…[{len(text) - room} characters omitted]…\n{text[-(room-head):]}"
    if all(value[k] == v for k, v in streams.items()):
        return None
    exact = spill_exact(directory, "bash-result", content)
    if exact is None:
        return None
    path = spill(directory, exact.stem, content)
    return json.dumps({**value, **streams, "output_path": str(path or exact), "exact_output_path": str(exact),
                       "note": "Use read_file with offset/limit on output_path for the captured output."},
                      ensure_ascii=False)


def _write_once(path: Path, content: str | bytes) -> bool:
    """Publish a complete file atomically, even when two fits save it at once."""
    if path.is_file():
        return True
    temp: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(content.encode("utf-8") if isinstance(content, str) else content)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temp, path)
        except FileExistsError:
            return path.is_file()
        return True
    except (OSError, UnicodeError):
        return False
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass


def archive_history(
    directory: Path, messages: list[dict[str, Any]], *, previous: Path | None,
) -> Path | None:
    """Save compacted messages as pageable JSONL, excluding live attachments.

    Concatenate the `json` chunks for each message number and decode the
    result as JSON. Chunks keep even minified HTML and large arguments
    readable in small pages. The header links to earlier compaction passes.
    """
    header = {"format": "CodeAgents history evidence v1", "previous": str(previous or ""),
              "read": "Join the json chunks for each message number in line order.",
              "tool_results": sum(m.get("role") in {"tool", "function"} for m in messages)}
    rows = io.BytesIO()
    encode_row = json.JSONEncoder().encode
    rows.write((encode_row(header) + "\n").encode("ascii"))
    for number, message in enumerate(messages, start=1):
        raw = json.dumps(without_tool_image(message), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        role = message.get("role")
        row = {"message": number, "role": role, "json": raw[:150]}
        if role in {"tool", "function"}:
            row["call_id"] = str(message.get("tool_call_id", ""))[:100]
            row["outcome"] = tool_preview(str(message.get("content", "")))[:160]
        rows.write((encode_row(row) + "\n").encode("ascii"))
        if len(raw) <= 150:
            continue
        # Continuation rows repeat the same message number and role.
        prefix = encode_row({"message": number, "role": role})[:-1] + ', "json": '
        for start in range(150, len(raw), 150):
            chunk = json.encoder.encode_basestring_ascii(raw[start:start + 150])
            rows.write((prefix + chunk + "}\n").encode("ascii"))
    content = rows.getvalue()
    digest = hashlib.sha256(content).hexdigest()
    path = directory / f"history-{digest}.jsonl"
    return path if _write_once(path, content) else None


def history_pointer(path: Path) -> str:
    return ("Compacted history evidence (including tool calls, results and reasoning): "
            f"read_file {json.dumps({'path': str(path), 'limit': 8}, ensure_ascii=False)}. "
            "The first line links to prior evidence. Full-text spills referenced inside the "
            "archive contain any tool output already capped at execution.")


def spill_pointer(path: Path) -> str:
    return (
        f'Full text saved: read_file {json.dumps({"path": str(path)}, ensure_ascii=False)} (use offset/limit to page '
        "through it)."
    )


# ── saved summaries ─────────────────────────────────────────────────────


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
    digest = hashlib.sha1(message_text(message).encode("utf-8", errors="replace")).hexdigest()
    return f"{role}:{digest[:16]}"


def checkpoint_record(
    history: list[dict[str, Any]], fitted: list[dict[str, Any]], *,
    head: int, tail_size: int, source: Callable[[dict[str, Any]], dict[str, Any]],
    kind: str, evidence: Path,
) -> dict[str, Any] | None:
    """Index a compacted prefix in the raw chat, including holes kept verbatim.

    The prompt can already contain a synopsis and a pruned tail from earlier
    passes. Use the untouched tail boundary to locate the raw prefix on disk.
    """
    block = fitted[head]
    boundary = len(history)
    if tail_size:
        first = source(fitted[-tail_size])
        boundary = next((i for i, m in enumerate(history) if m is first or source(m) is first), -1)
        if boundary < 0:
            key = history_key(first)
            matches = [i for i, m in enumerate(history) if history_key(source(m)) == key]
            if len(matches) != 1:
                return None
            boundary = matches[0]
    covered = history[head:boundary]
    if not covered or any(is_summary_block(m) for m in covered):
        return None
    retained = fitted[head + 1:len(fitted) - tail_size]
    keys = [history_key(source(m)) for m in covered]
    # The surviving user turns are the newest occurrences, even if their
    # text repeats an earlier instruction.
    offsets = []
    cursor = len(keys)
    for m in reversed(retained):
        key = history_key(source(m))
        while cursor and keys[cursor - 1] != key:
            cursor -= 1
        if not cursor:
            return None
        cursor -= 1
        offsets.append(cursor)
    return {
        "text": block["content"], "seen_users": block["seen_users"],
        "kept_offsets": list(reversed(offsets)), "history_keys": keys,
        "start_key": message_key(covered[0]), "end_key": message_key(covered[-1]),
        "kind": kind, "evidence": str(evidence),
    }


def apply_saved_summary(
    messages: list[dict[str, Any]], saved: dict[str, Any], *,
    pinned_user: dict[str, Any] | None = None,
    source: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> list[dict[str, Any]] | None:
    """``messages`` with the range ``saved`` covers replaced by its summary.

    None when the range is not found intact (history edited), would orphan
    tool results, or would swallow the latest user message.
    """
    text, start, end = saved.get("text"), saved.get("start_key"), saved.get("end_key")
    if not (isinstance(text, str) and text and isinstance(start, str) and isinstance(end, str)):
        return None
    history_keys = saved.get("history_keys")
    if isinstance(history_keys, list) and history_keys:
        keys = [history_key(source(m) if source else m, legacy_environment="seen_users" not in saved) for m in messages]
        size = len(history_keys)
        starts = [k for k in range(len(keys) - size + 1)
                  if keys[k] == history_keys[0] and keys[k:k + size] == history_keys]
        if len(starts) != 1:
            return None
        i, j = starts[0], starts[0] + size - 1
    else:
        keys = [message_key(m) for m in messages]
        try:
            i = keys.index(start, 1)
            j = keys.index(end, i)
        except ValueError:
            return None
    if messages[i].get("role") == "tool" or (
        j + 1 < len(messages) and messages[j + 1].get("role") == "tool"
    ):
        return None
    if pinned_user is None:
        pinned_user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
    offsets = saved.get("kept_offsets", [])
    span = messages[i:j + 1]
    if (not isinstance(offsets, list) or any(type(n) is not int or not 0 <= n < len(span) for n in offsets)
            or offsets != sorted(set(offsets))):
        return None
    kept = [span[n] for n in offsets]
    if any(m.get("role") not in {"user", "system", "developer"} for m in kept):
        return None
    kept_ids = {id(m) for m in kept}
    if any((m is pinned_user or m.get("role") in {"system", "developer"}) and id(m) not in kept_ids for m in span):
        return None
    block = {"role": "system", "content": text}
    if isinstance(saved.get("seen_users"), list):
        block["seen_users"] = saved["seen_users"]
    replay = [*messages[:i], block, *kept, *messages[j + 1:]]
    if source and "seen_users" in block:
        # Drop turn-specific environment and recall from the historical users
        # that the checkpoint retained. Later turns keep their own prepared input.
        seen = iter(block["seen_users"])
        for pos, message in enumerate(replay):
            if message.get("role") == "user":
                raw = source(message)
                if next(seen, None) != history_key(raw):
                    break
                if message is not pinned_user:
                    replay[pos] = raw
    return replay



class PromptTooLarge(ValueError):
    """The required request still exceeds the model's available input window."""


@dataclass
class FittedHistory:
    """A warm agent's last fitted input and the raw history it represents."""

    scope: tuple[Any, ...]
    source: list[dict[str, Any]]
    retained: list[dict[str, Any]]
    evidence: Path | None
    summary: dict[str, Any] | None
    goal: str
    sources: dict[int, tuple[dict[str, Any], dict[str, Any]]]
    end: int
    tool_digest: str = ""

    def extend(
        self, messages: list[dict[str, Any]], *, scope: tuple[Any, ...],
        source: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> list[dict[str, Any]] | None:
        if self.scope != scope or self.end >= len(messages):
            return None
        if self.evidence is not None and not self.evidence.is_file():
            return None
        if not messages or messages[0] != self.source[0]:
            return None  # A changed system prompt must take effect on resume.

        for old, new in zip(self.source[:self.end], messages):
            old_source = self.sources.get(id(old), (old, old))[1]
            new_source = source(new)
            if old_source != new_source and history_key(old_source) != history_key(new_source):
                return None
        return [*self.retained, *messages[self.end:]]


def active_tool_tail(messages: list[dict[str, Any]], *, batches: int) -> list[dict[str, Any]]:
    """Return the latest consecutive call/result batches of the active tool loop."""
    start = len(messages)
    for _ in range(batches):
        end = start
        while start > 0 and messages[start - 1].get("role") == "tool":
            start -= 1
        if start == end:
            break
        if start > 0 and messages[start - 1].get("role") == "assistant":
            start -= 1
    return messages[start:]


def smaller_prompts(
    messages: list[dict[str, Any]], *, pinned_user: dict[str, Any] | None, tool_batches: int = 1,
    keep_interrupted_reply: bool = False,
) -> Iterator[list[dict[str, Any]]]:
    """Yield smaller candidates without rewriting retained calls or reasoning."""
    # Drop whole call/result groups. Doubling the batch keeps tokenizer
    # round trips logarithmic even after hundreds of tool calls.
    last_instruction = next((i for i, m in enumerate(messages) if m is pinned_user), len(messages) - 1)
    protected = {
        i for i, m in enumerate(messages)
        if (i <= last_instruction and m.get("role") == "user") or (m.get("role") in {"system", "developer"} and not is_summary_block(m))
    }
    if keep_interrupted_reply:
        for i, m in enumerate(messages[1:], 1):
            if m is pinned_user and messages[i - 1].get("role") == "assistant":
                protected.add(i - 1)
    if messages and messages[-1].get("role") == "user":
        protected.add(len(messages) - 1)
    tail = active_tool_tail(messages, batches=tool_batches)
    protected.update(range(len(messages) - len(tail), len(messages)))
    raw_groups, summaries = [], []
    i = 0
    while i < len(messages):
        end = tool_results_end(messages, i + 1)
        if protected.isdisjoint(range(i, end)):
            groups = summaries if is_summary_block(messages[i]) else raw_groups
            groups.append((i, end))
        i = end
    # Schedule raw groups first. A strict template may discard an earlier
    # assistant before its scheduled batch, but that still occupies its slot.
    groups = raw_groups + summaries
    group_ends = dict(groups)
    kept = bytearray(b"\x01") * len(messages)

    def drop(start: int, end: int) -> None:
        kept[start:end] = bytes(end - start)

    batch_size = 1
    start = 0
    previous_length = len(messages)
    while start < len(groups):
        boundary = len(raw_groups) if start < len(raw_groups) else len(groups)
        end = min(start + batch_size, boundary)
        for first, stop in groups[start:end]:
            drop(first, stop)
        # A strict chat template needs its first conversational turn to be a user.
        for i, message in enumerate(messages):
            if not kept[i] or message.get("role") in {"system", "developer"}:
                continue
            if message.get("role") == "user":
                break
            if i in group_ends:
                drop(i, group_ends[i])
        candidate = list(compress(messages, kept))
        if len(candidate) < previous_length:
            previous_length = len(candidate)
            yield candidate
        start = end
        batch_size *= 2


# ── pinned goal ─────────────────────────────────────────────────────────


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def first_user_request(messages: list[dict[str, Any]]) -> str:
    for message in messages:
        if message.get("role") == "user" and (text := message_text(message).strip()):
            return text
    return ""


def goal_note(original: str, retained: list[dict[str, Any]], plan: str = "") -> str:
    """The current instruction stays verbatim in its user turn. Only recover missing context."""
    missing = original and not any(
        m.get("role") == "user" and message_text(m).strip() == original for m in retained
    )
    if not missing and not plan:
        return ""
    lines = [GOAL_NOTE_TAG]
    if missing:
        lines.append(f"Original request (historical context): {_clip(original, _GOAL_MAX_CHARS)}")
    if plan:
        lines.append(f"Active plan:\n{plan}")
    lines.append("</task-reminder>")
    return "\n".join(lines)


def render_compacted_prompt(messages: list[dict[str, Any]], note: str) -> list[dict[str, Any]]:
    """Put compaction context in the leading system message, outside tool results."""
    history = [m["content"] for m in messages if is_summary_block(m)]
    if not history and not note:
        return messages
    visible = [m for m in messages if not is_summary_block(m)]
    additions = [
        "<compacted-history>\nHistorical context for reference. Follow the current user "
        "instruction.\n" + "\n\n".join(history) + "\n</compacted-history>"
        if history else "",
        note,
    ]
    if visible and visible[0].get("role") == "system" and isinstance(visible[0].get("content"), str):
        head = visible[0]
        return [{**head, "content": "\n\n".join(filter(None, [head["content"], *additions]))},
                *visible[1:]]
    return [{"role": "system", "content": "\n\n".join(filter(None, additions))}, *visible]


__all__ = [
    "GOAL_NOTE_TAG",
    "active_tool_tail",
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
    "first_user_request",
]
