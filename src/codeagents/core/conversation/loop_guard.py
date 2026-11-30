"""Stuck-loop detector for the agent's tool calls.

Overnight, nemotron re-read the same lines 15 times and ran the identical
grep three times in a row; gpt-oss repeated a call that kept failing the
same way. Like OpenHands' StuckDetector, the guard looks only at the
current request (everything after the latest user message) and compares
calls by tool name + normalized arguments, and results by content:

* a read-only call repeated with an unchanged result whose earlier copy is
  still in context gets a short "unchanged since step N" result instead of
  the content again (the call still runs — the result is only compared);
* the 3rd identical call with the same result gets a nudge to change
  approach, the 4th stops the turn;
* the same call failing with the same error: a hint on the 2nd, the turn
  stops on the 3rd.

Calls that change things (writes, edits, shell) are never short-circuited,
and a successful call of a *different* such tool counts as progress: it
resets the repeat counts, so "edit → run tests → edit → run tests" with an
identical test output is not a loop, but the same grep three times in a row
is.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

REPEAT_NUDGE = 3
REPEAT_STOP = 4
ERROR_HINT = 2
ERROR_STOP = 3

# Read-only by permission but with side effects (plans, KG, mail, sub-agents):
# their output is never replaced, even when it repeats.
STATEFUL_READ_ONLY_TOOLS = frozenset(
    {"task", "create_plan", "patch_plan", "mark_step", "kg_add", "send_to_session", "view_image", "show_image"}
)
# Tools whose identical repeats are expected (polling a background process
# until it changes); add names here instead of special-casing call sites.
LOOP_EXEMPT_TOOLS: set[str] = set()


@dataclass
class LoopVerdict:
    """What to do with one tool result."""

    result_text: str
    # User-visible warning (also what the model is told on a nudge).
    notice: str = ""
    # Non-empty: end the turn; the text explains why.
    stop: str = ""


@dataclass
class _Record:
    result_hash: str
    # The call whose full result the model can look up (step, tool_call_id).
    ref_step: int
    ref_id: str
    count: int  # identical (call, result) repeats since the last progress
    epoch: int
    error: str | None = None
    error_count: int = 0
    error_step: int = 0


def call_key(name: str, args: Any) -> str:
    """Tool name + arguments normalized for comparison."""
    return f"{name}:{json.dumps(_normalize(args), sort_keys=True, ensure_ascii=False)}"


def _normalize(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    if isinstance(value, str):
        text = value.strip()
        while text.startswith("./"):
            text = text[2:]
        return text
    return value


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()


def result_error(result_text: str) -> str | None:
    """The error a tool result reports (JSON ``{"error": ...}``), if any."""
    try:
        value = json.loads(result_text)
    except (ValueError, TypeError):
        return None
    if not isinstance(value, dict) or not value.get("error"):
        return None
    detail = value.get("error")
    extra = value.get("reason") or value.get("message_to_model") or ""
    return f"{detail} {extra}".strip() if isinstance(detail, str) else json.dumps(detail)


class LoopGuard:
    """Per-request state; call :meth:`observe` with every tool result."""

    def __init__(self) -> None:
        self.step = 0
        self._records: dict[str, _Record] = {}
        self._epoch = 0
        self._last_mutation: str | None = None

    def observe(
        self,
        *,
        name: str,
        args: Any,
        result_text: str,
        read_only: bool,
        tool_call_id: str = "",
        visible: Callable[[str], str | None] | None = None,
    ) -> LoopVerdict:
        """Record one executed call and decide what the model sees.

        ``visible(tool_call_id)`` returns the content that call's result
        still has in the prompt (None once dropped); a short-circuit is only
        safe while the earlier copy is intact (not elided or summarised).
        """
        self.step += 1
        key = call_key(name, args)
        digest = _digest(result_text)
        error = result_error(result_text)
        rec = self._records.get(key)
        if error is not None:
            return self._observe_error(name, key, rec, digest, error, result_text, tool_call_id)

        if not read_only and key != self._last_mutation:
            # A different state-changing call succeeded: that is progress.
            self._epoch += 1
            self._last_mutation = key
        same = rec is not None and rec.error is None and rec.result_hash == digest
        count = rec.count + 1 if same and rec.epoch == self._epoch else 1
        short_circuit = bool(
            same
            and read_only
            and name not in STATEFUL_READ_ONLY_TOOLS
            and name not in LOOP_EXEMPT_TOOLS
            and visible is not None
            and (shown := visible(rec.ref_id)) is not None
            and _digest(shown) == digest
        )
        if short_circuit:
            ref_step, ref_id = rec.ref_step, rec.ref_id
        else:
            ref_step, ref_id = self.step, tool_call_id
        self._records[key] = _Record(
            result_hash=digest, ref_step=ref_step, ref_id=ref_id, count=count, epoch=self._epoch
        )
        if name in LOOP_EXEMPT_TOOLS:
            return LoopVerdict(result_text)

        text = _unchanged_result(name, ref_step, result_text) if short_circuit else result_text
        if count >= REPEAT_STOP:
            return LoopVerdict(
                text,
                stop=(
                    f"Loop guard stopped the turn: `{name}` was called {count} times in a row "
                    "with the same arguments and returned the same result each time, so the "
                    "model was going in circles. Send a message to steer it (for example, what "
                    "to try instead)."
                ),
            )
        if count >= REPEAT_NUDGE:
            nudge = (
                f"You have now called {name} {count} times with the same arguments and got "
                "the same result every time; repeating it will not change anything. Change "
                "approach: use the result you already have, try different arguments or a "
                "different tool, or give your answer if you are done."
            )
            return LoopVerdict(
                _with_note(text, nudge),
                notice=f"Loop guard: `{name}` repeated {count}× with an identical result — "
                "told the model to change approach.",
            )
        return LoopVerdict(text)

    def _observe_error(
        self,
        name: str,
        key: str,
        rec: _Record | None,
        digest: str,
        error: str,
        result_text: str,
        tool_call_id: str,
    ) -> LoopVerdict:
        if rec is not None and rec.error == error:
            rec.error_count += 1
            rec.result_hash, rec.ref_id = digest, tool_call_id
        else:
            rec = _Record(
                result_hash=digest,
                ref_step=self.step,
                ref_id=tool_call_id,
                count=0,
                epoch=self._epoch,
                error=error,
                error_count=1,
                error_step=self.step,
            )
            self._records[key] = rec
        if rec.error_count >= ERROR_STOP:
            return LoopVerdict(
                result_text,
                stop=(
                    f"Loop guard stopped the turn: `{name}` failed {rec.error_count} times with "
                    f"the same arguments and the same error ({error[:200]})."
                ),
            )
        if rec.error_count >= ERROR_HINT:
            hint = (
                f"This exact {name} call already failed the same way at step "
                f"{rec.error_step}. Do not repeat it: fix the arguments (see the error) or "
                "take a different approach."
            )
            return LoopVerdict(_with_note(result_text, hint))
        return LoopVerdict(result_text)


def _unchanged_result(name: str, step: int, result_text: str) -> str:
    stub = {
        "status": "unchanged",
        "same_as_step": step,
        "message_to_model": f"The same {name} result is visible at step {step}. Use it for the next action.",
    }
    if name == "read_file":
        try:
            result = json.loads(result_text)
        except ValueError:
            result = None
        if isinstance(result, dict) and isinstance(result.get("selection_id"), str):
            # The lines are still visible. The next edit needs its exact version token.
            stub.update({k: result[k] for k in ("path", "selection_id", "selection_scope") if k in result})
    return json.dumps(stub, ensure_ascii=False)


def _with_note(result_text: str, note: str) -> str:
    """Add ``note`` for the model to a tool result (inside JSON objects)."""
    try:
        value = json.loads(result_text)
    except (ValueError, TypeError):
        value = None
    if isinstance(value, dict):
        return json.dumps({**value, "loop_guard": note}, ensure_ascii=False)
    return f"{result_text}\n[loop guard] {note}"


__all__ = [
    "ERROR_HINT",
    "ERROR_STOP",
    "LOOP_EXEMPT_TOOLS",
    "LoopGuard",
    "LoopVerdict",
    "REPEAT_NUDGE",
    "REPEAT_STOP",
    "STATEFUL_READ_ONLY_TOOLS",
    "call_key",
    "result_error",
]
