"""Calling the model: one streamed request and the stall watchdog."""

from __future__ import annotations

import time

# ─── Stall watchdog ──────────────────────────────────────────────────
# A request the provider cancelled for silence is re-sent this many times
# before the run ends with stop_reason "stalled".
MAX_STALL_RETRIES = 1
# Runtime events that mean the model produced a token.
_TOKEN_EVENT_TYPES = frozenset(
    {"delta", "thinking", "tool_call_start", "tool_call_delta", "tool_call"}
)


def _rate_since(tokens: int, since: float | None) -> float | None:
    """Tokens per second from ``since`` (monotonic) until now."""
    if since is None or tokens <= 0:
        return None
    elapsed = time.monotonic() - since
    return round(tokens / elapsed, 2) if elapsed > 0 else None


def _stall_stop_notice(last: str) -> str:
    return (
        f"{last} The model stalled twice in a row, so the run was stopped. The model "
        "server may be overloaded, swapping or hung: check `ollama ps`, memory pressure "
        "and the Mac's thermal state, then send the message again. (The silence limit is "
        "`stall_timeout` in config/models.toml, or CODEAGENTS_STALL_TIMEOUT.)"
    )
