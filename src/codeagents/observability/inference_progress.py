"""Opt-in per-request measurements for the live inference panel."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from contextvars import ContextVar

publish_inference_progress: ContextVar[bool] = ContextVar("publish_inference_progress", default=False)
TOKEN_WINDOWS = (100, 1000, 10000)


class DecodeProgress:
    """Sample streamed text with the fallback tokenizer and monotonic time."""

    def __init__(self, started: float) -> None:
        self.last_at = started
        self.pending: list[str] = []
        self.samples: deque[tuple[int, float]] = deque(maxlen=512)
        self.tokens = 0

    def sample(self, now: float, token_count: Callable[[str], int]) -> bool:
        if now - self.last_at < 0.5 or not self.pending:
            return False
        tokens = token_count("".join(self.pending))
        self.pending.clear()
        self.samples.append((tokens, now - self.last_at))
        self.tokens += tokens
        self.last_at = now
        return True

    def rates(self) -> dict[str, float]:
        speeds: dict[str, float] = {}
        for window in TOKEN_WINDOWS:
            remaining = window
            duration = 0.0
            for tokens, seconds in reversed(self.samples):
                if tokens <= 0:
                    continue
                used = min(tokens, remaining)
                duration += seconds * used / tokens
                remaining -= used
                if not remaining:
                    break
            if not remaining and duration > 0:
                speeds[str(window)] = round(window / duration, 1)
        return speeds
