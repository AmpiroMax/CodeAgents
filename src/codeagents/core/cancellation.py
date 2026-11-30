"""Cooperative cancellation shared by the model stream and in-flight tools."""

from collections.abc import Callable
from contextvars import ContextVar

run_cancelled: ContextVar[Callable[[], bool] | None] = ContextVar("run_cancelled", default=None)
