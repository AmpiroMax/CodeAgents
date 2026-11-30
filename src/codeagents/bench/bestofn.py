"""Best-of-n for background work: several attempts, keep one that verifies.

One attempt per cell is a lottery for local models (the 2026-10-10 runs had
exactly one), so background and nightly tasks may sample ``n`` attempts at a
moderate temperature in separate workspaces and keep the first one that
passes its grader or verifier ("Large Language Monkeys", arXiv:2407.21787).
Every attempt is recorded. Too slow for interactive chat by design.

:func:`best_of_n` is generic: pass how to run attempt ``k`` and how to grade
its outcome. :func:`codeagents.bench.nightly.run_task_best_of_n` binds it to
a bench task.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Generic, Sequence, TypeVar

from codeagents.bench.graders import Grade

T = TypeVar("T")

# Sampling temperature for attempts when n > 1.
DEFAULT_TEMPERATURE = 0.7


class StopAttempts(Exception):
    """Raised by ``run_attempt`` to end the series early (e.g. the laptop
    went on battery); nothing is recorded for that attempt."""


@dataclass
class Attempt(Generic[T]):
    index: int  # 1-based
    outcome: T | None
    grade: Grade | None
    error: str = ""

    @property
    def passed(self) -> bool:
        return self.grade is not None and self.grade.passed and not self.error

    @property
    def score(self) -> float:
        return self.grade.score if self.grade is not None else 0.0


@dataclass
class BestOfN(Generic[T]):
    attempts: list[Attempt[T]] = field(default_factory=list)
    # First passing attempt; if none passed, the best-scoring one (earliest on ties).
    chosen: Attempt[T] | None = None
    # Why the series ended early (a StopAttempts message), if it did.
    stopped: str = ""

    @property
    def passed(self) -> bool:
        return self.chosen is not None and self.chosen.passed


def attempt_temperature(n: int, temperature: float = DEFAULT_TEMPERATURE) -> float | None:
    """Sampling temperature for ``n`` attempts: the model's own default for a
    single attempt (comparable night to night), ``temperature`` otherwise."""
    return temperature if n > 1 else None


def choose_attempt(
    attempts: Sequence[T], *, passed: Callable[[T], bool], rank: Callable[[T], tuple[float, int]],
) -> T | None:
    """First passing attempt, otherwise the highest-scoring eligible attempt."""
    for attempt in attempts:
        if passed(attempt):
            return attempt
    return max(attempts, key=rank, default=None)


def best_of_n(
    run_attempt: Callable[[int], T],
    grade: Callable[[T], Grade],
    n: int,
    *,
    stop_on_pass: bool = True,
    first_attempt: int = 1,
    should_continue: Callable[[], bool] | None = None,
    on_attempt: Callable[[Attempt[T]], Any] | None = None,
) -> BestOfN[T]:
    """Run up to ``n`` attempts and keep the first that passes ``grade``.

    A crash in ``run_attempt`` or ``grade`` is recorded as a failed attempt;
    :class:`StopAttempts` ends the series without recording one.
    ``should_continue`` is asked before every attempt after the first (e.g.
    "is there budget left?").
    """
    result: BestOfN[T] = BestOfN()
    for index in range(first_attempt, first_attempt + max(n, 1)):
        if index > first_attempt and should_continue is not None and not should_continue():
            break
        try:
            outcome = run_attempt(index)
        except StopAttempts as exc:
            result.stopped = str(exc) or "stopped"
            break
        except Exception as exc:
            attempt: Attempt[T] = Attempt(index, None, None, error=f"{type(exc).__name__}: {exc}")
        else:
            try:
                attempt = Attempt(index, outcome, grade(outcome))
            except Exception as exc:
                attempt = Attempt(index, outcome, None, error=f"grader: {type(exc).__name__}: {exc}")
        result.attempts.append(attempt)
        if on_attempt is not None:
            on_attempt(attempt)
        if attempt.passed and stop_on_pass:
            break
    result.chosen = choose_attempt(
        result.attempts, passed=lambda a: a.passed, rank=lambda a: (a.score, -a.index),
    )
    return result
