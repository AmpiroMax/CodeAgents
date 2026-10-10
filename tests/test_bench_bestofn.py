"""Best-of-n selection with a fake runner."""

from __future__ import annotations

from codeagents.bench.bestofn import StopAttempts, attempt_temperature, best_of_n
from codeagents.bench.graders import Grade


def _grade_by_score(outcome: float) -> Grade:
    return Grade(passed=outcome >= 1.0, score=outcome, summary=f"score {outcome}")


def test_keeps_the_first_passing_attempt_and_stops() -> None:
    ran: list[int] = []
    scores = {1: 0.2, 2: 1.0, 3: 1.0}

    def run(index: int) -> float:
        ran.append(index)
        return scores[index]

    result = best_of_n(run, _grade_by_score, 3)
    assert ran == [1, 2]
    assert result.passed and result.chosen.index == 2
    assert [a.passed for a in result.attempts] == [False, True]


def test_records_every_attempt_when_asked_not_to_stop() -> None:
    result = best_of_n(lambda i: 1.0, _grade_by_score, 3, stop_on_pass=False)
    assert len(result.attempts) == 3 and result.chosen.index == 1


def test_without_a_pass_the_best_score_wins_earliest_on_ties() -> None:
    scores = {1: 0.3, 2: 0.6, 3: 0.6}
    result = best_of_n(lambda i: scores[i], _grade_by_score, 3)
    assert not result.passed and result.chosen.index == 2 and len(result.attempts) == 3


def test_crashes_are_failed_attempts_not_fatal() -> None:
    def run(index: int) -> float:
        if index == 1:
            raise RuntimeError("model fell over")
        return 1.0

    def grade(outcome: float) -> Grade:
        return _grade_by_score(outcome)

    result = best_of_n(run, grade, 3)
    first, second = result.attempts
    assert first.error == "RuntimeError: model fell over" and not first.passed
    assert second.passed and result.chosen is second

    broken = best_of_n(lambda i: 1.0, lambda o: 1 / 0, 2)
    assert all(a.error.startswith("grader: ZeroDivisionError") for a in broken.attempts)
    assert not broken.passed


def test_stop_attempts_ends_the_series_without_a_record() -> None:
    def run(index: int) -> float:
        if index == 2:
            raise StopAttempts("on battery")
        return 0.1

    result = best_of_n(run, _grade_by_score, 3)
    assert len(result.attempts) == 1 and result.stopped == "on battery"


def test_should_continue_is_checked_between_attempts() -> None:
    budget = iter([False])
    result = best_of_n(lambda i: 0.0, _grade_by_score, 5, should_continue=lambda: next(budget))
    assert len(result.attempts) == 1


def test_on_attempt_sees_each_attempt() -> None:
    seen: list[int] = []
    best_of_n(lambda i: 0.0, _grade_by_score, 2, on_attempt=lambda a: seen.append(a.index))
    assert seen == [1, 2]


def test_temperature_only_for_several_attempts() -> None:
    assert attempt_temperature(1) is None
    assert attempt_temperature(3) == 0.7
    assert attempt_temperature(2, 0.9) == 0.9
