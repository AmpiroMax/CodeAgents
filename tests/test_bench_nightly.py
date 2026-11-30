"""The nightly runner end to end, with the scripted fake model (no Ollama)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from codeagents.bench import executors, nightly
from codeagents.bench.agent_run import ScriptedRuntime
from codeagents.bench.executors import AttemptSpec, InProcessExecutor, SubprocessExecutor
from codeagents.bench.nightly import NightlyOptions, run_nightly, run_task_best_of_n
from codeagents.bench.power import PowerSource, ThermalState
from codeagents.bench.report import RESULTS_FILE, ResultRow, write_results
from codeagents.bench.tasks import FIXTURES_DIR, TASKS_DIR, load_tasks

NIGHT = "2026-10-11-nightly"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    monkeypatch.setenv("CODEAGENTS_DISABLE_MCP", "1")
    # Real model names must not create registry/model_params files.
    monkeypatch.setattr(nightly, "_ensure_param_files", lambda models: None)


class Harness:
    def __init__(self, tmp_path: Path) -> None:
        self.runs = tmp_path / "runs"
        self.notifications: list[tuple[str, str]] = []
        self.power = [PowerSource(on_ac=True, percent=100)]
        self.thermal = [ThermalState(speed_limit=100)]
        self.snapshot: dict[str, Any] = {"version": "0.40.2", "models": {}, "missing": []}

    def _next(self, seq: list) -> Any:
        return seq.pop(0) if len(seq) > 1 else seq[0]

    def run(self, tasks: list[str], *, models: list[str] | None = None, runtime_factory=None, **kw: Any):
        options = NightlyOptions(
            models=models or ["fake"],
            tasks=tasks,
            out_dir=self.runs / NIGHT,
            runs_root=self.runs,
            isolate=False,
            sandbox=False,
            caffeinate=False,
            thermal_poll_seconds=0,
            **kw,
        )
        return run_nightly(
            options,
            executor=InProcessExecutor(runtime_factory),
            read_power=lambda: self._next(self.power),
            read_thermal=lambda: self._next(self.thermal),
            sleep=lambda seconds: None,
            snapshot=lambda models: dict(self.snapshot),
            post_notification=lambda title, message: self.notifications.append((title, message)) or True,
            echo=False,
        )


def test_dry_run_writes_results_and_summaries(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    outcome = h.run(["bugfix", "loop_trap", "weather_probe.ask"])
    night = h.runs / NIGHT
    status = {row.task: row.status for row in outcome.rows}
    assert status == {"weather_probe.ask": "failed", "loop_trap": "passed", "bugfix": "passed"}
    assert outcome.exit_code == 0 and h.notifications == []
    rows = [json.loads(line) for line in (night / RESULTS_FILE).read_text().splitlines()]
    assert [r["task"] for r in rows] == ["weather_probe.ask", "loop_trap", "bugfix"]
    bugfix = rows[-1]
    assert bugfix["attempts"][0]["dir"] == "bugfix/fake/attempt-1"
    assert bugfix["attempts"][0]["tokens_per_sec"] > 0
    assert (night / "bugfix" / "fake" / "attempt-1" / "grade.json").is_file()
    html = (night / "summary.html").read_text()
    assert '<meta charset="utf-8">' in html and "https://" not in html
    assert "| bugfix | PASS 1.00 |" in (night / "summary.md").read_text()
    env = json.loads((night / "environment.json").read_text())
    assert env["ollama"]["version"] == "0.40.2" and env["git"]["commit"]


def test_generic_web_benchmark_runs_and_grades_offline(tmp_path: Path, monkeypatch) -> None:
    from codeagents.tools import native_code

    url = "https://example.com/visit"
    requests = []

    def web_search(workspace, args):
        requests.append(("search", args))
        return {"results": [{"url": url}]}

    def web_fetch(workspace, args):
        requests.append(("fetch", args))
        return {"url": url, "text": "Sunday: 10:00–17:00"}

    monkeypatch.setattr(native_code, "web_search", web_search)
    monkeypatch.setattr(native_code, "web_fetch", web_fetch)
    queries = {"query": "museum opening hours", "additional_queries": ["gallery opening hours"]}
    turns = [
        {"tool": "web_search", "arguments": queries},
        {"tool": "web_fetch", "arguments": {"url": url}},
        {"text": "Sunday hours found on the visitor page."},
    ]
    outcome = Harness(tmp_path).run(["web_multi_query"], runtime_factory=lambda _: ScriptedRuntime(turns))
    [row] = outcome.rows
    assert row.status == "passed" and row.score == 1.0
    assert requests == [("search", queries), ("fetch", {"url": url})]


def test_regression_against_the_previous_night_notifies(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    previous = h.runs / "2026-10-10-nightly"
    previous.mkdir(parents=True)
    write_results(
        previous / RESULTS_FILE,
        [ResultRow(night=previous.name, task="weather_probe.ask", model="fake", status="passed", score=1.0)],
    )
    outcome = h.run(["weather_probe.ask"])
    assert outcome.regressions == 1 and outcome.exit_code == 1
    diff = json.loads((h.runs / NIGHT / "diff.json").read_text())
    assert diff["previous"] == "2026-10-10-nightly"
    assert diff["regressions"][0]["summary"] == "answered without the web"
    (title, message), = h.notifications
    assert title == "CodeAgents nightly" and "1 regression(s): weather_probe.ask × fake" in message


def test_battery_power_stops_before_the_first_task(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.power = [PowerSource(on_ac=False, percent=64)]
    outcome = h.run(["bugfix", "loop_trap"])
    assert [row.status for row in outcome.rows] == ["skipped", "skipped"]
    assert "on battery (64%)" in outcome.aborted and outcome.exit_code == 2
    assert "stopped: on battery" in h.notifications[0][1]
    assert not (h.runs / NIGHT / "bugfix").exists()


def test_unplugging_mid_run_skips_the_rest(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    ac, battery = PowerSource(on_ac=True), PowerSource(on_ac=False, percent=99)
    h.power = [ac, ac, battery]  # start, before task 1, before task 2
    outcome = h.run(["loop_trap", "bugfix"])
    assert [row.status for row in outcome.rows] == ["passed", "skipped"]
    assert outcome.aborted == "switched to battery (99%)"


def test_allow_battery_runs_anyway(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.power = [PowerSource(on_ac=False, percent=80)]
    outcome = h.run(["loop_trap"], require_ac=False)
    assert outcome.rows[0].status == "passed" and not outcome.aborted


def test_thermal_throttling_pauses_between_tasks(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    hot, cool = ThermalState(speed_limit=70), ThermalState(speed_limit=100)
    h.thermal = [hot, hot, cool]
    h.run(["loop_trap"])
    log = (h.runs / NIGHT / "nightly.log").read_text()
    assert "thermal: throttled (CPU_Speed_Limit=70); pausing" in log
    assert "cool again" in log


def test_best_of_n_keeps_the_first_passing_attempt(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    temperatures: list[Any] = []
    answers = iter(["Порт 8080.", "Порт не задан: файлы ссылаются друг на друга по кругу.", "unused"])

    class Recording(ScriptedRuntime):
        def chat_stream(self, **kwargs: Any):
            temperatures.append(kwargs.get("temperature"))
            return super().chat_stream(**kwargs)

    outcome = h.run(
        ["loop_trap"],
        attempts=3,
        runtime_factory=lambda inner: Recording([{"text": next(answers)}]),
    )
    (row,) = outcome.rows
    assert row.status == "passed" and row.chosen_attempt == 2
    assert [a["status"] for a in row.attempts] == ["failed", "passed"]
    assert {a["temperature"] for a in row.attempts} == {0.7} and set(temperatures) == {0.7}
    attempts = h.runs / NIGHT / "loop_trap" / "fake"
    assert sorted(p.name for p in attempts.iterdir()) == ["attempt-1", "attempt-2"]


def _retry_tasks(tmp_path: Path) -> Path:
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir(parents=True)
    text = (TASKS_DIR / "loop_trap.toml").read_text(encoding="utf-8")
    (tasks_dir / "loop_trap.toml").write_text(text.replace("max_tool_calls = 40\n", "max_tool_calls = 40\nretry = true\n"))
    return tasks_dir


def test_a_failed_retry_task_gets_a_second_attempt_at_the_end(tmp_path: Path) -> None:
    """Games flip pass/fail night to night on one sample; leftover budget
    buys them a second one, at the model's own temperature."""
    h = Harness(tmp_path)
    temperatures: list[Any] = []
    answers = iter(["Порт 8080.", "Порт не задан: файлы ссылаются друг на друга по кругу."])

    class Recording(ScriptedRuntime):
        def chat_stream(self, **kwargs: Any):
            temperatures.append(kwargs.get("temperature"))
            return super().chat_stream(**kwargs)

    outcome = h.run(
        ["loop_trap"],
        tasks_dir=_retry_tasks(tmp_path),
        runtime_factory=lambda inner: Recording([{"text": next(answers)}]),
    )
    (row,) = outcome.rows
    assert row.status == "passed" and row.chosen_attempt == 2
    assert [(a["attempt"], a["status"]) for a in row.attempts] == [(1, "failed"), (2, "passed")]
    assert set(temperatures) == {None}  # no forced temperature
    attempts = h.runs / NIGHT / "loop_trap" / "fake"
    assert sorted(p.name for p in attempts.iterdir()) == ["attempt-1", "attempt-2"]
    log = (h.runs / NIGHT / "nightly.log").read_text(encoding="utf-8")
    assert "retry loop_trap × fake" in log


def test_no_retry_without_a_full_slot_of_budget_or_when_off(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    factory = lambda inner: ScriptedRuntime([{"text": "Порт 8080."}])  # noqa: E731
    outcome = h.run(["loop_trap"], tasks_dir=_retry_tasks(tmp_path), runtime_factory=factory, budget_hours=0.1)
    assert [a["attempt"] for a in outcome.rows[0].attempts] == [1]
    assert "no retry for loop_trap" in (h.runs / NIGHT / "nightly.log").read_text(encoding="utf-8")
    h2 = Harness(tmp_path / "off")
    outcome = h2.run(["loop_trap"], tasks_dir=_retry_tasks(tmp_path / "off"), runtime_factory=factory,
                     retry_failed=False)
    assert [a["attempt"] for a in outcome.rows[0].attempts] == [1]


def test_shipped_games_are_retried() -> None:
    tasks = {task.id: task for task in load_tasks()}
    assert tasks["pacman"].retry and tasks["tetris"].retry
    assert not tasks["bugfix"].retry


def test_no_budget_left_skips_tasks(tmp_path: Path) -> None:
    outcome = Harness(tmp_path).run(["loop_trap"], budget_hours=0)
    assert outcome.rows[0].status == "skipped" and outcome.rows[0].summary == "night budget exhausted"


def test_missing_models_are_skipped_and_a_dead_ollama_stops_the_night(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.snapshot = {"version": "0.40.2", "models": {}, "missing": ["ghost:1b"]}
    outcome = h.run(["loop_trap"], models=["fake", "ghost:1b"])
    assert [(r.model, r.status, r.summary) for r in outcome.rows][1] == ("ghost:1b", "skipped", "model not installed")
    assert not outcome.aborted

    h = Harness(tmp_path / "down")
    h.snapshot = {"version": None, "models": {}, "missing": ["ghost:1b"], "error": "URLError: refused"}
    outcome = h.run(["loop_trap"], models=["ghost:1b"])
    assert outcome.aborted.startswith("Ollama unreachable") and outcome.exit_code == 2


def test_run_task_best_of_n_is_usable_on_its_own(tmp_path: Path) -> None:
    (task,) = load_tasks(only=["bugfix"])
    result = run_task_best_of_n(task, "fake", out_dir=tmp_path, attempts=2)
    assert result.passed and len(result.attempts) == 1
    assert result.chosen.outcome.run.temperature == 0.7
    assert result.chosen.grade.summary == "6/6 tests pass"


def _spec(tmp_path: Path, task_id: str, max_minutes: float = 1.0) -> AttemptSpec:
    (task,) = load_tasks(only=[task_id])
    run_dir = tmp_path / "attempt-1"
    return AttemptSpec(
        task=task,
        model="fake",
        attempt=1,
        temperature=None,
        workspace=task.prepare_workspace(run_dir / "workspace"),
        run_dir=run_dir,
        max_minutes=max_minutes,
        max_tool_calls=task.max_tool_calls,
    )


def test_subprocess_executor_runs_the_child(tmp_path: Path) -> None:
    executor = SubprocessExecutor(tmp_path, tasks_dir=TASKS_DIR, fixtures_dir=FIXTURES_DIR, sandbox_profile=None)
    spec = _spec(tmp_path, "bugfix")
    run = executor(spec)
    assert run.stop_reason == "completed" and run.tool_counts == {"edit_file": 2}, (
        (spec.run_dir / "child.log").read_text()
    )
    assert "WORD_RE.findall" in (spec.workspace / "textstats" / "stats.py").read_text()
    env = executor.environment()
    assert env["CODEAGENTS_CHATS_DIR"] == str(tmp_path / ".state" / "chats")
    assert "CODEAGENTS_BASH_SANDBOX" not in env or env["CODEAGENTS_BASH_SANDBOX"] != "0"
    sandboxed = SubprocessExecutor(
        tmp_path, tasks_dir=TASKS_DIR, fixtures_dir=FIXTURES_DIR, sandbox_profile=tmp_path / "sandbox.sb"
    )
    assert sandboxed.command(tmp_path / "spec.json")[:3] == ["sandbox-exec", "-f", str(tmp_path / "sandbox.sb")]
    # No bash sandbox inside the night's sandbox (macOS cannot nest them).
    assert sandboxed.environment()["CODEAGENTS_BASH_SANDBOX"] == "0"


def test_subprocess_executor_kills_a_hung_child(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(executors, "KILL_GRACE_SECONDS", 0.5)
    executor = SubprocessExecutor(tmp_path, tasks_dir=TASKS_DIR, fixtures_dir=FIXTURES_DIR, sandbox_profile=None)
    monkeypatch.setattr(executor, "command", lambda spec_path: [sys.executable, "-c", "import time; time.sleep(60)"])
    run = executor(_spec(tmp_path, "loop_trap", max_minutes=0.001))
    assert run.stop_reason == "killed" and run.error.startswith("killed after the time limit")


def test_agent_environment_bypasses_the_proxy_for_the_local_runtime() -> None:
    env = executors.agent_environment({"NO_PROXY": "example.com,localhost", "HTTPS_PROXY": "http://proxy:3128"})
    assert env["NO_PROXY"] == "example.com,localhost,127.0.0.1"
    assert env["no_proxy"] == "localhost,127.0.0.1"
    assert env["CODEAGENTS_DISABLE_MCP"] == "1"


def test_sandbox_profile_only_allows_the_night_dir_and_caches(tmp_path: Path) -> None:
    text = executors.sandbox_profile(tmp_path).read_text()
    assert "(deny file-write*)" in text and f'(subpath "{tmp_path.resolve()}")' in text
    assert "Library/Caches" in text


def _args(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    nightly.add_nightly_arguments(parser)
    return parser.parse_args(list(argv))


def test_options_from_args_and_defaults() -> None:
    defaults = {"models": ["qwen", "gemma"], "attempts": 1, "budget_hours": 8.0, "notify": "problems"}
    opts = nightly.options_from_args(_args(), defaults)
    assert opts.models == ["qwen", "gemma"] and opts.sandbox and opts.isolate and opts.require_ac
    opts = nightly.options_from_args(
        _args("--models", "a,b", "c", "--tasks", "bugfix,weather_probe", "--attempts", "3", "--allow-battery", "--in-process"),
        defaults,
    )
    assert opts.models == ["a", "b", "c"] and opts.tasks == ["bugfix", "weather_probe"]
    assert opts.attempts == 3 and not opts.require_ac and not opts.sandbox and not opts.isolate
    assert nightly.options_from_args(_args("--dry-run"), defaults).models == ["fake"]
    with pytest.raises(SystemExit):
        nightly.options_from_args(_args(), {})


def test_profile_keys_resolve_to_runtime_model_names() -> None:
    from codeagents.core.config import load_app_config

    general = load_app_config().models["general"].name
    assert nightly.resolve_models(["general", "x:1b", "fake"]) == [general, "x:1b", "fake"]


def test_repo_defaults_parse() -> None:
    defaults = nightly.load_defaults()
    assert defaults["models"] and defaults["attempts"] == 1 and defaults["notify"] == "problems"


def test_cli_bench_nightly_list(monkeypatch, capsys) -> None:
    from codeagents import cli

    monkeypatch.setattr(sys, "argv", ["codeagents", "bench", "nightly", "--list"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "weather_probe.ask" in out and "web_multi_query" in out
    assert "weather_probe.research" not in out
