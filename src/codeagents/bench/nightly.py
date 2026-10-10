"""``codeagents bench nightly``: the regression suite, safe to leave running
overnight on a laptop.

    codeagents bench nightly [--models a,b] [--tasks pacman,bugfix] [--attempts N]
    .venv/bin/python scripts/nightly.py --dry-run          # fake model, no Ollama

Runs serially, task-major (every model gets the cheap probes first and the
long research task last), one attempt at a time. Every attempt gets a fresh
workspace under ``bench_runs/<date>-nightly/<task>/<model>/attempt-<k>/`` and
its own child process under ``sandbox-exec`` (writes only inside the night's
directory, temp dirs and caches); grading runs here, outside the sandbox,
because Chrome brings its own (pytest over model-written code goes back under
the sandbox).

Laptop safety: a ``caffeinate -i -s -w <pid>`` assertion for the whole run,
an AC-power check at start and between tasks, a pause while ``pmset -g
therm`` reports throttling, a wall-clock limit per task and a total budget.

Outputs: ``results.jsonl``, ``environment.json`` (Ollama version, model
digests, commit), ``diff.json`` against the previous night, ``summary.md``,
``summary.html`` and ``nightly.log``. A regression, a harness error or an
early stop posts a macOS notification.

Exit status: 0 — ran, nothing regressed; 1 — regressions; 2 — harness or
grader errors, or the run stopped early.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import tomllib
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, MutableMapping

from codeagents.bench import power
from codeagents.bench.agent_run import AttemptRun, ollama_stop, run_agent, slug
from codeagents.bench.bestofn import (
    DEFAULT_TEMPERATURE,
    Attempt,
    BestOfN,
    StopAttempts,
    attempt_temperature,
    best_of_n,
)
from codeagents.bench.environment import (
    git_state,
    host_info,
    is_fake_model,
    ollama_snapshot,
    pin_changes,
)
from codeagents.bench.graders import Grade, GradeContext, RunArtifacts, grade_run, load_events
from codeagents.bench.report import (
    ENVIRONMENT_FILE,
    RESULTS_FILE,
    ResultRow,
    diff_nights,
    find_previous_night,
    load_results,
    notify,
    render_html,
    render_markdown,
    write_results,
)
from codeagents.bench.tasks import BENCH_DIR, FIXTURES_DIR, TASKS_DIR, TaskSpec, load_tasks
from codeagents.core.config import PROJECT_ROOT

DEFAULTS_FILE = BENCH_DIR / "nightly.toml"
RUNS_ROOT = PROJECT_ROOT / "bench_runs"
# The child gets this long past its own limit to write results before a kill.
KILL_GRACE_SECONDS = 180
# Do not start a task with less budget than this left.
MIN_TASK_SECONDS = 60
NOTIFY_TITLE = "CodeAgents nightly"


class StopNight(StopAttempts):
    """Stop the remaining tasks (the laptop went on battery)."""


@dataclass
class NightlyOptions:
    models: list[str]
    tasks: list[str] = field(default_factory=list)
    attempts: int = 1
    temperature: float = DEFAULT_TEMPERATURE
    budget_hours: float = 8.0
    # Optional cap on every task's own max_minutes.
    max_minutes: float | None = None
    out_dir: Path | None = None
    runs_root: Path = RUNS_ROOT
    tasks_dir: Path = TASKS_DIR
    fixtures_dir: Path = FIXTURES_DIR
    sandbox: bool = True
    # Each attempt in a child process (needed for the sandbox and hard kills).
    isolate: bool = True
    caffeinate: bool = True
    require_ac: bool = True
    thermal_max_wait_minutes: float = 30.0
    thermal_poll_seconds: float = 60.0
    notify: str = "problems"
    require_pinned: bool = False


@dataclass
class AttemptSpec:
    task: TaskSpec
    model: str
    attempt: int
    temperature: float | None
    workspace: Path
    run_dir: Path
    max_minutes: float
    max_tool_calls: int


@dataclass
class AttemptOutcome:
    run: AttemptRun
    artifacts: RunArtifacts
    thermal_wait_seconds: float = 0.0


@dataclass
class NightlyOutcome:
    night_dir: Path
    rows: list[ResultRow]
    regressions: int = 0
    errors: int = 0
    aborted: str = ""

    @property
    def exit_code(self) -> int:
        if self.aborted or self.errors:
            return 2
        return 1 if self.regressions else 0


Executor = Callable[[AttemptSpec], AttemptRun]


# ── Night bookkeeping ─────────────────────────────────────────────────


class NightLog:
    def __init__(self, path: Path | None, *, echo: bool = True) -> None:
        self.path = path
        self.echo = echo

    def __call__(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        if self.echo:
            print(line, flush=True)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")


def new_night_dir(runs_root: Path, day: str) -> Path:
    base = runs_root / f"{day}-nightly"
    if not base.exists():
        return base
    n = 2
    while (runs_root / f"{day}-nightly-{n}").exists():
        n += 1
    return runs_root / f"{day}-nightly-{n}"


def load_defaults(path: Path = DEFAULTS_FILE) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def sandbox_profile(night_dir: Path) -> Path:
    """Seatbelt profile: writes only into the night's directory, temp dirs,
    tool caches and the app's own log directory."""
    home = Path.home()
    allowed = [
        night_dir.resolve(),
        Path("/private/tmp"),
        Path("/private/var/folders"),
        home / ".npm",
        home / ".cache",
        home / "Library/Caches",
        PROJECT_ROOT / ".codeagents",
    ]
    rules = "\n".join(f'  (subpath "{p.resolve() if p.exists() else p}")' for p in allowed)
    profile = night_dir / "sandbox.sb"
    profile.write_text(
        "(version 1)\n(allow default)\n(deny file-write*)\n(allow file-write*\n"
        f"{rules}\n"
        '  (literal "/dev/null") (literal "/dev/zero") (regex #"^/dev/tty") (regex #"^/dev/fd/"))\n',
        encoding="utf-8",
    )
    return profile


# ── Executors: where an attempt's agent loop runs ─────────────────────


def agent_environment(env: MutableMapping[str, str]) -> MutableMapping[str, str]:
    """Process environment for agent runs (as in scripts/agent_bench.py): no
    MCP servers, and the local runtime never goes through HTTP(S)_PROXY."""
    env.setdefault("CODEAGENTS_DISABLE_MCP", "1")
    for key in ("NO_PROXY", "no_proxy"):
        hosts = [h for h in env.get(key, "").split(",") if h]
        env[key] = ",".join(hosts + [h for h in ("localhost", "127.0.0.1") if h not in hosts])
    return env



class InProcessExecutor:
    """Run the agent loop in this process (tests, ``--in-process``)."""

    def __init__(self, runtime_factory: Callable[[Any], Any] | None = None) -> None:
        self.runtime_factory = runtime_factory

    def __call__(self, spec: AttemptSpec) -> AttemptRun:
        return run_agent(
            spec.task,
            spec.model,
            workspace=spec.workspace,
            run_dir=spec.run_dir,
            attempt=spec.attempt,
            temperature=spec.temperature,
            max_minutes=spec.max_minutes,
            max_tool_calls=spec.max_tool_calls,
            runtime_factory=self.runtime_factory,
        )


class SubprocessExecutor:
    """Run each attempt in ``python -m codeagents.bench.child``, optionally
    under ``sandbox-exec``; kill it if it outlives its limit."""

    def __init__(
        self,
        night_dir: Path,
        *,
        tasks_dir: Path,
        fixtures_dir: Path,
        sandbox_profile: Path | None,
    ) -> None:
        self.night_dir = night_dir
        self.tasks_dir = tasks_dir
        self.fixtures_dir = fixtures_dir
        self.sandbox_profile = sandbox_profile

    def command(self, spec_path: Path) -> list[str]:
        argv = [sys.executable, "-m", "codeagents.bench.child", str(spec_path)]
        if self.sandbox_profile is not None:
            argv = ["sandbox-exec", "-f", str(self.sandbox_profile), *argv]
        return argv

    def environment(self) -> dict[str, str]:
        import codeagents

        src = str(Path(codeagents.__file__).resolve().parents[1])
        state = self.night_dir / ".state"
        env = dict(agent_environment(dict(os.environ)))
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [src, env.get("PYTHONPATH", "")]))
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["CODEAGENTS_CHATS_DIR"] = str(state / "chats")
        env["CODEAGENTS_PLANS_DIR"] = str(state / "plans")
        # `python -m pytest` in the agent's shell should find the venv's pytest.
        env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", "")])
        if self.sandbox_profile is not None:
            # Lets tools that start Chrome (which cannot run under
            # sandbox-exec) know to skip it, as in scripts/agent_bench.py.
            env["CODEAGENTS_BENCH_SANDBOXED"] = "1"
        return env

    def __call__(self, spec: AttemptSpec) -> AttemptRun:
        spec.run_dir.mkdir(parents=True, exist_ok=True)
        spec_path = spec.run_dir / "spec.json"
        spec_path.write_text(
            json.dumps(
                {
                    "tasks_dir": str(self.tasks_dir),
                    "fixtures_dir": str(self.fixtures_dir),
                    "task": spec.task.id,
                    "model": spec.model,
                    "attempt": spec.attempt,
                    "temperature": spec.temperature,
                    "workspace": str(spec.workspace),
                    "run_dir": str(spec.run_dir),
                    "max_minutes": spec.max_minutes,
                    "max_tool_calls": spec.max_tool_calls,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        run_json = spec.run_dir / "run.json"
        run_json.unlink(missing_ok=True)
        killed = False
        started = time.monotonic()
        with (spec.run_dir / "child.log").open("w", encoding="utf-8") as child_log:
            proc = subprocess.Popen(
                self.command(spec_path),
                cwd=spec.workspace,
                env=self.environment(),
                stdin=subprocess.DEVNULL,
                stdout=child_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                returncode = proc.wait(timeout=spec.max_minutes * 60 + KILL_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                killed = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                returncode = proc.wait()
                ollama_stop(spec.model)
        if run_json.is_file():
            return AttemptRun.from_dict(json.loads(run_json.read_text(encoding="utf-8")))
        reason = "killed after the time limit" if killed else f"child exited with status {returncode}"
        return AttemptRun(
            task=spec.task.id,
            model=spec.model,
            attempt=spec.attempt,
            temperature=spec.temperature,
            stop_reason="killed" if killed else "harness_error",
            wall_seconds=round(time.monotonic() - started, 1),
            error=f"{reason}; see {spec.run_dir.name}/child.log",
        )


# ── One task × model, best of n ───────────────────────────────────────


def attempt_dir(night_dir: Path, task: TaskSpec, model: str, attempt: int) -> Path:
    return night_dir / task.id / slug(model) / f"attempt-{attempt}"


def run_task_best_of_n(
    task: TaskSpec,
    model: str,
    *,
    out_dir: Path,
    attempts: int = 3,
    temperature: float = DEFAULT_TEMPERATURE,
    executor: Executor | None = None,
    grade_context: GradeContext | None = None,
    max_minutes: float | None = None,
    deadline: float | None = None,
    fixtures_dir: Path = FIXTURES_DIR,
    should_continue: Callable[[], bool] | None = None,
    before_attempt: Callable[[int], float] | None = None,
    on_attempt: Callable[[Attempt[AttemptOutcome]], Any] | None = None,
) -> BestOfN[AttemptOutcome]:
    """Up to ``attempts`` runs of ``task`` in separate workspaces under
    ``out_dir``; keeps the first that passes the task's grader. Reusable by
    background jobs: ``run_task_best_of_n(task, model, out_dir=..., attempts=3)``.

    ``max_minutes`` caps the task's own limit and ``deadline`` (a
    ``time.monotonic()`` value) caps every attempt to the time left.
    ``before_attempt(k)`` runs first (thermal pause; raises
    :class:`StopAttempts` to stop) and returns seconds waited.
    """
    executor = executor or InProcessExecutor()
    grade_context = grade_context or GradeContext()
    temp = attempt_temperature(attempts, temperature)

    def run_attempt(index: int) -> AttemptOutcome:
        waited = before_attempt(index) if before_attempt is not None else 0.0
        run_dir = attempt_dir(out_dir, task, model, index)
        workspace = task.prepare_workspace(run_dir / "workspace", fixtures_dir=fixtures_dir)
        limit = task.max_minutes if max_minutes is None else min(task.max_minutes, max_minutes)
        if deadline is not None:
            limit = max(min(limit, (deadline - time.monotonic()) / 60), 0.5)
        run = executor(
            AttemptSpec(
                task=task,
                model=model,
                attempt=index,
                temperature=temp,
                workspace=workspace,
                run_dir=run_dir,
                max_minutes=limit,
                max_tool_calls=task.max_tool_calls,
            )
        )
        artifacts = RunArtifacts(
            task=task,
            workspace=workspace,
            run_dir=run_dir,
            events=load_events(run_dir / "events.jsonl"),
            final_text=run.final_text,
            stop_reason=run.stop_reason,
        )
        return AttemptOutcome(run=run, artifacts=artifacts, thermal_wait_seconds=waited)

    def grade(outcome: AttemptOutcome) -> Grade:
        result = grade_run(outcome.artifacts, grade_context)
        (outcome.artifacts.run_dir / "grade.json").write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        return result

    return best_of_n(
        run_attempt,
        grade,
        attempts,
        should_continue=should_continue,
        on_attempt=on_attempt,
    )


def attempt_status(attempt: Attempt[AttemptOutcome]) -> str:
    if attempt.error or attempt.outcome is None or attempt.outcome.run.error:
        return "error"
    if attempt.grade is None or attempt.grade.error:
        return "error"
    return "passed" if attempt.grade.passed else "failed"


def attempt_record(attempt: Attempt[AttemptOutcome], night_dir: Path) -> dict[str, Any]:
    record: dict[str, Any] = {"attempt": attempt.index, "status": attempt_status(attempt)}
    if attempt.grade is not None:
        record.update(
            score=attempt.grade.score,
            summary=attempt.grade.summary,
            grade_error=attempt.grade.error,
            details=attempt.grade.details,
        )
    if attempt.outcome is not None:
        run = attempt.outcome.run
        record.update(
            temperature=run.temperature,
            stop_reason=run.stop_reason,
            wall_seconds=run.wall_seconds,
            tool_calls=run.tool_calls,
            tool_counts=run.tool_counts,
            tool_errors=run.tool_errors,
            runtime_errors=run.runtime_errors,
            llm_requests=run.llm_requests,
            max_prompt_tokens=run.max_prompt_tokens,
            completion_tokens=run.completion_tokens,
            tokens_per_sec=run.tokens_per_sec,
            thermal_wait_seconds=attempt.outcome.thermal_wait_seconds,
            dir=str(attempt.outcome.artifacts.run_dir.relative_to(night_dir))
            if attempt.outcome.artifacts.run_dir.is_relative_to(night_dir)
            else str(attempt.outcome.artifacts.run_dir),
        )
        if run.error:
            record["error"] = run.error
    if attempt.error:
        record["error"] = attempt.error
    return record


def row_from_best_of_n(row: ResultRow, result: BestOfN[AttemptOutcome], night_dir: Path) -> ResultRow:
    row.attempts = [attempt_record(a, night_dir) for a in result.attempts]
    statuses = [record["status"] for record in row.attempts]
    graded = [a for a in result.attempts if attempt_status(a) in ("passed", "failed")]
    if "passed" in statuses:
        row.status = "passed"
    elif graded:
        row.status = "failed"
    else:
        row.status = "error"
    chosen = next((a for a in result.attempts if attempt_status(a) == "passed"), None)
    if chosen is None and graded:
        chosen = max(graded, key=lambda a: (a.score, -a.index))
    chosen = chosen or (result.attempts[-1] if result.attempts else None)
    if chosen is not None:
        record = row.attempts[result.attempts.index(chosen)]
        row.chosen_attempt = chosen.index
        row.score = float(record.get("score", 0.0) or 0.0)
        row.summary = str(record.get("summary", ""))
        row.error = str(record.get("error") or record.get("grade_error") or "")
        row.tokens_per_sec = record.get("tokens_per_sec")
    row.wall_seconds = round(sum(float(r.get("wall_seconds", 0) or 0) for r in row.attempts), 1)
    row.thermal_wait_seconds = round(
        sum(float(r.get("thermal_wait_seconds", 0) or 0) for r in row.attempts), 1
    )
    return row


# ── The night ─────────────────────────────────────────────────────────


def run_nightly(
    options: NightlyOptions,
    *,
    executor: Executor | None = None,
    grade_context: GradeContext | None = None,
    read_power: Callable[[], power.PowerSource] = power.read_power_source,
    read_thermal: Callable[[], power.ThermalState] = power.read_thermal_state,
    sleep: Callable[[float], None] = time.sleep,
    snapshot: Callable[[list[str]], dict[str, Any]] = ollama_snapshot,
    post_notification: Callable[[str, str], bool] = notify,
    echo: bool = True,
) -> NightlyOutcome:
    started_wall = time.monotonic()
    day = datetime.now().strftime("%Y-%m-%d")
    tasks = load_tasks(options.tasks_dir, only=options.tasks, fixtures_dir=options.fixtures_dir)
    night_dir = (options.out_dir or new_night_dir(options.runs_root, day)).resolve()
    night_dir.mkdir(parents=True, exist_ok=True)
    log = NightLog(night_dir / "nightly.log", echo=echo)
    caffeinate = power.start_caffeinate() if options.caffeinate else None
    rows: list[ResultRow] = []
    aborted = ""
    meta: dict[str, Any] = {
        "night": night_dir.name,
        "models": options.models,
        "tasks": [task.id for task in tasks],
        "attempts": options.attempts,
        "budget_hours": options.budget_hours,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "sandbox": options.sandbox and options.isolate,
    }
    try:
        log(
            f"nightly {night_dir.name}: {len(tasks)} task(s) × {len(options.models)} model(s), "
            f"attempts={options.attempts}, budget={options.budget_hours:g} h"
            + ("" if caffeinate else " (no caffeinate)")
        )
        source = read_power()
        meta["power"] = {"on_ac": source.on_ac, "percent": source.percent}
        if source.on_ac is False:
            if options.require_ac:
                aborted = f"on battery ({source.percent}%); plug in or pass --allow-battery"
            else:
                log(f"warning: on battery ({source.percent}%)")
        environment = {
            "git": git_state(),
            "host": host_info(),
            "ollama": snapshot(options.models),
        }
        meta["environment"] = environment
        (night_dir / ENVIRONMENT_FILE).write_text(json.dumps(environment, indent=2), encoding="utf-8")
        previous_dir = find_previous_night(options.runs_root, night_dir)
        previous_env = _read_json(previous_dir / ENVIRONMENT_FILE) if previous_dir else {}
        changes = pin_changes(previous_env, environment) if previous_env else []
        for change in changes:
            log(f"changed since {previous_dir.name}: {change}")
        if changes and options.require_pinned and not aborted:
            aborted = "pinned versions changed: " + "; ".join(changes)
        real_models = [m for m in options.models if not is_fake_model(m)]
        _ensure_param_files(real_models)
        missing = set(environment["ollama"].get("missing", []))
        unreachable = environment["ollama"].get("error")
        if real_models and missing >= set(real_models) and unreachable and not aborted:
            aborted = f"Ollama unreachable ({unreachable})"
        if options.isolate:
            profile = sandbox_profile(night_dir) if options.sandbox and _has_sandbox_exec() else None
            if options.sandbox and profile is None:
                log("warning: sandbox-exec not available; running unsandboxed")
            executor = executor or SubprocessExecutor(
                night_dir,
                tasks_dir=options.tasks_dir,
                fixtures_dir=options.fixtures_dir,
                sandbox_profile=profile,
            )
            prefix = ["sandbox-exec", "-f", str(profile)] if profile else []
        else:
            executor = executor or InProcessExecutor()
            prefix = []
        grade_context = grade_context or GradeContext(command_prefix=prefix)
        deadline = started_wall + options.budget_hours * 3600

        def between_tasks(_: int) -> float:
            source = read_power()
            if source.on_ac is False and options.require_ac:
                raise StopNight(f"switched to battery ({source.percent}%)")
            return power.wait_until_cool(
                max_wait_seconds=options.thermal_max_wait_minutes * 60,
                poll_seconds=options.thermal_poll_seconds,
                read=read_thermal,
                sleep=sleep,
                log=log,
            )

        for task in tasks:
            for model in options.models:
                row = ResultRow(night=night_dir.name, task=task.id, model=model, mode=task.mode, family=task.family)
                remaining = deadline - time.monotonic()
                if aborted:
                    row.status, row.summary = "skipped", f"stopped: {aborted}"
                elif model in missing:
                    row.status, row.summary = "skipped", "model not installed"
                elif remaining < MIN_TASK_SECONDS:
                    row.status, row.summary = "skipped", "night budget exhausted"
                else:
                    log(f"start {task.id} × {model}")
                    result = run_task_best_of_n(
                        task,
                        model,
                        out_dir=night_dir,
                        attempts=options.attempts,
                        temperature=options.temperature,
                        executor=executor,
                        grade_context=grade_context,
                        max_minutes=options.max_minutes,
                        deadline=deadline,
                        fixtures_dir=options.fixtures_dir,
                        should_continue=lambda: deadline - time.monotonic() >= MIN_TASK_SECONDS,
                        before_attempt=between_tasks,
                        on_attempt=lambda attempt, t=task, m=model: _log_attempt(log, t, m, attempt),
                    )
                    if result.stopped:
                        aborted = result.stopped
                        log(f"stopping: {aborted}")
                    if result.attempts:
                        row_from_best_of_n(row, result, night_dir)
                    else:
                        row.status, row.summary = "skipped", f"stopped: {aborted}"
                rows.append(row)
                write_results(night_dir / RESULTS_FILE, rows)
    except Exception as exc:  # the report and notification must still go out
        aborted = f"runner crashed: {type(exc).__name__}: {exc}"
        log(aborted + "\n" + traceback.format_exc())
    finally:
        if caffeinate is not None:
            caffeinate.terminate()

    meta["wall_seconds"] = round(time.monotonic() - started_wall, 1)
    meta["aborted"] = aborted
    write_results(night_dir / RESULTS_FILE, rows)
    previous_dir = find_previous_night(options.runs_root, night_dir)
    previous_rows = load_results(previous_dir / RESULTS_FILE) if previous_dir else []
    diff = diff_nights(
        previous_rows,
        rows,
        previous_name=previous_dir.name if previous_dir else None,
        previous_env=_read_json(previous_dir / ENVIRONMENT_FILE) if previous_dir else None,
        current_env=meta.get("environment"),
    )
    (night_dir / "diff.json").write_text(json.dumps(diff.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    (night_dir / "summary.md").write_text(render_markdown(rows, diff, meta), encoding="utf-8")
    (night_dir / "summary.html").write_text(render_html(rows, diff, meta), encoding="utf-8")
    outcome = NightlyOutcome(
        night_dir=night_dir,
        rows=rows,
        regressions=len(diff.regressions),
        errors=sum(1 for row in rows if row.status == "error"),
        aborted=aborted,
    )
    _maybe_notify(options.notify, outcome, diff, post_notification, log)
    log(f"done: {night_dir / 'summary.html'} (exit {outcome.exit_code})")
    return outcome


def _log_attempt(log: Callable[[str], None], task: TaskSpec, model: str, attempt: Attempt[AttemptOutcome]) -> None:
    if attempt.outcome is None:
        log(f"done {task.id} × {model} #{attempt.index}: {attempt.error}")
        return
    run = attempt.outcome.run
    grade = attempt.grade
    verdict = attempt_status(attempt)
    detail = grade.summary if grade else ""
    if grade and grade.error:
        detail += f" [grader: {grade.error}]"
    if run.error:
        detail += f" [harness: {run.error}]"
    log(
        f"done {task.id} × {model} #{attempt.index}: {verdict} "
        f"{(grade.score if grade else 0):.2f} ({detail}); {run.stop_reason}, "
        f"{run.wall_seconds / 60:.1f} min, {run.tool_calls} tools, "
        f"{run.tokens_per_sec if run.tokens_per_sec is not None else '–'} tok/s"
    )


def _maybe_notify(
    mode: str,
    outcome: NightlyOutcome,
    diff: Any,
    post: Callable[[str, str], bool],
    log: Callable[[str], None],
) -> None:
    problems = []
    if diff.regressions:
        names = ", ".join(f"{e['task']} × {e['model']}" for e in diff.regressions[:3])
        problems.append(f"{len(diff.regressions)} regression(s): {names}")
    if outcome.errors:
        problems.append(f"{outcome.errors} not graded (harness/grader errors)")
    if outcome.aborted:
        problems.append(f"stopped: {outcome.aborted}")
    if mode == "never" or (mode == "problems" and not problems):
        return
    passed = sum(1 for row in outcome.rows if row.status == "passed")
    message = "; ".join(problems) if problems else f"{passed}/{len(outcome.rows)} passed"
    if post(NOTIFY_TITLE, message):
        log(f"notified: {message}")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _has_sandbox_exec() -> bool:
    return sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").exists()


def resolve_models(models: list[str]) -> list[str]:
    """Profile keys from config/models.toml (``general``, ``code``) become
    the runtime model names they point at; anything else is kept as is."""
    try:
        from codeagents.core.config import load_app_config

        profiles = load_app_config().models
    except Exception:
        return list(models)
    return [profiles[m].name if m in profiles else m for m in models]


def _ensure_param_files(models: list[str]) -> None:
    """Create per-model params files up front: the sandboxed child cannot
    write to ``registry/model_params/``."""
    try:
        from codeagents.core.budget.params import ensure_params_file
    except ImportError:
        return
    for model in models:
        try:
            ensure_params_file(model)
        except OSError:
            pass


# ── Command line ──────────────────────────────────────────────────────


def _split(values: list[str] | None) -> list[str]:
    out = []
    for value in values or []:
        out.extend(part.strip() for part in value.split(",") if part.strip())
    return out


def add_nightly_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models", nargs="+", help="Models to run (comma or space separated).")
    parser.add_argument("--tasks", nargs="+", help="Task ids or families (default: all).")
    parser.add_argument("--attempts", type=int, help="Best-of-n attempts per task (default 1).")
    parser.add_argument("--temperature", type=float, help="Sampling temperature when attempts > 1.")
    parser.add_argument("--budget-hours", type=float, help="Total wall-clock budget for the night.")
    parser.add_argument("--max-minutes", type=float, help="Cap every task's own time limit.")
    parser.add_argument("--out", type=Path, help="Output directory (default bench_runs/<date>-nightly).")
    parser.add_argument("--runs-root", type=Path, help="Where earlier nights live (default bench_runs/).")
    parser.add_argument("--tasks-dir", type=Path, help="Task definitions (default bench/tasks).")
    parser.add_argument("--allow-battery", action="store_true", help="Run even on battery power.")
    parser.add_argument("--no-sandbox", action="store_true", help="Do not wrap attempts in sandbox-exec.")
    parser.add_argument("--in-process", action="store_true", help="Run attempts in this process (no sandbox).")
    parser.add_argument("--no-caffeinate", action="store_true", help="Let the Mac sleep.")
    parser.add_argument("--thermal-max-wait", type=float, help="Max minutes to wait for the CPU to cool.")
    parser.add_argument("--notify", choices=("problems", "always", "never"), help="When to notify.")
    parser.add_argument(
        "--require-pinned",
        action="store_true",
        help="Stop if Ollama or a model digest changed since the previous night.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Use the scripted fake model (no Ollama).")
    parser.add_argument("--list", action="store_true", help="List the tasks and exit.")


def options_from_args(args: argparse.Namespace, defaults: dict[str, Any] | None = None) -> NightlyOptions:
    defaults = load_defaults() if defaults is None else defaults
    models = resolve_models(_split(args.models) or list(defaults.get("models", [])))
    if args.dry_run:
        models = ["fake"]
    if not models:
        raise SystemExit("no models: pass --models or set models in bench/nightly.toml")

    def pick(value: Any, key: str, fallback: Any) -> Any:
        return value if value is not None else defaults.get(key, fallback)

    return NightlyOptions(
        models=models,
        tasks=_split(args.tasks) or list(defaults.get("tasks", [])),
        attempts=max(1, int(pick(args.attempts, "attempts", 1))),
        temperature=float(pick(args.temperature, "temperature", DEFAULT_TEMPERATURE)),
        budget_hours=float(pick(args.budget_hours, "budget_hours", 8.0)),
        max_minutes=args.max_minutes,
        out_dir=args.out,
        runs_root=args.runs_root or RUNS_ROOT,
        tasks_dir=args.tasks_dir or TASKS_DIR,
        sandbox=not args.no_sandbox and not args.in_process,
        isolate=not args.in_process,
        caffeinate=not args.no_caffeinate,
        require_ac=bool(defaults.get("require_ac", True)) and not args.allow_battery,
        thermal_max_wait_minutes=float(pick(args.thermal_max_wait, "thermal_max_wait_minutes", 30)),
        notify=str(pick(args.notify, "notify", "problems")),
        require_pinned=args.require_pinned,
    )


def run_from_args(args: argparse.Namespace) -> int:
    if args.list:
        for task in load_tasks(args.tasks_dir or TASKS_DIR):
            print(f"{task.id:24} {task.mode:8} {task.grader_kind:9} {task.max_minutes:>4g} min  {task.title}")
        return 0
    options = options_from_args(args)
    if not options.isolate:
        agent_environment(os.environ)
    return run_nightly(options).exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="codeagents bench nightly",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_nightly_arguments(parser)
    return run_from_args(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
