"""Nightly regression tasks, one TOML file each under ``bench/tasks/``.

A task has a prompt, the agent mode it runs in, a wall-clock and a tool-call
budget, an optional fixture (a directory under ``bench/fixtures/`` copied into
the fresh workspace) and a ``[grader]`` table whose ``kind`` picks the grader
in :mod:`codeagents.bench.graders`. ``modes = [...]`` expands one file into a
task per mode (``weather_probe.agent``, ``weather_probe.ask``, ...).

``[[fake.turns]]`` are scripted model turns for ``--models fake`` dry runs:
``{tool, arguments}`` makes a tool call, ``{text}`` ends the run.
"""

from __future__ import annotations

import shutil
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from codeagents.core.config import PROJECT_ROOT
from codeagents.core.modes import PUBLIC_MODES, normalize_mode

BENCH_DIR = PROJECT_ROOT / "bench"
TASKS_DIR = BENCH_DIR / "tasks"
FIXTURES_DIR = BENCH_DIR / "fixtures"

MODES = PUBLIC_MODES
GRADER_KINDS = ("game", "citations", "probe", "loop", "pytest")
_FIXTURE_IGNORE = shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc", ".DS_Store")


class TaskError(ValueError):
    """A task file is malformed or a requested task does not exist."""


@dataclass(frozen=True)
class TaskSpec:
    id: str
    prompt: str
    mode: str = "agent"
    title: str = ""
    order: int = 100
    max_minutes: float = 30.0
    max_tool_calls: int = 100
    fixture: str | None = None
    grader: dict[str, Any] = field(default_factory=dict)
    fake_turns: tuple[dict[str, Any], ...] = ()
    # The file id before mode expansion (``weather_probe`` for ``weather_probe.ask``).
    family: str = ""
    source: Path | None = None
    # A failed attempt gets one more at the end of the night if the budget
    # still holds a full ``max_minutes`` (the game tasks: one sample flips).
    retry: bool = False

    @property
    def grader_kind(self) -> str:
        return str(self.grader.get("kind", ""))

    def fixture_dir(self, fixtures_dir: Path = FIXTURES_DIR) -> Path | None:
        return fixtures_dir / self.fixture if self.fixture else None

    def prepare_workspace(self, workspace: Path, *, fixtures_dir: Path = FIXTURES_DIR) -> Path:
        """Create an empty workspace, or a copy of the task's fixture."""
        source = self.fixture_dir(fixtures_dir)
        if workspace.exists():
            shutil.rmtree(workspace)
        if source is None:
            workspace.mkdir(parents=True)
        else:
            shutil.copytree(source, workspace, ignore=_FIXTURE_IGNORE)
        return workspace


def load_task_file(path: Path, *, fixtures_dir: Path = FIXTURES_DIR) -> list[TaskSpec]:
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise TaskError(f"{path.name}: {exc}") from exc
    family = str(raw.get("id") or path.stem)
    prompt = str(raw.get("prompt", "")).strip()
    if not prompt:
        raise TaskError(f"{path.name}: prompt is empty")
    grader = dict(raw.get("grader") or {})
    if grader.get("kind") not in GRADER_KINDS:
        raise TaskError(
            f"{path.name}: grader.kind must be one of {', '.join(GRADER_KINDS)}, "
            f"got {grader.get('kind')!r}"
        )
    fixture = raw.get("fixture")
    if fixture and not (fixtures_dir / str(fixture)).is_dir():
        raise TaskError(f"{path.name}: fixture {fixture!r} not found in {fixtures_dir}")
    fake = raw.get("fake") or {}
    turns = tuple(dict(turn) for turn in fake.get("turns", []))
    modes = raw.get("modes")
    if modes is None:
        modes = [raw.get("mode", "agent")]
    if not isinstance(modes, list) or not modes:
        raise TaskError(f"{path.name}: modes must be a non-empty list")
    try:
        canonical = [normalize_mode(mode) for mode in modes]
    except ValueError as exc:
        raise TaskError(f"{path.name}: unknown mode ({exc})") from exc
    expand = "modes" in raw
    return [
        TaskSpec(
            id=f"{family}.{mode}" if expand else family,
            prompt=prompt,
            mode=public_mode,
            title=str(raw.get("title", "")),
            order=int(raw.get("order", 100)),
            max_minutes=float(raw.get("max_minutes", 30)),
            max_tool_calls=int(raw.get("max_tool_calls", 100)),
            fixture=str(fixture) if fixture else None,
            grader=grader,
            fake_turns=turns,
            family=family,
            source=path,
            retry=bool(raw.get("retry", False)),
        )
        for mode, public_mode in zip(modes, canonical, strict=True)
    ]


def load_tasks(
    tasks_dir: Path = TASKS_DIR,
    *,
    only: Iterable[str] | None = None,
    fixtures_dir: Path = FIXTURES_DIR,
) -> list[TaskSpec]:
    """All tasks sorted by ``order``; ``only`` selects ids or whole families."""
    tasks: list[TaskSpec] = []
    for path in sorted(tasks_dir.glob("*.toml")):
        tasks.extend(load_task_file(path, fixtures_dir=fixtures_dir))
    ids = [task.id for task in tasks]
    if len(set(ids)) != len(ids):
        dupes = sorted({task_id for task_id in ids if ids.count(task_id) > 1})
        raise TaskError(f"duplicate task ids: {', '.join(dupes)}")
    wanted = [name for name in (only or []) if name]
    if wanted:
        selected = [task for task in tasks if task.id in wanted or task.family in wanted]
        known = {task.id for task in tasks} | {task.family for task in tasks}
        unknown = [name for name in wanted if name not in known]
        if unknown:
            raise TaskError(
                f"unknown task(s): {', '.join(unknown)}; available: {', '.join(sorted(known))}"
            )
        tasks = selected
    return sorted(tasks, key=lambda task: (task.order, task.id))
