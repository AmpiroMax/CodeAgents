"""Child process for one nightly attempt: ``python -m codeagents.bench.child spec.json``.

The nightly runner starts it (under ``sandbox-exec``) so that the agent's
auto-approved tools can only write inside the night's directory, and so that
a hung attempt can be killed without taking the runner down. Writes
``events.jsonl`` and ``run.json`` into the spec's ``run_dir``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from codeagents.bench.executors import AttemptSpec, InProcessExecutor
from codeagents.bench.tasks import load_tasks


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m codeagents.bench.child <spec.json>", file=sys.stderr)
        return 2
    spec = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    tasks = load_tasks(
        Path(spec["tasks_dir"]), only=[spec["task"]], fixtures_dir=Path(spec["fixtures_dir"])
    )
    task = next(task for task in tasks if task.id == spec["task"])
    attempt = AttemptSpec(
        task=task,
        model=spec["model"],
        workspace=Path(spec["workspace"]),
        run_dir=Path(spec["run_dir"]),
        attempt=int(spec.get("attempt", 1)),
        temperature=spec.get("temperature"),
        max_minutes=float(spec["max_minutes"]),
        max_tool_calls=int(spec["max_tool_calls"]),
    )
    run = InProcessExecutor()(attempt)
    print(f"{run.task} × {run.model}: {run.stop_reason}, {run.tool_calls} tools, {run.wall_seconds} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
