#!/usr/bin/env python3
"""Browser-smoke every game run of an agent_bench output dir and refresh the summary.

    .venv/bin/python scripts/grade_bench.py bench_runs/2026-10-10

Runs ``scripts/grade_game.mjs`` (headless Chrome via DevTools) for each
``<task>/<model>/workspace/index.html`` and stores the result under
``checks.browser`` in ``result.json``; then rewrites ``summary.md``.
Must run outside ``sandbox-exec`` (Chrome brings its own sandbox).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from agent_bench import TASKS, RunResult, write_summary  # noqa: E402


def main() -> int:
    out_dir = Path(sys.argv[1]).resolve()
    results: list[RunResult] = []
    for result_path in sorted(out_dir.glob("*/*/result.json")):
        data = json.loads(result_path.read_text(encoding="utf-8"))
        run_dir = result_path.parent
        if TASKS.get(data["task"], {}).get("kind") == "game":
            index = data.get("checks", {}).get("index_html")
            if index:
                proc = subprocess.run(
                    ["node", str(REPO / "scripts/grade_game.mjs"), str(run_dir / "workspace" / index), str(run_dir)],
                    capture_output=True, text=True, timeout=180,
                )
                try:
                    data["checks"]["browser"] = json.loads(proc.stdout.strip().splitlines()[-1])
                except (ValueError, IndexError):
                    data["checks"]["browser"] = {"error": (proc.stderr or proc.stdout)[-500:]}
                result_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        results.append(RunResult(**data))
    write_summary(out_dir, results)
    print((out_dir / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
