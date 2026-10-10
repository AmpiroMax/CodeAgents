#!/usr/bin/env python3
"""Nightly agent regression suite; same as ``codeagents bench nightly``.

    .venv/bin/python scripts/nightly.py                       # models from bench/nightly.toml
    .venv/bin/python scripts/nightly.py --models gpt-oss:20b --tasks bugfix,weather_probe
    .venv/bin/python scripts/nightly.py --dry-run --budget-hours 0.2   # fake model, no Ollama

Results: ``bench_runs/<date>-nightly/summary.html`` (see codeagents.bench.nightly).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Run this checkout's code, not whichever codeagents the venv has installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from codeagents.bench.nightly import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
