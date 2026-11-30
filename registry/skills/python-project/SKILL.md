---
name: python-project
description: Create, run and test a Python project — venv, package layout, pytest, py_compile checks — without touching the system Python.
---
# Python project

## Environment
- Reuse what the project has (`.venv/`, `uv.lock`, `poetry.lock`, `pyproject.toml`);
  don't create a second environment.
- New project: `python3 -m venv .venv`, then always call `.venv/bin/python` and
  `.venv/bin/pip` explicitly — `source .venv/bin/activate` does not carry over to the
  next bash call.
- Install quietly: `.venv/bin/pip install -q pytest requests`; record dependencies in
  `pyproject.toml` (`[project] dependencies`) or `requirements.txt`. Prefer the stdlib
  (pathlib, json, argparse, dataclasses, sqlite3, urllib).

## Layout
- Put package code in `src/<pkg>/` with `__init__.py`, logic modules and
  `__main__.py` calling `raise SystemExit(main())` for a CLI.
- Set `pythonpath = ["src"]` in `[tool.pytest.ini_options]` for a src layout.
  Put tests in `tests/` and document running and testing in `README.md`.
- A one-off script can be a single `main.py` with
  `if __name__ == "__main__": raise SystemExit(main())`.
- Take input from argparse flags or files, never `input()` — nobody can type into it.

## Verify after every change
- Syntax: `.venv/bin/python -m py_compile src/<pkg>/*.py` — fast, catches typos.
- Tests: `.venv/bin/python -m pytest -q` (`-x` stops at the first failure,
  `tests/test_core.py::test_name` runs one test).
- Run it: `.venv/bin/python -m <pkg> --help`.
- Read tracebacks bottom-up: the last frame inside your code is usually the bug.

## Tests
- `tests/test_<module>.py`, plain `assert`, one behaviour per test; `tmp_path` for files,
  `pytest.raises` for errors, `monkeypatch` for env vars and fake network calls.
- No real network, sleeps or user input in tests.

## Pitfalls
- Don't name modules after stdlib ones (`random.py`, `json.py`, `test.py`).
- Long-running programs (servers, GUIs) time out in bash: test their functions instead.
