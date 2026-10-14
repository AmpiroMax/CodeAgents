"""The game grader runs the models' own browser_check (tools.browser)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from codeagents.bench import browser
from codeagents.bench.graders import GradeContext, RunArtifacts, grade_run, missing_scripts
from codeagents.bench.tasks import load_tasks

FIXTURES = Path(__file__).parent / "fixtures" / "bench"
TASKS = {task.id: task for task in load_tasks(only=["pacman", "tetris"])}


def _game(tmp_path: Path, name: str) -> RunArtifacts:
    source = FIXTURES / "games" / name
    run_dir = tmp_path / name
    ws = run_dir / "workspace"
    ws.mkdir(parents=True)
    for path in source.iterdir():
        shutil.copy(path, (run_dir if path.suffix == ".png" else ws) / path.name)
    return RunArtifacts(TASKS["pacman" if name.startswith("pacman") else "tetris"], ws, run_dir)


def test_from_browser_check_maps_the_tool_result() -> None:
    raw = {
        "exceptions": [{"text": "TypeError: x is undefined", "url": "file:///w/game.js", "line": 3, "phase": "input"}],
        "console_errors": [],
        "hung": False,
        "changed_after_keys": False,
        "animates": False,
        "problems": ["uncaught JS error after the keys: TypeError: x is undefined (game.js:3)"],
        "warnings": ["no keyboard listener is registered, so keys do nothing"],
        "screenshots": ["/run/screen-start.png", "/run/screen-after.png"],
    }
    report = browser.from_browser_check(raw, formatter=lambda entry, root: f"{entry['text']} (game.js:3)")
    assert report["exceptions"] == ["TypeError: x is undefined (game.js:3)"]
    assert report["changed"] is False and report["no_key_listener"] is True and report["blank"] is False
    assert report["screenshots"] == ["screen-start.png", "screen-after.png"]
    blank = browser.from_browser_check({"problems": ["the canvas is blank (one solid colour): nothing is drawn"]})
    assert blank["blank"] is True


def test_the_grader_uses_the_tool_not_the_script(monkeypatch, tmp_path: Path) -> None:
    """Until 2026-10-14 browser_check(workspace, args) was picked by name and
    called as (index, out_dir), so every grade silently used grade_game.mjs."""
    calls: list[dict] = []

    class Tool:
        @staticmethod
        def check_page(target, **kwargs):
            calls.append({"target": target, **kwargs})
            return {"changed_after_keys": True, "problems": [], "warnings": []}

    monkeypatch.setattr(browser, "_browser_tool", lambda: Tool)
    monkeypatch.setattr(browser, "run_grade_game", lambda *a, **k: pytest.fail("script used"))
    report = browser.check_page(tmp_path / "index.html", tmp_path / "out")
    assert report["engine"] == "browser_check" and report["changed"] is True
    assert calls[0]["screenshot_dir"] == tmp_path / "out" and calls[0]["screenshot_prefix"] == "screen"


def test_the_script_is_the_fallback(monkeypatch, tmp_path: Path) -> None:
    class Broken:
        @staticmethod
        def check_page(target, **kwargs):
            raise RuntimeError("no Chrome")

    monkeypatch.setattr(browser, "_browser_tool", lambda: Broken)
    monkeypatch.setattr(browser, "run_grade_game", lambda index, out: {"from": "script"})
    assert browser.check_page(tmp_path / "index.html", tmp_path / "out") == {"from": "script"}


def test_missing_scripts_explain_a_half_written_game(tmp_path: Path) -> None:
    art = _game(tmp_path, "tetris_qwen")
    (art.workspace / "index.html").write_text(
        '<canvas id="game"></canvas><script src="logic.js"></script>'
        '<script src="https://cdn.example/y.js"></script><script src="tetris.js?v=2"></script>'
    )
    assert missing_scripts(art.workspace / "index.html") == ["logic.js"]
    report = {
        "exceptions": [],
        "console_errors": ["Failed to load resource: net::ERR_FILE_NOT_FOUND"],
        "hung": False,
        "changed": False,
        "blank": False,
        "no_key_listener": True,
    }
    grade = grade_run(art, GradeContext(browser_check=lambda index, out: report))
    assert grade.details["missing_scripts"] == ["logic.js"]
    assert grade.summary.startswith("index.html loads missing logic.js; no reaction to keys (no keydown listener)")
    assert "console error" not in grade.summary  # the 404 is the missing script


def test_game_over_at_load_is_broken(tmp_path: Path) -> None:
    report = {"exceptions": [], "console_errors": [], "hung": False, "changed": True, "blank": False,
              "game_over_at_load": True}
    grade = grade_run(_game(tmp_path, "tetris_qwen"), GradeContext(browser_check=lambda index, out: report))
    assert not grade.passed and "Game Over right after load" in grade.summary
