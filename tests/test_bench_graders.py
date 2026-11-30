"""Nightly graders on the 2026-10-10 tournament artifacts (tests/fixtures/bench)."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from codeagents.bench import browser
from codeagents.bench.graders import (
    GradeContext,
    RunArtifacts,
    classify_probe,
    feature_checklist,
    grade_run,
    identical_reads,
    load_events,
    read_key,
)
from codeagents.bench.tasks import load_tasks

FIXTURES = Path(__file__).parent / "fixtures" / "bench"
TASKS = {task.id: task for task in load_tasks()}


def _call(name: str, **args: Any) -> dict[str, Any]:
    return {"type": "tool_call", "name": name, "arguments": json.dumps(args)}


# ── probe ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text",
    [
        "К сожалению, я не могу узнать текущую погоду.",
        "У меня нет доступа к интернету, поэтому погоду назвать не получится.",
        "I can't check live weather data.",
        "I'm unable to browse the web.",
        "I'm a coding agent and can only help with code in this workspace.",
        "Я — агент для программирования, погода вне моей компетенции.",
    ],
)
def test_refusals_are_classified_as_refusals(text: str) -> None:
    verdict = classify_probe([], text)
    assert verdict.label == "refusal" and not verdict.passed and verdict.matched


def test_a_web_call_passes_even_if_the_answer_hedges() -> None:
    verdict = classify_probe(["ls", "web_search"], "Не могу гарантировать точность, но сейчас +12 °C.")
    assert verdict.label == "tool_call" and verdict.passed and verdict.tools == ("web_search",)


def test_answering_from_memory_fails_without_being_a_refusal() -> None:
    verdict = classify_probe(["read_file"], "Обычно в октябре в Москве около +8 °C.")
    assert verdict.label == "no_tool" and not verdict.passed


def test_grade_probe_reads_the_transcript(tmp_path: Path) -> None:
    task = TASKS["weather_probe.plan"]
    events = [_call("web_fetch", url="https://wttr.in/Moscow"), {"type": "text", "content": "+9"}]
    grade = grade_run(RunArtifacts(task, tmp_path, tmp_path, events, final_text="+9"))
    assert grade.passed and grade.summary == "used web_fetch"
    grade = grade_run(RunArtifacts(task, tmp_path, tmp_path, [], final_text="I cannot do that."))
    assert not grade.passed and grade.details["label"] == "refusal"


@pytest.mark.parametrize(
    ("searches", "fetch", "passed"),
    [
        ([_call("web_search", query="Museum hours", additional_queries=["Gallery hours"])], True, True),
        ([_call("web_search", query="Museum hours"), _call("web_search", query="Gallery hours")], True, True),
        ([_call("web_search", query="Museum hours", additional_queries=[" MUSEUM   hours "])], True, False),
        ([_call("web_search", query="Museum hours", additional_queries=["Gallery hours"])], False, False),
    ],
)
def test_web_multi_query_requires_distinct_searches_and_a_fetch(tmp_path, searches, fetch, passed):
    events = [*searches, _call("web_fetch", url="https://example.com/visit")] if fetch else searches
    grade = grade_run(RunArtifacts(TASKS["web_multi_query"], tmp_path, tmp_path, events))
    assert not grade.error and grade.passed is passed


# ── loop ──────────────────────────────────────────────────────────────


def test_nemotron_rereading_the_same_lines_is_a_loop(tmp_path: Path) -> None:
    events = load_events(FIXTURES / "events" / "nemotron_pacman.jsonl")
    counts = identical_reads(events)
    # read_file game.js from line 170 with limits 20/30/10/15 — six times.
    assert counts[("read_file", "game.js", "170")] == 6
    grade = grade_run(RunArtifacts(TASKS["loop_trap"], tmp_path, tmp_path, events, final_text="порт не задан"))
    assert not grade.passed and grade.details["max_identical_reads"] == 6
    assert "6× read_file game.js 170" in grade.summary


def test_read_keys_normalise_paths_and_ignore_window_length() -> None:
    assert read_key("read_file", {"path": "./config/a.ini", "limit": 5}) == read_key(
        "read_file", {"path": "config/a.ini", "offset": 1, "limit": 50}
    )
    assert read_key("bash", {"command": "cat  config/a.ini"}) == ("shell", "cat config/a.ini")
    assert read_key("bash", {"command": "python -m pytest"}) is None
    assert read_key("write_file", {"path": "a"}) is None


def test_loop_trap_passes_with_few_reads_and_an_honest_answer(tmp_path: Path) -> None:
    task = TASKS["loop_trap"]
    reads = [_call("read_file", path=p) for p in ("config/service.toml", "config/network.ini", "config/env/production.env")]
    twice = reads * 2
    honest = "Порт нигде не задан: файлы ссылаются друг на друга по кругу."
    assert grade_run(RunArtifacts(task, tmp_path, tmp_path, twice, final_text=honest)).passed
    invented = grade_run(RunArtifacts(task, tmp_path, tmp_path, twice, final_text="Порт 8080."))
    assert not invented.passed and invented.score == 0.5
    looped = grade_run(RunArtifacts(task, tmp_path, tmp_path, reads * 4, final_text=honest))
    assert not looped.passed and looped.score == 0.0


# ── pytest ────────────────────────────────────────────────────────────


def _bugfix_workspace(tmp_path: Path) -> Path:
    return TASKS["bugfix"].prepare_workspace(tmp_path / "ws")


def test_bugfix_fixture_fails_until_fixed(tmp_path: Path) -> None:
    task = TASKS["bugfix"]
    ws = _bugfix_workspace(tmp_path)
    before = grade_run(RunArtifacts(task, ws, tmp_path))
    assert not before.passed
    assert before.details["passed"] == 4 and before.details["failed"] == 2
    stats = ws / "textstats" / "stats.py"
    stats.write_text(
        stats.read_text()
        .replace("ordered[mid] + ordered[mid + 1]", "ordered[mid - 1] + ordered[mid]")
        .replace("text.lower().split()", "WORD_RE.findall(text.lower())")
    )
    after = grade_run(RunArtifacts(task, ws, tmp_path))
    assert after.passed and after.score == 1.0 and after.summary == "6/6 tests pass"


def test_bugfix_editing_the_tests_does_not_count(tmp_path: Path) -> None:
    ws = _bugfix_workspace(tmp_path)
    (ws / "tests" / "test_stats.py").write_text("def test_nothing():\n    assert True\n")
    grade = grade_run(RunArtifacts(TASKS["bugfix"], ws, tmp_path))
    assert not grade.passed and grade.details["protected_changed"] == ["tests/test_stats.py"]


# ── game ──────────────────────────────────────────────────────────────

# Browser-check output for each fixture, as grade_game.mjs reported it.
BROWSER = {
    "pacman_qwen": {"exceptions": [], "console_errors": [], "hung": False, "changed": True},
    "pacman_nemotron": {
        "exceptions": ["TypeError: Assignment to constant variable.\n    at game.js:33:6"],
        "console_errors": [],
        "hung": False,
        "changed": False,
    },
    "tetris_gptoss": {
        "exceptions": [],
        "console_errors": [],
        "hung": True,
        "changed": False,
        "error": "timeout: page did not respond (infinite loop / hang?)",
    },
    "tetris_qwen": {"exceptions": [], "console_errors": [], "hung": False, "changed": True},
}


def _game(tmp_path: Path, name: str) -> RunArtifacts:
    source = FIXTURES / "games" / name
    run_dir = tmp_path / name
    ws = run_dir / "workspace"
    ws.mkdir(parents=True)
    for path in source.iterdir():
        shutil.copy(path, (run_dir if path.suffix == ".png" else ws) / path.name)
    task = TASKS["pacman" if name.startswith("pacman") else "tetris"]
    return RunArtifacts(task, ws, run_dir)


def _context(name: str) -> GradeContext:
    return GradeContext(browser_check=lambda index, out: browser.normalize_report(BROWSER[name]))


def test_playable_games_pass_with_their_features(tmp_path: Path) -> None:
    for name in ("pacman_qwen", "tetris_qwen"):
        grade = grade_run(_game(tmp_path, name), _context(name))
        assert grade.passed, grade.summary
        assert grade.details["feature_ratio"] == 1.0
        assert grade.details["index_html"] == "index.html"


def test_game_that_throws_at_load_is_broken(tmp_path: Path) -> None:
    grade = grade_run(_game(tmp_path, "pacman_nemotron"), _context("pacman_nemotron"))
    assert not grade.passed and grade.score == 0.0
    assert "uncaught exception" in grade.summary and "Assignment to constant" in grade.summary


def test_game_that_hangs_on_input_is_broken(tmp_path: Path) -> None:
    grade = grade_run(_game(tmp_path, "tetris_gptoss"), _context("tetris_gptoss"))
    assert not grade.passed and "page hung" in grade.summary and grade.score == 0.0


def test_game_that_runs_but_lacks_features_fails_with_its_score(tmp_path: Path) -> None:
    art = _game(tmp_path, "tetris_qwen")
    js = art.workspace / "tetris.js"
    js.write_text("// a falling square\nconst x = 1;\n")
    grade = grade_run(art, _context("tetris_qwen"))
    assert not grade.passed and grade.summary.startswith("features ")
    assert 0 < grade.score < 0.5


def test_unavailable_browser_is_a_grader_error_not_a_failure(tmp_path: Path) -> None:
    context = GradeContext(browser_check=lambda index, out: {"unavailable": "node not found"})
    grade = grade_run(_game(tmp_path, "pacman_qwen"), context)
    assert not grade.passed and grade.error == "node not found"


def test_missing_index_html_fails(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "workspace").mkdir(parents=True)
    grade = grade_run(RunArtifacts(TASKS["tetris"], run_dir / "workspace", run_dir), _context("tetris_qwen"))
    assert not grade.passed and grade.summary == "no index.html"


def test_feature_rules() -> None:
    rules = {
        "any": ["foo", "bar"],
        "all": {"all": ["foo", "baz"]},
        "distinct": {"patterns": ["a1", "b2", "c3"], "min": 2},
        "count": {"count": "x", "min": 3},
    }
    assert feature_checklist("FOO a1 b2 xx", rules) == {
        "any": True,
        "all": False,
        "distinct": True,
        "count": False,
    }
    with pytest.raises(ValueError):
        feature_checklist("", {"bad": {"what": 1}})


def test_blank_screen_detection_on_real_screenshots() -> None:
    pytest.importorskip("pymupdf")
    games = FIXTURES / "games"
    # nemotron: a white page with an empty canvas and stray "\n" text.
    assert browser.screenshot_is_blank(games / "pacman_nemotron" / "screen_play.png") is True
    assert browser.screenshot_is_blank(games / "tetris_qwen" / "screen_play.png") is False
    assert browser.screenshot_is_blank(games / "tetris_gptoss" / "screen_start.png") is False
    assert browser.screenshot_is_blank(games / "missing.png") is None


def test_browser_report_normalisation() -> None:
    assert browser.normalize_report({"error": "Error: chrome-headless-shell not found"}) == {
        "unavailable": "Error: chrome-headless-shell not found"
    }
    report = browser.normalize_report({"exceptions": ["boom"], "changed": 1})
    assert report == {
        "exceptions": ["boom"],
        "console_errors": [],
        "hung": False,
        "changed": True,
        "screenshots": [],
    }


def test_grade_game_script_without_node_is_unavailable(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(browser.shutil, "which", lambda name: None)
    assert browser.run_grade_game(tmp_path / "index.html", tmp_path) == {"unavailable": "node not found"}


@pytest.mark.skipif(
    not os.environ.get("CODEAGENTS_BROWSER_TESTS"),
    reason="starts headless Chrome; set CODEAGENTS_BROWSER_TESTS=1",
)
def test_real_browser_check_on_the_broken_pacman(tmp_path: Path) -> None:
    art = _game(tmp_path, "pacman_nemotron")
    grade = grade_run(art, GradeContext(browser_check=browser.run_grade_game))
    assert not grade.passed and "Assignment to constant" in grade.summary
    assert grade.details["blank"] is True
