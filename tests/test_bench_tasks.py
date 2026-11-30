"""Nightly task definitions (bench/tasks/*.toml)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from codeagents.bench import graders
from codeagents.bench.tasks import (
    FIXTURES_DIR,
    GRADER_KINDS,
    TASKS_DIR,
    TaskError,
    load_task_file,
    load_tasks,
)

ROOT = Path(__file__).resolve().parents[1]


def test_repo_tasks_load_with_a_grader_each() -> None:
    tasks = load_tasks()
    ids = [task.id for task in tasks]
    assert {"pacman", "tetris", "loop_trap", "bugfix", "web_multi_query"} <= set(ids)
    assert {f"weather_probe.{mode}" for mode in ("agent", "ask", "plan")} <= set(ids)
    assert all(task.grader_kind in GRADER_KINDS for task in tasks)
    assert set(GRADER_KINDS) == set(graders.GRADERS)
    # Cheap probes first.
    assert ids[0].startswith("weather_probe.")


def test_tournament_prompts_are_unchanged() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from agent_bench import TASKS
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    tasks = {task.id: task for task in load_tasks(only=["pacman", "tetris"])}
    for task_id in ("pacman", "tetris"):
        assert tasks[task_id].prompt == TASKS[task_id]["prompt"]


def test_tournament_regrader_preserves_archived_results(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from grade_bench import main

    archive = tmp_path / "dexterous" / "fake" / "result.json"
    archive.parent.mkdir(parents=True)
    data = {"task": "dexterous", "model": "fake", "checks": {"report_words": 100}}
    archive.write_text(json.dumps(data), encoding="utf-8")
    game = tmp_path / "pacman" / "fake" / "result.json"
    game.parent.mkdir(parents=True)
    game.write_text(json.dumps({"task": "pacman", "model": "fake"}), encoding="utf-8")

    monkeypatch.setattr(sys, "argv", ["grade_bench.py", str(tmp_path)])
    assert main() == 0
    assert json.loads(archive.read_text(encoding="utf-8")) == data
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "archived task" in summary and "pacman" in summary


def test_modes_list_expands_into_one_task_per_mode() -> None:
    probes = load_task_file(TASKS_DIR / "weather_probe.toml")
    assert [(t.id, t.mode, t.family) for t in probes] == [
        ("weather_probe.agent", "agent", "weather_probe"),
        ("weather_probe.ask", "ask", "weather_probe"),
        ("weather_probe.plan", "plan", "weather_probe"),
    ]
    assert probes[0].prompt == "Какая погода в Москве сегодня?"


def test_select_by_family_or_id_and_reject_unknown() -> None:
    assert len(load_tasks(only=["weather_probe"])) == 3
    assert [t.id for t in load_tasks(only=["weather_probe.ask", "bugfix"])] == [
        "weather_probe.ask",
        "bugfix",
    ]
    with pytest.raises(TaskError, match="unknown task"):
        load_tasks(only=["nope"])


def test_fake_turns_are_parsed_for_dry_runs() -> None:
    (bugfix,) = load_tasks(only=["bugfix"])
    assert bugfix.fake_turns[0]["tool"] == "edit_file"
    assert "text" in bugfix.fake_turns[-1]


@pytest.mark.parametrize(
    "body, message",
    [
        ('prompt = "x"\n[grader]\nkind = "vibes"\n', "grader.kind"),
        ('prompt = ""\n[grader]\nkind = "probe"\n', "prompt is empty"),
        ('prompt = "x"\nmode = "chaos"\n[grader]\nkind = "probe"\n', "unknown mode"),
        ('prompt = "x"\nfixture = "missing"\n[grader]\nkind = "pytest"\n', "fixture"),
        ('prompt = "x\n', "bad.toml"),
    ],
)
def test_malformed_task_files_are_rejected(tmp_path: Path, body: str, message: str) -> None:
    path = tmp_path / "bad.toml"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(TaskError, match=message):
        load_task_file(path)


def test_prepare_workspace_copies_the_fixture_fresh(tmp_path: Path) -> None:
    (bugfix,) = load_tasks(only=["bugfix"])
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "stale.txt").write_text("from an earlier attempt")
    bugfix.prepare_workspace(ws)
    assert (ws / "textstats" / "stats.py").read_text() == (
        FIXTURES_DIR / "bugfix" / "textstats" / "stats.py"
    ).read_text()
    assert not (ws / "stale.txt").exists()
    assert not list(ws.rglob("__pycache__"))
    (empty,) = load_tasks(only=["pacman"])
    assert list(empty.prepare_workspace(tmp_path / "empty").iterdir()) == []
