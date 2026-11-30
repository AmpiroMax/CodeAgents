"""Nightly results: diff against the previous night, summaries, notification."""

from __future__ import annotations

import re
from pathlib import Path

from codeagents.bench import report
from codeagents.bench.environment import pin_changes
from codeagents.bench.report import ResultRow, diff_nights


def _row(task: str, model: str, status: str, score: float, summary: str = "") -> ResultRow:
    return ResultRow(night="n", task=task, model=model, status=status, score=score, summary=summary)


def test_diff_flags_pass_to_fail_and_big_score_drops() -> None:
    before = [
        _row("pacman", "qwen", "passed", 1.0),
        _row("tetris", "qwen", "passed", 1.0),
        _row("bugfix", "gpt", "failed", 0.0),
        _row("web_multi_query", "gpt", "failed", 0.6),
        _row("probe", "gpt", "passed", 1.0),
    ]
    after = [
        _row("pacman", "qwen", "failed", 0.0, "page hung"),
        _row("tetris", "qwen", "passed", 0.58),
        _row("bugfix", "gpt", "passed", 1.0),
        _row("web_multi_query", "gpt", "failed", 0.2),
        _row("probe", "gpt", "error", 0.0),  # not graded tonight: no verdict
        _row("new_task", "gpt", "failed", 0.0),
    ]
    diff = diff_nights(before, after, previous_name="2026-10-10-nightly")
    assert [(e["task"], e["after"]) for e in diff.regressions] == [
        ("pacman", "failed"),
        ("tetris", "passed"),
        ("web_multi_query", "failed"),
    ]
    assert [e["task"] for e in diff.improvements] == ["bugfix"]
    assert "page hung" in report._diff_line(diff.regressions[0])


def test_find_previous_night(tmp_path: Path) -> None:
    for name in ("2026-10-09-nightly", "2026-10-10-nightly", "2026-10-10-baseline", "2026-10-12-nightly"):
        (tmp_path / name).mkdir()
        (tmp_path / name / report.RESULTS_FILE).write_text("")
    (tmp_path / "2026-10-10-nightly-2").mkdir()  # crashed: no results
    current = tmp_path / "2026-10-11-nightly"
    assert report.find_previous_night(tmp_path, current) == tmp_path / "2026-10-10-nightly"
    assert report.find_previous_night(tmp_path, tmp_path / "2026-10-01-nightly") is None


def test_results_round_trip(tmp_path: Path) -> None:
    rows = [_row("a", "m", "passed", 1.0), _row("b", "m", "skipped", 0.0, "budget")]
    rows[0].attempts = [{"attempt": 1, "status": "passed"}]
    report.write_results(tmp_path / "r.jsonl", rows)
    assert report.load_results(tmp_path / "r.jsonl") == rows


def test_pin_changes_spot_ollama_and_digest_updates() -> None:
    before = {"ollama": {"version": "0.32.5", "models": {"gpt-oss:20b": {"digest": "aaaa1111bbbb2222"}}}}
    after = {"ollama": {"version": "0.40.2", "models": {"gpt-oss:20b": {"digest": "cccc3333dddd4444"}}}}
    assert pin_changes(before, after) == [
        "Ollama 0.32.5 → 0.40.2",
        "gpt-oss:20b: digest aaaa1111bbbb → cccc3333dddd",
    ]
    # `ollama list` only shows a 12-character prefix.
    short = {"ollama": {"version": "0.40.2", "models": {"gpt-oss:20b": {"digest": "cccc3333dddd"}}}}
    assert pin_changes(short, after) == []


def _meta() -> dict:
    return {
        "night": "2026-10-11-nightly",
        "attempts": 1,
        "budget_hours": 8,
        "wall_seconds": 3725,
        "environment": {
            "git": {"commit": "2b8fb8379b1", "branch": "main", "dirty": False},
            "ollama": {"version": "0.40.2", "models": {"qwen": {"digest": "abcdef1234567890", "size": 17e9}}},
        },
    }


def test_summaries_are_standalone_and_escaped() -> None:
    rows = [
        _row("pacman", "qwen", "failed", 0.0, "<script>alert(1)</script> | pipes"),
        _row("bugfix", "qwen", "passed", 1.0, "6/6 tests pass"),
    ]
    diff = diff_nights([_row("pacman", "qwen", "passed", 1.0)], rows, previous_name="2026-10-10-nightly")
    html = report.render_html(rows, diff, _meta())
    assert '<meta charset="utf-8">' in html
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert not re.search(r"""(src|href)=["']?https?://""", html)  # no CDN, no external assets
    assert "<title>Nightly 2026-10-11</title>" in html
    assert "Regressions" in html and "1h 02m" in html
    md = report.render_markdown(rows, diff, _meta())
    assert "## Regressions" in md and "pacman × qwen: passed 1.00 → failed 0.00" in md
    assert "| pacman | FAIL 0.00 |" in md and "\\| pipes" in md
    assert "| qwen | abcdef123456 | 17.0 GB |" in md


def test_notify_quotes_for_applescript() -> None:
    calls = []
    assert report.notify('CodeAgents "nightly"', 'pacman \\ fail', run=lambda argv, **kw: calls.append(argv), platform="darwin")
    assert calls == [
        ["osascript", "-e", 'display notification "pacman \\\\ fail" with title "CodeAgents \\"nightly\\""']
    ]
    assert report.notify("t", "m", run=lambda *a, **k: None, platform="linux") is False
