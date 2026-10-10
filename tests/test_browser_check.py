"""browser_check: headless page check (tools/browser.py + browser_check.mjs).

The games under ``tests/fixtures/browser_games/`` are copies of builds from
the overnight 2026-10-10 benchmark (``bench_runs/`` is not in git). All of
them passed ``node --check`` and were reported as done:

* ``tetris_qwen_ok`` — qwen3.6:27b, a correct Tetris;
* ``pacman_gptoss_game_over`` — gpt-oss:20b, the ghosts win 0.13 s after load;
* ``tetris_gptoss_hang`` — gpt-oss:20b, Space runs an endless hard-drop loop;
* ``pacman_nemotron_throws`` — nemotron-3-nano:30b, reassigns a const at load.

Tests that need a real browser are skipped when no Chrome/Node is found;
they run in parallel from one module fixture to keep the suite fast.
"""

from __future__ import annotations

import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from codeagents.core.workspace import Workspace
from codeagents.tools import browser
from codeagents.tools.browser import (
    BROWSER_CHECK_SPEC,
    BrowserUnavailable,
    browser_available,
    browser_check,
    check_page,
    parse_keys,
    resolve_target,
    summarize,
)

FIXTURES = Path(__file__).parent / "fixtures"
PAGES = FIXTURES / "pages"
GAMES = FIXTURES / "browser_games"

# name -> (page, keys or None for the default, wait_ms)
CASES: dict[str, tuple[Path, str | None, int]] = {
    "good": (PAGES / "good.html", None, 400),
    "throws": (PAGES / "throws_at_load.html", None, 400),
    "hang": (PAGES / "hang_on_space.html", None, 400),
    "hang_without_space": (PAGES / "hang_on_space.html", "ArrowLeft ArrowRight", 400),
    "blank": (PAGES / "blank_canvas.html", None, 400),
    "game_over": (PAGES / "game_over_at_load.html", None, 400),
    "missing_script": (PAGES / "missing_script.html", None, 400),
    "static": (PAGES / "static.html", None, 400),
    "tetris_qwen_ok": (GAMES / "tetris_qwen_ok" / "index.html", None, 1000),
    "pacman_gptoss_game_over": (GAMES / "pacman_gptoss_game_over" / "index.html", None, 1000),
    "tetris_gptoss_hang": (GAMES / "tetris_gptoss_hang" / "index.html", None, 1000),
    "pacman_nemotron_throws": (GAMES / "pacman_nemotron_throws" / "index.html", None, 1000),
}

needs_browser = pytest.mark.skipif(not browser_available(), reason="no Chrome or Node for headless checks")


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict]:
    if not browser_available():
        pytest.skip("no Chrome or Node for headless checks")
    shots = tmp_path_factory.mktemp("screens")
    workspace_root = tmp_path_factory.mktemp("ws")
    shutil.copy(PAGES / "good.html", workspace_root / "index.html")

    def run(name: str) -> tuple[str, dict]:
        if name == "tool":
            ws = Workspace.from_path(workspace_root)
            return name, browser_check(ws, {"target": "index.html", "keys": "ArrowRight Space", "wait_ms": 400})
        page, keys, wait_ms = CASES[name]
        return name, check_page(
            page,
            keys=keys,
            wait_ms=wait_ms,
            screenshot_dir=shots,
            screenshot_prefix=name,
            display_root=FIXTURES,
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        out = dict(pool.map(run, [*CASES, "tool"]))
    out["_workspace"] = {"root": str(workspace_root)}
    return out


# ── real Chrome ─────────────────────────────────────────────────────────


@needs_browser
def test_good_page_passes_and_reacts_to_keys(results: dict[str, dict]) -> None:
    r = results["good"]
    assert r["ok"], r["problems"]
    assert r["problems"] == [] and r["warnings"] == []
    assert r["changed_after_keys"] is True
    assert len(r["screenshots"]) == 2 and all(Path(p).is_file() for p in r["screenshots"])
    assert "Score: 1" in json.dumps(r["after"]["canvas_text"])


@needs_browser
def test_uncaught_error_at_load_is_reported_with_line(results: dict[str, dict]) -> None:
    r = results["throws"]
    assert not r["ok"]
    assert "Assignment to constant variable" in r["problems"][0]
    assert "pages/throws_at_load.html:9" in r["problems"][0]
    assert "at load" in r["problems"][0]


@needs_browser
def test_infinite_loop_on_space_is_a_hang_with_location(results: dict[str, dict]) -> None:
    r = results["hang"]
    assert not r["ok"]
    assert r["hung"] is True and r["hung_stage"] == "input"
    froze = next(p for p in r["problems"] if "froze" in p)
    assert "after the keys" in froze
    assert re.search(r"(hardDrop|canMove)\(\)", froze)
    # Without Space the same page is fine.
    calm = results["hang_without_space"]
    assert calm["hung"] is False and calm["ok"], calm["problems"]


@needs_browser
def test_blank_canvas_is_a_problem(results: dict[str, dict]) -> None:
    r = results["blank"]
    assert not r["ok"]
    assert any("canvas is blank" in p for p in r["problems"])


@needs_browser
def test_game_over_at_load_is_a_problem(results: dict[str, dict]) -> None:
    r = results["game_over"]
    assert not r["ok"]
    assert any("Game Over" in p and "load" in p for p in r["problems"])


@needs_browser
def test_missing_script_is_a_console_error(results: dict[str, dict]) -> None:
    r = results["missing_script"]
    assert not r["ok"]
    assert any("ERR_FILE_NOT_FOUND" in p and "does_not_exist.js" in p for p in r["problems"])


@needs_browser
def test_static_page_without_scripts_is_ok(results: dict[str, dict]) -> None:
    r = results["static"]
    assert r["ok"], r["problems"]
    assert r["warnings"] == []
    assert r["after"]["title"] == "Static page"


@needs_browser
def test_benchmark_qwen_tetris_is_ok(results: dict[str, dict]) -> None:
    r = results["tetris_qwen_ok"]
    assert r["ok"], r["problems"]
    assert r["changed_after_keys"] is True


@needs_browser
def test_benchmark_gptoss_pacman_loses_at_load(results: dict[str, dict]) -> None:
    r = results["pacman_gptoss_game_over"]
    assert not r["ok"]
    assert any("'Game Over' right after load" in p for p in r["problems"])


@needs_browser
def test_benchmark_gptoss_tetris_hangs_on_keys(results: dict[str, dict]) -> None:
    r = results["tetris_gptoss_hang"]
    assert not r["ok"]
    assert r["hung"] is True and r["hung_stage"] == "input"
    assert "tetris.js:" in next(p for p in r["problems"] if "froze" in p)


@needs_browser
def test_benchmark_nemotron_pacman_throws_at_load(results: dict[str, dict]) -> None:
    r = results["pacman_nemotron_throws"]
    assert not r["ok"]
    assert any("Assignment to constant variable" in p and "game.js:33" in p for p in r["problems"])
    assert any("canvas is blank" in p for p in r["problems"])


@needs_browser
def test_summaries_stay_small(results: dict[str, dict]) -> None:
    for name in CASES:
        summary = summarize(results[name], root=FIXTURES)
        assert len(json.dumps(summary, ensure_ascii=False)) < 2500, name
        assert summary["ok"] == results[name]["ok"]
        if not summary["ok"]:
            assert "NOT done" in summary["next"]


@needs_browser
def test_tool_saves_screenshots_in_workspace(results: dict[str, dict]) -> None:
    r = results["tool"]
    root = Path(results["_workspace"]["root"])
    assert r["ok"] is True, r
    assert r["page"] == "index.html"
    assert r["keys"] == "ArrowRight Space"
    assert len(r["screenshots"]) == 2
    for shot in r["screenshots"]:
        assert shot.startswith(".codeagents/screens/")
        assert (root / shot).is_file()


# ── no browser needed ───────────────────────────────────────────────────


def test_parse_keys_names_aliases_chars_and_waits() -> None:
    events = parse_keys("Enter Space left ArrowUp p 7 wait:250 Esc")
    assert [e.get("key") for e in events] == ["Enter", " ", "ArrowLeft", "ArrowUp", "p", "7", None, "Escape"]
    assert events[0]["text"] == "\r" and events[1]["code"] == "Space"
    assert events[4] == {"key": "p", "code": "KeyP", "keyCode": 80, "text": "p"}
    assert events[5]["code"] == "Digit7"
    assert events[6] == {"wait": 250}
    assert [e["key"] for e in parse_keys(["ArrowRight", " "])] == ["ArrowRight", " "]
    assert len(parse_keys(None)) == 8  # the default sequence
    with pytest.raises(ValueError, match="unknown key"):
        parse_keys("Enter Hyper")


def test_resolve_target_local_only(tmp_path: Path) -> None:
    page = tmp_path / "game" / "index.html"
    page.parent.mkdir()
    page.write_text("<p>hi</p>")
    url, path = resolve_target("game", base=tmp_path)
    assert path == page.resolve() and url.startswith("file://")
    assert resolve_target(page.as_uri())[1] == page.resolve()
    assert resolve_target("http://localhost:5173/") == ("http://localhost:5173/", None)
    assert resolve_target("http://0.0.0.0:8000/x")[0] == "http://127.0.0.1:8000/x"
    with pytest.raises(ValueError, match="only opens local pages"):
        resolve_target("https://example.com/")
    with pytest.raises(ValueError, match="file not found"):
        resolve_target("nope.html", base=tmp_path)
    with pytest.raises(ValueError, match="unsupported URL scheme"):
        resolve_target("ftp://localhost/x")


def _raw(**extra) -> dict:
    page = {"title": "T", "text": "", "canvas": {"width": 100, "height": 100}, "canvas_text": [],
            "key_listeners": 1, "pixels": {"page": {"dominant": 0.6}, "canvas": {"dominant": 0.7}}}
    raw = {"loaded": True, "exceptions": [], "console_errors": [], "dialogs": [], "hung": False,
           "start": page, "after": page, "change": {"idle": 0.0, "input": 0.01}, "keys": "Enter",
           "screenshots": [], "url": "file:///w/index.html"}
    raw.update(extra)
    return raw


def test_verdict_rules() -> None:
    verdict = browser._with_verdict
    assert verdict(_raw(), explicit_keys=False)["ok"] is True

    hung = verdict(_raw(hung=True, hung_stage="input", after=None, hung_stack=[
        {"url": "file:///w/t.js", "line": 41, "column": 7, "function": "isValid"},
        {"url": "file:///w/t.js", "line": 142, "column": 3, "function": "hardDrop"},
    ]), explicit_keys=False, root=Path("/w"))
    assert hung["problems"] == [
        "the page froze after the keys (infinite loop?) at t.js:41:7 in isValid() <- t.js:142:3 in hardDrop()"
    ]

    errors = [{"text": f"Uncaught Error: e{i}", "url": "file:///w/g.js", "line": i, "phase": "load"} for i in range(5)]
    many = verdict(_raw(exceptions=errors), explicit_keys=False, root=Path("/w"))
    assert len(many["problems"]) == 4 and many["problems"][-1] == "+2 more uncaught JS errors"

    cors = verdict(_raw(console_errors=[{"text": "Access to script blocked by CORS policy", "url": ""}]),
                   explicit_keys=False)
    assert not cors["ok"] and "HTTP server" in cors["warnings"][0]

    still = _raw(change={"idle": 0.0, "input": 0.0})
    assert verdict(still, explicit_keys=False)["warnings"] == ["nothing on screen changed after the click and keys"]
    no_keys = _raw(change={"idle": 0.0, "input": 0.0})
    no_keys["start"] = no_keys["after"] = {**no_keys["start"], "key_listeners": 0}
    assert "no keyboard listener" in verdict(no_keys, explicit_keys=False)["warnings"][0]

    blank_until_key = _raw(start={**_raw()["start"], "pixels": {"page": {"dominant": 0.9}, "canvas": {"dominant": 1.0}}})
    out = verdict(blank_until_key, explicit_keys=False)
    assert out["ok"] and "blank until a key" in out["warnings"][0]

    assert verdict({"url": "http://localhost:1/", "nav_error": "connection refused"}, explicit_keys=False)["ok"] is False


def test_find_chrome_prefers_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = tmp_path / "my-chrome"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setenv("CODEAGENTS_CHROME", str(fake))
    assert browser.find_chrome() == (str(fake), "--headless=new")


def test_tool_reports_unavailable_browser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "index.html").write_text("<p>hi</p>")
    monkeypatch.setattr(browser, "find_chrome", lambda: None)
    out = browser_check(Workspace.from_path(tmp_path), {"target": "index.html"})
    assert out["status"] == "unavailable" and "Chrome" in out["error"]
    with pytest.raises(BrowserUnavailable):
        check_page(tmp_path / "index.html")
    assert "target is required" in browser_check(Workspace.from_path(tmp_path), {})["error"]
    assert "only opens local pages" in browser_check(
        Workspace.from_path(tmp_path), {"target": "https://example.com"}
    )["error"]


def test_browser_check_spec_examples_and_modes() -> None:
    from codeagents.core.modes import whitelist_for

    examples = re.findall(r"Example:\s*browser_check\s*(\{[^\n]*\})", BROWSER_CHECK_SPEC.description)
    assert len(examples) == 2
    declared = {p.name for p in BROWSER_CHECK_SPEC.params}
    used = set()
    for raw in examples:
        args = json.loads(raw)
        assert set(args) <= declared and "target" in args
        used |= set(args)
    assert used == declared
    assert "NOT done" in BROWSER_CHECK_SPEC.description
    assert "browser_check" in whitelist_for("agent")
    assert "browser_check" in whitelist_for("ask")
