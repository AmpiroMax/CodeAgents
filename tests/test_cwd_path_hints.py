"""After ``cd app`` (bash cd persists), a model keeps writing ``app/x.js``:
file tools name the cwd and the path it probably meant."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from codeagents.core.workspace import Workspace
from codeagents.tools import browser
from codeagents.tools.filesystem import edit_file, read_file, rm, write_file


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    app = tmp_path / "smoke-tetris"
    app.mkdir()
    (app / "test_logic.js").write_text("const a = 1;\n", encoding="utf-8")
    (app / "index.html").write_text("<canvas></canvas>\n", encoding="utf-8")
    workspace = Workspace.from_path(tmp_path)
    workspace.change_cwd("smoke-tetris")
    return workspace


def test_read_finds_the_file_from_the_workspace_root_and_says_so(ws: Workspace) -> None:
    out = read_file(ws, {"path": "smoke-tetris/test_logic.js"})
    assert out["content"] == "1|const a = 1;"
    assert out["path"] == "smoke-tetris/test_logic.js"
    assert out["note"] == (
        "smoke-tetris/test_logic.js is not under the cwd (smoke-tetris); read test_logic.js instead."
    )


def test_missing_file_names_the_cwd(ws: Workspace) -> None:
    assert read_file(ws, {"path": "nope.js"}) == {"error": "File not found: nope.js (cwd: smoke-tetris)"}


def test_edit_and_rm_suggest_but_do_not_touch_another_file(ws: Workspace) -> None:
    hint = "(cwd: smoke-tetris; did you mean test_logic.js?)"
    out = edit_file(ws, {"path": "smoke-tetris/test_logic.js", "old_text": "1", "new_text": "2"})
    assert out == {"error": f"File not found: smoke-tetris/test_logic.js {hint}"}
    out = rm(ws, {"path": "smoke-tetris/test_logic.js"})
    assert out == {"error": f"Path not found: smoke-tetris/test_logic.js {hint}"}
    assert (ws.root / "smoke-tetris" / "test_logic.js").read_text() == "const a = 1;\n"


def test_write_goes_where_asked_with_a_warning(ws: Workspace) -> None:
    out = write_file(ws, {"path": "smoke-tetris/game.js", "content": "x"})
    assert (ws.root / "smoke-tetris" / "smoke-tetris" / "game.js").is_file()
    assert not (ws.root / "smoke-tetris" / "game.js").exists()
    assert out["warning"] == (
        "Created the new directory smoke-tetris/smoke-tetris: paths start at the cwd "
        "(smoke-tetris). Did you mean game.js?"
    )
    plain = write_file(ws, {"path": "lib/util.js", "content": "y"})
    assert "warning" not in plain


def test_two_candidates_are_not_guessed(tmp_path: Path) -> None:
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "c.txt").write_text("root", encoding="utf-8")
    (tmp_path / "a" / "c.txt").write_text("parent", encoding="utf-8")
    workspace = Workspace.from_path(tmp_path)
    workspace.change_cwd("a/b")
    assert read_file(workspace, {"path": "c.txt"}) == {"error": "File not found: c.txt (cwd: a/b)"}


def test_browser_check_opens_the_page_the_path_meant(
    ws: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    def fake_check(target: Any, **kwargs: Any) -> dict[str, Any]:
        seen.append(target)
        return {}

    monkeypatch.setattr(browser, "check_page", fake_check)
    monkeypatch.setattr(browser, "summarize", lambda result, root=None: {"ok": True})
    out = browser.browser_check(ws, {"target": "smoke-tetris/index.html"})
    assert seen == [str(ws.root / "smoke-tetris" / "index.html")]
    assert out["note"] == (
        "smoke-tetris/index.html is not under the cwd (smoke-tetris); checked index.html instead."
    )
    out = browser.browser_check(ws, {"target": "other.html"})
    assert out == {"error": "file not found: other.html (cwd: smoke-tetris)"}
    assert len(seen) == 1
