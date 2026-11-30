"""After ``cd app`` (bash cd persists), a model keeps writing ``app/x.js``:
file tools name the cwd and the path it probably meant."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from codeagents.core.workspace import Workspace, WorkspaceError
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
    assert plain["path"] == "lib/util.js"
    assert plain["resolved_path"] == str(ws.cwd / "lib/util.js")


def test_write_collision_saves_a_draft_before_selecting_a_target(tmp_path: Path) -> None:
    original = tmp_path / "src/main.cpp"
    original.parent.mkdir()
    original.write_text("original")
    build = tmp_path / "build"
    build.mkdir()
    workspace = Workspace.from_path(tmp_path)
    workspace.chat_id = "test-chat"
    workspace.change_cwd("build")
    content = "x" * 6_900

    draft = write_file(workspace, {"path": "src/main.cpp", "content": content})
    assert draft["status"] == "target_selection_required"
    assert draft["path"] == "src/main.cpp"
    assert not (build / "src").exists()
    assert original.read_text() == "original"
    assert len(str(draft)) < len(content)
    assert draft["targets"] == {"cwd": str(build / "src/main.cpp"), "workspace_root": str(original)}

    choice = {"path": str(original), "draft_id": draft["draft_id"]}
    assert write_file(workspace, choice, review="routine")["status"] == "confirmation_required"
    assert original.read_text() == "original"
    assert write_file(workspace, {"path": str(build / "other.cpp"), "draft_id": draft["draft_id"]})["error"]
    assert not (build / "other.cpp").exists()
    workspace.chat_id = "other-chat"
    assert write_file(workspace, choice)["error"]
    workspace.chat_id = "test-chat"
    workspace.change_cwd(workspace.root)
    assert write_file(workspace, choice)["status"] == "overwritten"
    assert original.read_text() == content
    assert not (build / "src").exists()


def test_external_sdk_cwd_offers_only_the_project_copy(tmp_path: Path) -> None:
    project, sdk = tmp_path / "game", tmp_path / "sdk"
    project.mkdir()
    sdk.mkdir()
    config, vendor = project / "CMakeLists.txt", sdk / "CMakeLists.txt"
    config.write_text("project version")
    vendor.write_text("sdk version")
    workspace = Workspace.from_path(project)
    workspace.change_cwd(sdk)

    args = {"path": config.name, "content": "new project version"}
    assert write_file(workspace, args, review="preview") == {}
    draft = write_file(workspace, args, review="routine")
    assert draft["targets"] == {"workspace_root": str(config)}
    assert config.read_text() == "project version"
    with pytest.raises(WorkspaceError) as error:
        write_file(workspace, {"path": str(vendor), "draft_id": draft["draft_id"]})
    assert str(sdk) in str(error.value) and str(project) in str(error.value)

    selected = {"path": str(config), "draft_id": draft["draft_id"]}
    assert write_file(workspace, selected, review="routine")["status"] == "confirmation_required"
    assert write_file(workspace, selected, review="approved")["status"] == "overwritten"
    assert config.read_text() == args["content"] and vendor.read_text() == "sdk version"


def test_explicit_nested_project_keeps_cwd_relative_writes(tmp_path: Path) -> None:
    original = tmp_path / "src/main.cpp"
    original.parent.mkdir()
    original.write_text("original")
    (tmp_path / "nested").mkdir()
    workspace = Workspace.from_path(tmp_path)
    workspace.change_cwd("nested")
    result = write_file(workspace, {"path": "./src/main.cpp", "content": "nested"}, review="routine")
    nested = workspace.cwd / "src/main.cpp"
    assert result["status"] == "created"
    assert result["path"] == "./src/main.cpp"
    assert result["resolved_path"] == str(nested)
    assert nested.read_text() == "nested" and original.read_text() == "original"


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
