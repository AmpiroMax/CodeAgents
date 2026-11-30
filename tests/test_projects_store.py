"""ProjectStore: projects.json next to the chat library."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from codeagents.stores.projects import (
    ProjectNotFoundError,
    ProjectStore,
    default_projects_path,
)


def test_default_path_follows_chats_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "lib" / "chats"))
    assert default_projects_path() == (tmp_path / "lib" / "projects.json").resolve()
    assert ProjectStore.global_default().path == (tmp_path / "lib" / "projects.json").resolve()


def test_create_is_idempotent_per_resolved_root(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects.json")
    root = tmp_path / "code" / "app"
    root.mkdir(parents=True)
    first = store.create(root, name="My App")
    again = store.create(tmp_path / "code" / "." / "app", name="ignored")
    assert again == first
    assert first.name == "My App"
    assert first.root == str(root.resolve())
    assert first.id.startswith("p_") and first.id.replace("_", "").isalnum()
    assert first.created_at == first.updated_at
    assert len(store.list()) == 1


def test_create_defaults_name_and_makes_missing_dir(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects.json")
    project = store.create(tmp_path / "fresh")
    assert project.name == "fresh"
    assert (tmp_path / "fresh").is_dir()


def test_create_rejects_bad_roots(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects.json")
    with pytest.raises(ValueError):
        store.create(tmp_path / "no" / "such" / "parent")
    with pytest.raises(ValueError):
        store.create("relative/path")
    with pytest.raises(ValueError):
        store.create("")
    afile = tmp_path / "file.txt"
    afile.write_text("x")
    with pytest.raises(ValueError):
        store.create(afile)
    assert store.list() == []


def test_tilde_is_expanded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    store = ProjectStore(tmp_path / "projects.json")
    project = store.create("~/proj")
    assert project.root == str((tmp_path / "proj").resolve())


def test_list_newest_first_rename_delete(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects.json")
    a = store.create(tmp_path / "a")
    b = store.create(tmp_path / "b")
    assert [p.id for p in store.list()] == [b.id, a.id]

    renamed = store.rename(a.id, "  Alpha   project ")
    assert renamed.name == "Alpha project"
    assert renamed.updated_at >= a.updated_at
    assert store.get(a.id).name == "Alpha project"
    with pytest.raises(ValueError):
        store.rename(a.id, "   ")
    with pytest.raises(ProjectNotFoundError):
        store.rename("p_missing", "x")

    assert store.delete(a.id) is True
    assert store.delete(a.id) is False
    assert store.find(a.id) is None
    with pytest.raises(ProjectNotFoundError):
        store.get(a.id)
    assert store.find_by_root(tmp_path / "b") == b


def test_file_format_and_shared_view(tmp_path: Path) -> None:
    path = tmp_path / "projects.json"
    store = ProjectStore(path)
    project = store.create(tmp_path / "a")
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["version"] == 1
    assert raw["projects"] == [project.to_dict()]
    # A second instance over the same file sees the same data.
    assert ProjectStore(path).get(project.id) == project
    # No temp files left behind by the atomic writes.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a", "projects.json"]


def test_corrupt_file_is_parked_not_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "projects.json"
    path.write_text("{not json", encoding="utf-8")
    store = ProjectStore(path)
    assert store.list() == []
    backups = list(tmp_path.glob("projects.json.corrupt-*"))
    assert len(backups) == 1 and backups[0].read_text() == "{not json"


def test_concurrent_create_same_root(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects.json")
    (tmp_path / "shared").mkdir()
    results = []

    def _create() -> None:
        results.append(ProjectStore(tmp_path / "projects.json").create(tmp_path / "shared"))

    threads = [threading.Thread(target=_create) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({p.id for p in results}) == 1
    assert len(store.list()) == 1


def test_standalone_workspaces_are_unique_and_reusable(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    store = ProjectStore(tmp_path / "projects.json")
    first, second = (store.create_workspace("Same name") for _ in range(2))
    assert first.root != second.root
    assert first.id != second.id
    for project in (first, second):
        folder = Path(project.root)
        assert folder.is_dir()
        assert folder.parent == tmp_path / "Documents" / "CodeAgents"
        assert store.create(folder) == project
