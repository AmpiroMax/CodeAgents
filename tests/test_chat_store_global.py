from __future__ import annotations

import json
from pathlib import Path

import pytest

from codeagents import __version__
from codeagents.stores.chat import DEFAULT_CHATS_DIR, ChatStore, default_chats_dir


def test_default_chats_dir_uses_env_var(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    target = tmp_path / "library"
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(target))
    assert default_chats_dir() == target.resolve()


def test_default_chats_dir_falls_back_to_repo_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CODEAGENTS_CHATS_DIR", raising=False)
    assert default_chats_dir() == DEFAULT_CHATS_DIR.resolve()
    # Derived from the repo (no hard-coded user path): <repo>/.codeagents/chats.
    repo = Path(__file__).resolve().parents[1]
    assert DEFAULT_CHATS_DIR.resolve() == (repo / ".codeagents" / "chats").resolve()


def test_global_default_creates_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "lib"))
    store = ChatStore.global_default()
    assert store.root == (tmp_path / "lib").resolve()
    assert store.root.is_dir()


def test_create_stamps_codeagents_version(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "lib"))
    store = ChatStore.global_default()
    chat = store.create(title="t", meta={"client": "test"})
    assert chat.meta["codeagents_version"] == __version__
    assert chat.meta["client"] == "test"
    assert "created_at" in chat.meta


def test_save_stamps_last_codeagents_version(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "lib"))
    store = ChatStore.global_default()
    chat = store.create(title="t")
    # v3.1 layout: chats live in their own folder, with chat.json inside and a
    # plans/ sibling folder created on demand for any plans the chat owns.
    path = store.root / chat.id / "chat.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["meta"]["codeagents_version"] == __version__
    assert raw["meta"]["last_codeagents_version"] == __version__


def test_save_preserves_pydantic_json_payload(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from codeagents.core.schemas import Chat

    store = ChatStore(root=tmp_path)
    created = datetime(2025, 1, 1, tzinfo=UTC)
    chat = Chat.from_prompt(
        "Кириллица, β, 🚀\nsecond line",
        meta={"created_at": created, "codeagents_version": "older"},
    )
    expected = chat.model_dump(mode="json", exclude_none=True)
    expected["meta"]["last_codeagents_version"] = __version__

    raw = json.loads(store.save(chat).read_bytes())
    assert datetime.fromisoformat(raw.pop("updated_at")).tzinfo == UTC
    assert raw == expected
    assert chat.meta == {"created_at": created, "codeagents_version": "older"}


def test_legacy_workspace_constructor_still_works(tmp_path: Path) -> None:
    store = ChatStore(tmp_path)
    assert store.root == tmp_path.resolve() / ".codeagents" / "chats"
    chat = store.create(title="legacy")
    assert chat.meta["codeagents_version"] == __version__


def test_legacy_migration_publishes_complete_bytes_after_cross_device_error(tmp_path, monkeypatch):
    from errno import EXDEV

    store = ChatStore(root=tmp_path)
    legacy = tmp_path / "legacy.json"
    body = b'{\r\n  "id": "legacy", "meta": {"mode": "chat"}, "messages": []\r\n}\r\n'
    legacy.write_bytes(body)
    target = tmp_path / "legacy" / "chat.json"
    replace = Path.replace

    def cross_device(path, destination):
        if path == legacy:
            raise OSError(EXDEV, "cross-device link")
        assert not target.exists()
        assert path.read_bytes() == body
        return replace(path, destination)

    monkeypatch.setattr(Path, "replace", cross_device)
    assert store.load("legacy").id == "legacy"
    assert target.read_bytes() == body
    assert not legacy.exists()
    assert list(target.parent.iterdir()) == [target]


def test_listing_cache_tracks_external_changes_and_returns_independent_rows(tmp_path):
    import os

    store = ChatStore(root=tmp_path)
    path = tmp_path / "legacy.json"
    path.write_text('{"id":"legacy","meta":{"title":"One","nested":[1]},"messages":[]}')
    row, = store.list()
    row.meta["nested"].append(2)
    assert store.list()[0].meta["nested"] == [1]

    original = path.stat()
    path.write_text(path.read_text().replace("One", "Two"))
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert store.list()[0].title == "Two"

    new_dir = tmp_path / "legacy"
    new_dir.mkdir()
    new_path = path.rename(new_dir / "chat.json")
    assert store.list()[0].path == str(new_path)
    new_path.unlink()
    assert store.list() == []
