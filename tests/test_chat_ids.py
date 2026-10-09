"""Chat id validation (closes path traversal) and ChatStore.mutate."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from codeagents.core.schemas import Chat
from codeagents.stores.chat import (
    ChatNotFoundError,
    ChatStore,
    InvalidChatIdError,
    validate_chat_id,
)


@pytest.mark.parametrize(
    "good", ["abc", "0ac6bdde4d944f8bcfaed7d", "My_chat-1", "a" * 64]
)
def test_valid_ids(good: str) -> None:
    assert validate_chat_id(good) == good


@pytest.mark.parametrize(
    "bad",
    ["", "..", "../x", "a/b", "a\\b", "a.json", "a b", "a" * 65, "abc\n", "%2e%2e", None, 5],
)
def test_invalid_ids(bad: object) -> None:
    with pytest.raises(InvalidChatIdError):
        validate_chat_id(bad)


def test_store_rejects_traversal(tmp_path: Path) -> None:
    store = ChatStore(root=tmp_path / "chats")
    outside = tmp_path / "secret"
    outside.mkdir()
    (outside / "chat.json").write_text('{"id": "x", "messages": []}')
    with pytest.raises(InvalidChatIdError):
        store.load("../secret")
    with pytest.raises(InvalidChatIdError):
        store.delete("../secret")
    with pytest.raises(InvalidChatIdError):
        store.save(Chat(id="../secret", messages=[]))
    assert (outside / "chat.json").exists()


def test_load_unknown_id_does_not_create_folders(tmp_path: Path) -> None:
    store = ChatStore(root=tmp_path / "chats")
    with pytest.raises(ChatNotFoundError) as info:
        store.load("nope")
    assert str(info.value) == "chat_not_found"
    assert isinstance(info.value, FileNotFoundError)  # legacy callers catch this
    assert not (tmp_path / "chats" / "nope").exists()
    assert store.exists("nope") is False


def test_save_is_atomic_and_mutate_serialises(tmp_path: Path) -> None:
    store = ChatStore(root=tmp_path / "chats")
    chat = store.create(title="t", meta={"n": 0})

    def _bump(c: Chat) -> Chat:
        return Chat(id=c.id, messages=c.messages, meta={**c.meta, "n": c.meta["n"] + 1})

    threads = [
        threading.Thread(target=lambda: [store.mutate(chat.id, _bump) for _ in range(20)])
        for _ in range(5)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # Every read-modify-write landed: no lost updates.
    assert store.load(chat.id).meta["n"] == 100
    # No leftover temp files next to chat.json.
    assert [p.name for p in (tmp_path / "chats" / chat.id).iterdir()] == ["chat.json"]
    # Returning None leaves the file untouched.
    assert store.mutate(chat.id, lambda c: None).meta["n"] == 100
