"""kg_query computes clusters on demand (no background worker needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from codeagents.core.workspace import Workspace
from codeagents.rag.kg_indexer import reindex_kg
from codeagents.stores.kg import Entity, KGStore, Relation
from codeagents.tools import kg as K


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Workspace:
    chats = tmp_path / "chats"
    chats.mkdir()
    monkeypatch.setattr("codeagents.stores.chat.default_chats_dir", lambda: chats)
    w = Workspace.from_path(tmp_path)
    w.chat_id = "chat-kg"
    return w


def _add(ws: Workspace, a: str, b: str) -> None:
    K.kg_add(
        ws,
        {
            "claim": f"{a} relates to {b}",
            "entities": [{"label": a}, {"label": b}],
            "relations": [{"src": a, "dst": b, "rel": "uses"}],
        },
    )


def test_kg_query_returns_a_cluster_without_a_worker(ws: Workspace) -> None:
    _add(ws, "FastAPI", "Starlette")
    res = K.kg_query(ws, {"entity": "FastAPI"})
    assert "fastapi" in res["summary"] and "starlette" in res["summary"]


def test_cluster_follows_new_facts_added_in_the_same_second(ws: Workspace) -> None:
    _add(ws, "FastAPI", "Starlette")
    assert "uvicorn" not in K.kg_query(ws, {"entity": "FastAPI"})["summary"]
    _add(ws, "Starlette", "Uvicorn")  # immediately after the reindex
    assert "uvicorn" in K.kg_query(ws, {"entity": "FastAPI"})["summary"]


def test_reindex_replaces_stale_clusters(tmp_path: Path) -> None:
    store = KGStore(tmp_path)
    for n in ("a", "b", "c"):
        store.add_entity(Entity(id=n, label=n))
    store.add_relation(Relation(src_id="a", dst_id="b", rel="x"))
    reindex_kg(store)
    store.add_relation(Relation(src_id="b", dst_id="c", rel="x"))
    reindex_kg(store)
    clusters = store.list_communities()
    # Every entity sits in exactly one cluster after the second pass.
    members = sorted(m for c in clusters for m in c.member_ids)
    assert members == ["a", "b", "c"]
    assert store.is_dirty() is False
