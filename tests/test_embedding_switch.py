"""Switching the embedding model (embeddinggemma 768 → qwen3-embedding 1024)
rebuilds stored vectors instead of crashing or silently finding nothing."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from codeagents.rag.chat_embeddings import ChatEmbeddingStore
from codeagents.rag.workspace_index import WorkspaceIndexer, _maybe_load_vec, search_index


class Embedder:
    """``dims``-sized vectors: word counts for "auth"/"payment", then ones."""

    def __init__(self, dims: int) -> None:
        self.dims = dims
        self.calls = 0

    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        self.calls += 1
        out = []
        for text in texts:
            low = text.lower()
            out.append([float(low.count("auth")), float(low.count("payment"))] + [1.0] * (self.dims - 2))
        return out


def _workspace(tmp_path: Path) -> Path:
    (tmp_path / "auth.py").write_text("def login():\n    return 'auth auth'\n", encoding="utf-8")
    (tmp_path / "billing.py").write_text("def charge():\n    return 'payment payment'\n", encoding="utf-8")
    return tmp_path


def _rows(db: Path) -> list[tuple[str, int]]:
    with sqlite3.connect(db) as conn:
        return conn.execute("select model, dimensions from embeddings").fetchall()


def _vec_dims(db: Path) -> str | None:
    with sqlite3.connect(db) as conn:
        if not _maybe_load_vec(conn):
            return None
        row = conn.execute("select value from index_meta where key = 'vec_dimensions'").fetchone()
        return row[0] if row else None


def test_workspace_index_reembeds_after_a_model_switch(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    indexer = WorkspaceIndexer(root)
    indexer.build(embeddings=True, embedding_client=Embedder(3), embedding_model="old")
    assert {m for m, _ in _rows(indexer.db_path)} == {"old"}

    new = Embedder(5)
    indexer.build(embeddings=True, embedding_client=new, embedding_model="new")
    rows = _rows(indexer.db_path)
    assert rows and all(row == ("new", 5) for row in rows)
    hits = search_index(root, "auth login", semantic=True, embedding_client=new,
                        embedding_model="new", limit=1)
    assert hits[0].path == "auth.py"
    if _vec_dims(indexer.db_path) is not None:
        assert _vec_dims(indexer.db_path) == "5"


def test_workspace_index_same_name_new_size(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    indexer = WorkspaceIndexer(root)
    indexer.build(embeddings=True, embedding_client=Embedder(3), embedding_model="m")
    # A new chunk shows the new size during the build itself.
    (root / "more.py").write_text("def more():\n    return 'auth'\n", encoding="utf-8")
    indexer.build(embeddings=True, embedding_client=Embedder(4), embedding_model="m")
    rows = _rows(indexer.db_path)
    assert len(rows) == 3 and all(dims == 4 for _, dims in rows)


def test_search_drops_vectors_of_another_size(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    indexer = WorkspaceIndexer(root)
    indexer.build(embeddings=True, embedding_client=Embedder(3), embedding_model="m")
    # The model now answers with another size and nothing changed on disk:
    # no crash, no zero-score noise; the stale vectors go...
    hits = search_index(root, "zzz", semantic=True, embedding_client=Embedder(4),
                        embedding_model="m", limit=5)
    assert hits == [] and _rows(indexer.db_path) == []
    # ...and the next build re-embeds everything.
    indexer.build(embeddings=True, embedding_client=Embedder(4), embedding_model="m")
    assert _rows(indexer.db_path) == [("m", 4), ("m", 4)]


def test_legacy_768_vec_table_is_rebuilt(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    indexer = WorkspaceIndexer(root)
    indexer.build()
    with sqlite3.connect(indexer.db_path) as conn:
        if not _maybe_load_vec(conn):
            return  # sqlite-vec unavailable here: nothing to rebuild
        conn.execute(
            "create virtual table vec_chunks using vec0(chunk_id text primary key, embedding float[768])"
        )
        for (chunk_id,) in conn.execute("select id from chunks").fetchall():
            conn.execute(
                "insert into embeddings(chunk_id, model, dimensions, vector_json) values (?, ?, ?, ?)",
                (chunk_id, "embeddinggemma:300m", 768, json.dumps([0.0] * 768)),
            )
    indexer.build(embeddings=True, embedding_client=Embedder(1024), embedding_model="qwen3-embedding:0.6b")
    assert _vec_dims(indexer.db_path) == "1024"
    with sqlite3.connect(indexer.db_path) as conn:
        _maybe_load_vec(conn)
        count = conn.execute("select count(*) from vec_chunks").fetchone()[0]
        chunks = conn.execute("select count(*) from chunks").fetchone()[0]
    assert count == chunks
    assert all(row == ("qwen3-embedding:0.6b", 1024) for row in _rows(indexer.db_path))


# ── per-chat recall ─────────────────────────────────────────────────────


def _chat_store(tmp_path: Path, embedder: Embedder, model: str) -> ChatEmbeddingStore:
    store = ChatEmbeddingStore(tmp_path)
    store.index_message(message_index=1, role="user", text="add the auth auth login flow",
                        embedding_client=embedder, embedding_model=model)
    store.index_message(message_index=2, role="assistant", text="payment payment is done",
                        embedding_client=embedder, embedding_model=model)
    return store


def test_chat_recall_reembeds_after_a_model_switch(tmp_path: Path) -> None:
    store = _chat_store(tmp_path, Embedder(3), "old")
    hits = store.recall("auth", embedding_client=Embedder(5), embedding_model="new", k=1)
    assert hits and hits[0].message_index == 1 and hits[0].score > 0
    with sqlite3.connect(store.db_path) as conn:
        models = {row[0] for row in conn.execute("select model from embeddings")}
        lengths = {len(json.loads(row[0])) for row in conn.execute("select vector_json from embeddings")}
    assert models == {"new"} and lengths == {5}


def test_chat_recall_same_name_new_size(tmp_path: Path) -> None:
    store = _chat_store(tmp_path, Embedder(3), "m")
    hits = store.recall("payment", embedding_client=Embedder(4), embedding_model="m", k=1)
    assert hits and hits[0].message_index == 2 and hits[0].score > 0


def test_chat_index_backfills_known_messages(tmp_path: Path) -> None:
    store = _chat_store(tmp_path, Embedder(3), "old")
    # Re-indexing an already chunked message embeds it for the new model.
    new = Embedder(4)
    assert store.index_message(message_index=1, role="user", text="add the auth auth login flow",
                               embedding_client=new, embedding_model="new") == 0
    with sqlite3.connect(store.db_path) as conn:
        assert {row[0] for row in conn.execute("select model from embeddings")} == {"new"}


def test_legacy_chat_store_without_meta_keeps_fitting_vectors(tmp_path: Path) -> None:
    store = _chat_store(tmp_path, Embedder(3), "m")
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("delete from meta")
    embedder = Embedder(3)
    store.recall("auth", embedding_client=embedder, embedding_model="m", k=1)
    assert embedder.calls == 1  # only the query: stored vectors still fit
