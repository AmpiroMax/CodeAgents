"""Per-chat embedding store backing the ``recall_chat`` tool.

Each chat owns its own SQLite db at ``<chat_dir>/embeddings.sqlite3`` so:

* ratchet/rotation of an old chat doesn't pollute other chats' search;
* the global code index stays small (~10k chunks) and isn't bloated by
  conversation history that's only relevant to a single thread.

Schema is intentionally minimal — we don't need cross-chat search yet:

    chunks(id, role, message_index, start_line, end_line, text, preview)
    embeddings(chunk_id, model, vector_json)

When ``sqlite-vec`` is loaded, embeddings are mirrored into ``vec_msgs``
for fast k-NN. The Phase 1 plan keeps this strictly recall-only: no
auto-substitution into the live context, the agent must explicitly call
``recall_chat`` when it wants old turns back.

Changing ``[runtime].embedding_model`` (or re-pulling a model with other
dimensions) makes the stored vectors useless: ``meta`` remembers the model
and dimensions the vectors were made with, and a mismatch drops them and
re-embeds the chat's chunks (a bounded batch per call) instead of failing.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from codeagents.rag.workspace_index import _line_chunks, _maybe_load_vec, cosine_similarity


CHUNK_LINES_CHAT = 20
CHUNK_OVERLAP_CHAT = 4


@dataclass(frozen=True)
class RecallHit:
    score: float
    role: str
    message_index: int
    start_line: int
    end_line: int
    preview: str
    text: str


class ChatEmbeddingStore:
    def __init__(self, chat_dir: Path) -> None:
        self.chat_dir = Path(chat_dir)
        self.chat_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.chat_dir / "embeddings.sqlite3"

    # --- public API --------------------------------------------------

    def index_message(
        self,
        *,
        message_index: int,
        role: str,
        text: str,
        embedding_client,
        embedding_model: str | None,
    ) -> int:
        """Embed ``text`` (already-rendered plain text) into the chat store.

        Returns the number of new chunks inserted; 0 if this message was
        already indexed (idempotent on ``message_index``).
        """

        text = (text or "").strip()
        if not text:
            return 0
        with sqlite3.connect(self.db_path) as conn:
            _init_chat_db(conn)
            existing = conn.execute(
                "select 1 from chunks where message_index = ? limit 1",
                (message_index,),
            ).fetchone()
            if existing:
                # Already chunked; vectors may still be missing for the
                # current embedding model (it was switched, or was offline).
                try:
                    _embed_missing(conn, embedding_client, embedding_model)
                except Exception:
                    pass
                conn.commit()
                return 0
            chunks = _line_chunks(
                rel=f"msg-{message_index}",
                kind=role,
                text=text,
                max_lines=CHUNK_LINES_CHAT,
                overlap=CHUNK_OVERLAP_CHAT,
            )
            if not chunks:
                return 0
            ids: list[str] = []
            for chunk in chunks:
                cid = _chunk_id(message_index, chunk.start_line, chunk.text)
                ids.append(cid)
                conn.execute(
                    """
                    insert or replace into chunks
                    (id, role, message_index, start_line, end_line, text, preview)
                    values (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        role,
                        message_index,
                        chunk.start_line,
                        chunk.end_line,
                        chunk.text,
                        chunk.preview,
                    ),
                )
            if embedding_client is None:
                conn.commit()
                return len(chunks)
            try:
                vectors = embedding_client.embed(
                    [c.text for c in chunks], model=embedding_model
                )
            except Exception:
                # Embedder offline — keep the chunks; recall stays lexical.
                conn.commit()
                return len(chunks)
            if vectors:
                _check_model(conn, embedding_model, len(vectors[0]))
            _store_vectors(conn, embedding_model, zip(ids, vectors, strict=False))
            conn.commit()
            return len(chunks)

    def forget_from(self, message_index: int) -> int:
        """Drop the chunks (and vectors) of messages ``>= message_index``.

        A rerun cuts the chat after a user message; the replies that follow
        reuse those indexes, and indexing is idempotent per index. Returns
        the number of chunks removed.
        """
        if not self.db_path.exists():
            return 0
        with sqlite3.connect(self.db_path) as conn:
            _init_chat_db(conn)
            conn.execute(
                "delete from embeddings where chunk_id in "
                "(select id from chunks where message_index >= ?)",
                (message_index,),
            )
            removed = conn.execute(
                "delete from chunks where message_index >= ?", (message_index,)
            ).rowcount
            conn.commit()
            return int(removed or 0)

    def recall(
        self,
        query: str,
        *,
        embedding_client,
        embedding_model: str | None,
        k: int = 5,
    ) -> list[RecallHit]:
        query = (query or "").strip()
        if not query or not self.db_path.exists():
            return []
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            _init_chat_db(conn)
            if embedding_client is None:
                return self._lexical_recall(conn, query, k=k)
            try:
                qvec = embedding_client.embed([query], model=embedding_model)[0]
                # Vectors of another model / size are dropped and the chat
                # re-embedded (bounded) — never compared with this query.
                _check_model(conn, embedding_model, len(qvec))
                _embed_missing(conn, embedding_client, embedding_model)
                conn.commit()
            except Exception:
                return self._lexical_recall(conn, query, k=k)
            rows = conn.execute(
                """
                select c.id, c.role, c.message_index, c.start_line, c.end_line,
                       c.text, c.preview, e.vector_json
                from embeddings e
                join chunks c on c.id = e.chunk_id
                where e.model = ?
                """,
                (embedding_model or "",),
            ).fetchall()
            scored: list[RecallHit] = []
            for row in rows:
                vec = json.loads(row["vector_json"])
                scored.append(
                    RecallHit(
                        score=cosine_similarity(qvec, vec),
                        role=row["role"],
                        message_index=row["message_index"],
                        start_line=row["start_line"],
                        end_line=row["end_line"],
                        preview=row["preview"],
                        text=row["text"],
                    )
                )
            scored.sort(key=lambda h: h.score, reverse=True)
            return scored[:k]

    def _lexical_recall(
        self, conn: sqlite3.Connection, query: str, *, k: int
    ) -> list[RecallHit]:
        pattern = f"%{query}%"
        rows = conn.execute(
            """
            select role, message_index, start_line, end_line, text, preview
            from chunks
            where text like ?
            order by message_index desc
            limit ?
            """,
            (pattern, k),
        ).fetchall()
        return [
            RecallHit(
                score=0.5,
                role=row["role"],
                message_index=row["message_index"],
                start_line=row["start_line"],
                end_line=row["end_line"],
                preview=row["preview"],
                text=row["text"],
            )
            for row in rows
        ]


def _init_chat_db(conn: sqlite3.Connection) -> None:
    _maybe_load_vec(conn)
    conn.execute(
        """
        create table if not exists chunks (
          id text primary key,
          role text not null,
          message_index integer not null,
          start_line integer not null,
          end_line integer not null,
          text text not null,
          preview text not null
        )
        """
    )
    conn.execute(
        "create index if not exists idx_chunks_msg on chunks(message_index)"
    )
    conn.execute(
        """
        create table if not exists embeddings (
          chunk_id text not null references chunks(id) on delete cascade,
          model text not null,
          vector_json text not null,
          primary key(chunk_id, model)
        )
        """
    )
    conn.execute("create table if not exists meta (key text primary key, value text not null)")


# Chunks re-embedded per call after a model switch (the rest follow later).
REEMBED_LIMIT = 256


def _check_model(conn: sqlite3.Connection, model: str | None, dims: int) -> None:
    """Drop vectors made by another model or with other dimensions.

    Older stores have no ``meta``: one stored vector of this model tells
    whether they still fit.
    """
    model_key = model or ""
    stored = dict(conn.execute("select key, value from meta").fetchall())
    if stored.get("model") == model_key and stored.get("dimensions") == str(dims):
        return
    if not stored:
        row = conn.execute(
            "select vector_json from embeddings where model = ? limit 1", (model_key,)
        ).fetchone()
        keep_same = row is not None and len(json.loads(row[0])) == dims
    else:
        keep_same = False
    if keep_same:
        conn.execute("delete from embeddings where model != ?", (model_key,))
    else:
        conn.execute("delete from embeddings")
    conn.executemany(
        "insert or replace into meta(key, value) values (?, ?)",
        [("model", model_key), ("dimensions", str(dims))],
    )


def _embed_missing(conn: sqlite3.Connection, client: Any, model: str | None) -> int:
    """Embed chunks that have no vector for ``model`` yet (bounded)."""
    rows = conn.execute(
        """
        select c.id, c.text from chunks c
        left join embeddings e on e.chunk_id = c.id and e.model = ?
        where e.chunk_id is null
        order by c.message_index desc
        limit ?
        """,
        (model or "", REEMBED_LIMIT),
    ).fetchall()
    done = 0
    for start in range(0, len(rows), 32):
        batch = rows[start : start + 32]
        vectors = client.embed([row[1] for row in batch], model=model)
        if vectors and done == 0:
            _check_model(conn, model, len(vectors[0]))
        _store_vectors(conn, model, zip((row[0] for row in batch), vectors, strict=False))
        done += len(batch)
    return done


def _store_vectors(conn: sqlite3.Connection, model: str | None, pairs: Iterable[tuple[str, Any]]) -> None:
    conn.executemany(
        "insert or replace into embeddings(chunk_id, model, vector_json) values (?, ?, ?)",
        [
            (cid, model or "", json.dumps(vector, separators=(",", ":")))
            for cid, vector in pairs
        ],
    )


def _chunk_id(message_index: int, start_line: int, text: str) -> str:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return f"m{message_index}-{start_line}-{h}"


def index_pending_chat_messages(
    *,
    chat_dir: Path,
    messages: Iterable[tuple[int, str, str]],
    embedding_client,
    embedding_model: str | None,
) -> int:
    """Bulk-embed ``[(message_index, role, text), ...]`` into the chat store."""

    store = ChatEmbeddingStore(chat_dir)
    total = 0
    for idx, role, text in messages:
        total += store.index_message(
            message_index=idx,
            role=role,
            text=text,
            embedding_client=embedding_client,
            embedding_model=embedding_model,
        )
    return total
