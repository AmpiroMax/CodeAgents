"""Embedding batches and vector scoring shared by workspace search and chat recall."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Iterator
from typing import Any, Protocol


class EmbeddingClient(Protocol):
    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        ...


def _vector_norm(vector: list[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def cosine_similarity(a: list[float], b: list[float], *, norm_a: float | None = None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    if norm_a is None:
        norm_a = _vector_norm(a)
    norm_b = _vector_norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def score_vectors(rows: sqlite3.Cursor, query: list[float]) -> Iterator[tuple[Any, ...]]:
    norm = None
    for vector, *fields in rows:
        if norm is None:
            norm = _vector_norm(query)
        yield (cosine_similarity(query, json.loads(vector), norm_a=norm), *fields)


def missing_chunks(
    conn: sqlite3.Connection, model_key: str, *, recent_limit: int | None = None,
) -> list[tuple[str, str]]:
    # Chat backfills are bounded and prefer recent messages; workspace builds
    # visit every missing chunk in file order.
    order = "c.path, c.start_line" if recent_limit is None else "c.message_index desc limit ?"
    params = (model_key,) if recent_limit is None else (model_key, recent_limit)
    return conn.execute(
        f"""
        select c.id, c.text from chunks c
        left join embeddings e on e.chunk_id = c.id and e.model = ?
        where e.chunk_id is null
        order by {order}
        """,
        params,
    ).fetchall()


def embedding_batches(
    rows: list[tuple[str, str]], client: EmbeddingClient, model: str | None,
) -> Iterator[tuple[list[tuple[str, str]], list[list[float]]]]:
    offset = 0
    while offset < len(rows):
        batch = rows[offset : offset + 32]
        yield batch, client.embed([text for _, text in batch], model=model)
        offset += len(batch)
