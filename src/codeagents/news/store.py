"""SQLite store for news articles, story clusters and feed state.

One file (``.codeagents/news.sqlite3``) holds:

* ``articles`` — canonical URL (unique dedupe key), the link as published,
  GUID, source, publisher, title,
  summary, extracted text, language, published / fetched times, MinHash
  signature, embedding (float32 blob + model name), ``dup_of`` for wire
  copies and ``cluster_id``;
* ``articles_fts`` — FTS5 index over title/summary/text for keyword search;
* ``clusters`` — story clusters with a normalised centroid;
* ``feeds`` — per-URL HTTP state (ETag, Last-Modified, last error);
* ``alerts`` — which (article, topic) pairs were already notified;
* ``topic_vectors`` — cached watchlist topic embeddings.

Times are Unix seconds (UTC). ``ts`` is the publication time when it is
plausible, else the fetch time; every window query uses it.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    id INTEGER PRIMARY KEY,
    url TEXT NOT NULL UNIQUE,
    orig_url TEXT,
    link TEXT,
    guid TEXT,
    source TEXT NOT NULL,
    publisher TEXT,
    title TEXT NOT NULL,
    summary TEXT,
    text TEXT,
    lang TEXT,
    published REAL,
    fetched REAL NOT NULL,
    ts REAL NOT NULL,
    dup_of INTEGER,
    cluster_id INTEGER,
    embedding BLOB,
    embed_model TEXT,
    minhash BLOB,
    extra TEXT
);
CREATE INDEX IF NOT EXISTS articles_guid ON articles(guid);
CREATE INDEX IF NOT EXISTS articles_ts ON articles(ts);
CREATE INDEX IF NOT EXISTS articles_cluster ON articles(cluster_id);
CREATE TABLE IF NOT EXISTS clusters (
    id INTEGER PRIMARY KEY,
    title TEXT,
    centroid BLOB,
    embed_model TEXT,
    size INTEGER NOT NULL DEFAULT 0,
    first_ts REAL,
    last_ts REAL,
    created REAL,
    updated REAL
);
CREATE INDEX IF NOT EXISTS clusters_last ON clusters(last_ts);
CREATE TABLE IF NOT EXISTS feeds (
    url TEXT PRIMARY KEY,
    source TEXT,
    etag TEXT,
    last_modified TEXT,
    last_fetch REAL,
    last_ok REAL,
    last_status TEXT,
    new_items INTEGER,
    error TEXT
);
CREATE TABLE IF NOT EXISTS alerts (
    article_id INTEGER NOT NULL,
    topic TEXT NOT NULL,
    sent REAL NOT NULL,
    PRIMARY KEY (article_id, topic)
);
CREATE TABLE IF NOT EXISTS topic_vectors (
    name TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    model TEXT NOT NULL,
    vector BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""

_FTS = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts USING fts5("
    "title, body, tokenize = 'unicode61 remove_diacritics 2')"
)

# Columns read by ``Article.from_row`` (no blobs unless asked).
_COLS = (
    "id, url, orig_url, link, guid, source, publisher, title, summary, text, lang, "
    "published, fetched, ts, dup_of, cluster_id, embed_model, extra"
)


def vec_to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def blob_to_vec(raw: bytes | None) -> np.ndarray | None:
    if not raw:
        return None
    return np.frombuffer(raw, dtype=np.float32)


@dataclass
class Article:
    id: int
    url: str
    title: str
    source: str
    ts: float
    fetched: float
    orig_url: str | None = None
    link: str | None = None
    guid: str | None = None
    publisher: str | None = None
    summary: str | None = None
    text: str | None = None
    lang: str | None = None
    published: float | None = None
    dup_of: int | None = None
    cluster_id: int | None = None
    embed_model: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Article":
        extra = row["extra"]
        return cls(
            id=row["id"],
            url=row["url"],
            orig_url=row["orig_url"],
            link=row["link"],
            guid=row["guid"],
            source=row["source"],
            publisher=row["publisher"],
            title=row["title"],
            summary=row["summary"],
            text=row["text"],
            lang=row["lang"],
            published=row["published"],
            fetched=row["fetched"],
            ts=row["ts"],
            dup_of=row["dup_of"],
            cluster_id=row["cluster_id"],
            embed_model=row["embed_model"],
            extra=json.loads(extra) if extra else {},
        )

    @property
    def href(self) -> str:
        """The link to show: the real address (``url`` is only the dedupe key)."""
        return self.link or self.url

    def content(self, limit: int = 1500) -> str:
        """Title + best available body, for embeddings and prompts."""
        body = (self.text or self.summary or "").strip()
        return f"{self.title}\n{body[:limit]}".strip()


@dataclass
class Cluster:
    id: int
    title: str
    size: int
    first_ts: float | None
    last_ts: float | None
    centroid: np.ndarray | None = None
    embed_model: str | None = None


class NewsStore:
    """Thread-safe wrapper around one SQLite connection."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.path), check_same_thread=False, timeout=30, isolation_level=None
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.executescript(_SCHEMA)
        columns = {r["name"] for r in self._conn.execute("PRAGMA table_info(articles)")}
        if "link" not in columns:  # stores created before the column existed
            self._conn.execute("ALTER TABLE articles ADD COLUMN link TEXT")
        try:
            self._conn.execute(_FTS)
            self.has_fts = True
        except sqlite3.OperationalError:  # SQLite built without FTS5
            self.has_fts = False
        self._conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema', ?)", (str(SCHEMA_VERSION),)
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "NewsStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _q(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, tuple(params)).fetchall()

    def _x(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, tuple(params))

    def transaction(self):
        store = self

        class _Tx:
            def __enter__(self_inner):
                store._lock.acquire()
                store._conn.execute("BEGIN IMMEDIATE")
                return store

            def __exit__(self_inner, exc_type, *_):
                try:
                    store._conn.execute("ROLLBACK" if exc_type else "COMMIT")
                finally:
                    store._lock.release()

        return _Tx()

    # ── articles ──────────────────────────────────────────────────────

    def known_urls(self, urls: Iterable[str]) -> set[str]:
        urls = [u for u in urls if u]
        found: set[str] = set()
        for i in range(0, len(urls), 500):
            chunk = urls[i : i + 500]
            marks = ",".join("?" * len(chunk))
            found.update(
                r["url"] for r in self._q(f"SELECT url FROM articles WHERE url IN ({marks})", chunk)
            )
            found.update(
                r["orig_url"]
                for r in self._q(
                    f"SELECT orig_url FROM articles WHERE orig_url IN ({marks})", chunk
                )
            )
        return found

    def known_guids(self, guids: Iterable[str]) -> set[str]:
        guids = [g for g in guids if g]
        found: set[str] = set()
        for i in range(0, len(guids), 500):
            chunk = guids[i : i + 500]
            marks = ",".join("?" * len(chunk))
            rows = self._q(f"SELECT guid FROM articles WHERE guid IN ({marks})", chunk)
            found.update(r["guid"] for r in rows)
        return found

    def add_article(
        self,
        *,
        url: str,
        title: str,
        source: str,
        fetched: float,
        ts: float,
        orig_url: str | None = None,
        link: str | None = None,
        guid: str | None = None,
        publisher: str | None = None,
        summary: str | None = None,
        text: str | None = None,
        lang: str | None = None,
        published: float | None = None,
        dup_of: int | None = None,
        minhash: bytes | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int | None:
        """Insert one article; ``None`` when its canonical URL is already stored."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO articles (url, orig_url, link, guid, source, publisher, "
                "title, summary, text, lang, published, fetched, ts, dup_of, minhash, extra) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    url, orig_url, link, guid, source, publisher, title, summary, text, lang,
                    published, fetched, ts, dup_of, minhash,
                    json.dumps(extra, ensure_ascii=False) if extra else None,
                ),
            )
            if cur.rowcount == 0:
                return None
            article_id = int(cur.lastrowid)
            if self.has_fts:
                body = "\n".join(p for p in (summary or "", (text or "")[:20000]) if p)
                self._conn.execute(
                    "INSERT INTO articles_fts(rowid, title, body) VALUES (?, ?, ?)",
                    (article_id, title, body),
                )
            return article_id

    def get(self, article_id: int) -> Article | None:
        rows = self._q(f"SELECT {_COLS} FROM articles WHERE id = ?", (article_id,))
        return Article.from_row(rows[0]) if rows else None

    def articles(self, ids: Iterable[int]) -> list[Article]:
        ids = list(ids)
        out: list[Article] = []
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            marks = ",".join("?" * len(chunk))
            out.extend(
                Article.from_row(r)
                for r in self._q(f"SELECT {_COLS} FROM articles WHERE id IN ({marks})", chunk)
            )
        order = {aid: n for n, aid in enumerate(ids)}
        out.sort(key=lambda a: order.get(a.id, 0))
        return out

    def articles_between(
        self,
        since: float | None = None,
        until: float | None = None,
        *,
        lang: str | None = None,
        include_dups: bool = True,
        limit: int | None = None,
    ) -> list[Article]:
        sql = f"SELECT {_COLS} FROM articles WHERE 1=1"
        params: list[Any] = []
        if since is not None:
            sql += " AND ts >= ?"
            params.append(since)
        if until is not None:
            sql += " AND ts < ?"
            params.append(until)
        if lang:
            sql += " AND lang = ?"
            params.append(lang)
        if not include_dups:
            sql += " AND dup_of IS NULL"
        sql += " ORDER BY ts DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [Article.from_row(r) for r in self._q(sql, params)]

    def recent_minhashes(self, since: float) -> list[tuple[int, bytes]]:
        return [
            (r["id"], r["minhash"])
            for r in self._q(
                "SELECT id, minhash FROM articles WHERE ts >= ? AND minhash IS NOT NULL "
                "AND dup_of IS NULL",
                (since,),
            )
        ]

    def set_embedding(self, article_id: int, vec: np.ndarray, model: str) -> None:
        self._x(
            "UPDATE articles SET embedding = ?, embed_model = ? WHERE id = ?",
            (vec_to_blob(vec), model, article_id),
        )

    def embeddings(
        self,
        *,
        model: str,
        since: float | None = None,
        until: float | None = None,
        lang: str | None = None,
        include_dups: bool = False,
    ) -> tuple[list[int], np.ndarray]:
        sql = "SELECT id, embedding FROM articles WHERE embed_model = ? AND embedding IS NOT NULL"
        params: list[Any] = [model]
        if since is not None:
            sql += " AND ts >= ?"
            params.append(since)
        if until is not None:
            sql += " AND ts < ?"
            params.append(until)
        if lang:
            sql += " AND lang = ?"
            params.append(lang)
        if not include_dups:
            sql += " AND dup_of IS NULL"
        rows = self._q(sql, params)
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        ids = [r["id"] for r in rows]
        matrix = np.vstack([blob_to_vec(r["embedding"]) for r in rows])
        return ids, matrix

    def embedding_of(self, article_id: int) -> tuple[np.ndarray | None, str | None]:
        rows = self._q("SELECT embedding, embed_model FROM articles WHERE id = ?", (article_id,))
        if not rows:
            return None, None
        return blob_to_vec(rows[0]["embedding"]), rows[0]["embed_model"]

    def needs_embedding(self, *, model: str, since: float, limit: int) -> list[Article]:
        rows = self._q(
            f"SELECT {_COLS} FROM articles WHERE ts >= ? AND dup_of IS NULL AND "
            "(embedding IS NULL OR embed_model IS NOT ?) ORDER BY ts DESC LIMIT ?",
            (since, model, int(limit)),
        )
        return [Article.from_row(r) for r in rows]

    def set_cluster(self, article_ids: Iterable[int], cluster_id: int | None) -> None:
        ids = list(article_ids)
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            marks = ",".join("?" * len(chunk))
            self._x(
                f"UPDATE articles SET cluster_id = ? WHERE id IN ({marks})", [cluster_id, *chunk]
            )

    def dups_of(self, article_ids: Iterable[int]) -> list[tuple[int, int]]:
        ids = list(article_ids)
        out: list[tuple[int, int]] = []
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            marks = ",".join("?" * len(chunk))
            out.extend(
                (r["id"], r["dup_of"])
                for r in self._q(
                    f"SELECT id, dup_of FROM articles WHERE dup_of IN ({marks})", chunk
                )
            )
        return out

    def keyword_search(
        self,
        match: str,
        *,
        since: float | None = None,
        until: float | None = None,
        lang: str | None = None,
        limit: int = 50,
    ) -> list[tuple[int, float]]:
        """FTS5 ``MATCH`` → ``[(article_id, bm25)]`` (lower bm25 is better)."""
        if not self.has_fts or not match:
            return []
        sql = (
            "SELECT a.id AS id, bm25(articles_fts, 5.0, 1.0) AS rank FROM articles_fts "
            "JOIN articles a ON a.id = articles_fts.rowid "
            "WHERE articles_fts MATCH ? AND a.dup_of IS NULL"
        )
        params: list[Any] = [match]
        if since is not None:
            sql += " AND a.ts >= ?"
            params.append(since)
        if until is not None:
            sql += " AND a.ts < ?"
            params.append(until)
        if lang:
            sql += " AND a.lang = ?"
            params.append(lang)
        sql += " ORDER BY rank LIMIT ?"
        params.append(int(limit))
        try:
            return [(r["id"], float(r["rank"])) for r in self._q(sql, params)]
        except sqlite3.OperationalError:  # malformed MATCH expression
            return []

    def like_search(
        self, terms: list[str], *, since: float | None, lang: str | None, limit: int
    ) -> list[int]:
        """Fallback keyword search without FTS5."""
        if not terms:
            return []
        sql = "SELECT id FROM articles WHERE dup_of IS NULL"
        params: list[Any] = []
        for term in terms:
            sql += " AND (lower(title) LIKE ? OR lower(coalesce(summary, '')) LIKE ?)"
            params += [f"%{term.lower()}%"] * 2
        if since is not None:
            sql += " AND ts >= ?"
            params.append(since)
        if lang:
            sql += " AND lang = ?"
            params.append(lang)
        sql += " ORDER BY ts DESC LIMIT ?"
        params.append(int(limit))
        return [r["id"] for r in self._q(sql, params)]

    def prune(self, older_than: float) -> int:
        with self.transaction():
            ids = [r["id"] for r in self._conn.execute(
                "SELECT id FROM articles WHERE ts < ?", (older_than,)
            ).fetchall()]
            if not ids:
                return 0
            for i in range(0, len(ids), 500):
                chunk = ids[i : i + 500]
                marks = ",".join("?" * len(chunk))
                self._conn.execute(f"DELETE FROM articles WHERE id IN ({marks})", chunk)
                if self.has_fts:
                    self._conn.execute(f"DELETE FROM articles_fts WHERE rowid IN ({marks})", chunk)
                self._conn.execute(f"DELETE FROM alerts WHERE article_id IN ({marks})", chunk)
            self._conn.execute(
                "DELETE FROM clusters WHERE id NOT IN "
                "(SELECT DISTINCT cluster_id FROM articles WHERE cluster_id IS NOT NULL)"
            )
            return len(ids)

    # ── clusters ──────────────────────────────────────────────────────

    def create_cluster(
        self,
        *,
        title: str,
        centroid: np.ndarray | None,
        model: str | None,
        ts: float,
        size: int = 1,
    ) -> int:
        now = time.time()
        cur = self._x(
            "INSERT INTO clusters (title, centroid, embed_model, size, first_ts, last_ts, "
            "created, updated) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                title,
                vec_to_blob(centroid) if centroid is not None else None,
                model,
                size,
                ts,
                ts,
                now,
                now,
            ),
        )
        return int(cur.lastrowid)

    def update_cluster(
        self,
        cluster_id: int,
        *,
        centroid: np.ndarray | None = None,
        model: str | None = None,
        size: int | None = None,
        first_ts: float | None = None,
        last_ts: float | None = None,
        title: str | None = None,
    ) -> None:
        sets: list[str] = ["updated = ?"]
        params: list[Any] = [time.time()]
        if centroid is not None:
            sets.append("centroid = ?")
            params.append(vec_to_blob(centroid))
        if model is not None:
            sets.append("embed_model = ?")
            params.append(model)
        for name, value in (("size", size), ("first_ts", first_ts), ("last_ts", last_ts),
                            ("title", title)):
            if value is not None:
                sets.append(f"{name} = ?")
                params.append(value)
        params.append(cluster_id)
        self._x(f"UPDATE clusters SET {', '.join(sets)} WHERE id = ?", params)

    def delete_clusters(self, ids: Iterable[int]) -> None:
        ids = list(ids)
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            marks = ",".join("?" * len(chunk))
            self._x(f"DELETE FROM clusters WHERE id IN ({marks})", chunk)

    def cluster(self, cluster_id: int) -> Cluster | None:
        rows = self._q("SELECT * FROM clusters WHERE id = ?", (cluster_id,))
        return self._cluster_from_row(rows[0]) if rows else None

    @staticmethod
    def _cluster_from_row(row: sqlite3.Row) -> Cluster:
        return Cluster(
            id=row["id"],
            title=row["title"] or "",
            size=int(row["size"] or 0),
            first_ts=row["first_ts"],
            last_ts=row["last_ts"],
            centroid=blob_to_vec(row["centroid"]),
            embed_model=row["embed_model"],
        )

    def open_clusters(self, *, since: float, model: str) -> list[Cluster]:
        rows = self._q(
            "SELECT * FROM clusters WHERE last_ts >= ? AND embed_model = ? "
            "AND centroid IS NOT NULL",
            (since, model),
        )
        return [self._cluster_from_row(r) for r in rows]

    def cluster_members(self, cluster_ids: Iterable[int]) -> dict[int, list[int]]:
        ids = list(cluster_ids)
        out: dict[int, list[int]] = {cid: [] for cid in ids}
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            marks = ",".join("?" * len(chunk))
            for r in self._q(
                f"SELECT id, cluster_id FROM articles WHERE cluster_id IN ({marks}) ORDER BY ts",
                chunk,
            ):
                out[r["cluster_id"]].append(r["id"])
        return out

    def refresh_cluster_stats(self, cluster_ids: Iterable[int]) -> None:
        """Recompute size / time span / centroid of clusters from their members."""
        ids = sorted(set(cluster_ids))
        if not ids:
            return
        empty: list[int] = []
        for cid in ids:
            rows = self._q(
                "SELECT ts, embedding, embed_model, dup_of FROM articles WHERE cluster_id = ?",
                (cid,),
            )
            if not rows:
                empty.append(cid)
                continue
            vecs: dict[str, list[np.ndarray]] = {}
            for r in rows:
                vec = blob_to_vec(r["embedding"])
                if vec is not None and r["dup_of"] is None:
                    vecs.setdefault(r["embed_model"], []).append(vec)
            centroid = None
            model = None
            if vecs:
                model, members = max(vecs.items(), key=lambda kv: len(kv[1]))
                mean = np.mean(np.vstack(members), axis=0)
                norm = float(np.linalg.norm(mean)) or 1.0
                centroid = (mean / norm).astype(np.float32)
            stamps = [r["ts"] for r in rows]
            self.update_cluster(
                cid,
                centroid=centroid,
                model=model,
                size=len(rows),
                first_ts=min(stamps),
                last_ts=max(stamps),
            )
        self.delete_clusters(empty)

    def clusters_between(self, since: float, until: float) -> dict[int, list[Article]]:
        """Clusters with at least one article in ``[since, until)`` → their in-window articles."""
        rows = self._q(
            f"SELECT {_COLS} FROM articles WHERE ts >= ? AND ts < ? AND cluster_id IS NOT NULL "
            "ORDER BY ts DESC",
            (since, until),
        )
        out: dict[int, list[Article]] = {}
        for r in rows:
            article = Article.from_row(r)
            out.setdefault(article.cluster_id, []).append(article)  # type: ignore[arg-type]
        return out

    def cluster_titles(self, ids: Iterable[int]) -> dict[int, str]:
        ids = list(ids)
        out: dict[int, str] = {}
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            marks = ",".join("?" * len(chunk))
            for r in self._q(f"SELECT id, title FROM clusters WHERE id IN ({marks})", chunk):
                out[r["id"]] = r["title"] or ""
        return out

    def cluster_centroids(self, ids: Iterable[int]) -> dict[int, tuple[np.ndarray, str]]:
        ids = list(ids)
        out: dict[int, tuple[np.ndarray, str]] = {}
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            marks = ",".join("?" * len(chunk))
            for r in self._q(
                f"SELECT id, centroid, embed_model FROM clusters WHERE id IN ({marks}) "
                "AND centroid IS NOT NULL",
                chunk,
            ):
                vec = blob_to_vec(r["centroid"])
                if vec is not None:
                    out[r["id"]] = (vec, r["embed_model"])
        return out

    # ── feeds / alerts / topics ───────────────────────────────────────

    def feed_state(self, url: str) -> dict[str, Any]:
        rows = self._q("SELECT * FROM feeds WHERE url = ?", (url,))
        return dict(rows[0]) if rows else {}

    def save_feed_state(
        self,
        url: str,
        *,
        source: str,
        status: str,
        etag: str | None = None,
        last_modified: str | None = None,
        new_items: int = 0,
        error: str | None = None,
        keep_validators: bool = False,
    ) -> None:
        now = time.time()
        previous = self.feed_state(url)
        if keep_validators:
            etag = etag or previous.get("etag")
            last_modified = last_modified or previous.get("last_modified")
        ok = error is None
        self._x(
            "INSERT INTO feeds (url, source, etag, last_modified, last_fetch, last_ok, "
            "last_status, new_items, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(url) DO UPDATE SET source = excluded.source, etag = excluded.etag, "
            "last_modified = excluded.last_modified, last_fetch = excluded.last_fetch, "
            "last_ok = coalesce(excluded.last_ok, feeds.last_ok), "
            "last_status = excluded.last_status, new_items = excluded.new_items, "
            "error = excluded.error",
            (url, source, etag, last_modified, now, now if ok else None, status, new_items, error),
        )

    def feeds(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._q("SELECT * FROM feeds ORDER BY source")]

    def mark_alerted(self, article_id: int, topic: str) -> bool:
        """Record an alert; False when this pair was already notified."""
        cur = self._x(
            "INSERT OR IGNORE INTO alerts (article_id, topic, sent) VALUES (?, ?, ?)",
            (article_id, topic, time.time()),
        )
        return cur.rowcount > 0

    def story_alerted(self, article_id: int, topic: str) -> bool:
        """True when another article of this one's story was already notified."""
        rows = self._q(
            "SELECT 1 FROM alerts JOIN articles a ON a.id = alerts.article_id "
            "WHERE alerts.topic = ? AND alerts.article_id != ? AND a.cluster_id = "
            "(SELECT cluster_id FROM articles WHERE id = ?) LIMIT 1",
            (topic, article_id, article_id),
        )
        return bool(rows)

    def topic_vector(self, name: str, text: str, model: str) -> np.ndarray | None:
        rows = self._q(
            "SELECT vector FROM topic_vectors WHERE name = ? AND text = ? AND model = ?",
            (name, text, model),
        )
        return blob_to_vec(rows[0]["vector"]) if rows else None

    def topic_vectors(self, model: str | None = None) -> dict[str, tuple[np.ndarray, str, str]]:
        sql = "SELECT name, text, model, vector FROM topic_vectors"
        params: tuple[Any, ...] = ()
        if model:
            sql += " WHERE model = ?"
            params = (model,)
        return {
            r["name"]: (blob_to_vec(r["vector"]), r["text"], r["model"])  # type: ignore[misc]
            for r in self._q(sql, params)
        }

    def save_topic_vector(self, name: str, text: str, model: str, vec: np.ndarray) -> None:
        self._x(
            "INSERT OR REPLACE INTO topic_vectors (name, text, model, vector) VALUES (?, ?, ?, ?)",
            (name, text, model, vec_to_blob(vec)),
        )

    def meta_get(self, key: str) -> str | None:
        rows = self._q("SELECT value FROM meta WHERE key = ?", (key,))
        return rows[0]["value"] if rows else None

    def meta_set(self, key: str, value: str) -> None:
        self._x("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))

    # ── stats ─────────────────────────────────────────────────────────

    def stats(self, *, since: float | None = None) -> dict[str, Any]:
        since = since if since is not None else time.time() - 86400
        row = self._q(
            "SELECT count(*) AS n, sum(dup_of IS NOT NULL) AS dups, "
            "sum(embedding IS NOT NULL) AS embedded, min(ts) AS oldest, max(ts) AS newest "
            "FROM articles"
        )[0]
        recent = self._q(
            "SELECT count(*) AS n, count(DISTINCT cluster_id) AS clusters FROM articles "
            "WHERE ts >= ?",
            (since,),
        )[0]
        models = [
            {"model": r["embed_model"], "articles": r["n"]}
            for r in self._q(
                "SELECT embed_model, count(*) AS n FROM articles WHERE embed_model IS NOT NULL "
                "GROUP BY embed_model ORDER BY n DESC"
            )
        ]
        return {
            "articles": int(row["n"] or 0),
            "wire_copies": int(row["dups"] or 0),
            "embedded": int(row["embedded"] or 0),
            "oldest": row["oldest"],
            "newest": row["newest"],
            "last_24h": {
                "articles": int(recent["n"] or 0),
                "clusters": int(recent["clusters"] or 0),
            },
            "clusters": int(self._q("SELECT count(*) AS n FROM clusters")[0]["n"] or 0),
            "embedding_models": models,
        }


__all__ = ["Article", "Cluster", "NewsStore", "blob_to_vec", "vec_to_blob"]
