from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import sqlite3
import stat
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Protocol


DEFAULT_EXCLUDES = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "target",
    "node_modules",
    "dist",
    "build",
    ".codeagents",
}

INDEX_DIR = ".codeagents"
INDEX_DB = "index.sqlite3"

# Code chunking parameters (Phase 1 RAG):
#   * 20 lines per chunk, overlap of 4 lines.
#   * AST nodes longer than this are split into windows so the embedder
#     gets uniform-sized context instead of 500-line monsters.
CHUNK_LINES = 20
CHUNK_OVERLAP = 4

# Try to load sqlite-vec at module import; fall back to JSON-vector cosine
# similarity if the extension isn't available (e.g. on systems where the
# wheel didn't ship a binary). When loaded, semantic search runs as
# ``vec_chunks MATCH ?`` k-NN inside SQLite, ~10–100x faster than the
# Python loop on workspaces with thousands of chunks.
try:
    import sqlite_vec  # type: ignore

    _SQLITE_VEC_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised on systems without the wheel
    sqlite_vec = None  # type: ignore[assignment]
    _SQLITE_VEC_AVAILABLE = False


def _maybe_load_vec(conn: sqlite3.Connection) -> bool:
    """Attempt to load the ``sqlite-vec`` extension into ``conn``.

    Returns ``True`` when ``vec0`` is available afterwards. Failures are
    swallowed so callers can transparently fall back to the JSON-vector
    cosine path.
    """

    if not _SQLITE_VEC_AVAILABLE:
        return False
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)  # type: ignore[union-attr]
        conn.enable_load_extension(False)
        return True
    except (sqlite3.OperationalError, AttributeError):
        return False


@dataclass(frozen=True)
class FileRecord:
    path: str
    language: str
    size_bytes: int
    sha256: str
    mtime_ns: int = 0


@dataclass(frozen=True)
class WorkspaceIndex:
    root: str
    files: list[FileRecord]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


@dataclass(frozen=True)
class SymbolRecord:
    path: str
    name: str
    kind: str
    line: int
    end_line: int
    parent: str = ""


@dataclass(frozen=True)
class ChunkRecord:
    id: str
    path: str
    kind: str
    start_line: int
    end_line: int
    content_hash: str
    text: str
    preview: str


@dataclass(frozen=True)
class SearchResult:
    path: str
    kind: str
    score: float
    start_line: int = 0
    end_line: int = 0
    name: str = ""
    preview: str = ""


class EmbeddingClient(Protocol):
    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        ...


class WorkspaceIndexer:
    def __init__(
        self,
        root: Path,
        *,
        db_path: Path | None = None,
        max_file_bytes: int = 1_000_000,
    ) -> None:
        self.root = root.resolve()
        self.db_path = db_path or self.root / INDEX_DIR / INDEX_DB
        self.max_file_bytes = max_file_bytes
        self.ignore_rules = IgnoreRules.from_workspace(self.root)

    def build(
        self,
        *,
        embeddings: bool = False,
        embedding_client: EmbeddingClient | None = None,
        embedding_model: str | None = None,
    ) -> WorkspaceIndex:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            _init_db(conn)
            conn.execute("BEGIN IMMEDIATE")
            records = self._refresh_files(conn)
            if embeddings and embedding_client is not None:
                from codeagents.core.runtime.model_usage import BackgroundEmbeddingDeferred

                try:
                    self._embed_missing(conn, embedding_client=embedding_client, model=embedding_model)
                except BackgroundEmbeddingDeferred:
                    pass
            conn.commit()
        return WorkspaceIndex(root=str(self.root), files=records)

    def summary(self, *, limit_dirs: int = 12) -> dict[str, object]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            _init_db(conn)
            total_files = conn.execute("select count(*) from files").fetchone()[0]
            total_symbols = conn.execute("select count(*) from symbols").fetchone()[0]
            total_chunks = conn.execute("select count(*) from chunks").fetchone()[0]
            embedded_chunks = conn.execute("select count(*) from embeddings").fetchone()[0]
            languages = {
                row["language"]: row["count"]
                for row in conn.execute(
                    "select language, count(*) as count from files group by language order by count desc"
                )
            }
            dirs: dict[str, int] = {}
            for row in conn.execute("select path from files"):
                top = str(row["path"]).split("/", 1)[0]
                dirs[top] = dirs.get(top, 0) + 1
            top_dirs = dict(sorted(dirs.items(), key=lambda item: (-item[1], item[0]))[:limit_dirs])
        return {
            "root": str(self.root),
            "files": total_files,
            "symbols": total_symbols,
            "chunks": total_chunks,
            "embedded_chunks": embedded_chunks,
            "languages": languages,
            "top_dirs": top_dirs,
        }

    def search(
        self,
        query: str,
        *,
        semantic: bool = False,
        embedding_client: EmbeddingClient | None = None,
        embedding_model: str | None = None,
        limit: int = 10,
    ) -> list[SearchResult]:
        query = query.strip()
        if not query:
            return []
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path, timeout=30) as conn:
            conn.row_factory = sqlite3.Row
            _init_db(conn)
            # New or previously empty index. Concurrent first requests share
            # the completed transaction and later searches only read it.
            if conn.execute("select 1 from files limit 1").fetchone() is None:
                conn.execute("BEGIN IMMEDIATE")
                if conn.execute("select 1 from files limit 1").fetchone() is None:
                    self._refresh_files(conn)
                conn.commit()
            results = self._symbol_search(conn, query, limit=limit)
            results.extend(self._chunk_lexical_search(conn, query, limit=limit))
            if semantic and embedding_client is not None:
                results.extend(
                    self._semantic_search(
                        conn,
                        query,
                        embedding_client=embedding_client,
                        model=embedding_model,
                        limit=limit,
                    )
                )
        return _dedupe_results(sorted(results, key=lambda item: item.score, reverse=True))[:limit]

    def _refresh_files(self, conn: sqlite3.Connection) -> list[FileRecord]:
        previous = {
            row[0]: FileRecord(*row)
            for row in conn.execute("select path, language, size_bytes, sha256, mtime_ns from files")
        }
        fingerprints = dict(conn.execute("select path, stamp from file_fingerprints"))
        seen: set[str] = set()
        records: list[FileRecord] = []
        root_fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for path in sorted(self._candidate_paths()):
                rel = path.relative_to(self.root).as_posix()
                try:
                    target = path.resolve(strict=True)
                    if not target.is_relative_to(self.root) or target == self.root:
                        continue
                    info = target.stat()
                    if not stat.S_ISREG(info.st_mode) or info.st_size > self.max_file_bytes:
                        continue
                    stamp = _file_stamp(info)
                    old = previous.get(rel)
                    if fingerprints.get(rel) == stamp:
                        seen.add(rel)
                        if old is not None:
                            records.append(old)
                        continue
                    content = _read_snapshot(root_fd, target.relative_to(self.root), info)
                    if (
                        content is None
                        or path.resolve(strict=True) != target
                        or _file_stamp(target.stat()) != stamp
                    ):
                        continue
                except (OSError, RuntimeError):
                    # Gone, inaccessible, replaced during the read, or a symlink loop.
                    continue

                seen.add(rel)
                conn.execute(
                    "insert or replace into file_fingerprints(path, stamp) values (?, ?)",
                    (rel, stamp),
                )
                text = _decode_text(content)
                if text is None:
                    continue
                record = FileRecord(
                    path=rel,
                    language=_language_for(path),
                    size_bytes=info.st_size,
                    sha256=hashlib.sha256(content).hexdigest(),
                    mtime_ns=info.st_mtime_ns,
                )
                if record != old:
                    self._upsert_file(conn, record)
                    self._replace_file_details(conn, record, text)
                records.append(record)
        finally:
            os.close(root_fd)

        current = {record.path for record in records}
        conn.executemany("delete from files where path = ?", ((path,) for path in previous.keys() - current))
        conn.executemany(
            "delete from file_fingerprints where path = ?",
            ((path,) for path in fingerprints.keys() - seen),
        )
        return sorted(records, key=lambda record: record.path)

    def _candidate_paths(self) -> Iterator[Path]:
        # A negated ignore rule can re-include a descendant. Only prune
        # user-ignored trees when no such exception is present.
        allow_reinclude = any(p.startswith("!") for p in self.ignore_rules.patterns)
        for directory, dirs, names in os.walk(self.root):
            base = Path(directory)
            dirs[:] = [
                name for name in dirs if name not in DEFAULT_EXCLUDES
                and (allow_reinclude or not self.ignore_rules.ignores(base / name))
            ]
            for name in names:
                path = base / name
                if name in DEFAULT_EXCLUDES or self.ignore_rules.ignores(path):
                    continue
                yield path

    def _upsert_file(self, conn: sqlite3.Connection, record: FileRecord) -> None:
        conn.execute(
            """
            insert into files(path, language, size_bytes, mtime_ns, sha256, indexed_at)
            values (?, ?, ?, ?, ?, ?)
            on conflict(path) do update set
              language = excluded.language,
              size_bytes = excluded.size_bytes,
              mtime_ns = excluded.mtime_ns,
              sha256 = excluded.sha256,
              indexed_at = excluded.indexed_at
            """,
            (record.path, record.language, record.size_bytes, record.mtime_ns, record.sha256, time.time()),
        )

    def _replace_file_details(self, conn: sqlite3.Connection, record: FileRecord, text: str) -> None:
        conn.execute("delete from symbols where path = ?", (record.path,))
        conn.execute("delete from chunks where path = ?", (record.path,))
        path = self.root / record.path
        for symbol in extract_symbols(path, text=text, root=self.root):
            conn.execute(
                """
                insert into symbols(path, name, kind, line, end_line, parent)
                values (?, ?, ?, ?, ?, ?)
                """,
                (symbol.path, symbol.name, symbol.kind, symbol.line, symbol.end_line, symbol.parent),
            )
        for chunk in build_chunks(path, text=text, root=self.root):
            conn.execute(
                """
                insert into chunks(id, path, kind, start_line, end_line, content_hash, text, preview)
                values (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk.id,
                    chunk.path,
                    chunk.kind,
                    chunk.start_line,
                    chunk.end_line,
                    chunk.content_hash,
                    chunk.text,
                    chunk.preview,
                ),
            )

    def _embed_missing(
        self,
        conn: sqlite3.Connection,
        *,
        embedding_client: EmbeddingClient,
        model: str | None,
    ) -> None:
        """Embed chunks without a vector for ``model``.

        Switching ``[runtime].embedding_model`` rebuilds the vectors: those of
        other models are dropped, and so are this model's vectors of another
        size (a re-pulled model under the same name); ``vec_chunks`` is
        recreated with the new dimensions.
        """
        model_key = model or ""
        conn.execute("delete from embeddings where model != ?", (model_key,))
        rows = _missing_chunks(conn, model_key)
        batch_size = 32
        has_vec: bool | None = None  # decided once the dimensions are known
        i = 0
        while i < len(rows):
            batch = rows[i : i + batch_size]
            vectors = embedding_client.embed([row[1] for row in batch], model=model)
            if has_vec is None and vectors:
                dims = len(vectors[0])
                # Same model name, other size: those vectors are stale too.
                stale = list(
                    conn.execute(
                        """
                        select c.id, c.text from embeddings e join chunks c on c.id = e.chunk_id
                        where e.model = ? and e.dimensions != ?
                        """,
                        (model_key, dims),
                    )
                )
                if stale:
                    conn.execute(
                        "delete from embeddings where model = ? and dimensions != ?",
                        (model_key, dims),
                    )
                    rows.extend(stale)
                has_vec = _ensure_vec_table(conn, model_key, dims)
            for row, vector in zip(batch, vectors, strict=True):
                conn.execute(
                    """
                    insert or replace into embeddings(chunk_id, model, dimensions, vector_json)
                    values (?, ?, ?, ?)
                    """,
                    (row[0], model_key, len(vector), json.dumps(vector, separators=(",", ":"))),
                )
                if has_vec:
                    try:
                        conn.execute(
                            "insert or replace into vec_chunks(chunk_id, embedding) values (?, ?)",
                            (row[0], _pack(vector)),
                        )
                    except sqlite3.OperationalError:
                        has_vec = False
            i += len(batch)

    def _symbol_search(
        self, conn: sqlite3.Connection, query: str, *, limit: int
    ) -> list[SearchResult]:
        pattern = f"%{query}%"
        rows = conn.execute(
            """
            select path, name, kind, line, end_line
            from symbols
            where name like ? or path like ?
            order by case when name = ? then 0 else 1 end, path, line
            limit ?
            """,
            (pattern, pattern, query, limit),
        )
        return [
            SearchResult(
                path=row["path"],
                name=row["name"],
                kind=row["kind"],
                score=1.0 if row["name"] == query else 0.75,
                start_line=row["line"],
                end_line=row["end_line"],
                preview=f"{row['kind']} {row['name']}",
            )
            for row in rows
        ]

    def _chunk_lexical_search(
        self, conn: sqlite3.Connection, query: str, *, limit: int
    ) -> list[SearchResult]:
        pattern = f"%{query}%"
        exact_rows = conn.execute(
            """
            select path, kind, start_line, end_line, preview
            from chunks
            where text like ? or path like ?
            order by path, start_line
            limit ?
            """,
            (pattern, pattern, limit),
        )
        results = [
            SearchResult(
                path=row["path"],
                kind=row["kind"],
                score=0.6,
                start_line=row["start_line"],
                end_line=row["end_line"],
                preview=row["preview"],
            )
            for row in exact_rows
        ]
        tokens = [token.lower() for token in query.split() if len(token) >= 3]
        if len(results) >= limit or not tokens:
            return results
        rows = conn.execute(
            "select path, kind, start_line, end_line, preview, text from chunks order by path, start_line"
        )
        for row in rows:
            haystack = f"{row['path']}\n{row['preview']}\n{row['text']}".lower()
            matched = sum(1 for token in tokens if token in haystack)
            if matched == 0:
                continue
            results.append(
                SearchResult(
                    path=row["path"],
                    kind=row["kind"],
                    score=0.35 + (matched / len(tokens)) * 0.2,
                    start_line=row["start_line"],
                    end_line=row["end_line"],
                    preview=row["preview"],
                )
            )
        return sorted(results, key=lambda item: item.score, reverse=True)[:limit]

    def _semantic_search(
        self,
        conn: sqlite3.Connection,
        query: str,
        *,
        embedding_client: EmbeddingClient,
        model: str | None,
        limit: int,
    ) -> list[SearchResult]:
        if conn.execute("select 1 from embeddings where model = ? limit 1", (model or "",)).fetchone() is None:
            return []
        query_vector = embedding_client.embed([query], model=model)[0]
        # Only vectors of this model and size compare. The model now answers
        # with another size (re-pulled under the same name): drop the stale
        # vectors so the next build re-embeds them.
        stale = conn.execute(
            "delete from embeddings where model = ? and dimensions != ?",
            (model or "", len(query_vector)),
        ).rowcount
        if stale:
            conn.commit()
        rows = conn.execute(
            """
            select c.path, c.kind, c.start_line, c.end_line, c.preview, e.vector_json
            from embeddings e
            join chunks c on c.id = e.chunk_id
            where e.model = ? and e.dimensions = ?
            """,
            (model or "", len(query_vector)),
        )
        scored: list[SearchResult] = []
        for row in rows:
            vector = json.loads(row["vector_json"])
            score = cosine_similarity(query_vector, vector)
            scored.append(
                SearchResult(
                    path=row["path"],
                    kind=row["kind"],
                    score=score,
                    start_line=row["start_line"],
                    end_line=row["end_line"],
                    preview=row["preview"],
                )
            )
        return sorted(scored, key=lambda item: item.score, reverse=True)[:limit]


class IgnoreRules:
    def __init__(self, root: Path, patterns: list[str]) -> None:
        self.root = root
        self.patterns = patterns

    @classmethod
    def from_workspace(cls, root: Path) -> "IgnoreRules":
        patterns: list[str] = []
        # ``.codeagentsignore`` is the project-specific override that takes
        # precedence over the user's ``.gitignore`` when listed last.
        for name in (".gitignore", ".cursorignore", ".codeagentsignore"):
            path = root / name
            try:
                target = path.resolve(strict=True)
                if not target.is_relative_to(root) or target == root:
                    continue
                info = target.stat()
                if not stat.S_ISREG(info.st_mode):
                    continue
                root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                try:
                    content = _read_snapshot(root_fd, target.relative_to(root), info)
                finally:
                    os.close(root_fd)
            except (OSError, RuntimeError):
                continue
            if content is None:
                continue
            for raw in content.decode("utf-8", errors="replace").splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                patterns.append(line)
        return cls(root, patterns)

    def ignores(self, path: Path) -> bool:
        rel = path.relative_to(self.root).as_posix()
        ignored = False
        for pattern in self.patterns:
            negated = pattern.startswith("!")
            clean = pattern[1:] if negated else pattern
            if _matches_ignore(clean, rel):
                ignored = not negated
        return ignored


def build_index(
    root: Path,
    *,
    max_file_bytes: int = 1_000_000,
    embeddings: bool = False,
    embedding_client: EmbeddingClient | None = None,
    embedding_model: str | None = None,
) -> WorkspaceIndex:
    root = root.resolve()
    indexer = WorkspaceIndexer(root, max_file_bytes=max_file_bytes)
    return indexer.build(
        embeddings=embeddings,
        embedding_client=embedding_client,
        embedding_model=embedding_model,
    )


def search_index(
    root: Path,
    query: str,
    *,
    semantic: bool = False,
    embedding_client: EmbeddingClient | None = None,
    embedding_model: str | None = None,
    limit: int = 10,
) -> list[SearchResult]:
    return WorkspaceIndexer(root).search(
        query,
        semantic=semantic,
        embedding_client=embedding_client,
        embedding_model=embedding_model,
        limit=limit,
    )


def index_summary(root: Path) -> dict[str, object]:
    return WorkspaceIndexer(root).summary()


def extract_symbols(path: Path, *, text: str, root: Path | None = None) -> list[SymbolRecord]:
    if path.suffix.lower() != ".py":
        return []
    rel_path = str(path.relative_to(root)) if root else path.name
    records: list[SymbolRecord] = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return records

    def visit_body(body: list[ast.stmt], parent: str = "") -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                records.append(_symbol_from_node(rel_path, node.name, "class", node, parent))
                visit_body(node.body, parent=node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kind = "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
                records.append(_symbol_from_node(rel_path, node.name, kind, node, parent))
                visit_body(node.body, parent=node.name if not parent else f"{parent}.{node.name}")

    visit_body(tree.body)
    return records


def build_chunks(path: Path, *, text: str, root: Path) -> list[ChunkRecord]:
    """Slice ``text`` into ~20-line embedder-friendly chunks.

    For Python we walk the AST and split each function/class body into
    sliding 20-line windows (overlap 4) so semantic boundaries are
    preserved while chunks stay roughly uniform in size. Other file types
    use plain line windows with the same shape.
    """

    rel = str(path.relative_to(root))
    suffix = path.suffix.lower()
    if suffix == ".py":
        return _python_chunks(rel, text)
    kind = "markdown" if suffix in {".md", ".markdown"} else _language_for(path)
    return _line_chunks(rel, kind, text, max_lines=CHUNK_LINES, overlap=CHUNK_OVERLAP)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _init_db(conn: sqlite3.Connection) -> bool:
    """Initialise schema. Returns True when sqlite-vec is loaded into ``conn``."""

    has_vec = _maybe_load_vec(conn)
    conn.execute("pragma foreign_keys = on")
    conn.execute(
        """
        create table if not exists files (
          path text primary key,
          language text not null,
          size_bytes integer not null,
          mtime_ns integer not null,
          sha256 text not null,
          indexed_at real not null
        )
        """
    )
    conn.execute(
        """
        create table if not exists symbols (
          id integer primary key autoincrement,
          path text not null references files(path) on delete cascade,
          name text not null,
          kind text not null,
          line integer not null,
          end_line integer not null,
          parent text not null default ''
        )
        """
    )
    conn.execute("create index if not exists idx_symbols_name on symbols(name)")
    conn.execute("create index if not exists idx_symbols_path on symbols(path)")
    conn.execute(
        """
        create table if not exists chunks (
          id text primary key,
          path text not null references files(path) on delete cascade,
          kind text not null,
          start_line integer not null,
          end_line integer not null,
          content_hash text not null,
          text text not null,
          preview text not null
        )
        """
    )
    conn.execute("create index if not exists idx_chunks_path on chunks(path)")
    conn.execute(
        """
        create table if not exists embeddings (
          chunk_id text not null references chunks(id) on delete cascade,
          model text not null,
          dimensions integer not null,
          vector_json text not null,
          primary key(chunk_id, model)
        )
        """
    )
    # Legacy rows have no fingerprint and are verified on the next refresh.
    # Keep fingerprints for binary files too, so they need only one probe per version.
    conn.execute(
        "create table if not exists file_fingerprints (path text primary key, stamp text not null)"
    )
    conn.execute("create table if not exists index_meta (key text primary key, value text not null)")
    # ``vec_chunks`` (the k-NN mirror) is created by _ensure_vec_table once
    # the embedding dimensions are known.
    return has_vec


def _missing_chunks(conn: sqlite3.Connection, model_key: str) -> list[tuple[str, str]]:
    return list(
        conn.execute(
            """
            select c.id, c.text
            from chunks c
            left join embeddings e on e.chunk_id = c.id and e.model = ?
            where e.chunk_id is null
            order by c.path, c.start_line
            """,
            (model_key,),
        )
    )


def _pack(vector: list[float]) -> bytes:
    import struct

    return struct.pack(f"{len(vector)}f", *vector)


def _ensure_vec_table(conn: sqlite3.Connection, model_key: str, dims: int) -> bool:
    """Mirror table for fast k-NN, sized for ``dims``.

    ``embeddings`` stays the source of truth (json) so queries still work
    without the extension; vec is an accelerator overlay populated
    alongside. A table made for another model or size (older indexes:
    ``float[768]`` for embeddinggemma) is dropped and refilled from
    ``embeddings``. False when sqlite-vec is unavailable.
    """
    try:
        loaded = bool(conn.execute("select vec_version()").fetchone())
    except sqlite3.OperationalError:
        return False
    if not loaded or dims <= 0:
        return False
    meta = dict(conn.execute("select key, value from index_meta").fetchall())
    exists = bool(
        conn.execute("select 1 from sqlite_master where name = 'vec_chunks'").fetchone()
    )
    if exists and meta.get("vec_model") == model_key and meta.get("vec_dimensions") == str(dims):
        return True
    try:
        conn.execute("drop table if exists vec_chunks")
        conn.execute(
            f"create virtual table vec_chunks using vec0(chunk_id text primary key, embedding float[{int(dims)}])"
        )
        for chunk_id, vector_json in conn.execute(
            "select chunk_id, vector_json from embeddings where model = ? and dimensions = ?",
            (model_key, dims),
        ).fetchall():
            conn.execute(
                "insert or replace into vec_chunks(chunk_id, embedding) values (?, ?)",
                (chunk_id, _pack(json.loads(vector_json))),
            )
    except sqlite3.OperationalError:
        # Some sqlite-vec builds reject the schema (older API) — just
        # disable the accelerator path.
        return False
    conn.executemany(
        "insert or replace into index_meta(key, value) values (?, ?)",
        [("vec_model", model_key), ("vec_dimensions", str(dims))],
    )
    return True


def _file_stamp(info: os.stat_result) -> str:
    return f"{info.st_dev}:{info.st_ino}:{info.st_ctime_ns}:{info.st_mtime_ns}:{info.st_size}"


def _read_snapshot(root_fd: int, target: Path, expected: os.stat_result) -> bytes | None:
    """Read a resolved target without following links swapped in after resolution."""
    directory_fd = os.dup(root_fd)
    try:
        for part in target.parts[:-1]:
            child_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory_fd)
            os.close(directory_fd)
            directory_fd = child_fd
        # Nonblocking open avoids hanging on a file replaced with a FIFO.
        fd = os.open(target.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            stamp = _file_stamp(expected)
            if not stat.S_ISREG(before.st_mode) or _file_stamp(before) != stamp:
                return None
            content = stream.read(expected.st_size + 1)
            if len(content) == expected.st_size and _file_stamp(os.fstat(stream.fileno())) == stamp:
                return content
            return None
    finally:
        os.close(directory_fd)


def _decode_text(content: bytes) -> str | None:
    if b"\x00" in content:
        return None
    try:
        # Match the universal-newline behaviour of Path.read_text.
        return content.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError:
        return None


def _language_for(path: Path) -> str:
    suffix = path.suffix.lower()
    return {
        ".py": "python",
        ".rs": "rust",
        ".md": "markdown",
        ".toml": "toml",
        ".json": "json",
        ".yaml": "yaml",
        ".yml": "yaml",
    }.get(suffix, "text")


def _matches_ignore(pattern: str, rel: str) -> bool:
    import fnmatch

    pattern = pattern.strip("/")
    if not pattern:
        return False
    if "/" in pattern:
        return fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(rel, f"{pattern}/**")
    return any(fnmatch.fnmatch(part, pattern) for part in rel.split("/"))


def _symbol_from_node(
    rel_path: str,
    name: str,
    kind: str,
    node: ast.AST,
    parent: str,
) -> SymbolRecord:
    line = getattr(node, "lineno", 1)
    end_line = getattr(node, "end_lineno", line)
    return SymbolRecord(
        path=rel_path,
        name=name,
        kind=kind,
        line=line,
        end_line=end_line,
        parent=parent,
    )


def _python_chunks(rel: str, text: str) -> list[ChunkRecord]:
    """Split a Python file along AST boundaries, then slice each node into 20-line windows."""

    lines = text.splitlines()
    chunks: list[ChunkRecord] = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return _line_chunks(rel, "python", text, max_lines=CHUNK_LINES, overlap=CHUNK_OVERLAP)
    nodes = [
        node for node in ast.walk(tree)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    for node in sorted(nodes, key=lambda item: getattr(item, "lineno", 0)):
        start = getattr(node, "lineno", 1)
        end = getattr(node, "end_lineno", start)
        kind = "class" if isinstance(node, ast.ClassDef) else "function"
        node_lines = lines[start - 1:end]
        # Slide a window over the node body so even a 200-line function is
        # broken into ~10 evenly-sized embeddings.
        step = max(1, CHUNK_LINES - CHUNK_OVERLAP)
        if len(node_lines) <= CHUNK_LINES:
            chunk_text = "\n".join(node_lines)
            chunks.append(_make_chunk(rel, kind, start, end, chunk_text))
            continue
        for offset in range(0, len(node_lines), step):
            window = node_lines[offset : offset + CHUNK_LINES]
            if not window:
                break
            wstart = start + offset
            wend = wstart + len(window) - 1
            chunks.append(_make_chunk(rel, kind, wstart, wend, "\n".join(window)))
            if offset + CHUNK_LINES >= len(node_lines):
                break
    if not chunks and text.strip():
        # Fall through to plain line windows for top-level scripts.
        return _line_chunks(rel, "module", text, max_lines=CHUNK_LINES, overlap=CHUNK_OVERLAP)

    seen_ids: set[str] = set()
    final_chunks: list[ChunkRecord] = []
    for chunk in chunks:
        if chunk.id not in seen_ids:
            seen_ids.add(chunk.id)
            final_chunks.append(chunk)
    return final_chunks


def _line_chunks(
    rel: str,
    kind: str,
    text: str,
    *,
    max_lines: int,
    overlap: int = 0,
) -> list[ChunkRecord]:
    """Slide a window of ``max_lines`` (with ``overlap`` lines of repeat) across ``text``."""

    lines = text.splitlines()
    if not lines:
        return []
    step = max(1, max_lines - overlap)
    chunks: list[ChunkRecord] = []
    for start in range(0, len(lines), step):
        selected = lines[start : start + max_lines]
        if not selected:
            break
        chunk_text = "\n".join(selected)
        chunks.append(_make_chunk(rel, kind, start + 1, start + len(selected), chunk_text))
        if start + max_lines >= len(lines):
            break
    return chunks


def _make_chunk(rel: str, kind: str, start_line: int, end_line: int, text: str) -> ChunkRecord:
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    chunk_id = hashlib.sha256(f"{rel}:{start_line}:{end_line}:{content_hash}".encode("utf-8")).hexdigest()
    preview = " ".join(line.strip() for line in text.splitlines() if line.strip())[:240]
    return ChunkRecord(
        id=chunk_id,
        path=rel,
        kind=kind,
        start_line=start_line,
        end_line=end_line,
        content_hash=content_hash,
        text=text,
        preview=preview,
    )


def _dedupe_results(results: list[SearchResult]) -> list[SearchResult]:
    seen: set[tuple[str, int, int, str, str]] = set()
    deduped: list[SearchResult] = []
    for result in results:
        key = (result.path, result.start_line, result.end_line, result.kind, result.name)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(result)
    return deduped
