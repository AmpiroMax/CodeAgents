from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from codeagents.rag import workspace_index
from codeagents.rag.workspace_index import (
    WorkspaceIndexer,
    build_index,
    index_summary,
    search_index,
)


class FakeEmbeddingClient:
    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            vectors.append([
                float(lowered.count("auth")),
                float(lowered.count("payment")),
                1.0,
            ])
        return vectors


def test_build_index_respects_ignore_and_persists(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
    (tmp_path / "ignored.py").write_text("def ignored():\n    pass\n", encoding="utf-8")
    (tmp_path / "keep.py").write_text("def keep():\n    return 1\n", encoding="utf-8")

    index = build_index(tmp_path)

    paths = {record.path for record in index.files}
    assert "keep.py" in paths
    assert "ignored.py" not in paths
    assert (tmp_path / ".codeagents" / "index.sqlite3").exists()


def test_build_index_updates_changed_files_and_symbols(tmp_path: Path) -> None:
    source = tmp_path / "service.py"
    source.write_text("class Service:\n    def run(self):\n        return 1\n", encoding="utf-8")

    build_index(tmp_path)
    summary = index_summary(tmp_path)
    assert summary["symbols"] == 2

    source.write_text(
        "class Service:\n    def run(self):\n        return 1\n\ndef helper():\n    return 2\n",
        encoding="utf-8",
    )
    build_index(tmp_path)

    results = search_index(tmp_path, "helper")
    assert any(result.name == "helper" and result.path == "service.py" for result in results)


def test_python_chunks_have_line_ranges(tmp_path: Path) -> None:
    source = tmp_path / "mod.py"
    source.write_text(
        "def first():\n    return 'first'\n\n"
        "async def second():\n    return 'second'\n",
        encoding="utf-8",
    )

    build_index(tmp_path)

    with sqlite3.connect(tmp_path / ".codeagents" / "index.sqlite3") as conn:
        rows = conn.execute(
            "select kind, start_line, end_line, preview from chunks order by start_line"
        ).fetchall()

    assert rows[0][0] == "function"
    assert rows[0][1] == 1
    assert rows[0][2] == 2
    assert rows[1][1] == 4
    assert "second" in rows[1][3]


def test_semantic_search_uses_fake_embeddings(tmp_path: Path) -> None:
    (tmp_path / "auth.py").write_text("def login():\n    return 'auth auth'\n", encoding="utf-8")
    (tmp_path / "billing.py").write_text(
        "def charge():\n    return 'payment payment'\n",
        encoding="utf-8",
    )

    indexer = WorkspaceIndexer(tmp_path)
    indexer.build(embeddings=True, embedding_client=FakeEmbeddingClient(), embedding_model="fake")

    results = search_index(
        tmp_path,
        "auth login",
        semantic=True,
        embedding_client=FakeEmbeddingClient(),
        embedding_model="fake",
        limit=1,
    )

    assert results
    assert results[0].path == "auth.py"


def test_codeagentsignore_filters_paths(tmp_path: Path) -> None:
    (tmp_path / ".codeagentsignore").write_text("secret/**\n", encoding="utf-8")
    (tmp_path / "secret").mkdir()
    (tmp_path / "secret" / "key.py").write_text("API_KEY = 'x'\n", encoding="utf-8")
    (tmp_path / "ok.py").write_text("def ok():\n    return 1\n", encoding="utf-8")

    index = build_index(tmp_path)
    paths = {record.path for record in index.files}

    assert "ok.py" in paths
    assert "secret/key.py" not in paths


def test_chunks_use_20_line_windows(tmp_path: Path) -> None:
    long_text = "\n".join(f"line_{i}" for i in range(60)) + "\n"
    (tmp_path / "long.txt").write_text(long_text, encoding="utf-8")

    build_index(tmp_path)
    with sqlite3.connect(tmp_path / ".codeagents" / "index.sqlite3") as conn:
        rows = conn.execute(
            "select start_line, end_line from chunks where path = 'long.txt' "
            "order by start_line"
        ).fetchall()

    assert len(rows) >= 3
    spans = [(end - start + 1) for start, end in rows]
    assert max(spans) <= 20


def test_search_code_tool_returns_lexical_results(tmp_path: Path) -> None:
    from codeagents.rag.workspace_index import build_index
    from codeagents.tools.native_code import search_code
    from codeagents.core.workspace import Workspace

    (tmp_path / "auth.py").write_text(
        "def authenticate(user):\n    return True\n", encoding="utf-8"
    )
    build_index(tmp_path)
    ws = Workspace.from_path(tmp_path)

    out = search_code(ws, {"query": "authenticate", "k": 3})
    assert out["query"] == "authenticate"
    paths = [r["path"] for r in out["results"]]
    assert "auth.py" in paths


def test_python_chunks_nested_overlap(tmp_path: Path):
    fixture_groups = [('class Outer:\n', 1), ('    pass\n', 15), ('    def method(self):\n', 1), ('        pass\n', 6)]

    nested_file_content = ''.join(content * count for content, count in fixture_groups)
    (tmp_path / 'nested.py').write_text(nested_file_content)
    build_index(tmp_path)

    with sqlite3.connect(str(tmp_path / '.codeagents' / 'index.sqlite3')) as conn:
        chunks_result = [row for row in conn.execute('SELECT kind, start_line, end_line FROM chunks ORDER BY start_line')]
        symbols_result = (conn.execute("SELECT name, parent FROM symbols ORDER BY line")).fetchall()

    assert chunks_result == [('class', 1, 20), ('class', 17, 23)]
    assert symbols_result == [('Outer', ''), ('method', 'Outer')]


def test_refresh_reads_each_file_once_then_skips_unchanged_files(tmp_path, monkeypatch):
    source = tmp_path / "source.py"
    source.write_text("def before(): pass\n")
    binary = tmp_path / "binary"
    binary.write_bytes(b"\x00")
    reads = []
    original_fdopen = os.fdopen
    original_path_open = Path.open

    class ReadCounter:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.stream.close()

        def fileno(self):
            return self.stream.fileno()

        def read(self, size):
            reads.append(size)
            return self.stream.read(size)

    def count_path_open(path, *args, **kwargs):
        if path in (source, binary):
            pytest.fail(f"Unexpected second file open for {path}")
        return original_path_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "fdopen", lambda *args: ReadCounter(original_fdopen(*args)))
    monkeypatch.setattr(Path, "open", count_path_open)
    first = build_index(tmp_path)
    assert len(reads) == 2
    reads.clear()
    assert build_index(tmp_path) == first
    assert reads == []


@pytest.mark.parametrize("replace", [False, True])
def test_refresh_detects_same_size_and_mtime(tmp_path, replace):
    source = tmp_path / "source.py"
    source.write_text("def before(): pass\n")
    first = build_index(tmp_path).files[0]
    old = source.stat()
    target = tmp_path / "temporary" if replace else source
    target.write_text("def after_(): pass\n")
    os.utime(target, ns=(old.st_atime_ns, old.st_mtime_ns))
    if replace:
        target.replace(source)
    second = build_index(tmp_path).files[0]

    assert (second.size_bytes, second.mtime_ns) == (first.size_bytes, first.mtime_ns)
    assert second.sha256 != first.sha256
    assert any(result.name == "after_" for result in search_index(tmp_path, "after_"))
    assert not search_index(tmp_path, "before")


def test_refresh_verifies_legacy_index(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("def before(): pass\n")
    build_index(tmp_path)
    indexer = WorkspaceIndexer(tmp_path)
    with sqlite3.connect(indexer.db_path) as conn:
        conn.execute("drop table file_fingerprints")
    old = source.stat()
    source.write_text("def after_(): pass\n")
    os.utime(source, ns=(old.st_atime_ns, old.st_mtime_ns))

    indexer.build()

    assert any(result.name == "after_" for result in indexer.search("after_"))


@pytest.mark.parametrize("replacement", ["missing", "symlink", "regular"])
def test_refresh_skips_file_replaced_between_scan_and_open(tmp_path, monkeypatch, replacement):
    root = tmp_path / "project"
    root.mkdir()
    source = root / "source.py"
    source.write_text("def before(): pass\n")
    build_index(root)
    source.write_text("def changed(): pass\n")
    outside = tmp_path / "outside.py"
    outside.write_text("def outside(): pass\n")
    read_snapshot = workspace_index._read_snapshot

    def replace_before_open(root_fd, target, expected):
        source.unlink()
        if replacement == "symlink":
            source.symlink_to(outside)
        elif replacement == "regular":
            source.write_text("def newest(): pass\n")
        return read_snapshot(root_fd, target, expected)

    with monkeypatch.context() as patch:
        patch.setattr(workspace_index, "_read_snapshot", replace_before_open)
        assert build_index(root).files == []
    assert not search_index(root, "before")
    if replacement == "regular":
        assert any(result.name == "newest" for result in search_index(root, "newest"))
    else:
        assert build_index(root).files == []


def test_refresh_tracks_internal_symlink_and_discards_external_retarget(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    source = root / "source.py"
    source.write_text("def inside(): pass\n")
    outside = tmp_path / "outside.py"
    outside.write_text("def outside(): pass\n")
    link = root / "link.py"
    link.symlink_to(source.name)
    assert {record.path for record in build_index(root).files} == {"link.py", "source.py"}

    link.unlink()
    link.symlink_to(outside)
    assert [record.path for record in build_index(root).files] == ["source.py"]
    assert {result.path for result in search_index(root, "inside")} == {"source.py"}


def test_deferred_embeddings_commit_lexical_index_and_resume_missing_chunks(tmp_path):
    from codeagents.core.runtime.model_usage import BackgroundEmbeddingDeferred

    for i in range(70):
        (tmp_path / f"source_{i:02}.py").write_text(f"def symbol_{i}(): pass\n")
    indexer = WorkspaceIndexer(tmp_path)
    completed = []

    class DeferredEmbedder:
        def embed(self, texts, *, model=None):
            if len(completed) == 64:
                raise BackgroundEmbeddingDeferred("busy")
            completed.extend(texts)
            return [[1.0] for _ in texts]

    class ResumeEmbedder:
        def embed(self, texts, *, model=None):
            assert set(texts).isdisjoint(completed)
            completed.extend(texts)
            return [[1.0] for _ in texts]

    assert len(indexer.build(embeddings=True, embedding_client=DeferredEmbedder()).files) == 70
    assert indexer.summary()["embedded_chunks"] == 64
    assert any(result.name == "symbol_69" for result in indexer.search("symbol_69"))
    indexer.build(embeddings=True, embedding_client=ResumeEmbedder())
    assert indexer.summary()["embedded_chunks"] == len(completed) == 70


def test_other_embedding_error_rolls_back_refresh(tmp_path):
    from codeagents.core.runtime.model_usage import RuntimeModelBusy

    (tmp_path / "source.py").write_text("def symbol(): pass\n")
    indexer = WorkspaceIndexer(tmp_path)

    class BrokenEmbedder:
        def embed(self, texts, *, model=None):
            raise RuntimeModelBusy("unexpected")

    with pytest.raises(RuntimeModelBusy, match="unexpected"):
        indexer.build(embeddings=True, embedding_client=BrokenEmbedder())
    assert indexer.summary()["files"] == 0


def test_touching_indexed_file_keeps_cached_vectors(tmp_path):
    source = tmp_path / "game.py"
    source.write_text("def draw(): return 1\n")
    indexer = WorkspaceIndexer(tmp_path)
    first = indexer.build(embeddings=True, embedding_client=FakeEmbeddingClient(), embedding_model="fake")
    old = source.stat()
    os.utime(source, ns=(old.st_atime_ns, old.st_mtime_ns + 2_000_000_000))

    updated = indexer.build()
    assert updated.files[0].mtime_ns != first.files[0].mtime_ns
    assert updated.files[0].sha256 == first.files[0].sha256
    assert indexer.summary()["embedded_chunks"] == 1

    source.write_text("def draw(): return 2\n")
    indexer.build()
    assert indexer.summary()["embedded_chunks"] == 0


def test_optional_vector_failure_keeps_scan_and_previous_model(tmp_path, monkeypatch):
    from codeagents.core.runtime.providers.base import RuntimeErrorWithHint

    warnings = []
    indexer = WorkspaceIndexer(tmp_path, on_embedding_error=warnings.append)
    (tmp_path / "old.py").write_text("def existing(): pass\n")
    indexer.build(embeddings=True, embedding_client=FakeEmbeddingClient(), embedding_model="old")
    for n in range(40):
        (tmp_path / f"new_{n}.py").write_text(f"def symbol_{n}(): pass\n")

    class Unavailable:
        batches = 0

        def embed(self, texts, *, model):
            self.batches += 1
            if self.batches == 2:
                raise RuntimeErrorWithHint("model offline")
            return [[0.5] for _ in texts]

    scans = []
    original = indexer._refresh_files

    def scan(conn):
        scans.append(1)
        return original(conn)

    monkeypatch.setattr(indexer, "_refresh_files", scan)
    result = indexer.build(embeddings=True, embedding_client=Unavailable(), embedding_model="new")
    assert len(result.files) == 41 and len(scans) == 1
    assert warnings == ["model offline"]
    with sqlite3.connect(indexer.db_path) as conn:
        assert conn.execute("select model, count(*) from embeddings group by model").fetchall() == [("old", 1)]
        if workspace_index._maybe_load_vec(conn):
            assert dict(conn.execute("select key, value from index_meta"))["vec_model"] == "old"
            assert list(conn.execute("select chunk_id from vec_chunks")) == list(conn.execute("select chunk_id from embeddings"))
    assert indexer.search("symbol_39")[0].name == "symbol_39"


def test_optional_semantic_failure_reuses_lexical_results(tmp_path, monkeypatch):
    from codeagents.core.runtime.model_usage import BackgroundEmbeddingDeferred
    from codeagents.core.runtime.providers.base import RuntimeErrorWithHint

    warnings = []
    indexer = WorkspaceIndexer(tmp_path, on_embedding_error=warnings.append)
    (tmp_path / "game.py").write_text("def draw(): pass\n")
    expected = indexer.search("draw")

    class Offline:
        def embed(self, texts, *, model):
            raise RuntimeErrorWithHint("model offline")

    indexer.build(embeddings=True, embedding_client=FakeEmbeddingClient())
    calls = []
    original = indexer._chunk_lexical_search

    def lexical(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(indexer, "_chunk_lexical_search", lexical)
    assert indexer.search("draw", semantic=True, embedding_client=Offline()) == expected
    assert len(calls) == 1 and warnings == ["model offline"]

    class Busy:
        def embed(self, texts, *, model):
            raise BackgroundEmbeddingDeferred("in use")

    assert indexer.search("draw", semantic=True, embedding_client=Busy(), defer_if_busy=True) == expected
    assert len(calls) == 2 and warnings == ["model offline"]
    with pytest.raises(BackgroundEmbeddingDeferred):
        indexer.search("draw", semantic=True, embedding_client=Busy())
