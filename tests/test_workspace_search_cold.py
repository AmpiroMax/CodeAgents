from concurrent.futures import ThreadPoolExecutor

from codeagents.rag.workspace_index import WorkspaceIndexer


def test_concurrent_first_search_builds_once_without_loading_a_model(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    (root / "needle.py").write_text("def cold_search_needle(): pass\n")
    (root / "legacy.dat").write_bytes(bytes([255, 254, 253]))
    (tmp_path / "outside.py").write_text("def cold_search_needle(): pass\n")
    (root / "outside-link.py").symlink_to(tmp_path / "outside.py")
    scanned = []
    scan = WorkspaceIndexer._candidate_paths

    def count_scan(indexer):
        scanned.append(indexer.root)
        return scan(indexer)

    class Embedder:
        def embed(self, *_args, **_kwargs):
            raise AssertionError("A lexical index should not load an embedding model")

    monkeypatch.setattr(WorkspaceIndexer, "_candidate_paths", count_scan)

    def lookup(_):
        result = WorkspaceIndexer(root).search(
            "cold_search_needle", semantic=True, embedding_client=Embedder(), embedding_model="foo"
        )
        return {row.path for row in result}

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(lookup, range(3))) == [{"needle.py"}] * 3
    assert scanned == [root.resolve()]
