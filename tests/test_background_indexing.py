from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep

import pytest

from codeagents.core.config import load_app_config
from codeagents.core.runtime.model_usage import (
    BackgroundEmbeddingDeferred, RequestModel, active_requests, background_embedding_batch, model_request,
)
from codeagents.core.runtime.providers.registry import ProviderRegistry, warm_embedding_runtime
from codeagents.rag.background_worker import WorkspaceIndexWorker
from codeagents.rag.workspace_index import WorkspaceIndexer


def test_index_stays_searchable_without_evicting_chat(tmp_path, monkeypatch):
    config = load_app_config()
    registry = ProviderRegistry(config)
    provider = registry.embedding_provider()
    resident = "inkling"
    requested = []
    monkeypatch.setattr(provider, "loaded_context_length", lambda name: 8192 if name == resident else None)

    def embed(texts, *, model):
        requested.append(model)
        return [[0.5, 0.5] for _ in texts]

    monkeypatch.setattr(provider, "embed", embed)
    monkeypatch.setattr("codeagents.rag.background_worker.warm_embedding_runtime",
                        lambda cfg: warm_embedding_runtime(cfg, registry))
    worker = WorkspaceIndexWorker(workspace=tmp_path)
    index = WorkspaceIndexer(tmp_path)
    source = tmp_path / "game.py"
    source.write_text("def draw_board(): pass")
    worker._run_once()
    source.write_text("def draw_cards(): pass")
    worker._run_once()
    assert worker.status()["last_error"] is None
    assert index.search("draw_cards")[0].path == "game.py"
    assert not index.search("draw_board")
    assert requested == []
    assert index.summary()["embedded_chunks"] == 0

    resident = config.runtime.embedding_model
    worker._run_once()
    assert requested == [resident]
    assert index.summary()["embedded_chunks"] == index.summary()["chunks"] > 0


def test_local_batch_rechecks_residency_before_using_provider(monkeypatch):
    cfg = load_app_config()
    registry = ProviderRegistry(cfg)
    provider = registry.embedding_provider()
    resident = True
    monkeypatch.setattr(provider, "loaded_context_length", lambda name: 1024 if resident else None)
    client = warm_embedding_runtime(cfg, registry)
    assert client is not None
    resident = False
    monkeypatch.setattr(provider, "embed", lambda *a, **kw: pytest.fail("cold embed requested"))
    with pytest.raises(BackgroundEmbeddingDeferred):
        client.embed(["hello"])


def test_waiting_chat_has_priority_between_embedding_batches():
    config = load_app_config().provider(None)
    embed = RequestModel(config, config.kind, "qwen3-embedding")
    chat = RequestModel(config, config.kind, "inkling")
    release = Event()
    entered = Event()

    def chat_run():
        with model_request(chat, reserve_run=True):
            entered.set()
            release.wait(timeout=5)

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            with background_embedding_batch(embed):
                with model_request(embed):  # the embed provider tracks its own request
                    future = pool.submit(chat_run)
                    deadline = monotonic() + 2
                    while chat not in active_requests() and monotonic() < deadline:
                        sleep(0.001)
                    assert chat in active_requests() and not entered.is_set()
            assert entered.wait(timeout=2)
            with pytest.raises(BackgroundEmbeddingDeferred):
                with background_embedding_batch(embed):
                    pytest.fail("second batch was admitted during the chat")
        finally:
            release.set()
        future.result(timeout=2)


def test_refresh_during_a_pass_is_serviced_before_next_tick(tmp_path, monkeypatch):
    worker = WorkspaceIndexWorker(workspace=tmp_path)
    first = Event()
    release = Event()
    refreshed = Event()

    def scan():
        if first.is_set():
            refreshed.set()
        else:
            first.set()
            release.wait(timeout=3)

    monkeypatch.setattr(worker, "_run_once", scan)
    worker.start()
    try:
        worker.request_refresh()
        assert first.wait(timeout=3)
        worker.request_refresh()
        release.set()
        assert refreshed.wait(timeout=3)
    finally:
        release.set()
        worker.stop()
    assert not worker._thread.is_alive()


def test_agent_search_and_recall_share_the_foreground_model_budget(tmp_path, monkeypatch):
    from codeagents.core.runtime.providers.ollama import OllamaNativeProvider
    from codeagents.core.workspace import Workspace
    from codeagents.rag.chat_embeddings import ChatEmbeddingStore
    from codeagents.tools.rag import recall_chat, search_code

    def unexpected_probe(*args, **kwargs):
        pytest.fail("Search in a live chat should not contact the embedding provider")

    monkeypatch.setattr(OllamaNativeProvider, "loaded_context_length", unexpected_probe)
    monkeypatch.setattr(OllamaNativeProvider, "embed", unexpected_probe)
    workspace = Workspace.from_path(tmp_path)
    workspace.chat_id = "test"
    workspace.chat_store_root = tmp_path / ".codeagents" / "chats"
    chat_dir = workspace.chat_store_root / workspace.chat_id
    ChatEmbeddingStore(chat_dir).index_message(
        message_index=1, role="user", text="Draw the scoreboard", embedding_model=None, embedding_client=None,
    )
    (tmp_path / "game.py").write_text("def scoreboard(): pass")
    provider = load_app_config().provider(None)
    with model_request(RequestModel(provider, provider.kind, "inkling"), reserve_run=True):
        assert search_code(workspace, {"query": "scoreboard"})["results"][0]["path"] == "game.py"
        assert recall_chat(workspace, {"query": "scoreboard"})["hits"][0]["message_index"] == 1
