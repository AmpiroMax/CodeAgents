from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from codeagents.core.conversation.auto_recall import (
    DEFAULT_THRESHOLD,
    MIN_HISTORY,
    AutoRecallResult,
    maybe_recall,
)
from codeagents.rag.chat_embeddings import ChatEmbeddingStore


class _FakeEmbedder:
    """Deterministic embedder for tests.

    Maps each text to a 4-d vector based on keyword presence; cosine over
    these gives strong signal for matching keywords and ~0 otherwise.
    """

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts, model: str | None = None):
        self.calls += 1
        out: list[list[float]] = []
        for t in texts:
            tl = t.lower()
            out.append(
                [
                    1.0 if "fastapi" in tl else 0.0,
                    1.0 if "django" in tl else 0.0,
                    1.0 if "flask" in tl else 0.0,
                    1.0 if "ruby" in tl else 0.0,
                ]
            )
        return out


def _seed_chat_store(chat_dir: Path, messages: list[tuple[int, str, str]]) -> None:
    embedder = _FakeEmbedder()
    store = ChatEmbeddingStore(chat_dir)
    for idx, role, text in messages:
        store.index_message(
            message_index=idx,
            role=role,
            text=text,
            embedding_client=embedder,
            embedding_model="fake",
        )


def test_returns_empty_when_chat_too_short(tmp_path: Path) -> None:
    res = maybe_recall(
        chat_dir=tmp_path,
        history_len=2,
        last_user_text="hello",
        embedding_client=_FakeEmbedder(),
        embedding_model="fake",
    )
    assert res.system_text == ""
    assert res.hit_count == 0


def test_returns_empty_when_query_blank(tmp_path: Path) -> None:
    res = maybe_recall(
        chat_dir=tmp_path,
        history_len=20,
        last_user_text="   ",
        embedding_client=_FakeEmbedder(),
        embedding_model="fake",
    )
    assert res.system_text == ""


def test_recalls_relevant_message(tmp_path: Path) -> None:
    _seed_chat_store(
        tmp_path,
        [
            (1, "user", "I want to migrate our API from Django to FastAPI"),
            (2, "assistant", "Here are some tradeoffs of FastAPI vs Django..."),
            (3, "user", "I also like Ruby on Rails"),
        ],
    )
    res = maybe_recall(
        chat_dir=tmp_path,
        history_len=MIN_HISTORY + 5,
        last_user_text="continue with the FastAPI migration",
        embedding_client=_FakeEmbedder(),
        embedding_model="fake",
    )
    assert res.hit_count >= 1
    assert "FastAPI" in res.system_text or "fastapi" in res.system_text.lower()
    assert res.top_score >= DEFAULT_THRESHOLD


def test_drops_below_threshold(tmp_path: Path) -> None:
    _seed_chat_store(
        tmp_path,
        [
            (1, "user", "Ruby on Rails routing"),
            (2, "assistant", "Rails uses convention over configuration"),
        ],
    )
    res = maybe_recall(
        chat_dir=tmp_path,
        history_len=MIN_HISTORY + 1,
        last_user_text="how to deploy Spring Boot to Kubernetes",
        embedding_client=_FakeEmbedder(),
        embedding_model="fake",
        threshold=0.99,
    )
    assert res.system_text == ""


def test_swallows_embedder_errors(tmp_path: Path) -> None:
    class _Boom:
        def embed(self, *a, **k):
            raise RuntimeError("nope")

    _seed_chat_store(
        tmp_path,
        [(1, "user", "fastapi please"), (2, "assistant", "ok")],
    )
    # _Boom raises during query embedding -> ChatEmbeddingStore falls back
    # to lexical recall, which DOES match. So the result may be non-empty;
    # the contract here is "no exception escapes".
    res = maybe_recall(
        chat_dir=tmp_path,
        history_len=MIN_HISTORY + 1,
        last_user_text="fastapi",
        embedding_client=_Boom(),
        embedding_model="fake",
    )
    assert isinstance(res, AutoRecallResult)


def test_skips_when_chat_dir_missing(tmp_path: Path) -> None:
    res = maybe_recall(
        chat_dir=tmp_path / "does-not-exist",
        history_len=10,
        last_user_text="anything",
        embedding_client=_FakeEmbedder(),
        embedding_model="fake",
    )
    assert res.system_text == ""


@pytest.mark.parametrize("multimodal", [False, True])
def test_recall_attaches_to_user_without_changing_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multimodal: bool
) -> None:
    from codeagents.core.orchestrator import AgentCore

    agent = AgentCore.from_workspace(tmp_path)
    agent.workspace.chat_id = "test-chat"
    agent.workspace.chat_store_root = tmp_path / "library"
    text = "Inspect the recording."
    parts = [{"type": "text", "text": text}, {"type": "input_audio", "input_audio": {"data": "AQ=="}}]
    original = {"role": "user", "content": parts if multimodal else text}
    messages = [{"role": "system", "content": "Instructions"}, original]

    def recall(**kwargs):
        assert kwargs["chat_dir"] == tmp_path / "library" / "test-chat"
        assert kwargs["last_user_text"] == text
        return AutoRecallResult("Earlier context", 1, 0.9, 15)

    monkeypatch.setattr("codeagents.core.conversation.auto_recall.maybe_recall", recall)
    agent._inject_auto_recall(messages)
    assert [m["role"] for m in messages] == ["system", "user"]
    expected = [{"type": "text", "text": "Earlier context"}, *parts] if multimodal else f"Earlier context\n\n{text}"
    assert messages[-1]["content"] == expected
    assert original["content"] == (parts if multimodal else text)


def test_cold_ollama_keeps_automatic_recall_lexical(tmp_path, monkeypatch):
    from codeagents.core.config import load_app_config
    from codeagents.core.runtime.providers.registry import ProviderRegistry, warm_embedding_runtime

    config = load_app_config()
    registry = ProviderRegistry(config)
    embedder = registry.embedding_provider()
    probes = []
    monkeypatch.setattr(embedder, "loaded_context_length", lambda name: probes.append(name))
    assert warm_embedding_runtime(config, registry) is None
    assert probes == [config.runtime.embedding_model]
    _seed_chat_store(tmp_path, [(1, "user", "Keep the SFML build reproducible")])
    recalled = maybe_recall(
        chat_dir=tmp_path, history_len=MIN_HISTORY, last_user_text="SFML",
        embedding_client=None, embedding_model=config.runtime.embedding_model,
    )
    assert recalled.hit_count == 1 and "SFML" in recalled.system_text
