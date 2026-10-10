"""Embeddings for news articles via Ollama ``/api/embed``.

The model is picked from, in order: ``[settings].embedding_model`` in
``registry/news/sources.toml``, the ``embeddings`` model profile in
``config/models.toml`` (e.g. a multilingual ``qwen3-embedding``), and
``[runtime].embedding_model``. A candidate Ollama does not have is skipped,
so pulling a better model later switches over without config changes.
Vectors are L2-normalised float32 so cosine similarity is a dot product.
When ``/api/embed`` is not served (a non-Ollama embedding provider) the
configured runtime's own ``embed`` is used instead.
"""

from __future__ import annotations

import sys
from typing import Callable

import httpx
import numpy as np

from codeagents.core.config import AppConfig
from codeagents.news.config import NewsSettings

BATCH = 32
TIMEOUT = 120.0


def normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        norm = float(np.linalg.norm(matrix)) or 1.0
        return matrix / norm
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class Embedder:
    """Embeds texts with the first candidate model that works."""

    def __init__(
        self,
        candidates: list[str],
        *,
        base_url: str = "http://127.0.0.1:11434",
        client: httpx.Client | None = None,
        fallback: Callable[[list[str], str], list[list[float]]] | None = None,
        batch: int = BATCH,
        trust_env: bool = False,
    ) -> None:
        seen: set[str] = set()
        self.candidates = [m for m in candidates if m and not (m in seen or seen.add(m))]
        self.base_url = base_url.rstrip("/")
        self._client = client
        self._fallback = fallback
        self.batch = batch
        # A local Ollama must not be reached through HTTP(S)_PROXY.
        self.trust_env = trust_env
        self.model: str | None = None
        self.error: str | None = None
        self._dead: set[str] = set()

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=TIMEOUT, trust_env=self.trust_env)
        return self._client

    def _ollama(self, model: str, texts: list[str]) -> list[list[float]]:
        response = self.client.post(
            f"{self.base_url}/api/embed", json={"model": model, "input": texts, "truncate": True}
        )
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
        vectors = response.json().get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise RuntimeError("unexpected /api/embed response")
        return vectors

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        errors: list[str] = []
        order = [self.model] if self.model else []
        order += [m for m in self.candidates if m not in order and m not in self._dead]
        for model in order:
            try:
                vectors = self._ollama(model, texts)
            except Exception as exc:
                errors.append(f"{model}: {exc}")
                if self._fallback is not None:
                    try:
                        vectors = self._fallback(texts, model)
                    except Exception as fb_exc:
                        errors.append(f"{model} (runtime): {fb_exc}")
                        self._dead.add(model)
                        continue
                else:
                    self._dead.add(model)
                    continue
            self.model = model
            return normalize(np.asarray(vectors, dtype=np.float32))
        raise RuntimeError("no embedding model available — " + "; ".join(errors[-3:]))

    def embed(self, texts: list[str]) -> np.ndarray | None:
        """``(len(texts), dim)`` matrix, or ``None`` when no model works."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        chunks: list[np.ndarray] = []
        try:
            for i in range(0, len(texts), self.batch):
                chunks.append(self._embed_batch([t[:4000] for t in texts[i : i + self.batch]]))
        except Exception as exc:
            self.error = str(exc)
            return None
        return np.vstack(chunks)

    def embed_one(self, text: str) -> np.ndarray | None:
        matrix = self.embed([text])
        return None if matrix is None or not len(matrix) else matrix[0]


def embedding_candidates(app_config: AppConfig | None, settings: NewsSettings) -> list[str]:
    out = [settings.embedding_model]
    if app_config is not None:
        profile = app_config.models.get("embeddings")
        if profile is not None:
            out.append(profile.name)
        out.append(app_config.runtime.embedding_model or "")
    return [m for m in out if m]


def build_embedder(
    app_config: AppConfig | None, settings: NewsSettings, *, prefer: str | None = None
) -> Embedder | None:
    """Embedder for the configured candidates; ``prefer`` (the store's model) goes first."""
    if app_config is None:
        try:
            from codeagents.core.config import load_app_config

            app_config = load_app_config()
        except Exception as exc:  # pragma: no cover - broken config
            print(f"news: cannot load config/models.toml: {exc}", file=sys.stderr)
            return None
    candidates = ([prefer] if prefer else []) + embedding_candidates(app_config, settings)
    if not candidates:
        return None
    provider = app_config.provider(app_config.runtime.embedding_provider)
    base = provider.base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]

    def _runtime(texts: list[str], model: str) -> list[list[float]]:
        # The provider's own embedding model wins over ``model``; refuse rather
        # than store vectors under the wrong model name.
        if provider.embedding_model and provider.embedding_model != model:
            raise RuntimeError(f"runtime embeds with {provider.embedding_model}, not {model}")
        from codeagents.core.runtime.providers import embedding_runtime

        return embedding_runtime(app_config).embed(texts, model=model)

    return Embedder(
        candidates,
        base_url=base or "http://127.0.0.1:11434",
        fallback=_runtime,
        trust_env=provider.locality != "local",
    )


__all__ = ["Embedder", "build_embedder", "embedding_candidates", "normalize"]
