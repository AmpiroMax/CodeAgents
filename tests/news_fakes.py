"""Test doubles for the news pipeline: RSS builder, mock HTTP, fake embedder."""

from __future__ import annotations

import hashlib
from email.utils import formatdate
from pathlib import Path
from typing import Any, Callable
from xml.sax.saxutils import escape

import httpx
import numpy as np

from codeagents.news.config import NewsPaths
from codeagents.news.http import PoliteClient


def rss(items: list[dict[str, Any]], *, title: str = "Feed", lang: str = "en") -> bytes:
    rows = []
    for item in items:
        pub = formatdate(item["ts"], usegmt=True) if "ts" in item else ""
        rows.append(
            "<item>"
            f"<title>{escape(item['title'])}</title>"
            f"<link>{escape(item['link'])}</link>"
            f"<guid>{escape(item.get('guid', item['link']))}</guid>"
            f"<description>{escape(item.get('summary', ''))}</description>"
            + (f"<pubDate>{pub}</pubDate>" if pub else "")
            + "</item>"
        )
    return (
        '<?xml version="1.0" encoding="utf-8"?><rss version="2.0"><channel>'
        f"<title>{escape(title)}</title><language>{lang}</language>"
        + "".join(rows)
        + "</channel></rss>"
    ).encode("utf-8")


Handler = Callable[[httpx.Request], httpx.Response]


def mock_client(routes: dict[str, Any], *, calls: list[httpx.Request] | None = None) -> PoliteClient:
    """PoliteClient whose requests are answered from ``routes``.

    Keys are URLs (exact, or a prefix ending with ``*``); values are bytes,
    an ``httpx.Response`` or a callable ``request -> Response``.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(request)
        url = str(request.url)
        target = routes.get(url)
        if target is None:
            for key, value in routes.items():
                if key.endswith("*") and url.startswith(key[:-1]):
                    target = value
                    break
        if target is None:
            return httpx.Response(404, text="not found")
        if callable(target):
            return target(request)
        if isinstance(target, httpx.Response):
            return target
        ctype = "application/rss+xml" if target.lstrip().startswith(b"<?xml") else "text/html"
        return httpx.Response(200, content=target, headers={"content-type": ctype})

    return PoliteClient(host_delay=0, transport=httpx.MockTransport(handler), sleep=lambda s: None)


TOPICS = ("election", "robot", "model", "football", "weather", "market", "space", "music")


class FakeEmbedder:
    """Deterministic embeddings: one axis per topic word plus a little hash noise."""

    def __init__(self, model: str = "fake-embed", *, fail: bool = False) -> None:
        self.candidates = [model]
        self.model: str | None = None
        self._name = model
        self.error: str | None = None
        self.fail = fail
        self.calls = 0

    def _vec(self, text: str) -> np.ndarray:
        low = text.lower()
        vec = np.zeros(len(TOPICS) + 4, dtype=np.float32)
        for i, word in enumerate(TOPICS):
            vec[i] = low.count(word)
        digest = hashlib.sha256(low.encode()).digest()
        if not vec[: len(TOPICS)].any():
            # No topic word: a pseudo-random direction, unrelated to the rest.
            seed = int.from_bytes(digest[:4], "little")
            vec = np.random.default_rng(seed).normal(size=vec.shape).astype(np.float32)
        else:
            vec[len(TOPICS):] = np.frombuffer(digest[:4], dtype=np.uint8) / 2550.0
        return vec / np.linalg.norm(vec)

    def embed(self, texts: list[str]):
        self.calls += 1
        if self.fail:
            self.error = "embedding server down"
            return None
        self.model = self._name
        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, 0))

    def embed_one(self, text: str):
        matrix = self.embed([text])
        return None if matrix is None else matrix[0]


def news_paths(tmp_path: Path, *, sources: str = "", watch: str = "") -> NewsPaths:
    """Like the app: ``watch`` is the shipped default (registry), copied to
    the user's watchlist under the data dir on first use."""
    registry = tmp_path / "registry"
    registry.mkdir(exist_ok=True)
    (registry / "sources.toml").write_text(sources, encoding="utf-8")
    (registry / "watchlists.toml").write_text(watch, encoding="utf-8")
    return NewsPaths(
        sources=registry / "sources.toml",
        watchlists=tmp_path / "data" / "news" / "watchlists.toml",
        db=tmp_path / "data" / "news.sqlite3",
        data_dir=tmp_path / "data" / "news",
        watchlists_seed=registry / "watchlists.toml",
    )


def use_news_paths(monkeypatch, paths: NewsPaths) -> None:
    """Point ``default_paths()`` (tools, HTTP, CLI) at ``paths``."""
    monkeypatch.setenv("CODEAGENTS_NEWS_SOURCES", str(paths.sources))
    monkeypatch.setenv("CODEAGENTS_NEWS_WATCHLISTS", str(paths.watchlists))
    if paths.watchlists_seed is not None:
        monkeypatch.setenv("CODEAGENTS_NEWS_WATCHLISTS_SEED", str(paths.watchlists_seed))
    monkeypatch.setenv("CODEAGENTS_NEWS_DB", str(paths.db))
    monkeypatch.setenv("CODEAGENTS_NEWS_DIR", str(paths.data_dir))


LONG_STORY = (
    "The national election commission said on Sunday that turnout reached a record level "
    "across all regions, with long queues reported at polling stations in the capital and "
    "officials extending opening hours in several districts to cope with demand from voters "
    "who arrived after work, according to a statement published on the commission website."
)
