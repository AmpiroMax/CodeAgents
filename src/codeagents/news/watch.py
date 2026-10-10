"""Watchlist matching and alerts (macOS notifications, ntfy).

A topic matches an article when one of its keywords occurs in the title /
summary / start of the text (case-insensitive, at a word start, so "ИИ"
does not fire inside "линии"; keywords of up to 3 letters must be whole
words), or when the article embedding is at least
``topic.threshold`` cosine-similar to the topic embedding (name + keywords,
cached in the store per model).

Alerts go out once per story and topic — the store remembers what was sent,
so later articles joining an already announced story stay quiet — and are
grouped per topic per run: "Local LLMs: 3 новых: <title>".
"""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from codeagents.news.config import NotifySettings, WatchTopic
from codeagents.news.embed import Embedder
from codeagents.news.store import Article, NewsStore

_KEYWORD_CACHE: dict[str, re.Pattern[str]] = {}


def keyword_pattern(keyword: str) -> re.Pattern[str]:
    pattern = _KEYWORD_CACHE.get(keyword)
    if pattern is None:
        word = keyword.strip()
        # Longer keywords may take inflected endings ("робот" → "роботы");
        # short ones must stand alone ("AI" must not fire on "Airbus").
        tail = r"(?!\w)" if len(word) <= 3 else ""
        pattern = re.compile(rf"(?<!\w){re.escape(word)}{tail}", re.IGNORECASE | re.UNICODE)
        _KEYWORD_CACHE[keyword] = pattern
    return pattern


def keyword_hits(topic: WatchTopic, text: str) -> list[str]:
    return [k for k in topic.keywords if keyword_pattern(k).search(text or "")]


def article_text(article: Article, limit: int = 3000) -> str:
    return " ".join(
        p for p in (article.title, article.summary or "", (article.text or "")[:limit]) if p
    )


def topic_vectors(
    store: NewsStore, topics: Iterable[WatchTopic], embedder: Embedder | None
) -> dict[str, np.ndarray]:
    """Topic embeddings for the embedder's model (computed once, then cached)."""
    out: dict[str, np.ndarray] = {}
    if embedder is None:
        return out
    for topic in topics:
        text = topic.embed_text()
        model = embedder.model
        cached = store.topic_vector(topic.name, text, model) if model else None
        if cached is not None:
            out[topic.name] = cached
            continue
        vec = embedder.embed_one(text)
        if vec is None or embedder.model is None:
            continue
        store.save_topic_vector(topic.name, text, embedder.model, vec)
        out[topic.name] = vec
    return out


def cached_topic_vectors(
    store: NewsStore, topics: Iterable[WatchTopic]
) -> dict[str, tuple[np.ndarray, str]]:
    """Cached topic vectors (no model call) — for read-only views."""
    stored = store.topic_vectors()
    out: dict[str, tuple[np.ndarray, str]] = {}
    for topic in topics:
        row = stored.get(topic.name)
        if row and row[1] == topic.embed_text():
            out[topic.name] = (row[0], row[2])
    return out


@dataclass
class Match:
    topic: str
    article_id: int
    how: str  # keyword:<kw> | semantic:<score>


def match_articles(
    store: NewsStore,
    articles: list[Article],
    topics: list[WatchTopic],
    *,
    vectors: dict[str, np.ndarray] | None = None,
    model: str | None = None,
) -> list[Match]:
    matches: list[Match] = []
    vectors = vectors or {}
    for article in articles:
        text = article_text(article)
        vec, vec_model = (None, None)
        if vectors and model:
            vec, vec_model = store.embedding_of(article.dup_of or article.id)
        for topic in topics:
            hits = keyword_hits(topic, text)
            if hits:
                matches.append(Match(topic.name, article.id, f"keyword:{hits[0]}"))
                continue
            tvec = vectors.get(topic.name)
            if tvec is not None and vec is not None and vec_model == model:
                score = float(vec @ tvec)
                if score >= topic.threshold:
                    matches.append(Match(topic.name, article.id, f"semantic:{score:.2f}"))
    return matches


# ── notifications ───────────────────────────────────────────────────────

Notifier = Callable[[str, str, str | None], None]


def macos_notify(title: str, message: str, url: str | None = None) -> None:
    if sys.platform != "darwin":
        return
    # Text goes in as argv, never spliced into the AppleScript source.
    script = [
        "osascript",
        "-e", "on run argv",
        "-e", "display notification (item 2 of argv) with title (item 1 of argv)",
        "-e", "end run",
        title[:120],
        message[:240],
    ]
    subprocess.run(script, check=False, capture_output=True, timeout=10)


def ntfy_notify(settings: NotifySettings, title: str, message: str, url: str | None = None) -> None:
    if not settings.ntfy_topic:
        return
    import httpx

    payload = {
        "topic": settings.ntfy_topic,
        "title": title,
        "message": message,
        "tags": ["newspaper"],
    }
    if url:
        payload["click"] = url
    httpx.post(settings.ntfy_server.rstrip("/") + "/", json=payload, timeout=10)


def build_notifier(settings: NotifySettings) -> Notifier:
    def _notify(title: str, message: str, url: str | None = None) -> None:
        if settings.macos:
            try:
                macos_notify(title, message, url)
            except Exception as exc:  # pragma: no cover - best effort
                print(f"news: macOS notification failed: {exc}", file=sys.stderr)
        if settings.ntfy_topic:
            try:
                ntfy_notify(settings, title, message, url)
            except Exception as exc:
                print(f"news: ntfy failed: {exc}", file=sys.stderr)

    return _notify


def send_alerts(
    store: NewsStore,
    matches: list[Match],
    topics: list[WatchTopic],
    notifier: Notifier | None,
) -> int:
    """Notify new (article, topic) matches; returns how many were new."""
    notify_topics = {t.name for t in topics if t.notify}
    by_topic: dict[str, list[int]] = {}
    for match in matches:
        if match.topic not in notify_topics:
            continue
        seen_story = store.story_alerted(match.article_id, match.topic)
        if store.mark_alerted(match.article_id, match.topic) and not seen_story:
            by_topic.setdefault(match.topic, []).append(match.article_id)
    sent = 0
    for topic, ids in by_topic.items():
        articles = store.articles(ids)
        if not articles:
            continue
        first = articles[0]
        count = len(articles)
        title = f"CodeAgents · {topic}"
        message = first.title if count == 1 else f"{count} новых: {first.title}"
        if notifier is not None:
            notifier(title, message, first.href)
        sent += count
    return sent


__all__ = [
    "Match",
    "build_notifier",
    "cached_topic_vectors",
    "keyword_hits",
    "macos_notify",
    "match_articles",
    "ntfy_notify",
    "send_alerts",
    "topic_vectors",
]
