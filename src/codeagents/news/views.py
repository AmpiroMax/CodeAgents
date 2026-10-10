"""Read-side views over the news store: ranked story clusters and status.

Shared by the digest, the agent tools, the CLI and the HTTP endpoints. No
model calls happen here: watchlist matching uses keywords and the topic
vectors cached by the last fetch.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np

from codeagents.news.config import NewsConfig, NewsPaths, WatchTopic
from codeagents.news.store import Article, NewsStore
from codeagents.news.watch import cached_topic_vectors, keyword_hits

WATCH_BOOST = 2.0
_REL_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([mhdw])\s*$", re.I)


def iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


def parse_day(value: str | date | None, *, now: float | None = None) -> date:
    """``YYYY-MM-DD`` / ``today`` / ``yesterday`` → a local date."""
    today = datetime.fromtimestamp(now or time.time()).date()
    if value is None or value == "" or value == "today":
        return today
    if isinstance(value, date):
        return value
    text = str(value).strip().lower()
    if text in {"today", "сегодня"}:
        return today
    if text in {"yesterday", "вчера"}:
        return today - timedelta(days=1)
    try:
        return date.fromisoformat(text[:10])
    except ValueError as exc:
        raise ValueError(f"bad date {value!r}: use YYYY-MM-DD, today or yesterday") from exc


def day_start(day: date) -> float:
    return datetime(day.year, day.month, day.day).timestamp()


def parse_since(
    value: str | float | int | None, *, now: float | None = None, default: str = "7d"
) -> float:
    """``24h`` / ``7d`` / ``2w`` / ``30m`` / ``YYYY-MM-DD`` / ``today`` → Unix seconds."""
    now = now or time.time()
    if value is None or value == "":
        value = default
    if isinstance(value, (int, float)):
        return float(value)
    match = _REL_RE.match(str(value))
    if match:
        amount = float(match.group(1))
        unit = {"m": 60, "h": 3600, "d": 86400, "w": 7 * 86400}[match.group(2).lower()]
        return now - amount * unit
    return day_start(parse_day(str(value), now=now))


@dataclass
class StoryView:
    id: int
    title: str
    articles: list[Article]
    publishers: list[str]
    watch: list[str] = field(default_factory=list)
    score: float = 0.0

    @property
    def size(self) -> int:
        return len(self.articles)

    @property
    def single_source(self) -> bool:
        return len(self.publishers) <= 1

    @property
    def first_ts(self) -> float:
        return min(a.ts for a in self.articles)

    @property
    def last_ts(self) -> float:
        return max(a.ts for a in self.articles)

    def lead(self) -> Article:
        """The article that best represents the story (original, with text, oldest)."""
        originals = [a for a in self.articles if a.dup_of is None] or self.articles
        return max(originals, key=lambda a: (bool(a.text), len(a.summary or ""), -a.ts))

    def to_dict(self, *, max_articles: int = 12) -> dict[str, Any]:
        ordered = sorted(self.articles, key=lambda a: (a.dup_of is not None, -a.ts))
        return {
            "id": self.id,
            "title": self.title,
            "size": self.size,
            "sources": len(self.publishers),
            "publishers": self.publishers,
            "single_source": self.single_source,
            "watch": self.watch,
            "score": round(self.score, 3),
            "first_seen": iso(self.first_ts),
            "last_seen": iso(self.last_ts),
            "articles": [article_dict(a) for a in ordered[:max_articles]],
        }


def article_dict(article: Article, *, snippet: int = 280) -> dict[str, Any]:
    body = (article.summary or article.text or "").strip()
    if len(body) > snippet:
        body = body[: snippet - 1].rsplit(" ", 1)[0] + "…"
    out: dict[str, Any] = {
        "id": article.id,
        "title": article.title,
        "url": article.href,
        "publisher": article.publisher or article.source,
        "source": article.source,
        "published": iso(article.ts),
        "lang": article.lang,
        "snippet": body,
    }
    if article.dup_of is not None:
        out["wire_copy_of"] = article.dup_of
    if article.extra.get("hn_url"):
        out["discussion"] = article.extra["hn_url"]
    return out


def _publisher(article: Article) -> str:
    return (article.publisher or article.source or "").strip().lower()


def story_views(
    store: NewsStore,
    since: float,
    until: float | None = None,
    *,
    topics: list[WatchTopic] | None = None,
    limit: int | None = 50,
    lang: str | None = None,
) -> list[StoryView]:
    """Clusters active in ``[since, until)``, ranked by size × source diversity × watchlist."""
    until = until or time.time() + 3600
    grouped = store.clusters_between(since, until)
    if lang:
        grouped = {cid: [a for a in arts if a.lang == lang] for cid, arts in grouped.items()}
        grouped = {cid: arts for cid, arts in grouped.items() if arts}
    titles = store.cluster_titles(grouped)
    topics = topics or []
    cached = cached_topic_vectors(store, topics) if topics else {}
    centroids = store.cluster_centroids(grouped) if cached else {}
    views: list[StoryView] = []
    for cid, articles in grouped.items():
        publishers: list[str] = []
        for a in sorted(articles, key=lambda a: a.ts):
            name = _publisher(a)
            if name and name not in publishers:
                publishers.append(name)
        watch: list[str] = []
        for topic in topics:
            text = " ".join(f"{a.title} {a.summary or ''}" for a in articles)
            hit = bool(keyword_hits(topic, text))
            if not hit and topic.name in cached and cid in centroids:
                tvec, tmodel = cached[topic.name]
                centroid, cmodel = centroids[cid]
                hit = tmodel == cmodel and float(np.dot(centroid, tvec)) >= topic.threshold
            if hit:
                watch.append(topic.name)
        view = StoryView(
            id=cid,
            title=titles.get(cid) or articles[-1].title,
            articles=articles,
            publishers=publishers,
            watch=watch,
        )
        view.score = (
            (1.0 + math.log2(max(view.size, 1)))
            * max(len(publishers), 1)
            * (WATCH_BOOST if watch else 1.0)
        )
        views.append(view)
    views.sort(key=lambda v: (v.score, v.last_ts), reverse=True)
    return views[:limit] if limit else views


def status(store: NewsStore, cfg: NewsConfig, paths: NewsPaths) -> dict[str, Any]:
    import json

    stats = store.stats()
    for key in ("oldest", "newest"):
        stats[key] = iso(stats[key])
    feeds = {f["source"]: f for f in store.feeds()}
    sources = []
    for spec in cfg.sources:
        row = feeds.get(spec.name) or {}
        sources.append(
            {
                "name": spec.name,
                "kind": spec.kind,
                "enabled": spec.enabled,
                "last_fetch": iso(row.get("last_fetch")),
                "last_ok": iso(row.get("last_ok")),
                "status": row.get("last_status"),
                "new_items": row.get("new_items"),
                "error": row.get("error"),
            }
        )
    last = store.meta_get("last_fetch")
    last_run = json.loads(last) if last else None
    if last_run:
        last_run = {
            "started": iso(last_run.get("started")),
            "finished": iso(last_run.get("finished")),
            **{k: last_run.get(k) for k in ("fetched", "new", "duplicates", "wire_copies",
                                             "embedded", "embed_model", "embed_error", "alerts")
               if last_run.get(k) is not None},
        }
    return {
        "db": str(paths.db),
        "store": stats,
        "embedding_model": store.meta_get("embed_model"),
        "last_run": last_run,
        "sources": sources,
    }


__all__ = [
    "StoryView",
    "article_dict",
    "day_start",
    "iso",
    "parse_day",
    "parse_since",
    "status",
    "story_views",
]
