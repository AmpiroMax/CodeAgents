"""One facade over the news package for the agent tools, the CLI and HTTP.

Every call reloads ``sources.toml`` / ``watchlists.toml`` (cheap, and edits
apply without a restart) and opens the SQLite store for the duration of the
call only. Background fetch / digest runs started from the GUI share one
"busy" flag per kind so a double click does not start two runs.
"""

from __future__ import annotations

import threading
import time
import traceback
from contextlib import contextmanager
from typing import Any, Iterator

from codeagents.news.config import (
    NewsConfig,
    NewsPaths,
    WatchTopic,
    default_paths,
    load_news_config,
    load_watchlists,
    parse_keywords,
    remove_topic,
    upsert_topic,
)
from codeagents.news.store import NewsStore
from codeagents.news.views import iso, parse_since, status, story_views


class NewsService:
    def __init__(self, paths: NewsPaths | None = None) -> None:
        self.paths = paths or default_paths()

    def config(self) -> NewsConfig:
        return load_news_config(self.paths.sources)

    def topics(self) -> list[WatchTopic]:
        return load_watchlists(self.paths.watchlists, seed=self.paths.watchlists_seed)

    @contextmanager
    def store(self) -> Iterator[NewsStore]:
        store = NewsStore(self.paths.db)
        try:
            yield store
        finally:
            store.close()

    def has_data(self) -> bool:
        return self.paths.db.exists()

    # ── reads ─────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        *,
        since: str | None = None,
        lang: str | None = None,
        limit: int = 10,
        semantic: bool = True,
    ) -> dict[str, Any]:
        from codeagents.news.embed import build_embedder
        from codeagents.news.search import search_news

        since_ts = parse_since(since, default="7d")
        with self.store() as store:
            embedder = None
            if semantic:
                embedder = build_embedder(
                    None, self.config().settings, prefer=store.meta_get("embed_model")
                )
            out = search_news(
                store, query, since=since_ts, lang=lang or None, limit=limit, embedder=embedder
            )
        out["since"] = iso(since_ts)
        return out

    def clusters(
        self,
        *,
        since: str | None = None,
        until: str | None = None,
        limit: int = 60,
        lang: str | None = None,
        max_articles: int = 12,
    ) -> dict[str, Any]:
        since_ts = parse_since(since, default="24h")
        until_ts = parse_since(until) if until else None
        with self.store() as store:
            views = story_views(
                store, since_ts, until_ts, topics=self.topics(), limit=limit, lang=lang or None
            )
            total = sum(v.size for v in views)
        return {
            "since": iso(since_ts),
            "until": iso(until_ts) if until_ts else None,
            "articles": total,
            "clusters": [v.to_dict(max_articles=max_articles) for v in views],
        }

    def digest(self, *, period: str = "day", day: str | None = None) -> dict[str, Any] | None:
        """The saved digest for ``period``/``day``, or ``None``."""
        from codeagents.news.digest import digest_key, load_digest

        return load_digest(self.paths.digests_dir, digest_key(period, day))

    def quick_digest(self, *, period: str = "day", day: str | None = None) -> dict[str, Any]:
        """Extractive digest built on the fly (no model call, nothing saved)."""
        from codeagents.news.digest import build_digest, render_markdown

        with self.store() as store:
            digest = build_digest(
                store, cfg=self.config(), period=period, day=day, topics=self.topics(), llm=None
            )
        return {
            "key": digest.key,
            "markdown": render_markdown(digest),
            "method": "extractive",
            "stories": len(digest.stories),
            "saved": False,
        }

    def digests(self) -> list[dict[str, Any]]:
        from codeagents.news.digest import list_digests

        return list_digests(self.paths.digests_dir)

    def status(self) -> dict[str, Any]:
        with self.store() as store:
            out = status(store, self.config(), self.paths)
        out["watchlist"] = [t.name for t in self.topics()]
        out["watchlist_file"] = str(self.paths.watchlists)
        out["background"] = background_state()
        return out

    # ── watchlist ─────────────────────────────────────────────────────

    def watch_list(self) -> list[dict[str, Any]]:
        return [t.to_dict() for t in self.topics()]

    def watch_add(
        self,
        name: str,
        keywords: Any = None,
        *,
        threshold: float | None = None,
        notify: bool | None = None,
    ) -> dict[str, Any]:
        name = (name or "").strip()
        if not name:
            raise ValueError("name is required")
        if len(name) > 80:
            raise ValueError("name is too long (max 80 chars)")
        existing = next((t for t in self.topics() if t.name.lower() == name.lower()), None)
        words = parse_keywords(keywords) if keywords is not None else None
        if threshold is not None and not 0.0 < float(threshold) <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        # Fields left out keep their current value when the topic exists.
        topic = WatchTopic(
            name=name,
            keywords=words if words is not None else (existing.keywords if existing else ()),
            threshold=float(threshold) if threshold is not None
            else (existing.threshold if existing else 0.6),
            notify=bool(notify) if notify is not None else (existing.notify if existing else True),
        )
        upsert_topic(topic, self.paths.watchlists, seed=self.paths.watchlists_seed)
        return {"topic": topic.to_dict(), "updated": existing is not None}

    def watch_remove(self, name: str) -> bool:
        return remove_topic(name, self.paths.watchlists, seed=self.paths.watchlists_seed)


# ── background runs (GUI buttons) ─────────────────────────────────────

_BG_LOCK = threading.Lock()
_BG: dict[str, dict[str, Any]] = {}


def background_state() -> dict[str, Any]:
    with _BG_LOCK:
        return {k: dict(v) for k, v in _BG.items()}


def start_background(kind: str, target, **kwargs: Any) -> dict[str, Any]:
    """Run ``target(**kwargs)`` in a daemon thread unless a ``kind`` run is active."""
    with _BG_LOCK:
        current = _BG.get(kind)
        if current and current.get("running"):
            return {"started": False, "running": True, "since": current.get("started")}
        _BG[kind] = {"running": True, "started": iso(time.time())}

    def _run() -> None:
        result: dict[str, Any] = {}
        try:
            out = target(**kwargs)
            result = {"ok": True, "result": _summary(out)}
        except Exception as exc:  # surfaced through status, not raised
            result = {"ok": False, "error": str(exc)[:300], "trace": traceback.format_exc()[-600:]}
        with _BG_LOCK:
            _BG[kind] = {**_BG.get(kind, {}), **result, "running": False,
                         "finished": iso(time.time())}

    threading.Thread(target=_run, name=f"news-{kind}", daemon=True).start()
    return {"started": True, "running": True}


def fetch_unless_running() -> dict[str, Any]:
    """``run_fetch`` that reports, instead of failing, when launchd's fetch is busy."""
    from codeagents.news.pipeline import run_fetch
    from codeagents.platform.filelock import LockBusyError

    try:
        return run_fetch()
    except LockBusyError:
        return {"note": "a scheduled fetch is already running"}


def _summary(out: Any) -> Any:
    if isinstance(out, dict):
        keep = ("new", "fetched", "duplicates", "wire_copies", "alerts", "key", "stories",
                "method", "embed_error", "note")
        return {k: out[k] for k in keep if k in out}
    return out


__all__ = ["NewsService", "background_state", "fetch_unless_running", "start_background"]
