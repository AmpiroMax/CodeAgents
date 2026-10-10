"""One fetch run: sources → dedupe → text → store → embed → cluster → alerts.

``run_fetch`` is what ``codeagents news fetch`` (and the scheduler's
``news-fetch`` job) executes:

1. pull every enabled source (conditional GET; one broken feed only marks
   its own row in the ``feeds`` table);
2. drop exact duplicates — canonical URL, original link, per-source GUID;
3. resolve Google News redirect links (budget ``max_resolve``);
4. extract article text with trafilatura when the feed carried only a
   teaser (budget ``max_text_fetch``, polite per-host delays);
5. detect wire copies with MinHash LSH (and identical long titles) and
   store everything;
6. embed new articles (plus a backfill of recent ones missing a vector for
   the current model) and attach them to story clusters;
7. match the watchlist and notify new hits.

A file lock keeps two fetches (launchd + a click in the GUI) from running
at once.
"""

from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from codeagents.news.cluster import assign_online, recluster
from codeagents.news.config import (
    NewsConfig,
    NewsPaths,
    WatchTopic,
    default_paths,
    load_news_config,
    load_watchlists,
)
from codeagents.news.dedup import (
    NearDuplicateIndex,
    canonical_url,
    display_url,
    minhash,
    minhash_to_bytes,
    url_domain,
)
from codeagents.news.embed import Embedder, build_embedder
from codeagents.news.http import PoliteClient, fetch_text
from codeagents.news.sources import RawItem, feed_url, fetch_source, resolve_google_news_url
from codeagents.news.store import NewsStore
from codeagents.news.watch import (
    Notifier,
    build_notifier,
    match_articles,
    send_alerts,
    topic_vectors,
)
from codeagents.platform.filelock import try_lock

# A teaser shorter than this is replaced by the extracted article text.
TEASER_CHARS = 600
NEAR_DUP_DAYS = 7
TITLE_DUP_HOURS = 72
TITLE_DUP_MIN_WORDS = 6
ALERT_MAX_AGE = 24 * 3600
_DEFAULT = object()
_WORDS_RE = re.compile(r"\w+", re.UNICODE)


def _norm_title(title: str) -> str:
    return " ".join(w.lower() for w in _WORDS_RE.findall(title or ""))


def _plausible_ts(published: float | None, now: float) -> float:
    if published and 0 < published <= now + 3600:
        return published
    return now


def _guid_key(item: RawItem) -> str:
    # RSS GUIDs are only unique within one feed.
    if not item.guid:
        return ""
    return item.guid if item.guid.startswith("hn:") else f"{item.source}::{item.guid}"


def _say(log: Callable[[str], None] | None, message: str) -> None:
    if log is not None:
        log(message)


def run_fetch(
    *,
    config: NewsConfig | None = None,
    paths: NewsPaths | None = None,
    store: NewsStore | None = None,
    client: PoliteClient | None = None,
    embedder: Embedder | None | object = _DEFAULT,
    notifier: Notifier | None | object = _DEFAULT,
    topics: list[WatchTopic] | None = None,
    only: list[str] | None = None,
    with_text: bool = True,
    now: float | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run one fetch; raises :class:`LockBusyError` if another fetch is running."""
    paths = paths or default_paths()
    cfg = config or load_news_config(paths.sources)
    with try_lock(paths.fetch_lock):
        own_store = store is None
        own_client = client is None
        store = store or NewsStore(paths.db)
        client = client or PoliteClient(host_delay=cfg.settings.host_delay)
        try:
            if embedder is _DEFAULT:
                embedder = build_embedder(None, cfg.settings)
            if notifier is _DEFAULT:
                notifier = build_notifier(cfg.settings.notify)
            if topics is None:
                topics = load_watchlists(paths.watchlists, seed=paths.watchlists_seed)
            return _run(
                cfg,
                store,
                client,
                embedder,  # type: ignore[arg-type]
                notifier,  # type: ignore[arg-type]
                topics,
                only=only,
                with_text=with_text,
                now=now or time.time(),
                log=log,
            )
        finally:
            if own_client:
                client.close()
            if own_store:
                store.close()


def _collect(cfg: NewsConfig, store: NewsStore, client: PoliteClient, only, report, log):
    settings = cfg.settings
    specs = [s for s in cfg.enabled_sources() if not only or s.name in only]
    if only:
        missing = sorted(set(only) - {s.name for s in specs})
        if missing:
            raise ValueError(f"unknown or disabled source(s): {', '.join(missing)}")

    def _one(spec):
        state = store.feed_state(feed_url(spec, settings))
        return spec, fetch_source(spec, client, settings, state)

    items: list[RawItem] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for spec, result in pool.map(_one, specs):
            report["sources"][spec.name] = {
                "status": result.status,
                "items": len(result.items),
                **({"error": result.error} if result.error else {}),
            }
            if result.status != "skipped":
                store.save_feed_state(
                    result.feed_url,
                    source=spec.name,
                    status=result.status,
                    etag=result.etag,
                    last_modified=result.last_modified,
                    new_items=len(result.items),
                    error=result.error,
                    keep_validators=result.status != "ok",
                )
            _say(log, f"  {spec.name}: {result.status}, {len(result.items)} items"
                 + (f" ({result.error})" if result.error else ""))
            items.extend(result.items)
    return items


def _run(
    cfg: NewsConfig,
    store: NewsStore,
    client: PoliteClient,
    embedder: Embedder | None,
    notifier: Notifier | None,
    topics: list[WatchTopic],
    *,
    only: list[str] | None,
    with_text: bool,
    now: float,
    log: Callable[[str], None] | None,
) -> dict[str, Any]:
    settings = cfg.settings
    report: dict[str, Any] = {
        "started": now,
        "sources": {},
        "fetched": 0,
        "new": 0,
        "duplicates": 0,
        "wire_copies": 0,
        "resolved": 0,
        "texts": 0,
        "embedded": 0,
        "clusters": {},
        "alerts": 0,
    }
    _say(log, "news: fetching sources")
    collected = _collect(cfg, store, client, only, report, log)
    report["fetched"] = len(collected)

    # ── exact duplicates ────────────────────────────────────────────
    known_urls = store.known_urls(
        [canonical_url(i.url) for i in collected] + [i.url for i in collected]
    )
    known_guids = store.known_guids([_guid_key(i) for i in collected])
    seen_urls: set[str] = set()
    seen_guids: set[str] = set()
    fresh: list[tuple[RawItem, str]] = []

    def _is_dup(item: RawItem, canon: str) -> bool:
        guid = _guid_key(item)
        return (
            canon in known_urls
            or item.url in known_urls
            or canon in seen_urls
            or (bool(guid) and (guid in known_guids or guid in seen_guids))
        )

    for item in collected:
        canon = canonical_url(item.url)
        if not canon or _is_dup(item, canon):
            report["duplicates"] += 1
            continue
        seen_urls.add(canon)
        if item.guid:
            seen_guids.add(_guid_key(item))
        fresh.append((item, canon))

    # ── Google News links → publisher URLs ──────────────────────────
    budget = settings.max_resolve
    resolved: list[tuple[RawItem, str]] = []
    for item, canon in fresh:
        if item.extra.get("google_news"):
            item.extra["google_news_url"] = item.url
            target = resolve_google_news_url(item.url, client) if budget > 0 else None
            budget -= 1
            if target:
                report["resolved"] += 1
                new_canon = canonical_url(target)
                if new_canon in seen_urls or store.known_urls([new_canon]):
                    report["duplicates"] += 1
                    continue
                seen_urls.add(new_canon)
                item.url, canon = target, new_canon
                item.publisher = item.publisher or url_domain(target)
            else:
                item.fetch_text = False  # the Google page has no article text
        resolved.append((item, canon))

    # ── article text ────────────────────────────────────────────────
    texts: dict[int, str] = {}
    if with_text and settings.max_text_fetch > 0:
        wanted = [
            n for n, (item, _) in enumerate(resolved)
            if item.fetch_text and len(item.summary) < TEASER_CHARS
        ][: settings.max_text_fetch]

        def _text(n: int) -> tuple[int, str]:
            try:
                return n, fetch_text(resolved[n][0].url, client=client)[1]
            except Exception:
                return n, ""

        with ThreadPoolExecutor(max_workers=6) as pool:
            for n, text in pool.map(_text, wanted):
                if text:
                    texts[n] = text
        report["texts"] = len(texts)

    # ── store, with wire-copy detection ─────────────────────────────
    index = NearDuplicateIndex.from_rows(
        store.recent_minhashes(now - NEAR_DUP_DAYS * 86400), threshold=settings.dedup_threshold
    )
    titles = {
        _norm_title(a.title): a.id
        for a in store.articles_between(now - TITLE_DUP_HOURS * 3600, include_dups=False)
    }
    order = sorted(range(len(resolved)), key=lambda n: resolved[n][0].published or now)
    new_ids: list[int] = []
    for n in order:
        item, canon = resolved[n]
        text = texts.get(n, "")
        # Body only: outlets retitle agency copy far more than they edit it.
        mh = minhash(text or item.summary)
        dup_of = index.match(mh)
        title_key = _norm_title(item.title)
        if dup_of is None and len(title_key.split()) >= TITLE_DUP_MIN_WORDS:
            dup_of = titles.get(title_key)
        article_id = store.add_article(
            url=canon,
            # Google News items keep their redirect link so the next run
            # recognises them without resolving again.
            orig_url=item.extra.get("google_news_url") or (item.url if item.url != canon else None),
            link=display_url(item.url),
            guid=_guid_key(item) or None,
            source=item.source,
            publisher=item.publisher or url_domain(item.url),
            title=item.title,
            summary=item.summary or None,
            text=text or None,
            lang=item.lang or None,
            published=item.published,
            fetched=now,
            ts=_plausible_ts(item.published, now),
            dup_of=int(dup_of) if dup_of is not None else None,
            minhash=minhash_to_bytes(mh) if mh is not None and dup_of is None else None,
            extra={k: v for k, v in item.extra.items() if k != "google_news"} or None,
        )
        if article_id is None:
            report["duplicates"] += 1
            continue
        new_ids.append(article_id)
        if dup_of is not None:
            report["wire_copies"] += 1
        else:
            index.add(article_id, mh)
            if len(title_key.split()) >= TITLE_DUP_MIN_WORDS:
                titles.setdefault(title_key, article_id)
    report["new"] = len(new_ids)
    _say(log, f"news: {len(new_ids)} new ({report['wire_copies']} wire copies), "
              f"{report['duplicates']} duplicates, {report['texts']} texts")

    # ── embeddings + clusters ───────────────────────────────────────
    model, backfilled = _embed(store, embedder, new_ids, settings, now, report, log)
    window = settings.cluster_window_hours * 3600
    report["clusters"] = assign_online(
        store,
        new_ids + backfilled,
        model=model,
        threshold=settings.cluster_threshold,
        window_hours=settings.cluster_window_hours,
    )

    # ── watchlist alerts ────────────────────────────────────────────
    if topics and new_ids:
        recent = [
            a for a in store.articles(new_ids)
            if a.ts >= now - ALERT_MAX_AGE and a.dup_of is None  # copies repeat the original
        ]
        vectors = topic_vectors(store, topics, embedder) if model else {}
        matches = match_articles(store, recent, topics, vectors=vectors, model=model)
        report["matches"] = len(matches)
        report["alerts"] = send_alerts(store, matches, topics, notifier)

    # ── housekeeping ────────────────────────────────────────────────
    last_prune = float(store.meta_get("last_prune") or 0)
    if settings.retention_days > 0 and now - last_prune > 86400:
        report["pruned"] = store.prune(now - settings.retention_days * 86400)
        store.meta_set("last_prune", str(now))
    report["finished"] = time.time()
    report["window_hours"] = window / 3600
    store.meta_set("last_fetch", json.dumps(report, ensure_ascii=False))
    return report


def _embed(
    store: NewsStore,
    embedder: Embedder | None,
    new_ids: list[int],
    settings,
    now: float,
    report: dict[str, Any],
    log,
) -> tuple[str | None, list[int]]:
    """Embed new + backfill articles → ``(model used or None, backfilled ids)``."""
    if embedder is None:
        return None, []
    since = now - settings.cluster_window_hours * 3600
    stored = store.meta_get("embed_model")
    hint = stored or (embedder.candidates[0] if embedder.candidates else "")
    targets = [a for a in store.articles(new_ids) if a.dup_of is None]
    target_ids = {a.id for a in targets}
    backfill = [
        a for a in store.needs_embedding(model=hint, since=since, limit=settings.embed_backfill)
        if a.id not in target_ids
    ]
    batch = targets + backfill
    if not batch:
        return stored or None, []
    vectors = embedder.embed([a.content() for a in batch])
    if vectors is None or embedder.model is None:
        report["embed_error"] = embedder.error
        _say(log, f"news: embeddings unavailable ({embedder.error}); clustering by duplicates only")
        return None, []
    for article, vec in zip(batch, vectors):
        store.set_embedding(article.id, vec, embedder.model)
    if embedder.model != stored:
        store.meta_set("embed_model", embedder.model)
    report["embedded"] = len(batch)
    report["embed_model"] = embedder.model
    return embedder.model, [a.id for a in backfill]


def run_recluster(
    *,
    paths: NewsPaths | None = None,
    config: NewsConfig | None = None,
    store: NewsStore | None = None,
    days: float = 7.0,
    now: float | None = None,
) -> dict[str, Any]:
    paths = paths or default_paths()
    cfg = config or load_news_config(paths.sources)
    own = store is None
    store = store or NewsStore(paths.db)
    try:
        model = store.meta_get("embed_model")
        if not model:
            return {"articles": 0, "clusters": 0, "changed": 0, "note": "no embeddings yet"}
        with try_lock(paths.fetch_lock):
            result = recluster(
                store,
                model=model,
                since=(now or time.time()) - days * 86400,
                threshold=cfg.settings.cluster_threshold,
            )
        result["model"] = model
        return result
    finally:
        if own:
            store.close()


def print_log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


__all__ = ["print_log", "run_fetch", "run_recluster"]
