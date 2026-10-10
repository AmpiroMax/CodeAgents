"""Source adapters: RSS/Atom, Google News RSS, Hacker News, GDELT, RSSHub.

Each adapter turns one ``[[source]]`` entry into :class:`RawItem` rows. Feed
URLs go through a conditional GET (ETag / Last-Modified kept in the store);
a ``304 Not Modified`` yields no items.

Google News RSS links point at ``news.google.com/rss/articles/<id>``
redirect pages. :func:`resolve_google_news_url` recovers the publisher URL:
old ids embed it in their base64 payload; new ones need the signature and
timestamp from the article page plus one ``batchexecute`` call. When that
fails the Google link is kept (the item still dedupes by its id and title).
"""

from __future__ import annotations

import base64
import calendar
import html
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote, quote_plus, urlsplit

from codeagents.news.config import NewsSettings, SourceSpec
from codeagents.news.dedup import url_domain
from codeagents.news.http import PoliteClient

HN_TOP = "https://hacker-news.firebaseio.com/v0/topstories.json"
HN_ITEM = "https://hacker-news.firebaseio.com/v0/item/{id}.json"
GDELT_DOC = "https://api.gdeltproject.org/api/v2/doc/doc"
GN_SEARCH = "https://news.google.com/rss/search"
GN_BATCH = "https://news.google.com/_/DotsSplashUi/data/batchexecute"

_GN_REGIONS = {"ru": ("ru", "RU"), "en": ("en-US", "US"), "uk": ("uk", "UA"), "de": ("de", "DE")}
_GDELT_LANGS = {
    "english": "en", "russian": "ru", "ukrainian": "uk", "german": "de", "french": "fr",
    "spanish": "es", "italian": "it", "chinese": "zh", "japanese": "ja", "arabic": "ar",
    "portuguese": "pt", "polish": "pl", "turkish": "tr", "korean": "ko",
}
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_CYRILLIC_RE = re.compile(r"[Ѐ-ӿ]")
_LATIN_RE = re.compile(r"[A-Za-z]")


class SourceError(RuntimeError):
    pass


@dataclass
class RawItem:
    url: str
    title: str
    source: str
    publisher: str = ""
    summary: str = ""
    published: float | None = None
    lang: str = ""
    guid: str = ""
    fetch_text: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SourceResult:
    items: list[RawItem]
    status: str  # ok | not_modified | skipped | error
    feed_url: str = ""
    error: str | None = None
    etag: str | None = None
    last_modified: str | None = None


def clean_text(value: str | None, limit: int = 2000) -> str:
    text = html.unescape(_TAG_RE.sub(" ", value or ""))
    return _WS_RE.sub(" ", text).strip()[:limit]


def guess_lang(text: str, default: str = "") -> str:
    cyr = len(_CYRILLIC_RE.findall(text or ""))
    lat = len(_LATIN_RE.findall(text or ""))
    if cyr + lat < 8:
        return default
    return "ru" if cyr > lat else "en"


def _struct_ts(value: Any) -> float | None:
    if not value:
        return None
    try:
        return float(calendar.timegm(value))
    except (TypeError, ValueError, OverflowError):
        return None


# ── RSS / Atom (also Google News and RSSHub) ─────────────────────────


def _fetch_feed(spec: SourceSpec, url: str, client: PoliteClient, state: dict[str, Any]):
    import feedparser

    response = client.conditional_get(
        url, etag=state.get("etag"), last_modified=state.get("last_modified")
    )
    if response.status_code == 304:
        return None, response
    if response.status_code >= 400:
        raise SourceError(f"HTTP {response.status_code} for {url}")
    parsed = feedparser.parse(response.content)
    if parsed.bozo and not parsed.entries:
        raise SourceError(f"not a feed: {getattr(parsed, 'bozo_exception', '')}")
    return parsed, response


def _feed_items(spec: SourceSpec, parsed: Any, *, lang: str = "") -> list[RawItem]:
    items: list[RawItem] = []
    feed_lang = (parsed.feed.get("language") or "")[:2].lower() if parsed.feed else ""
    for entry in parsed.entries[: max(spec.limit, 1) * 3]:
        link = entry.get("link") or ""
        title = clean_text(entry.get("title"), 500)
        if not link or not title:
            continue
        summary = clean_text(entry.get("summary") or entry.get("description"))
        content = entry.get("content") or []
        if content and isinstance(content, list):
            body = clean_text(content[0].get("value"), 20000)
            if len(body) > len(summary):
                summary = body
        published = _struct_ts(entry.get("published_parsed") or entry.get("updated_parsed"))
        publisher = ""
        source_tag = entry.get("source") or {}
        if isinstance(source_tag, dict):
            publisher = clean_text(source_tag.get("title"), 120)
        items.append(
            RawItem(
                url=link,
                title=title,
                source=spec.name,
                publisher=publisher or url_domain(link),
                summary=summary,
                published=published,
                lang=spec.lang or lang or feed_lang or guess_lang(f"{title} {summary}"),
                guid=str(entry.get("id") or entry.get("guid") or ""),
                fetch_text=spec.fetch_text,
            )
        )
        if len(items) >= spec.limit:
            break
    return items


def fetch_rss(
    spec: SourceSpec, client: PoliteClient, settings: NewsSettings, state: dict[str, Any]
) -> SourceResult:
    return _feed_result(spec, spec.url, client, state)


def _feed_result(
    spec: SourceSpec, url: str, client: PoliteClient, state: dict[str, Any], *, lang: str = ""
) -> SourceResult:
    parsed, response = _fetch_feed(spec, url, client, state)
    validators = {
        "etag": response.headers.get("etag"),
        "last_modified": response.headers.get("last-modified"),
    }
    if parsed is None:
        return SourceResult([], "not_modified", url, **validators)
    return SourceResult(_feed_items(spec, parsed, lang=lang), "ok", url, **validators)


def google_news_url(spec: SourceSpec) -> str:
    lang = (spec.lang or "en").lower()
    hl, gl = _GN_REGIONS.get(lang, (lang, lang.upper()))
    if spec.region:
        gl = spec.region.upper()
    when = f" when:{spec.when}" if spec.when else ""
    q = quote_plus(f"{spec.query}{when}")
    return f"{GN_SEARCH}?q={q}&hl={hl}&gl={gl}&ceid={gl}:{hl.split('-')[0]}"


_GN_SUFFIX_RE = re.compile(r"\s+[-–—]\s+[^-–—]{2,80}$")


def fetch_google_news(
    spec: SourceSpec, client: PoliteClient, settings: NewsSettings, state: dict[str, Any]
) -> SourceResult:
    url = google_news_url(spec)
    result = _feed_result(spec, url, client, state, lang=spec.lang)
    for item in result.items:
        # Titles come as "Headline - Publisher".
        if item.publisher and item.title.endswith(item.publisher):
            item.title = item.title[: -len(item.publisher)].rstrip(" -–—")
        elif _GN_SUFFIX_RE.search(item.title):
            item.title = _GN_SUFFIX_RE.sub("", item.title)
        # The summary is an HTML list of related links: not article text.
        item.summary = ""
        item.extra["google_news"] = True
    return result


def _gn_article_id(url: str) -> str | None:
    parts = urlsplit(url)
    if (parts.hostname or "") != "news.google.com":
        return None
    segments = [s for s in parts.path.split("/") if s]
    if "articles" in segments:
        index = segments.index("articles")
        if index + 1 < len(segments):
            return segments[index + 1]
    if "read" in segments:
        index = segments.index("read")
        if index + 1 < len(segments):
            return segments[index + 1]
    return None


def _gn_decode_inline(article_id: str) -> str | None:
    """Old-style ids carry the target URL inside a base64 protobuf."""
    try:
        raw = base64.urlsafe_b64decode(article_id + "=" * (-len(article_id) % 4))
    except (ValueError, TypeError):
        return None
    if b"AU_yqL" in raw:  # new-style id: needs batchexecute
        return None
    match = re.search(rb"https?://[\x21-\x7e]+", raw)
    if not match:
        return None
    return match.group(0).decode("ascii", errors="ignore")


def resolve_google_news_url(url: str, client: PoliteClient) -> str | None:
    """Publisher URL behind a Google News link, or ``None`` if it cannot be recovered."""
    article_id = _gn_article_id(url)
    if not article_id:
        return None
    inline = _gn_decode_inline(article_id)
    if inline:
        return inline
    signature = timestamp = None
    for page in (
        f"https://news.google.com/articles/{article_id}",
        f"https://news.google.com/rss/articles/{article_id}",
    ):
        try:
            response = client.get(page)
        except Exception:
            continue
        if response.status_code != 200:
            continue
        sig = re.search(r'data-n-a-sg="([^"]+)"', response.text)
        ts = re.search(r'data-n-a-ts="([^"]+)"', response.text)
        if sig and ts:
            signature, timestamp = sig.group(1), ts.group(1)
            break
    if not signature:
        return None
    inner = (
        '["garturlreq",[["X","X",["X","X"],null,null,1,1,"US:en",null,1,null,null,null,'
        'null,null,0,1],"X","X",1,[1,1,1],1,1,null,0,0,null,0],'
        f'"{article_id}",{timestamp},"{signature}"]'
    )
    body = "f.req=" + quote(json.dumps([[["Fbv4je", inner, None, "generic"]]]))
    try:
        response = client.post(
            GN_BATCH,
            content=body.encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"},
        )
        if response.status_code != 200:
            return None
        chunk = response.text.split("\n\n", 1)[1]
        outer = json.loads(chunk)
        decoded = json.loads(outer[0][2])
        target = decoded[1]
    except Exception:  # transport errors or an unexpected payload shape
        return None
    return target if isinstance(target, str) and target.startswith("http") else None


# ── RSSHub (Telegram channels and other sites) ───────────────────────


def fetch_rsshub(
    spec: SourceSpec, client: PoliteClient, settings: NewsSettings, state: dict[str, Any]
) -> SourceResult:
    if not settings.rsshub_base:
        return SourceResult([], "skipped", error="rsshub_base is not set in [settings]")
    route = spec.route if spec.route.startswith("/") else f"/{spec.route}"
    url = settings.rsshub_base.rstrip("/") + route
    result = _feed_result(spec, url, client, state)
    for item in result.items:
        # Telegram posts have no real title: the feed repeats the text.
        if "/telegram/" in route:
            item.title = item.title[:200]
            item.fetch_text = False
            item.publisher = spec.name
    return result


# ── Hacker News (Firebase API) ───────────────────────────────────────


def fetch_hn(
    spec: SourceSpec, client: PoliteClient, settings: NewsSettings, state: dict[str, Any]
) -> SourceResult:
    response = client.get(HN_TOP)
    if response.status_code >= 400:
        raise SourceError(f"HTTP {response.status_code} for {HN_TOP}")
    ids = [int(i) for i in response.json()[: max(spec.limit, 1)]]

    def _item(item_id: int) -> dict[str, Any] | None:
        try:
            r = client.get(HN_ITEM.format(id=item_id))
            return r.json() if r.status_code == 200 else None
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(_item, ids))
    items: list[RawItem] = []
    for row in rows:
        if not row or row.get("type") != "story" or row.get("dead") or row.get("deleted"):
            continue
        score = int(row.get("score") or 0)
        if score < spec.min_score:
            continue
        hn_url = f"https://news.ycombinator.com/item?id={row['id']}"
        url = row.get("url") or hn_url
        title = clean_text(row.get("title"), 500)
        if not title:
            continue
        items.append(
            RawItem(
                url=url,
                title=title,
                source=spec.name,
                publisher=url_domain(url) if row.get("url") else "news.ycombinator.com",
                summary=clean_text(row.get("text")),
                published=float(row["time"]) if row.get("time") else None,
                lang=spec.lang or "en",
                guid=f"hn:{row['id']}",
                fetch_text=spec.fetch_text and bool(row.get("url")),
                extra={"hn_url": hn_url, "score": score, "comments": row.get("descendants", 0)},
            )
        )
    return SourceResult(items, "ok", HN_TOP)


# ── GDELT DOC 2.0 ─────────────────────────────────────────────────────


def gdelt_url(spec: SourceSpec) -> str:
    return (
        f"{GDELT_DOC}?query={quote(spec.query)}&mode=ArtList&format=json"
        f"&maxrecords={min(max(spec.limit, 1), 250)}&timespan={spec.timespan or '1d'}"
        "&sort=DateDesc"
    )


def _gdelt_time(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def fetch_gdelt(
    spec: SourceSpec, client: PoliteClient, settings: NewsSettings, state: dict[str, Any]
) -> SourceResult:
    url = gdelt_url(spec)
    response = client.get(url)
    if response.status_code >= 400:
        raise SourceError(f"HTTP {response.status_code} for GDELT")
    try:
        payload = response.json()
    except ValueError as exc:
        # GDELT answers query errors with plain text.
        raise SourceError(f"GDELT: {response.text.strip()[:200]}") from exc
    items: list[RawItem] = []
    for row in payload.get("articles") or []:
        link = row.get("url") or ""
        title = clean_text(row.get("title"), 500)
        if not link or not title:
            continue
        lang = _GDELT_LANGS.get(str(row.get("language") or "").lower(), "")
        items.append(
            RawItem(
                url=link,
                title=title,
                source=spec.name,
                publisher=row.get("domain") or url_domain(link),
                published=_gdelt_time(row.get("seendate")),
                lang=spec.lang or lang or guess_lang(title),
                fetch_text=spec.fetch_text,
                extra={"country": row.get("sourcecountry") or ""},
            )
        )
    return SourceResult(items, "ok", url)


ADAPTERS = {
    "rss": fetch_rss,
    "google_news": fetch_google_news,
    "hn": fetch_hn,
    "gdelt": fetch_gdelt,
    "rsshub": fetch_rsshub,
}


def feed_url(spec: SourceSpec, settings: NewsSettings) -> str:
    """The URL whose HTTP state is tracked for ``spec``."""
    if spec.kind == "rss":
        return spec.url
    if spec.kind == "google_news":
        return google_news_url(spec)
    if spec.kind == "hn":
        return HN_TOP
    if spec.kind == "gdelt":
        return gdelt_url(spec)
    if spec.kind == "rsshub":
        route = spec.route if spec.route.startswith("/") else f"/{spec.route}"
        return (settings.rsshub_base or "rsshub:").rstrip("/") + route
    return spec.url


def fetch_source(
    spec: SourceSpec, client: PoliteClient, settings: NewsSettings, state: dict[str, Any]
) -> SourceResult:
    adapter = ADAPTERS[spec.kind]
    try:
        result = adapter(spec, client, settings, state)
    except Exception as exc:  # one broken feed must not stop the run
        return SourceResult([], "error", feed_url(spec, settings), error=str(exc)[:300])
    result.feed_url = result.feed_url or feed_url(spec, settings)
    return result


__all__ = [
    "ADAPTERS",
    "RawItem",
    "SourceResult",
    "clean_text",
    "feed_url",
    "fetch_source",
    "gdelt_url",
    "google_news_url",
    "guess_lang",
    "resolve_google_news_url",
]
