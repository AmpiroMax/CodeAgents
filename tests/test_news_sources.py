"""Source adapters against a mocked HTTP transport (no network)."""

from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from urllib.parse import parse_qs, unquote

import httpx

from codeagents.news.config import NewsSettings, SourceSpec
from codeagents.news.sources import (
    GN_BATCH,
    HN_ITEM,
    HN_TOP,
    fetch_source,
    gdelt_url,
    google_news_url,
    guess_lang,
    resolve_google_news_url,
)

from news_fakes import mock_client, rss

SETTINGS = NewsSettings()


def test_rss_items_and_conditional_get() -> None:
    feed = rss(
        [
            {"title": "Robot wins race", "link": "https://a.example/r1", "summary": "<b>Fast</b> robot",
             "ts": 1_760_000_000},
            {"title": "Second", "link": "https://a.example/r2"},
        ],
        lang="en-gb",
    )
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("if-none-match") == '"v1"':
            return httpx.Response(304)
        return httpx.Response(200, content=feed, headers={"etag": '"v1"'})

    client = mock_client({"https://a.example/feed": handler}, calls=calls)
    spec = SourceSpec(name="A", kind="rss", url="https://a.example/feed")
    first = fetch_source(spec, client, SETTINGS, {})
    assert first.status == "ok" and first.etag == '"v1"'
    assert [i.title for i in first.items] == ["Robot wins race", "Second"]
    item = first.items[0]
    assert item.summary == "Fast robot"
    assert item.published == 1_760_000_000
    assert item.lang == "en"
    assert item.publisher == "a.example"
    again = fetch_source(spec, client, SETTINGS, {"etag": first.etag})
    assert again.status == "not_modified" and again.items == []
    assert calls[-1].headers["if-none-match"] == '"v1"'


def test_broken_source_reports_error_instead_of_raising() -> None:
    client = mock_client({"https://bad.example/feed": httpx.Response(500)})
    result = fetch_source(SourceSpec(name="Bad", kind="rss", url="https://bad.example/feed"),
                          client, SETTINGS, {})
    assert result.status == "error" and "500" in (result.error or "")


def test_google_news_url_and_titles() -> None:
    ru = google_news_url(SourceSpec(name="g", kind="google_news", query="ИИ модели", lang="ru"))
    assert ru.startswith("https://news.google.com/rss/search?q=")
    assert "hl=ru&gl=RU&ceid=RU:ru" in ru
    assert "when%3A1d" in ru
    en = google_news_url(SourceSpec(name="g", kind="google_news", query="ai", lang="en"))
    assert "hl=en-US&gl=US&ceid=US:en" in en

    feed = (
        '<?xml version="1.0"?><rss version="2.0"><channel><title>g</title><item>'
        "<title>Big robot news - Reuters</title>"
        "<link>https://news.google.com/rss/articles/ABC?oc=5</link><guid>ABC</guid>"
        '<description>&lt;ol&gt;&lt;li&gt;related&lt;/li&gt;&lt;/ol&gt;</description>'
        '<source url="https://www.reuters.com">Reuters</source>'
        "</item></channel></rss>"
    ).encode()
    spec = SourceSpec(name="g", kind="google_news", query="robot", lang="en")
    client = mock_client({google_news_url(spec): feed})
    result = fetch_source(spec, client, SETTINGS, {})
    item = result.items[0]
    assert item.title == "Big robot news"
    assert item.publisher == "Reuters"
    assert item.summary == ""
    assert item.extra["google_news"] is True


def _old_style_id(url: str) -> str:
    payload = b"\x08\x13\x22" + bytes([len(url)]) + url.encode() + b"\xd2\x01\x00"
    return base64.urlsafe_b64encode(payload).decode().rstrip("=")


def test_resolve_google_news_old_style_id_offline() -> None:
    target = "https://www.example.org/2026/10/story-123"
    link = f"https://news.google.com/rss/articles/{_old_style_id(target)}?oc=5"
    client = mock_client({})  # any request would 404
    assert resolve_google_news_url(link, client) == target
    assert resolve_google_news_url("https://example.org/not-google", client) is None


def test_resolve_google_news_new_style_via_batchexecute() -> None:
    article_id = base64.urlsafe_b64encode(b"\x08\x13AU_yqLnewstyleid").decode().rstrip("=")
    page = '<c-wiz><div jscontroller="x" data-n-a-sg="SIG123" data-n-a-ts="1760000000"></div>'
    seen: dict[str, str] = {}

    def batch(request: httpx.Request) -> httpx.Response:
        body = parse_qs(request.content.decode())["f.req"][0]
        seen["req"] = unquote(body)
        inner = json.dumps(["garturlres", "https://publisher.example/a/1", 1])
        text = ")]}'\n\n" + json.dumps([["wrb.fr", "Fbv4je", inner, None, None, None, "generic"]])
        return httpx.Response(200, text=text)

    client = mock_client({
        f"https://news.google.com/articles/{article_id}": page.encode(),
        GN_BATCH: batch,
    })
    link = f"https://news.google.com/rss/articles/{article_id}?oc=5"
    assert resolve_google_news_url(link, client) == "https://publisher.example/a/1"
    assert "SIG123" in seen["req"] and "1760000000" in seen["req"]


def test_hacker_news_filters_by_score_and_links_discussion() -> None:
    items = {
        1: {"id": 1, "type": "story", "title": "Show HN: robot", "url": "https://x.dev/r",
            "score": 150, "time": 1_760_000_000, "descendants": 12},
        2: {"id": 2, "type": "story", "title": "Low score", "url": "https://y.dev", "score": 3},
        3: {"id": 3, "type": "story", "title": "Ask HN: models?", "score": 200, "text": "<p>Hi</p>"},
        4: {"id": 4, "type": "job", "title": "Hiring", "score": 500},
    }
    routes = {HN_TOP: json.dumps(list(items)).encode()}
    for item_id, row in items.items():
        routes[HN_ITEM.format(id=item_id)] = httpx.Response(200, json=row)
    client = mock_client(routes)
    result = fetch_source(SourceSpec(name="HN", kind="hn", limit=10, min_score=100), client,
                          SETTINGS, {})
    assert [i.title for i in result.items] == ["Show HN: robot", "Ask HN: models?"]
    first, ask = result.items
    assert first.guid == "hn:1" and first.extra["score"] == 150
    assert first.publisher == "x.dev"
    assert ask.url == "https://news.ycombinator.com/item?id=3"
    assert ask.fetch_text is False and ask.summary == "Hi"


def test_gdelt_articles_and_text_errors() -> None:
    spec = SourceSpec(name="G", kind="gdelt", query='"robot" sourcelang:russian', limit=5)
    payload = {"articles": [
        {"url": "https://ru.example/1", "title": "Робот", "seendate": "20261010T120000Z",
         "domain": "ru.example", "language": "Russian", "sourcecountry": "Russia"},
        {"url": "", "title": "no url"},
    ]}
    client = mock_client({gdelt_url(spec): httpx.Response(200, json=payload)})
    result = fetch_source(spec, client, SETTINGS, {})
    assert len(result.items) == 1
    item = result.items[0]
    assert item.lang == "ru" and item.publisher == "ru.example"
    assert item.published == datetime(2026, 10, 10, 12, tzinfo=timezone.utc).timestamp()
    assert "maxrecords=5" in gdelt_url(spec) and "mode=ArtList" in gdelt_url(spec)

    bad = mock_client({gdelt_url(spec): httpx.Response(200, text="Your search was too short")})
    failed = fetch_source(spec, bad, SETTINGS, {})
    assert failed.status == "error" and "too short" in failed.error


def test_rsshub_needs_base_url() -> None:
    spec = SourceSpec(name="tg", kind="rsshub", route="/telegram/channel/durov")
    skipped = fetch_source(spec, mock_client({}), SETTINGS, {})
    assert skipped.status == "skipped"
    feed = rss([{"title": "Post text " * 40, "link": "https://t.me/durov/1"}])
    client = mock_client({"http://hub.local:1200/telegram/channel/durov": feed})
    result = fetch_source(spec, client, NewsSettings(rsshub_base="http://hub.local:1200/"), {})
    assert result.status == "ok"
    assert len(result.items[0].title) <= 200
    assert result.items[0].fetch_text is False


def test_guess_lang() -> None:
    assert guess_lang("Новости о роботах и моделях") == "ru"
    assert guess_lang("News about robots and models") == "en"
    assert guess_lang("42", default="xx") == "xx"
