"""Digest: windows, map-reduce with a fake model, fallbacks, rendering, files."""

from __future__ import annotations

import time
from datetime import datetime, timedelta

import pytest

from codeagents.news.config import NewsConfig, NewsSettings
from codeagents.news.digest import (
    Digest,
    build_digest,
    digest_window,
    list_digests,
    load_digest,
    parse_story_reply,
    render_html,
    render_markdown,
    run_digest,
    save_digest,
)
from codeagents.news.store import Article, NewsStore

from news_fakes import news_paths

NOW = time.time()
CFG = NewsConfig(settings=NewsSettings(digest_clusters=5, digest_lang="ru"), sources=())


def _seed(store: NewsStore) -> dict[str, int]:
    """Two-outlet election story (3 articles) and a single-outlet robot story."""
    clusters = {}
    rows = [
        ("election", "Election turnout hits record", "alpha.example", "Turnout was 71%."),
        ("election", "Record turnout in national election", "beta.example", "Queues everywhere."),
        ("election", "Officials extend voting hours", "beta.example", "Hours extended to 22:00."),
        ("robot", "Robot folds <laundry>", "alpha.example", "A lab robot folds towels."),
    ]
    for n, (story, title, publisher, summary) in enumerate(rows):
        aid = store.add_article(url=f"https://{publisher}/{n}?q=1&x=2", title=title, source="S",
                                publisher=publisher, summary=summary, fetched=NOW,
                                ts=NOW - 600 * (n + 1))
        if story not in clusters:
            clusters[story] = store.create_cluster(title=title, centroid=None, model=None, ts=NOW)
        store.set_cluster([aid], clusters[story])
    store.refresh_cluster_stats(clusters.values())
    return clusters


def test_digest_window_today_past_and_week() -> None:
    now = datetime(2026, 10, 10, 7, 30).timestamp()
    start, end, key = digest_window("day", None, now=now)
    assert key == "daily-2026-10-10" and end == now and end - start == 86400
    start, end, key = digest_window("day", "2026-10-08", now=now)
    assert key == "daily-2026-10-08"
    assert datetime.fromtimestamp(start) == datetime(2026, 10, 8)
    assert datetime.fromtimestamp(end) == datetime(2026, 10, 9)
    _, _, key = digest_window("day", "yesterday", now=now)
    assert key == "daily-2026-10-09"
    start, end, key = digest_window("week", None, now=now)
    assert key == "weekly-2026-10-10" and end - start == 7 * 86400
    with pytest.raises(ValueError):
        digest_window("day", "2026-10-11", now=now)
    with pytest.raises(ValueError):
        digest_window("month", None, now=now)


def _article(n: int, publisher: str) -> Article:
    return Article(id=n, url=f"https://{publisher}/{n}", title=f"t{n}", source="S", ts=NOW,
                   fetched=NOW, publisher=publisher)


def test_parse_story_reply_maps_markers_to_links() -> None:
    articles = [_article(1, "alpha.example"), _article(2, "beta.example")]
    reply = (
        "<think>hmm</think>\nTITLE: **Явка рекордная**\n"
        "- Явка составила 71% [1][2].\n"
        "* Участки работали до 22:00 [2]\n"
        "- Без ссылки\n"
        "- Ссылка вне диапазона [7]\n"
        "- Четвёртый пункт [1]\n"
    )
    title, bullets = parse_story_reply(reply, articles)
    assert title == "Явка рекордная"
    assert len(bullets) == 3
    assert bullets[0].text == "Явка составила 71%."
    assert [l.publisher for l in bullets[0].sources] == ["alpha.example", "beta.example"]
    assert [l.url for l in bullets[1].sources] == ["https://beta.example/2"]
    # No (valid) marker → the lead article is cited rather than nothing.
    assert [l.publisher for l in bullets[2].sources] == ["alpha.example"]


def test_build_digest_with_fake_model(tmp_path) -> None:
    store = NewsStore(tmp_path / "n.sqlite3")
    clusters = _seed(store)
    systems: list[str] = []

    def llm(system: str, prompt: str, max_tokens: int) -> str:
        systems.append(system)
        if "overview" in prompt:
            return "Главное: рекордная явка."
        if "Election" in prompt or "election" in prompt:
            return "TITLE: Рекордная явка\n- Явка 71% [1]\n- Очереди [2]\n- Продлили часы [3]"
        return "TITLE: Робот складывает бельё\n- Робот складывает полотенца [1]"

    digest = build_digest(store, cfg=CFG, period="day", llm=llm, model_name="gemma4:31b",
                          now=NOW)
    assert digest.method == "llm" and digest.model == "gemma4:31b"
    assert [s.id for s in digest.stories] == [clusters["election"], clusters["robot"]]
    election, robot = digest.stories
    assert election.title == "Рекордная явка" and election.sources == 2 and election.size == 3
    assert not election.single_source and robot.single_source
    assert digest.overview == "Главное: рекордная явка."
    assert all("Russian" in system for system in systems)  # digest_lang = "ru"
    assert len(systems) == 3  # two stories (map) + one overview (reduce)
    assert digest.articles == 4 and digest.clusters == 2

    md = render_markdown(digest)
    assert "## Главное" in md and "## 1. Рекордная явка" in md
    assert "**один источник**" in md
    assert "[alpha.example](https://alpha.example/" in md

    html = render_html(digest)
    assert "один источник" in html and 'class="warn"' in html
    assert "&amp;x=2" in html  # URLs are escaped inside attributes
    assert "<laundry>" not in html
    store.close()


def test_build_digest_falls_back_when_model_fails(tmp_path) -> None:
    store = NewsStore(tmp_path / "n.sqlite3")
    _seed(store)
    calls = []

    def broken(system: str, prompt: str, max_tokens: int) -> str:
        calls.append(1)
        raise RuntimeError("model not loaded")

    digest = build_digest(store, cfg=CFG, period="day", llm=broken, now=NOW)
    assert digest.method == "extractive" and digest.model == ""
    assert len(calls) == 2  # gave up after two failures, no overview call
    assert digest.stories[0].bullets[0].sources
    assert "без модели" in render_markdown(digest)
    store.close()


def test_save_load_list_and_run_digest(tmp_path) -> None:
    paths = news_paths(tmp_path, sources='[settings]\ndigest_lang = "en"\n')
    store = NewsStore(paths.db)
    _seed(store)
    store.close()
    notes = []
    result = run_digest(paths=paths, use_llm=False, now=NOW,
                        notifier=lambda t, m, u=None: notes.append((t, m)))
    today = datetime.fromtimestamp(NOW).date().isoformat()
    assert result["key"] == f"daily-{today}" and result["method"] == "extractive"
    assert set(result["paths"]) == {"md", "html", "json"}
    assert notes and notes[0][0] == "CodeAgents · News digest"
    loaded = load_digest(paths.digests_dir, result["key"])
    assert loaded["stories"] == 2 and loaded["method"] == "extractive"
    assert loaded["markdown"].startswith("# News digest")
    listed = list_digests(paths.digests_dir)
    assert listed[0]["key"] == result["key"] and listed[0]["period"] == "day"
    assert load_digest(paths.digests_dir, "daily-1999-01-01") is None


def test_empty_digest_and_roundtrip(tmp_path) -> None:
    store = NewsStore(tmp_path / "n.sqlite3")
    digest = build_digest(store, cfg=CFG, period="week", now=NOW)
    assert digest.stories == [] and digest.key.startswith("weekly-")
    assert "codeagents news fetch" in render_markdown(digest)
    saved = save_digest(digest, tmp_path / "d")
    import json

    raw = json.loads(open(saved["json"], encoding="utf-8").read())
    assert Digest.from_dict(raw).key == digest.key
    assert datetime.fromtimestamp(digest.end) - datetime.fromtimestamp(digest.start) == timedelta(days=7)
    store.close()
