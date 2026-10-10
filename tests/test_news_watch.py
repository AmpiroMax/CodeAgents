"""Watchlist config, keyword matching and notification transports."""

from __future__ import annotations

import pytest

from codeagents.news import watch as watch_mod
from codeagents.news.config import (
    NotifySettings,
    WatchTopic,
    dump_watchlists,
    load_news_config,
    load_watchlists,
    parse_keywords,
    save_watchlists,
)
from codeagents.news.watch import build_notifier, keyword_hits


def test_keyword_hits_respect_word_starts() -> None:
    ai = WatchTopic(name="AI", keywords=("ИИ", "AI", "робот"))
    assert keyword_hits(ai, "Новые ИИ-агенты") == ["ИИ"]
    assert keyword_hits(ai, "ремонт линии электропередачи") == []
    assert keyword_hits(ai, "Airbus delivers jets") == []
    assert keyword_hits(ai, "OpenAI and AI safety") == ["AI"]
    assert keyword_hits(ai, "Роботы на складе") == ["робот"]


def test_watchlist_dump_roundtrip(tmp_path) -> None:
    topics = [
        WatchTopic(name='Quote "test"', keywords=("a\\b", "кириллица"), threshold=0.55),
        WatchTopic(name="Quiet", keywords=(), notify=False),
    ]
    path = tmp_path / "w.toml"
    save_watchlists(topics, path)
    assert load_watchlists(path) == topics
    assert dump_watchlists([]).startswith("# News watchlist")
    assert parse_keywords("a, b\nc, A") == ("a", "b", "c")
    assert parse_keywords(["x", " y "]) == ("x", "y")
    with pytest.raises(ValueError):
        parse_keywords(42)
    (tmp_path / "bad.toml").write_text('[[topic]]\nname = "x"\ncolour = 1\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_watchlists(tmp_path / "bad.toml")


def test_sources_config_validation(tmp_path) -> None:
    path = tmp_path / "s.toml"
    path.write_text('[[source]]\nname = "x"\nkind = "telepathy"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="kind"):
        load_news_config(path)
    path.write_text('[settings]\nbogus = 1\n', encoding="utf-8")
    with pytest.raises(ValueError, match="bogus"):
        load_news_config(path)
    path.write_text('[[source]]\nname = "x"\nkind = "hn"\n[[source]]\nname = "x"\nkind = "hn"\n',
                    encoding="utf-8")
    with pytest.raises(ValueError, match="twice"):
        load_news_config(path)
    assert load_news_config(tmp_path / "missing.toml").sources == ()


def test_shipped_configs_load() -> None:
    from codeagents.core.config import PROJECT_ROOT

    cfg = load_news_config(PROJECT_ROOT / "registry" / "news" / "sources.toml")
    kinds = {s.kind for s in cfg.sources}
    assert {"rss", "google_news", "hn", "gdelt", "rsshub"} <= kinds
    assert {s.lang for s in cfg.enabled_sources() if s.kind == "rss"} == {"ru", "en"}
    assert load_watchlists(PROJECT_ROOT / "registry" / "news" / "watchlists.toml")
    from codeagents.jobs.runner import load_jobs

    jobs = {j.name: j for j in load_jobs(PROJECT_ROOT / "registry" / "jobs.toml")}
    assert jobs["news-fetch"].schedule.every == 1800
    assert jobs["news-digest-daily"].schedule.cron.expr == "30 7 * * *"
    assert jobs["nightly-regression"].enabled is False
    assert jobs["nightly-regression"].command == "codeagents bench nightly"


def test_notifier_uses_argv_for_osascript_and_json_for_ntfy(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(watch_mod.sys, "platform", "darwin")
    monkeypatch.setattr(watch_mod.subprocess, "run", lambda argv, **kw: calls.append(argv))
    posts = []

    import httpx

    monkeypatch.setattr(httpx, "post", lambda url, json=None, timeout=None: posts.append((url, json)))
    notify = build_notifier(NotifySettings(macos=True, ntfy_topic="ca-test",
                                           ntfy_server="https://ntfy.example/"))
    notify('Topic "x"', "Title with \"quotes\" and 'apostrophes'", "https://a.example/1")
    argv = calls[0]
    assert argv[0] == "osascript" and "on run argv" in argv
    assert argv[-2:] == ['Topic "x"', "Title with \"quotes\" and 'apostrophes'"]
    assert posts == [("https://ntfy.example/", {
        "topic": "ca-test", "title": 'Topic "x"',
        "message": "Title with \"quotes\" and 'apostrophes'", "tags": ["newspaper"],
        "click": "https://a.example/1"})]
