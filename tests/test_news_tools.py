"""news_search / news_digest / news_watch tools and their mode exposure."""

from __future__ import annotations

import json
import re
import time
import tomllib
from pathlib import Path

import pytest

from codeagents.core.modes import MODE_TOOLS
from codeagents.core.orchestrator import AgentCore
from codeagents.news import service as service_mod
from codeagents.news.store import NewsStore
from codeagents.tools.news import NEWS_TOOL_SPECS, news_digest, news_search, news_watch

from news_fakes import FakeEmbedder, news_paths, use_news_paths

NOW = time.time()
EXAMPLE_RE = re.compile(r"Example:\s*([a-z_]+)\s*(\{[^\n]*\})")


@pytest.fixture()
def paths(tmp_path, monkeypatch):
    paths = news_paths(tmp_path, watch='[[topic]]\nname = "Space"\nkeywords = ["rocket"]\n')
    use_news_paths(monkeypatch, paths)
    # No model server in tests: semantic search uses the fake embedder.
    monkeypatch.setattr(
        "codeagents.news.embed.build_embedder", lambda *a, **k: FakeEmbedder()
    )
    return paths


def _seed(paths) -> None:
    store = NewsStore(paths.db)
    embedder = FakeEmbedder()
    rows = [
        ("Rocket launch delayed by weather", "en", "Space agency postponed the rocket launch."),
        ("Ракета стартовала с космодрома", "ru", "Запуск ракеты прошёл успешно, space mission."),
        ("Football final ends in a draw", "en", "The football match ended goalless."),
        ("Old election story", "en", "An old election report."),
    ]
    for n, (title, lang, summary) in enumerate(rows):
        ts = NOW - 3600 * (n + 1) if n < 3 else NOW - 40 * 86400
        aid = store.add_article(url=f"https://n.example/{n}", title=title, source="Feed",
                                publisher="n.example", summary=summary, lang=lang,
                                fetched=NOW, ts=ts)
        store.set_embedding(aid, embedder.embed([f"{title}\n{summary}"])[0], "fake-embed")
        cid = store.create_cluster(title=title, centroid=None, model=None, ts=ts)
        store.set_cluster([aid], cid)
    store.meta_set("embed_model", "fake-embed")
    store.close()


def test_specs_examples_use_declared_params() -> None:
    for spec in NEWS_TOOL_SPECS:
        params = {p.name for p in spec.params}
        required = {p.name for p in spec.params if p.required}
        examples = EXAMPLE_RE.findall(spec.description)
        assert examples, spec.name
        used: set[str] = set()
        for tool, raw in examples:
            assert tool == spec.name
            args = json.loads(raw)
            assert set(args) <= params and required <= set(args)
            used |= set(args)
        assert used == params, f"{spec.name}: {params - used} never shown in an example"


def test_news_tools_visible_in_ask_agent_and_research(tmp_path: Path) -> None:
    for mode in ("ask", "agent"):
        assert {"news_search", "news_digest", "news_watch"} <= set(MODE_TOOLS[mode])
    assert {"news_search", "news_digest"} <= set(MODE_TOOLS["research"])
    agent = AgentCore.from_workspace(tmp_path)
    from codeagents.core.orchestrator import _allowed_permissions_for_mode

    ask = {s.name for s in agent._agent_tools_as_specs(
        allowed_permissions=_allowed_permissions_for_mode("ask"), mode="ask")}
    assert {"news_search", "news_digest", "news_watch"} <= ask


def test_empty_store_explains_how_to_fill_it(paths) -> None:
    out = news_search({"query": "rocket"})
    assert out["results"] == [] and "codeagents news fetch" in out["note"]
    assert "codeagents news fetch" in news_digest({})["note"]


def test_news_search_keyword_semantic_since_and_lang(paths) -> None:
    _seed(paths)
    out = news_search({"query": "space rocket launch", "since": "7d"})
    titles = [r["title"] for r in out["results"]]
    assert titles[0] == "Rocket launch delayed by weather"
    assert out["mode"] == "hybrid"
    assert "Old election story" not in titles
    assert out["results"][0]["match"] == "keyword+semantic"
    assert out["next"].startswith("To read an article")

    ru = news_search({"query": "ракета", "lang": "ru", "since": "24h", "limit": 3})
    assert [r["lang"] for r in ru["results"]] == ["ru"]
    assert ru["results"][0]["title"].startswith("Ракета")

    old = news_search({"query": "election", "since": "60d"})
    assert "Old election story" in [r["title"] for r in old["results"]]
    assert "error" in news_search({"query": " "})
    assert "error" in news_search({"query": "x", "since": "someday"})


def test_news_digest_quick_then_saved(paths) -> None:
    _seed(paths)
    quick = news_digest({"date": "today"})
    assert quick["saved"] is False and quick["method"] == "extractive"
    assert "Rocket launch delayed by weather" in quick["markdown"]
    assert "No model-written digest" in quick["note"]

    from codeagents.news.digest import run_digest

    run_digest(paths=paths, use_llm=False)
    saved = news_digest({"date": "today", "period": "day"})
    assert saved["method"] == "extractive" and "note" not in saved
    assert "path" not in saved  # no local paths leak into the model context
    assert "error" in news_digest({"period": "month"})
    assert "error" in news_digest({"date": "2999-01-01"})


def test_news_watch_roundtrip_keeps_valid_toml(paths) -> None:
    assert [t["name"] for t in news_watch({"action": "list"})["topics"]] == ["Space"]
    added = news_watch({"action": "add", "name": "Robotics", "keywords": "humanoid, Unitree, робот",
                        "threshold": 0.55, "notify": "false"})
    assert added["topic"] == {"name": "Robotics", "keywords": ["humanoid", "Unitree", "робот"],
                              "threshold": 0.55, "notify": False}
    # Updating keeps fields that were not given.
    updated = news_watch({"action": "add", "name": "robotics", "keywords": "Figure AI"})
    assert updated["updated"] is True
    assert updated["topic"]["threshold"] == 0.55 and updated["topic"]["notify"] is False
    raw = tomllib.loads(paths.watchlists.read_text(encoding="utf-8"))
    assert [t["name"] for t in raw["topic"]] == ["Space", "robotics"]
    # The shipped default (the seed) keeps its single topic.
    seed = tomllib.loads(paths.watchlists_seed.read_text(encoding="utf-8"))
    assert [t["name"] for t in seed["topic"]] == ["Space"]
    assert news_watch({"action": "remove", "name": "Robotics"}) == {"removed": True}
    assert "error" in news_watch({"action": "remove", "name": "Robotics"})
    assert "error" in news_watch({"action": "add"})
    assert "error" in news_watch({"action": "add", "name": "x", "threshold": 3})
    assert "error" in news_watch({"action": "explode", "name": "x"})


def test_service_background_runs_do_not_overlap(monkeypatch) -> None:
    import threading

    gate = threading.Event()
    calls = []

    def slow(**kwargs):
        calls.append(kwargs)
        gate.wait(5)
        return {"new": 3, "fetched": 9, "ignored": True}

    first = service_mod.start_background("test-kind", slow, x=1)
    second = service_mod.start_background("test-kind", slow, x=2)
    assert first["started"] is True and second["started"] is False
    gate.set()
    for _ in range(100):
        state = service_mod.background_state()["test-kind"]
        if not state["running"]:
            break
        time.sleep(0.02)
    assert state["ok"] is True and state["result"] == {"new": 3, "fetched": 9}
    assert calls == [{"x": 1}]


def test_gui_fetch_reports_a_running_scheduled_fetch(paths) -> None:
    from codeagents.platform.filelock import try_lock

    with try_lock(paths.fetch_lock):
        assert service_mod.fetch_unless_running() == {
            "note": "a scheduled fetch is already running"
        }


def test_cli_watch_edits_the_user_watchlist(paths, capsys) -> None:
    import argparse

    from codeagents.news.cli import register_news_cli, run_news_cli

    parser = argparse.ArgumentParser()
    register_news_cli(parser.add_subparsers(dest="command"))
    run_news_cli(parser.parse_args(["news", "watch", "add", "Robotics", "humanoid,Unitree"]))
    run_news_cli(parser.parse_args(["news", "watch", "list"]))
    out = capsys.readouterr().out
    assert "added Robotics" in out and "Robotics: humanoid, Unitree" in out
    assert f"(file: {paths.watchlists})" in out
    assert "Robotics" not in paths.watchlists_seed.read_text(encoding="utf-8")
