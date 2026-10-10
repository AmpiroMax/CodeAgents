"""End-to-end fetch runs over mocked feeds: dedupe, wire copies, clusters, alerts."""

from __future__ import annotations

import time

import httpx
import numpy as np
import pytest

from codeagents.news.cluster import assign_online, recluster
from codeagents.news.config import NewsConfig, NewsSettings, SourceSpec, WatchTopic
from codeagents.news.pipeline import run_fetch, run_recluster
from codeagents.news.store import NewsStore
from codeagents.news.views import story_views
from codeagents.platform.filelock import LockBusyError, try_lock

from news_fakes import LONG_STORY, FakeEmbedder, mock_client, news_paths, rss

NOW = time.time()
ROBOT_PAGE = (
    "<html><head><title>Robot</title></head><body><article><h1>Robot learns to fold laundry</h1>"
    + "".join(
        f"<p>Paragraph {i}: the household robot from the lab folded towels and shirts while "
        "researchers measured how often the gripper slipped on soft fabric.</p>"
        for i in range(6)
    )
    + "</article></body></html>"
).encode()


def _feeds() -> dict[str, object]:
    alpha = rss([
        {"title": "Election turnout hits record", "summary": LONG_STORY, "ts": NOW - 3600,
         "link": "https://alpha.example/election?utm_source=rss"},
        {"title": "Robot learns to fold laundry", "summary": "A lab robot folds towels.",
         "ts": NOW - 3000, "link": "https://alpha.example/robot"},
    ])
    beta = rss([
        {"title": "Record turnout in national election", "ts": NOW - 1800,
         "summary": "LONDON, Oct 10 (Reuters) - " + LONG_STORY, "link": "https://beta.example/n/1"},
        {"title": "Robot folds laundry (repost)", "ts": NOW - 1700,
         "link": "https://www.alpha.example/robot/?utm_campaign=x"},
        {"title": "Election officials extend voting hours", "ts": NOW - 1200,
         "summary": "Election officials in the capital extended election voting hours.",
         "link": "https://beta.example/n/2"},
        {"title": "Football final ends in a draw", "ts": NOW - 600,
         "summary": "The football final ended goalless after extra time.",
         "link": "https://beta.example/n/3"},
    ])

    def etagged(body: bytes, tag: str):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.headers.get("if-none-match") == tag:
                return httpx.Response(304)
            return httpx.Response(200, content=body, headers={"etag": tag,
                                                              "content-type": "application/rss+xml"})
        return handler

    return {
        "https://alpha.example/feed": etagged(alpha, '"a1"'),
        "https://beta.example/feed": etagged(beta, '"b1"'),
        "https://alpha.example/robot": ROBOT_PAGE,
    }


CONFIG = NewsConfig(
    settings=NewsSettings(host_delay=0),
    sources=(
        SourceSpec(name="Alpha", kind="rss", url="https://alpha.example/feed", lang="en"),
        SourceSpec(name="Beta", kind="rss", url="https://beta.example/feed", lang="en"),
    ),
)
TOPICS = [WatchTopic(name="Robots", keywords=("robot",), threshold=0.9, notify=True)]


def _run(paths, store, *, embedder, notes=None, client=None):
    notifier = (lambda title, message, url=None: notes.append((title, message, url))) if notes is not None else None
    return run_fetch(
        config=CONFIG,
        paths=paths,
        store=store,
        client=client or mock_client(_feeds()),
        embedder=embedder,
        notifier=notifier,
        topics=TOPICS,
        now=NOW,
    )


def test_fetch_dedupes_clusters_and_alerts_once(tmp_path) -> None:
    paths = news_paths(tmp_path)
    store = NewsStore(paths.db)
    notes: list = []
    report = _run(paths, store, embedder=FakeEmbedder(), notes=notes)

    assert report["fetched"] == 6
    assert report["new"] == 5
    assert report["duplicates"] == 1  # the utm/www repost of the robot story
    assert report["wire_copies"] == 1  # Reuters reprint of the election story
    assert report["texts"] == 1  # only the robot page has extractable text
    assert report["embedded"] == 4  # wire copies are not embedded
    assert report["sources"]["Alpha"]["status"] == "ok"
    assert store.meta_get("embed_model") == "fake-embed"

    articles = {a.title: a for a in store.articles_between(NOW - 86400)}
    election = articles["Election turnout hits record"]
    assert election.url == "https://alpha.example/election"  # dedupe key
    assert election.href == "https://alpha.example/election"  # utm_source dropped
    repost_free = articles["Robot learns to fold laundry"]
    assert repost_free.href == "https://alpha.example/robot"
    assert articles["Record turnout in national election"].dup_of == election.id
    robot = articles["Robot learns to fold laundry"]
    assert "gripper slipped" in (robot.text or "")

    # Election stories share one cluster; the others stand alone.
    assert articles["Election officials extend voting hours"].cluster_id == election.cluster_id
    assert articles["Record turnout in national election"].cluster_id == election.cluster_id
    assert robot.cluster_id != election.cluster_id
    assert articles["Football final ends in a draw"].cluster_id not in {
        election.cluster_id, robot.cluster_id}

    # One alert for the watched topic.
    assert len(notes) == 1 and "Robots" in notes[0][0]
    assert notes[0][2] == "https://alpha.example/robot"

    views = story_views(store, NOW - 86400, topics=TOPICS)
    top = views[0]
    assert top.id == election.cluster_id
    assert top.size == 3 and len(top.publishers) == 2 and not top.single_source
    robot_view = next(v for v in views if v.id == robot.cluster_id)
    assert robot_view.watch == ["Robots"] and robot_view.single_source

    # Second run: feeds answer 304, nothing new, no repeated alert.
    again = _run(paths, store, embedder=FakeEmbedder(), notes=notes)
    assert again["new"] == 0
    assert again["sources"]["Beta"]["status"] == "not_modified"
    assert len(notes) == 1
    store.close()


def test_embeddings_backfill_merges_singletons_later(tmp_path) -> None:
    paths = news_paths(tmp_path)
    store = NewsStore(paths.db)
    down = _run(paths, store, embedder=FakeEmbedder(fail=True))
    assert down["embedded"] == 0 and "down" in down["embed_error"]
    articles = store.articles_between(NOW - 86400)
    # Every article has a (singleton) cluster; the wire copy shares its original's.
    assert all(a.cluster_id is not None for a in articles)
    assert len({a.cluster_id for a in articles}) == 4

    up = _run(paths, store, embedder=FakeEmbedder())
    assert up["new"] == 0 and up["embedded"] == 4
    by_title = {a.title: a for a in store.articles_between(NOW - 86400)}
    election = by_title["Election turnout hits record"].cluster_id
    assert by_title["Election officials extend voting hours"].cluster_id == election
    assert len({a.cluster_id for a in by_title.values()}) == 3
    assert store.cluster(election).size == 3
    store.close()


def _seed(store: NewsStore, embedder: FakeEmbedder, titles: list[str]) -> list[int]:
    ids = []
    vectors = embedder.embed(titles)
    for n, (title, vec) in enumerate(zip(titles, vectors)):
        aid = store.add_article(url=f"https://ex.example/{n}", title=title, source="S",
                                publisher=f"p{n}.example", fetched=NOW, ts=NOW - 100 * n)
        store.set_embedding(aid, vec, embedder.model)
        ids.append(aid)
    return ids


def test_recluster_merges_split_story_and_keeps_ids(tmp_path) -> None:
    store = NewsStore(tmp_path / "n.sqlite3")
    embedder = FakeEmbedder()
    titles = ["election day one", "election results", "election protest", "robot arm",
              "robot dog", "football cup"]
    ids = _seed(store, embedder, titles)
    # A strict online threshold leaves every article in its own cluster.
    assign_online(store, ids, model="fake-embed", threshold=0.9999)
    assert len({a.cluster_id for a in store.articles(ids)}) == 6
    first_election_cluster = store.articles(ids[:1])[0].cluster_id

    result = recluster(store, model="fake-embed", since=NOW - 86400, threshold=0.75)
    assert result["clusters"] == 2
    after = {a.title: a.cluster_id for a in store.articles(ids)}
    assert after["election day one"] == after["election results"] == after["election protest"]
    assert after["robot arm"] == after["robot dog"] != after["election day one"]
    assert after["football cup"] not in {after["robot arm"], after["election day one"]}
    # The merged story kept an id one of its members already had.
    election_id = after["election day one"]
    assert election_id in {store.articles([i])[0].cluster_id for i in ids[:3]}
    assert store.cluster(election_id).size == 3
    assert first_election_cluster is not None
    store.close()


def test_run_recluster_uses_stored_model_and_lock(tmp_path) -> None:
    paths = news_paths(tmp_path)
    store = NewsStore(paths.db)
    assert run_recluster(paths=paths, config=CONFIG, store=store)["note"] == "no embeddings yet"
    _seed(store, FakeEmbedder(), ["election a", "election b", "robot c"])
    store.meta_set("embed_model", "fake-embed")
    out = run_recluster(paths=paths, config=CONFIG, store=store, now=NOW)
    assert out["model"] == "fake-embed" and out["articles"] == 3
    with try_lock(paths.fetch_lock):
        with pytest.raises(LockBusyError):
            run_recluster(paths=paths, config=CONFIG, store=store)
        with pytest.raises(LockBusyError):
            _run(paths, store, embedder=None)
    store.close()


def test_store_prune_and_stats(tmp_path) -> None:
    store = NewsStore(tmp_path / "n.sqlite3")
    old = store.add_article(url="https://x/old", title="old", source="S", fetched=NOW, ts=NOW - 10**7)
    new = store.add_article(url="https://x/new", title="new robot", source="S", fetched=NOW, ts=NOW)
    assert store.add_article(url="https://x/new", title="dup", source="S", fetched=NOW, ts=NOW) is None
    cid = store.create_cluster(title="old", centroid=None, model=None, ts=NOW - 10**7)
    store.set_cluster([old], cid)
    assert store.prune(NOW - 86400) == 1
    assert store.get(old) is None and store.get(new) is not None
    assert store.cluster(cid) is None
    assert [aid for aid, _ in store.keyword_search('"robot"*')] == [new]
    stats = store.stats()
    assert stats["articles"] == 1
    vec = np.ones(4, dtype=np.float32) / 2
    store.set_embedding(new, vec, "m")
    assert store.needs_embedding(model="m", since=NOW - 10, limit=5) == []
    assert [a.id for a in store.needs_embedding(model="other", since=NOW - 10, limit=5)] == [new]
    store.close()
