"""HTTP endpoints behind the GUI news feed and job list (no network, no model)."""

from __future__ import annotations

import http.client
import json
import threading
import time
from pathlib import Path
from urllib.parse import quote

import pytest

from codeagents.core.orchestrator import AgentCore
from codeagents.core.runtime.service import LocalModelService
from codeagents.news.store import NewsStore
from codeagents.observability.request_log import ServiceRequestLogger
from codeagents.stores.chat import ChatStore
from codeagents.surfaces.http.server import AgentRequestHandler, ReusableThreadingHTTPServer

from news_fakes import news_paths, use_news_paths

NOW = time.time()


@pytest.fixture()
def server(tmp_path: Path, monkeypatch):
    paths = news_paths(tmp_path)
    use_news_paths(monkeypatch, paths)
    jobs = tmp_path / "jobs.toml"
    jobs.write_text('[[job]]\nname = "news-fetch"\ncommand = "true"\nevery = "30m"\n',
                    encoding="utf-8")
    monkeypatch.setenv("CODEAGENTS_JOBS_FILE", str(jobs))
    monkeypatch.setenv("CODEAGENTS_JOBS_DIR", str(tmp_path / "jobs-state"))
    store = NewsStore(paths.db)
    for n, (title, publisher) in enumerate([("Rocket launch", "a.example"),
                                            ("Rocket launch again", "b.example")]):
        aid = store.add_article(url=f"https://{publisher}/{n}", title=title, source="S",
                                publisher=publisher, fetched=NOW, ts=NOW - 60 * (n + 1))
        if n == 0:
            cid = store.create_cluster(title=title, centroid=None, model=None, ts=NOW)
        store.set_cluster([aid], cid)
    store.refresh_cluster_stats([cid])
    store.close()

    (tmp_path / "ws").mkdir()
    agent = AgentCore.from_workspace(tmp_path / "ws")

    class H(AgentRequestHandler):
        pass

    H.agent = agent
    H.model_service = LocalModelService()
    H.chat_store = ChatStore(agent.workspace.root)
    H.request_logger = ServiceRequestLogger(path=tmp_path / "requests.jsonl")
    H.allowed_cors_origins = frozenset()
    srv = ReusableThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, paths
    srv.shutdown()


def _call(srv, method: str, path: str, body: dict | None = None, headers: dict | None = None):
    host, port = srv.server_address[:2]
    conn = http.client.HTTPConnection(host, port, timeout=5)
    data = json.dumps(body).encode() if body is not None else (b"{}" if method == "POST" else None)
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    conn.request(method, path, body=data, headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8")
    conn.close()
    return resp.status, json.loads(raw) if raw else {}


def test_clusters_status_and_digest(server) -> None:
    srv, _paths = server
    status, body = _call(srv, "GET", "/news/clusters?since=24h&limit=10")
    assert status == 200
    assert len(body["clusters"]) == 1
    cluster = body["clusters"][0]
    assert cluster["size"] == 2 and cluster["sources"] == 2 and not cluster["single_source"]
    assert {a["publisher"] for a in cluster["articles"]} == {"a.example", "b.example"}

    status, body = _call(srv, "GET", "/news/clusters?limit=x")
    assert status == 400

    status, body = _call(srv, "GET", "/news/status")
    assert status == 200 and body["store"]["articles"] == 2

    status, body = _call(srv, "GET", "/news/digest?period=day")
    assert status == 200 and body["digest"] is None and body["available"] == []

    status, body = _call(srv, "POST", "/news/digest", {"period": "day", "llm": False})
    assert status == 200 and body["started"] is True
    for _ in range(200):
        _, state = _call(srv, "GET", "/news/status")
        if not state["background"].get("digest", {}).get("running", True):
            break
        time.sleep(0.02)
    assert state["background"]["digest"]["ok"] is True
    status, body = _call(srv, "GET", "/news/digest?period=day")
    assert body["digest"]["method"] == "extractive"
    assert "Rocket launch" in body["digest"]["markdown"]
    status, body = _call(srv, "GET", "/news/digests")
    assert body["digests"][0]["period"] == "day"
    status, body = _call(srv, "POST", "/news/digest", {"period": "year"})
    assert status == 400


def test_watchlist_crud(server) -> None:
    srv, paths = server
    status, body = _call(srv, "POST", "/news/watchlists",
                         {"name": "Космос", "keywords": ["ракета", "rocket"], "threshold": 0.7})
    assert status == 200 and body["topic"]["keywords"] == ["ракета", "rocket"]
    status, body = _call(srv, "GET", "/news/watchlists")
    assert [t["name"] for t in body["topics"]] == ["Космос"]
    # Saved in the user's data dir; the shipped default is not touched.
    assert body["file"] == str(paths.watchlists) and paths.watchlists.exists()
    assert paths.watchlists_seed.read_text(encoding="utf-8") == ""
    assert _call(srv, "POST", "/news/watchlists", {"keywords": "x"})[0] == 400
    assert _call(srv, "POST", "/news/watchlists", {"name": "a", "notify": "yes"})[0] == 400
    status, body = _call(srv, "DELETE", "/news/watchlists/" + quote("Космос"))
    assert status == 200 and body["removed"] == "Космос"
    assert _call(srv, "DELETE", "/news/watchlists/" + quote("Космос"))[0] == 404
    # The clusters view now flags nothing.
    _, clusters = _call(srv, "GET", "/news/clusters")
    assert clusters["clusters"][0]["watch"] == []


def test_jobs_endpoint_and_origin_check(server) -> None:
    srv, _paths = server
    status, body = _call(srv, "GET", "/jobs")
    assert status == 200
    assert body["jobs"][0]["name"] == "news-fetch"
    assert body["jobs"][0]["schedule"] == "every 30m"
    assert "installed" in body["launchd"]
    # The news routes sit behind the same host / origin checks as the rest.
    status, body = _call(srv, "GET", "/news/clusters", headers={"Origin": "https://evil.example"})
    assert status == 403
