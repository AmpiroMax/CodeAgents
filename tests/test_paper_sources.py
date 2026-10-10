"""paper_search providers beyond arXiv/S2 (OpenAlex, Crossref, Europe PMC,
HF daily papers), keyed S2 queueing and lookup_metadata. No real network."""

from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.parse
from pathlib import Path
from typing import Any, Callable

import pytest

from codeagents.core.workspace import Workspace
from codeagents.tools import papers
from codeagents.tools import web as web_tools
from codeagents.tools.papers import lookup_metadata, paper_search

FIXTURES = Path(__file__).parent / "fixtures" / "research"

ATOM_ONE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2501.00001v1</id>
    <published>2025-01-02T10:00:00Z</published>
    <updated>2025-01-02T10:00:00Z</updated>
    <title>Dexterous Manipulation with Tactile Diffusion Policies</title>
    <summary>Abstract.</summary>
    <author><name>Ada Lovelace</name></author>
  </entry>
</feed>"""

OPENALEX = {
    "results": [
        {
            "id": "https://openalex.org/W1",
            "doi": "https://doi.org/10.1000/OA1",
            "title": "Tactile Dexterous Grasping",
            "publication_year": 2025,
            "publication_date": "2025-03-01",
            "authorships": [{"author": {"display_name": "Grace Hopper"}}],
            "primary_location": {"source": {"display_name": "Science Robotics"}},
            "cited_by_count": 12,
            "abstract_inverted_index": {"We": [0], "grasp": [1], "things.": [2]},
            "best_oa_location": {"pdf_url": "https://oa.example/p.pdf"},
            "locations": [],
        },
        {
            "id": "https://openalex.org/W2",
            "doi": "https://doi.org/10.48550/arxiv.2501.00001",
            "title": "Dexterous Manipulation with Tactile Diffusion Policies",
            "publication_year": 2025,
            "authorships": [],
            "cited_by_count": 40,
            "locations": [{"landing_page_url": "https://arxiv.org/abs/2501.00001"}],
        },
    ]
}

CROSSREF = {
    "message": {
        "items": [
            {
                "DOI": "10.1126/SCIROBOTICS.ABC",
                "title": ["A <i>Soft</i> Robotic Hand"],
                "author": [{"given": "Grace", "family": "Hopper"}],
                "issued": {"date-parts": [[2024, 5, 2]]},
                "container-title": ["Science Robotics"],
                "is-referenced-by-count": 3,
                "abstract": "<jats:p>Soft hands grasp.</jats:p>",
                "URL": "https://doi.org/10.1126/scirobotics.abc",
                "link": [{"URL": "https://pub.example/x.pdf", "content-type": "application/pdf"}],
            }
        ]
    }
}

EUROPEPMC = {
    "resultList": {
        "result": [
            {
                "pmid": "123",
                "pmcid": "PMC999",
                "doi": "10.1/epmc",
                "title": "Gene editing in mice.",
                "authorString": "Doe J, Roe R.",
                "pubYear": "2023",
                "firstPublicationDate": "2023-02-01",
                "journalInfo": {"journal": {"title": "Nature"}},
                "citedByCount": 7,
                "abstractText": "<h4>Background</h4>Edits genes.",
                "isOpenAccess": "Y",
            }
        ]
    }
}

HF_DAILY = [
    {
        "paper": {
            "id": "2610.00001",
            "title": "Robot Hands at Scale",
            "summary": "Dexterous robot hands trained at scale.",
            "authors": [{"name": "Alan Turing"}],
            "publishedAt": "2026-10-09T00:00:00Z",
            "upvotes": 10,
        }
    },
    {
        "paper": {
            "id": "2610.00002",
            "title": "Language Models Are Big",
            "summary": "LLMs.",
            "authors": [],
            "publishedAt": "2026-10-09T00:00:00Z",
            "upvotes": 50,
        }
    },
]


class Router:
    """Routes URLs by prefix to canned bodies (str/JSON or a callable)."""

    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.calls: list[tuple[str, dict[str, str]]] = []

    def __call__(self, url: str, *, headers: dict[str, str] | None = None, timeout: int = 30):
        self.calls.append((url, dict(headers or {})))
        for prefix, body in self.routes.items():
            if url.startswith(prefix):
                if callable(body):
                    body = body(url)
                if isinstance(body, Exception):
                    raise body
                return 200, body if isinstance(body, str) else json.dumps(body)
        raise AssertionError(f"unexpected URL {url}")

    def urls(self, prefix: str) -> list[str]:
        return [u for u, _h in self.calls if u.startswith(prefix)]


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return Workspace.from_path(tmp_path)


@pytest.fixture
def route(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Router]:
    monkeypatch.setattr(papers, "S2_RETRY_DELAY", 0)
    monkeypatch.setattr(papers, "S2_KEY_INTERVAL", 0)
    monkeypatch.delenv("CROSSREF_MAILTO", raising=False)
    monkeypatch.delenv("CODEAGENTS_CONTACT_EMAIL", raising=False)

    def make(routes: dict[str, Any], *, keys: dict[str, str] | None = None) -> Router:
        router = Router(routes)
        monkeypatch.setattr(web_tools, "_http_get_text", router)
        monkeypatch.setattr(papers, "_secret", lambda provider: (keys or {}).get(provider))
        return router

    return make


def _qs(url: str) -> dict[str, list[str]]:
    return urllib.parse.parse_qs(urllib.parse.urlparse(url).query)


# ── OpenAlex ──────────────────────────────────────────────────────────


def test_openalex_needs_a_key_and_falls_back_to_arxiv(workspace: Workspace, route) -> None:
    http = route({papers.ARXIV_API_URL: ATOM_ONE})
    res = paper_search(workspace, {"query": "tactile grasping", "source": "openalex"})
    assert "API key" in res["errors"][0]
    assert res["sources"] == ["arxiv"] and res["count"] == 1
    assert http.urls(papers.OPENALEX_WORKS_URL) == []


def test_openalex_with_key(workspace: Workspace, route) -> None:
    http = route({papers.OPENALEX_WORKS_URL: OPENALEX}, keys={"openalex": "oa-key"})
    res = paper_search(
        workspace, {"query": "tactile grasping", "source": "openalex", "year_from": 2024, "sort": "date"}
    )
    (url,) = http.urls(papers.OPENALEX_WORKS_URL)
    q = _qs(url)
    assert q["api_key"] == ["oa-key"] and q["search"] == ["tactile grasping"]
    assert q["filter"] == ["from_publication_date:2024-01-01"]
    assert q["sort"] == ["publication_date:desc"]
    first = next(r for r in res["results"] if r["title"] == "Tactile Dexterous Grasping")
    assert first["abstract"] == "We grasp things."
    assert first["doi"] == "10.1000/oa1" and first["venue"] == "Science Robotics"
    assert first["authors"] == "Grace Hopper" and first["pdf_url"] == "https://oa.example/p.pdf"
    arxiv = next(r for r in res["results"] if r["title"].startswith("Dexterous"))
    assert arxiv["arxiv_id"] == "2501.00001" and "doi" not in arxiv


def test_all_includes_openalex_only_when_keyed_and_dedupes(workspace: Workspace, route) -> None:
    s2 = {"data": []}
    http = route(
        {
            papers.S2_SEARCH_URL: s2,
            papers.ARXIV_API_URL: ATOM_ONE,
            papers.OPENALEX_WORKS_URL: OPENALEX,
        },
        keys={"openalex": "k"},
    )
    res = paper_search(workspace, {"query": "dexterous"})
    assert res["sources"] == ["openalex", "arxiv"]
    titles = [r["title"] for r in res["results"]]
    assert titles.count("Dexterous Manipulation with Tactile Diffusion Policies") == 1
    merged = next(r for r in res["results"] if r["title"].startswith("Dexterous"))
    assert merged["citations"] == 40 and merged["authors"] == "Ada Lovelace"
    assert len(http.urls(papers.OPENALEX_WORKS_URL)) == 1


# ── Crossref / Europe PMC / HF daily ──────────────────────────────────


def test_crossref_polite_pool_and_parsing(
    workspace: Workspace, route, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CROSSREF_MAILTO", "me@example.org")
    http = route({papers.CROSSREF_WORKS_URL: CROSSREF})
    res = paper_search(workspace, {"query": "soft robotic hand", "source": "crossref", "year_from": 2020})
    (url,) = http.urls(papers.CROSSREF_WORKS_URL)
    q = _qs(url)
    assert q["mailto"] == ["me@example.org"] and q["filter"] == ["from-pub-date:2020"]
    (paper,) = res["results"]
    assert paper["title"] == "A Soft Robotic Hand"
    assert paper["doi"] == "10.1126/scirobotics.abc" and paper["date"] == "2024-05-02"
    assert paper["abstract"] == "Soft hands grasp." and paper["pdf_url"] == "https://pub.example/x.pdf"


def test_europepmc_marks_open_access_full_text(workspace: Workspace, route) -> None:
    http = route({papers.EUROPEPMC_SEARCH_URL: EUROPEPMC})
    res = paper_search(workspace, {"query": "gene editing", "source": "europepmc", "year_from": 2020})
    (url,) = http.urls(papers.EUROPEPMC_SEARCH_URL)
    assert "PUB_YEAR:[2020 TO 3000]" in _qs(url)["query"][0]
    (paper,) = res["results"]
    assert paper["pmcid"] == "PMC999" and paper["authors"] == "J. Doe, R. Roe"
    assert paper["title"] == "Gene editing in mice" and paper["venue"] == "Nature"
    assert paper["abstract"] == "Background Edits genes."


def test_hf_daily_filters_by_query_and_ranks_by_upvotes(workspace: Workspace, route) -> None:
    http = route({papers.HF_DAILY_URL: HF_DAILY})
    res = paper_search(workspace, {"query": "robot hands", "source": "hf_daily", "date": "2026-10-09"})
    assert _qs(http.urls(papers.HF_DAILY_URL)[0])["date"] == ["2026-10-09"]
    assert [r["arxiv_id"] for r in res["results"]] == ["2610.00001"]
    everything = paper_search(workspace, {"query": "", "source": "hf_daily", "date": "2026-10-09"})
    assert [r["arxiv_id"] for r in everything["results"]] == ["2610.00002", "2610.00001"]
    assert "error" in paper_search(workspace, {"query": "x", "source": "hf_daily", "date": "yesterday"})


# ── Semantic Scholar with a key ───────────────────────────────────────


def test_s2_key_is_sent_and_429_retried_with_backoff(workspace: Workspace, route) -> None:
    def s2(url: str):
        return urllib.error.HTTPError(url, 429, "Too Many Requests", {}, io.BytesIO(b""))

    http = route(
        {papers.S2_SEARCH_URL: s2, papers.ARXIV_API_URL: ATOM_ONE}, keys={"semantic_scholar": "s2k"}
    )
    res = paper_search(workspace, {"query": "dexterous", "source": "semantic_scholar"})
    calls = [(u, h) for u, h in http.calls if u.startswith(papers.S2_SEARCH_URL)]
    assert len(calls) == 3  # keyed: two retries
    assert all(h.get("x-api-key") == "s2k" for _u, h in calls)
    assert res["sources"] == ["arxiv"] and "429" in res["errors"][0]


def test_rate_limiter_spaces_requests() -> None:
    limiter = papers._RateLimiter()
    start = time.monotonic()
    for _ in range(3):
        limiter.wait(0.05)
    assert time.monotonic() - start >= 0.09


# ── lookup_metadata ───────────────────────────────────────────────────


def test_lookup_metadata_batches_arxiv_ids_and_caches(workspace: Workspace, route) -> None:
    feed = (FIXTURES / "arxiv_dexterous.xml").read_text(encoding="utf-8")
    http = route({papers.ARXIV_API_URL: feed})
    refs = [
        {"ref": "S1", "arxiv_id": "2403.12421"},
        {"ref": "S2", "arxiv_id": "2403.12861v2"},
        {"ref": "S3", "arxiv_id": "9912.99999"},
    ]
    meta = lookup_metadata(refs, workspace=workspace)
    (url,) = http.urls(papers.ARXIV_API_URL)
    assert _qs(url)["id_list"] == ["2403.12421,2403.12861,9912.99999"]
    assert meta["S1"]["title"] == "Dexterous Functional Pre-Grasp Manipulation with Diffusion Policy"
    assert meta["S1"]["authors"][0] == "Tianhao Wu" and meta["S1"]["year"] == 2024
    assert meta["S2"]["authors"][0] == "Jun Yamada"
    assert meta["S3"] is None
    again = lookup_metadata(refs[:2], workspace=workspace)
    assert again["S1"]["title"] == meta["S1"]["title"]
    assert len(http.urls(papers.ARXIV_API_URL)) == 1  # cached


def test_lookup_metadata_doi_and_title(workspace: Workspace, route) -> None:
    def crossref(url: str):
        if "/works/10.1126" in url:
            return {"message": CROSSREF["message"]["items"][0]}
        return CROSSREF

    route({papers.CROSSREF_WORKS_URL: crossref, papers.ARXIV_API_URL: ATOM_ONE})
    meta = lookup_metadata(
        [
            {"ref": "doi", "doi": "10.1126/scirobotics.abc"},
            {"ref": "t1", "title": "Dexterous manipulation with tactile diffusion policies"},
            {"ref": "t2", "title": "A completely different paper about soups"},
        ]
    )
    assert meta["doi"]["authors"] == ["Grace Hopper"] and meta["doi"]["year"] == 2024
    assert meta["t1"]["arxiv_id"] == "2501.00001"
    assert meta["t2"] is None
