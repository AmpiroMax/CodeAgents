"""paper_search: arXiv Atom + Semantic Scholar JSON parsing, merge/dedupe,
429 fallback, size cap, caching, registration. No real network."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.parse
from pathlib import Path
from typing import Any

import pytest

from codeagents.core.orchestrator import AgentCore
from codeagents.core.permissions import Permission
from codeagents.core.workspace import Workspace
from codeagents.tools import papers
from codeagents.tools import web as web_tools
from codeagents.tools.papers import paper_search


def _entry(arxiv_id: str, title: str, published: str, *, authors: int = 2, extra: str = "") -> str:
    names = "".join(f"<author><name>Author {i}</name></author>" for i in range(authors))
    return f"""
  <entry>
    <id>http://arxiv.org/abs/{arxiv_id}v2</id>
    <updated>{published}</updated>
    <published>{published}</published>
    <title>{title}</title>
    <summary>  Abstract of {title}.
      Second line.  </summary>
    {names}
    <link href="http://arxiv.org/abs/{arxiv_id}v2" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/{arxiv_id}v2" rel="related" type="application/pdf"/>
    <arxiv:primary_category term="cs.RO"/>
    {extra}
  </entry>"""


def atom(*entries: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">'
        "<title>ArXiv Query</title>" + "".join(entries) + "</feed>"
    )


ARXIV_FEED = atom(
    _entry(
        "2501.00001",
        "Dexterous Manipulation with\n   Tactile Diffusion Policies",
        "2025-01-02T10:00:00Z",
        authors=5,
        extra="<arxiv:journal_ref>CoRL 2025</arxiv:journal_ref><arxiv:doi>10.1000/ABC</arxiv:doi>",
    ),
    _entry("2502.00002", "In-Hand Rotation: A Benchmark!", "2025-02-03T10:00:00Z"),
)

S2_JSON = {
    "total": 3,
    "data": [
        {
            "paperId": "s2a",
            "title": "Dexterous Manipulation with Tactile Diffusion Policies",
            "abstract": None,
            "year": 2025,
            "authors": [{"authorId": "1", "name": "Author 0"}],
            "citationCount": 42,
            "externalIds": {"ArXiv": "2501.00001", "DOI": "10.1000/abc"},
            "openAccessPdf": {"url": "https://publisher.example/a.pdf", "status": "GREEN"},
            "url": "https://www.semanticscholar.org/paper/s2a",
            "venue": "Conference on Robot Learning",
            "publicationDate": "2025-01-02",
        },
        {
            "paperId": "s2b",
            "title": "Grasping Everything Everywhere",
            "abstract": "A survey of grasping. " * 80,
            "year": 2024,
            "authors": [{"name": f"Writer {i}"} for i in range(4)],
            "citationCount": 7,
            "externalIds": {"DOI": "10.2000/xyz"},
            "openAccessPdf": {"url": "https://oa.example/g.pdf"},
            "url": "https://www.semanticscholar.org/paper/s2b",
            "venue": "",
            "publicationDate": None,
        },
        {
            "paperId": "s2c",
            "title": "In-hand rotation - a benchmark",
            "abstract": "Rotation benchmark.",
            "year": 2025,
            "authors": [],
            "citationCount": 1,
            "externalIds": {},
            "openAccessPdf": None,
            "url": "https://www.semanticscholar.org/paper/s2c",
        },
    ],
}


class FakeHTTP:
    """Routes arXiv/S2 URLs to canned bodies; records every URL."""

    def __init__(self, *, arxiv: list[str] | str = ARXIV_FEED, s2: Any = S2_JSON) -> None:
        self.arxiv = [arxiv] if isinstance(arxiv, str) else list(arxiv)
        self.s2 = s2
        self.urls: list[str] = []

    def __call__(self, url: str, *, headers: dict[str, str] | None = None, timeout: int = 30):
        self.urls.append(url)
        if url.startswith(papers.S2_SEARCH_URL):
            if isinstance(self.s2, int):
                raise urllib.error.HTTPError(url, self.s2, "Too Many Requests", {}, io.BytesIO(b""))
            return 200, json.dumps(self.s2)
        if url.startswith(papers.ARXIV_API_URL):
            body = self.arxiv.pop(0) if len(self.arxiv) > 1 else self.arxiv[0]
            return 200, body
        raise AssertionError(f"unexpected URL {url}")

    def calls(self, prefix: str) -> list[str]:
        return [u for u in self.urls if u.startswith(prefix)]


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return Workspace.from_path(tmp_path)


@pytest.fixture
def http(monkeypatch: pytest.MonkeyPatch) -> FakeHTTP:
    fake = FakeHTTP()
    monkeypatch.setattr(web_tools, "_http_get_text", fake)
    monkeypatch.setattr(papers, "S2_RETRY_DELAY", 0)
    # No keys from the developer's env or Keychain (OpenAlex would join "all").
    monkeypatch.setattr(papers, "_secret", lambda provider: None)
    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)
    monkeypatch.delenv("S2_API_KEY", raising=False)
    return fake


# ── parsing ───────────────────────────────────────────────────────────


def test_parse_arxiv_atom() -> None:
    first, second = papers._parse_arxiv_atom(ARXIV_FEED)
    assert first["title"] == "Dexterous Manipulation with Tactile Diffusion Policies"
    assert first["arxiv_id"] == "2501.00001"  # version stripped
    assert first["pdf_url"] == "https://arxiv.org/pdf/2501.00001v2"
    assert first["url"] == "https://arxiv.org/abs/2501.00001"
    assert first["year"] == 2025 and first["date"] == "2025-01-02"
    assert first["venue"] == "CoRL 2025"
    assert first["doi"] == "10.1000/abc"
    assert first["abstract"] == "Abstract of Dexterous Manipulation with Tactile Diffusion Policies. Second line."
    assert len(first["authors"]) == 5
    assert second["venue"] is None


def test_parse_arxiv_error_feed_raises() -> None:
    feed = atom(
        "<entry><id>http://arxiv.org/api/errors#incorrect_id_format</id>"
        "<title>Error</title><summary>incorrect id format</summary></entry>"
    )
    with pytest.raises(RuntimeError, match="incorrect id format"):
        papers._parse_arxiv_atom(feed)


def test_parse_s2_json() -> None:
    a, b, c = papers._parse_s2_json(json.dumps(S2_JSON))
    assert a["arxiv_id"] == "2501.00001" and a["doi"] == "10.1000/abc"
    assert a["citations"] == 42 and a["venue"] == "Conference on Robot Learning"
    assert a["abstract"] == ""
    assert b["pdf_url"] == "https://oa.example/g.pdf" and b["arxiv_id"] is None
    assert c["pdf_url"] is None and c["authors"] == []


def test_arxiv_query_building() -> None:
    q = papers._arxiv_search_query("recent papers on dexterous manipulation", year_from=None)
    assert q == "(all:dexterous AND all:manipulation)"
    q = papers._arxiv_search_query('"in-hand rotation" tactile', year_from=2024)
    assert q.startswith('(all:"in-hand rotation" AND all:tactile) AND submittedDate:[202401010000 TO ')
    assert papers._arxiv_search_query("ti:diffusion AND cat:cs.RO", year_from=None) == "ti:diffusion AND cat:cs.RO"
    assert papers._arxiv_search_query("dexterous manipulation", year_from=None, any_term=True) == (
        "(all:dexterous OR all:manipulation)"
    )


# ── search / merge ────────────────────────────────────────────────────


def test_paper_search_merges_and_dedupes(workspace: Workspace, http: FakeHTTP) -> None:
    res = paper_search(workspace, {"query": "dexterous manipulation"})
    assert "errors" not in res
    assert res["sources"] == ["semantic_scholar", "arxiv"]
    titles = [r["title"] for r in res["results"]]
    # 3 S2 + 2 arXiv hits, two duplicates (arXiv id; normalised title).
    assert len(titles) == 3, titles
    merged = res["results"][0]
    assert merged["citations"] == 42  # from S2
    assert merged["arxiv_id"] == "2501.00001"
    assert merged["pdf_url"] == "https://arxiv.org/pdf/2501.00001v2"  # arXiv link preferred
    assert merged["abstract"].startswith("Abstract of Dexterous")  # S2 had none
    assert merged["venue"] == "Conference on Robot Learning"
    assert merged["authors"] == "Author 0, Author 1, Author 2 et al."
    rotation = next(r for r in res["results"] if "Rotation" in r["title"])
    assert rotation["arxiv_id"] == "2502.00002" and rotation["citations"] == 1
    survey = next(r for r in res["results"] if r["title"].startswith("Grasping"))
    assert len(survey["abstract"]) <= 600 and survey["abstract"].endswith("…")
    assert set(survey) <= {
        "title", "authors", "year", "date", "venue", "citations", "abstract",
        "arxiv_id", "doi", "pdf_url", "url",
    }
    assert "read_pdf" in res["next"]


def test_paper_search_arxiv_only_sorted_by_date(workspace: Workspace, http: FakeHTTP) -> None:
    res = paper_search(
        workspace, {"query": "dexterous manipulation", "source": "arxiv", "sort": "date", "limit": 5}
    )
    assert http.calls(papers.S2_SEARCH_URL) == []
    (url,) = http.calls(papers.ARXIV_API_URL)
    params = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    assert params["sortBy"] == ["submittedDate"] and params["max_results"] == ["5"]
    assert [r["arxiv_id"] for r in res["results"]] == ["2502.00002", "2501.00001"]


def test_year_from_filters_and_is_sent_to_s2(workspace: Workspace, http: FakeHTTP) -> None:
    res = paper_search(workspace, {"query": "grasping", "year_from": 2025})
    (s2_url,) = http.calls(papers.S2_SEARCH_URL)
    assert urllib.parse.parse_qs(urllib.parse.urlparse(s2_url).query)["year"] == ["2025-"]
    assert all(r["year"] >= 2025 for r in res["results"])


def test_s2_rate_limit_falls_back_to_arxiv(
    workspace: Workspace, http: FakeHTTP
) -> None:
    http.s2 = 429
    res = paper_search(workspace, {"query": "dexterous manipulation", "source": "semantic_scholar"})
    assert len(http.calls(papers.S2_SEARCH_URL)) == 2  # one retry
    assert res["sources"] == ["arxiv"]
    assert "429" in res["errors"][0] and "arXiv results only" in res["errors"][0]
    assert [r["arxiv_id"] for r in res["results"]] == ["2501.00001", "2502.00002"]

    # A rate-limited response is not cached: the next call asks S2 again.
    http.s2 = S2_JSON
    again = paper_search(workspace, {"query": "dexterous manipulation", "source": "semantic_scholar"})
    assert "errors" not in again and again["sources"] == ["semantic_scholar"]


def test_s2_rate_limit_with_source_all(workspace: Workspace, http: FakeHTTP) -> None:
    http.s2 = 429
    res = paper_search(workspace, {"query": "dexterous manipulation"})
    assert res["sources"] == ["arxiv"] and len(res["results"]) == 2
    assert "429" in res["errors"][0]


def test_arxiv_and_retries_with_or_when_empty(workspace: Workspace, http: FakeHTTP) -> None:
    http.arxiv = [atom(), ARXIV_FEED]
    res = paper_search(workspace, {"query": "dexterous widgetry", "source": "arxiv"})
    first, second = http.calls(papers.ARXIV_API_URL)
    assert " AND " in urllib.parse.unquote_plus(first)
    assert " OR " in urllib.parse.unquote_plus(second)
    assert res["count"] == 2


def test_results_cached(workspace: Workspace, http: FakeHTTP) -> None:
    paper_search(workspace, {"query": "dexterous manipulation"})
    n = len(http.urls)
    res = paper_search(workspace, {"query": "dexterous manipulation"})
    assert len(http.urls) == n
    assert res["count"] == 3


def test_result_size_is_capped(workspace: Workspace, http: FakeHTTP) -> None:
    http.s2 = {
        "data": [
            {
                "title": f"Paper number {i} about dexterous manipulation and tactile sensing",
                "abstract": "word " * 400,
                "year": 2025,
                "authors": [{"name": "A Person"}] * 6,
                "citationCount": i,
                "externalIds": {"DOI": f"10.1/{i}"},
                "url": f"https://www.semanticscholar.org/paper/{i}",
                "venue": "A Very Long Venue Name " * 3,
            }
            for i in range(20)
        ]
    }
    http.arxiv = [atom()]
    res = paper_search(workspace, {"query": "dexterous", "limit": 20})
    assert len(json.dumps(res, ensure_ascii=False)) <= papers.MAX_RESULT_CHARS
    assert res["count"] == len(res["results"]) >= 10


def test_bad_arguments(workspace: Workspace, http: FakeHTTP) -> None:
    assert "error" in paper_search(workspace, {"query": ""})
    assert "error" in paper_search(workspace, {"query": "x", "source": "google"})
    assert "error" in paper_search(workspace, {"query": "x", "sort": "citations"})
    assert "error" in paper_search(workspace, {"query": "x", "year_from": "recent"})
    assert http.urls == []


def test_merge_papers_handles_doi_only_duplicates() -> None:
    a = {"title": "One", "doi": "10.1/x", "source": "semantic_scholar", "citations": 3}
    b = {"title": "One (extended)", "doi": "10.1/X", "source": "arxiv", "arxiv_id": "2501.1"}
    (merged,) = papers.merge_papers([a], [b])
    assert merged["arxiv_id"] == "2501.1" and merged["citations"] == 3


# ── registration ──────────────────────────────────────────────────────


def test_paper_search_registered_and_callable(
    tmp_path: Path, http: FakeHTTP
) -> None:
    agent = AgentCore.from_workspace(tmp_path)
    spec = agent.tools.get("paper_search")
    assert spec.permission == Permission.READ_ONLY
    assert spec.permission == agent.tools.get("web_search").permission
    assert {p.name for p in spec.params} == {
        "query", "limit", "source", "year_from", "sort", "date",
    }
    assert "Example: paper_search" in spec.description

    for mode in ("agent", "ask", "plan", "research"):
        names = {s.name for s in agent._agent_tools_as_specs(mode=mode)}
        assert "paper_search" in names, mode

    # Declared params pass argument validation and reach the handler.
    call = agent.call_tool(
        "paper_search", {"query": "dexterous manipulation", "limit": 2, "sort": "relevance"}
    )
    assert call.result["count"] == 2
    bad = agent.call_tool("paper_search", {"query": "x", "url": "https://evil.example"})
    assert bad.result["error"] == "invalid_tool_arguments"
