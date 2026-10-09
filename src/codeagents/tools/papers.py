"""Scientific paper search: arXiv + Semantic Scholar.

``paper_search`` queries the arXiv Atom API and the Semantic Scholar Graph
API (no key required), merges and dedupes the hits (arXiv id → DOI →
normalised title) and returns a compact list sized for 32k-context local
models (whole result kept under ~8k chars).

Successful per-provider responses are cached in the same SQLite cache as
``web_search`` (``.codeagents/web_cache.sqlite3``). Semantic Scholar's
shared anonymous pool rate-limits aggressively (HTTP 429); in that case the
tool reports a clear error and still returns arXiv results.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from codeagents.core.workspace import Workspace
from codeagents.tools import web as _web

ARXIV_API_URL = "https://export.arxiv.org/api/query"
S2_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_FIELDS = (
    "title,abstract,year,authors,citationCount,externalIds,openAccessPdf,url,"
    "venue,publicationDate"
)

CACHE_TTL_SECONDS = 6 * 3600
MAX_RESULT_CHARS = 8000
ABSTRACT_CHARS = 600
HTTP_TIMEOUT = 20
# Delay before the single retry on S2 429/5xx; tests patch it to 0.
S2_RETRY_DELAY = 1.5

_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV = "{http://arxiv.org/schemas/atom}"

_SOURCES = {"arxiv", "semantic_scholar", "all"}
_SORTS = {"relevance", "date"}

# Filler words dropped when turning a natural-language query into an arXiv
# boolean query ("recent papers on dexterous manipulation" → 2 terms).
_STOPWORDS = {
    "a", "an", "the", "of", "on", "in", "for", "and", "or", "to", "with", "by",
    "from", "about", "using", "via", "into", "at", "is", "are", "recent",
    "latest", "new", "newest", "papers", "paper", "research", "study",
    "studies", "article", "articles", "work", "works", "find", "me",
}
_NEXT_HINT = 'To read a paper: read_pdf {"url": "<arxiv_id or pdf_url>", "find": "Conclusion"}'
_ARXIV_FIELD_RE = re.compile(r"\b(?:ti|au|abs|co|jr|cat|rn|id|all):", re.I)


class RateLimitedError(RuntimeError):
    """Provider answered HTTP 429."""


# ── Query helpers ─────────────────────────────────────────────────────


def _arxiv_search_query(query: str, *, year_from: int | None, any_term: bool = False) -> str:
    q = query.strip()
    if _ARXIV_FIELD_RE.search(q) or re.search(r"\b(AND|OR|ANDNOT)\b", q):
        expr = q  # caller already speaks arXiv query syntax
    else:
        phrases = re.findall(r'"([^"]+)"', q)
        rest = re.sub(r'"[^"]+"', " ", q)
        terms = [f'all:"{p.strip()}"' for p in phrases if p.strip()]
        for word in re.findall(r"[\w\-]+", rest):
            if word.lower() not in _STOPWORDS and len(terms) < 8:
                terms.append(f"all:{word}")
        if not terms:
            terms = [f"all:{w}" for w in re.findall(r"[\w\-]+", q)[:8]] or ["all:*"]
        joiner = " OR " if any_term else " AND "
        expr = joiner.join(terms)
        if len(terms) > 1:
            expr = f"({expr})"
    if year_from:
        until = time.gmtime().tm_year + 1
        expr = f"{expr} AND submittedDate:[{year_from:04d}01010000 TO {until:04d}12312359]"
    return expr


def _strip_version(arxiv_id: str) -> str:
    return re.sub(r"v\d+$", "", arxiv_id.strip())


def _norm_title(title: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", title.lower()).split())


def _clean_ws(text: str) -> str:
    return " ".join((text or "").split())


def _authors_str(names: list[str]) -> str:
    names = [n for n in names if n]
    if len(names) > 3:
        return ", ".join(names[:3]) + " et al."
    return ", ".join(names)


def _truncate(text: str, limit: int) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    cut = text[: max(limit - 1, 0)]
    space = cut.rfind(" ")
    if space > limit * 0.6:
        cut = cut[:space]
    return cut.rstrip(" ,;:") + "…"


# ── Providers ─────────────────────────────────────────────────────────


def _http_get(url: str, *, headers: dict[str, str] | None = None) -> str:
    _status, text = _web._http_get_text(url, headers=headers, timeout=HTTP_TIMEOUT)
    return text


def _arxiv_fetch(query: str, *, n: int, year_from: int | None, sort: str) -> list[dict[str, Any]]:
    def _call(any_term: bool) -> list[dict[str, Any]]:
        params = {
            "search_query": _arxiv_search_query(query, year_from=year_from, any_term=any_term),
            "start": "0",
            "max_results": str(n),
            "sortBy": "submittedDate" if sort == "date" else "relevance",
            "sortOrder": "descending",
        }
        url = f"{ARXIV_API_URL}?{urllib.parse.urlencode(params)}"
        return _parse_arxiv_atom(_http_get(url))

    papers = _call(any_term=False)
    if not papers and len(query.split()) > 1:
        # AND of every keyword was too strict — retry once with OR.
        papers = _call(any_term=True)
    return papers


def _parse_arxiv_atom(xml_text: str) -> list[dict[str, Any]]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise RuntimeError(f"arXiv returned unparseable XML: {exc}") from exc
    papers: list[dict[str, Any]] = []
    for entry in root.findall(f"{_ATOM}entry"):
        entry_id = (entry.findtext(f"{_ATOM}id") or "").strip()
        title = _clean_ws(entry.findtext(f"{_ATOM}title") or "")
        if "/api/errors" in entry_id or (title == "Error" and "arxiv.org/api" in entry_id):
            summary = _clean_ws(entry.findtext(f"{_ATOM}summary") or "")
            raise RuntimeError(f"arXiv API error: {summary or 'unknown'}")
        m = re.search(r"arxiv\.org/abs/(.+)$", entry_id)
        arxiv_id = _strip_version(m.group(1)) if m else ""
        pdf_url = ""
        for link in entry.findall(f"{_ATOM}link"):
            if link.get("title") == "pdf" or link.get("type") == "application/pdf":
                pdf_url = link.get("href", "")
                break
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
        published = (entry.findtext(f"{_ATOM}published") or "").strip()
        authors = [
            _clean_ws(a.findtext(f"{_ATOM}name") or "") for a in entry.findall(f"{_ATOM}author")
        ]
        paper: dict[str, Any] = {
            "title": title,
            "authors": authors,
            "year": int(published[:4]) if published[:4].isdigit() else None,
            "date": published[:10] or None,
            "venue": _clean_ws(entry.findtext(f"{_ARXIV}journal_ref") or "") or None,
            "abstract": _clean_ws(entry.findtext(f"{_ATOM}summary") or ""),
            "arxiv_id": arxiv_id or None,
            "doi": (entry.findtext(f"{_ARXIV}doi") or "").strip().lower() or None,
            "pdf_url": pdf_url.replace("http://", "https://", 1) or None,
            "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else entry_id,
            "source": "arxiv",
        }
        if title:
            papers.append(paper)
    return papers


def _s2_fetch(query: str, *, n: int, year_from: int | None) -> list[dict[str, Any]]:
    params: dict[str, str] = {"query": query, "limit": str(n), "fields": S2_FIELDS}
    if year_from:
        params["year"] = f"{year_from}-"
    url = f"{S2_SEARCH_URL}?{urllib.parse.urlencode(params)}"
    headers = {"Accept": "application/json"}
    api_key = _web._config_value(
        "semantic_scholar", "api_key", "SEMANTIC_SCHOLAR_API_KEY", "S2_API_KEY"
    )
    if api_key:
        headers["x-api-key"] = api_key
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            return _parse_s2_json(_http_get(url, headers=headers))
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code != 429 and exc.code < 500:
                raise
            if attempt == 0 and S2_RETRY_DELAY > 0:
                time.sleep(S2_RETRY_DELAY)
    if isinstance(last_exc, urllib.error.HTTPError) and last_exc.code == 429:
        raise RateLimitedError(
            "Semantic Scholar rate limit (HTTP 429) — anonymous quota exhausted; "
            "showing arXiv results only. Retry in ~1 min or set semantic_scholar.api_key."
        ) from last_exc
    assert last_exc is not None
    raise last_exc


def _parse_s2_json(text: str) -> list[dict[str, Any]]:
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Semantic Scholar returned invalid JSON: {exc}") from exc
    papers: list[dict[str, Any]] = []
    for item in (raw.get("data") or []) if isinstance(raw, dict) else []:
        if not isinstance(item, dict) or not item.get("title"):
            continue
        ext = item.get("externalIds") or {}
        arxiv_id = _strip_version(str(ext.get("ArXiv") or "")) or None
        doi = str(ext.get("DOI") or "").strip().lower() or None
        oa = item.get("openAccessPdf") or {}
        pdf_url = str(oa.get("url") or "") if isinstance(oa, dict) else ""
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
        authors = [
            _clean_ws(str(a.get("name") or ""))
            for a in (item.get("authors") or [])
            if isinstance(a, dict)
        ]
        year = item.get("year")
        papers.append(
            {
                "title": _clean_ws(str(item["title"])),
                "authors": authors,
                "year": int(year) if isinstance(year, int) else None,
                "date": str(item.get("publicationDate") or "")[:10] or None,
                "venue": _clean_ws(str(item.get("venue") or "")) or None,
                "citations": item.get("citationCount"),
                "abstract": _clean_ws(str(item.get("abstract") or "")),
                "arxiv_id": arxiv_id,
                "doi": doi,
                "pdf_url": pdf_url or None,
                "url": str(item.get("url") or "")
                or (f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else ""),
                "source": "semantic_scholar",
            }
        )
    return papers


# ── Merge / format ────────────────────────────────────────────────────


def _keys(paper: dict[str, Any]) -> list[str]:
    keys = []
    if paper.get("arxiv_id"):
        keys.append("arxiv:" + str(paper["arxiv_id"]).lower())
    if paper.get("doi"):
        keys.append("doi:" + str(paper["doi"]).lower())
    title = _norm_title(str(paper.get("title") or ""))
    if title:
        keys.append("title:" + title)
    return keys


def _merge_into(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for field in ("arxiv_id", "doi", "venue", "date", "year", "citations"):
        if dst.get(field) in (None, "") and src.get(field) not in (None, ""):
            dst[field] = src[field]
    for field in ("abstract", "authors"):
        if len(src.get(field) or "") > len(dst.get(field) or ""):
            dst[field] = src[field]
    # Prefer arXiv's direct PDF link (always fetchable) over publisher links.
    if src.get("source") == "arxiv" and src.get("pdf_url"):
        dst["pdf_url"] = src["pdf_url"]
    elif not dst.get("pdf_url") and src.get("pdf_url"):
        dst["pdf_url"] = src["pdf_url"]
    if src.get("source") not in dst["sources"]:
        dst["sources"].append(src.get("source"))


def merge_papers(*ranked_lists: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round-robin interleave ranked lists, merging duplicates."""
    merged: list[dict[str, Any]] = []
    index: dict[str, dict[str, Any]] = {}
    longest = max((len(lst) for lst in ranked_lists), default=0)
    for i in range(longest):
        for lst in ranked_lists:
            if i >= len(lst):
                continue
            paper = lst[i]
            existing = next((index[k] for k in _keys(paper) if k in index), None)
            if existing is None:
                existing = {**paper, "sources": [paper.get("source")]}
                merged.append(existing)
            else:
                _merge_into(existing, paper)
            for k in _keys(existing):
                index.setdefault(k, existing)
    return merged


def _compact(paper: dict[str, Any], *, abstract_chars: int) -> dict[str, Any]:
    out: dict[str, Any] = {
        "title": paper.get("title", ""),
        "authors": _authors_str(paper.get("authors") or []),
        "year": paper.get("year"),
    }
    if paper.get("date"):
        out["date"] = paper["date"]
    if paper.get("venue"):
        out["venue"] = _truncate(str(paper["venue"]), 80)
    if paper.get("citations") is not None:
        out["citations"] = paper["citations"]
    out["abstract"] = _truncate(paper.get("abstract") or "", abstract_chars)
    if paper.get("arxiv_id"):
        out["arxiv_id"] = paper["arxiv_id"]
    if paper.get("pdf_url"):
        out["pdf_url"] = paper["pdf_url"]
    out["url"] = paper.get("url") or ""
    return out


def _fit(papers: list[dict[str, Any]], envelope: dict[str, Any]) -> list[dict[str, Any]]:
    """Shrink abstracts (then drop tail results) until the JSON fits."""
    abstract_chars = ABSTRACT_CHARS
    while True:
        compact = [_compact(p, abstract_chars=abstract_chars) for p in papers]
        size = len(json.dumps({**envelope, "results": compact}, ensure_ascii=False))
        if size <= MAX_RESULT_CHARS:
            return compact
        if abstract_chars > 200:
            abstract_chars -= 100
        elif len(papers) > 1:
            papers = papers[:-1]
        else:
            return compact


# ── Tool handler ──────────────────────────────────────────────────────


def _cached_provider(
    workspace: Workspace, provider: str, params: dict[str, Any], fetch: Any
) -> list[dict[str, Any]]:
    key = "papers_v1:" + json.dumps({"provider": provider, **params}, sort_keys=True)
    cached = _web._web_cache_get(workspace, key, ttl_seconds=CACHE_TTL_SECONDS)
    if cached is not None and isinstance(cached.get("papers"), list):
        return cached["papers"]
    papers = fetch()
    _web._web_cache_put(workspace, key, {"papers": papers})
    return papers


def paper_search(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    query = str(args.get("query") or "").strip()
    if not query:
        return {"error": "missing required argument: query"}
    try:
        limit = max(1, min(int(args.get("limit") or 8), 20))
        year_from = int(args["year_from"]) if args.get("year_from") not in (None, "", 0) else None
    except (TypeError, ValueError):
        return {"error": "limit and year_from must be integers"}
    source = str(args.get("source") or "all").lower()
    if source not in _SOURCES:
        return {"error": "source must be one of: arxiv, semantic_scholar, all"}
    sort = str(args.get("sort") or "relevance").lower()
    if sort not in _SORTS:
        return {"error": "sort must be one of: relevance, date"}

    fetch_n = min(limit + 4, 20) if source == "all" else limit
    params = {"query": query, "n": fetch_n, "year_from": year_from, "sort": sort}
    want_s2 = source in {"semantic_scholar", "all"}
    want_arxiv = source in {"arxiv", "all"}

    def run_arxiv() -> list[dict[str, Any]]:
        return _cached_provider(
            workspace, "arxiv", params,
            lambda: _arxiv_fetch(query, n=fetch_n, year_from=year_from, sort=sort),
        )

    def run_s2() -> list[dict[str, Any]]:
        s2_params = {k: v for k, v in params.items() if k != "sort"}
        return _cached_provider(
            workspace, "semantic_scholar", s2_params,
            lambda: _s2_fetch(query, n=fetch_n, year_from=year_from),
        )

    errors: list[str] = []
    s2_papers: list[dict[str, Any]] = []
    arxiv_papers: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        s2_future = pool.submit(run_s2) if want_s2 else None
        arxiv_future = pool.submit(run_arxiv) if want_arxiv else None
        if s2_future is not None:
            try:
                s2_papers = s2_future.result()
            except RateLimitedError as exc:
                errors.append(f"semantic_scholar: {exc}")
                if not want_arxiv:  # fall back to arXiv only
                    want_arxiv = True
                    arxiv_future = pool.submit(run_arxiv)
            except Exception as exc:
                errors.append(f"semantic_scholar: {_error_text(exc)}")
        if arxiv_future is not None:
            try:
                arxiv_papers = arxiv_future.result()
            except Exception as exc:
                errors.append(f"arxiv: {_error_text(exc)}")

    merged = merge_papers(s2_papers, arxiv_papers)
    if year_from:
        merged = [p for p in merged if not p.get("year") or p["year"] >= year_from]
    if sort == "date":
        merged.sort(key=lambda p: str(p.get("date") or p.get("year") or ""), reverse=True)
    merged = merged[:limit]

    used = [name for name, lst in (("semantic_scholar", s2_papers), ("arxiv", arxiv_papers)) if lst]
    envelope: dict[str, Any] = {"query": query, "sources": used, "sort": sort}
    if errors:
        envelope["errors"] = errors
    if not merged:
        if not errors:
            envelope["hint"] = "No papers found; try broader or different keywords."
        return {**envelope, "count": 0, "results": []}
    envelope["next"] = _NEXT_HINT
    envelope["count"] = len(merged)
    results = _fit(merged, envelope)
    envelope["count"] = len(results)
    return {**envelope, "results": results}


def _error_text(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code} {exc.reason}"
    if isinstance(exc, urllib.error.URLError):
        return f"network error: {exc.reason}"
    return str(exc) or exc.__class__.__name__


__all__ = ["merge_papers", "paper_search"]
