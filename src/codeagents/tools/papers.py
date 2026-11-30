"""Scientific paper search and paper metadata.

``paper_search`` queries arXiv (Atom API) and Semantic Scholar by default,
plus OpenAlex when a key is configured; ``source=`` picks one provider,
including Crossref (DOI registry), Europe PMC (biomedicine, open-access
full text) and Hugging Face daily papers (today's AI papers). Hits are
merged and deduped (arXiv id → DOI → normalised title) into a compact list
sized for 32k-context local models (whole result kept under ~8k chars).

Keys (all optional, read from ``config/local.toml`` / ``.codeagents/
secrets.toml`` sections, env vars, then the macOS Keychain item
``service=codeagents, account=<provider>``):

* ``semantic_scholar.api_key`` / ``SEMANTIC_SCHOLAR_API_KEY`` — own quota
  of 1 request/s (requests are queued to stay under it); without a key the
  shared anonymous pool often answers 429 and we back off.
* ``openalex.api_key`` / ``OPENALEX_API_KEY`` — required by OpenAlex since
  Feb 2026; without it OpenAlex is skipped.
* ``crossref.mailto`` / ``CROSSREF_MAILTO`` — joins Crossref's polite pool.

:func:`lookup_metadata` resolves arXiv ids, DOIs or titles to canonical
metadata (title, authors, year) for citation checks and bibliographies.

Successful per-provider responses are cached in the same SQLite cache as
``web_search`` (``.codeagents/web_cache.sqlite3``).
"""

from __future__ import annotations

import datetime as _dt
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any, Callable

from codeagents.core.workspace import Workspace
from codeagents.tools import web as _web
from codeagents.tools.citations import LOOKUP_ERROR, LOOKUP_SKIPPED

ARXIV_API_URL = "https://export.arxiv.org/api/query"
S2_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_FIELDS = (
    "title,abstract,year,authors,citationCount,externalIds,openAccessPdf,url,"
    "venue,publicationDate"
)
OPENALEX_WORKS_URL = "https://api.openalex.org/works"
CROSSREF_WORKS_URL = "https://api.crossref.org/works"
EUROPEPMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
HF_DAILY_URL = "https://huggingface.co/api/daily_papers"

CACHE_TTL_SECONDS = 6 * 3600
META_CACHE_TTL_SECONDS = 30 * 86_400
MAX_RESULT_CHARS = 8000
ABSTRACT_CHARS = 600
HTTP_TIMEOUT = 20
# Base delay of the S2 backoff on 429/5xx (doubles per retry); tests patch it to 0.
S2_RETRY_DELAY = 1.5
# Semantic Scholar's keyed quota is 1 request/s; tests patch it to 0.
S2_KEY_INTERVAL = 1.05
# Title lookups accept a hit only this similar (rapidfuzz ratio, 0-100).
TITLE_MATCH_MIN = 90
# One lookup_metadata call (all its ids) gets this long; refs still pending
# then are reported as not checked. Lookups run LOOKUP_WORKERS at a time.
LOOKUP_BUDGET_SECONDS = 45
LOOKUP_WORKERS = 4
# An id the APIs do not know is remembered this long, so a verify / fix /
# verify loop does not ask again.
META_MISS_TTL_SECONDS = 3600

_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV = "{http://arxiv.org/schemas/atom}"

_PROVIDERS = ("semantic_scholar", "openalex", "arxiv", "crossref", "europepmc", "hf_daily")
_SOURCES = {*_PROVIDERS, "all"}
_SORTS = {"relevance", "date"}
_KEY_ENV = {
    "semantic_scholar": ("SEMANTIC_SCHOLAR_API_KEY", "S2_API_KEY"),
    "openalex": ("OPENALEX_API_KEY",),
}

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


# ── Keys and rate limits ──────────────────────────────────────────────


def _secret(provider: str) -> str | None:
    """API key for ``provider``: local config, env, then the macOS Keychain."""
    value = _web._config_value(provider, "api_key", *_KEY_ENV.get(provider, ()))
    if value:
        return value
    try:
        from codeagents.core.secrets import read_keychain_secret

        return read_keychain_secret("codeagents", provider)
    except Exception:
        return None


def _crossref_mailto() -> str | None:
    return _web._config_value("crossref", "mailto", "CROSSREF_MAILTO", "CODEAGENTS_CONTACT_EMAIL")


class _RateLimiter:
    """Serialises requests to at most one per ``interval`` seconds."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self, interval: float) -> None:
        if interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + interval
        if start > now:
            time.sleep(start - now)


_S2_LIMITER = _RateLimiter()


# ── Providers ─────────────────────────────────────────────────────────


def _http_get(url: str, *, headers: dict[str, str] | None = None) -> str:
    _status, text = _web._http_get_text(url, headers=headers, timeout=HTTP_TIMEOUT)
    return text


def _http_json(url: str, *, headers: dict[str, str] | None = None, what: str) -> Any:
    text = _http_get(url, headers={"Accept": "application/json", **(headers or {})})
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{what} returned invalid JSON: {exc}") from exc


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
        updated = (entry.findtext(f"{_ATOM}updated") or "").strip()
        authors = [
            _clean_ws(a.findtext(f"{_ATOM}name") or "") for a in entry.findall(f"{_ATOM}author")
        ]
        paper: dict[str, Any] = {
            "title": title,
            "authors": authors,
            "year": int(published[:4]) if published[:4].isdigit() else None,
            "date": published[:10] or None,
            "updated": updated[:10] or None,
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
    api_key = _secret("semantic_scholar")
    if api_key:
        headers["x-api-key"] = api_key
    # With a key: queue to 1 request/s and retry 429s twice. Anonymous: the
    # shared pool is often exhausted, so back off once and give up.
    attempts = 3 if api_key else 2
    last_exc: Exception | None = None
    for attempt in range(attempts):
        if api_key:
            _S2_LIMITER.wait(S2_KEY_INTERVAL)
        try:
            return _parse_s2_json(_http_get(url, headers=headers))
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code != 429 and exc.code < 500:
                raise
            if attempt + 1 < attempts and S2_RETRY_DELAY > 0:
                time.sleep(S2_RETRY_DELAY * 2**attempt)
    if isinstance(last_exc, urllib.error.HTTPError) and last_exc.code == 429:
        hint = (
            "Retry in ~1 min."
            if api_key
            else "Retry in ~1 min or add a free key (semantic_scholar.api_key)."
        )
        raise RateLimitedError(
            "Semantic Scholar rate limit (HTTP 429); showing arXiv results only. " + hint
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


def _strip_tags(text: str) -> str:
    return _clean_ws(re.sub(r"<[^>]+>", " ", text or ""))


def _doi_of(value: Any) -> str | None:
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", str(value or "").strip(), flags=re.I)
    return doi.lower() or None


def _arxiv_from_doi(doi: str | None) -> str | None:
    m = re.match(r"10\.48550/arxiv\.(.+)$", doi or "", re.I)
    return _strip_version(m.group(1)) if m else None


def _openalex_fetch(
    query: str, *, n: int, year_from: int | None, sort: str, api_key: str
) -> list[dict[str, Any]]:
    params: dict[str, str] = {"search": query, "per-page": str(n), "api_key": api_key}
    if year_from:
        params["filter"] = f"from_publication_date:{year_from}-01-01"
    if sort == "date":
        params["sort"] = "publication_date:desc"
    raw = _http_json(f"{OPENALEX_WORKS_URL}?{urllib.parse.urlencode(params)}", what="OpenAlex")
    results = raw.get("results") if isinstance(raw, dict) else None
    return [p for p in (_openalex_work(item) for item in results or []) if p]


def _openalex_abstract(index: Any) -> str:
    """OpenAlex ships abstracts as ``{word: [positions]}``."""
    if not isinstance(index, dict):
        return ""
    slots: dict[int, str] = {}
    for word, positions in index.items():
        for pos in positions or []:
            if isinstance(pos, int):
                slots[pos] = word
    return " ".join(slots[i] for i in sorted(slots))


def _openalex_work(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    title = _clean_ws(str(item.get("title") or item.get("display_name") or ""))
    if not title:
        return None
    doi = _doi_of(item.get("doi"))
    arxiv_id = _arxiv_from_doi(doi)
    for loc in item.get("locations") or []:
        landing = str((loc or {}).get("landing_page_url") or "")
        m = re.search(r"arxiv\.org/abs/([\w.\-/]+)", landing)
        if m and not arxiv_id:
            arxiv_id = _strip_version(m.group(1))
    best = item.get("best_oa_location") or {}
    pdf_url = str(best.get("pdf_url") or (item.get("open_access") or {}).get("oa_url") or "")
    if not pdf_url and arxiv_id:
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
    source = ((item.get("primary_location") or {}).get("source") or {})
    year = item.get("publication_year")
    return {
        "title": title,
        "authors": [
            _clean_ws(str(((a or {}).get("author") or {}).get("display_name") or ""))
            for a in item.get("authorships") or []
        ],
        "year": int(year) if isinstance(year, int) else None,
        "date": str(item.get("publication_date") or "")[:10] or None,
        "venue": _clean_ws(str(source.get("display_name") or "")) or None,
        "citations": item.get("cited_by_count"),
        "abstract": _clean_ws(_openalex_abstract(item.get("abstract_inverted_index"))),
        "arxiv_id": arxiv_id,
        "doi": None if (doi or "").startswith("10.48550/") else doi,
        "pdf_url": pdf_url or None,
        "url": (f"https://doi.org/{doi}" if doi else str(item.get("id") or "")),
        "source": "openalex",
    }


def _crossref_params() -> dict[str, str]:
    mailto = _crossref_mailto()
    return {"mailto": mailto} if mailto else {}


def _crossref_fetch(query: str, *, n: int, year_from: int | None, sort: str) -> list[dict[str, Any]]:
    params: dict[str, str] = {"query.bibliographic": query, "rows": str(n), **_crossref_params()}
    if year_from:
        params["filter"] = f"from-pub-date:{year_from}"
    if sort == "date":
        params.update({"sort": "published", "order": "desc"})
    raw = _http_json(f"{CROSSREF_WORKS_URL}?{urllib.parse.urlencode(params)}", what="Crossref")
    items = ((raw or {}).get("message") or {}).get("items") if isinstance(raw, dict) else None
    return [p for p in (_crossref_work(item) for item in items or []) if p]


def _crossref_work(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    titles = item.get("title") or []
    title = _clean_ws(_strip_tags(str(titles[0] if titles else "")))
    if not title:
        return None
    parts = ((item.get("issued") or item.get("published") or {}).get("date-parts") or [[None]])[0]
    year = parts[0] if parts and isinstance(parts[0], int) else None
    date = "-".join(f"{p:02d}" if i else str(p) for i, p in enumerate(parts) if isinstance(p, int))
    authors = []
    for a in item.get("author") or []:
        name = " ".join(x for x in (a.get("given"), a.get("family")) if x) or a.get("name") or ""
        if name:
            authors.append(_clean_ws(str(name)))
    pdf_url = next(
        (str(link.get("URL")) for link in item.get("link") or []
         if "pdf" in str(link.get("content-type") or "")),
        "",
    )
    doi = _doi_of(item.get("DOI"))
    venue = item.get("container-title") or []
    return {
        "title": title,
        "authors": authors,
        "year": year,
        "date": date or None,
        "venue": _clean_ws(str(venue[0])) if venue else None,
        "citations": item.get("is-referenced-by-count"),
        "abstract": _strip_tags(str(item.get("abstract") or "")),
        "arxiv_id": _arxiv_from_doi(doi),
        "doi": doi,
        "pdf_url": pdf_url or None,
        "url": str(item.get("URL") or (f"https://doi.org/{doi}" if doi else "")),
        "source": "crossref",
    }


def _europepmc_fetch(query: str, *, n: int, year_from: int | None, sort: str) -> list[dict[str, Any]]:
    q = query
    if year_from:
        q = f"({query}) AND (PUB_YEAR:[{year_from} TO 3000])"
    params = {"query": q, "format": "json", "pageSize": str(n), "resultType": "core"}
    if sort == "date":
        params["sort"] = "P_PDATE_D desc"
    raw = _http_json(f"{EUROPEPMC_SEARCH_URL}?{urllib.parse.urlencode(params)}", what="Europe PMC")
    results = ((raw or {}).get("resultList") or {}).get("result") if isinstance(raw, dict) else None
    return [p for p in (_europepmc_work(item) for item in results or []) if p]


def _europepmc_work(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    title = _strip_tags(str(item.get("title") or "")).rstrip(".")
    if not title:
        return None
    from codeagents.tools.citations import pubmed_name

    # fullName is PubMed style ("Smith AB"); first + last name is what the
    # report cites and what citation checks match against.
    authors: list[str] = []
    for a in (item.get("authorList") or {}).get("author") or []:
        if not isinstance(a, dict):
            continue
        first, last = _clean_ws(str(a.get("firstName") or "")), _clean_ws(str(a.get("lastName") or ""))
        if first and last:
            name = f"{first} {last}"
        elif last and a.get("initials"):
            name = pubmed_name(f"{last} {_clean_ws(str(a['initials']))}")
        else:
            name = pubmed_name(_clean_ws(str(a.get("fullName") or a.get("collectiveName") or last)))
        if name:
            authors.append(name)
    if not authors:
        authors = [
            pubmed_name(a.strip())
            for a in str(item.get("authorString") or "").rstrip(".").split(",")
            if a.strip()
        ]
    pmcid = str(item.get("pmcid") or "") or None
    pdf_url = ""
    for full in ((item.get("fullTextUrlList") or {}).get("fullTextUrl") or []):
        if str(full.get("documentStyle")) == "pdf" and str(full.get("availability", "")).lower() in {
            "open access", "free", ""
        }:
            pdf_url = str(full.get("url") or "")
            break
    journal = ((item.get("journalInfo") or {}).get("journal") or {}).get("title")
    year = str(item.get("pubYear") or "")
    pmid = str(item.get("pmid") or "")
    return {
        "title": title,
        "authors": authors,
        "year": int(year) if year.isdigit() else None,
        "date": str(item.get("firstPublicationDate") or "")[:10] or None,
        "venue": _clean_ws(str(journal or item.get("journalTitle") or "")) or None,
        "citations": item.get("citedByCount"),
        "abstract": _strip_tags(str(item.get("abstractText") or "")),
        "arxiv_id": None,
        "doi": _doi_of(item.get("doi")),
        "pmcid": pmcid if pmcid and str(item.get("isOpenAccess")) == "Y" else None,
        "pdf_url": pdf_url or None,
        "url": (
            f"https://europepmc.org/article/PMC/{pmcid}" if pmcid
            else f"https://europepmc.org/article/MED/{pmid}" if pmid else ""
        ),
        "source": "europepmc",
    }


def _hf_daily_fetch(query: str, *, n: int, day: str | None) -> list[dict[str, Any]]:
    """Hugging Face daily papers for ``day`` (default: today, else yesterday)."""
    days = [day] if day else [
        (_dt.datetime.now(_dt.timezone.utc).date() - _dt.timedelta(days=i)).isoformat()
        for i in (0, 1)
    ]
    terms = [w.lower() for w in re.findall(r"[\w\-]+", query) if w.lower() not in _STOPWORDS]
    for d in days:
        raw = _http_json(f"{HF_DAILY_URL}?{urllib.parse.urlencode({'date': d})}", what="HF papers")
        items = [p for p in (_hf_daily_item(it) for it in raw or []) if p] if isinstance(raw, list) else []
        if not items:
            continue
        if terms:
            def hits(p: dict[str, Any]) -> int:
                text = f"{p['title']} {p['abstract']}".lower()
                return sum(1 for t in terms if t in text)

            items = [p for p in items if hits(p)]
            items.sort(key=lambda p: (hits(p), p.get("upvotes") or 0), reverse=True)
        else:
            items.sort(key=lambda p: p.get("upvotes") or 0, reverse=True)
        return items[:n]
    return []


def _hf_daily_item(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    paper = item.get("paper") if isinstance(item.get("paper"), dict) else item
    arxiv_id = _strip_version(str(paper.get("id") or "")) or None
    title = _clean_ws(str(paper.get("title") or item.get("title") or ""))
    if not title:
        return None
    published = str(paper.get("publishedAt") or item.get("publishedAt") or "")
    return {
        "title": title,
        "authors": [
            _clean_ws(str(a.get("name") or "")) for a in paper.get("authors") or [] if isinstance(a, dict)
        ],
        "year": int(published[:4]) if published[:4].isdigit() else None,
        "date": published[:10] or None,
        "venue": None,
        "upvotes": paper.get("upvotes"),
        "abstract": _clean_ws(str(paper.get("summary") or item.get("summary") or "")),
        "arxiv_id": arxiv_id,
        "doi": None,
        "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}" if arxiv_id else None,
        "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else "",
        "source": "hf_daily",
    }


# ── Metadata lookup (citation checks, bibliographies) ─────────────────


def _arxiv_by_ids(ids: list[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for start in range(0, len(ids), 50):
        chunk = ids[start : start + 50]
        params = {"id_list": ",".join(chunk), "max_results": str(len(chunk))}
        for paper in _parse_arxiv_atom(_http_get(f"{ARXIV_API_URL}?{urllib.parse.urlencode(params)}")):
            if paper.get("arxiv_id"):
                out[str(paper["arxiv_id"]).lower()] = paper
    return out


def _crossref_by_doi(doi: str) -> dict[str, Any] | None:
    url = f"{CROSSREF_WORKS_URL}/{urllib.parse.quote(doi, safe='/')}"
    params = _crossref_params()
    if params:
        url += "?" + urllib.parse.urlencode(params)
    raw = _http_json(url, what="Crossref")
    return _crossref_work((raw or {}).get("message")) if isinstance(raw, dict) else None


def _openalex_by_doi(doi: str, api_key: str) -> dict[str, Any] | None:
    url = f"{OPENALEX_WORKS_URL}/doi:{urllib.parse.quote(doi, safe='/')}?" + urllib.parse.urlencode(
        {"api_key": api_key}
    )
    return _openalex_work(_http_json(url, what="OpenAlex"))


def _best_title_match(title: str, candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    from codeagents.tools.citations import _ratio, norm_title

    wanted = norm_title(title)
    best, best_score = None, 0.0
    for cand in candidates:
        score = _ratio(wanted, norm_title(str(cand.get("title") or "")))
        if score > best_score:
            best, best_score = cand, score
    return best if best_score >= TITLE_MATCH_MIN else None


class _LookupFailed(RuntimeError):
    """No answer: the providers failed (``skipped`` False) or the [network]
    policy kept us offline (``skipped`` True)."""

    def __init__(self, reason: str, *, skipped: bool = False) -> None:
        super().__init__(reason)
        self.skipped = skipped


def _not_found(exc: Exception) -> bool:
    return isinstance(exc, urllib.error.HTTPError) and exc.code in {404, 410}


def _network_refusal(url: str, workspace: Workspace | None) -> str | None:
    """Why the ``[network]`` policy keeps a metadata lookup at ``url`` offline.

    The lookups run inside READ_ONLY tools (bibliography, verify_citations,
    save_report), which never prompt: "never" skips them unless the host is
    in ``allow_domains``; "ask" skips them unless the host is allowlisted or
    was approved in this workspace; "always" runs them.
    """
    from codeagents.core.permissions import WorkspaceApprovalStore, load_default_policy

    if workspace is not None and workspace.full_access:
        return None
    host = urllib.parse.urlparse(url).hostname or ""
    decision = load_default_policy().network.decide(host)
    if decision == "allow":
        return None
    site = ".".join(host.split(".")[-2:])
    if decision == "ask":
        if workspace is not None:
            store = WorkspaceApprovalStore(workspace.root)
            if any(store.is_network_host_approved(h) for h in {host, site}):
                return None
        return (
            f'metadata lookups at {host} need approval ([network] policy = "ask"); add '
            f'"{site}" to [network] allow_domains in registry/permissions.toml to allow them'
        )
    return f'network access to {host} is off ([network] policy = "never")'


def _try_providers(
    attempts: list[tuple[str, str, Callable[[], dict[str, Any] | None]]],
    workspace: Workspace | None,
) -> dict[str, Any] | None:
    """First paper any provider finds; None when they answered "not found".

    ``attempts`` are ``(label, url, fetch)``. Raises :class:`_LookupFailed`
    when nothing was found and a provider failed or was kept offline.
    """
    failures: list[str] = []
    skipped: list[str] = []
    answered = False
    for label, url, fetch in attempts:
        refusal = _network_refusal(url, workspace)
        if refusal:
            skipped.append(refusal)
            continue
        try:
            paper = fetch()
        except Exception as exc:
            if _not_found(exc):
                answered = True
            else:
                failures.append(f"{label}: {_error_text(exc)}")
            continue
        if paper:
            return paper
        answered = True
    if failures:
        raise _LookupFailed("; ".join(failures))
    if skipped and not answered:
        raise _LookupFailed(skipped[0], skipped=True)
    return None


def _lookup_doi(doi: str, workspace: Workspace | None) -> dict[str, Any] | None:
    attempts: list[tuple[str, str, Callable[[], dict[str, Any] | None]]] = [
        ("Crossref", CROSSREF_WORKS_URL, lambda: _crossref_by_doi(doi))
    ]
    openalex_key = _secret("openalex")
    if openalex_key:
        attempts.append(("OpenAlex", OPENALEX_WORKS_URL, lambda: _openalex_by_doi(doi, openalex_key)))
    return _try_providers(attempts, workspace)


def _find_by_title(title: str, workspace: Workspace | None = None) -> dict[str, Any] | None:
    """An arXiv title search, then Crossref; only a near-identical title counts."""
    attempts: list[tuple[str, str, Callable[[], dict[str, Any] | None]]] = []
    words = [w for w in re.findall(r"[A-Za-z0-9]{3,}", title) if w.lower() not in _STOPWORDS][:8]
    if words:
        params = {"search_query": " AND ".join(f"ti:{w}" for w in words), "max_results": "5"}
        attempts.append((
            "arXiv",
            ARXIV_API_URL,
            lambda: _best_title_match(
                title, _parse_arxiv_atom(_http_get(f"{ARXIV_API_URL}?{urllib.parse.urlencode(params)}"))
            ),
        ))

    def crossref() -> dict[str, Any] | None:
        params = {"query.bibliographic": title, "rows": "5", **_crossref_params()}
        raw = _http_json(f"{CROSSREF_WORKS_URL}?{urllib.parse.urlencode(params)}", what="Crossref")
        items = ((raw or {}).get("message") or {}).get("items") or []
        return _best_title_match(title, [p for p in map(_crossref_work, items) if p])

    attempts.append(("Crossref", CROSSREF_WORKS_URL, crossref))
    return _try_providers(attempts, workspace)


def _lookup_arxiv_batch(ids: list[str], workspace: Workspace | None) -> dict[str, dict[str, Any]]:
    refusal = _network_refusal(ARXIV_API_URL, workspace)
    if refusal:
        raise _LookupFailed(refusal, skipped=True)
    try:
        return _arxiv_by_ids(ids)
    except Exception as exc:
        raise _LookupFailed(f"arXiv: {_error_text(exc)}") from exc


def _meta_view(paper: dict[str, Any]) -> dict[str, Any]:
    """The fields citation checks and bibliographies use."""
    venue = str(paper.get("venue") or "")
    venue_year = re.search(r"(?<!\d)((?:19|20)\d{2})(?!\d)", venue)
    updated = str(paper.get("updated") or "")
    out = {
        "title": paper.get("title"),
        "authors": list(paper.get("authors") or []),
        "year": paper.get("year"),
        "venue": paper.get("venue"),
        "arxiv_id": paper.get("arxiv_id"),
        "doi": paper.get("doi"),
        "url": paper.get("url"),
        "source": paper.get("source"),
    }
    if updated[:4].isdigit():
        out["updated_year"] = int(updated[:4])
    if venue_year:
        out["venue_year"] = int(venue_year.group(1))
    return {k: v for k, v in out.items() if v not in (None, "", [])}


def _error_marker(exc: BaseException) -> dict[str, Any]:
    if isinstance(exc, _LookupFailed):
        return {LOOKUP_ERROR: str(exc), **({LOOKUP_SKIPPED: True} if exc.skipped else {})}
    return {LOOKUP_ERROR: _error_text(exc) if isinstance(exc, Exception) else str(exc)}


def lookup_metadata(
    refs: list[dict[str, Any]], *, workspace: Workspace | None = None
) -> dict[str, dict[str, Any] | None]:
    """Canonical metadata for ``refs`` (``[{ref, arxiv_id|doi|title}]``).

    arXiv ids are looked up in one batched arXiv API call; DOIs through
    Crossref (then OpenAlex when keyed); title-only refs by an arXiv title
    search, then Crossref, accepting only a near-identical title. The
    lookups run in parallel under one ``LOOKUP_BUDGET_SECONDS`` deadline.

    Per ref: the metadata; ``None`` when the APIs answered "not found"; or
    ``{"lookup_error": reason}`` (plus ``"lookup_skipped": True`` when the
    ``[network]`` policy kept it offline) when it could not be checked.
    Hits are cached for 30 days and misses for ``META_MISS_TTL_SECONDS`` in
    the workspace web cache; failures are not cached.
    """
    out: dict[str, dict[str, Any] | None] = {}

    def cache_get(key: str) -> tuple[bool, dict[str, Any] | None]:
        if workspace is None:
            return False, None
        hit = _web._web_cache_get(workspace, "paper_meta_v1:" + key, ttl_seconds=META_CACHE_TTL_SECONDS)
        if isinstance(hit, dict) and hit.get("meta"):
            return True, hit["meta"]
        miss = _web._web_cache_get(workspace, "paper_meta_miss_v1:" + key, ttl_seconds=META_MISS_TTL_SECONDS)
        return (True, None) if miss else (False, None)

    def cache_put(key: str, meta: dict[str, Any] | None) -> None:
        if workspace is None:
            return
        if meta:
            _web._web_cache_put(workspace, "paper_meta_v1:" + key, {"meta": meta})
        else:
            _web._web_cache_put(workspace, "paper_meta_miss_v1:" + key, {"miss": True})

    # What to look up, deduplicated: lookup key -> ref names.
    arxiv_names: dict[str, list[str]] = {}
    other_names: dict[str, list[str]] = {}
    jobs: dict[str, Callable[[], Any]] = {}
    for ref in refs:
        name = str(ref.get("ref") or "")
        arxiv = _strip_version(str(ref.get("arxiv_id") or "").lower())
        doi = _doi_of(ref.get("doi"))
        title = str(ref.get("title") or "").strip()
        if arxiv:
            key = f"arxiv:{arxiv}"
        elif doi:
            key = f"doi:{doi}"
        elif title:
            key = "title:" + _norm_title(title)
        else:
            out[name] = None
            continue
        cached, meta = cache_get(key)
        if cached:
            out[name] = meta
            continue
        if arxiv:
            arxiv_names.setdefault(arxiv, []).append(name)
            continue
        other_names.setdefault(key, []).append(name)
        if key not in jobs:
            if doi:
                jobs[key] = lambda doi=doi: _lookup_doi(doi, workspace)
            else:
                jobs[key] = lambda title=title: _find_by_title(title, workspace)
    if arxiv_names:
        ids = sorted(arxiv_names)
        jobs["arxiv-batch"] = lambda: _lookup_arxiv_batch(ids, workspace)
    if not jobs:
        return out

    budget = float(LOOKUP_BUDGET_SECONDS)
    pool = ThreadPoolExecutor(max_workers=min(LOOKUP_WORKERS, len(jobs)))
    futures = {key: pool.submit(fn) for key, fn in jobs.items()}
    done, _pending = wait(futures.values(), timeout=budget)
    # Stragglers finish (or time out) in the background; nothing waits on them.
    pool.shutdown(wait=False, cancel_futures=True)

    def result_of(key: str) -> tuple[Any, dict[str, Any] | None]:
        """``(value, error marker)`` of job ``key``."""
        future = futures[key]
        if future not in done:
            return None, {LOOKUP_ERROR: f"timed out after {budget:g}s (arXiv/Crossref/OpenAlex are slow)"}
        try:
            return future.result(), None
        except BaseException as exc:  # noqa: BLE001 - reported per ref
            return None, _error_marker(exc)

    if arxiv_names:
        found, error = result_of("arxiv-batch")
        for arxiv, names in arxiv_names.items():
            if error is not None:
                meta: dict[str, Any] | None = error
            else:
                meta = _meta_view(found[arxiv]) if arxiv in (found or {}) else None
                cache_put(f"arxiv:{arxiv}", meta)
            for name in names:
                out[name] = meta
    for key, names in other_names.items():
        paper, error = result_of(key)
        if error is not None:
            meta = error
        else:
            meta = _meta_view(paper) if paper else None
            cache_put(key, meta)
        for name in names:
            out[name] = meta
    return out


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
    for field in ("arxiv_id", "doi", "pmcid", "venue", "date", "year", "citations", "upvotes"):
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
    elif paper.get("doi"):
        out["doi"] = paper["doi"]
    if paper.get("pmcid"):
        out["pmcid"] = paper["pmcid"]  # open-access full text: read_pdf {"url": "PMC…"}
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
    source = str(args.get("source") or "all").lower()
    if not query and source != "hf_daily":
        return {"error": "missing required argument: query"}
    try:
        limit = max(1, min(int(args.get("limit") or 8), 20))
        year_from = int(args["year_from"]) if args.get("year_from") not in (None, "", 0) else None
    except (TypeError, ValueError):
        return {"error": "limit and year_from must be integers"}
    if source not in _SOURCES:
        return {"error": f"source must be one of: {', '.join(sorted(_SOURCES))}"}
    sort = str(args.get("sort") or "relevance").lower()
    if sort not in _SORTS:
        return {"error": "sort must be one of: relevance, date"}
    day = str(args.get("date") or "").strip() or None
    if day and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
        return {"error": "date must look like YYYY-MM-DD"}

    errors: list[str] = []
    openalex_key = _secret("openalex") if source in {"all", "openalex"} else None
    if source == "all":
        wanted = ["semantic_scholar", "arxiv"] + (["openalex"] if openalex_key else [])
    elif source == "openalex" and not openalex_key:
        errors.append(
            "openalex: needs a free API key since Feb 2026 (openalex.api_key, OPENALEX_API_KEY "
            "or Keychain codeagents/openalex); showing arXiv results instead."
        )
        wanted = ["arxiv"]
    else:
        wanted = [source]

    fetch_n = min(limit + 4, 20) if len(wanted) > 1 else limit
    params = {"query": query, "n": fetch_n, "year_from": year_from, "sort": sort}
    fetchers: dict[str, Callable[[], list[dict[str, Any]]]] = {
        "arxiv": lambda: _arxiv_fetch(query, n=fetch_n, year_from=year_from, sort=sort),
        "semantic_scholar": lambda: _s2_fetch(query, n=fetch_n, year_from=year_from),
        "openalex": lambda: _openalex_fetch(
            query, n=fetch_n, year_from=year_from, sort=sort, api_key=str(openalex_key)
        ),
        "crossref": lambda: _crossref_fetch(query, n=fetch_n, year_from=year_from, sort=sort),
        "europepmc": lambda: _europepmc_fetch(query, n=fetch_n, year_from=year_from, sort=sort),
        "hf_daily": lambda: _hf_daily_fetch(query, n=fetch_n, day=day),
    }

    def run(name: str) -> list[dict[str, Any]]:
        cache_params = dict(params)
        if name == "semantic_scholar":
            cache_params.pop("sort")
        if name == "hf_daily":
            cache_params = {"query": query, "n": fetch_n, "date": day or time.strftime("%Y-%m-%d")}
        return _cached_provider(workspace, name, cache_params, fetchers[name])

    found: dict[str, list[dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=max(len(wanted), 1)) as pool:
        futures = {name: pool.submit(run, name) for name in wanted}
        for name in wanted:
            try:
                found[name] = futures[name].result()
            except RateLimitedError as exc:
                errors.append(f"{name}: {exc}")
                if "arxiv" not in futures:  # fall back to arXiv only
                    futures["arxiv"] = pool.submit(run, "arxiv")
            except Exception as exc:
                errors.append(f"{name}: {_error_text(exc)}")
        if "arxiv" in futures and "arxiv" not in wanted:
            try:
                found["arxiv"] = futures["arxiv"].result()
            except Exception as exc:
                errors.append(f"arxiv: {_error_text(exc)}")

    order = [name for name in _PROVIDERS if name in found]
    merged = merge_papers(*(found[name] for name in order))
    if year_from:
        merged = [p for p in merged if not p.get("year") or p["year"] >= year_from]
    if sort == "date":
        merged.sort(key=lambda p: str(p.get("date") or p.get("year") or ""), reverse=True)
    merged = merged[:limit]

    used = [name for name in order if found[name]]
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


__all__ = ["lookup_metadata", "merge_papers", "paper_search"]
