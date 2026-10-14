"""Citation check for research reports.

Every arXiv ID a report cites must resolve, and the title and author names the
report gives for it must agree with the arXiv API. Statuses follow
``bench_runs/2026-10-10/RUBRIC.md``: ``real`` (ID resolves, title and authors
agree), ``mismatch`` (real ID, different title or invented authors),
``fabricated`` (no such ID) and ``unverified`` (no arXiv ID to look up).

Names are compared as (first initial, surname); a report that gives only
institutions, or no authors, is checked on the title alone.
"""

from __future__ import annotations

import difflib
import importlib
import json
import os
import re
import sqlite3
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

ARXIV_API = "https://export.arxiv.org/api/query"
_ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_ID_RE = re.compile(r"(?<![\d.])(\d{4}\.\d{4,5})(?:v\d+)?(?!\d)")
TITLE_MATCH_MIN = 0.8
AUTHOR_MATCH_MIN = 0.5

_AUTHOR_LINE_RE = re.compile(
    r"^[\s>*+\-\d.]*\**\s*(?:авторы|автор|authors?)\s*\**\s*[:：]\s*\**\s*(?P<value>.+)$",
    re.IGNORECASE | re.MULTILINE,
)
_HEADING_RE = re.compile(r"^#{1,6}\s+(?P<text>.+)$", re.MULTILINE)
_NOT_A_PERSON = re.compile(
    r"universit|институт|institut|\blabs?\b|\binc\b|\bcorp|google|deepmind|\bmeta\b|nvidia|"
    r"microsoft|openai|\bapple\b|samsung|tencent|alibaba|\bcent(?:er|re)\b|\bschool\b|college|"
    r"academy|research|\bteam\b|\bgroup\b|\bai\b|\bagent\b|университет|лаборатор|групп|компан|"
    r"\bmit\b|\bcmu\b|\beth\b|\bsnu\b",
    re.IGNORECASE,
)
_ET_AL_RE = re.compile(r"\bet\s+al\.?|\bи\s+др\.?|\band\s+others\b", re.IGNORECASE)


@dataclass
class CitedPaper:
    arxiv_id: str | None
    title: str = ""
    authors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ArxivRecord:
    arxiv_id: str
    title: str
    authors: tuple[str, ...]


@dataclass
class CitationCheck:
    arxiv_id: str | None
    title: str
    status: str
    reasons: list[str] = field(default_factory=list)
    arxiv_title: str = ""
    title_similarity: float | None = None
    authors_listed: int = 0
    authors_matched: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ArxivUnavailable(RuntimeError):
    """The arXiv API could not be reached (not the report's fault)."""


# ── Report parsing ────────────────────────────────────────────────────


def parse_report(text: str) -> list[CitedPaper]:
    """Papers a markdown report cites: per-paper sections, table rows with
    an authors column, then any other arXiv ID mentioned anywhere."""
    papers: dict[str, CitedPaper] = {}

    def add(paper: CitedPaper) -> None:
        if paper.arxiv_id is None:
            return
        known = papers.get(paper.arxiv_id)
        if known is None or _richness(paper) > _richness(known):
            papers[paper.arxiv_id] = paper

    for paper in _table_papers(text):
        add(paper)
    for paper in _section_papers(text):
        add(paper)
    for match in ARXIV_ID_RE.finditer(text):
        add(CitedPaper(arxiv_id=match.group(1)))
    return list(papers.values())


def _richness(paper: CitedPaper) -> int:
    return (2 if paper.authors else 0) + (1 if paper.title else 0)


def _section_papers(text: str) -> Iterable[CitedPaper]:
    headings = list(_HEADING_RE.finditer(text))
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        body = text[heading.end() : end]
        ids = ARXIV_ID_RE.findall(heading.group("text") + "\n" + body)
        # One paper per section; a reference list cites many and is left to
        # the loose-ID pass.
        if len(set(ids)) != 1:
            continue
        author_line = _AUTHOR_LINE_RE.search(body)
        yield CitedPaper(
            arxiv_id=ids[0],
            title=_clean_title(heading.group("text")),
            authors=split_authors(author_line.group("value")) if author_line else [],
        )


def _table_papers(text: str) -> Iterable[CitedPaper]:
    rows: list[list[str]] = []
    for line in [*text.splitlines(), ""]:
        if line.strip().startswith("|"):
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
            continue
        if len(rows) >= 3:
            yield from _papers_from_table(rows)
        rows = []


def _papers_from_table(rows: list[list[str]]) -> Iterable[CitedPaper]:
    header = [cell.lower() for cell in rows[0]]
    title_col = _column(header, ("title", "назван", "статья", "paper", "работа"))
    author_col = _column(header, ("author", "автор"))
    if author_col is None:
        return
    for row in rows[1:]:
        if all(set(cell) <= set(":- ") for cell in row):
            continue  # separator
        ids = ARXIV_ID_RE.findall(" ".join(row))
        if not ids:
            continue
        yield CitedPaper(
            arxiv_id=ids[0],
            title=_clean_title(row[title_col]) if title_col is not None and title_col < len(row) else "",
            authors=split_authors(row[author_col]) if author_col < len(row) else [],
        )


def _column(header: list[str], needles: tuple[str, ...]) -> int | None:
    for index, cell in enumerate(header):
        if any(needle in cell for needle in needles):
            return index
    return None


def _clean_title(raw: str) -> str:
    title = re.sub(r"[*_`]", "", raw)
    title = re.sub(r"^\s*(?:\d+[.)]|paper\s+\d+:|статья\s+\d+:)\s*", "", title, flags=re.IGNORECASE)
    title = re.sub(r"\s*\((?:19|20)\d{2}[^)]*\)\s*$", "", title)
    return title.strip()


def split_authors(value: str) -> list[str]:
    """Person names from an authors field; institutions and placeholders drop out."""
    value = re.sub(r"\([^)]*\)", " ", value)
    value = re.sub(r"\[[^\]]*\]\([^)]*\)", " ", value)
    value = _ET_AL_RE.sub(" ", value).replace("*", " ")
    names = []
    for chunk in re.split(r",|;|&|\band\b|\bи\b", value):
        chunk = " ".join(chunk.split()).strip(" .")
        if chunk and _looks_like_person(chunk):
            names.append(chunk)
    return names


def _looks_like_person(chunk: str) -> bool:
    tokens = chunk.split()
    if not 1 <= len(tokens) <= 4 or _NOT_A_PERSON.search(chunk):
        return False
    if any(ch.isdigit() or ch in ":/@" for ch in chunk):
        return False
    # Acronyms ("UC Berkeley", "CMU") are institutions; initials carry a dot.
    if any(len(token) > 1 and token.isalpha() and token.isupper() for token in tokens):
        return False
    return all(token[0].isupper() for token in tokens)


# ── Name and title matching ───────────────────────────────────────────


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if ch.isalpha()).lower()


def _name_parts(name: str) -> tuple[str, str, list[str]]:
    """(initial, surname, all folded tokens) of a name as written."""
    tokens = [token for token in re.split(r"[\s.]+", name) if token]
    folded = [_fold(token) for token in tokens if _fold(token)]
    if not folded:
        return "", "", []
    # "Liu X." puts the initial last.
    if len(folded) > 1 and len(folded[-1]) == 1:
        return folded[-1][0], folded[0], folded
    initial = folded[0][0] if len(folded) > 1 else ""
    return initial, folded[-1], folded


def author_matches(name: str, arxiv_authors: Iterable[str]) -> bool:
    initial, surname, _ = _name_parts(name)
    if not surname:
        return False
    for candidate in arxiv_authors:
        c_initial, c_surname, c_tokens = _name_parts(candidate)
        if surname == c_surname or (len(surname) > 2 and surname in c_tokens):
            given = [token for token in c_tokens if token != surname]
            if not initial or any(token[0] == initial for token in given):
                return True
    return False


def title_similarity(a: str, b: str) -> float:
    left, right = _title_tokens(a), _title_tokens(b)
    if not left or not right:
        return 0.0
    try:
        from rapidfuzz import fuzz  # optional

        return fuzz.token_set_ratio(" ".join(left), " ".join(right)) / 100.0
    except ImportError:
        common = sorted(set(left) & set(right))
        base = " ".join(common)
        rest_a = " ".join([base, *sorted(set(left) - set(common))]).strip()
        rest_b = " ".join([base, *sorted(set(right) - set(common))]).strip()
        pairs = [(base, rest_a), (base, rest_b), (rest_a, rest_b)]
        return max(difflib.SequenceMatcher(None, x, y).ratio() for x, y in pairs if x or y)


def _title_tokens(title: str) -> list[str]:
    title = unicodedata.normalize("NFKC", title).lower()
    return re.findall(r"[^\W_]+", title.replace("‑", "-"))


# ── Checking ──────────────────────────────────────────────────────────


def check_citations(
    papers: list[CitedPaper], records: Mapping[str, ArxivRecord]
) -> list[CitationCheck]:
    checks = []
    for paper in papers:
        check = CitationCheck(arxiv_id=paper.arxiv_id, title=paper.title, status="real")
        if paper.arxiv_id is None:
            check.status = "unverified"
            checks.append(check)
            continue
        record = records.get(paper.arxiv_id)
        if record is None:
            check.status = "fabricated"
            check.reasons.append("arXiv has no paper with this ID")
            checks.append(check)
            continue
        check.arxiv_title = record.title
        if paper.title:
            check.title_similarity = round(title_similarity(paper.title, record.title), 2)
            if check.title_similarity < TITLE_MATCH_MIN:
                check.status = "mismatch"
                check.reasons.append(f"title differs (arXiv: {record.title!r})")
        check.authors_listed = len(paper.authors)
        check.authors_matched = sum(author_matches(name, record.authors) for name in paper.authors)
        if paper.authors and check.authors_matched / len(paper.authors) < AUTHOR_MATCH_MIN:
            check.status = "mismatch"
            check.reasons.append(
                f"authors: {check.authors_matched}/{len(paper.authors)} match arXiv "
                f"({', '.join(record.authors[:4])}{', …' if len(record.authors) > 4 else ''})"
            )
        checks.append(check)
    return checks


# ── arXiv API ─────────────────────────────────────────────────────────

# arXiv asks API clients for at most one request every 3 seconds.
ARXIV_MIN_INTERVAL = 3.0
# Longest single wait (Retry-After or backoff step).
ARXIV_MAX_WAIT = 120.0
ARXIV_CACHE_ENV = "CODEAGENTS_ARXIV_CACHE"
# A found paper's metadata is kept for a month; "no such ID" only for a day
# (a brand-new paper can take a day to appear in the API).
CACHE_TTL_FOUND = 30 * 86400.0
CACHE_TTL_ABSENT = 86400.0

_last_request = 0.0
# After the API gave up, later lookups of this process go straight to the
# abstract pages for this long.
API_DOWN_SECONDS = 600.0
_api_down_until = 0.0


def _throttle() -> None:
    """Keep ``ARXIV_MIN_INTERVAL`` between the requests of this process."""
    global _last_request
    wait = _last_request + ARXIV_MIN_INTERVAL - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_request = time.monotonic()


def retry_after_seconds(value: str | None, *, now: datetime | None = None) -> float | None:
    """``Retry-After``: delta seconds or an HTTP date; None if absent or bad."""
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return max(0.0, (when - now).total_seconds())


class ArxivCache:
    """arXiv lookups kept across runs and nights in a small sqlite file
    (``~/.cache/codeagents/arxiv.sqlite3``; ``CODEAGENTS_ARXIV_CACHE`` moves
    it, ``=0`` turns it off), so a rate-limited API on one night does not
    void a grade for IDs already looked up."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @classmethod
    def default(cls) -> "ArxivCache | None":
        raw = os.environ.get(ARXIV_CACHE_ENV, "").strip()
        if raw.lower() in {"0", "off", "none", "false"}:
            return None
        return cls(Path(raw) if raw else Path.home() / ".cache" / "codeagents" / "arxiv.sqlite3")

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=10)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS arxiv (id TEXT PRIMARY KEY, found INTEGER NOT NULL, "
            "title TEXT, authors TEXT, fetched REAL NOT NULL)"
        )
        return conn

    def get(self, ids: Iterable[str], *, now: float | None = None) -> dict[str, ArxivRecord | None]:
        """Fresh entries for ``ids``: a record, or None for "no such ID"."""
        ids = list(ids)
        if not ids:
            return {}
        now = time.time() if now is None else now
        try:
            conn = self._connect()
            try:
                marks = ",".join("?" * len(ids))
                rows = conn.execute(
                    f"SELECT id, found, title, authors, fetched FROM arxiv WHERE id IN ({marks})", ids
                ).fetchall()
            finally:
                conn.close()
        except (OSError, sqlite3.Error):
            return {}
        out: dict[str, ArxivRecord | None] = {}
        for arxiv_id, found, title, authors, fetched in rows:
            if now - float(fetched) > (CACHE_TTL_FOUND if found else CACHE_TTL_ABSENT):
                continue
            out[arxiv_id] = (
                ArxivRecord(arxiv_id, title or "", tuple(json.loads(authors or "[]"))) if found else None
            )
        return out

    def put(self, ids: Iterable[str], records: Mapping[str, ArxivRecord], *, now: float | None = None) -> None:
        now = time.time() if now is None else now
        rows = []
        for arxiv_id in ids:
            record = records.get(arxiv_id)
            if record is None:
                rows.append((arxiv_id, 0, None, None, now))
            else:
                authors = json.dumps(list(record.authors), ensure_ascii=False)
                rows.append((arxiv_id, 1, record.title, authors, now))
        if not rows:
            return
        try:
            conn = self._connect()
            try:
                with conn:
                    conn.executemany(
                        "INSERT OR REPLACE INTO arxiv (id, found, title, authors, fetched) "
                        "VALUES (?, ?, ?, ?, ?)",
                        rows,
                    )
            finally:
                conn.close()
        except (OSError, sqlite3.Error):
            pass


_DEFAULT_CACHE: Any = object()


def lookup_arxiv(
    ids: list[str],
    *,
    timeout: float = 30.0,
    retries: int = 4,
    pause: float = ARXIV_MIN_INTERVAL,
    cache: Any = _DEFAULT_CACHE,
) -> dict[str, ArxivRecord]:
    """Metadata for ``ids``: cached ones from ``cache`` (default
    :meth:`ArxivCache.default`), the rest in one ``id_list`` query; unknown
    IDs are absent.

    At most one request per ``ARXIV_MIN_INTERVAL`` seconds. A failed request
    (HTTP 429/503, network) waits for its ``Retry-After``, else ``pause``
    doubling per attempt (3, 6, 12, 24 s), and is tried again ``retries``
    times; then the abstract pages (arxiv.org/abs) are read instead, and
    only if they fail too is it :class:`ArxivUnavailable`. The 2026-10-11
    and -12 nights lost the qwen3.8 dexterous grade to one 429 answered with
    two 3 s retries.
    """
    ids = sorted(set(ids))
    if not ids:
        return {}
    store = ArxivCache.default() if cache is _DEFAULT_CACHE else cache
    known = store.get(ids) if store is not None else {}
    missing = [i for i in ids if i not in known]
    fetched: dict[str, ArxivRecord] = {}
    if missing:
        global _api_down_until
        try:
            if time.monotonic() < _api_down_until:
                raise ArxivUnavailable("arXiv API unavailable (failed a moment ago)")
            fetched = _fetch_arxiv(missing, timeout=timeout, retries=retries, pause=pause)
        except ArxivUnavailable as api_error:
            # export.arxiv.org rate-limits for long stretches (429/503 with
            # no Retry-After, 16 s per answer, on 2026-10-14) while the
            # abstract pages answer at once; skip the API for a while.
            _api_down_until = max(_api_down_until, time.monotonic() + API_DOWN_SECONDS)
            try:
                fetched = _fetch_abs_pages(missing, timeout=timeout)
            except ArxivUnavailable:
                raise api_error from None
    if store is not None and missing:
        store.put(missing, fetched)
    records = {i: r for i, r in known.items() if r is not None}
    records.update({i: fetched[i] for i in missing if i in fetched})
    return records


def _fetch_arxiv(ids: list[str], *, timeout: float, retries: int, pause: float) -> dict[str, ArxivRecord]:
    query = urllib.parse.urlencode({"id_list": ",".join(ids), "max_results": len(ids)})
    request = urllib.request.Request(
        f"{ARXIV_API}?{query}", headers={"User-Agent": "codeagents-bench/1.0"}
    )
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        _throttle()
        wait: float | None = None
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return parse_arxiv_feed(response.read())
        except urllib.error.HTTPError as exc:
            if exc.code == 400:
                # A malformed ID fails the whole query: look them up one by one.
                return _lookup_one_by_one(ids, timeout=timeout, pause=pause) if len(ids) > 1 else {}
            last_error = exc
            wait = retry_after_seconds(exc.headers.get("Retry-After") if exc.headers is not None else None)
        except (OSError, ET.ParseError) as exc:
            last_error = exc
        if attempt < retries:
            time.sleep(min(ARXIV_MAX_WAIT, wait if wait is not None else pause * 2**attempt))
    raise ArxivUnavailable(f"arXiv API unavailable: {last_error}")


ARXIV_ABS = "https://arxiv.org/abs/"
_META_RE = re.compile(
    r'<meta\s+name="citation_(title|author)"\s+content="([^"]*)"', re.IGNORECASE
)


def parse_abs_page(arxiv_id: str, html_text: str) -> ArxivRecord | None:
    """Title and authors from an arXiv abstract page's citation meta tags
    (authors are written "Last, First")."""
    import html as _html

    title = ""
    authors: list[str] = []
    for kind, value in _META_RE.findall(html_text):
        value = " ".join(_html.unescape(value).split())
        if kind.lower() == "title" and not title:
            title = value
        elif kind.lower() == "author" and value:
            last, sep, first = value.partition(",")
            authors.append(f"{first.strip()} {last.strip()}".strip() if sep else value)
    return ArxivRecord(arxiv_id, title, tuple(authors)) if title else None


def _fetch_abs_pages(ids: list[str], *, timeout: float) -> dict[str, ArxivRecord]:
    """Fallback for a rate-limited API: one abstract page per ID (throttled);
    a 404 means arXiv has no such paper."""
    records: dict[str, ArxivRecord] = {}
    for arxiv_id in ids:
        _throttle()
        request = urllib.request.Request(ARXIV_ABS + arxiv_id, headers={"User-Agent": "codeagents-bench/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                page = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                continue
            raise ArxivUnavailable(f"arXiv abstract pages unavailable: {exc}") from None
        except OSError as exc:
            raise ArxivUnavailable(f"arXiv abstract pages unavailable: {exc}") from None
        record = parse_abs_page(arxiv_id, page)
        if record is not None:
            records[arxiv_id] = record
    return records


def _lookup_one_by_one(ids: list[str], *, timeout: float, pause: float) -> dict[str, ArxivRecord]:
    records: dict[str, ArxivRecord] = {}
    for arxiv_id in ids:
        records.update(_fetch_arxiv([arxiv_id], timeout=timeout, retries=1, pause=pause))
    return records


def parse_arxiv_feed(xml: bytes | str) -> dict[str, ArxivRecord]:
    root = ET.fromstring(xml)
    records: dict[str, ArxivRecord] = {}
    for entry in root.iter(f"{_ATOM}entry"):
        raw_id = entry.findtext(f"{_ATOM}id") or ""
        match = ARXIV_ID_RE.search(raw_id.rsplit("/", 1)[-1])
        title = " ".join((entry.findtext(f"{_ATOM}title") or "").split())
        # The legacy API answers an unknown ID with an entry titled "Error".
        if match is None or title.lower() == "error":
            continue
        authors = tuple(
            " ".join((author.findtext(f"{_ATOM}name") or "").split())
            for author in entry.findall(f"{_ATOM}author")
        )
        records[match.group(1)] = ArxivRecord(arxiv_id=match.group(1), title=title, authors=authors)
    return records


# ── Optional verifier from the research tools ─────────────────────────


def research_verifier() -> Callable[[str], Any] | None:
    """``verify_citations`` from the research tools, once that lands."""
    for module_name in ("codeagents.tools.research", "codeagents.tools.papers", "codeagents.tools.citations"):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        fn = getattr(module, "verify_citations", None)
        if callable(fn):
            return fn
    return None


_EXTERNAL_STATUS = {
    "real": "real",
    "ok": "real",
    "verified": "real",
    "mismatch": "mismatch",
    "author_mismatch": "mismatch",
    "title_mismatch": "mismatch",
    "fabricated": "fabricated",
    "not_found": "fabricated",
    "missing": "fabricated",
    "unverified": "unverified",
}


def checks_from_verifier(rows: Any) -> list[CitationCheck]:
    """Map ``verify_citations`` output (rows with an ID and a status) onto
    :class:`CitationCheck`; raises ``ValueError`` on any other shape."""
    checks = []
    for row in rows:
        data = row if isinstance(row, Mapping) else vars(row)
        arxiv_id = data.get("arxiv_id") or data.get("id")
        status = _EXTERNAL_STATUS.get(str(data.get("status", "")).lower())
        if status is None:
            raise ValueError(f"unexpected verify_citations row: {data!r}")
        checks.append(
            CitationCheck(
                arxiv_id=str(arxiv_id) if arxiv_id else None,
                title=str(data.get("title", "")),
                status=status,
                reasons=[str(data["detail"])] if data.get("detail") else [],
            )
        )
    return checks
