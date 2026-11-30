"""Citation checks for research reports — pure Python, no tool plumbing.

:func:`verify_report` reads a markdown report and checks every source it
cites (``[S3]`` ledger keys, arXiv ids, DOIs, URLs):

* **provenance** — the source was really opened in this chat (read_pdf,
  web_fetch, arXiv HTML), not copied from a search snippet or a
  reference list;
* **metadata** — the title, authors and year the report gives match
  arXiv / Crossref / OpenAlex (fuzzy, via rapidfuzz when installed);
* **numbers** — every number in a sentence that cites a source appears
  in a verbatim quote noted for that source in the evidence ledger.

It returns a compact list of mismatches for the model to fix. The
``verify_citations`` tool (:mod:`codeagents.tools.evidence`) runs it
against the chat's ledger; the nightly grader can call it directly with
``opened`` taken from a run's events (:func:`opened_from_events`).

Matching rules borrow from refchecker (github.com/markrussinovich/refchecker):
an id that resolves to a clearly different title is an id mismatch;
author lists match when at least 60% of the cited names are real
authors; year differences are warnings, not errors.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping
from urllib.parse import parse_qsl, urlencode, urlparse
from xml.etree.ElementTree import Element

from codeagents.core.text import fold

# ── Identifiers ───────────────────────────────────────────────────────

_ARXIV_NEW = r"\d{2}(?:0[1-9]|1[0-2])\.\d{4,5}"
_ARXIV_OLD = r"[a-z][a-z\-]*(?:\.[a-z]{2})?/\d{7}"
ARXIV_URL_RE = re.compile(
    rf"arxiv\.org/(?:abs|pdf|html)/({_ARXIV_NEW}|{_ARXIV_OLD})(?:v\d+)?", re.I
)
_ARXIV_TAG_RE = re.compile(rf"\barxiv\s*[:：]?\s*({_ARXIV_NEW}|{_ARXIV_OLD})(?:v\d+)?", re.I)
_ARXIV_BARE_RE = re.compile(rf"(?<![\w./-])({_ARXIV_NEW})(?:v\d+)?(?![\w/]|\.\d)")
_ARXIV_ID_RE = re.compile(rf"^(?:arxiv\s*[:：]?\s*)?({_ARXIV_NEW}|{_ARXIV_OLD})(?:v\d+)?$", re.I)
# Parentheses belong to a DOI or URL only in balanced pairs
# ("10.1016/S0140-6736(20)30183-5", "wiki/Transformer_(deep_learning)"),
# so "(doi:10.1/x)" still ends before its closing parenthesis.
_DOI_RE = re.compile(
    r"\b(10\.\d{4,9}/(?:[^\s\"'<>\]()|,;]|\([^\s\"'<>\]()|,;]*\))+)", re.I
)
_URL_RE = re.compile(r"https?://(?:[^\s<>\]()|\"'`]|\([^\s<>\]()|\"'`]*\))+", re.I)
_KEY_RE = re.compile(r"\[\s*(S\d+(?:\s*[,;–—-]\s*S?\d+)*)\s*\]")
_TRACKING_PARAMS = re.compile(r"^(utm_|ref$|ref_src$|fbclid$|gclid$)")


def normalize_arxiv_id(value: str) -> str | None:
    """``"arXiv:2403.12421v2"`` → ``"2403.12421"``; None if not an arXiv id."""
    m = _ARXIV_ID_RE.match((value or "").strip())
    return m.group(1).lower() if m else None


_DOI_LABEL = re.compile(r"^doi:\s*", re.I)
_DOI_URL_PREFIX = re.compile(r"^https?://(?:dx\.)?doi\.org/", re.I)
_ARXIV_DOI = re.compile(r"10\.48550/arxiv\.(.+)$", re.I)
ATOM = "{http://www.w3.org/2005/Atom}"


def strip_doi_url(value: str) -> str:
    return _DOI_URL_PREFIX.sub("", value)


def arxiv_doi_suffix(doi: str) -> str | None:
    match = _ARXIV_DOI.match(doi)
    return match.group(1) if match else None


def normalize_doi(value: str) -> str:
    value = value.strip()
    label = _DOI_LABEL.match(value)
    doi = value[label.end():] if label else strip_doi_url(value)
    return _trim_closing(doi).lower()


def atom_text(entry: Element, field: str) -> str:
    """Collapse whitespace in a human-readable arXiv Atom field."""
    return " ".join((entry.findtext(f"{ATOM}{field}") or "").split())


def atom_authors(entry: Element) -> list[str]:
    return [atom_text(author, "name") for author in entry.findall(f"{ATOM}author")]


def _trim_closing(text: str) -> str:
    """Drop trailing punctuation and closing parentheses that close nothing."""
    while text:
        if text[-1] in ".,;:":
            text = text[:-1]
        elif text[-1] == ")" and text.count(")") > text.count("("):
            text = text[:-1]
        else:
            break
    return text


def normalize_url(url: str) -> str:
    """Host + path (+ meaningful query), lower-cased host, no fragment."""
    parsed = urlparse(url.strip())
    host = (parsed.netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = re.sub(r"/+$", "", parsed.path or "")
    query = urlencode(
        [(k, v) for k, v in parse_qsl(parsed.query) if not _TRACKING_PARAMS.match(k.lower())]
    )
    return host + path + (f"?{query}" if query else "")


def identity(ref: str) -> str | None:
    """Canonical identity of a reference: ``S3``, ``arxiv:…``, ``doi:…`` or ``url:…``."""
    ref = (ref or "").strip().strip("[]")
    if not ref:
        return None
    if re.fullmatch(r"S\d+", ref):
        return ref
    arxiv = normalize_arxiv_id(ref)
    if arxiv:
        return f"arxiv:{arxiv}"
    m = ARXIV_URL_RE.search(ref)
    if m and ref.lower().startswith(("http", "arxiv.org", "www.arxiv.org", "export.arxiv.org")):
        return f"arxiv:{m.group(1).lower()}"
    if re.match(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*|10\.\d{4,9}/)", ref, re.I):
        doi = normalize_doi(ref)
        arxiv = normalize_arxiv_id(arxiv_doi_suffix(doi) or "")
        if arxiv:
            return f"arxiv:{arxiv}"
        return f"doi:{doi}"
    if re.match(r"^https?://", ref, re.I):
        return f"url:{normalize_url(ref)}"
    return None


def source_identities(source: Mapping[str, Any]) -> set[str]:
    """All identities a ledger source record answers to."""
    out: set[str] = set()
    if source.get("arxiv_id"):
        out.add(f"arxiv:{str(source['arxiv_id']).lower()}")
    if source.get("doi"):
        out.add(f"doi:{normalize_doi(str(source['doi']))}")
    for url in [source.get("url"), *(source.get("urls") or [])]:
        if url:
            # A local file has no web identity; its path stands in for one.
            out.add(identity(str(url)) or f"file:{url}")
    return out


# ── Text helpers ──────────────────────────────────────────────────────

def norm_title(text: str) -> str:
    text = fold(text).replace("&", " and ")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def _ratio(a: str, b: str) -> float:
    try:
        from rapidfuzz import fuzz

        return float(fuzz.ratio(a, b))
    except ImportError:  # pragma: no cover - rapidfuzz is optional
        return difflib.SequenceMatcher(None, a, b).ratio() * 100


def _token_set_ratio(a: str, b: str) -> float:
    try:
        from rapidfuzz import fuzz

        return float(fuzz.token_set_ratio(a, b))
    except ImportError:  # pragma: no cover
        ta, tb = set(a.split()), set(b.split())
        if not ta or not tb:
            return 0.0
        return 100.0 * len(ta & tb) / min(len(ta), len(tb))


def _strip_md(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text or "")
    text = re.sub(r"\[([^\]]*)\]\((?:[^()]|\([^()]*\))*\)", r"\1", text)  # [text](url) -> text
    text = re.sub(r"[*_`]+", "", text)
    return " ".join(text.split())


# ── Numbers ───────────────────────────────────────────────────────────

_NUM_RE = re.compile(
    # A range end or a ratio ("30-50%", "2-3x", "85.1/90.2") follows a digit
    # and a dash or slash. Any other number must not touch a word, dot or
    # slash ("GPT-4", "v1.2", "arXiv:2403") and may carry a sign ("-3.2%").
    # Thousands are grouped by commas or spaces ("1,024", "1 024").
    r"(?:(?<=\d[-/])|(?<![\w.,/:#\-−+])(?P<sign>[-−+](?=\d))?)"
    r"(?P<whole>\d{1,3}(?:[,   ]\d{3})+(?!\d)|\d+)"
    r"(?:[.,](?P<frac>\d+))?"
    r"(?:\s?(?P<unit>%|×|x|k|K|M)(?![A-Za-z]))?"
    r"(?![\w])"
)
# "k = 1,2,4,8": a list of integers, not the decimal 1.2 (a lone "1,5" is).
_COMMA_LIST_RE = re.compile(r"(?<![\w.,])\d+(?:,\d+){2,}(?!\w|[.,]\d)")
_THOUSANDS_RE = re.compile(r"\d{1,3}(?:,\d{3})+")
_NUM_SKIP_WORDS = re.compile(
    r"(?:table|tab\.|fig\.?|figure|eq\.?|equation|section|sec\.|appendix|chapter|page|p\.|"
    r"таблиц\w*|рис\.?|рисун\w*|раздел\w*|стр\.?)\s*$",
    re.I,
)
_RANGE_DASHES = "-/–—"
_MONTHS_EN = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
)
_MONTHS_RU = (
    r"(?i:январ[яь]|феврал[яь]|марта?|апрел[яь]|ма[яй]|июн[яь]|июл[яь]|августа?|"
    r"сентябр[яь]|октябр[яь]|ноябр[яь]|декабр[яь])"
)
_DAY = r"(?:[12]?\d|3[01])(?:st|nd|rd|th)?"
# Model and software names whose version is not a result ("Llama 3.1",
# "Qwen 2.5", "Python 3.11").
_VERSIONED_NAMES = (
    r"llama|qwen|gemma|gpt|claude|mistral|mixtral|phi|deepseek|gemini|grok|olmo|falcon|"
    r"vicuna|internlm|chatglm|glm|baichuan|minicpm|smollm|granite|nemotron|codellama|"
    r"starcoder|python|cuda|pytorch|tensorflow|ubuntu|ios|android|macos|windows"
)
# Spans whose numbers are not claims: numeric reference markers ("[12]",
# "[3, 5]"), dates ("12 March 2024", "March 12", "2024-03-12"), versions
# ("Version 2.0", "Llama 3.1").
_NOT_CLAIM_RE = re.compile(
    "|".join(
        [
            r"\[\s*\d{1,3}(?:\s*[,;–—-]\s*\d{1,3})*\s*\]",
            rf"\b{_DAY}\s+(?:{_MONTHS_EN}|{_MONTHS_RU})(?!\w)",
            rf"\b{_MONTHS_EN}\s+{_DAY}\b",
            r"\b(?:19|20)\d{2}[-/.]\d{1,2}[-/.]\d{1,2}\b",
            r"\b\d{1,2}[-/.]\d{1,2}[-/.](?:19|20)\d{2}\b",
            r"(?i:\b(?:version|ver\.|release|версия|версии|версию)\s*v?\d+(?:\.\d+)*)",
            rf"(?i:\b(?:{_VERSIONED_NAMES})\s+v?\d+(?:\.\d+)*)",
        ]
    )
)


@dataclass(frozen=True)
class Number:
    raw: str
    value: float
    decimals: int


def _list_commas(m: re.Match[str]) -> str:
    value = m.group(0)
    return value if _THOUSANDS_RE.fullmatch(value) else value.replace(",", ";")


def extract_numbers(text: str, *, for_report: bool = False) -> list[Number]:
    """Numbers in ``text``. ``for_report`` drops ones that are not claims
    (years, single digits, table/figure/page numbers, dates, versions,
    numeric reference markers)."""
    # List commas become ";" (same offsets): it ends one number and lets
    # the next one start.
    text = _COMMA_LIST_RE.sub(_list_commas, text or "")
    out: list[Number] = []
    not_claims = [m.span() for m in _NOT_CLAIM_RE.finditer(text)] if for_report else []
    prev_end, prev_labelled = -2, False
    for m in _NUM_RE.finditer(text):
        whole, frac, unit = m.group("whole"), m.group("frac"), m.group("unit") or ""
        digits = re.sub(r"[,   ]", "", whole)
        try:
            value = float(f"{digits}.{frac}" if frac else digits)
        except ValueError:
            continue
        if unit in {"k", "K"}:
            value *= 1_000
        elif unit == "M":
            value *= 1_000_000
        if m.group("sign") in {"-", "−"}:
            value = -value
        if for_report:
            # A range end shares the label of its start ("Table 11-12", "pp. 12-20").
            range_end = m.start() == prev_end + 1 and text[prev_end : m.start()] in _RANGE_DASHES
            labelled = (range_end and prev_labelled) or bool(
                _NUM_SKIP_WORDS.search(text[max(0, m.start() - 14) : m.start()])
            )
            prev_end, prev_labelled = m.end(), labelled
            if labelled or any(a <= m.start() < b for a, b in not_claims):
                continue
            plain_int = not frac and not unit
            if plain_int and abs(value) < 10:
                continue
            if plain_int and 1900 <= value <= 2099 and len(digits) == 4:
                continue
        out.append(Number(raw=m.group(0).strip(), value=value, decimals=len(frac or "")))
    return out


def number_supported(number: Number, candidates: Iterable[Number]) -> bool:
    """Equal, or equal after rounding the source value (87.9% → "88%",
    86.5 → "87")."""
    for cand in candidates:
        if abs(cand.value - number.value) < 1e-9:
            return True
        if (
            cand.decimals > number.decimals
            and abs(cand.value - number.value) <= 0.5 * 10 ** -number.decimals + 1e-9
        ):
            return True
    return False


# ── Report parsing ────────────────────────────────────────────────────

_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")
_FIELD_RE = re.compile(
    r"^\s*(?:[-*+•]\s+|\d+[.)]\s+)?\**\s*"
    r"(authors?|author\(s\)|авторы|автор\(ы\)|автор|year|год|link|links|ссылка|url|arxiv|doi|"
    r"venue|title|название)\s*\**\s*[:：]\s*\**\s*(.*)$",
    re.I,
)
# The whole heading is the word ("## 9. References", "## Источники:"), so a
# section such as "## Sources of error" is not mistaken for a bibliography.
_REFS_WORDS = (
    r"(?:references?|bibliography|sources|works cited|литература|источники|"
    r"список литературы|ссылки)"
)
_REFS_HEADING_RE = re.compile(
    rf"^\s{{0,3}}#{{1,6}}\s*\**\s*(?:\d+[.)]?\s*)?{_REFS_WORDS}\s*\**\s*:?\s*$", re.I
)
_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*+•]\s+|\d+[.)]\s+|\[\w+\]\s*)")
_YEAR_PAREN_RE = re.compile(r"\((?:[^()]*?,\s*)?((?:19|20)\d{2})[a-z]?\)")
_YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_AUTHOR_LABELS = {"author", "authors", "author(s)", "авторы", "автор(ы)", "автор"}
_YEAR_LABELS = {"year", "год"}
_LINK_LABELS = {"link", "links", "ссылка", "url", "arxiv", "doi"}
_TITLE_COLS = ("title", "название", "paper", "статья", "работа")
_AUTHOR_COLS = ("author", "автор")
_YEAR_COLS = ("year", "год")


@dataclass
class Claim:
    """What the report says about one cited source in one place."""

    ref: str
    line: int
    where: str  # section | table | reference
    title: str | None = None
    authors: str | None = None  # raw text; None = not given
    year: int | None = None
    authors_labelled: bool = False
    # The title is a section heading, which may name a topic rather than
    # the paper ("## Data collection [S1]").
    title_from_heading: bool = False


@dataclass
class _Occurrence:
    ident: str
    start: int
    end: int


@dataclass
class _Unit:
    """A line whose numbers are checked against the cited sources' notes."""

    line: int
    text: str
    refs: list[str]


@dataclass
class ParsedReport:
    refs: list[str] = field(default_factory=list)  # canonical, first-seen order
    lines_of: dict[str, list[int]] = field(default_factory=dict)
    claims: list[Claim] = field(default_factory=list)
    units: list[_Unit] = field(default_factory=list)
    cards_without_authors: dict[str, int] = field(default_factory=dict)


# Where a bare "2403.12421" is an id, not a number: the value of a link
# field, a bibliography line, or the text of a link.
_ID_FIELD_RE = re.compile(
    r"^\s*(?:[-*+•]\s+|\d+[.)]\s+)?[*_]*\s*"
    r"(?:arxiv(?:\s*id)?|e?print|id|links?|url|ссылка|doi)\s*[*_]*\s*[:：]",
    re.I,
)
_BIB_LINE_RE = re.compile(r"^\s*(?:[-*+]\s+)?\[(?:S?\d+)\]")


def _id_position(line: str, start: int, end: int) -> bool:
    if _BIB_LINE_RE.match(line):
        return True
    field_m = _ID_FIELD_RE.match(line)
    if field_m and start >= field_m.end():
        return True
    return bool(re.search(r"\[[^\[\]]*$", line[:start]) and re.match(r"[^\[\]]*\]\(", line[end:]))


def _line_occurrences(
    line: str, *, known: Collection[str] = (), id_context: bool = False
) -> list[_Occurrence]:
    """Identifiers in one line, left to right, without overlaps.

    A bare ``2403.12421`` (no ``arXiv:``, no arxiv.org URL) may just as well
    be a number ("a loss of 1203.5000"), so it counts as an arXiv id only in
    ``id_context`` (a reference list), when it is in ``known`` (cited with a
    prefix or URL elsewhere in the report), or in an id position: a
    Link:/arXiv:/ID: field, a bibliography line ("[S1] …") or a link's text.
    """
    found: list[_Occurrence] = []

    def free(start: int, end: int) -> bool:
        return all(end <= o.start or start >= o.end for o in found)

    for m in _URL_RE.finditer(line):
        url = m.group(0).rstrip(".,;:!?*_")
        ident = identity(url)
        if ident:
            found.append(_Occurrence(ident, m.start(), m.start() + len(url)))
    for m in _ARXIV_TAG_RE.finditer(line):
        if free(m.start(), m.end()):
            found.append(_Occurrence(f"arxiv:{m.group(1).lower()}", m.start(), m.end()))
    for m in _DOI_RE.finditer(line):
        if free(m.start(), m.end()):
            ident = identity(m.group(1).rstrip(".,;:"))
            if ident:
                found.append(_Occurrence(ident, m.start(), m.end()))
    for m in _ARXIV_BARE_RE.finditer(line):
        ident = f"arxiv:{m.group(1).lower()}"
        if free(m.start(), m.end()) and (
            id_context or ident in known or _id_position(line, m.start(), m.end())
        ):
            found.append(_Occurrence(ident, m.start(), m.end()))
    for m in _KEY_RE.finditer(line):
        if not free(m.start(), m.end()):
            continue
        for key in _expand_keys(m.group(1)):
            found.append(_Occurrence(key, m.start(), m.end()))
    found.sort(key=lambda o: o.start)
    return found


def _expand_keys(body: str) -> list[str]:
    keys: list[str] = []
    for part in re.split(r"\s*[,;]\s*", body):
        rng = re.match(r"S(\d+)\s*[–—-]\s*S?(\d+)$", part)
        if rng and int(rng.group(2)) - int(rng.group(1)) < 30:
            keys.extend(f"S{i}" for i in range(int(rng.group(1)), int(rng.group(2)) + 1))
        elif re.fullmatch(r"S\d+", part):
            keys.append(part)
    return keys


def _blank(text: str, occs: list[_Occurrence]) -> str:
    """``text`` with identifier spans replaced by spaces (keeps offsets)."""
    chars = list(text)
    for o in occs:
        for i in range(o.start, min(o.end, len(chars))):
            chars[i] = " "
    return "".join(chars)


_HEADING_YEAR_RE = re.compile(r"(?:\(\s*|,\s*)((?:19|20)\d{2})[a-z]?\s*\)?\s*$")
_SURNAME = r"[A-ZА-ЯЁ][\w'’\-]+"
_ET_AL = r"(?:et\.?\s*al\.?|и\s+др\.?)"
# A byline after the paper's name: "(Xu et al., 2025)", "(Xu and Zhang,
# 2025)", "— Xu et al. (2025)", ", Xu et al." (the year is cut first).
_HEADING_BYLINE_RE = re.compile(
    rf"(?:\(\s*{_SURNAME}(?:\s+{_SURNAME})?(?:\s+{_ET_AL}|\s+(?:and|&|и)\s+{_SURNAME})?"
    rf"|[—–]\s*{_SURNAME}(?:\s+{_SURNAME})?\s+(?:{_ET_AL}|(?:and|&|и)\s+{_SURNAME})"
    rf"|,\s*{_SURNAME}\s+{_ET_AL})"
    rf"(?:,?\s+(?P<year>(?:19|20)\d{{2}})[a-z]?)?[\s,.;]*$"
)


def _clean_heading(text: str) -> tuple[str, int | None]:
    """A card heading's paper name and year, without numbering or byline."""
    year = None
    text = _strip_md(text)
    m = _HEADING_YEAR_RE.search(text)
    if m:
        year = int(m.group(1))
        text = text[: m.start()]
    m = _HEADING_BYLINE_RE.search(text)
    if m:
        if year is None and m.group("year"):
            year = int(m.group("year"))
        text = text[: m.start()]
    text = re.sub(r"^\s*(?:\d+(?:\.\d+)*[.)]?|[IVX]+\.)\s+", "", text)
    return text.strip(" :—–-,"), year


def _cells(row: str) -> list[str]:
    row = row.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|"):
        row = row[:-1]
    return [c.strip() for c in row.split("|")]


def _col(headers: list[str], names: tuple[str, ...]) -> int | None:
    for i, h in enumerate(headers):
        h = _strip_md(h).lower()
        if any(n in h for n in names):
            return i
    return None


def _first_year(text: str) -> int | None:
    m = _YEAR_RE.search(text or "")
    return int(m.group(1)) if m else None


def parse_reference_line(text: str) -> tuple[str | None, str | None, int | None]:
    """``(title, authors, year)`` from one bibliography entry (ids removed)."""
    text = _LIST_MARKER_RE.sub("", text, count=1)
    text = re.sub(r"<[^>]+>", "", text)
    year_m = None
    for year_m in _YEAR_PAREN_RE.finditer(text):
        pass
    year = int(year_m.group(1)) if year_m else _first_year(text)
    title = None
    title_start = None
    for pattern in (r"“([^”]{6,})”", r"\"([^\"]{6,})\"", r"«([^»]{6,})»", r"(?<!\*)\*([^*]{6,})\*(?!\*)",
                    r"(?<!_)_([^_]{6,})_(?!_)"):
        m = re.search(pattern, text)
        if m:
            title, title_start = m.group(1), m.start()
            break
    if title is None and year_m is not None:
        rest = text[year_m.end() :].lstrip(" .,:")
        m = re.match(r"(.{6,}?)(?:\.\s|\.$|$)", rest)
        if m:
            title, title_start = m.group(1), year_m.start()
    authors = None
    if title_start is not None:
        head = text[:title_start]
        head = _YEAR_PAREN_RE.sub("", head)
        head = _strip_md(head).strip(" ,.:;–—-")
        authors = head or None
    if title is not None:
        title = _strip_md(title).strip(" .,")
    return title, authors, year


def parse_report(text: str, *, canonical: Callable[[str], str] = lambda s: s) -> ParsedReport:
    """Find cited sources, the claims made about them and the numbered lines."""
    lines = text.splitlines()

    headings: list[tuple[int, str]] = []
    section_of: list[int | None] = []
    in_refs: list[bool] = []
    current: int | None = None
    is_references = False
    for i, line in enumerate(lines):
        heading = _HEADING_RE.match(line)
        if heading:
            headings.append((i, heading.group(2)))
            current = i
            is_references = bool(_REFS_HEADING_RE.search(line))
        section_of.append(current)
        in_refs.append(is_references)

    # arXiv ids the report gives with a prefix, a URL or in an id position;
    # elsewhere the same bare number is that id too.
    initial = [_line_occurrences(line) for line in lines]
    known = frozenset(o.ident for row in initial for o in row if o.ident.startswith("arxiv:"))

    def occurrences(text: str, *, refs_list: bool = False) -> list[_Occurrence]:
        return _line_occurrences(text, known=known, id_context=refs_list)

    # Context can promote bare IDs only; keep the first parse for other lines.
    occs = [
        occurrences(line, refs_list=in_refs[i]) if _ARXIV_BARE_RE.search(line) else initial[i]
        for i, line in enumerate(lines)
    ]

    # Aliases learned from bibliography lines that start with a key:
    # "[S1] … arXiv:2403.12421" makes arxiv:2403.12421 an alias of S1.
    learned: dict[str, str] = {}
    for line, line_occs in zip(lines, occs):
        m = re.match(r"^\s*(?:[-*+]\s+)?\[(S\d+)\]", line)
        if m:
            for o in line_occs:
                if o.ident != m.group(1):
                    learned.setdefault(o.ident, m.group(1))

    def canon(ident: str) -> str:
        return canonical(learned.get(ident, ident))

    out = ParsedReport()

    # Tables: line -> (header cells, is header/separator row).
    table_header: dict[int, list[str]] = {}
    table_meta_rows: set[int] = set()
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|") and i + 1 < len(lines) and _TABLE_SEP_RE.match(lines[i + 1]):
            header = _cells(lines[i])
            table_meta_rows.update({i, i + 1})
            j = i + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                table_header[j] = header
                j += 1
            i = j
            continue
        i += 1

    for number, line_occs in enumerate(occs, 1):
        for o in line_occs:
            positions = out.lines_of.setdefault(canon(o.ident), [])
            if not positions or positions[-1] != number:
                positions.append(number)
    out.refs = list(out.lines_of)

    # Paper cards: a section that cites exactly one source and has field
    # lines (Authors:, Year:, Link:) or the id in its heading.
    card_of_section: dict[int, str] = {}
    for idx, (hline, htext) in enumerate(headings):
        end = headings[idx + 1][0] if idx + 1 < len(headings) else len(lines)
        refs: set[str] = set()
        # The card's own id sits in the heading or a Link:/arXiv:/DOI: line;
        # other papers mentioned in its body do not make it ambiguous.
        own: set[str] = {canon(o.ident) for o in occs[hline]}
        has_fields = False
        for j in range(hline, end):
            if j in table_header or j in table_meta_rows:
                continue
            refs.update(canon(o.ident) for o in occs[j])
            fm = _FIELD_RE.match(lines[j]) if j > hline else None
            if fm:
                has_fields = True
                if fm.group(1).lower() in _LINK_LABELS:
                    own.update(canon(o.ident) for o in occs[j])
        if in_refs[hline]:
            continue
        if len(own) == 1:
            ref = next(iter(own))
        elif not own and len(refs) == 1 and has_fields:
            ref = next(iter(refs))
        else:
            continue
        card_of_section[hline] = ref
        title, year = _clean_heading(_blank(htext, occurrences(htext)))
        claim = Claim(ref=ref, line=hline + 1, where="section", title=title or None, year=year,
                      title_from_heading=bool(title))
        for j in range(hline + 1, end):
            fm = _FIELD_RE.match(lines[j])
            if not fm:
                continue
            label, value = fm.group(1).lower(), fm.group(2)
            value = _strip_md(_blank(value, occurrences(value)))
            if label in _AUTHOR_LABELS:
                claim.authors = value
                claim.authors_labelled = True
            elif label in _YEAR_LABELS and _first_year(value):
                claim.year = _first_year(value)
            elif label in {"title", "название"} and value:
                claim.title = value
                claim.title_from_heading = False
        out.claims.append(claim)
        if not claim.authors_labelled:
            out.cards_without_authors.setdefault(ref, hline + 1)

    # Table rows and bibliography lines.
    for i, line in enumerate(lines):
        line_refs = list(dict.fromkeys(canon(o.ident) for o in occs[i]))
        if i in table_header and len(line_refs) == 1:
            header = table_header[i]
            cells = _cells(line)
            tcol, acol, ycol = _col(header, _TITLE_COLS), _col(header, _AUTHOR_COLS), _col(header, _YEAR_COLS)

            def cell(col: int | None) -> str | None:
                if col is None or col >= len(cells):
                    return None
                value = cells[col]
                return _strip_md(_blank(value, occurrences(value))) or None

            if tcol is not None or acol is not None:
                year_text = cell(ycol)
                out.claims.append(
                    Claim(
                        ref=line_refs[0],
                        line=i + 1,
                        where="table",
                        title=cell(tcol),
                        authors=cell(acol),
                        year=_first_year(year_text) if year_text else None,
                        authors_labelled=acol is not None,
                    )
                )
        elif i not in table_header and i not in table_meta_rows and len(line_refs) == 1 and (
            in_refs[i] or _BIB_LINE_RE.match(line)
        ) and not _HEADING_RE.match(line):
            title, authors, year = parse_reference_line(_blank(line, occs[i]))
            if title or authors:
                out.claims.append(
                    Claim(ref=line_refs[0], line=i + 1, where="reference", title=title,
                          authors=authors, year=year, authors_labelled=authors is not None)
                )

    # Number units: lines with a citation (or inside a paper card).
    for i, line in enumerate(lines):
        if in_refs[i] or i in table_meta_rows or _HEADING_RE.match(line):
            continue
        fm = _FIELD_RE.match(line)
        if fm and fm.group(1).lower() in (_AUTHOR_LABELS | _YEAR_LABELS | _LINK_LABELS):
            continue
        refs = list(dict.fromkeys(canon(o.ident) for o in occs[i]))
        text_no_ids = _blank(line, occs[i])
        if i in table_header:
            header = table_header[i]
            header_refs = [
                [canon(o.ident) for o in occurrences(h)] for h in header
            ]
            if any(header_refs):
                # Comparison table with one source per column.
                for col, value in enumerate(_cells(line)):
                    col_refs = header_refs[col] if col < len(header_refs) else []
                    if col_refs:
                        out.units.append(_Unit(i + 1, value, col_refs))
                continue
        if not refs:
            sec = section_of[i]
            if sec is not None and sec in card_of_section:
                refs = [card_of_section[sec]]
        if refs:
            out.units.append(_Unit(i + 1, text_no_ids, refs))
    return out


# ── Metadata comparison ───────────────────────────────────────────────

_AFFILIATION_RE = re.compile(
    r"universit|institut|college|school|lab\b|laborator|center|centre|research|academy|inc\b|"
    r"corp|ltd|gmbh|google|deepmind|meta\b|nvidia|microsoft|openai|apple|samsung|tencent|"
    r"alibaba|bytedance|huawei|baidu|amazon|bosch|toyota|disney|\bai\b|berkeley|stanford|"
    r"harvard|oxford|cambridge|princeton|caltech|cornell|tsinghua|peking|zhejiang|fudan|"
    r"университет|институт|лаборатор|центр",
    re.I,
)
# A word in capitals ("UC Berkeley", "ETH Zurich", "CMU") marks an
# institution; person names carry at most single-letter initials.
_ACRONYM_RE = re.compile(r"\b(?!(?:II|III|IV|JR|SR)\b)[A-ZА-Я]{2,}\b")
_PLACEHOLDER_RE = re.compile(
    r"see (?:the )?paper|see pdf|см\.|в статье|не указан|unknown|not (?:given|listed|stated)|"
    r"^n/?a$|^[-–—?]+$|anonymous|various|tbd",
    re.I,
)
_ET_AL_RE = re.compile(r"\bet\.?\s*al\.?|\bи\s+др\.?|\bи\s+соавт\.?|\band others\b", re.I)


# PubMed / Vancouver style: surname, then up to three initials ("Smith AB").
_PUBMED_NAME_RE = re.compile(
    r"^(?P<surname>[A-ZА-ЯЁ][\w'’\-]*(?:\s+[A-ZА-ЯЁ][\w'’\-]*)*)\s+(?P<initials>[A-ZА-ЯЁ]{1,3})$"
)
_NAME_SUFFIXES = {"II", "III", "IV", "JR", "SR"}


def pubmed_name(name: str) -> str:
    """``"Smith AB"`` → ``"A. B. Smith"``; any other name is returned as is."""
    m = _PUBMED_NAME_RE.match(" ".join((name or "").split()))
    if not m or m.group("initials") in _NAME_SUFFIXES or m.group("surname").isupper():
        return name
    initials = " ".join(f"{c}." for c in m.group("initials"))
    return f"{initials} {m.group('surname')}"


def parse_author_names(raw: str | None) -> tuple[list[str], bool]:
    """Person names in an author string, and whether it ends in "et al.".

    Affiliations, placeholders ("see the paper") and parenthesised
    institutions are dropped, so ``([], …)`` means "no authors given".
    """
    if not raw:
        return [], False
    text = _strip_md(raw)
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"[\d*†‡§¶∗]+", " ", text)
    et_al = bool(_ET_AL_RE.search(text))
    text = _ET_AL_RE.sub(" ", text)
    if _PLACEHOLDER_RE.search(text.strip()):
        return [], et_al
    parts = [p.strip(" ,:;") for p in re.split(r";|,|/|\band\b|&|\bи\b", text)]
    # "Liu, X." → "Liu" + "X." → merge initials into the previous name.
    names: list[str] = []
    for part in parts:
        if not part.strip("."):
            continue
        if re.fullmatch(r"(?:[A-ZА-Я]\.?\s*-?){1,3}", part) and names:
            if re.fullmatch(r"[A-ZА-ЯЁ]{2,3}", part):  # "Liu, XY"
                part = " ".join(f"{c}." for c in part)
            names[-1] = f"{part} {names[-1]}"
            continue
        names.append(part.rstrip("."))
    people = []
    affiliations = 0
    for name in names:
        if _AFFILIATION_RE.search(name):
            affiliations += 1
            continue
        # Capitals after a surname are initials ("Smith AB"), not an
        # institution's acronym ("UC Berkeley", "CMU").
        person = pubmed_name(name)
        if person == name and _ACRONYM_RE.search(name):
            affiliations += 1
            continue
        name = person
        if not re.search(r"[A-Za-zА-Яа-яЁё]{2,}", name):
            continue
        if len(name.split()) > 5:  # a sentence, not a name
            continue
        people.append(name)
    if affiliations >= len(people):
        # "CMU/Keio/Berkeley/Bosch": a list of institutions, not people.
        return [], et_al
    return people, et_al


def _name_words(name: str) -> tuple[list[str], list[str]]:
    """``(full words, initials)`` of a person name, folded to ASCII."""
    words = re.findall(r"[a-z][a-z'\-]*\.?", fold(name))
    full = [w.strip(".") for w in words if len(w.strip(".")) > 1 and not w.endswith(".")]
    initials = [w[0] for w in words if w.endswith(".") or len(w.strip(".")) == 1]
    return full, initials


def name_matches(claimed: str, actual: str) -> bool:
    """Surname match (fuzzy) plus a compatible first initial when given."""
    c_full, c_init = _name_words(claimed)
    a_full, a_init = _name_words(actual)
    if not c_full or not a_full:
        return False
    surname = c_full[-1]
    given = c_full[0][0] if len(c_full) > 1 else (c_init[0] if c_init else None)
    for idx, word in enumerate(a_full):
        if word == surname or (len(surname) > 3 and _ratio(word, surname) >= 88):
            if given is None:
                return True
            other = [w[0] for j, w in enumerate(a_full) if j != idx] + a_init
            if given in other:
                return True
    # Reversed order ("Sun Zhaole" for "Zhaole Sun").
    if len(c_full) > 1 and c_full[0] in a_full and c_full[-1] in a_full:
        return True
    return False


def compare_authors(raw: str | None, actual: list[str]) -> tuple[str, str] | None:
    """``(kind, detail)`` when the cited authors do not match, else None."""
    people, _et_al = parse_author_names(raw)
    if not people or not actual:
        return None
    matched = [any(name_matches(p, a) for a in actual) for p in people]
    share = sum(matched) / len(people)
    if share < 0.6:
        return "authors", f"{sum(matched)}/{len(people)} of the names given are authors of this paper"
    if not name_matches(people[0], actual[0]):
        return "first_author", f"the first author is {actual[0]}, not {people[0]}"
    return None


def compare_title(claimed: str, actual: str) -> tuple[str, str] | None:
    c, a = norm_title(claimed), norm_title(actual)
    if not c or not a or c == a:
        return None
    if _ratio(c, a) >= 92:
        return None
    short = norm_title(actual.split(":")[0])
    if c == short or (len(c) < 18 and c in a):
        return None  # short name ("DexUMI") for the paper
    if a.startswith(c) and len(c) >= 15:
        return "title_truncated", "the title is cut short"
    if _token_set_ratio(c, a) >= 90:
        return "title", "the title's words are changed or reordered"
    if _ratio(c, a) < 50 and _token_set_ratio(c, a) < 60:
        return "id_mismatch", "this id belongs to a different paper"
    return "title", "the title differs"


def compare_year(claimed: int | None, meta: Mapping[str, Any]) -> bool:
    """True when ``claimed`` is consistent with the metadata (or unknown)."""
    if not claimed:
        return True
    years = {y for y in (meta.get("year"), meta.get("updated_year"), meta.get("venue_year")) if y}
    if not years:
        return True
    base = meta.get("year")
    return claimed in years or (base is not None and claimed == base + 1)


# ── Verification ──────────────────────────────────────────────────────

_SEVERITY = {
    "unknown_key": "error",
    "not_opened": "error",
    "id_mismatch": "error",
    "title": "error",
    "authors": "error",
    "number": "error",
    "no_notes": "error",
    "title_truncated": "warning",
    "first_author": "warning",
    "authors_missing": "warning",
    "year": "warning",
    "unverified": "warning",
    "heading_mismatch": "warning",
}


@dataclass
class Mismatch:
    kind: str
    ref: str
    detail: str
    line: int | None = None
    severity: str = "error"

    def to_dict(self) -> dict[str, Any]:
        out = {k: v for k, v in asdict(self).items() if v not in (None, "")}
        return out


@dataclass
class VerifyResult:
    mismatches: list[Mismatch]
    refs: list[dict[str, Any]]
    numbers_checked: int = 0
    # Why metadata lookups were skipped (the [network] policy), if they were.
    lookups_skipped: str | None = None

    @property
    def errors(self) -> list[Mismatch]:
        return [m for m in self.mismatches if m.severity == "error"]

    @property
    def warnings(self) -> list[Mismatch]:
        return [m for m in self.mismatches if m.severity != "error"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def by_ref(self) -> dict[str, list[Mismatch]]:
        out: dict[str, list[Mismatch]] = {}
        for m in self.mismatches:
            out.setdefault(m.ref, []).append(m)
        return out

    def to_dict(self, *, limit: int = 40) -> dict[str, Any]:
        errors, warnings = self.errors, self.warnings
        ordered = errors + warnings
        return {
            "ok": not errors,
            "cited": len(self.refs),
            "errors": len(errors),
            "warnings": len(warnings),
            "numbers_checked": self.numbers_checked,
            "mismatches": [m.to_dict() for m in ordered[:limit]],
            **({"omitted": len(ordered) - limit} if len(ordered) > limit else {}),
            **({"network": skipped_lookups_note(self.lookups_skipped)} if self.lookups_skipped else {}),
        }


def skipped_lookups_note(reason: str) -> str:
    return (
        f"metadata lookups skipped: {reason}. Titles, authors and years were not checked "
        "against arXiv/Crossref/OpenAlex."
    )


LookupFn = Callable[[list[dict[str, Any]]], Mapping[str, Mapping[str, Any] | None]]

# A lookup answers per ref with metadata, None ("the APIs do not know this
# id") or a marker {LOOKUP_ERROR: reason} when it could not check the id
# (network failure, time budget); LOOKUP_SKIPPED marks a lookup the
# [network] policy kept offline.
LOOKUP_ERROR = "lookup_error"
LOOKUP_SKIPPED = "lookup_skipped"


def lookup_error(meta: Any) -> str | None:
    """The reason a lookup result is a failure marker, else None."""
    if isinstance(meta, Mapping) and meta.get(LOOKUP_ERROR):
        return str(meta[LOOKUP_ERROR])
    return None


def is_metadata(meta: Any) -> bool:
    """True for real metadata (not None, not a failure marker)."""
    return bool(meta) and lookup_error(meta) is None


def _short_authors(names: list[str], n: int = 4) -> str:
    if len(names) > n:
        return ", ".join(names[:n]) + f" et al. ({len(names)} authors)"
    return ", ".join(names)


def verify_report(
    text: str,
    *,
    sources: Mapping[str, Mapping[str, Any]] | None = None,
    notes: Iterable[Mapping[str, Any]] | None = None,
    opened: Iterable[str] | None = None,
    lookup: LookupFn | None = None,
    check_numbers: bool | None = None,
    seen_text: Callable[[str], str] | None = None,
) -> VerifyResult:
    """Check a markdown report's citations.

    ``sources`` — evidence-ledger sources by key (``{"S1": {url, arxiv_id,
    opened, meta?, …}}``); maps raw ids to keys and supplies provenance.
    ``notes`` — ledger rows (``source_id``, ``verbatim_quote``); enables the
    number check. ``opened`` — extra identities (URLs / arXiv ids / DOIs)
    that count as opened, e.g. from :func:`opened_from_events`. Provenance
    is checked only when ``sources`` or ``opened`` is given.
    ``lookup`` — metadata fetcher (``refs -> {ref: meta}``); ``None`` skips
    the metadata check. ``seen_text(key)`` — the source text the model
    read, used only to make number mismatches more actionable.
    """
    # An empty ledger is still a ledger: its keys are all unknown and
    # nothing in it was opened.
    have_ledger = sources is not None
    sources = dict(sources or {})
    alias: dict[str, str] = {}
    for key, src in sources.items():
        for ident in source_identities(src):
            alias.setdefault(ident, key)
    parsed = parse_report(text, canonical=lambda ident: alias.get(ident, ident))

    opened_set: set[str] | None = None
    if opened is not None or have_ledger:
        opened_set = set()
        for raw in opened or ():
            ident = identity(str(raw)) or str(raw)
            opened_set.add(ident)
            if ident in alias:
                opened_set.add(alias[ident])
        for key, src in sources.items():
            if src.get("opened"):
                opened_set.add(key)
                opened_set.update(source_identities(src))

    mismatches: list[Mismatch] = []
    seen: set[tuple[str, str]] = set()

    def add(kind: str, ref: str, detail: str, line: int | None) -> None:
        if (ref, kind) in seen and kind not in {"number"}:
            return
        seen.add((ref, kind))
        mismatches.append(Mismatch(kind, ref, detail, line, _SEVERITY.get(kind, "error")))

    def first_line(ref: str) -> int | None:
        lines = parsed.lines_of.get(ref) or []
        return lines[0] if lines else None

    # Unknown keys and provenance.
    for ref in parsed.refs:
        if re.fullmatch(r"S\d+", ref) and have_ledger and ref not in sources:
            add("unknown_key", ref, f"[{ref}] is not a source in the evidence ledger", first_line(ref))
            continue
        if opened_set is not None and ref not in opened_set:
            src = sources.get(ref) or {}
            if not (source_identities(src) & opened_set):
                add(
                    "not_opened",
                    ref,
                    "cited but never opened in this chat (read_pdf / web_fetch) - read it "
                    "or remove it",
                    first_line(ref),
                )

    # Metadata.
    claims_by_ref: dict[str, list[Claim]] = {}
    for claim in parsed.claims:
        claims_by_ref.setdefault(claim.ref, []).append(claim)
    metas: dict[str, Mapping[str, Any] | None] = {}
    lookups_skipped: str | None = None
    if lookup is not None:
        wanted: list[dict[str, Any]] = []
        for ref in parsed.refs:
            src = sources.get(ref) or {}
            if src.get("meta"):
                metas[ref] = src["meta"]
                continue
            ids = {"ref": ref}
            ident = ref if ":" in ref else None
            arxiv = src.get("arxiv_id") or (ident[6:] if ident and ident.startswith("arxiv:") else None)
            doi = src.get("doi") or (ident[4:] if ident and ident.startswith("doi:") else None)
            if arxiv:
                ids["arxiv_id"] = arxiv
            elif doi:
                ids["doi"] = doi
            else:
                titles = [c.title for c in claims_by_ref.get(ref, []) if c.title]
                if not titles:
                    continue
                ids["title"] = titles[0]
            wanted.append(ids)
        if wanted:
            try:
                metas.update(lookup(wanted))
            except Exception as exc:
                failed = {LOOKUP_ERROR: f"metadata lookup failed: {exc or type(exc).__name__}"}
                metas.update({item["ref"]: failed for item in wanted})
        for item in wanted:
            ref = item["ref"]
            meta = metas.get(ref)
            error = lookup_error(meta)
            if error is not None:
                metas[ref] = None
                if isinstance(meta, Mapping) and meta.get(LOOKUP_SKIPPED):
                    lookups_skipped = lookups_skipped or error
                else:
                    add(
                        "unverified",
                        ref,
                        f"metadata could not be checked ({error}) - run the check again later",
                        first_line(ref),
                    )
            elif meta is None and ("arxiv_id" in item or "doi" in item):
                add(
                    "unverified",
                    ref,
                    "no metadata found for this id (arXiv/Crossref/OpenAlex) - check the id",
                    first_line(ref),
                )

    for ref in parsed.refs:
        meta = metas.get(ref)
        claims = claims_by_ref.get(ref, [])
        actual_authors = [str(a) for a in (meta or {}).get("authors") or []]
        if meta:
            actual_title = str(meta.get("title") or "")
            for claim in claims:
                if claim.title and actual_title:
                    res = compare_title(claim.title, actual_title)
                    if res and res[0] == "id_mismatch" and claim.title_from_heading:
                        add("heading_mismatch", ref, f'the heading "{claim.title}" does not name '
                            f'this paper ("{actual_title}") - fine for a topic heading; if it is '
                            "meant as the paper's title, the id is wrong", claim.line)
                    elif res:
                        add(res[0], ref, f'{res[1]}: report has "{claim.title}"; the paper is '
                            f'"{actual_title}"', claim.line)
                if claim.authors and actual_authors:
                    res = compare_authors(claim.authors, actual_authors)
                    if res:
                        add(res[0], ref, f'{res[1]}: report has "{_strip_md(claim.authors)[:120]}"; '
                            f"actual authors: {_short_authors(actual_authors)}", claim.line)
                if claim.year and not compare_year(claim.year, meta):
                    add("year", ref, f"report says {claim.year}; the paper is from {meta.get('year')}",
                        claim.line)
        # A paper entry without real author names.
        for claim in claims:
            if claim.authors_labelled and claim.authors is not None:
                people, _ = parse_author_names(claim.authors)
                if not people:
                    detail = "the authors line names no authors"
                    if actual_authors:
                        detail += f"; actual: {_short_authors(actual_authors)}"
                    add("authors_missing", ref, detail, claim.line)
        if ref in parsed.cards_without_authors:
            detail = "the paper's entry has no authors line"
            if actual_authors:
                detail += f"; actual: {_short_authors(actual_authors)}"
            add("authors_missing", ref, detail, parsed.cards_without_authors[ref])

    # Numbers.
    numbers_checked = 0
    if check_numbers is None:
        check_numbers = notes is not None
    if check_numbers:
        quotes: dict[str, list[Number]] = {}
        # Quotes ``note`` could not find in the source text (verified is
        # False) are no evidence: their numbers only sharpen the hint.
        flagged: dict[str, list[Number]] = {}
        for row in notes or ():
            key = str(row.get("source_id") or "")
            quote = str(row.get("verbatim_quote") or row.get("quote") or "")
            bucket = flagged if row.get("verified") is False else quotes
            bucket.setdefault(key, []).extend(extract_numbers(quote))
        flagged_hint = (
            "is only in a note whose quote was not found in the text you read - copy the "
            "exact wording from the source and note it again"
        )
        for unit in parsed.units:
            numbers = extract_numbers(unit.text, for_report=True)
            if not numbers:
                continue
            noted = [r for r in unit.refs if quotes.get(r)]
            if not noted:
                for ref in unit.refs:
                    if flagged.get(ref):
                        detail = (
                            "numbers are cited from this source but its notes' quotes were not "
                            "found in the text you read - copy the exact wording and note it again"
                        )
                    else:
                        detail = (
                            "numbers are cited from this source but none of its notes has a "
                            "quote - note the supporting quotes first"
                        )
                    add("no_notes", ref, detail, unit.line)
                continue
            pool = [n for r in noted for n in quotes[r]]
            for number in numbers:
                numbers_checked += 1
                if number_supported(number, pool):
                    continue
                refs = ", ".join(unit.refs)
                hint = "not in any note for it - correct or remove the number"
                if any(number_supported(number, flagged.get(r, [])) for r in unit.refs):
                    hint = flagged_hint
                elif seen_text is not None and any(
                    number_supported(number, extract_numbers(seen_text(r) or "")) for r in noted
                ):
                    hint = "it is in the text you read but not in your notes - note the quote"
                add("number", refs, f'"{number.raw}" {hint}', unit.line)

    refs_info = []
    for ref in parsed.refs:
        meta = metas.get(ref) or (sources.get(ref) or {}).get("meta") or {}
        refs_info.append(
            {
                "ref": ref,
                "lines": parsed.lines_of.get(ref, [])[:5],
                **({"title": meta.get("title")} if meta.get("title") else {}),
                **(
                    {"opened": ref in opened_set or bool(source_identities(sources.get(ref) or {}) & opened_set)}
                    if opened_set is not None
                    else {}
                ),
            }
        )
    return VerifyResult(
        mismatches=mismatches,
        refs=refs_info,
        numbers_checked=numbers_checked,
        lookups_skipped=lookups_skipped,
    )


# ── Bibliography ──────────────────────────────────────────────────────


def format_authors(names: list[str], *, limit: int = 6) -> str:
    names = [n for n in names if n]
    if len(names) > limit:
        return ", ".join(names[:limit]) + " et al."
    return ", ".join(names)


def format_reference(key: str, source: Mapping[str, Any]) -> str:
    """One bibliography line, rendered from metadata (never from the model)."""
    meta = source.get("meta") or {}
    title = str(meta.get("title") or source.get("title") or "").strip()
    authors = list(meta.get("authors") or source.get("authors") or [])
    year = meta.get("year") or source.get("year")
    arxiv = meta.get("arxiv_id") or source.get("arxiv_id")
    doi = meta.get("doi") or source.get("doi")
    url = source.get("url") or meta.get("url") or ""
    parts: list[str] = []
    if authors:
        parts.append(format_authors([str(a) for a in authors]) + (f" ({year})." if year else "."))
    elif year:
        parts.append(f"({year}).")
    parts.append(f"*{title}*." if title else "")
    if arxiv:
        parts.append(f"arXiv:{arxiv}.")
    elif doi:
        parts.append(f"doi:{doi}.")
    elif meta.get("venue"):
        parts.append(f"{meta['venue']}.")
    if not arxiv and not doi and not authors and source.get("opened_at"):
        parts.append(f"Accessed {str(source['opened_at'])[:10]}.")
    if url:
        parts.append(str(url))
    return f"[{key}] " + " ".join(p for p in parts if p)


def cited_keys(text: str) -> list[str]:
    """``S#`` keys cited in ``text``, in first-seen order."""
    keys: list[str] = []
    for m in _KEY_RE.finditer(text or ""):
        for key in _expand_keys(m.group(1)):
            if key not in keys:
                keys.append(key)
    return keys


_REFS_SECTION_RE = re.compile(
    rf"(?im)^\s{{0,3}}#{{1,6}}\s*\**\s*(?:\d+[.)]?\s*)?{_REFS_WORDS}\s*\**\s*:?\s*$"
)


def replace_references(text: str, bibliography: str) -> str:
    """Drop every References / Sources section of the report and append
    ``bibliography``."""
    while True:
        m = _REFS_SECTION_RE.search(text)
        if not m:
            break
        level = len(re.match(r"\s*(#+)", m.group(0)).group(1))
        rest = text[m.end() :]
        nxt = re.search(rf"(?m)^\s{{0,3}}#{{1,{level}}}\s", rest)
        tail = rest[nxt.start() :] if nxt else ""
        text = text[: m.start()].rstrip() + ("\n\n" + tail.lstrip() if tail.strip() else "")
    return text.rstrip() + "\n\n" + bibliography.strip() + "\n"


# ── Run logs ──────────────────────────────────────────────────────────


def _json_value(value: Any) -> Any:
    """A logged tool argument/result: parsed already, or a JSON string."""
    if isinstance(value, (str, bytes, bytearray)):
        try:
            return json.loads(value or "{}")
        except ValueError:
            return None
    return value


def opened_from_events(events: str | Path | Iterable[Mapping[str, Any]]) -> set[str]:
    """Identities opened successfully by read_pdf / web_fetch in a run log.

    ``events`` is an ``events.jsonl`` path or parsed rows with
    ``{"type": "tool_call", "name", "arguments"}`` and ``{"type":
    "tool_result", "name", "result"}`` (results come in call order).
    """
    if isinstance(events, (str, Path)):
        rows = []
        for line in Path(events).read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    else:
        rows = list(events)
    pending: dict[str, list[str]] = {}
    out: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        name = str(row.get("name") or "")
        if name not in {"read_pdf", "web_fetch"}:
            continue
        if row.get("type") == "tool_call":
            args = _json_value(row.get("arguments"))
            if not isinstance(args, dict):
                args = {}
            pending.setdefault(name, []).append(str(args.get("url") or args.get("path") or ""))
        elif row.get("type") == "tool_result" and pending.get(name):
            target = pending[name].pop(0)
            result = _json_value(row.get("result"))
            if not isinstance(result, dict):
                result = {}  # plain text or a list: the read worked
            if result.get("error"):
                continue
            for raw in (target, str(result.get("source") or ""), str(result.get("url") or "")):
                ident = identity(raw)
                if ident:
                    out.add(ident)
    return out


__all__ = [
    "Claim",
    "Mismatch",
    "VerifyResult",
    "cited_keys",
    "compare_authors",
    "compare_title",
    "extract_numbers",
    "format_reference",
    "identity",
    "is_metadata",
    "lookup_error",
    "name_matches",
    "normalize_arxiv_id",
    "normalize_url",
    "opened_from_events",
    "parse_author_names",
    "pubmed_name",
    "parse_report",
    "replace_references",
    "source_identities",
    "verify_report",
]
