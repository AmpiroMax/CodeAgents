"""Paper reading tool.

Exposes a single ``read_pdf`` tool that reads a paper from a local PDF
(resolved against the workspace), an HTTPS URL, an arXiv id / link
(``2401.12345``, ``arxiv:2401.12345``, ``arxiv.org/abs/...``) or a Europe
PMC open-access id (``PMC1234567``).

Structure, not plain text:
  * arXiv papers are read from their HTML version
    (``https://arxiv.org/html/<id>``, LaTeXML) when it exists: real section
    headings, tables and the author list. Otherwise the PDF is used.
  * PDFs are converted to Markdown per page with ``pymupdf4llm`` (headings,
    tables, page-addressable), falling back to ``pypdf`` plain text when it
    is not installed or fails on a page.
  * ``PMC…`` ids read the open-access JATS full text from Europe PMC.

Built for 32k-context local models:
  * Output is compact — ``{source, title?, n_pages, pages_read, text,
    truncated, cite_as}`` — and ``text`` is capped by ``max_chars`` (default
    8k, below the 12k tool-result cap even after JSON escaping) with
    ``--- Page N ---`` markers (``--- Part N ---`` for HTML/XML sources,
    whose "pages" are section-aligned parts).
  * ``find`` jumps to the first section heading (or, failing that, the
    first occurrence) matching a string such as ``"Abstract"``,
    ``"Results"`` or ``"Conclusion"`` and returns the window from there, so
    a paper can be read in pieces. A miss returns the detected outline.
  * Downloads are capped at 50 MB, bounded by a wall-clock deadline and
    cached (PDF bytes + per-page text, HTML parts) under
    ``.codeagents/pdf_cache`` so reading a paper piece by piece only
    downloads it once.
  * Every successful read is recorded in the chat's evidence ledger
    (:mod:`codeagents.tools.evidence`); ``cite_as`` is the key to note and
    cite it by. No OCR for scanned PDFs.
"""

from __future__ import annotations

import hashlib
import html as _html
import json
import os
import re
import tempfile
import time
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

from codeagents.core.permissions import Permission
from codeagents.tools import ParamSpec, ToolRegistry, ToolSpec, netguard
from codeagents.core.workspace import Workspace


_PDF_SIGNATURE = b"%PDF"
MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024
MAX_HTML_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_CHARS = 8_000
MAX_PAGES = 300
CACHE_TTL_SECONDS = 7 * 86_400
CACHE_MAX_FILES = 40
# Target size of one "part" of an HTML / XML paper (section-aligned).
PART_CHARS = 4_000
# "auto": pymupdf4llm Markdown when installed, else pypdf; "pypdf": plain text.
PDF_ENGINE = "auto"
EUROPEPMC_FULLTEXT_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
_PMCID_RE = re.compile(r"(?:^|/)(PMC\d{4,10})(?:[/?#]|$)", re.IGNORECASE)

_ARXIV_ID_RE = re.compile(
    r"^(?:arxiv:\s*)?((?:\d{4}\.\d{4,5}|[a-z][a-z\-]*(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?)$",
    re.IGNORECASE,
)
_ARXIV_HOSTS = {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}
_KNOWN_SECTIONS = (
    "abstract", "introduction", "related work", "background", "preliminaries",
    "method", "methods", "methodology", "approach", "experiments",
    "experimental setup", "evaluation", "results", "discussion", "limitations",
    "conclusion", "conclusions", "future work", "references", "acknowledgments",
    "acknowledgements", "appendix",
)
_NUM_PREFIX_RE = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,2}\.?|[IVX]{1,5}\.|[A-H]\.)\s+")
_NUMBERED_HEADING_RE = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2}){0,2}\.?|[IVX]{1,5}\.|[A-H]\.)\s+[A-Z][A-Za-z]{2,}[A-Za-z0-9 :&'()/\-–—]{0,68}[A-Za-z)]$"
)
# IEEE small-caps headings extract as "V. R ESULTS AND DISCUSSION".
_SMALLCAPS_SPLIT_RE = re.compile(r"\b([A-Z]) (?=[A-Z]{2,}\b)")
_TITLE_CONNECTORS = {
    "with", "and", "of", "for", "the", "in", "on", "via", "a", "an", "to", "from",
    "using", "by", "towards", "through", "into", "at", "as",
}
_SMALL_WORDS = {"and", "of", "the", "for", "on", "in", "a", "an", "to", "with", "vs", "vs.", "from", "&"}


# ── Source normalisation ──────────────────────────────────────────────


def normalize_pdf_source(value: str) -> str:
    """Map arXiv ids / abs / html URLs to the canonical PDF URL.

    Anything else is returned unchanged (stripped).
    """
    src = value.strip()
    m = _ARXIV_ID_RE.match(src)
    if m:
        return f"https://arxiv.org/pdf/{m.group(1)}"
    candidate = src
    if re.match(r"^(?:www\.|export\.)?arxiv\.org/", candidate, re.IGNORECASE):
        candidate = "https://" + candidate
    parsed = urlparse(candidate)
    if parsed.scheme in {"http", "https"} and parsed.netloc.lower() in _ARXIV_HOSTS:
        pm = re.match(r"^/(?:abs|pdf|html)/(.+?)(?:\.pdf)?/?$", parsed.path)
        if pm:
            return f"https://arxiv.org/pdf/{pm.group(1)}"
    return src


def arxiv_id_of(value: str) -> str | None:
    """The arXiv id (with any version) behind an id or arxiv.org link, else None."""
    url = normalize_pdf_source(value)
    m = re.match(r"^https://arxiv\.org/pdf/(.+)$", url)
    return m.group(1) if m else None


def pmcid_of(value: str) -> str | None:
    """``PMC1234567`` from a bare id or a Europe PMC / PubMed Central link."""
    src = value.strip()
    if re.fullmatch(r"PMC\d{4,10}", src, re.IGNORECASE):
        return src.upper()
    if re.search(r"(?:europepmc\.org|ncbi\.nlm\.nih\.gov|pmc\.ncbi)", src, re.IGNORECASE):
        m = _PMCID_RE.search(src)
        if m:
            return m.group(1).upper()
    return None


def _is_url(value: str) -> bool:
    return urlparse(value).scheme in {"http", "https"}


# ── Download + cache ──────────────────────────────────────────────────


def _cache_dir(workspace: Workspace) -> Path:
    return workspace.root / ".codeagents" / "pdf_cache"


def _download_pdf(url: str, *, timeout: int, dest: str | None = None) -> str:
    """Stream ``url`` into ``dest`` (or a temp file) and return the path.

    Enforces :data:`MAX_DOWNLOAD_BYTES` (Content-Length and streamed size)
    and an overall deadline of ``3 * timeout`` seconds (max 300).
    """
    import httpx

    deadline = time.monotonic() + min(max(timeout, 10) * 3, 300)
    if dest is None:
        fd, tmp_path = tempfile.mkstemp(suffix=".pdf", prefix="ca_pdf_")
    else:  # unique .part file: parallel tool calls may fetch the same URL
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(suffix=".part", dir=str(Path(dest).parent))
    try:
        with os.fdopen(fd, "wb") as fh, httpx.Client(
            # SSRF guard on every redirect hop and on the connected peer.
            follow_redirects=True, timeout=timeout, event_hooks=netguard.httpx_event_hooks()
        ) as client:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                declared = response.headers.get("Content-Length")
                if declared and declared.isdigit() and int(declared) > MAX_DOWNLOAD_BYTES:
                    raise ValueError(
                        f"PDF too large ({int(declared) // (1024 * 1024)} MB > "
                        f"{MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB cap)"
                    )
                written = 0
                for chunk in response.iter_bytes():
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > MAX_DOWNLOAD_BYTES:
                        raise ValueError(
                            f"PDF exceeds the {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB download cap"
                        )
                    if time.monotonic() > deadline:
                        raise TimeoutError("PDF download exceeded its time budget")
                    fh.write(chunk)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    if dest is None:
        return tmp_path
    os.replace(tmp_path, dest)
    return dest


def _prune_cache(cache: Path) -> None:
    try:
        pdfs = sorted(cache.glob("*.pdf"), key=lambda p: p.stat().st_mtime)
    except OSError:
        return
    now = time.time()
    for idx, pdf in enumerate(pdfs):
        try:
            stale = now - pdf.stat().st_mtime > CACHE_TTL_SECONDS
        except OSError:
            continue
        if stale or idx < len(pdfs) - CACHE_MAX_FILES:
            for p in (pdf, *_sidecars(pdf)):
                try:
                    p.unlink()
                except OSError:
                    pass


def _sidecars(pdf: Path) -> tuple[Path, ...]:
    """Per-page text caches next to a cached PDF (one per engine)."""
    return (pdf.with_suffix(".pages.json"), pdf.with_suffix(".md.json"))


def _cached_download(workspace: Workspace, url: str, *, timeout: int) -> tuple[str, bool]:
    """Return ``(local_path, is_temp)`` for ``url``, using the PDF cache."""
    cache = _cache_dir(workspace)
    target = cache / (hashlib.sha1(url.encode("utf-8")).hexdigest()[:20] + ".pdf")
    try:
        if target.exists() and time.time() - target.stat().st_mtime < CACHE_TTL_SECONDS:
            return str(target), False
        cache.mkdir(parents=True, exist_ok=True)
    except OSError:
        return _download_pdf(url, timeout=timeout), True
    _prune_cache(cache)
    for sidecar in _sidecars(target):
        sidecar.unlink(missing_ok=True)
    return _download_pdf(url, timeout=timeout, dest=str(target)), False


# ── Extraction ────────────────────────────────────────────────────────


_LIGATURES = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"}


def _tidy(text: str) -> str:
    text = text.replace("\r", "\n").replace("\u00ad", "")  # soft hyphen
    for ligature, plain in _LIGATURES.items():
        text = text.replace(ligature, plain)
    # Join words split across lines but keep the hyphen: "high-\ndimensional"
    # is a real compound as often as "manip-\nulation" is a soft break.
    text = re.sub(r"(\w)-\n(\w)", r"\1-\2", text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class _PageSource:
    """Lazy per-page text extraction with an optional JSON page cache."""

    unit = "Page"
    markdown = False
    authors: list[str] = []

    def __init__(self, path: str, *, cache_file: Path | None) -> None:
        from pypdf import PdfReader

        self.reader = PdfReader(path)
        self.n_pages = len(self.reader.pages)
        self.cache_file = cache_file
        self._pages: dict[int, str] = {}
        self._dirty = False
        if cache_file is not None and cache_file.exists():
            try:
                raw = json.loads(cache_file.read_text(encoding="utf-8"))
                self._pages = {int(k): str(v) for k, v in raw.get("pages", {}).items()}
            except (OSError, ValueError):
                self._pages = {}

    def page(self, number: int) -> str:
        """1-based page text (tidied)."""
        if number not in self._pages:
            try:
                raw = self.reader.pages[number - 1].extract_text() or ""
                self._pages[number] = _tidy(raw)
            except Exception as exc:  # bad font, encrypted page, etc.
                self._pages[number] = f"[error extracting page {number}: {exc}]"
            self._dirty = True
        return self._pages[number]

    def plain(self, number: int) -> str:
        """Text used for ``find`` and the outline (same as :meth:`page` here)."""
        return self.page(number)

    def info(self) -> dict[str, str]:
        try:
            meta = self.reader.metadata or {}
            return {k.lstrip("/"): str(v) for k, v in meta.items() if v is not None}
        except Exception:
            return {}

    def flush(self) -> None:
        if not self._dirty or self.cache_file is None:
            return
        try:
            self.cache_file.write_text(
                json.dumps({"n_pages": self.n_pages, "pages": self._pages}, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass


_PICTURE_TEXT_RE = re.compile(
    r"<!--\s*Start of picture text\s*-->.*?<!--\s*End of picture text\s*-->", re.S | re.I
)


def _tidy_markdown(text: str) -> str:
    """pymupdf4llm Markdown minus figure-text dumps and HTML bits."""
    text = _PICTURE_TEXT_RE.sub("", text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<sup>(.*?)</sup>", r"^\1", text, flags=re.S)
    text = re.sub(r"<sub>(.*?)</sub>", r"_\1", text, flags=re.S)
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"\*\*\s*\*\*", "", text)  # empty bold runs between words
    return _tidy(text)


class _MarkdownPageSource:
    """pymupdf4llm Markdown per page (headings, tables), cached like pypdf text.

    ``find`` and the outline scan :meth:`plain` (PyMuPDF's raw text, ~5 ms
    a page); only the pages actually returned are converted to Markdown
    (~0.2 s a page with the layout model).
    """

    unit = "Page"
    markdown = False  # headings are found in plain text, then located in Markdown
    authors: list[str] = []

    def __init__(self, path: str, *, cache_file: Path | None) -> None:
        import pymupdf
        import pymupdf4llm  # noqa: F401 - fail early when not installed

        self.doc = pymupdf.open(path)
        self.n_pages = self.doc.page_count
        self.cache_file = cache_file
        self._pages: dict[int, str] = {}
        self._plain: dict[int, str] = {}
        self._dirty = False
        if cache_file is not None and cache_file.exists():
            try:
                raw = json.loads(cache_file.read_text(encoding="utf-8"))
                self._pages = {int(k): str(v) for k, v in raw.get("pages", {}).items()}
            except (OSError, ValueError):
                self._pages = {}

    def plain(self, number: int) -> str:
        if number not in self._plain:
            try:
                self._plain[number] = _tidy(self.doc[number - 1].get_text() or "")
            except Exception as exc:
                self._plain[number] = f"[error extracting page {number}: {exc}]"
        return self._plain[number]

    def page(self, number: int) -> str:
        """1-based page as Markdown; plain text when conversion fails."""
        if number not in self._pages:
            import pymupdf4llm

            try:
                chunks = pymupdf4llm.to_markdown(
                    self.doc,
                    pages=[number - 1],
                    page_chunks=True,
                    use_ocr=False,
                    header=False,
                    footer=False,
                    show_progress=False,
                )
                text = _tidy_markdown(str(chunks[0].get("text") or "")) if chunks else ""
            except Exception:
                text = ""
            self._pages[number] = text or self.plain(number)
            self._dirty = True
        return self._pages[number]

    def info(self) -> dict[str, str]:
        try:
            meta = self.doc.metadata or {}
            return {"Title": str(meta.get("title") or "")}
        except Exception:
            return {}

    def flush(self) -> None:
        if self._dirty and self.cache_file is not None:
            try:
                self.cache_file.write_text(
                    json.dumps(
                        {"engine": "pymupdf4llm", "n_pages": self.n_pages, "pages": self._pages},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            except OSError:
                pass
        try:
            self.doc.close()
        except Exception:
            pass


def _open_pdf(local_path: str, *, cache_pdf: Path | None) -> Any:
    """Markdown page source when pymupdf4llm works, else pypdf."""
    if PDF_ENGINE != "pypdf":
        try:
            return _MarkdownPageSource(
                local_path, cache_file=cache_pdf.with_suffix(".md.json") if cache_pdf else None
            )
        except Exception:  # not installed, or PyMuPDF cannot open this file
            pass
    return _PageSource(
        local_path, cache_file=cache_pdf.with_suffix(".pages.json") if cache_pdf else None
    )


class _PartsDoc:
    """A paper from HTML / XML: Markdown split into section-aligned parts."""

    unit = "Part"
    markdown = True

    def __init__(
        self, title: str, authors: list[str], parts: list[str], fmt: str, doi: str | None = None
    ) -> None:
        self.title = title
        self.authors = authors
        self.parts = parts or [""]
        self.n_pages = len(self.parts)
        self.format = fmt
        self.doi = doi

    def page(self, number: int) -> str:
        return self.parts[number - 1]

    plain = page

    def info(self) -> dict[str, str]:
        return {"Title": self.title}

    def flush(self) -> None:
        pass

    def to_json(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "authors": self.authors,
            "parts": self.parts,
            "format": self.format,
            "doi": self.doi,
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> "_PartsDoc":
        return cls(
            str(raw.get("title") or ""),
            [str(a) for a in raw.get("authors") or []],
            [str(p) for p in raw.get("parts") or []],
            str(raw.get("format") or "html"),
            raw.get("doi") or None,
        )


def split_parts(markdown: str, *, size: int = PART_CHARS) -> list[str]:
    """Pack Markdown into parts of about ``size`` chars, starting at headings."""
    blocks: list[str] = []
    current: list[str] = []
    for line in markdown.split("\n"):
        if re.match(r"^#{1,4}\s", line) and current:
            blocks.append("\n".join(current).strip())
            current = []
        current.append(line)
    if current:
        blocks.append("\n".join(current).strip())
    # Oversized sections are cut at paragraph boundaries.
    pieces: list[str] = []
    for block in filter(None, blocks):
        while len(block) > size * 1.5:
            cut = block.rfind("\n\n", 0, size)
            cut = cut if cut > size // 3 else size
            pieces.append(block[:cut].strip())
            block = block[cut:].strip()
        pieces.append(block)
    parts: list[str] = []
    for piece in pieces:
        fits = parts and len(parts[-1]) + len(piece) + 2 <= size
        tiny = parts and len(parts[-1]) < 300  # e.g. a lone footnote before the title
        if fits and (tiny or not re.match(r"^#{1,2}\s", piece)):
            parts[-1] = f"{parts[-1]}\n\n{piece}"
        else:
            parts.append(piece)
    return parts or [""]


# ── arXiv HTML and Europe PMC full text ───────────────────────────────


def _fetch_text(url: str, *, timeout: int) -> str | None:
    """GET ``url`` as text; tests replace this.

    None means the document does not exist (404 / 410), which callers
    remember. Rate limits, server errors and other statuses raise, so a
    transient failure is retried next time instead of cached as missing.
    """
    import httpx

    # Fixed public hosts (arxiv.org, Europe PMC), still SSRF-guarded on every
    # redirect hop like the PDF downloads.
    with httpx.Client(
        follow_redirects=True, timeout=timeout, event_hooks=netguard.httpx_event_hooks()
    ) as client:
        response = client.get(url, headers={"User-Agent": "CodeAgents/0.1 (+local-agent)"})
        if response.status_code in {404, 410}:
            return None
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code} from {url}")
        if len(response.content) > MAX_HTML_BYTES:
            raise ValueError("document too large")
        return response.text


def _strip_html(fragment: str) -> str:
    return " ".join(_html.unescape(re.sub(r"<[^>]+>", " ", fragment or "")).split())


def _html_to_markdown(page: str) -> str:
    try:
        import trafilatura

        md = trafilatura.extract(
            page,
            output_format="markdown",
            include_formatting=True,
            include_tables=True,
            include_links=False,
            include_images=False,
            favor_recall=True,
        )
        if md and md.strip():
            return md
    except Exception:  # not installed or failed: crude fallback below
        pass
    body = re.sub(r"(?is)<(script|style|nav|header|footer)\b.*?</\1>", " ", page)
    body = re.sub(
        r"(?is)<h([1-6])\b[^>]*>(.*?)</h\1>",
        lambda m: "\n\n" + "#" * int(m.group(1)) + " " + _strip_html(m.group(2)) + "\n\n",
        body,
    )
    body = re.sub(r"(?i)<(?:/p|br\s*/?|/div|/li|/tr)>", "\n", body)
    text = _html.unescape(re.sub(r"<[^>]+>", " ", body))
    return "\n".join(" ".join(line.split()) for line in text.split("\n"))


def _arxiv_html_doc(html_page: str) -> _PartsDoc | None:
    if "ltx_document" not in html_page and "ltx_page_main" not in html_page:
        return None  # arXiv answered, but not with a converted paper
    from codeagents.tools.citations import parse_author_names

    title_m = re.search(r'(?is)<h1[^>]*class="[^"]*ltx_title_document[^"]*"[^>]*>(.*?)</h1>', html_page)
    title = _strip_html(title_m.group(1)) if title_m else ""
    if not title:
        t = re.search(r"(?is)<title>(.*?)</title>", html_page)
        title = _strip_html(t.group(1)) if t else ""
    names: list[str] = []
    for raw in _personnames(html_page):
        names.extend(parse_author_names(raw)[0])
    markdown = _html_to_markdown(html_page)
    if len(markdown) < 1500:
        return None  # conversion failed; the PDF is the better source
    return _PartsDoc(title, list(dict.fromkeys(names)), split_parts(markdown), "html")


class _PersonNames(HTMLParser):
    """Text of each ``ltx_personname`` span (LaTeXML author block).

    Nested spans are tracked by depth, so a footnote span inside the first
    name does not end the list; note and author-note contents are skipped,
    and the text after a ``<br>`` (an affiliation line) is dropped.
    """

    _SKIP = ("ltx_note", "ltx_author_notes")

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.names: list[str] = []
        self._depth = 0  # open elements inside the current personname
        self._skip_at: int | None = None  # depth where a skipped element opened
        self._broken = False
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        classes = (dict(attrs).get("class") or "").split()
        if self._depth == 0:
            if tag == "span" and "ltx_personname" in classes:
                self._depth, self._skip_at, self._broken, self._parts = 1, None, False, []
            return
        if tag == "br":
            self._broken = True
            return
        if tag in {"img", "hr", "wbr", "input", "meta", "link"}:
            return  # void elements never close
        self._depth += 1
        if self._skip_at is None and any(c.startswith(self._SKIP) for c in classes):
            self._skip_at = self._depth

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._depth and tag == "br":
            self._broken = True

    def handle_endtag(self, tag: str) -> None:
        if self._depth == 0 or tag == "br":
            return
        if self._skip_at is not None and self._depth == self._skip_at:
            self._skip_at = None
        self._depth -= 1
        if self._depth == 0:
            self.names.append(" ".join("".join(self._parts).split()))

    def handle_data(self, data: str) -> None:
        if self._depth and self._skip_at is None and not self._broken:
            self._parts.append(data)


def _personnames(html_page: str) -> list[str]:
    parser = _PersonNames()
    try:
        parser.feed(html_page)
        parser.close()
    except Exception:  # malformed markup: keep what was read
        pass
    return [name for name in parser.names if name]


def _jats_doc(xml_text: str) -> _PartsDoc | None:
    """Europe PMC JATS full text → Markdown parts."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None

    def text_of(node: Any) -> str:
        return " ".join("".join(node.itertext()).split()) if node is not None else ""

    title = text_of(root.find(".//article-meta/title-group/article-title"))
    authors = []
    for contrib in root.findall(".//article-meta/contrib-group/contrib"):
        if contrib.get("contrib-type", "author") != "author":
            continue
        given = text_of(contrib.find("name/given-names"))
        surname = text_of(contrib.find("name/surname"))
        if surname:
            authors.append(f"{given} {surname}".strip())
    lines = [f"# {title}"] if title else []
    abstract = root.find(".//article-meta/abstract")
    if abstract is not None:
        lines += ["", "## Abstract", "", text_of(abstract)]

    def walk(sec: Any, level: int) -> None:
        heading = text_of(sec.find("title"))
        if heading:
            lines.extend(["", "#" * min(level, 4) + " " + heading])
        for child in sec:
            if child.tag == "p":
                lines.extend(["", text_of(child)])
            elif child.tag == "sec":
                walk(child, level + 1)
            elif child.tag in {"table-wrap", "fig"}:
                caption = text_of(child.find("caption"))
                if caption:
                    lines.extend(["", f"[{child.tag}] {caption}"])

    body = root.find(".//body")
    for sec in body if body is not None else []:
        if sec.tag == "sec":
            walk(sec, 2)
        elif sec.tag == "p":
            lines.extend(["", text_of(sec)])
    markdown = "\n".join(lines).strip()
    if len(markdown) < 500:
        return None
    doi = next(
        (text_of(a) for a in root.findall(".//article-meta/article-id") if a.get("pub-id-type") == "doi"),
        None,
    )
    return _PartsDoc(title, authors, split_parts(markdown), "jats", doi=doi or None)


def _cached_parts_doc(
    workspace: Workspace, url: str, build: Any, *, timeout: int
) -> _PartsDoc | None:
    """Fetch ``url`` and parse it with ``build`` once; remember misses for a day."""
    cache = _cache_dir(workspace) / (hashlib.sha1(url.encode("utf-8")).hexdigest()[:20] + ".doc.json")
    try:
        raw = json.loads(cache.read_text(encoding="utf-8"))
        age = time.time() - float(raw.get("ts", 0))
        if raw.get("missing") and age < 86_400:
            return None
        if raw.get("parts") and age < CACHE_TTL_SECONDS:
            return _PartsDoc.from_json(raw)
    except (OSError, ValueError):
        pass
    try:
        text = _fetch_text(url, timeout=timeout)
    except Exception:
        return None  # network trouble: let the caller fall back, retry next time
    doc = build(text) if text else None
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        _prune_docs(cache.parent)
        payload = {**doc.to_json(), "ts": time.time()} if doc else {"missing": True, "ts": time.time()}
        cache.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return doc


def _prune_docs(cache: Path) -> None:
    """Drop stale or surplus parsed HTML/XML papers (``*.doc.json``)."""
    try:
        docs = sorted(cache.glob("*.doc.json"), key=lambda p: p.stat().st_mtime)
    except OSError:
        return
    now = time.time()
    for idx, path in enumerate(docs):
        try:
            if idx < len(docs) - 4 * CACHE_MAX_FILES or now - path.stat().st_mtime > CACHE_TTL_SECONDS:
                path.unlink()
        except OSError:
            pass


def _guess_title(info: dict[str, str], first_page: str) -> str | None:
    meta_title = " ".join(str(info.get("Title", "")).split())
    if 8 <= len(meta_title) <= 250 and not re.match(
        r"(?i)^(untitled|microsoft word|title|paper|main|arxiv)\b", meta_title
    ):
        return meta_title
    lines = [ln.strip() for ln in first_page.split("\n")[:10]]
    for i, line in enumerate(lines):
        if 10 <= len(line) <= 200 and not re.match(r"(?i)^(arxiv:|preprint|published|accepted)", line):
            if sum(c.isalpha() for c in line) >= len(line) * 0.6:
                title = line
                # Titles wrapped after a connector ("... Manipulation with").
                for nxt in lines[i + 1 : i + 3]:
                    last_word = title.rsplit(" ", 1)[-1].lower()
                    if last_word not in _TITLE_CONNECTORS and not title.endswith(":"):
                        break
                    if not nxt or re.search(r"[\d,@∗*]", nxt) or nxt.lower().startswith("abstract"):
                        break
                    title = f"{title} {nxt}"
                return title
    return None


def _is_heading_for(line: str, needle: str) -> bool:
    """True when ``line`` looks like a section heading starting with ``needle``.

    Two-column papers produce short body lines, so length alone is not
    enough: accept bare headings ("Results", "RESULTS", "4 Results"),
    inline ones ("Abstract—We ..."), numbered ones ("4.2 Results on X")
    and short Title Case ones ("Conclusions and Future Work").
    """
    raw = _SMALLCAPS_SPLIT_RE.sub(r"\1", line.strip())
    m = _NUM_PREFIX_RE.match(raw)
    body = raw[m.end():] if m else raw
    if not body.lower().startswith(needle) or not body[:1].isupper():
        return False
    rest = body[len(needle):]
    if rest[:1] == "s" and not rest[1:2].isalnum():
        rest = rest[1:]  # plural: Conclusion → Conclusions
    if rest[:1].isalnum():
        return False  # "Result" must not match "Resultant"
    tail = rest.strip()
    if not tail or tail[0] in ".:—–-":
        return True
    if len(raw) > 80:
        return False
    words = tail.split()
    if m:
        return len(words) <= 10
    if body.isupper():
        return True
    return len(words) <= 6 and all(w[:1].isupper() or w.lower() in _SMALL_WORDS for w in words)


def _md_heading(line: str) -> str | None:
    """Text of a Markdown heading line (``## **3 Results**`` → ``3 Results``)."""
    m = re.match(r"^\s{0,3}#{1,6}\s+(.*)$", line)
    if not m:
        return None
    return re.sub(r"[*_`]+", "", m.group(1)).strip() or None


def _outline(pages: list[tuple[int, str]], *, markdown: bool = False) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    label = "part " if markdown else "p."
    for number, text in pages:
        for line in text.split("\n"):
            if markdown:
                heading = _md_heading(line)
                if heading is None or len(heading) > 80:
                    continue
                line = heading
            else:
                line = _SMALLCAPS_SPLIT_RE.sub(r"\1", line.strip())
                if not line or len(line) > 80:
                    continue
            low = line.lower().rstrip(".:")
            plain = _NUM_PREFIX_RE.sub("", low)
            if markdown or plain in _KNOWN_SECTIONS or _NUMBERED_HEADING_RE.match(line):
                key = low
                if key in seen:
                    continue
                seen.add(key)
                out.append(f"{line} ({label}{number})")
                if len(out) >= 30:
                    return out
    return out


def _assemble(
    pages: Iterable[tuple[int, str]], max_chars: int, *, unit: str = "Page"
) -> dict[str, Any]:
    """Join ``(page, text)`` blocks with page markers up to ``max_chars``.

    Iterates lazily so pages past the budget are never extracted.
    """
    noun = unit.lower()
    parts: list[str] = []
    size = 0
    first: int | None = None
    last_read: int | None = None
    has_text = False
    next_hint = ""
    for number, text in pages:
        block = f"--- {unit} {number} ---\n{text}\n"
        room = max_chars - size
        if len(block) > room:
            if room >= 200:  # worth returning a partial page
                parts.append(block[:room])
                first = number if first is None else first
                last_read = number
                has_text = has_text or bool(text.strip())
                next_hint = (
                    f"{noun} {number} was cut at max_chars; continue with page_start={number + 1} "
                    f"or re-read {noun} {number} with a larger max_chars"
                )
            else:
                next_hint = f"continue with page_start={number}"
            break
        parts.append(block)
        size += len(block)
        first = number if first is None else first
        last_read = number
        has_text = has_text or bool(text.strip())
    return {
        "text": "".join(parts).rstrip(),
        "first": first,
        "last": last_read,
        "has_text": has_text,
        "next": next_hint,
    }


def _needles(needle: str) -> list[str]:
    low = " ".join(needle.lower().split())
    if not low:
        return []
    # "Conclusions" should still find a "Conclusion" heading.
    return [low, low[:-1]] if low.endswith("s") and len(low) > 4 else [low]


def _find_position(
    pages: list[tuple[int, str]], needle: str, *, markdown: bool = False
) -> tuple[int, int] | None:
    """Return ``(page_number, line_start_offset)`` of the best match.

    Prefers a heading-like line (a ``#`` heading for Markdown sources);
    falls back to the first plain occurrence.
    """
    needles = _needles(needle)
    if not needles:
        return None
    for number, text in pages:
        offset = 0
        for line in text.split("\n"):
            candidate = _md_heading(line) if markdown else line
            if candidate and any(_is_heading_for(candidate, n) for n in needles):
                return number, offset
            offset += len(line) + 1
    # "VI. EXPERIMENTAL RESULTS" / "## 4 Main Results": a heading that
    # contains the word beats its first mention in the abstract.
    for number, text in pages:
        offset = 0
        for line in text.split("\n"):
            candidate = _md_heading(line) if markdown else line
            if candidate and _heading_mentions(candidate, needles, markdown=markdown):
                return number, offset
            offset += len(line) + 1
    for n in needles:
        for number, text in pages:
            idx = text.lower().find(n)
            if idx >= 0:
                return number, text.rfind("\n", 0, idx) + 1
    return None


def _heading_mentions(line: str, needles: list[str], *, markdown: bool) -> bool:
    """A heading-like line (numbered, ALL CAPS or ``#``) containing a needle."""
    line = _SMALLCAPS_SPLIT_RE.sub(r"\1", line.strip())
    if not line or len(line) > 80:
        return False
    low = line.lower()
    if line.isupper() and len(line.split()) <= 8:
        # pypdf may glue small caps: "EXPERIMENTALRESULTS".
        return any(n in low for n in needles)
    if markdown or _NUMBERED_HEADING_RE.match(line):
        return any(re.search(rf"\b{re.escape(n)}", low) for n in needles)
    return False


def _markdown_offset(text: str, needle: str) -> int:
    """Where ``needle``'s heading (else first mention) starts in a Markdown page."""
    needles = _needles(needle)
    for strict in (True, False):
        offset = 0
        for line in text.split("\n"):
            heading = _md_heading(line)
            candidate = heading or re.sub(r"[*_`]+", "", line).strip()
            if candidate and (
                any(_is_heading_for(candidate, n) for n in needles)
                if strict
                else _heading_mentions(candidate, needles, markdown=heading is not None)
            ):
                return offset
            offset += len(line) + 1
    for n in needles:
        idx = text.lower().find(n)
        if idx >= 0:
            return text.rfind("\n", 0, idx) + 1
    return 0


# ── Tool handler ──────────────────────────────────────────────────────


def read_pdf(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    src_raw = args.get("url") or args.get("path")
    if not src_raw or not isinstance(src_raw, str):
        return {"error": "missing argument: pass url=<https://… | arXiv id> or path=<local pdf>"}
    src = src_raw.strip()

    try:
        page_start = max(int(args.get("page_start", 1) or 1), 1)
        page_end_raw = args.get("page_end")
        page_end = int(page_end_raw) if page_end_raw not in (None, "", 0) else None
        max_chars = max(int(args.get("max_chars", DEFAULT_MAX_CHARS) or DEFAULT_MAX_CHARS), 500)
        timeout = min(max(int(args.get("timeout", 45) or 45), 5), 120)
    except (TypeError, ValueError):
        return {"error": "page_start, page_end, max_chars and timeout must be integers"}
    find = str(args.get("find") or args.get("section") or "").strip()

    tmp_to_cleanup: str | None = None
    try:
        doc: Any = None
        arxiv_id = arxiv_id_of(src)
        pmcid = pmcid_of(src)
        if arxiv_id:
            # LaTeXML HTML has real sections, tables and the author list.
            display_source = f"https://arxiv.org/html/{arxiv_id}"
            doc = _cached_parts_doc(workspace, display_source, _arxiv_html_doc, timeout=timeout)
        elif pmcid:
            doc = _cached_parts_doc(
                workspace, EUROPEPMC_FULLTEXT_URL.format(pmcid=pmcid), _jats_doc, timeout=timeout
            )
            if doc is None:
                return {
                    "error": f"no open-access full text for {pmcid} in Europe PMC; read its "
                    "pdf_url or DOI page instead",
                    "source": src,
                }
            display_source = f"https://europepmc.org/article/PMC/{pmcid}"
        if doc is None:
            url = normalize_pdf_source(src)
            cache_pdf: Path | None = None
            if _is_url(url):
                local_path, is_temp = _cached_download(workspace, url, timeout=timeout)
                if is_temp:
                    tmp_to_cleanup = local_path
                else:
                    cache_pdf = Path(local_path)
                display_source = url
            else:
                resolved = workspace.resolve_for_read(src)
                if not resolved.exists():
                    return {"error": f"file not found (and not a URL/arXiv id): {src}"}
                if not resolved.is_file():
                    return {"error": f"not a file: {workspace.display_path(resolved)}"}
                local_path = str(resolved)
                display_source = workspace.display_path(resolved)

            # Cheap signature check so we fail loudly for an HTML error page or
            # plain text accidentally fed to read_pdf.
            with open(local_path, "rb") as fh:
                head = fh.read(1024)
            if _PDF_SIGNATURE not in head:
                if cache_pdf is not None:  # don't keep a bogus download around
                    Path(local_path).unlink(missing_ok=True)
                return {
                    "error": "not a PDF (bad signature)",
                    "source": display_source,
                    "head": head[:80].decode("utf-8", errors="replace"),
                }
            doc = _open_pdf(local_path, cache_pdf=cache_pdf)
        try:
            result = _read(doc, display_source, page_start, page_end, max_chars, find)
        finally:
            doc.flush()
    except Exception as exc:
        return {"error": f"read_pdf failed: {exc}", "source": src}
    finally:
        if tmp_to_cleanup:
            try:
                os.unlink(tmp_to_cleanup)
            except OSError:
                pass
    if not result.get("error") and str(result.get("text") or "").strip():
        result = _record_provenance(workspace, result, doc, arxiv_id=arxiv_id, find=find)
    return result


def _record_provenance(
    workspace: Workspace, result: dict[str, Any], doc: Any, *, arxiv_id: str | None, find: str
) -> dict[str, Any]:
    """Log the read in the chat's evidence ledger; add its ``cite_as`` key."""
    from codeagents.tools.evidence import record_opened_source

    where = f"{doc.unit.lower()} {result.get('pages_read', '')}".strip()
    if find:
        where = f"{find}, {where}"
    key = record_opened_source(
        workspace,
        url=str(result["source"]),
        via="read_pdf",
        title=result.get("title"),
        authors=result.get("authors"),
        text=str(result["text"]),
        where=where,
        arxiv_id=re.sub(r"v\d+$", "", arxiv_id) if arxiv_id else None,
        doi=getattr(doc, "doi", None),
        kind="paper" if arxiv_id or getattr(doc, "format", "") == "jats" else "pdf",
    )
    return {**result, "cite_as": key} if key else result


def _read(
    doc: Any,
    source: str,
    page_start: int,
    page_end: int | None,
    max_chars: int,
    find: str,
) -> dict[str, Any]:
    n_pages = doc.n_pages
    result: dict[str, Any] = {"source": source, "n_pages": n_pages}
    if getattr(doc, "format", None):
        result["format"] = doc.format  # html / jats: "pages" are section-aligned parts
    if n_pages == 0:
        return {**result, "pages_read": "", "text": "", "hint": "PDF has no pages."}
    title = _guess_title(doc.info(), doc.plain(1))
    if title:
        result["title"] = title
    if doc.authors:
        result["authors"] = doc.authors[:30]
    # The author/affiliation block sits right under the title on page 1; a
    # `find` jump or a later page range skips it, and models then invent
    # the authors when they write the review.
    elif find or page_start > 1:
        head = " ".join(doc.plain(1).split())[:600]
        if head:
            result["header"] = head

    last = min(page_end or n_pages, n_pages, page_start + MAX_PAGES - 1)
    if page_start > last:
        return {**result, "error": f"page_start {page_start} is beyond the last page ({n_pages})"}

    if find:
        plain = [(n, doc.plain(n)) for n in range(page_start, last + 1)]
        hit = _find_position(plain, find, markdown=doc.markdown)
        if hit is None:
            return {
                **result,
                "error": f"'{find}' not found in pages {page_start}-{last}",
                "outline": _outline(plain, markdown=doc.markdown),
                "hint": "Retry find with a heading from outline, or read by page_start/page_end.",
            }
        hit_page, hit_offset = hit
        result["match"] = {"find": find, "page": hit_page}
        if isinstance(doc, _MarkdownPageSource):
            # Found in the plain text; locate the same spot in the Markdown page.
            hit_offset = _markdown_offset(doc.page(hit_page), find)
        window = (
            (n, doc.page(n)[hit_offset:] if n == hit_page else doc.page(n))
            for n in range(hit_page, last + 1)
        )
        out = _assemble(window, max_chars, unit=doc.unit)
    else:
        out = _assemble(
            ((n, doc.page(n)) for n in range(page_start, last + 1)), max_chars, unit=doc.unit
        )

    first, last_read = out["first"], out["last"]
    if first is None:  # budget too small for even one page
        first = last_read = page_start
    result["pages_read"] = f"{first}-{last_read}" if last_read != first else str(first)
    result["text"] = out["text"]
    result["truncated"] = bool(out["next"])
    if out["next"]:
        result["next"] = out["next"]
    if not out["has_text"] and not find:
        result["hint"] = (
            "extracted pages are empty — the PDF is likely image-only and needs OCR "
            "(not implemented)."
        )
    return result


def register_pdf_tools(registry: ToolRegistry, workspace: Workspace) -> None:
    registry.register(
        ToolSpec(
            name="read_pdf",
            kind="native",
            # A local path never goes online; the network policy only applies
            # to URLs / arXiv ids (see permissions.network_target).
            permission=Permission.NETWORK,
            description=(
                "Read a paper: an arXiv id/link (e.g. 2401.12345; its HTML version is used "
                "when available), a Europe PMC id (PMC1234567), a PDF URL or a local path. "
                "Returns {title, authors?, n_pages, pages_read, text, truncated, cite_as}; text "
                "is Markdown with '--- Page N ---' markers ('--- Part N ---' for HTML) capped "
                "by max_chars (default 8000). cite_as is the source key for note and [S#] "
                "citations. Read papers in pieces: find='Abstract'|'Method'|'Results'|"
                "'Conclusion' jumps to that section (a miss returns the outline); "
                "page_start/page_end select pages (parts). Downloads are cached, so repeated "
                "calls are cheap. No OCR for scanned PDFs.\n\n"
                'Example: read_pdf {"url": "2401.12345", "find": "Conclusion", "max_chars": 4000}\n'
                'Example: read_pdf {"path": "papers/x.pdf", "page_start": 3, "page_end": 4}'
            ),
            params=(
                ParamSpec(
                    name="url",
                    description=(
                        "arXiv id (2401.12345) or link, PMC id, or PDF URL. "
                        "Use this or path."
                    ),
                    required=False,
                ),
                ParamSpec(
                    name="path",
                    description="Local PDF path (workspace-relative or absolute).",
                    required=False,
                ),
                ParamSpec(
                    name="find",
                    description=(
                        "Jump to the first heading (else first occurrence) matching this "
                        "text, e.g. 'Abstract', 'Results', 'Conclusion'."
                    ),
                    required=False,
                ),
                ParamSpec(
                    name="page_start",
                    type="integer",
                    description="1-based first page to read (default 1).",
                    required=False,
                ),
                ParamSpec(
                    name="page_end",
                    type="integer",
                    description="Inclusive last page (default: last page).",
                    required=False,
                ),
                ParamSpec(
                    name="max_chars",
                    type="integer",
                    description="Cap on returned text (default 8000; use 3000-6000 with find).",
                    required=False,
                ),
                ParamSpec(
                    name="timeout",
                    type="integer",
                    description="HTTP timeout in seconds (default 45).",
                    required=False,
                ),
            ),
        ),
        handler=lambda args: read_pdf(workspace, args),
    )


__all__ = ["arxiv_id_of", "normalize_pdf_source", "pmcid_of", "read_pdf", "register_pdf_tools", "split_parts"]
