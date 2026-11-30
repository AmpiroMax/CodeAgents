"""Read and cache text from local or remote PDF documents."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

from codeagents.tools import netguard
from codeagents.core.workspace import Workspace


_PDF_SIGNATURE = b"%PDF"
MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_CHARS = 8_000
MAX_PAGES = 300
CACHE_TTL_SECONDS = 7 * 86_400
CACHE_MAX_FILES = 40
# "auto": pymupdf4llm Markdown when installed, else pypdf; "pypdf": plain text.
PDF_ENGINE = "auto"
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


def _prune_cache(cache: Path, pattern: str, limit: int) -> None:
    entries = []
    for path in cache.glob(pattern):
        try:
            entries.append((path.stat().st_mtime, path))
        except OSError:
            continue
    cutoff = time.time() - CACHE_TTL_SECONDS
    for index, (modified, path) in enumerate(sorted(entries)):
        if modified >= cutoff and index >= len(entries) - limit:
            continue
        files = (path, *_sidecars(path)) if path.suffix == ".pdf" else (path,)
        for file in files:
            try:
                file.unlink()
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
    _prune_cache(cache, "*.pdf", CACHE_MAX_FILES)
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


class _CachedPages:
    unit = "Page"
    markdown = False
    engine: str | None = None

    def __init__(self, n_pages: int, cache_file: Path | None) -> None:
        self.n_pages = n_pages
        self.cache_file = cache_file
        self._pages: dict[int, str] = {}
        self._dirty = False
        if cache_file is not None:
            try:
                raw = json.loads(cache_file.read_text(encoding="utf-8"))
                self._pages = {int(k): str(v) for k, v in raw["pages"].items()}
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass  # An incomplete or old cache can be rebuilt from the PDF.

    def extract(self, number: int) -> str:
        raise NotImplementedError

    @staticmethod
    def _extract_page(number: int, extract: Callable[[int], str]) -> str:
        try:
            return extract(number)
        except Exception as exc:
            return f"[error extracting page {number}: {exc}]"

    def page(self, number: int) -> str:
        if number not in self._pages:
            self._pages[number] = self._extract_page(number, self.extract)
            self._dirty = True
        return self._pages[number]

    def flush(self) -> None:
        if self._dirty and self.cache_file is not None:
            payload = {"n_pages": self.n_pages, "pages": self._pages}
            if self.engine:
                payload["engine"] = self.engine
            try:
                self.cache_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            except OSError:
                pass


class _PageSource(_CachedPages):
    def __init__(self, path: str, *, cache_file: Path | None) -> None:
        from pypdf import PdfReader

        self.reader = PdfReader(path)
        super().__init__(len(self.reader.pages), cache_file)

    def extract(self, number: int) -> str:
        return _tidy(self.reader.pages[number - 1].extract_text() or "")

    plain = _CachedPages.page

    def info(self) -> dict[str, str]:
        try:
            meta = self.reader.metadata or {}
            return {k.lstrip("/"): str(v) for k, v in meta.items() if v is not None}
        except Exception:
            return {}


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


class _MarkdownPageSource(_CachedPages):
    """pymupdf4llm Markdown per page (headings, tables), cached like pypdf text.

    ``find`` and the outline scan :meth:`plain` (PyMuPDF's raw text, ~5 ms
    a page); only the pages actually returned are converted to Markdown
    (~0.2 s a page with the layout model).
    """

    engine = "pymupdf4llm"

    def __init__(self, path: str, *, cache_file: Path | None) -> None:
        import pymupdf
        import pymupdf4llm  # noqa: F401 - fail early when not installed

        self.doc = pymupdf.open(path)
        self._plain: dict[int, str] = {}
        super().__init__(self.doc.page_count, cache_file)

    def plain(self, number: int) -> str:
        if number not in self._plain:
            self._plain[number] = self._extract_page(number, self._extract_plain)
        return self._plain[number]

    def _extract_plain(self, number: int) -> str:
        return _tidy(self.doc[number - 1].get_text() or "")

    def extract(self, number: int) -> str:
        import pymupdf4llm

        try:
            chunks = pymupdf4llm.to_markdown(
                self.doc, pages=[number - 1], page_chunks=True, use_ocr=False,
                header=False, footer=False, show_progress=False,
            )
            text = _tidy_markdown(str(chunks[0].get("text") or "")) if chunks else ""
        except Exception:
            text = ""
        return text or self.plain(number)

    def info(self) -> dict[str, str]:
        try:
            meta = self.doc.metadata or {}
            return {"Title": str(meta.get("title") or "")}
        except Exception:
            return {}

    def flush(self) -> None:
        super().flush()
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


_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$")
_MD_EMPHASIS_RE = re.compile(r"[*_`]+")


def _md_heading(line: str) -> str | None:
    """Text of a Markdown heading line (``## **3 Results**`` → ``3 Results``)."""
    m = _MD_HEADING_RE.match(line)
    if not m:
        return None
    return _MD_EMPHASIS_RE.sub("", m.group(1)).strip() or None


def _outline(pages: Iterable[tuple[int, str]], *, markdown: bool = False) -> list[str]:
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
        if len(block) > room and room < 200:
            next_hint = f"continue with page_start={number}"
            break
        parts.append(block[:room])
        size += len(block)
        first = number if first is None else first
        last_read = number
        has_text = has_text or bool(text.strip())
        if size > max_chars:
            next_hint = (
                f"{noun} {number} was cut at max_chars; continue with page_start={number + 1} "
                f"or re-read {noun} {number} with a larger max_chars"
            )
            break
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


def _heading_offset(
    text: str, needles: list[str], *, markdown: bool, formatted: bool, strict: bool,
) -> int | None:
    offset = 0
    for line in text.split("\n"):
        heading = _md_heading(line) if markdown or formatted else None
        if formatted:
            candidate = heading or _MD_EMPHASIS_RE.sub("", line).strip()
        else:
            candidate = heading if markdown else line
        if candidate and (
            any(_is_heading_for(candidate, n) for n in needles)
            if strict
            else _heading_mentions(candidate, needles, markdown=heading is not None)
        ):
            return offset
        offset += len(line) + 1
    return None


def _find_position(
    pages: Iterable[tuple[int, str]], needle: str, *, markdown: bool = False,
    formatted: bool = False,
) -> tuple[int, int] | None:
    """Prefer headings across the window, then fall back to the first mention."""
    needles = _needles(needle)
    if not needles:
        return None
    scanned: list[tuple[int, str]] = []
    for number, text in pages:
        scanned.append((number, text))
        offset = _heading_offset(text, needles, markdown=markdown, formatted=formatted, strict=True)
        if offset is not None:
            return number, offset
    # "VI. EXPERIMENTAL RESULTS" beats a first mention in the abstract.
    for number, text in scanned:
        offset = _heading_offset(text, needles, markdown=markdown, formatted=formatted, strict=False)
        if offset is not None:
            return number, offset
    for n in needles:
        for number, text in scanned:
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
    hit = _find_position(((1, text),), needle, formatted=True)
    return hit[1] if hit else 0


# ── Tool handler ──────────────────────────────────────────────────────


def read_pdf(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    src_raw = args.get("url") or args.get("path")
    if not src_raw or not isinstance(src_raw, str):
        return {"error": "missing argument: pass url=<https://…> or path=<local pdf>"}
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
        cache_pdf: Path | None = None
        if _is_url(src):
            local_path, is_temp = _cached_download(workspace, src, timeout=timeout)
            if is_temp:
                tmp_to_cleanup = local_path
            else:
                cache_pdf = Path(local_path)
            display_source = src
        else:
            resolved = workspace.resolve_for_read(src)
            if not resolved.exists():
                return {"error": f"file not found: {src}"}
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
    return result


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
    if n_pages == 0:
        return {**result, "pages_read": "", "text": "", "hint": "PDF has no pages."}
    title = _guess_title(doc.info(), doc.plain(1))
    if title:
        result["title"] = title
    if find or page_start > 1:
        head = " ".join(doc.plain(1).split())[:600]
        if head:
            result["header"] = head

    last = min(page_end or n_pages, n_pages, page_start + MAX_PAGES - 1)
    if page_start > last:
        return {**result, "error": f"page_start {page_start} is beyond the last page ({n_pages})"}

    start, offset = page_start, 0
    if find:
        def plain_pages():
            return ((n, doc.plain(n)) for n in range(page_start, last + 1))

        hit = _find_position(plain_pages(), find, markdown=doc.markdown)
        if hit is None:
            return {
                **result,
                "error": f"'{find}' not found in pages {page_start}-{last}",
                "outline": _outline(plain_pages(), markdown=doc.markdown),
                "hint": "Retry find with a heading from outline, or read by page_start/page_end.",
            }
        start, offset = hit
        result["match"] = {"find": find, "page": start}
        if isinstance(doc, _MarkdownPageSource):
            # Found in the plain text; locate the same spot in the Markdown page.
            offset = _markdown_offset(doc.page(start), find)
    window = (
        (n, doc.page(n)[offset:] if n == start else doc.page(n))
        for n in range(start, last + 1)
    )
    out = _assemble(window, max_chars, unit=doc.unit)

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
