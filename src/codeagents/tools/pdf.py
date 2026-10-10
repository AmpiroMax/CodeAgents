"""PDF reading tool.

Exposes a single ``read_pdf`` tool that extracts text from a local PDF
(resolved against the workspace), an HTTPS URL, or an arXiv id / abs URL
(``2401.12345``, ``arxiv:2401.12345``, ``arxiv.org/abs/...`` are rewritten
to ``https://arxiv.org/pdf/<id>``).

Built for 32k-context local models:
  * Output is compact — ``{source, title?, n_pages, pages_read, text,
    truncated}`` — and ``text`` is capped by ``max_chars`` (default 12k)
    with ``--- Page N ---`` markers.
  * ``find`` jumps to the first section heading (or, failing that, the
    first occurrence) matching a string such as ``"Abstract"``,
    ``"Results"`` or ``"Conclusion"`` and returns the window from there, so
    a paper can be read in pieces. A miss returns the detected outline.
  * Downloads are capped at 50 MB, bounded by a wall-clock deadline and
    cached (PDF bytes + per-page text) under ``.codeagents/pdf_cache`` so
    reading the same paper piece by piece only downloads it once.
  * Pure-Python ``pypdf``; image-only PDFs come back empty with a hint
    (no OCR).
"""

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

from codeagents.core.permissions import Permission
from codeagents.tools import ParamSpec, ToolRegistry, ToolSpec, netguard
from codeagents.core.workspace import Workspace


_PDF_SIGNATURE = b"%PDF"
MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_CHARS = 12_000
MAX_PAGES = 300
CACHE_TTL_SECONDS = 7 * 86_400
CACHE_MAX_FILES = 40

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
            for p in (pdf, pdf.with_suffix(".pages.json")):
                try:
                    p.unlink()
                except OSError:
                    pass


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
    target.with_suffix(".pages.json").unlink(missing_ok=True)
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


def _outline(pages: list[tuple[int, str]]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for number, text in pages:
        for line in text.split("\n"):
            line = _SMALLCAPS_SPLIT_RE.sub(r"\1", line.strip())
            if not line or len(line) > 80:
                continue
            low = line.lower().rstrip(".:")
            plain = _NUM_PREFIX_RE.sub("", low)
            if plain in _KNOWN_SECTIONS or _NUMBERED_HEADING_RE.match(line):
                key = low
                if key in seen:
                    continue
                seen.add(key)
                out.append(f"{line} (p.{number})")
                if len(out) >= 30:
                    return out
    return out


def _assemble(pages: Iterable[tuple[int, str]], max_chars: int) -> dict[str, Any]:
    """Join ``(page, text)`` blocks with page markers up to ``max_chars``.

    Iterates lazily so pages past the budget are never extracted.
    """
    parts: list[str] = []
    size = 0
    first: int | None = None
    last_read: int | None = None
    has_text = False
    next_hint = ""
    for number, text in pages:
        block = f"--- Page {number} ---\n{text}\n"
        room = max_chars - size
        if len(block) > room:
            if room >= 200:  # worth returning a partial page
                parts.append(block[:room])
                first = number if first is None else first
                last_read = number
                has_text = has_text or bool(text.strip())
                next_hint = (
                    f"page {number} was cut at max_chars; continue with page_start={number + 1} "
                    f"or re-read page {number} with a larger max_chars"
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


def _find_position(pages: list[tuple[int, str]], needle: str) -> tuple[int, int] | None:
    """Return ``(page_number, line_start_offset)`` of the best match.

    Prefers a heading-like line; falls back to the first plain occurrence.
    """
    low = " ".join(needle.lower().split())
    if not low:
        return None
    # "Conclusions" should still find a "Conclusion" heading.
    needles = [low, low[:-1]] if low.endswith("s") and len(low) > 4 else [low]
    for number, text in pages:
        offset = 0
        for line in text.split("\n"):
            if any(_is_heading_for(line, n) for n in needles):
                return number, offset
            offset += len(line) + 1
    for n in needles:
        for number, text in pages:
            idx = text.lower().find(n)
            if idx >= 0:
                return number, text.rfind("\n", 0, idx) + 1
    return None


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
        cache_file: Path | None = None
        url = normalize_pdf_source(src)
        if _is_url(url):
            local_path, is_temp = _cached_download(workspace, url, timeout=timeout)
            if is_temp:
                tmp_to_cleanup = local_path
            else:
                cache_file = Path(local_path).with_suffix(".pages.json")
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
            if cache_file is not None:  # don't keep a bogus download around
                Path(local_path).unlink(missing_ok=True)
            return {
                "error": "not a PDF (bad signature)",
                "source": display_source,
                "head": head[:80].decode("utf-8", errors="replace"),
            }

        doc = _PageSource(local_path, cache_file=cache_file)
        try:
            return _read(doc, display_source, page_start, page_end, max_chars, find)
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


def _read(
    doc: _PageSource,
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
    title = _guess_title(doc.info(), doc.page(1))
    if title:
        result["title"] = title
    # The author/affiliation block sits right under the title on page 1; a
    # `find` jump or a later page range skips it, and models then invent
    # the authors when they write the review.
    if find or page_start > 1:
        head = " ".join(doc.page(1).split())[:600]
        if head:
            result["header"] = head

    last = min(page_end or n_pages, n_pages, page_start + MAX_PAGES - 1)
    if page_start > last:
        return {**result, "error": f"page_start {page_start} is beyond the last page ({n_pages})"}

    if find:
        pages = [(n, doc.page(n)) for n in range(page_start, last + 1)]
        hit = _find_position(pages, find)
        if hit is None:
            return {
                **result,
                "error": f"'{find}' not found in pages {page_start}-{last}",
                "outline": _outline(pages),
                "hint": "Retry find with a heading from outline, or read by page_start/page_end.",
            }
        hit_page, hit_offset = hit
        result["match"] = {"find": find, "page": hit_page}
        window = (
            (n, t[hit_offset:] if n == hit_page else t) for n, t in pages if n >= hit_page
        )
        out = _assemble(window, max_chars)
    else:
        out = _assemble(((n, doc.page(n)) for n in range(page_start, last + 1)), max_chars)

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
                "Read text from a PDF: an HTTPS URL, an arXiv id/abs link (e.g. 2401.12345), "
                "or a local path. Returns {title, n_pages, pages_read, text, truncated}; text "
                "has '--- Page N ---' markers and is capped by max_chars (default 12000). "
                "Read papers in pieces: find='Abstract'|'Method'|'Results'|'Conclusion' jumps "
                "to that section (a miss returns the paper outline); page_start/page_end "
                "select pages. Downloads are cached, so repeated calls are cheap. "
                "No OCR for scanned PDFs.\n\n"
                'Example: read_pdf {"url": "2401.12345", "find": "Conclusion", "max_chars": 4000}\n'
                'Example: read_pdf {"path": "papers/x.pdf", "page_start": 3, "page_end": 4}'
            ),
            params=(
                ParamSpec(
                    name="url",
                    description=(
                        "PDF URL, arXiv id (2401.12345) or arXiv abs/pdf link. "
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
                    description="Cap on returned text (default 12000; use 3000-6000 with find).",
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


__all__ = ["normalize_pdf_source", "read_pdf", "register_pdf_tools"]
