"""Evidence ledger: what a research chat opened and noted, kept on disk.

Text read from a PDF disappears from a small context once old tool results
are elided; in the overnight benchmark that is how a model that had read
all eight papers still invented seven author lists. So reading and writing
are split, and everything the report needs survives on disk:

* ``read_pdf`` and ``web_fetch`` record each source they open (provenance)
  under a stable key ``S1``, ``S2``, … (returned as ``cite_as``), plus the
  text the model was shown;
* ``note`` appends verbatim quotes per source to ``evidence.jsonl``, with
  the section or page and the numbers in the quote; a quote that is not in
  the text the model read is flagged;
* the report is written from ``read_notes`` and cites ``[S#]`` keys;
  ``save_report`` / ``bibliography`` render the References from arXiv /
  Crossref / OpenAlex metadata, never from the model's memory;
* ``verify_citations`` checks the saved report against the ledger and the
  APIs (:func:`codeagents.tools.citations.verify_report`).

Layout: ``<workspace>/.codeagents/notes/<chat_id>/`` holding ``sources.json``,
``evidence.jsonl`` and ``texts/S#.md``.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from codeagents.core.permissions import Permission
from codeagents.core.workspace import Workspace
from codeagents.tools import ParamSpec, ToolRegistry, ToolSpec
from codeagents.tools.citations import (
    cited_keys,
    extract_numbers,
    LOOKUP_SKIPPED,
    format_reference,
    identity,
    is_metadata,
    lookup_error,
    normalize_doi,
    skipped_lookups_note,
    source_identities,
    verify_report,
)

MAX_QUOTE_CHARS = 1200
MAX_SEEN_CHARS = 400_000
READ_NOTES_MAX_CHARS = 9000
_KEY_RE = re.compile(r"^\[?\s*(S\d+)\s*\]?$")
_LOCK = threading.RLock()


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _chat_dir_name(chat_id: str | None) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", chat_id or "").strip("._")
    return safe or "_default"


def _norm_quote(text: str) -> str:
    """Comparable form of a quote: case, dashes, hyphenation, markup, spacing."""
    text = (text or "").lower().replace("­", "")
    for lig, plain in {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}.items():
        text = text.replace(lig, plain)
    text = re.sub(r"[‐‑‒–—−-]", "-", text)
    text = re.sub(r"[“”«»„]", '"', text).replace("’", "'").replace("‘", "'")
    text = re.sub(r"<[^>]+>|[*`]|\\\(|\\\)", "", text)
    text = re.sub(r"-\s*", "", text)  # "manip- ulation" == "manipulation"
    return " ".join(text.split())


def _fuzzy_contains(quote: str, text: str, *, threshold: float = 90.0) -> bool | None:
    """Near-verbatim match (OCR noise, a changed word) without scanning all of ``text``.

    Anchors on the quote's longest words and fuzzy-compares only the windows
    around their occurrences, so a 400k-char source stays fast.
    """
    try:
        from rapidfuzz import fuzz
    except ImportError:  # pragma: no cover - rapidfuzz is optional
        return None
    anchors = sorted(set(re.findall(r"\w{5,}", quote)), key=len, reverse=True)[:4]
    span = len(quote)
    for word in anchors:
        start = 0
        for _ in range(25):
            pos = text.find(word, start)
            if pos < 0:
                break
            window = text[max(0, pos - span) : pos + span]
            if fuzz.partial_ratio(quote, window) >= threshold:
                return True
            start = pos + 1
    return False


class EvidenceLedger:
    """Per-chat sources and notes (see module docstring for the layout)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    @classmethod
    def for_workspace(cls, workspace: Workspace) -> "EvidenceLedger":
        return cls(workspace.root / ".codeagents" / "notes" / _chat_dir_name(workspace.chat_id))

    @property
    def sources_path(self) -> Path:
        return self.root / "sources.json"

    @property
    def evidence_path(self) -> Path:
        return self.root / "evidence.jsonl"

    def _text_path(self, key: str) -> Path:
        return self.root / "texts" / f"{key}.md"

    # ── sources ───────────────────────────────────────────────────────

    def sources(self) -> dict[str, dict[str, Any]]:
        try:
            data = json.loads(self.sources_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save_sources(self, sources: dict[str, dict[str, Any]]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.root), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(sources, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, self.sources_path)

    def resolve(self, ref: str) -> str | None:
        """Ledger key for ``S3`` / ``[S3]`` / an arXiv id / DOI / URL."""
        ref = str(ref or "").strip()
        sources = self.sources()
        m = _KEY_RE.match(ref)
        if m:
            return m.group(1) if m.group(1) in sources else None
        ident = identity(ref) or f"file:{ref}"
        for key, src in sources.items():
            if ident in source_identities(src):
                return key
        return None

    def record_open(
        self,
        *,
        url: str,
        via: str,
        title: str | None = None,
        authors: list[str] | None = None,
        text: str | None = None,
        where: str | None = None,
        arxiv_id: str | None = None,
        doi: str | None = None,
        kind: str | None = None,
    ) -> str:
        """Register (or update) an opened source and return its key."""
        idents = {identity(url) or f"file:{url}"}
        if arxiv_id:
            idents.add(f"arxiv:{arxiv_id.lower()}")
        if doi:
            idents.add(f"doi:{normalize_doi(doi)}")
        if not arxiv_id:
            arxiv_id = next((i[6:] for i in idents if i.startswith("arxiv:")), None)
        if not doi:
            # A page opened through doi.org is that paper.
            doi = next((i[4:] for i in idents if i.startswith("doi:")), None)
        with _LOCK:
            sources = self.sources()
            key = next((k for k, s in sources.items() if source_identities(s) & idents), None)
            if key is None:
                numbers = [int(k[1:]) for k in sources if re.fullmatch(r"S\d+", k)]
                key = f"S{max(numbers, default=0) + 1}"
                canonical = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else url
                sources[key] = {
                    "key": key,
                    "url": canonical,
                    "kind": kind or ("paper" if arxiv_id or doi else "web"),
                    "opened_at": _now(),
                    "via": [],
                    "read": [],
                }
            src = sources[key]
            src["opened"] = True
            if url and url != src.get("url") and url not in src.setdefault("urls", []):
                src["urls"] = (src["urls"] + [url])[-5:]
            for field_name, value in (("arxiv_id", arxiv_id), ("doi", doi and normalize_doi(doi))):
                if value and not src.get(field_name):
                    src[field_name] = value
            if title and not src.get("title"):
                src["title"] = " ".join(str(title).split())[:300]
            if authors and not src.get("authors"):
                src["authors"] = [str(a) for a in authors][:50]
            if via not in src["via"]:
                src["via"].append(via)
            if where and where not in src["read"]:
                src["read"] = (src["read"] + [where])[-20:]
            self._save_sources(sources)
            if text and text.strip():
                self._append_text(key, text)
        return key

    def store_meta(self, metas: dict[str, dict[str, Any]]) -> None:
        if not metas:
            return
        with _LOCK:
            sources = self.sources()
            for key, meta in metas.items():
                if key in sources and meta:
                    sources[key]["meta"] = dict(meta)
            self._save_sources(sources)

    # ── seen text ─────────────────────────────────────────────────────

    def _append_text(self, key: str, text: str) -> None:
        path = self._text_path(key)
        try:
            existing = path.read_text(encoding="utf-8")
        except OSError:
            existing = ""
        chunk = text.strip()
        if chunk in existing or len(existing) >= MAX_SEEN_CHARS:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(("\n\n" if existing else "") + chunk[: MAX_SEEN_CHARS - len(existing)])

    def seen_text(self, key: str) -> str:
        try:
            return self._text_path(key).read_text(encoding="utf-8")
        except OSError:
            return ""

    def quote_found(self, key: str, quote: str) -> bool | None:
        """Is ``quote`` in the text the model read from ``key``? None = unknown."""
        seen = self.seen_text(key)
        if not seen:
            return None
        q, s = _norm_quote(quote), _norm_quote(seen)
        if not q:
            return False
        if q in s:
            return True
        if len(q) < 30:
            return False
        found = _fuzzy_contains(q, s)
        if found:
            # A near match tolerates OCR noise and a changed word, never a
            # changed number ("72%" quoted as "99%").
            source_values = {n.value for n in extract_numbers(s)}
            if any(n.value not in source_values for n in extract_numbers(q)):
                return False
        return found

    # ── notes ─────────────────────────────────────────────────────────

    def notes(self, key: str | None = None) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        try:
            lines = self.evidence_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return rows
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and (key is None or row.get("source_id") == key):
                rows.append(row)
        return rows

    def add_note(
        self, key: str, *, quote: str, claim: str = "", where: str = "", via: str = "note"
    ) -> dict[str, Any]:
        src = self.sources().get(key) or {}
        row = {
            "source_id": key,
            "url": src.get("url", ""),
            "section_or_page": where,
            "verbatim_quote": quote,
            "numbers": [n.raw for n in extract_numbers(quote)],
            "claim": claim,
            "ts": time.time(),
            "verified": self.quote_found(key, quote),
            "via": via,
        }
        with _LOCK:
            self.root.mkdir(parents=True, exist_ok=True)
            with self.evidence_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row


# ── Provenance hooks (read_pdf, web_fetch) ────────────────────────────


def record_opened_source(workspace: Workspace, **kwargs: Any) -> str | None:
    """Best-effort :meth:`EvidenceLedger.record_open`; never breaks a read."""
    try:
        return EvidenceLedger.for_workspace(workspace).record_open(**kwargs)
    except Exception:
        return None


def _with_provenance(workspace: Workspace, inner: Callable[[dict[str, Any]], Any]):
    """Wrap ``web_fetch`` so every page it returns is recorded as opened."""

    def handler(args: dict[str, Any]) -> Any:
        result = inner(args)
        if not isinstance(result, dict) or result.get("error"):
            return result
        text = str(result.get("markdown") or result.get("text") or result.get("content") or "")
        url = str(result.get("url") or args.get("url") or "")
        if not url or not text.strip():
            return result
        key = record_opened_source(
            workspace,
            url=url,
            via="web_fetch",
            title=str(result.get("title") or "") or None,
            text=text,
            kind="pdf" if result.get("provider") == "pdf" else None,
        )
        return {**result, "cite_as": key} if key else result

    return handler


# ── Metadata for keyed sources ────────────────────────────────────────


def _lookup(refs: list[dict[str, Any]], workspace: Workspace | None) -> dict[str, Any]:
    """Metadata lookup (tests replace this to avoid the network)."""
    from codeagents.tools.papers import lookup_metadata

    return lookup_metadata(refs, workspace=workspace)


def ensure_metadata(
    workspace: Workspace,
    ledger: EvidenceLedger,
    keys: Iterable[str],
    *,
    results: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Fetch and cache API metadata for ledger ``keys`` that lack it.

    ``results`` (optional) receives what the lookup answered per key it
    asked about - metadata, None or a failure marker - so a caller can
    report skipped lookups and avoid asking again.
    """
    sources = ledger.sources()
    wanted: list[dict[str, Any]] = []
    for key in keys:
        src = sources.get(key)
        if not src or src.get("meta"):
            continue
        if src.get("arxiv_id"):
            wanted.append({"ref": key, "arxiv_id": src["arxiv_id"]})
        elif src.get("doi"):
            wanted.append({"ref": key, "doi": src["doi"]})
        elif src.get("kind") == "pdf" and src.get("title"):
            wanted.append({"ref": key, "title": src["title"]})
    if wanted:
        try:
            found = dict(_lookup(wanted, workspace))
        except Exception as exc:
            found = {w["ref"]: {"lookup_error": f"metadata lookup failed: {exc}"} for w in wanted}
        ledger.store_meta({k: v for k, v in found.items() if is_metadata(v)})
        if results is not None:
            results.update({w["ref"]: found.get(w["ref"]) for w in wanted})
        sources = ledger.sources()
    return sources


def lookups_note(results: dict[str, Any]) -> str | None:
    """The tool-result note when the [network] policy skipped lookups."""
    for meta in results.values():
        if isinstance(meta, dict) and meta.get(LOOKUP_SKIPPED):
            return skipped_lookups_note(lookup_error(meta) or "network access is off")
    return None


def render_bibliography(sources: dict[str, dict[str, Any]], keys: Iterable[str]) -> str:
    lines = ["## References", ""]
    for key in keys:
        if key in sources:
            lines.append(format_reference(key, sources[key]))
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _cited_or_all(ledger: EvidenceLedger, text: str | None) -> list[str]:
    if text:
        return cited_keys(text)
    return [k for k, s in ledger.sources().items() if s.get("opened")]


# ── Tool handlers ─────────────────────────────────────────────────────


def note(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    ledger = EvidenceLedger.for_workspace(workspace)
    facts = args.get("facts")
    if isinstance(facts, dict):
        facts = [facts]
    if not isinstance(facts, list) or not facts:
        facts = [{k: args.get(k) for k in ("quote", "claim", "where")}]
    default_source = str(args.get("source") or "").strip()
    saved: list[dict[str, Any]] = []
    problems: list[str] = []
    for i, fact in enumerate(facts):
        if not isinstance(fact, dict):
            problems.append(f"fact {i}: must be an object {{quote, claim, where}}")
            continue
        ref = str(fact.get("source") or default_source).strip()
        quote = " ".join(str(fact.get("quote") or "").split())
        if not ref:
            problems.append(f"fact {i}: missing source (a cite_as key such as S3)")
            continue
        if not quote:
            problems.append(f"fact {i}: missing quote (copy the exact sentence from the source)")
            continue
        if len(quote) > MAX_QUOTE_CHARS:
            problems.append(f"fact {i}: quote is {len(quote)} chars; copy only the 1-3 sentences "
                            "that state the fact")
            continue
        key = ledger.resolve(ref)
        if key is None:
            problems.append(
                f"fact {i}: source {ref!r} was not opened in this chat - read it with read_pdf "
                "or web_fetch first and use the cite_as key they return"
            )
            continue
        row = ledger.add_note(
            key,
            quote=quote,
            claim=" ".join(str(fact.get("claim") or "").split())[:500],
            where=" ".join(str(fact.get("where") or "").split())[:80],
        )
        saved.append(row)
    out: dict[str, Any] = {"saved": len(saved)}
    if saved:
        keys = sorted({r["source_id"] for r in saved}, key=lambda k: int(k[1:]))
        out["sources"] = keys
        out["notes_total"] = {k: len(ledger.notes(k)) for k in keys}
    unverified = [r["verbatim_quote"][:80] for r in saved if r.get("verified") is False]
    if unverified:
        out["not_in_source"] = unverified
        out["warning"] = (
            "these quotes are not in the text you read from the source; replace them with the "
            "exact wording (numbers in them will not count as evidence)"
        )
    if problems:
        out["errors"] = problems
        if not saved:
            out["error"] = problems[0]
    return out


def read_notes(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    ledger = EvidenceLedger.for_workspace(workspace)
    sources = ledger.sources()
    only = None
    if args.get("source"):
        only = ledger.resolve(str(args["source"]))
        if only is None:
            return {"error": f"unknown source {args['source']!r}", "sources": sorted(sources)}
    try:
        limit = max(1, min(int(args.get("limit") or 60), 200))
    except (TypeError, ValueError):
        return {"error": "limit must be an integer"}
    rows = ledger.notes(only)
    terms = [t for t in re.findall(r"\w{3,}", str(args.get("query") or "").lower())]
    if terms:
        def score(row: dict[str, Any]) -> int:
            text = " ".join(
                str(row.get(k) or "") for k in ("verbatim_quote", "claim", "section_or_page")
            ).lower()
            return sum(1 for t in terms if t in text)

        rows = sorted((r for r in rows if score(r)), key=score, reverse=True)
    rows = rows[:limit]
    counts: dict[str, int] = {}
    for row in ledger.notes():
        counts[str(row.get("source_id"))] = counts.get(str(row.get("source_id")), 0) + 1
    listed = [
        {
            "key": key,
            "title": (src.get("meta") or {}).get("title") or src.get("title") or "",
            **(
                {"authors": ", ".join(((src.get("meta") or {}).get("authors") or src.get("authors") or [])[:3])}
                if ((src.get("meta") or {}).get("authors") or src.get("authors"))
                else {}
            ),
            "url": src.get("url", ""),
            "opened": bool(src.get("opened")),
            "notes": counts.get(key, 0),
        }
        for key, src in sources.items()
        if only is None or key == only
    ]
    quote_chars = 600
    truncated = False
    while True:
        notes_view = [
            {
                "source": r.get("source_id"),
                **({"where": r["section_or_page"]} if r.get("section_or_page") else {}),
                "quote": _clip(str(r.get("verbatim_quote") or ""), quote_chars),
                **({"claim": _clip(str(r["claim"]), quote_chars // 2)} if r.get("claim") else {}),
                **({"unverified": True} if r.get("verified") is False else {}),
            }
            for r in rows
        ]
        out: dict[str, Any] = {
            "sources": listed,
            "notes": notes_view,
            "total_notes": sum(counts.values()),
        }
        # Leave room for the hint added below.
        if len(json.dumps(out, ensure_ascii=False)) <= READ_NOTES_MAX_CHARS - 150 or not rows:
            break
        if quote_chars > 200:
            quote_chars -= 100
        else:
            rows = rows[:-1]
            truncated = True
    if truncated or (len(notes_view) < len(ledger.notes(only)) and not terms):
        out["hint"] = "Not all notes shown: pass source=S# or query=… to see the rest."
    return out


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def bibliography(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    ledger = EvidenceLedger.for_workspace(workspace)
    text = None
    if args.get("path"):
        path = workspace.resolve_for_read(str(args["path"]))
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            return {"error": f"cannot read {args['path']}: {exc}"}
    keys = [str(k).strip("[] ") for k in args.get("keys") or []] or _cited_or_all(ledger, text)
    looked_up: dict[str, Any] = {}
    sources = ensure_metadata(workspace, ledger, keys, results=looked_up)
    missing = [k for k in keys if k not in sources]
    out: dict[str, Any] = {"markdown": render_bibliography(sources, keys), "count": len(keys) - len(missing)}
    if missing:
        out["missing"] = missing
    note = lookups_note(looked_up)
    if note:
        out["network"] = note
    return out


def verify_citations(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    raw_path = str(args.get("path") or "").strip()
    text = args.get("content") if isinstance(args.get("content"), str) else ""
    if raw_path:
        path = workspace.resolve_for_read(raw_path)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            return {"error": f"cannot read {raw_path}: {exc}"}
    if not text.strip():
        return {
            "error": "pass path=<saved report, e.g. reports/topic.md> or content=<the answer text>"
        }
    ledger = EvidenceLedger.for_workspace(workspace)
    # Keys looked up here are not asked again below (misses, failures).
    looked_up: dict[str, Any] = {}
    ensure_metadata(workspace, ledger, cited_keys(text), results=looked_up)

    def lookup(refs: list[dict[str, Any]]) -> dict[str, Any]:
        found = {r["ref"]: looked_up[r["ref"]] for r in refs if r["ref"] in looked_up}
        fresh = [r for r in refs if r["ref"] not in looked_up]
        if fresh:
            more = dict(_lookup(fresh, workspace))
            ledger.store_meta(
                {r: m for r, m in more.items() if is_metadata(m) and re.fullmatch(r"S\d+", r)}
            )
            found.update(more)
        return found

    result = verify_report(
        text,
        sources=ledger.sources(),
        notes=ledger.notes(),
        lookup=lookup,
        seen_text=ledger.seen_text,
    )
    out = result.to_dict(limit=30)
    if "network" not in out:
        note = lookups_note(looked_up)
        if note:
            out["network"] = note
    if not out["cited"]:
        out["next"] = "The report cites nothing: cite every fact with its [S#] key from read_notes."
    elif result.ok:
        out["next"] = "All citations check out" + (
            " (warnings are optional to fix)." if result.warnings else "."
        )
    else:
        again = (
            "save_report with overwrite=true and run verify_citations again"
            if raw_path
            else "run verify_citations on the corrected text again"
        )
        out["next"] = (
            "Fix every error: correct the text from read_notes, drop claims you cannot back with a "
            f"noted quote, then {again}."
        )
    return out


# ── Grading entry point (nightly suite) ───────────────────────────────


def ledger_dirs(workspace_root: str | Path) -> list[Path]:
    """Chat ledgers under a workspace (``.codeagents/notes/<chat_id>/``)."""
    base = Path(workspace_root) / ".codeagents" / "notes"
    return sorted(p.parent for p in base.glob("*/sources.json"))


def verify_report_file(
    report: str | Path,
    *,
    ledger_dir: str | Path | None = None,
    events: str | Path | None = None,
    lookup: Callable[[list[dict[str, Any]]], Any] | None = None,
    check_numbers: bool | None = None,
):
    """Check a saved report outside a chat (e.g. a benchmark run).

    ``ledger_dir`` — the run's ledger (see :func:`ledger_dirs`): sources,
    notes and seen text, enabling provenance and number checks.
    ``events`` — the run's ``events.jsonl``: provenance from the
    read_pdf / web_fetch calls when there is no ledger (or in addition).
    ``lookup`` — metadata fetcher such as
    :func:`codeagents.tools.papers.lookup_metadata` (network) or a recorded
    one; ``None`` skips the title/author/year checks.
    Returns a :class:`codeagents.tools.citations.VerifyResult`.
    """
    from codeagents.tools.citations import opened_from_events

    text = Path(report).read_text(encoding="utf-8")
    sources = notes = seen = None
    if ledger_dir is not None:
        ledger = EvidenceLedger(Path(ledger_dir))
        sources, notes, seen = ledger.sources(), ledger.notes(), ledger.seen_text
    return verify_report(
        text,
        sources=sources,
        notes=notes,
        opened=opened_from_events(events) if events is not None else None,
        lookup=lookup,
        check_numbers=check_numbers,
        seen_text=seen,
    )


# ── Registration ──────────────────────────────────────────────────────


def register_evidence_tools(registry: ToolRegistry, workspace: Workspace) -> None:
    """Ledger tools, plus provenance tracking on ``web_fetch``.

    Call after the web tools are registered: ``web_fetch`` is wrapped so
    every page it returns is recorded as opened in the chat's ledger.
    """

    def _wrap(fn):
        return lambda args: fn(workspace, args)

    try:
        fetch_spec, fetch_handler = registry.get("web_fetch"), registry.handler("web_fetch")
    except ValueError:
        fetch_spec = fetch_handler = None
    if fetch_spec is not None and not getattr(fetch_handler, "_records_provenance", False):
        wrapped = _with_provenance(workspace, fetch_handler)
        wrapped._records_provenance = True  # type: ignore[attr-defined]
        registry.register(fetch_spec, handler=wrapped)

    registry.register(
        ToolSpec(
            name="note",
            kind="native",
            permission=Permission.READ_ONLY,
            description=(
                "Save evidence to this chat's ledger right after reading: verbatim quotes from an "
                "opened source (its cite_as key, e.g. S3), with where they are (section or page) "
                "and your one-line claim. The report is written only from these notes, so note "
                "every author list, number and result you will use. A quote must be copied "
                "exactly; quotes not found in the text you read are flagged.\n\n"
                'Example: note {"source": "S3", "facts": [{"quote": "Our policy reaches 87.9% '
                'success on 5000+ unseen objects.", "claim": "87.9% grasp success on unseen '
                'objects", "where": "Results, p.6"}]}'
            ),
            params=(
                ParamSpec(name="source", description="cite_as key (S3) or the URL/arXiv id read"),
                ParamSpec(
                    name="facts",
                    type="array",
                    description="[{quote, claim, where}] - several notes at once",
                    required=False,
                ),
                ParamSpec(name="quote", description="Exact words from the source (one note)", required=False),
                ParamSpec(name="claim", description="Your one-line takeaway", required=False),
                ParamSpec(name="where", description="Section or page, e.g. 'Results, p.6'", required=False),
            ),
        ),
        handler=_wrap(note),
    )
    registry.register(
        ToolSpec(
            name="read_notes",
            kind="native",
            permission=Permission.READ_ONLY,
            description=(
                "List the sources opened in this chat (key, title, url, number of notes) and the "
                "noted quotes. Call it before writing: write the report only from these notes and "
                "cite them as [S#].\n\n"
                'Example: read_notes {}\nExample: read_notes {"source": "S2"}\n'
                'Example: read_notes {"query": "success rate"}'
            ),
            params=(
                ParamSpec(name="source", description="Only this source (S#)", required=False),
                ParamSpec(name="query", description="Keywords to filter notes", required=False),
                ParamSpec(name="limit", type="integer", description="Max notes (default 60)", required=False),
            ),
        ),
        handler=_wrap(read_notes),
    )
    registry.register(
        ToolSpec(
            name="bibliography",
            kind="native",
            permission=Permission.READ_ONLY,
            description=(
                "Render the References section for [S#] keys from arXiv/Crossref/OpenAlex "
                "metadata (authors, title, year, link). save_report already appends it to a report "
                "that cites [S#] keys; use this to preview it.\n\n"
                'Example: bibliography {"path": "reports/topic.md"}'
            ),
            params=(
                ParamSpec(name="path", description="Report whose [S#] citations to render", required=False),
                ParamSpec(name="keys", type="array", description="Keys such as ['S1','S3']", required=False),
            ),
        ),
        handler=_wrap(bibliography),
    )
    registry.register(
        ToolSpec(
            name="verify_citations",
            kind="native",
            permission=Permission.READ_ONLY,
            description=(
                "Check a report: every cited source must have been opened in this chat; "
                "titles, authors and years must match arXiv/Crossref/OpenAlex; every number next "
                "to a citation must appear in a noted quote of that source. Returns the "
                "mismatches to fix. Run it after save_report (path) or on an answer you give in "
                "chat (content), and fix every error before finishing.\n\n"
                'Example: verify_citations {"path": "reports/topic.md"}\n'
                'Example: verify_citations {"content": "DexUMI reaches 86% success [S2]."}'
            ),
            params=(
                ParamSpec(name="path", description="Workspace path of the saved report", required=False),
                ParamSpec(name="content", description="Answer text to check instead of a file", required=False),
            ),
        ),
        handler=_wrap(verify_citations),
    )


__all__ = [
    "EvidenceLedger",
    "bibliography",
    "ensure_metadata",
    "ledger_dirs",
    "note",
    "read_notes",
    "record_opened_source",
    "register_evidence_tools",
    "render_bibliography",
    "verify_citations",
    "verify_report_file",
]
