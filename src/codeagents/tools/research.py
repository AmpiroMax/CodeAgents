"""Deep-research tools (Phase 2.B.0–2.B.2).

These are exposed to the model only when ``mode=research`` (see
``mode_tools.MODE_TOOLS``). They orchestrate a 4-phase pipeline:

    clarify_research --> submit_clarify_answers --> plan_research
                                                         |
                                                         v
                                              expand_query --> web_search
                                                         |        |
                                                         v        v
                                                 extract_facts <--+
                                                         |
                                                         v
                                                 draft_section -> assemble_report

All persistence goes through :mod:`codeagents.stores.research`. LLM calls
go through ``RoutedRuntime`` (constructed from ``AppConfig``
just like ``recall_chat`` does), so the tools are stateless and easy to
unit-test by patching ``_runtime_factory``.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable

from codeagents.core.permissions import Permission
from codeagents.stores.research import ResearchReport, ResearchSection, ResearchStore
from codeagents.tools import ParamSpec, ToolRegistry, ToolSpec
from codeagents.tools.citations import cited_keys, replace_references
from codeagents.core.workspace import Workspace

# File names coding agents read as project instructions (casefolded).
_INSTRUCTION_FILENAMES = frozenset({"agents.md", "claude.md"})


# ── Runtime factory (overridable from tests) ─────────────────────────


def _default_runtime():
    from codeagents.core.config import load_app_config
    from codeagents.core.runtime.providers import RoutedRuntime

    cfg = load_app_config()
    return RoutedRuntime(cfg), cfg


# Tests can monkeypatch this to inject a fake runtime + config.
_runtime_factory: Callable[[], tuple[Any, Any]] = _default_runtime


def set_runtime_factory(factory: Callable[[], tuple[Any, Any]]) -> None:
    """Override the runtime factory (used by tests)."""
    global _runtime_factory
    _runtime_factory = factory


def reset_runtime_factory() -> None:
    global _runtime_factory
    _runtime_factory = _default_runtime


# ── Helpers ──────────────────────────────────────────────────────────


def _store(workspace: Workspace) -> ResearchStore:
    from codeagents.stores.chat import default_chats_dir

    return ResearchStore(default_chats_dir())


def _require_chat_id(workspace: Workspace) -> str:
    cid = (workspace.chat_id or "").strip()
    if not cid:
        raise ValueError("no active chat - cannot run research tools")
    return cid


def _require_str(args: dict[str, Any], key: str) -> str:
    v = args.get(key)
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"missing required string field: {key}")
    return v.strip()


def _sub_call_model(cfg: Any, workspace: Workspace | None) -> Any:
    """The model for a research sub-call: the chat's own model.

    Loading another profile (e.g. ``general``) next to the chat model would
    evict it from memory on a local runtime, so the chat model wins; the
    configured default is only used outside a chat turn (CLI, tests).
    """
    chat_model = getattr(workspace, "chat_model", None) if workspace is not None else None
    if chat_model is not None:
        return chat_model
    try:
        from codeagents.core.runtime.router import ModelRouter

        return ModelRouter(cfg).for_task(None)
    except Exception:
        from codeagents.core.config import ModelProfile

        runtime = getattr(cfg, "runtime", None)
        name = getattr(runtime, "default_model", None) or getattr(runtime, "model", None)
        if not name:
            return None
        return ModelProfile(
            key="general", name=str(name), role="general", context_tokens=8192, temperature=0.2
        )


def _llm_text(messages: list[dict[str, Any]], workspace: Workspace | None = None) -> str:
    """Call the runtime once and return concatenated assistant text."""
    runtime, cfg = _runtime_factory()
    model = _sub_call_model(cfg, workspace)
    if model is None:
        return "[llm-error] no model configured"
    buf: list[str] = []
    try:
        for ev in runtime.chat_stream(model=model, messages=messages):
            if ev.get("type") == "delta":
                buf.append(str(ev.get("content", "")))
    except Exception as exc:
        return f"[llm-error] {exc}"
    return "".join(buf).strip()


def _extract_json_block(text: str) -> Any | None:
    """Find and parse the first JSON block in ``text``.

    Supports both fenced ```json ... ``` and bare ``[...]`` / ``{...}``.
    Returns ``None`` if nothing parses.
    """
    if not text:
        return None
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except Exception:
        pass
    fenced = re.search(r"```(?:json)?\s*(.+?)```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except Exception:
            pass
    # Try ``{...}`` before ``[...]`` so an outer object isn't mis-extracted
    # as its first inner array.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if 0 <= start < end:
            try:
                return json.loads(text[start : end + 1])
            except Exception:
                continue
    return None


# ── Tool handlers ────────────────────────────────────────────────────


def clarify_research(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    """Generate 3-4 clarifying questions and create the report record.

    Always called first in research mode. The returned ``report_id`` must
    be passed to ``submit_clarify_answers``/``plan_research``.
    """
    chat_id = _require_chat_id(workspace)
    query = _require_str(args, "query")
    store = _store(workspace)
    rep = store.create(chat_id=chat_id, query=query)
    rep.status = "awaiting_clarify"

    prompt = (
        "You are a research assistant. Ask the user 3 to 4 SHORT clarifying "
        "questions to nail down scope, audience, timeframe, and depth of the "
        "research below. Do NOT ask yes/no questions. Do NOT add filler. "
        "Output STRICT JSON: {\"questions\": [\"...\", \"...\", \"...\"]}.\n\n"
        f"User query: {query}"
    )
    raw = _llm_text(
        [
            {"role": "system", "content": "Return strict JSON only."},
            {"role": "user", "content": prompt},
        ]
    )
    data = _extract_json_block(raw) or {}
    questions: list[str] = []
    if isinstance(data, dict):
        for q in data.get("questions") or []:
            if isinstance(q, str) and q.strip():
                questions.append(q.strip())
    if not questions:
        # Fallback: deterministic generic prompts so the flow doesn't stall.
        questions = [
            f"What's the audience and depth you need for: '{query}'?",
            "What timeframe / publication date range do you care about?",
            "Are there specific tools, frameworks, or competitors to compare?",
        ]
    rep.clarify_questions = questions[:4]
    store.save(rep)
    return {"report_id": rep.id, "questions": rep.clarify_questions, "status": rep.status}


def submit_clarify_answers(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    """Record answers (or ``skipped=true``) and unblock ``plan_research``."""
    chat_id = _require_chat_id(workspace)
    report_id = _require_str(args, "report_id")
    store = _store(workspace)
    rep = store.load(chat_id, report_id)

    if bool(args.get("skipped", False)):
        rep.clarify_skipped = True
        rep.clarify_answers = []
    else:
        raw_answers = args.get("answers") or []
        if not isinstance(raw_answers, list):
            raise ValueError("answers must be a list of {question, answer} objects")
        normalised: list[dict[str, str]] = []
        for item in raw_answers:
            if isinstance(item, dict):
                q = str(item.get("question", "")).strip()
                a = str(item.get("answer", "")).strip()
                if q and a:
                    normalised.append({"question": q, "answer": a})
        rep.clarify_answers = normalised
        rep.clarify_skipped = False
    rep.status = "ready_to_plan"
    store.save(rep)
    return {"report_id": rep.id, "status": rep.status, "answers": rep.clarify_answers}


def plan_research(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    """Build the report outline.

    The chat-first workflow: the agent asks the user for clarifications
    in plain chat (no popup tools). When the user replies, the agent
    calls ``plan_research`` with either:
      - ``query``: the synthesised query (original + clarifications);
        a fresh report record is created automatically.
      - ``report_id``: an existing report (legacy path).
    """
    chat_id = _require_chat_id(workspace)
    store = _store(workspace)

    report_id = str(args.get("report_id") or "").strip()
    query_arg = str(args.get("query") or "").strip()
    if report_id:
        rep = store.load(chat_id, report_id)
    elif query_arg:
        rep = store.create(chat_id=chat_id, query=query_arg)
        rep.status = "ready_to_plan"
        store.save(rep)
    else:
        return {
            "error": "missing argument",
            "hint": "pass either query=<text> (new report) or report_id=<id>",
        }

    rep.status = "planning"
    rep.touch()
    store.save(rep)

    context_lines: list[str] = [f"User query: {rep.query}"]
    if rep.clarify_answers:
        context_lines.append("Clarifying answers:")
        for pair in rep.clarify_answers:
            context_lines.append(f"  - Q: {pair['question']}\n    A: {pair['answer']}")

    prompt = (
        "You are an expert research planner. Design an outline of 3-6 sections "
        "for a deep-research report. Each section needs 1-3 concrete questions "
        "to investigate via web search. Output STRICT JSON: "
        "{\"sections\": [{\"title\": \"...\", \"questions\": [\"...\", ...]}, ...]}.\n\n"
        + "\n".join(context_lines)
    )
    raw = _llm_text(
        [
            {"role": "system", "content": "Return strict JSON only."},
            {"role": "user", "content": prompt},
        ],
        workspace=workspace,
    )
    data = _extract_json_block(raw) or {}
    sections_raw = (data.get("sections") if isinstance(data, dict) else None) or []
    outline: list[ResearchSection] = []
    for s in sections_raw:
        if not isinstance(s, dict):
            continue
        title = str(s.get("title", "")).strip()
        if not title:
            continue
        questions = [str(q).strip() for q in (s.get("questions") or []) if str(q).strip()]
        outline.append(ResearchSection(title=title, questions=questions[:3]))

    if not outline:
        # Fallback: single section so the loop can still run.
        outline = [ResearchSection(title="Findings", questions=[rep.query])]
    rep.outline = outline[:6]
    rep.status = "researching"
    store.save(rep)
    return {
        "report_id": rep.id,
        "status": rep.status,
        "outline": [{"title": s.title, "questions": s.questions} for s in rep.outline],
    }


def expand_query(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    """Generate ``n`` diverse search queries for a subgoal."""
    subgoal = _require_str(args, "subgoal")
    n = max(1, min(int(args.get("n", 3)), 6))
    prompt = (
        f"Rewrite the research subgoal below into {n} diverse, concrete web "
        "search queries. Use varied phrasings/keywords. Output STRICT JSON: "
        "{\"queries\": [\"...\", ...]}.\n\n"
        f"Subgoal: {subgoal}"
    )
    raw = _llm_text(
        [
            {"role": "system", "content": "Return strict JSON only."},
            {"role": "user", "content": prompt},
        ],
        workspace=workspace,
    )
    data = _extract_json_block(raw) or {}
    queries = []
    if isinstance(data, dict):
        for q in data.get("queries") or []:
            if isinstance(q, str) and q.strip():
                queries.append(q.strip())
    if not queries:
        queries = [subgoal]
    return {"queries": queries[:n]}


def extract_facts(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    """Pull discrete claims out of fetched text and record them.

    Each fact is appended to ``notes.jsonl`` and (when ``report_id`` is
    provided) attached to the named section for ``draft_section``. When
    ``source_url`` was opened in this chat, the facts' verbatim spans also
    go to the evidence ledger under that source's ``S#`` key.
    """
    text = _require_str(args, "text")
    source_url = str(args.get("source_url", "")).strip()
    report_id = str(args.get("report_id", "")).strip()
    section_idx = int(args.get("section_idx", -1))

    prompt = (
        "Extract 3-7 atomic factual claims from the passage below. Each claim "
        "must be self-contained, specific, and supported by the text. Output "
        "STRICT JSON: {\"facts\": [{\"claim\": \"...\", \"span\": \"...\"}, ...]}. "
        "``span`` is the shortest verbatim text snippet from the source that "
        "supports the claim.\n\n"
        f"Passage:\n{text[:8000]}"
    )
    raw = _llm_text(
        [
            {"role": "system", "content": "Return strict JSON only."},
            {"role": "user", "content": prompt},
        ],
        workspace=workspace,
    )
    data = _extract_json_block(raw) or {}
    facts_raw = data.get("facts") if isinstance(data, dict) else None
    facts: list[dict[str, Any]] = []
    for item in facts_raw or []:
        if not isinstance(item, dict):
            continue
        claim = str(item.get("claim", "")).strip()
        if not claim:
            continue
        facts.append(
            {
                "claim": claim,
                "span": str(item.get("span", "")).strip(),
                "source_url": source_url,
                "ts": time.time(),
            }
        )

    chat_id = (workspace.chat_id or "").strip()
    if chat_id and report_id and facts:
        store = _store(workspace)
        try:
            rep = store.load(chat_id, report_id)
            for f in facts:
                store.append_note(chat_id, report_id, f)
            if 0 <= section_idx < len(rep.outline):
                section = rep.outline[section_idx]
                section.facts.extend(facts)
                store.save_section(chat_id, report_id, index=section_idx, section=section)
            # Best-effort KG ingestion (no-op until Phase 2.C is wired).
            try:
                from codeagents.tools.kg import kg_ingest_facts

                kg_ingest_facts(workspace, report_id=report_id, facts=facts)
            except Exception:
                pass
            # Source bookkeeping.
            if source_url and not any(s.get("url") == source_url for s in rep.sources):
                rep.sources.append({"url": source_url, "ts": time.time()})
                store.save(rep)
        except FileNotFoundError:
            pass

    out: dict[str, Any] = {"facts": facts, "count": len(facts)}
    if facts and source_url:
        from codeagents.tools.evidence import EvidenceLedger

        ledger = EvidenceLedger.for_workspace(workspace)
        key = ledger.resolve(source_url)
        if key:
            for f in facts:
                f["source"] = key
                if f["span"]:
                    ledger.add_note(key, quote=f["span"], claim=f["claim"], via="extract_facts")
            out["source"] = key
        else:
            out["warning"] = (
                "source_url was not opened in this chat (read_pdf/web_fetch), so these facts are "
                "not in the evidence ledger and cannot be cited"
            )
    return out


def _ledger_facts(workspace: Workspace, section: ResearchSection, budget: int = 6000) -> list[str]:
    """Ledger notes most relevant to ``section`` as ``- [S#] (where) "quote" - claim``."""
    from codeagents.tools.evidence import EvidenceLedger

    rows = [r for r in EvidenceLedger.for_workspace(workspace).notes() if r.get("verified") is not False]
    if not rows:
        return []
    terms = set(re.findall(r"\w{4,}", " ".join([section.title, *section.questions]).lower()))
    spans = {str(f.get("span") or "") for f in section.facts}

    def score(row: dict[str, Any]) -> int:
        text = f"{row.get('verbatim_quote', '')} {row.get('claim', '')}".lower()
        return sum(1 for t in terms if t in text) + (5 if row.get("verbatim_quote") in spans else 0)

    lines: list[str] = []
    used = 0
    for row in sorted(rows, key=score, reverse=True):
        where = f" ({row['section_or_page']})" if row.get("section_or_page") else ""
        claim = f" - {row['claim']}" if row.get("claim") else ""
        line = f"- [{row.get('source_id')}]{where} \"{row.get('verbatim_quote', '')}\"{claim}"
        if used + len(line) > budget:
            break
        lines.append(line)
        used += len(line)
    return lines


def draft_section(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    """Render section markdown from the evidence ledger (``[S#]`` citations).

    The facts come from the chat's ledger notes (verbatim quotes), not from
    raw PDF text, so context elision cannot change them. Without ledger
    notes, the section's ``extract_facts`` claims are used with ``[n]`` tags.
    """
    chat_id = _require_chat_id(workspace)
    report_id = _require_str(args, "report_id")
    section_idx = int(args.get("section_idx", -1))
    store = _store(workspace)
    rep = store.load(chat_id, report_id)
    if not (0 <= section_idx < len(rep.outline)):
        return {"error": f"section_idx out of range (0..{len(rep.outline) - 1})"}
    section = rep.outline[section_idx]

    facts_lines = _ledger_facts(workspace, section)
    example_tag = "[S1]"
    if not facts_lines:
        # Legacy path: a stable [n] citation map across the report (URL -> index).
        url_to_idx: dict[str, int] = {}
        for i, src in enumerate(rep.sources, start=1):
            url = str(src.get("url", ""))
            if url:
                url_to_idx[url] = i
        for f in section.facts:
            idx = url_to_idx.get(str(f.get("source_url", "")))
            cite = f"[{idx}]" if idx else "[?]"
            facts_lines.append(f"- {f.get('claim', '').strip()} {cite}")
        example_tag = "[1]"
    facts_block = "\n".join(facts_lines) if facts_lines else "(no facts gathered)"

    prompt = (
        "Write a SECTION of a research report in markdown. Section title and "
        "guiding questions are given. Each factual statement MUST be followed "
        f"by its citation tag exactly as listed (e.g. {example_tag}). Do NOT invent new "
        "facts, names or numbers: use numbers only as they appear in the facts. "
        "Do NOT include a heading - just paragraphs. Output markdown only.\n\n"
        f"Section title: {section.title}\n"
        f"Guiding questions:\n- " + "\n- ".join(section.questions or ["(none)"]) + "\n\n"
        f"Facts (use exactly these and their citations):\n{facts_block}"
    )
    body = _llm_text(
        [
            {"role": "system", "content": "Return markdown only. No preamble."},
            {"role": "user", "content": prompt},
        ],
        workspace=workspace,
    )
    if not body or body.startswith("[llm-error]"):
        # Lossy fallback: assemble bullets directly.
        body = facts_block

    section.draft = body
    section.status = "drafted"
    store.save_section(chat_id, report_id, index=section_idx, section=section)
    return {"section_idx": section_idx, "title": section.title, "draft": body}


def assemble_report(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    """Concatenate drafted sections + sources table into a final report.md."""
    chat_id = _require_chat_id(workspace)
    report_id = _require_str(args, "report_id")
    store = _store(workspace)
    rep = store.load(chat_id, report_id)

    parts: list[str] = []
    parts.append(f"# Research report: {rep.query}\n")
    if rep.clarify_answers:
        parts.append("## Scope\n")
        for pair in rep.clarify_answers:
            parts.append(f"- **{pair['question']}** {pair['answer']}")
        parts.append("")
    for i, section in enumerate(rep.outline, start=1):
        parts.append(f"## {i}. {section.title}\n")
        if section.draft.strip():
            parts.append(section.draft.strip())
        else:
            parts.append("_(no draft)_")
        parts.append("")

    # Phase 2.C.4: surface KG conflicts (best-effort).
    try:
        from codeagents.tools.kg import kg_resolve_conflicts

        kg_res = kg_resolve_conflicts(workspace, {})
        conflicts = kg_res.get("conflicts") if isinstance(kg_res, dict) else []
        if conflicts:
            parts.append("## Conflicting claims\n")
            for c in conflicts:
                parts.append(
                    f"- `{c.get('src_id')}` -> `{c.get('dst_id')}`: "
                    f"`{c.get('rel_a')}` vs `{c.get('rel_b')}` "
                    f"(sources: {c.get('sources_a')}, {c.get('sources_b')})"
                )
            parts.append("")
    except Exception:
        pass

    body = "\n".join(parts)
    keys = cited_keys(body)
    if keys:
        # References come from API metadata via the ledger, never from the model.
        from codeagents.tools.evidence import EvidenceLedger, ensure_metadata, render_bibliography

        ledger = EvidenceLedger.for_workspace(workspace)
        sources = ensure_metadata(workspace, ledger, keys)
        parts.append(render_bibliography(sources, [k for k in keys if k in sources]))
    elif rep.sources:
        parts.append("## Sources\n")
        for i, src in enumerate(rep.sources, start=1):
            url = str(src.get("url", ""))
            parts.append(f"[{i}] {url}")

    markdown = "\n".join(parts).rstrip() + "\n"
    store.write_markdown(chat_id, report_id, markdown)
    rep.status = "done"
    store.save(rep)
    return {
        "report_id": rep.id,
        "status": rep.status,
        "markdown": markdown,
        "sections": len(rep.outline),
        "sources": len(rep.sources),
    }


def save_report(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    """Write a markdown report into the workspace.

    Research mode deliberately has no ``write_file``; this is the narrow
    replacement: ``.md`` files only, never inside ``.codeagents``/``.git``
    and never a file agents load as instructions (``AGENTS.md``,
    ``CLAUDE.md``, ``.claude/``), no silent overwrite. Content is either
    passed in (model-written report) or loaded from an assembled pipeline
    report via ``report_id``.
    """
    from codeagents.core.workspace import WorkspaceError

    rel = _require_str(args, "path")
    if not rel.lower().endswith(".md"):
        return {"error": "path must end with .md"}
    try:
        path = workspace.resolve_writable(rel)
    except WorkspaceError as exc:
        return {"error": str(exc)}
    # A report must not become instructions or a skill that later sessions
    # (or other agents in this repo) follow — research reads untrusted pages.
    parts = [part.casefold() for part in path.relative_to(workspace.root).parts]
    if ".claude" in parts or (parts and parts[-1] in _INSTRUCTION_FILENAMES):
        return {
            "error": f"refusing to write agent instructions ({rel}); save the report "
            "under another name, e.g. reports/<topic>.md"
        }
    content = args.get("content")
    if not isinstance(content, str) or not content.strip():
        report_id = str(args.get("report_id") or "").strip()
        if not report_id:
            return {"error": "pass content=<markdown> or report_id=<id from plan_research>"}
        content = _store(workspace).read_markdown(_require_chat_id(workspace), report_id)
        if not content:
            return {"error": "report has no markdown yet - call assemble_report first"}
    if path.exists() and not bool(args.get("overwrite", False)):
        return {"error": f"{rel} already exists; pass overwrite=true to replace it"}
    extra: dict[str, Any] = {}
    keys = cited_keys(content)
    if keys:
        # [S#] citations: the References section is rendered from API
        # metadata of the opened sources, replacing whatever the model wrote.
        from codeagents.tools.evidence import EvidenceLedger, ensure_metadata, render_bibliography

        ledger = EvidenceLedger.for_workspace(workspace)
        sources = ensure_metadata(workspace, ledger, keys)
        known = [k for k in keys if k in sources]
        if known:
            content = replace_references(content, render_bibliography(sources, known))
        extra["references"] = len(known)
        unknown = [k for k in keys if k not in sources]
        if unknown:
            extra["unknown_keys"] = unknown
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    out = {
        "status": "saved",
        "path": workspace.display_path(path),
        "bytes": len(content.encode("utf-8")),
        **extra,
    }
    if keys:
        out["next"] = f'verify_citations {{"path": "{out["path"]}"}} and fix every error'
    return out


# ── Registration ─────────────────────────────────────────────────────


def register_research_tools(registry: ToolRegistry, workspace: Workspace) -> None:
    """Register all 7 research tools (visible only via mode=research)."""

    def _wrap(fn):
        return lambda args: fn(workspace, args)

    registry.register(
        ToolSpec(
            name="clarify_research",
            kind="native",
            permission=Permission.READ_ONLY,
            description=(
                "Start a deep-research report. Generates 3-4 clarifying "
                "questions for the user. Always call this FIRST in research mode. "
                "Params: query (required)."
            ),
            params=(ParamSpec(name="query", description="Research question", required=True),),
        ),
        handler=_wrap(clarify_research),
    )
    registry.register(
        ToolSpec(
            name="submit_clarify_answers",
            kind="native",
            permission=Permission.READ_ONLY,
            description=(
                "Record user answers to clarifying questions, OR mark them as "
                "skipped. Params: report_id, answers=[{question,answer}], skipped=false."
            ),
            params=(
                ParamSpec(name="report_id", description="Report id from clarify_research", required=True),
                ParamSpec(name="answers", type="array", description="[{question,answer}]", required=False),
                ParamSpec(name="skipped", type="boolean", description="True if user skipped", required=False),
            ),
        ),
        handler=_wrap(submit_clarify_answers),
    )
    registry.register(
        ToolSpec(
            name="plan_research",
            kind="native",
            permission=Permission.READ_ONLY,
            description=(
                "Build a 3-6 section outline for a deep-research report. "
                "Pass either query=<full text> (creates a new report and "
                "returns its report_id) or report_id=<existing id>. "
                "ALWAYS ask the user 3-4 clarifying questions in chat first "
                "and only call this tool after they reply."
            ),
            params=(
                ParamSpec(
                    name="query",
                    description=(
                        "Full research query, ideally including a 1-2 line "
                        "synthesis of the user's clarifying answers."
                    ),
                    required=False,
                ),
                ParamSpec(name="report_id", description="Existing report id (optional)", required=False),
            ),
        ),
        handler=_wrap(plan_research),
    )
    registry.register(
        ToolSpec(
            name="expand_query",
            kind="native",
            permission=Permission.READ_ONLY,
            description=(
                "Rewrite a research subgoal into N diverse web search queries. "
                "Params: subgoal (required), n=3."
            ),
            params=(
                ParamSpec(name="subgoal", description="Subgoal text", required=True),
                ParamSpec(name="n", type="integer", description="Number of queries (1-6)", required=False),
            ),
        ),
        handler=_wrap(expand_query),
    )
    registry.register(
        ToolSpec(
            name="extract_facts",
            kind="native",
            permission=Permission.READ_ONLY,
            description=(
                "Extract atomic claims from a passage and append them to the "
                "report (and to the evidence ledger when source_url was opened). "
                "Params: text (required), source_url, report_id, section_idx."
            ),
            params=(
                ParamSpec(name="text", description="Source passage", required=True),
                ParamSpec(name="source_url", description="URL it came from", required=False),
                ParamSpec(name="report_id", description="Report id", required=False),
                ParamSpec(name="section_idx", type="integer", description="Section index", required=False),
            ),
        ),
        handler=_wrap(extract_facts),
    )
    registry.register(
        ToolSpec(
            name="draft_section",
            kind="native",
            permission=Permission.READ_ONLY,
            description=(
                "Write the markdown body of a section from the noted evidence "
                "(read_notes) with [S#] citations. Params: report_id, section_idx."
            ),
            params=(
                ParamSpec(name="report_id", description="Report id", required=True),
                ParamSpec(name="section_idx", type="integer", description="Index in outline", required=True),
            ),
        ),
        handler=_wrap(draft_section),
    )
    registry.register(
        ToolSpec(
            name="assemble_report",
            kind="native",
            permission=Permission.READ_ONLY,
            description=(
                "Concatenate drafted sections into report.md and finalise the "
                "report. Params: report_id."
            ),
            params=(ParamSpec(name="report_id", description="Report id", required=True),),
        ),
        handler=_wrap(assemble_report),
    )
    registry.register(
        ToolSpec(
            name="save_report",
            kind="native",
            permission=Permission.WORKSPACE_WRITE,
            description=(
                "Save a markdown report to a .md file in the workspace (no overwrite unless "
                "overwrite=true). Pass content=<full markdown>, or report_id after "
                "assemble_report. When the report cites [S#] keys, its References section "
                "is generated from paper metadata (do not write one yourself).\n\n"
                'Example: save_report {"path": "reports/dexterous-manipulation.md", '
                '"content": "# Dexterous manipulation: recent papers\\n..."}'
            ),
            params=(
                ParamSpec(name="path", description="Workspace-relative path ending in .md", required=True),
                ParamSpec(name="content", description="Full markdown text of the report", required=False),
                ParamSpec(
                    name="report_id",
                    description="Save the assembled report with this id instead of content",
                    required=False,
                ),
                ParamSpec(
                    name="overwrite",
                    type="boolean",
                    description="Replace an existing file (default false)",
                    required=False,
                ),
            ),
        ),
        handler=_wrap(save_report),
    )


__all__ = [
    "assemble_report",
    "clarify_research",
    "draft_section",
    "expand_query",
    "extract_facts",
    "plan_research",
    "register_research_tools",
    "reset_runtime_factory",
    "save_report",
    "set_runtime_factory",
    "submit_clarify_answers",
]
