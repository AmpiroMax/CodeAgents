"""Umbrella ``code_context`` tool: LSP precision + RAG breadth in one call.

When the agent is about to change something it usually wants:

* the **definition** of the target (LSP),
* its **references** so it doesn't break callers (LSP),
* a **hover** snippet for the type/docstring (LSP),
* current **diagnostics** for the file (LSP),
* semantically related code from elsewhere — **rag_neighbors** (gemma),
* the closest test files — **nearest_tests** (gemma + path heuristic).

This tool stitches all of that into one compact JSON payload. Each
field is hard-capped (refs ≤ 10, rag_neighbors ≤ ``k``, snippets ≤ 30
lines) to keep the prompt budget under control.

``target`` accepts three shapes:

* ``"path:line:col"`` — point in code (preferred for changes).
* ``"path"`` — whole-file overview (definition/refs are skipped).
* bare symbol name — used for ``workspace/symbol`` lookup.
"""

from __future__ import annotations

import re
from functools import partial
from pathlib import Path
from typing import Any

from codeagents.lsp import LspManager
from codeagents.tools._native_specs import NATIVE_SPECS_BY_NAME
from codeagents.tools._registry import ToolRegistry
from codeagents.tools.lsp import (
    lsp_definition,
    lsp_diagnostics,
    lsp_hover,
    lsp_references,
    lsp_workspace_symbol,
)
from codeagents.core.workspace import Workspace


_TARGET_POSITION_RE = re.compile(r"^(.+?):(\d+)(?::(\d+))?$")
_MAX_SNIPPET_LINES = 30


def _trim_snippet(text: str, max_lines: int = _MAX_SNIPPET_LINES) -> str:
    if not text:
        return ""
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    return "\n".join(lines[:max_lines]) + f"\n... ({len(lines) - max_lines} more lines)"


def _parse_target(workspace: Workspace, target: str) -> dict[str, Any]:
    """Classify ``target`` into ``{kind, path?, line?, character?, symbol?}``."""
    target = target.strip()
    if not target:
        return {"kind": "invalid", "error": "empty_target"}
    match = _TARGET_POSITION_RE.match(target)
    if match:
        path = match.group(1)
        line = int(match.group(2))
        char = int(match.group(3)) if match.group(3) else 1
        try:
            workspace.resolve_inside(path)
        except Exception:
            return {"kind": "symbol", "symbol": target}
        return {"kind": "point", "path": path, "line": line, "character": char}
    if "/" in target or target.endswith((".py", ".rs", ".ts", ".tsx", ".js", ".jsx", ".go", ".md")):
        try:
            workspace.resolve_inside(target)
        except Exception:
            return {"kind": "symbol", "symbol": target}
        return {"kind": "file", "path": target}
    return {"kind": "symbol", "symbol": target}


def _safe(out: dict[str, Any], key: str) -> Any:
    """Pull ``key`` from a tool result if it didn't error out."""
    if not isinstance(out, dict) or "error" in out:
        return None
    return out.get(key)


def _search_results(
    workspace: Workspace, query: str, limit: int
) -> list[dict[str, Any]]:
    """Search the codebase for relevant files."""
    try:
        from codeagents.tools.rag import search_code

        result = search_code(workspace, {"query": query, "k": limit})

        if isinstance(result, dict):
            return result.get("results") or []
        return []
    except Exception:
        return []


def _group_search_hits(
    rows: list[dict[str, Any]], k: int, *, neighbors: bool, tests: bool,
) -> dict[str, list[dict[str, Any]]]:
    nearby, related_tests = [], []
    for index, item in enumerate(rows):
        want_neighbor = neighbors and index < k
        if not want_neighbor and (not tests or len(related_tests) >= k):
            break
        if not isinstance(item, dict):
            continue
        path = item.get("path", "")
        test_path = str(path or "")
        want_test = tests and len(related_tests) < k and "test" in test_path.lower()
        if not (want_neighbor or want_test):
            continue
        score, start = item.get("score"), item.get("start_line")
        snippet = _trim_snippet(str(item.get("preview") or ""))
        if want_neighbor:
            nearby.append({"file": path, "score": score, "kind": item.get("kind"), "start_line": start,
                           "end_line": item.get("end_line"), "snippet": snippet})
        if want_test:
            related_tests.append({"file": test_path, "score": score, "start_line": start, "snippet": snippet})
    groups = {}
    if neighbors:
        groups["rag_neighbors"] = nearby
    if tests:
        groups["nearest_tests"] = related_tests
    return groups


def code_context(
    workspace: Workspace, lsp: LspManager, args: dict[str, Any]
) -> dict[str, Any]:
    target_raw = args.get("target")
    if not isinstance(target_raw, str):
        return {"error": "target_required", "message": "Pass a string target."}
    include_rag = args.get("include_rag")
    include_rag = True if include_rag is None else bool(include_rag)
    include_tests = args.get("include_tests")
    include_tests = True if include_tests is None else bool(include_tests)
    try:
        k = max(1, min(int(args.get("k", 5)), 20))
    except (TypeError, ValueError):
        k = 5

    parsed = _parse_target(workspace, target_raw)
    payload: dict[str, Any] = {"target": parsed}

    if parsed["kind"] == "invalid":
        return {**payload, "error": parsed.get("error", "invalid_target")}

    if parsed["kind"] == "point":
        position = {key: parsed[key] for key in ("path", "line", "character")}
        defn = lsp_definition(workspace, lsp, position)
        locs = _safe(defn, "locations") or []
        if locs:
            first = locs[0]
            payload["definition"] = {
                "file": first.get("file"),
                "line": first.get("line"),
                "snippet": _trim_snippet(str(first.get("snippet") or "")),
            }
        refs_out = lsp_references(workspace, lsp, {**position, "limit": 10})
        refs = _safe(refs_out, "references") or []
        payload["references"] = [
            {"file": r.get("file"), "line": r.get("line"), "snippet": r.get("snippet")}
            for r in refs[:10]
        ]
        hov = lsp_hover(workspace, lsp, position)
        hover_text = _safe(hov, "hover")
        if hover_text:
            payload["hover"] = _trim_snippet(str(hover_text))
    elif parsed["kind"] == "symbol":
        sym_out = lsp_workspace_symbol(
            workspace, lsp, {"query": parsed["symbol"], "limit": 10}
        )
        symbols = _safe(sym_out, "symbols") or []
        payload["symbols"] = symbols[:10]

    if parsed["kind"] in ("point", "file"):
        diags = _safe(lsp_diagnostics(workspace, lsp, {"path": parsed["path"]}), "diagnostics")
        if diags is not None:
            payload["diagnostics"] = diags

    # RAG breadth — works for all target kinds.
    rag_query = parsed.get("symbol") or parsed.get("path") or target_raw
    if rag_query and (include_rag or include_tests):
        limit = max(k * 4, 12) if include_tests else k
        rows = _search_results(workspace, str(rag_query), limit)
        payload.update(_group_search_hits(rows, k, neighbors=include_rag, tests=include_tests))

    return payload


def register_code_context_tool(
    registry: ToolRegistry, workspace: Workspace, lsp: LspManager
) -> None:
    registry.register(NATIVE_SPECS_BY_NAME["code_context"], handler=partial(code_context, workspace, lsp))


__all__ = ["code_context", "register_code_context_tool"]
