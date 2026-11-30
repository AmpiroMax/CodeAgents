"""Build the workspace tool registry.

Core tool schemas live in ``_native_specs`` and are bound to handlers in
``native_code``. Feature modules such as ``pdf``, ``research`` and ``news``
register their own schemas and handlers. MCP tools are attached separately.
"""

from __future__ import annotations

from contextlib import suppress

from codeagents.tools._native_specs import LSP_TOOL_NAMES, NATIVE_TOOL_SPECS
from codeagents.tools._registry import (
    ParamSpec,
    ToolHandler,
    ToolRegistry,
    ToolSpec,
    register_native_specs,
)


def register_all_native_tools(registry: ToolRegistry, workspace, *, lsp=None) -> None:
    """Register workspace tools, including diagnostics and lookups when LSP is available."""
    from codeagents.tools.native_code import register_code_tools
    from codeagents.tools.pdf import register_pdf_tools
    from codeagents.tools.repo_map import register_repo_map_tools
    from codeagents.tools.research import register_research_tools

    register_code_tools(registry, workspace, lsp=lsp)
    try:
        register_pdf_tools(registry, workspace)
    except Exception:  # pragma: no cover - optional dep failure path
        pass
    register_research_tools(registry, workspace)
    from codeagents.tools.browser import register_browser_tools
    from codeagents.tools.processes import register_process_tools
    from codeagents.tools.vision import register_vision_tools

    register_browser_tools(registry, workspace)
    register_process_tools(registry, workspace)
    register_vision_tools(registry, workspace)
    register_repo_map_tools(registry, workspace)
    register_language_lookups(registry, workspace, lsp)
    try:
        from codeagents.tools.kg import register_kg_tools

        register_kg_tools(registry, workspace)
    except Exception:  # pragma: no cover - optional dep failure path
        pass
    try:
        from codeagents.tools.news import register_news_tools

        register_news_tools(registry, workspace)
    except Exception:  # pragma: no cover - optional dep failure path
        pass
    # Keep last: it wraps web_fetch to record opened sources (provenance).
    from codeagents.tools.evidence import register_evidence_tools

    register_evidence_tools(registry, workspace)


def register_language_lookups(registry: ToolRegistry, workspace, lsp) -> None:
    """Replace all lookups tied to the previous workspace's server."""
    for name in LSP_TOOL_NAMES:
        registry.detach_handler(name)
    if lsp is None:
        return
    with suppress(Exception):  # Optional integrations may be unavailable independently.
        from codeagents.tools.lsp import register_lsp_lookup_tools
        register_lsp_lookup_tools(registry, workspace, lsp)
    with suppress(Exception):
        from codeagents.tools.code_context import register_code_context_tool
        register_code_context_tool(registry, workspace, lsp)


def build_native_registry(workspace, *, lsp=None) -> ToolRegistry:
    """Seed core schemas and attach the workspace's native tools."""
    registry = ToolRegistry()
    register_native_specs(registry, NATIVE_TOOL_SPECS)
    register_all_native_tools(registry, workspace, lsp=lsp)
    return registry


__all__ = [
    "NATIVE_TOOL_SPECS",
    "ParamSpec",
    "ToolHandler",
    "ToolRegistry",
    "ToolSpec",
    "build_native_registry",
    "register_all_native_tools",
    "register_native_specs",
]
