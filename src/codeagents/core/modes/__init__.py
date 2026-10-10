"""Agent mode registry.

Each mode (``agent``, ``plan``, ``ask``, ``research``) has:

* a tool whitelist (which tools the model sees);
* a permission filter (which permission levels are allowed);
* a UI accent color (consumed by the GUI via ``GET /modes``);
* a system prompt resolver (default + per-model overrides) backed by
  ``registry/prompts/modes/<mode>.json``.

Single source of truth for everything mode-related. Adding a new mode
means appending one entry to :data:`MODE_REGISTRY` and creating a
``registry/prompts/modes/<name>.json`` file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from codeagents.core.permissions import Permission

# Inter-session tools (Sessions API v2) are listed in every mode so any
# agent can coordinate with the other sessions of its project. The
# permission filter still applies: send_to_session (PROPOSE) stays hidden
# in read-only ask mode.
_SESSION_TOOLS: tuple[str, ...] = ("list_sessions", "read_session", "send_to_session")
# Skills are listed in every mode's prompt; use_skill loads one on demand.
_SKILL_TOOLS: tuple[str, ...] = ("use_skill",)

# Tool whitelist per mode.
_MODE_TOOLS: dict[str, tuple[str, ...]] = {
    "ask": (
        "read_file",
        "read_pdf",
        "ls",
        "pwd",
        "grep",
        "glob_files",
        "search_code",
        "recall_chat",
        "web_search",
        "web_fetch",
        "paper_search",
        "news_search",
        "news_digest",
        "news_watch",
        "lsp_definition",
        "lsp_references",
        "lsp_hover",
        "lsp_workspace_symbol",
        "lsp_diagnostics",
        "code_context",
        "browser_check",
        "repo_map",
        *_SKILL_TOOLS,
        *_SESSION_TOOLS,
    ),
    "plan": (
        "read_file",
        "read_pdf",
        "ls",
        "pwd",
        "grep",
        "glob_files",
        "search_code",
        "recall_chat",
        "web_search",
        "web_fetch",
        "paper_search",
        "create_plan",
        "patch_plan",
        "mark_step",
        "list_plans",
        "lsp_definition",
        "lsp_references",
        "lsp_hover",
        "lsp_workspace_symbol",
        "lsp_diagnostics",
        "code_context",
        "repo_map",
        *_SKILL_TOOLS,
        *_SESSION_TOOLS,
    ),
    "research": (
        "read_file",
        "read_pdf",
        "ls",
        "grep",
        "glob_files",
        "search_code",
        "recall_chat",
        "web_search",
        "web_fetch",
        "paper_search",
        "news_search",
        "news_digest",
        "plan_research",
        "expand_query",
        "extract_facts",
        "draft_section",
        "assemble_report",
        "save_report",
        "kg_query",
        "kg_resolve_conflicts",
        # Evidence ledger: write facts as you read, cite only what is noted.
        "note",
        "read_notes",
        "bibliography",
        "verify_citations",
        # Sub-agent: read a paper in a fresh context and note its facts.
        "task",
        *_SKILL_TOOLS,
        *_SESSION_TOOLS,
    ),
    # ``agent`` is the coding mode. Keep the toolbox small: every schema
    # costs prompt tokens on every request and small local models pick the
    # wrong tool more often as the list grows. bash covers mkdir/mv/git/tests.
    # LSP tools are dropped by the agent loop when no LSP server is enabled.
    "agent": (
        "read_file",
        "write_file",
        "edit_file",
        "ls",
        "pwd",
        "cd",
        "grep",
        "glob_files",
        "rm",
        "bash",
        # Background processes (bash background=true) and the page check.
        "process",
        "browser_check",
        "web_search",
        "web_fetch",
        "paper_search",
        "news_search",
        "news_digest",
        "news_watch",
        "read_pdf",
        "list_plans",
        "mark_step",
        "lsp_definition",
        "lsp_references",
        "lsp_diagnostics",
        "lsp_hover",
        "code_context",
        "repo_map",
        "search_code",
        "recall_chat",
        # Sub-agent for read-only exploration in an isolated context.
        "task",
        *_SKILL_TOOLS,
        *_SESSION_TOOLS,
    ),
}


# NETWORK only reaches the whitelisted web tools (web_search, web_fetch,
# read_pdf, paper_search); [network] policy in registry/permissions.toml
# decides whether they run, ask or are refused.
_MODE_PERMISSIONS: dict[str, frozenset[Permission] | None] = {
    "ask": frozenset({Permission.READ_ONLY, Permission.NETWORK}),
    "plan": frozenset({Permission.READ_ONLY, Permission.PROPOSE, Permission.NETWORK}),
    # WORKSPACE_WRITE reaches only whitelisted tools here: save_report (.md).
    "research": frozenset(
        {Permission.READ_ONLY, Permission.PROPOSE, Permission.WORKSPACE_WRITE, Permission.NETWORK}
    ),
    "agent": frozenset(
        {
            Permission.READ_ONLY,
            Permission.WORKSPACE_WRITE,
            Permission.NETWORK,
            Permission.SHELL_SAFE,
            Permission.SHELL_DANGEROUS,
            Permission.PROPOSE,
        }
    ),
}


# UI accent colors, sourced from ``gui/src/lib/modeColors.ts``. Kept here
# so the GUI can fetch them via ``GET /modes`` instead of hard-coding.
_MODE_COLORS: dict[str, str] = {
    "agent": "#4ea1ff",
    "plan": "#ff9b3d",
    "ask": "#66d685",
    "research": "#ff5fb0",
}


@dataclass(frozen=True)
class ModeSpec:
    """Static description of an agent mode."""

    name: str
    tool_whitelist: tuple[str, ...]
    """Tool names visible to the model. Empty tuple means ``no filtering``
    (all enabled tools are exposed). Anything outside the whitelist is
    dropped from the OpenAI ``tools`` payload but stays *registered* so
    direct ``agent.call_tool(...)`` keeps working."""

    allowed_permissions: frozenset[Permission] | None
    """``None`` means ``no permission filter``."""

    ui_color: str
    """Hex string for the GUI accent. Consumed by the React app."""

    @property
    def is_open(self) -> bool:
        """True for modes without a tool whitelist (e.g. ``agent``)."""
        return not self.tool_whitelist


MODE_REGISTRY: dict[str, ModeSpec] = {
    name: ModeSpec(
        name=name,
        tool_whitelist=_MODE_TOOLS.get(name, ()),
        allowed_permissions=_MODE_PERMISSIONS.get(name),
        ui_color=_MODE_COLORS.get(name, "#888888"),
    )
    for name in ("agent", "plan", "ask", "research")
}


def whitelist_for(mode: str) -> set[str] | None:
    """Return the visible tool names for ``mode`` (``None`` if unrestricted)."""
    spec = MODE_REGISTRY.get((mode or "").lower())
    if spec is None or spec.is_open:
        return None
    return set(spec.tool_whitelist)


# Tools registered at runtime outside the static whitelists (MCP servers):
# name -> modes that show it, from ``modes = [...]`` in registry/mcp.toml.
_RUNTIME_TOOL_MODES: dict[str, frozenset[str]] = {}


def allow_tool_in_modes(name: str, modes: Iterable[str]) -> None:
    """Show the runtime-registered tool ``name`` in ``modes``."""
    _RUNTIME_TOOL_MODES[name] = frozenset(m.lower() for m in modes)


def filter_for_mode(mode: str, specs: Iterable[Any]) -> list[Any]:
    """Drop specs whose ``.name`` is not in the whitelist for ``mode``."""
    wl = whitelist_for(mode)
    out = list(specs)
    if wl is None:
        return out
    mode = (mode or "").lower()
    return [
        s
        for s in out
        if getattr(s, "name", None) in wl
        or mode in _RUNTIME_TOOL_MODES.get(getattr(s, "name", None), ())
    ]


def allowed_permissions_for(mode: str) -> set[Permission] | None:
    """Return the permission set allowed in ``mode`` (``None`` = unrestricted)."""
    spec = MODE_REGISTRY.get((mode or "").lower())
    if spec is None or spec.allowed_permissions is None:
        return None
    return set(spec.allowed_permissions)


def list_modes() -> list[dict[str, Any]]:
    """Serialisable mode descriptors for the HTTP ``GET /modes`` endpoint."""
    out: list[dict[str, Any]] = []
    for spec in MODE_REGISTRY.values():
        out.append(
            {
                "name": spec.name,
                "tool_whitelist": list(spec.tool_whitelist),
                "allowed_permissions": (
                    sorted(p.value for p in spec.allowed_permissions)
                    if spec.allowed_permissions is not None
                    else None
                ),
                "ui_color": spec.ui_color,
            }
        )
    return out


from codeagents.core.modes.prompts import resolve_prompt  # noqa: E402

# Public name for the whitelists.
MODE_TOOLS = _MODE_TOOLS

__all__ = [
    "MODE_REGISTRY",
    "MODE_TOOLS",
    "ModeSpec",
    "allow_tool_in_modes",
    "allowed_permissions_for",
    "filter_for_mode",
    "list_modes",
    "resolve_prompt",
    "whitelist_for",
]
