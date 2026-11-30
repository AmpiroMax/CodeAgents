"""Agent mode registry.

Each mode (``agent``, ``plan``, ``ask``) has:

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

from dataclasses import dataclass
from typing import Any, Iterable, Literal, cast, get_args

from codeagents.core.permissions import Permission

PublicMode = Literal["ask", "agent", "plan"]
PUBLIC_MODES = get_args(PublicMode)
_ALIASES = {"quick": "ask", "research": "ask", "maintain": "agent", "general": "agent"}


def normalize_mode(value: object, *, fallback: PublicMode | None = None) -> PublicMode:
    """Resolve a historical mode name or reject an unsupported public write."""
    key = value.strip().lower() if isinstance(value, str) else ""
    key = _ALIASES.get(key, key)
    if key not in PUBLIC_MODES:
        if fallback is not None:
            return fallback
        raise ValueError(f"mode must be one of {', '.join(PUBLIC_MODES)}")
    return cast(PublicMode, key)


_READ_TOOLS = (
    "read_file", "read_pdf", "ls", "pwd", "grep", "glob_files", "search_code", "recall_chat",
    "web_search", "web_fetch", "paper_search", "news_search", "news_digest",
    "lsp_definition", "lsp_references", "lsp_hover", "lsp_workspace_symbol",
    "lsp_diagnostics", "code_context", "repo_map", "use_skill", "list_sessions", "read_session", "view_image",
)
_MODE_TOOLS = {
    "ask": _READ_TOOLS,
    "agent": (),
    "plan": (*_READ_TOOLS, "create_plan", "patch_plan", "mark_step", "list_plans",
             "cd", "edit_file", "write_file", "bash", "rm", "process", "send_to_session"),
}
_MODE_PERMISSIONS = {
    "ask": frozenset({Permission.READ_ONLY, Permission.NETWORK}),
    "agent": frozenset(Permission),
    "plan": frozenset(Permission),
}
_MODE_COLORS = {"ask": "#66d685", "agent": "#4ea1ff", "plan": "#ff9b3d"}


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
        tool_whitelist=_MODE_TOOLS[name],
        allowed_permissions=_MODE_PERMISSIONS[name],
        ui_color=_MODE_COLORS[name],
    )
    for name in PUBLIC_MODES
}


def whitelist_for(mode: str) -> set[str] | None:
    """Return the visible tool names for ``mode`` (``None`` if unrestricted)."""
    spec = MODE_REGISTRY[normalize_mode(mode)]
    if spec.is_open:
        return None
    return set(spec.tool_whitelist)


# Tools registered at runtime outside the static whitelists (MCP servers):
# name -> modes that show it, from ``modes = [...]`` in registry/mcp.toml.
_RUNTIME_TOOL_MODES: dict[str, frozenset[str]] = {}


def allow_tool_in_modes(name: str, modes: Iterable[str]) -> None:
    """Show the runtime-registered tool ``name`` in ``modes``."""
    _RUNTIME_TOOL_MODES[name] = frozenset(normalize_mode(m) for m in modes)


def mcp_visible(mode: str, declared: Iterable[str], permission: Permission) -> bool:
    """Agent sees every connected server. Ask admits only declared read-only MCP."""
    mode = normalize_mode(mode)
    return mode == "agent" or (
        mode in declared and (mode != "ask" or permission == Permission.READ_ONLY)
    )


def filter_for_mode(mode: str, specs: Iterable[Any]) -> list[Any]:
    """Drop specs whose ``.name`` is not in the whitelist for ``mode``."""
    wl = whitelist_for(mode)
    out = list(specs)
    if wl is None:
        return out
    mode = normalize_mode(mode)
    return [
        s
        for s in out
        if getattr(s, "name", None) in wl
        or mcp_visible(mode, _RUNTIME_TOOL_MODES.get(s.name, ()), getattr(s, "permission", Permission.READ_ONLY))
    ]


def allowed_permissions_for(mode: str) -> set[Permission] | None:
    """Return the permission set allowed in ``mode`` (``None`` = unrestricted)."""
    spec = MODE_REGISTRY[normalize_mode(mode)]
    if spec.allowed_permissions is None:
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
    "PUBLIC_MODES",
    "PublicMode",
    "normalize_mode",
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
