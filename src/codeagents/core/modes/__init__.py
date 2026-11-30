"""Public modes, their tool and permission policies, and presentation metadata."""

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
_PLAN_TOOLS = (*_READ_TOOLS, "create_plan", "patch_plan", "mark_step", "list_plans",
               "cd", "edit_file", "write_file", "bash", "rm", "process", "send_to_session")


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


MODE_REGISTRY = {spec.name: spec for spec in (
    ModeSpec("ask", _READ_TOOLS, frozenset({Permission.READ_ONLY, Permission.NETWORK}), "#66d685"),
    ModeSpec("agent", (), frozenset(Permission), "#4ea1ff"),
    ModeSpec("plan", _PLAN_TOOLS, frozenset(Permission), "#ff9b3d"),
)}
MODE_TOOLS = {name: spec.tool_whitelist for name, spec in MODE_REGISTRY.items()}


def whitelist_for(mode: str) -> set[str] | None:
    """Return the visible tool names for ``mode`` (``None`` if unrestricted)."""
    spec = MODE_REGISTRY[normalize_mode(mode)]
    return None if spec.is_open else set(spec.tool_whitelist)


# Tools registered at runtime outside the static whitelists (MCP servers):
# name -> modes that show it, from ``modes = [...]`` in registry/mcp.toml.
_RUNTIME_TOOL_MODES: dict[str, frozenset[str]] = {}


def allow_tool_in_modes(name: str, modes: Iterable[str]) -> None:
    """Show the runtime-registered tool ``name`` in ``modes``."""
    _RUNTIME_TOOL_MODES[name] = frozenset(normalize_mode(m) for m in modes)


def mcp_visible(mode: str, declared: Iterable[str], permission: Permission) -> bool:
    """Agent sees every connected server. Ask admits only declared read-only MCP."""
    mode = normalize_mode(mode)
    return mode == "agent" or _declared_in(mode, declared, permission)


def _declared_in(mode: str, declared: Iterable[str], permission: Permission) -> bool:
    return mode in declared and (mode != "ask" or permission == Permission.READ_ONLY)


def filter_for_mode(mode: str, specs: Iterable[Any]) -> list[Any]:
    """Drop specs whose ``.name`` is not in the whitelist for ``mode``."""
    mode = normalize_mode(mode)
    whitelist = MODE_REGISTRY[mode].tool_whitelist
    if not whitelist:
        return list(specs)
    wl = set(whitelist)
    return [
        s
        for s in specs
        if getattr(s, "name", None) in wl
        or _declared_in(mode, _RUNTIME_TOOL_MODES.get(s.name, ()), getattr(s, "permission", Permission.READ_ONLY))
    ]


def allowed_permissions_for(mode: str) -> set[Permission] | None:
    """Return the permission set allowed in ``mode`` (``None`` = unrestricted)."""
    spec = MODE_REGISTRY[normalize_mode(mode)]
    return None if spec.allowed_permissions is None else set(spec.allowed_permissions)


def list_modes() -> list[dict[str, Any]]:
    """Serialisable mode descriptors for the HTTP ``GET /modes`` endpoint."""
    return [
        {
            "name": spec.name,
            "tool_whitelist": list(spec.tool_whitelist),
            "allowed_permissions": (sorted(p.value for p in spec.allowed_permissions)
                                    if spec.allowed_permissions is not None else None),
            "ui_color": spec.ui_color,
        }
        for spec in MODE_REGISTRY.values()
    ]


from codeagents.core.modes.prompts import resolve_prompt  # noqa: E402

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
