from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from codeagents.core.modes import normalize_mode
from codeagents.core.permissions import Permission

# Modes that see a server's tools when registry/mcp.toml gives no ``modes``.
DEFAULT_MCP_MODES: tuple[str, ...] = ("agent",)


@dataclass(frozen=True)
class MCPServerSpec:
    name: str
    enabled: bool
    command: str
    args: list[str]
    permission: Permission
    description: str
    env: dict[str, str]
    cwd: str | None
    # Agent modes whose tool list includes this server's tools.
    modes: tuple[str, ...] = DEFAULT_MCP_MODES
    # Remote server (streamable HTTP) instead of a stdio ``command``.
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    # Seconds for one tool call / for starting the server and listing tools.
    timeout: float = 120.0
    startup_timeout: float = 30.0


def _str_dict(value: object) -> dict[str, str]:
    """``{k: v}`` with ``$VAR`` / ``${VAR}`` expanded, so secrets stay in the environment."""
    if not isinstance(value, dict):
        return {}
    return {str(k): os.path.expandvars(str(v)) for k, v in value.items()}


def load_mcp_specs(path: Path) -> list[MCPServerSpec]:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)

    specs: list[MCPServerSpec] = []
    for name, value in raw.get("mcp", {}).items():
        cwd = value.get("cwd")
        cwd_s = str(cwd) if cwd else None
        modes_raw = value.get("modes")
        modes = (
            tuple(dict.fromkeys(normalize_mode(m) for m in modes_raw if str(m).strip()))
            if isinstance(modes_raw, list)
            else DEFAULT_MCP_MODES
        )
        specs.append(
            MCPServerSpec(
                name=name,
                enabled=bool(value.get("enabled", False)),
                command=value.get("command", ""),
                args=list(value.get("args", [])),
                permission=Permission(value.get("permission", Permission.READ_ONLY)),
                description=value.get("description", ""),
                env=_str_dict(value.get("env")),
                cwd=cwd_s,
                modes=modes,
                url=str(value["url"]) if value.get("url") else None,
                headers=_str_dict(value.get("headers")),
                timeout=float(value.get("timeout", 120)),
                startup_timeout=float(value.get("startup_timeout", 30)),
            )
        )
    return specs
