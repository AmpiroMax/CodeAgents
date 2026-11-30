from __future__ import annotations

import json
import time
import threading
import tomllib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse


PermissionLevel = Literal["minimal", "default", "full_access"]


class LivePermissions:
    """One run's policy and the tool currently waiting for a decision."""

    def __init__(self, level: PermissionLevel) -> None:
        self.level = level
        self._lock = threading.Lock()
        self._pending: Callable[[], None] | None = None

    def set(self, level: PermissionLevel) -> None:
        with self._lock:
            self.level = level
            if level == "full_access" and self._pending:
                self._pending()

    @contextmanager
    def pending(self, reconsider: Callable[[], None]) -> Iterator[None]:
        with self._lock:
            self._pending = reconsider
            if self.level == "full_access":
                reconsider()
        try:
            yield
        finally:
            with self._lock:
                self._pending = None


class Permission(StrEnum):
    READ_ONLY = "read_only"
    PROPOSE = "propose"
    WORKSPACE_WRITE = "workspace_write"
    SHELL_SAFE = "shell_safe"
    SHELL_DANGEROUS = "shell_dangerous"
    NETWORK = "network"


class NetworkMode(StrEnum):
    ALWAYS = "always"
    ASK = "ask"
    NEVER = "never"


@dataclass(frozen=True)
class NetworkPolicy:
    """What NETWORK tools (web_search, web_fetch, read_pdf URLs, ...) may do.

    ``mode`` decides for hosts outside ``allow_domains``: run (``always``),
    ask the user (``ask``) or refuse (``never``). Hosts in ``allow_domains``
    (and their subdomains) always run. ``block_private`` keeps the SSRF guard
    on: no localhost / private / link-local / metadata addresses.
    """

    mode: NetworkMode = NetworkMode.ALWAYS
    allow_domains: tuple[str, ...] = ()
    block_private: bool = True

    def host_allowlisted(self, host: str | None) -> bool:
        if not host:
            return False
        host = host.lower().rstrip(".")
        return any(host == d or host.endswith("." + d) for d in self.allow_domains)

    def decide(self, host: str | None) -> str:
        """``"allow"``, ``"ask"`` or ``"deny"`` for a request to ``host``.

        ``host`` is None for tools whose endpoint the model does not pick
        (web_search, paper_search); they follow ``mode`` alone.
        """
        if self.host_allowlisted(host):
            return "allow"
        if self.mode == NetworkMode.NEVER:
            return "deny"
        if self.mode == NetworkMode.ASK:
            return "ask"
        return "allow"


@dataclass(frozen=True)
class SandboxSettings:
    """``[sandbox]``: run agent bash under macOS ``sandbox-exec``."""

    bash: bool = True
    # Extra writable directories on top of the workspace, temp and caches.
    extra_writable: tuple[str, ...] = field(default_factory=tuple)


class PermissionPolicy:
    def __init__(
        self,
        *,
        allow_workspace_write: bool | Literal["routine"] = True,
        allow_network: bool = True,
        allow_shell_dangerous: bool = False,
        allow_shell_inspection: bool = False,
        network: NetworkPolicy | None = None,
        sandbox: SandboxSettings | None = None,
    ) -> None:
        self.allow_workspace_write = allow_workspace_write
        self.allow_network = allow_network
        self.allow_shell_dangerous = allow_shell_dangerous
        self.allow_shell_inspection = allow_shell_inspection
        network = network or NetworkPolicy()
        # ``allow_network = false`` (the legacy switch) means at least "ask".
        if not allow_network and network.mode == NetworkMode.ALWAYS:
            network = replace(network, mode=NetworkMode.ASK)
        self.network = network
        self.sandbox = sandbox or SandboxSettings()

    def requires_confirmation(self, permission: Permission) -> bool:
        if permission in {Permission.READ_ONLY, Permission.PROPOSE, Permission.SHELL_SAFE}:
            return False
        if permission == Permission.WORKSPACE_WRITE:
            return self.allow_workspace_write is not True
        if permission == Permission.NETWORK:
            return self.network.mode == NetworkMode.ASK
        if permission == Permission.SHELL_DANGEROUS:
            return not self.allow_shell_dangerous
        return True


def _str_list(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return ()
    return tuple(str(item).strip() for item in value if str(item).strip())


def _domain(value: str) -> str:
    raw = value.strip().lower()
    host = urlparse(raw).hostname if "://" in raw else raw.split("/", 1)[0]
    return (host or "").lstrip("*.").rstrip(".")


def load_permission_policy(path: Path) -> PermissionPolicy:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    permissions = raw.get("permissions", {})
    allow_network = bool(permissions.get("allow_network", True))
    network_raw = raw.get("network", {}) if isinstance(raw.get("network"), dict) else {}
    mode_raw = str(network_raw.get("policy") or "").strip().lower()
    try:
        mode = NetworkMode(mode_raw) if mode_raw else (
            NetworkMode.ALWAYS if allow_network else NetworkMode.ASK
        )
    except ValueError as exc:
        raise ValueError(
            f"{path}: [network] policy must be always, ask or never (got {mode_raw!r})"
        ) from exc
    network = NetworkPolicy(
        mode=mode,
        allow_domains=tuple(
            d for d in (_domain(item) for item in _str_list(network_raw.get("allow_domains"))) if d
        ),
        block_private=bool(network_raw.get("block_private_addresses", True)),
    )
    sandbox_raw = raw.get("sandbox", {}) if isinstance(raw.get("sandbox"), dict) else {}
    sandbox = SandboxSettings(
        bash=bool(sandbox_raw.get("bash", True)),
        extra_writable=_str_list(sandbox_raw.get("extra_writable")),
    )
    workspace_write = permissions.get("allow_workspace_write", True)
    if not isinstance(workspace_write, bool) and workspace_write != "routine":
        raise ValueError(f"{path}: allow_workspace_write must be true, false or 'routine'")
    return PermissionPolicy(
        allow_workspace_write=workspace_write,
        allow_network=allow_network,
        allow_shell_dangerous=bool(permissions.get("allow_shell_dangerous", False)),
        allow_shell_inspection=bool(permissions.get("allow_shell_inspection", False)),
        network=network,
        sandbox=sandbox,
    )


def default_policy_path() -> Path:
    return Path(__file__).resolve().parents[3] / "registry" / "permissions.toml"


_DEFAULT_POLICY_CACHE: dict[str, Any] = {}


def load_default_policy() -> PermissionPolicy:
    """``registry/permissions.toml``, reloaded when the file changes.

    For tool code that has no :class:`AgentCore` at hand (the SSRF guard,
    the bash sandbox). A missing or broken file gives the defaults.
    """
    path = default_policy_path()
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return PermissionPolicy()
    if _DEFAULT_POLICY_CACHE.get("mtime") != mtime:
        try:
            policy = load_permission_policy(path)
        except (OSError, ValueError, tomllib.TOMLDecodeError):
            policy = PermissionPolicy()
        _DEFAULT_POLICY_CACHE.update(mtime=mtime, policy=policy)
    return _DEFAULT_POLICY_CACHE["policy"]


_URL_TOOLS = frozenset({"web_fetch"})


def network_target(tool_name: str, arguments: dict[str, Any]) -> tuple[bool, str | None]:
    """``(goes_online, host)`` for a NETWORK tool call.

    ``host`` is the server the model picked (web_fetch / read_pdf of a
    URL); None for tools with fixed endpoints (web_search, paper_search).
    ``read_pdf`` of a local path does not go online at all.
    """
    if tool_name in _URL_TOOLS:
        url = arguments.get("url")
        host = urlparse(url.strip()).hostname if isinstance(url, str) else None
        return True, host
    if tool_name == "read_pdf":
        src = arguments.get("url") or arguments.get("path")
        if not isinstance(src, str) or not src.strip():
            return False, None
        # Exactly read_pdf's own rule: arXiv ids/links become URLs, and a
        # PMCID (bare or in a link) is read from Europe PMC's full-text API.
        from codeagents.tools.pdf import EUROPEPMC_FULLTEXT_URL, normalize_pdf_source, pmcid_of

        if pmcid_of(src):
            return True, urlparse(EUROPEPMC_FULLTEXT_URL).hostname
        parsed = urlparse(normalize_pdf_source(src))
        if parsed.scheme in {"http", "https"}:
            return True, parsed.hostname
        return False, None
    return True, None


def network_targets(tool_name: str, arguments: dict[str, Any]) -> list[str | None]:
    """Destinations subject to policy; a local-only call has none."""
    online, first = network_target(tool_name, arguments)
    if not online:
        return []
    extra = arguments.get("additional_urls")
    if tool_name != "web_fetch" or not isinstance(extra, list):
        return [first]
    hosts = [network_target(tool_name, {"url": url})[1] for url in extra]
    return list(dict.fromkeys([first, *hosts]))


@dataclass(frozen=True)
class ApprovalRecord:
    tool_name: str
    permission: str
    workspace: str
    granted_at: float


class WorkspaceApprovalStore:
    """Workspace-scoped persistent approvals for confirmation-gated tools."""

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()
        self.path = self.workspace_root / ".codeagents" / "approvals.json"

    def is_tool_approved(self, tool_name: str, permission: Permission) -> bool:
        raw = self._load()
        entry = raw.get("tools", {}).get(tool_name)
        if not isinstance(entry, dict):
            return False
        return (
            entry.get("permission") == permission.value
            and entry.get("workspace") == str(self.workspace_root)
        )

    def approve_tool(self, tool_name: str, permission: Permission) -> ApprovalRecord:
        raw = self._load()
        tools = raw.setdefault("tools", {})
        record = ApprovalRecord(
            tool_name=tool_name,
            permission=permission.value,
            workspace=str(self.workspace_root),
            granted_at=time.time(),
        )
        tools[tool_name] = {
            "permission": record.permission,
            "workspace": record.workspace,
            "granted_at": record.granted_at,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        return record

    # Shell approvals are keyed on the exact command line (``shell_exact``)
    # or on a pattern the user approved (``shell_patterns``, see
    # :mod:`codeagents.core.command_policy`). The old per-program entries
    # (``shell_commands``: approving ``python3`` allowed any python3 code)
    # are honoured only for read-only programs such as ``ls``.

    def is_shell_command_approved(self, argv: list[str], permission: Permission) -> bool:
        from codeagents.core.command_policy import (
            READ_ONLY_PROGRAMS,
            canonical_command,
            pattern_matches,
            program_name,
        )

        if not argv:
            return False
        raw = self._load()
        if self._granted(raw.get("shell_exact", {}).get(canonical_command(argv)), permission):
            return True
        for pattern, entry in raw.get("shell_patterns", {}).items():
            if self._granted(entry, permission) and pattern_matches(pattern, argv):
                return True
        legacy = raw.get("shell_commands", {}).get(argv[0])
        return (
            "/" not in argv[0]
            and program_name(argv[0]) in READ_ONLY_PROGRAMS
            and self._granted(legacy, permission)
        )

    def approve_shell_command(self, argv: list[str], permission: Permission) -> ApprovalRecord:
        """Remember exactly this command line."""
        from codeagents.core.command_policy import canonical_command

        return self._remember("shell_exact", canonical_command(argv), permission, prefix="shell:")

    def approve_shell_pattern(self, pattern: str, permission: Permission) -> ApprovalRecord:
        """Remember a user-approved pattern such as ``python3 -m pytest *``."""
        from codeagents.core.command_policy import pattern_problem

        problem = pattern_problem(pattern)
        if problem:
            raise ValueError(f"refusing to remember pattern {pattern!r}: {problem}")
        return self._remember("shell_patterns", pattern.strip(), permission, prefix="shell:")

    def is_network_host_approved(self, host: str) -> bool:
        raw = self._load()
        host = host.lower().rstrip(".")
        return self._granted(raw.get("network_hosts", {}).get(host), Permission.NETWORK)

    def approve_network_host(self, host: str) -> ApprovalRecord:
        return self._remember(
            "network_hosts", host.lower().rstrip("."), Permission.NETWORK, prefix="network:"
        )

    def _granted(self, entry: Any, permission: Permission) -> bool:
        return (
            isinstance(entry, dict)
            and entry.get("permission") == permission.value
            and entry.get("workspace") == str(self.workspace_root)
        )

    def _remember(
        self, section: str, key: str, permission: Permission, *, prefix: str
    ) -> ApprovalRecord:
        raw = self._load()
        entries = raw.setdefault(section, {})
        if not isinstance(entries, dict):
            entries = raw[section] = {}
        record = ApprovalRecord(
            tool_name=f"{prefix}{key}",
            permission=permission.value,
            workspace=str(self.workspace_root),
            granted_at=time.time(),
        )
        entries[key] = {
            "permission": record.permission,
            "workspace": record.workspace,
            "granted_at": record.granted_at,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        return record

    def _load(self) -> dict[str, Any]:
        raw: Any = None
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                raw = None
        if not isinstance(raw, dict):
            raw = {}
        for section in _APPROVAL_SECTIONS:
            if not isinstance(raw.get(section), dict):
                raw[section] = {}
        raw.setdefault("version", 1)
        return raw


_APPROVAL_SECTIONS = ("tools", "shell_commands", "shell_exact", "shell_patterns", "network_hosts")
