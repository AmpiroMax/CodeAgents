"""macOS ``sandbox-exec`` jail for the agent's bash tool.

Writes are allowed only in the workspace, temp dirs and package-manager
caches; reads, process spawning and the network stay open, so builds, tests,
``npm install`` and ``git commit`` keep working. Inside the workspace,
``.codeagents/`` (approvals, chats state) and existing ``.git/hooks`` stay
read-only so a command cannot grant itself approvals or plant a hook that
later runs outside the sandbox.

Settings: ``[sandbox] bash`` / ``extra_writable`` in
``registry/permissions.toml``; ``CODEAGENTS_BASH_SANDBOX=0|1`` overrides.
Off macOS (no ``sandbox-exec``) commands run unsandboxed.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from codeagents.core.workspace import Workspace

# Home-relative caches that package managers and toolchains write to.
_HOME_CACHES = (
    ".cache",
    ".npm",
    "Library/Caches",
    ".cargo",
    ".rustup",
    ".conda",
    "miniconda3/pkgs",
    "miniforge3/pkgs",
    "mambaforge/pkgs",
    "anaconda3/pkgs",
    ".yarn",
    ".pnpm-store",
    ".bun/install/cache",
    "go/pkg/mod",
    ".gradle/caches",
    ".m2/repository",
    "Library/Developer/Xcode/DerivedData",
)
_ENV_CACHES = ("TMPDIR", "CONDA_PKGS_DIRS", "PIP_CACHE_DIR", "npm_config_cache", "CARGO_HOME")
_DEVICES = (
    '(literal "/dev/null") (literal "/dev/zero") (literal "/dev/dtracehelper") '
    '(regex #"^/dev/tty") (regex #"^/dev/fd/") (literal "/dev/ptmx")'
)

SANDBOX_HINT = (
    "The command ran in the bash sandbox (writes are allowed only in the workspace, "
    "temp dirs and package caches) and hit 'Operation not permitted' — most likely the "
    "sandbox. If writing outside the workspace is really needed, call bash again with the "
    "same command and sandbox=false; the user will be asked to approve one unsandboxed run."
)


@dataclass(frozen=True)
class BashSandbox:
    writable: tuple[str, ...]
    read_only: tuple[str, ...]

    def profile(self) -> str:
        allow = " ".join(f'(subpath (param "W{i}"))' for i in range(len(self.writable)))
        deny = " ".join(f'(subpath (param "R{i}"))' for i in range(len(self.read_only)))
        lines = [
            "(version 1)",
            "(allow default)",
            "(deny file-write*)",
            f"(allow file-write* {allow} {_DEVICES})",
        ]
        if deny:
            lines.append(f"(deny file-write* {deny})")
        return "\n".join(lines) + "\n"

    def wrap(self, argv: list[str]) -> list[str]:
        params: list[str] = []
        for i, path in enumerate(self.writable):
            params += ["-D", f"W{i}={path}"]
        for i, path in enumerate(self.read_only):
            params += ["-D", f"R{i}={path}"]
        return ["sandbox-exec", *params, "-p", self.profile(), *argv]


def sandbox_enabled() -> bool:
    raw = os.environ.get("CODEAGENTS_BASH_SANDBOX", "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    from codeagents.core.permissions import load_default_policy

    return load_default_policy().sandbox.bash


def sandbox_available() -> bool:
    return sys.platform == "darwin" and shutil.which("sandbox-exec") is not None


def _real(path: Path) -> str | None:
    try:
        return str(path.expanduser().resolve())
    except (OSError, RuntimeError):
        return None


def _git_dirs(root: Path) -> tuple[list[str], list[str]]:
    """Writable git dirs outside the workspace and hooks dirs to protect.

    A worktree's ``.git`` is a file pointing into the main repo, and a
    workspace may sit inside a bigger repo: ``git commit`` writes there.
    """
    writable: list[str] = []
    hooks: list[str] = []
    for directory in (root, *root.parents):
        dot_git = directory / ".git"
        if dot_git.is_dir():
            if directory != root:
                writable.append(str(dot_git))
            if (dot_git / "hooks").is_dir():
                hooks.append(str(dot_git / "hooks"))
            break
        if dot_git.is_file():
            try:
                text = dot_git.read_text(encoding="utf-8").strip()
            except OSError:
                break
            if text.startswith("gitdir:"):
                gitdir = (directory / text[len("gitdir:") :].strip()).resolve()
                writable.append(str(gitdir))
                common = gitdir
                try:
                    common_rel = (gitdir / "commondir").read_text(encoding="utf-8").strip()
                    common = (gitdir / common_rel).resolve()
                    writable.append(str(common))
                except OSError:
                    pass
                if (common / "hooks").is_dir():
                    hooks.append(str(common / "hooks"))
            break
    return writable, hooks


def build_sandbox(workspace: Workspace) -> BashSandbox | None:
    """The sandbox for ``workspace``'s bash commands, or None when off."""
    if not sandbox_enabled() or not sandbox_available():
        return None
    from codeagents.core.permissions import load_default_policy

    root = workspace.root.resolve()
    home = Path.home()
    candidates: list[str | None] = [str(root), "/private/tmp", "/private/var/folders"]
    candidates += [_real(home / rel) for rel in _HOME_CACHES]
    for name in _ENV_CACHES:
        for part in os.environ.get(name, "").split(os.pathsep):
            if part.strip():
                candidates.append(_real(Path(part.strip())))
    candidates += [_real(Path(p)) for p in load_default_policy().sandbox.extra_writable]
    git_writable, hooks = _git_dirs(root)
    candidates += git_writable
    writable: list[str] = []
    for item in candidates:
        if item and item != "/" and item not in writable:
            writable.append(item)
    read_only = [str(root / ".codeagents"), *hooks]
    return BashSandbox(writable=tuple(writable), read_only=tuple(read_only))


def looks_sandbox_blocked(result: dict[str, object]) -> bool:
    if result.get("exit_code") in (0, None):
        return False
    text = f"{result.get('stderr', '')}\n{result.get('stdout', '')}"
    return "Operation not permitted" in text or ("sandbox" in text.lower() and "deny" in text.lower())


__all__ = [
    "SANDBOX_HINT",
    "BashSandbox",
    "build_sandbox",
    "looks_sandbox_blocked",
    "sandbox_available",
    "sandbox_enabled",
]
