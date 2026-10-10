"""Move plaintext keys from ``config/local.toml`` into the macOS Keychain.

``codeagents secrets migrate`` finds secret-looking values (``api_key``,
``client_secret``, ``auth_key``, ``*_token`` …), stores each one as a
generic-password item (service ``codeagents``, account ``<table>.<key>``)
and rewrites the value in place as ``keychain:codeagents/<table>.<key>``,
which every config reader resolves at request time.

The file is rewritten line by line so comments and layout survive. A value
is only replaced after the Keychain item was written *and* read back
unchanged; anything the rewriter cannot place (multi-line strings, inline
tables) is reported and left alone. No backup is written — it would be a
second plaintext copy of the keys.
"""

from __future__ import annotations

import os
import re
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from codeagents.core.secrets import (
    clear_secret_cache,
    keychain_ref,
    parse_keychain_ref,
    read_keychain_secret,
    write_keychain_secret,
)

DEFAULT_SERVICE = "codeagents"

_SECRET_KEY_RE = re.compile(
    r"(?:^|_)(?:api_key|apikey|key|secret|token|password|passwd|credentials)$"
)
# Keys that match the pattern above but hold no secret.
_NOT_SECRET_KEYS = frozenset({"auth", "key_id", "folder_id", "client_id"})
_PLACEHOLDERS = frozenset({"", "...", "changeme", "your-key-here", "xxx"})

_TABLE_RE = re.compile(r"^\s*\[\s*([^\[\]]+?)\s*\]\s*(?:#.*)?$")
_ARRAY_TABLE_RE = re.compile(r"^\s*\[\[")
_KEY_LINE_RE = re.compile(
    r"""^(?P<head>\s*(?P<key>[A-Za-z0-9_-]+|"[^"]*")\s*=\s*)"""
    r"""(?P<value>"(?:[^"\\]|\\.)*"|'[^']*')(?P<tail>\s*(?:#.*)?)$"""
)


@dataclass
class SecretEntry:
    table: str
    key: str
    value: str = field(repr=False)

    @property
    def account(self) -> str:
        return f"{self.table}.{self.key}" if self.table else self.key


@dataclass
class MigrationReport:
    path: Path
    planned: list[SecretEntry] = field(default_factory=list)
    migrated: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    already_refs: list[str] = field(default_factory=list)
    insecure_tls: list[str] = field(default_factory=list)


def is_secret_key(key: str) -> bool:
    lowered = key.lower()
    if lowered in _NOT_SECRET_KEYS:
        return False
    return bool(_SECRET_KEY_RE.search(lowered))


def find_secrets(raw: dict[str, Any], prefix: str = "") -> tuple[list[SecretEntry], list[str]]:
    """Secret entries to migrate and the accounts already stored as refs."""
    found: list[SecretEntry] = []
    refs: list[str] = []
    for key, value in raw.items():
        if isinstance(value, dict):
            sub_found, sub_refs = find_secrets(value, f"{prefix}.{key}" if prefix else key)
            found.extend(sub_found)
            refs.extend(sub_refs)
            continue
        if not isinstance(value, str) or not is_secret_key(key):
            continue
        name = f"{prefix}.{key}" if prefix else key
        if parse_keychain_ref(value):
            refs.append(name)
        elif value.strip().lower() not in _PLACEHOLDERS:
            found.append(SecretEntry(table=prefix, key=key, value=value))
    return found, refs


def find_insecure_tls(raw: dict[str, Any], prefix: str = "") -> list[str]:
    out: list[str] = []
    for key, value in raw.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out.extend(find_insecure_tls(value, name))
        elif key.lower() in {"verify_ssl", "verify_ssl_certs", "verify_tls"} and value is False:
            out.append(name)
    return out


def rewrite_values(text: str, replacements: dict[tuple[str, str], str]) -> tuple[str, set[tuple[str, str]]]:
    """Replace ``key = "..."`` lines inside ``[table]`` headers.

    Returns the new text and the ``(table, key)`` pairs that were replaced.
    """
    table = ""
    done: set[tuple[str, str]] = set()
    lines = text.splitlines(keepends=True)
    for idx, line in enumerate(lines):
        body = line.rstrip("\r\n")
        newline = line[len(body) :]
        if _ARRAY_TABLE_RE.match(body):
            table = "\0array"  # never rewrite inside [[array]] tables
            continue
        header = _TABLE_RE.match(body)
        if header:
            table = ".".join(part.strip().strip('"') for part in header.group(1).split("."))
            continue
        m = _KEY_LINE_RE.match(body)
        if not m:
            continue
        key = m.group("key").strip('"')
        target = (table, key)
        if target not in replacements or target in done:
            continue
        lines[idx] = f'{m.group("head")}"{replacements[target]}"{m.group("tail")}{newline}'
        done.add(target)
    return "".join(lines), done


def _atomic_write(path: Path, text: str) -> None:
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o600
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def migrate_secrets(
    path: Path,
    *,
    service: str = DEFAULT_SERVICE,
    dry_run: bool = False,
    write_secret: Callable[[str, str, str], bool] = write_keychain_secret,
    read_secret: Callable[[str, str | None], str | None] = read_keychain_secret,
) -> MigrationReport:
    report = MigrationReport(path=path)
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    text = path.read_text(encoding="utf-8")
    raw = tomllib.loads(text)
    report.planned, report.already_refs = find_secrets(raw)
    report.insecure_tls = find_insecure_tls(raw)
    if dry_run or not report.planned:
        return report

    # Only values the line rewriter can place are moved to the Keychain.
    probe = {(e.table, e.key): "x" for e in report.planned}
    _text, placeable = rewrite_values(text, probe)
    replacements: dict[tuple[str, str], str] = {}
    for entry in report.planned:
        target = (entry.table, entry.key)
        if target not in placeable:
            report.failed.append((entry.account, "value is not a one-line string; edit it by hand"))
            continue
        try:
            stored = write_secret(service, entry.account, entry.value)
        except ValueError as exc:
            report.failed.append((entry.account, str(exc)))
            continue
        clear_secret_cache()
        if not stored or read_secret(service, entry.account) != entry.value:
            report.failed.append((entry.account, "Keychain write failed or did not read back"))
            continue
        replacements[target] = keychain_ref(service, entry.account)
    if replacements:
        new_text, done = rewrite_values(text, replacements)
        tomllib.loads(new_text)  # never leave a broken config behind
        _atomic_write(path, new_text)
        report.migrated = [f"{t}.{k}" if t else k for t, k in sorted(done)]
    return report


__all__ = [
    "DEFAULT_SERVICE",
    "MigrationReport",
    "SecretEntry",
    "find_insecure_tls",
    "find_secrets",
    "is_secret_key",
    "migrate_secrets",
    "rewrite_values",
]
