"""API-key lookup for inference providers (env vars and the macOS Keychain).

Secrets are resolved lazily, at request time, and never logged: callers get
the value back and put it straight into a request header. Keychain reads go
through ``security find-generic-password -w`` and are cached per process so
a streaming chat does not spawn a subprocess per request.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

# A failed lookup is retried after this many seconds, so a key added to the
# Keychain while the server runs is picked up without a restart.
_NEGATIVE_TTL_SECONDS = 60.0

_cache: dict[tuple[str, str], tuple[str | None, float]] = {}
_lock = threading.Lock()


def read_keychain_secret(service: str, account: str | None = None) -> str | None:
    """Return the generic-password secret for ``service``/``account`` or None.

    Equivalent to ``security find-generic-password -s <service> -a <account> -w``.
    Returns None off macOS, when the item is missing, or when access is denied.
    """
    if not service:
        return None
    key = (service, account or "")
    now = time.monotonic()
    with _lock:
        hit = _cache.get(key)
        if hit is not None:
            value, stamp = hit
            if value is not None or now - stamp < _NEGATIVE_TTL_SECONDS:
                return value
    value = _security_lookup(service, account)
    with _lock:
        _cache[key] = (value, now)
    return value


def _security_lookup(service: str, account: str | None) -> str | None:
    if sys.platform != "darwin":
        return None
    command = ["security", "find-generic-password", "-s", service]
    if account:
        command += ["-a", account]
    command.append("-w")
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    value = completed.stdout.strip()
    return value or None


def read_env_secret(name: str | None) -> str | None:
    if not name:
        return None
    value = os.environ.get(name, "").strip()
    return value or None


# A config value ``keychain:<service>/<account>`` (or ``keychain:<service>``)
# names a Keychain item instead of holding the secret itself.
KEYCHAIN_REF_PREFIX = "keychain:"


def parse_keychain_ref(value: object) -> tuple[str, str | None] | None:
    """``(service, account)`` for a ``keychain:`` reference, else None.

    The account is everything after the first ``/``; it is optional.
    """
    if not isinstance(value, str) or not value.startswith(KEYCHAIN_REF_PREFIX):
        return None
    body = value[len(KEYCHAIN_REF_PREFIX) :].strip()
    service, _, account = body.partition("/")
    service, account = service.strip(), account.strip()
    if not service:
        return None
    return service, account or None


def keychain_ref(service: str, account: str | None = None) -> str:
    return f"{KEYCHAIN_REF_PREFIX}{service}/{account}" if account else f"{KEYCHAIN_REF_PREFIX}{service}"


def resolve_secret_ref(value: str | None) -> str | None:
    """Return ``value``, or the Keychain secret it references.

    A reference whose item is missing (or off macOS) resolves to None, so
    callers fall back to their other sources (env vars) instead of sending
    the literal ``keychain:...`` string as a key.
    """
    ref = parse_keychain_ref(value)
    if ref is None:
        return value
    return read_keychain_secret(*ref)


def write_keychain_secret(service: str, account: str, secret: str) -> bool:
    """Create or update a generic-password item; True on success.

    The secret goes to ``security -i`` on stdin, not on the command line, so
    it never shows up in ``ps``.
    """
    if sys.platform != "darwin" or not service or not account:
        return False
    if any(ch in value for value in (service, account, secret) for ch in '"\\\n\r'):
        raise ValueError("secret, service and account must not contain quotes, backslashes or newlines")
    command = f'add-generic-password -U -s "{service}" -a "{account}" -w "{secret}"\n'
    try:
        completed = subprocess.run(
            ["security", "-i"],
            input=command,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    with _lock:
        _cache.pop((service, account), None)
    return completed.returncode == 0


def clear_secret_cache() -> None:
    with _lock:
        _cache.clear()


__all__ = [
    "KEYCHAIN_REF_PREFIX",
    "clear_secret_cache",
    "keychain_ref",
    "parse_keychain_ref",
    "read_env_secret",
    "read_keychain_secret",
    "resolve_secret_ref",
    "write_keychain_secret",
]
