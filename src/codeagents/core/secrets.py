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


def clear_secret_cache() -> None:
    with _lock:
        _cache.clear()


__all__ = ["clear_secret_cache", "read_env_secret", "read_keychain_secret"]
