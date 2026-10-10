"""API token for the local HTTP API.

The Host/Origin checks keep web pages out; the token keeps out everything
else that can open a socket to the port: other local users and processes
that cannot read the user's files, and LAN clients when the server binds a
non-loopback address. The agent behind the API writes files and runs
commands, so every endpoint except ``/health`` and the static ``/ui/`` shell
requires it (and ``GET /preview/<token>/…``, which the server exempts: its URL
token is its own credential).

* The token is random, generated once and stored with mode 0600 in
  ``~/.codeagents/api_token`` (``CODEAGENTS_API_TOKEN_FILE`` moves it;
  ``CODEAGENTS_API_TOKEN`` sets it outright, for scripts and tests).
* ``CODEAGENTS_API_TOKEN_DISABLED=1`` turns the check off (tests,
  throwaway setups).
* Clients send ``Authorization: Bearer <token>`` (or ``X-CodeAgents-Token``).
  The web GUI served at ``/ui/`` gets it without user action: the HTML shell
  carries it in ``<meta name="codeagents-api-token">`` and sets an HttpOnly
  ``SameSite=Strict`` cookie — but only for clients on this machine. Media
  URLs that cannot carry a header (``<audio src>`` in an iframe) may pass
  ``?token=`` on GET.
"""

from __future__ import annotations

import hmac
import os
import re
import secrets
from http.cookies import SimpleCookie
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

TOKEN_ENV = "CODEAGENTS_API_TOKEN"
TOKEN_FILE_ENV = "CODEAGENTS_API_TOKEN_FILE"
DISABLED_ENV = "CODEAGENTS_API_TOKEN_DISABLED"
HEADER = "X-CodeAgents-Token"
COOKIE = "codeagents_token"
META_NAME = "codeagents-api-token"

_LOOPBACK_CLIENTS = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})
_TOKEN_QUERY_RE = re.compile(r"([?&]token=)[^&#]*")


def token_disabled() -> bool:
    return os.environ.get(DISABLED_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def token_path() -> Path:
    raw = os.environ.get(TOKEN_FILE_ENV, "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".codeagents" / "api_token"


def _read_token(path: Path) -> str | None:
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value or None


def load_or_create_token(path: Path | None = None) -> str:
    """The API token: ``CODEAGENTS_API_TOKEN``, else the token file (created once)."""
    explicit = os.environ.get(TOKEN_ENV, "").strip()
    if explicit:
        return explicit
    path = path or token_path()
    existing = _read_token(path)
    if existing:
        try:
            if path.stat().st_mode & 0o077:
                os.chmod(path, 0o600)
        except OSError:
            pass
        return existing
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    token = secrets.token_urlsafe(32)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        # Another process won the race (or left an empty file).
        existing = _read_token(path)
        if existing:
            return existing
        fd = os.open(path, os.O_WRONLY | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(token + "\n")
    return token


def server_token() -> str | None:
    """Token the server enforces, or None when disabled."""
    if token_disabled():
        return None
    return load_or_create_token()


def is_public_path(path: str) -> bool:
    route = urlsplit(path).path
    return route == "/health" or route == "/ui" or route.startswith("/ui/")


def is_loopback_client(address: str) -> bool:
    return address in _LOOPBACK_CLIENTS


def presented_token(headers: object, path: str, method: str) -> str | None:
    """The token a request carries, if any (header, cookie, or GET ``?token=``)."""
    get = getattr(headers, "get", None)
    if get is None:
        return None
    auth = str(get("Authorization") or "").strip()
    if auth[:7].lower() == "bearer ":
        return auth[7:].strip() or None
    header = str(get(HEADER) or "").strip()
    if header:
        return header
    cookie_raw = str(get("Cookie") or "")
    if cookie_raw:
        try:
            cookie = SimpleCookie()
            cookie.load(cookie_raw)
            if COOKIE in cookie and cookie[COOKIE].value:
                return cookie[COOKIE].value
        except Exception:
            pass
    if method == "GET":
        values = parse_qs(urlsplit(path).query).get("token")
        if values and values[0]:
            return values[0]
    return None


def token_matches(expected: str, given: str | None) -> bool:
    return bool(given) and hmac.compare_digest(expected.encode(), str(given).encode())


def redact_token(path: str) -> str:
    """``path`` with any ``token=`` query value hidden (for request logs)."""
    return _TOKEN_QUERY_RE.sub(r"\1<redacted>", path)


def cookie_header(token: str) -> str:
    return f"{COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict"


def inject_meta(html: bytes, token: str) -> bytes:
    """Put ``<meta name="codeagents-api-token">`` at the top of ``<head>``."""
    tag = f'<meta name="{META_NAME}" content="{token}">'.encode()
    match = re.search(rb"<head[^>]*>", html, re.IGNORECASE)
    if match is None:
        return tag + html
    return html[: match.end()] + tag + html[match.end() :]


__all__ = [
    "COOKIE",
    "DISABLED_ENV",
    "HEADER",
    "META_NAME",
    "TOKEN_ENV",
    "TOKEN_FILE_ENV",
    "cookie_header",
    "inject_meta",
    "is_loopback_client",
    "is_public_path",
    "load_or_create_token",
    "presented_token",
    "redact_token",
    "server_token",
    "token_disabled",
    "token_matches",
    "token_path",
]
