"""SSRF guard for URLs the model picks (web_fetch, curl, read_pdf).

A prompt-injected page must not turn the agent into a proxy for the user's
machine or LAN: localhost services, the router, ``169.254.169.254`` cloud
metadata. So a model-supplied URL must

* use ``http``/``https`` (no ``file://``, ``ftp://``, ``data:``, …);
* not name ``localhost`` and not resolve to a loopback, private, link-local,
  CGNAT, multicast or otherwise non-global address — checked for *every*
  address the name resolves to (``2130706433`` and ``0x7f.1`` are 127.0.0.1
  too);
* keep satisfying both on each redirect hop.

The check runs again at connect time on the socket's real peer address, so a
DNS answer that changes between check and connect (rebinding) is caught too.
With an HTTP(S) proxy configured the peer is the proxy, which resolves the
name itself; then only the up-front check applies.

Configuration: ``[network] block_private_addresses`` in
``registry/permissions.toml`` (default true), or
``CODEAGENTS_ALLOW_PRIVATE_URLS=1`` to allow LAN/localhost targets.

Use :func:`check_url` before fetching, and do the fetch either through
:func:`open_url` / ``_http_request_bytes`` inside :func:`public_only`
(urllib), or with :func:`httpx_event_hooks` (httpx).
"""

from __future__ import annotations

import contextlib
import contextvars
import http.client
import ipaddress
import os
import socket
import ssl
import urllib.parse
import urllib.request
from typing import Any, Iterator

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_BLOCKED_NAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"})
# Well-known NAT64 prefix: the low 32 bits are an IPv4 address.
_NAT64 = ipaddress.ip_network("64:ff9b::/96")

_PUBLIC_ONLY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "codeagents_public_only", default=False
)


class BlockedURLError(ValueError):
    """The URL points somewhere the agent may not fetch."""


def private_addresses_allowed() -> bool:
    if os.environ.get("CODEAGENTS_ALLOW_PRIVATE_URLS", "").strip().lower() in {"1", "true", "yes"}:
        return True
    from codeagents.core.permissions import load_default_policy

    return not load_default_policy().network.block_private


def _getaddrinfo(host: str, port: int | None) -> list[str]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos]


def blocked_ip_reason(address: str) -> str | None:
    """Why connecting to ``address`` is refused, or None for a public address."""
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return f"unparsable address {address!r}"
    if isinstance(ip, ipaddress.IPv6Address):
        embedded = ip.ipv4_mapped or ip.sixtofour
        if embedded is None and ip in _NAT64:
            embedded = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if embedded is not None:
            return blocked_ip_reason(str(embedded))
    if ip.is_loopback:
        return "a loopback address"
    if ip.is_link_local:
        return "a link-local address (cloud metadata lives here)"
    if ip.is_private:
        return "a private network address"
    if ip.is_multicast or ip.is_unspecified or ip.is_reserved or not ip.is_global:
        return "a non-public address"
    return None


def _proxied(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    proxies = urllib.request.getproxies()
    if not proxies.get(parsed.scheme):
        return False
    return not urllib.request.proxy_bypass(parsed.hostname or "")


def check_url(url: str, *, allow_private: bool | None = None) -> None:
    """Raise :class:`BlockedURLError` unless ``url`` is a public http(s) URL."""
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError as exc:
        raise BlockedURLError(f"invalid URL: {exc}") from exc
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        raise BlockedURLError(
            f"blocked URL scheme {parsed.scheme or '(none)'!r}: only http(s) URLs can be fetched"
        )
    host = (parsed.hostname or "").rstrip(".")
    if not host:
        raise BlockedURLError("URL has no host")
    if allow_private is None:
        allow_private = private_addresses_allowed()
    if allow_private:
        return
    if host in _BLOCKED_NAMES or host.endswith(".localhost"):
        raise BlockedURLError(f"blocked URL: {host} is this machine (SSRF guard)")
    try:
        port = parsed.port
    except ValueError as exc:
        raise BlockedURLError(f"invalid port in URL: {exc}") from exc
    try:
        addresses = _getaddrinfo(host, port)
    except (socket.gaierror, UnicodeError, OSError):
        # Unresolvable here: the connection fails anyway, or a proxy resolves
        # it — the connect-time peer check still applies without a proxy.
        return
    for address in addresses:
        reason = blocked_ip_reason(address)
        if reason:
            raise BlockedURLError(
                f"blocked URL: {host} resolves to {address}, {reason} (SSRF guard). "
                "Only public internet addresses can be fetched."
            )


# ── urllib: connect-time peer check and redirect re-check ─────────────


def _guarded_create_connection(*args: Any, **kwargs: Any) -> socket.socket:
    sock = socket.create_connection(*args, **kwargs)
    try:
        peer = sock.getpeername()[0]
    except OSError:
        return sock
    reason = blocked_ip_reason(str(peer))
    if reason:
        sock.close()
        raise BlockedURLError(f"blocked connection to {peer}, {reason} (SSRF guard)")
    return sock


class _GuardedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, *args: Any, check_peer: bool = True, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if check_peer:
            self._create_connection = _guarded_create_connection


class _GuardedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, *args: Any, check_peer: bool = True, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if check_peer:
            self._create_connection = _guarded_create_connection


def _request_proxied(req: urllib.request.Request) -> bool:
    return bool(getattr(req, "_tunnel_host", None)) or req.has_proxy()


class _GuardedHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(_GuardedHTTPConnection, req, check_peer=not _request_proxied(req))


class _GuardedHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(
            _GuardedHTTPSConnection,
            req,
            context=self._context,
            check_peer=not _request_proxied(req),
        )


class _GuardedRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        check_url(urllib.parse.urljoin(req.full_url, newurl), allow_private=False)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def build_opener(context: ssl.SSLContext | None = None) -> urllib.request.OpenerDirector:
    """An opener with only http(s) handlers, peer checks and redirect checks."""
    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.ProxyHandler(),
        urllib.request.UnknownHandler(),
        _GuardedHTTPHandler(),
        _GuardedHTTPSHandler(context=context),
        urllib.request.HTTPDefaultErrorHandler(),
        _GuardedRedirectHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(handler)
    return opener


def open_url(
    request: urllib.request.Request | str,
    *,
    timeout: float,
    context: ssl.SSLContext | None = None,
) -> Any:
    url = request.full_url if isinstance(request, urllib.request.Request) else request
    check_url(url, allow_private=False)
    return build_opener(context).open(request, timeout=timeout)


@contextlib.contextmanager
def public_only() -> Iterator[None]:
    """Within this block ``web._http_request_bytes`` fetches via :func:`open_url`.

    Wrap only fetches of model-chosen URLs — never calls to configured
    service endpoints (a local SearXNG, Ollama), which may well be local.
    Does nothing when private addresses are allowed by config.
    """
    token = _PUBLIC_ONLY.set(not private_addresses_allowed())
    try:
        yield
    finally:
        _PUBLIC_ONLY.reset(token)


def public_only_active() -> bool:
    return _PUBLIC_ONLY.get()


# ── httpx ─────────────────────────────────────────────────────────────


def httpx_event_hooks() -> dict[str, list[Any]]:
    """``event_hooks`` for an ``httpx.Client`` fetching a model-chosen URL.

    The request hook runs for every hop of a redirect chain; the response
    hook checks the connected peer before the body is read.
    """
    if private_addresses_allowed():
        return {}

    def on_request(request: Any) -> None:
        check_url(str(request.url), allow_private=False)

    def on_response(response: Any) -> None:
        url = str(response.request.url)
        if _proxied(url):
            return
        stream = response.extensions.get("network_stream")
        if stream is None:
            return
        try:
            peer = stream.get_extra_info("server_addr")
        except Exception:
            return
        if not peer:
            return
        reason = blocked_ip_reason(str(peer[0]))
        if reason:
            response.close()
            raise BlockedURLError(f"blocked connection to {peer[0]}, {reason} (SSRF guard)")

    return {"request": [on_request], "response": [on_response]}


__all__ = [
    "BlockedURLError",
    "blocked_ip_reason",
    "build_opener",
    "check_url",
    "httpx_event_hooks",
    "open_url",
    "private_addresses_allowed",
    "public_only",
    "public_only_active",
]
