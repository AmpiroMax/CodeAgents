"""Polite HTTP for the news pipeline.

* one ``httpx.Client`` with a descriptive User-Agent and timeouts;
* a per-host minimum interval between requests (``host_delay``; GDELT asks
  for one request per 5 s), shared by all worker threads;
* conditional GET helpers (ETag / Last-Modified → 304);
* :func:`fetch_text` — download a page (SSRF-guarded: article URLs come from
  third-party feeds) and extract the article text locally with trafilatura.

``fetch_text`` is the single seam for article extraction so it can later
delegate to the shared web reader (``tools.web.fetch_text``) once that lands.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable
from urllib.parse import urljoin, urlsplit

import httpx

from codeagents.tools import netguard

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36 CodeAgents-News/1.0"
)
DEFAULT_TIMEOUT = 20.0
MAX_PAGE_BYTES = 5_000_000
MAX_REDIRECTS = 5

# Hosts that publish their own rate limits / are APIs meant for polling.
HOST_DELAYS: dict[str, float] = {
    "api.gdeltproject.org": 5.0,
    "hacker-news.firebaseio.com": 0.0,
}


class PoliteClient:
    def __init__(
        self,
        *,
        host_delay: float = 1.0,
        host_delays: dict[str, float] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.host_delay = host_delay
        self.host_delays = {**HOST_DELAYS, **(host_delays or {})}
        self._sleep = sleep
        self._next: dict[str, float] = {}
        self._lock = threading.Lock()
        # A self-hosted RSSHub on this machine bypasses HTTP(S)_PROXY.
        local = {f"all://{host}": httpx.HTTPTransport() for host in ("127.0.0.1", "localhost")}
        self.client = httpx.Client(
            headers={
                "User-Agent": USER_AGENT,
                "Accept-Language": "ru,en;q=0.8",
            },
            timeout=timeout,
            follow_redirects=True,
            transport=transport,
            mounts=None if transport is not None else local,
        )
        # Without it, EU visitors are bounced to consent.google.com and Google
        # News links cannot be resolved ("reject all" choice, no tracking).
        self.client.cookies.set("SOCS", "CAI", domain=".google.com")

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "PoliteClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _wait_turn(self, url: str) -> None:
        host = (urlsplit(url).hostname or "").lower()
        delay = self.host_delays.get(host, self.host_delay)
        if delay <= 0:
            return
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next.get(host, 0.0))
            self._next[host] = start + delay
        if start > now:
            self._sleep(start - now)

    def get(self, url: str, *, headers: dict[str, str] | None = None, **kw: Any) -> httpx.Response:
        self._wait_turn(url)
        return self.client.get(url, headers=headers, **kw)

    def post(self, url: str, **kw: Any) -> httpx.Response:
        self._wait_turn(url)
        return self.client.post(url, **kw)

    def conditional_get(
        self, url: str, *, etag: str | None = None, last_modified: str | None = None
    ) -> httpx.Response:
        headers: dict[str, str] = {}
        if etag:
            headers["If-None-Match"] = etag
        if last_modified:
            headers["If-Modified-Since"] = last_modified
        return self.get(url, headers=headers)


def extract_text(html: str, *, url: str | None = None) -> str:
    """Main article text of ``html`` (empty when trafilatura finds none)."""
    try:
        import trafilatura
    except ImportError:  # pragma: no cover - optional dependency
        return ""
    try:
        text = trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            include_tables=False,
            favor_precision=True,
            deduplicate=True,
        )
    except Exception:
        return ""
    return (text or "").strip()


def fetch_text(url: str, *, client: PoliteClient) -> tuple[str, str]:
    """Download ``url`` → ``(final_url, article_text)``; raises on HTTP errors.

    Article URLs come from third-party feeds, so each hop (redirects are
    followed here) must pass the SSRF guard: no localhost, LAN or cloud
    metadata targets (:func:`codeagents.tools.netguard.check_url`).
    """
    current = url
    for _hop in range(MAX_REDIRECTS + 1):
        netguard.check_url(current)
        response = client.get(current, follow_redirects=False)
        location = response.headers.get("location")
        if not (response.is_redirect and location):
            break
        current = urljoin(str(response.url), location)
    else:
        raise httpx.TooManyRedirects(f"more than {MAX_REDIRECTS} redirects: {url}")
    response.raise_for_status()
    ctype = response.headers.get("content-type", "")
    if ctype and "html" not in ctype and "xml" not in ctype:
        return str(response.url), ""
    raw = response.content[:MAX_PAGE_BYTES]
    html = raw.decode(response.encoding or "utf-8", errors="replace")
    return str(response.url), extract_text(html, url=str(response.url))


__all__ = ["HOST_DELAYS", "PoliteClient", "USER_AGENT", "extract_text", "fetch_text"]
