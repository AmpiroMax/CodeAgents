"""Web fetching, search, and HTML→Markdown helpers.

All providers (SearXNG, Brave, Ollama Cloud, Yandex, Tavily, Jina, GigaChat,
Rambler proxy), the SQLite-backed cache, and HTTP utilities live here.

Local first: ``web_fetch`` downloads pages itself and extracts the main text
with trafilatura; cloud readers (Jina, Ollama) only see a URL when the page
needs JavaScript or the download fails (``[web] cloud_fetch = false`` turns
that off). ``web_search`` prefers a local SearXNG (deploy/searxng/).

Python API for other tools: :func:`fetch_text`, :func:`extract_text`,
:func:`search`.
"""

from __future__ import annotations

import base64
import datetime
import email.utils
import gzip
import json
import logging
import os
import re
import sqlite3
import ssl
import threading
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from typing import Any, Callable

from bs4 import BeautifulSoup

from codeagents.core.secrets import resolve_secret_ref
from codeagents.core.workspace import Workspace
from codeagents.tools import netguard


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
_LOCAL_CONFIG_CACHE: dict[str, Any] | None = None
_GIGACHAT_TOKEN_CACHE: dict[str, Any] = {}


def _require_str(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing required string argument: {key}")
    return value


def _require_url(args: dict[str, Any], key: str) -> str:
    url = _require_str(args, key).strip()
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{key} must be an http(s) URL")
    return url


def _looks_like_pdf_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    path = (parsed.path or "").lower()
    if path.endswith(".pdf"):
        return True
    host = (parsed.netloc or "").lower()
    if host.endswith("arxiv.org") and path.startswith("/pdf/"):
        return True
    return False


# ── HTTP primitives ───────────────────────────────────────────────────


def _http_get_text(url: str, *, headers: dict[str, str] | None = None, timeout: int = 30) -> tuple[int, str]:
    status, response_headers, data = _http_request_bytes(url, headers=headers, timeout=timeout)
    return status, _decode_http_body(data, headers=response_headers)


def _http_request_bytes(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout: int = 30,
    verify_ssl_certs: bool = True,
) -> tuple[int, Any, bytes]:
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "User-Agent": "CodeAgents/0.1 (+local-agent)",
            "Accept-Encoding": "gzip, deflate",
            **(headers or {}),
        },
        method=method,
    )
    if not verify_ssl_certs:
        _warn_unverified_tls(url)
    context = None if verify_ssl_certs else ssl._create_unverified_context()
    # Fetching a model-chosen URL: refuse local/private targets on every hop.
    opener = netguard.open_url if netguard.public_only_active() else urllib.request.urlopen
    with opener(request, timeout=timeout, context=context) as response:
        data = response.read()
        return response.status, response.headers, data


_UNVERIFIED_TLS_WARNED: set[str] = set()


def _warn_unverified_tls(url: str) -> None:
    """Log once per host that TLS certificates are not checked for it."""
    host = urllib.parse.urlparse(url).hostname or url
    if host in _UNVERIFIED_TLS_WARNED:
        return
    _UNVERIFIED_TLS_WARNED.add(host)
    logger.warning(
        "TLS certificate verification is OFF for %s (verify_ssl_certs = false in "
        "config/local.toml); traffic to it can be intercepted.",
        host,
    )


def _http_post_text(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout: int = 30,
    verify_ssl_certs: bool = True,
) -> tuple[int, str]:
    status, response_headers, payload = _http_request_bytes(
        url,
        method="POST",
        data=data,
        headers=headers,
        timeout=timeout,
        verify_ssl_certs=verify_ssl_certs,
    )
    return status, _decode_http_body(payload, headers=response_headers)


def _decode_http_body(data: bytes, *, headers: Any) -> str:
    data = _decode_http_bytes(data, headers=headers)
    charset = headers.get_content_charset() if hasattr(headers, "get_content_charset") else None
    return data.decode(charset or "utf-8", errors="replace")


def _decode_http_bytes(data: bytes, *, headers: Any) -> bytes:
    encoding = str(headers.get("Content-Encoding", "")).lower()
    if "gzip" in encoding:
        return gzip.decompress(data)
    elif "deflate" in encoding:
        try:
            return zlib.decompress(data)
        except zlib.error:
            return zlib.decompress(data, -zlib.MAX_WBITS)
    return data


def _http_error_text(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace")
    except Exception:
        body = ""
    return f"HTTP {exc.code} {exc.reason}: {body[:1000]}"


# ── Local config / retries ────────────────────────────────────────────


def _local_config() -> dict[str, Any]:
    global _LOCAL_CONFIG_CACHE
    if _LOCAL_CONFIG_CACHE is not None:
        return _LOCAL_CONFIG_CACHE

    merged: dict[str, Any] = {}
    for path in (
        PROJECT_ROOT / "config" / "local.toml",
        PROJECT_ROOT / ".codeagents" / "secrets.toml",
    ):
        if not path.exists():
            continue
        try:
            with path.open("rb") as handle:
                raw = tomllib.load(handle)
        except (OSError, tomllib.TOMLDecodeError):
            continue
        _deep_merge(merged, raw)
    _LOCAL_CONFIG_CACHE = merged
    return merged


def _deep_merge(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_merge(target[key], value)
        else:
            target[key] = value


def _config_value(section: str, key: str, *env_names: str) -> str | None:
    value = _local_config().get(section, {}).get(key)
    if value is not None and value != "":
        # ``keychain:<service>/<account>`` values are looked up in the Keychain.
        resolved = resolve_secret_ref(str(value))
        if resolved:
            return resolved
    for env_name in env_names:
        env_value = os.getenv(env_name)
        if env_value:
            return env_value
    return None


def _retry_attempts(args: dict[str, Any]) -> int:
    return max(1, min(int(args.get("retry_attempts", 5)), 15))


def _retry_delay_seconds(args: dict[str, Any]) -> float:
    return max(0.0, min(float(args.get("retry_delay_seconds", 0.25)), 5.0))


def _call_with_retries(func: Any, *, attempts: int, delay_seconds: float) -> Any:
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except Exception as exc:
            if not _is_retryable_web_error(exc) or attempt >= attempts:
                raise
            last_exc = exc
            if delay_seconds > 0:
                time.sleep(delay_seconds)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("retry loop exited without result")


def _is_retryable_web_error(exc: Exception) -> bool:
    if isinstance(exc, WebFetchError):
        return exc.retryable
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in {408, 409, 425, 429} or exc.code >= 500
    if isinstance(exc, urllib.error.URLError):
        return True
    return isinstance(exc, (TimeoutError, OSError))


# ── Freshness ─────────────────────────────────────────────────────────


TIME_RANGES = ("day", "week", "month", "year")
_TIME_RANGE_ALIASES = {
    "d": "day", "24h": "day", "today": "day",
    "w": "week", "7d": "week",
    "m": "month", "30d": "month",
    "y": "year", "365d": "year",
}
_TIME_RANGE_DAYS = {"day": 1, "week": 7, "month": 31, "year": 366}
SEARCH_CACHE_TTL = 3600
# News, prices and weather go stale fast: shorter cache for those queries.
FRESH_SEARCH_CACHE_TTL = 600
_NEWSY_QUERY_RE = re.compile(
    r"\b(news|latest|today|tonight|yesterday|breaking|this week|right now|live|"
    r"weather|forecast|stock price|exchange rate)\b"
    r"|новост|сегодня|вчера|сейчас|последн|свеж|погод|курс[ауе]?\b|котировк",
    re.IGNORECASE,
)


def _normalize_time_range(value: Any) -> str | None:
    if value is None or value == "":
        return None
    key = str(value).strip().lower()
    key = _TIME_RANGE_ALIASES.get(key, key)
    if key not in TIME_RANGES:
        raise ValueError("time_range must be one of: day, week, month, year")
    return key


def _time_range_since(time_range: str) -> datetime.date:
    return datetime.date.today() - datetime.timedelta(days=_TIME_RANGE_DAYS[time_range])


def _search_cache_ttl(query: str, time_range: str | None) -> int:
    if time_range or _NEWSY_QUERY_RE.search(query):
        return FRESH_SEARCH_CACHE_TTL
    return SEARCH_CACHE_TTL


# ── Jina ──────────────────────────────────────────────────────────────


def _jina_headers() -> dict[str, str]:
    api_key = _config_value("web", "jina_api_key", "JINA_API_KEY", "CODEAGENTS_JINA_API_KEY")
    headers = {"Accept": "text/plain"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _jina_reader_fetch(url: str, *, timeout: int) -> tuple[int, str]:
    reader_url = f"https://r.jina.ai/{url}"
    return _jina_get_text_with_auth_retry(reader_url, timeout=timeout)


def _jina_get_text_with_auth_retry(url: str, *, timeout: int) -> tuple[int, str]:
    headers = _jina_headers()
    try:
        return _http_get_text(url, headers=headers, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code != 401 or "Authorization" not in headers:
            raise
        # A stale/invalid local Jina key should not break the free no-key path.
        return _http_get_text(url, headers={"Accept": "text/plain"}, timeout=timeout)


def _jina_search(
    *, query: str, limit: int, timeout: int, time_range: str | None = None
) -> dict[str, Any]:
    search_query = query
    if time_range:
        # s.jina.ai reads Google-style SERPs: the after: operator filters by date.
        search_query = f"{query} after:{_time_range_since(time_range).isoformat()}"
    encoded = urllib.parse.quote(search_query)
    url = f"https://s.jina.ai/{encoded}"
    status, text = _jina_get_text_with_auth_retry(url, timeout=timeout)
    results = _parse_jina_search(text, limit=limit)
    if not results:
        results = [{
            "title": f"Jina Search: {query}",
            "url": url,
            "snippet": text[:2000],
            "content": text,
        }]
    return {"query": query, "provider": "jina", "status": status, "results": results[:limit]}


_JINA_FIELD_RE = re.compile(r"^\[(\d+)\] (Title|URL Source|Description): ?(.*)$", re.MULTILINE)


def _parse_jina_search(text: str, *, limit: int) -> list[dict[str, Any]]:
    """Parse s.jina.ai's ``[n] Title: … / [n] URL Source: …`` text format."""
    items: dict[str, dict[str, str]] = {}
    bodies: dict[str, str] = {}
    for m in _JINA_FIELD_RE.finditer(text):
        item = items.setdefault(m.group(1), {})
        item.setdefault(m.group(2), m.group(3).strip())
    for m in re.finditer(r"^\[(\d+)\] Markdown Content:\n(.*?)(?=^\[\d+\] Title:|\Z)", text, re.M | re.S):
        bodies[m.group(1)] = m.group(2)
    results: list[dict[str, Any]] = []
    for key in sorted(items, key=int):
        item = items[key]
        if not item.get("URL Source"):
            continue
        snippet = item.get("Description") or " ".join(bodies.get(key, "").split())[:400]
        results.append({"title": item.get("Title", ""), "url": item["URL Source"], "snippet": snippet})
        if len(results) >= limit:
            break
    return results


# ── SearxNG / Brave / Tavily ──────────────────────────────────────────


# base_url -> (answering, checked_at): the health probe runs at most once a
# minute, so a stopped SearXNG costs nothing per search.
_SEARXNG_HEALTH: dict[str, tuple[bool, float]] = {}
_SEARXNG_HEALTH_TTL = 60.0


def _searxng_base_url() -> str:
    # Endpoint URLs come from config/env only — never from tool arguments, so
    # a model cannot redirect requests (or API keys) to arbitrary hosts.
    return str(
        _config_value("web", "searxng_url", "CODEAGENTS_SEARXNG_URL")
        or "http://127.0.0.1:8080"
    ).rstrip("/")


def _searxng_available() -> bool:
    """Is the local SearXNG answering? The answer is cached for a minute."""
    base_url = _searxng_base_url()
    now = time.monotonic()
    cached = _SEARXNG_HEALTH.get(base_url)
    if cached is not None and now - cached[1] < _SEARXNG_HEALTH_TTL:
        return cached[0]
    try:
        status, _body = _http_get_text(f"{base_url}/healthz", timeout=2)
        ok = status == 200
    except Exception:
        ok = False
    _SEARXNG_HEALTH[base_url] = (ok, now)
    return ok


def _mark_searxng_down() -> None:
    _SEARXNG_HEALTH[_searxng_base_url()] = (False, time.monotonic())


def _searxng_search(args: dict[str, Any], *, query: str, limit: int) -> dict[str, Any]:
    base_url = _searxng_base_url()
    params: dict[str, Any] = {"q": query, "format": "json"}
    # Without a language SearXNG uses its default_lang ("auto": detected from
    # the query), so Russian queries get Russian results.
    if args.get("language"):
        params["language"] = args["language"]
    if args.get("time_range"):
        params["time_range"] = args["time_range"]
    if args.get("categories"):
        categories = args["categories"]
        params["categories"] = ",".join(categories) if isinstance(categories, list) else str(categories)
    url = f"{base_url}/search?{urllib.parse.urlencode(params)}"
    status, text = _http_get_text(url, timeout=int(args.get("timeout", 10)))
    raw = json.loads(text)
    results = []
    for item in raw.get("results", [])[:limit]:
        if not isinstance(item, dict):
            continue
        results.append({
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": item.get("content", ""),
            "engine": item.get("engine", ""),
            "published": item.get("publishedDate") or "",
        })
    return {
        "query": query,
        "provider": "searxng",
        "status": status,
        "searxng_url": base_url,
        "results": results,
    }


def _brave_search(args: dict[str, Any], *, query: str, limit: int) -> dict[str, Any]:
    api_key = _brave_api_key()
    if not api_key:
        raise ValueError("BRAVE_API_KEY or CODEAGENTS_BRAVE_API_KEY is not set")
    params = {
        "q": query,
        "count": str(limit),
    }
    if args.get("language"):
        params["search_lang"] = str(args["language"])
    if args.get("country"):
        params["country"] = str(args["country"])
    if args.get("time_range"):
        params["freshness"] = _BRAVE_FRESHNESS[args["time_range"]]
    url = "https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode(params)
    status, text = _http_get_text(
        url,
        headers={
            "Accept": "application/json",
            "X-Subscription-Token": api_key,
        },
        timeout=int(args.get("timeout", 30)),
    )
    raw = json.loads(text)
    results = []
    for item in raw.get("web", {}).get("results", [])[:limit]:
        if not isinstance(item, dict):
            continue
        results.append({
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": item.get("description", ""),
            "engine": "brave",
            "published": item.get("page_age") or item.get("age") or "",
        })
    return {"query": query, "provider": "brave", "status": status, "results": results}


_BRAVE_FRESHNESS = {"day": "pd", "week": "pw", "month": "pm", "year": "py"}


def _brave_api_key() -> str | None:
    return _config_value("web", "brave_api_key", "BRAVE_API_KEY", "CODEAGENTS_BRAVE_API_KEY")


def _tavily_api_key() -> str | None:
    return _config_value("web", "tavily_api_key", "TAVILY_API_KEY", "CODEAGENTS_TAVILY_API_KEY")


def _tavily_search(args: dict[str, Any], *, query: str, limit: int) -> dict[str, Any]:
    """Tavily Search (https://docs.tavily.com): 1 credit per basic search."""
    api_key = _tavily_api_key()
    if not api_key:
        raise ValueError("TAVILY_API_KEY or web.tavily_api_key is not set")
    payload: dict[str, Any] = {
        "query": query,
        "max_results": max(1, min(limit, 20)),
        "search_depth": "basic",
    }
    if args.get("time_range"):
        payload["time_range"] = args["time_range"]
        payload["include_published_date"] = True
    status, text = _http_post_text(
        "https://api.tavily.com/search",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        timeout=int(args.get("timeout", 30)),
    )
    raw = json.loads(text)
    results = []
    for item in raw.get("results", [])[:limit]:
        if not isinstance(item, dict):
            continue
        results.append({
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": item.get("content", ""),
            "engine": "tavily",
            "published": item.get("published_date") or "",
        })
    return {"query": query, "provider": "tavily", "status": status, "results": results}


# ── GigaChat ──────────────────────────────────────────────────────────


def _gigachat_configured() -> bool:
    return bool(
        _config_value("gigachat", "authorization_key", "GIGACHAT_CREDENTIALS")
        or (
            _config_value("gigachat", "client_id", "GIGACHAT_CLIENT_ID")
            and _config_value("gigachat", "client_secret", "GIGACHAT_CLIENT_SECRET")
        )
        or _config_value("gigachat", "access_token", "GIGACHAT_ACCESS_TOKEN")
    )


def _gigachat_search(args: dict[str, Any], *, query: str, limit: int) -> dict[str, Any]:
    timeout = int(args.get("timeout", 30))
    token = _gigachat_access_token(timeout=timeout)
    base_url = (
        _config_value("gigachat", "base_url", "GIGACHAT_BASE_URL")
        or "https://gigachat.devices.sberbank.ru/api/v1"
    ).rstrip("/")
    model = _config_value("gigachat", "model", "GIGACHAT_MODEL") or "GigaChat"
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": int(args.get("max_tokens", 1200)),
        "messages": [
            {
                "role": "system",
                "content": (
                    "Ты поисковый помощник для кодового агента. "
                    "Дай краткий ответ на запрос и, если знаешь, перечисли релевантные URL. "
                    "Не выдумывай ссылки, если не уверен."
                ),
            },
            {"role": "user", "content": query},
        ],
    }
    try:
        status, text = _http_post_text(
            f"{base_url}/chat/completions",
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=timeout,
            verify_ssl_certs=_gigachat_verify_ssl_certs(),
        )
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"GigaChat chat failed: {_http_error_text(exc)}") from exc
    raw = json.loads(text)
    content = ""
    choices = raw.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        content = str(message.get("content", ""))
    return {
        "query": query,
        "provider": "gigachat",
        "status": status,
        "results": [
            {
                "title": f"GigaChat answer: {query}",
                "url": "",
                "snippet": content[:2000],
                "content": content,
                "engine": "gigachat",
            }
        ][:limit],
    }


def _gigachat_access_token(*, timeout: int) -> str:
    configured_token = _config_value("gigachat", "access_token", "GIGACHAT_ACCESS_TOKEN")
    if configured_token:
        return configured_token

    now = time.time()
    cached_token = _GIGACHAT_TOKEN_CACHE.get("access_token")
    expires_at = float(_GIGACHAT_TOKEN_CACHE.get("expires_at", 0))
    if cached_token and expires_at - 60 > now:
        return str(cached_token)

    authorization_key = _gigachat_authorization_key()
    if not authorization_key:
        raise ValueError(
            "GigaChat credentials are not configured. Set gigachat.authorization_key "
            "or gigachat.client_id/client_secret in config/local.toml or .codeagents/secrets.toml."
        )
    auth_url = (
        _config_value("gigachat", "auth_url", "GIGACHAT_AUTH_URL")
        or "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
    )
    scope = _config_value("gigachat", "scope", "GIGACHAT_SCOPE") or "GIGACHAT_API_PERS"
    try:
        status, text = _http_post_text(
            auth_url,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/x-www-form-urlencoded",
                "RqUID": str(uuid.uuid4()),
                "Authorization": f"Basic {authorization_key}",
            },
            data=urllib.parse.urlencode({"scope": scope}).encode("utf-8"),
            timeout=timeout,
            verify_ssl_certs=_gigachat_verify_ssl_certs(),
        )
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"GigaChat OAuth failed: {_http_error_text(exc)}") from exc
    raw = json.loads(text)
    token = raw.get("access_token")
    if not token:
        raise ValueError(f"GigaChat OAuth response did not contain access_token (status={status})")
    expires_at_raw = raw.get("expires_at")
    if isinstance(expires_at_raw, (int, float)):
        expires_at = float(expires_at_raw)
        if expires_at > 10_000_000_000:
            expires_at = expires_at / 1000
    else:
        expires_at = now + 30 * 60
    _GIGACHAT_TOKEN_CACHE["access_token"] = token
    _GIGACHAT_TOKEN_CACHE["expires_at"] = expires_at
    return str(token)


def _gigachat_authorization_key() -> str | None:
    authorization_key = (
        _config_value("gigachat", "authorization_key", "GIGACHAT_CREDENTIALS")
        or _config_value("gigachat", "auth_key", "GIGACHAT_AUTH_KEY")
    )
    if authorization_key:
        return authorization_key
    client_id = _config_value("gigachat", "client_id", "GIGACHAT_CLIENT_ID")
    client_secret = _config_value("gigachat", "client_secret", "GIGACHAT_CLIENT_SECRET")
    if not client_id or not client_secret:
        return None
    return base64.b64encode(f"{client_id}:{client_secret}".encode("utf-8")).decode("ascii")


def _gigachat_verify_ssl_certs() -> bool:
    value = _config_value("gigachat", "verify_ssl_certs", "GIGACHAT_VERIFY_SSL_CERTS")
    if value is None:
        return True
    return value.strip().lower() not in {"0", "false", "no", "off"}


# ── Rambler proxy ─────────────────────────────────────────────────────


def _rambler_proxy_configured() -> bool:
    return bool(_rambler_proxy_url({}))


def _rambler_proxy_search(args: dict[str, Any], *, query: str, limit: int) -> dict[str, Any]:
    endpoint = _rambler_proxy_url(args)
    if not endpoint:
        raise ValueError(
            "Rambler proxy URL is not configured. Set rambler_proxy.url in config/local.toml "
            "or RAMBLER_PROXY_URL/CODEAGENTS_RAMBLER_PROXY_URL."
        )

    timeout = int(args.get("timeout", 30))
    method = str(
        _config_value("rambler_proxy", "method", "RAMBLER_PROXY_METHOD") or "GET"
    ).upper()
    query_param = str(
        _config_value("rambler_proxy", "query_param", "RAMBLER_PROXY_QUERY_PARAM") or "query"
    )
    headers = _rambler_proxy_headers(timeout=timeout)
    if method == "GET":
        params = {query_param: query}
        limit_param = _config_value("rambler_proxy", "limit_param", "RAMBLER_PROXY_LIMIT_PARAM")
        if limit_param:
            params[limit_param] = str(limit)
        separator = "&" if urllib.parse.urlparse(endpoint).query else "?"
        url = endpoint + separator + urllib.parse.urlencode(params)
        status, text = _http_get_text(url, headers=headers, timeout=timeout)
    elif method == "POST":
        body_field = str(
            _config_value("rambler_proxy", "body_field", "RAMBLER_PROXY_BODY_FIELD") or "query"
        )
        payload = {body_field: query, "limit": limit}
        status, text = _http_post_text(
            endpoint,
            headers={**headers, "Content-Type": "application/json"},
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=timeout,
            verify_ssl_certs=_rambler_proxy_verify_ssl_certs(),
        )
    else:
        raise ValueError("rambler_proxy method must be GET or POST")

    return _rambler_proxy_result(query=query, status=status, text=text, limit=limit)


def _rambler_proxy_url(args: dict[str, Any]) -> str | None:
    del args  # config only: the proxy receives a bearer token
    value = _config_value(
        "rambler_proxy", "url", "RAMBLER_PROXY_URL", "CODEAGENTS_RAMBLER_PROXY_URL"
    )
    return str(value).rstrip("/") if value else None


def _rambler_proxy_headers(*, timeout: int) -> dict[str, str]:
    headers = {"Accept": "application/json, text/plain, */*"}
    auth = str(_config_value("rambler_proxy", "auth", "RAMBLER_PROXY_AUTH") or "gigachat_bearer").lower()
    if auth in {"none", "no", "off", "false"}:
        return headers
    if auth == "gigachat_bearer":
        headers["Authorization"] = f"Bearer {_gigachat_access_token(timeout=timeout)}"
        return headers
    if auth == "bearer":
        token = _config_value("rambler_proxy", "bearer_token", "RAMBLER_PROXY_BEARER_TOKEN")
        if not token:
            raise ValueError("rambler_proxy.auth='bearer' requires rambler_proxy.bearer_token")
        headers["Authorization"] = f"Bearer {token}"
        return headers
    raise ValueError("rambler_proxy.auth must be gigachat_bearer, bearer, or none")


def _rambler_proxy_verify_ssl_certs() -> bool:
    value = _config_value("rambler_proxy", "verify_ssl_certs", "RAMBLER_PROXY_VERIFY_SSL_CERTS")
    if value is None:
        return _gigachat_verify_ssl_certs()
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _rambler_proxy_result(*, query: str, status: int, text: str, limit: int) -> dict[str, Any]:
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        return {
            "query": query,
            "provider": "rambler_proxy",
            "status": status,
            "results": [{
                "title": f"Rambler proxy: {query}",
                "url": "",
                "snippet": text[:2000],
                "content": text,
                "engine": "rambler_proxy",
            }][:limit],
        }
    results = _extract_search_results(raw, limit=limit, engine="rambler_proxy")
    if not results:
        results = [{
            "title": f"Rambler proxy: {query}",
            "url": "",
            "snippet": json.dumps(raw, ensure_ascii=False)[:2000],
            "content": json.dumps(raw, ensure_ascii=False),
            "engine": "rambler_proxy",
        }]
    return {"query": query, "provider": "rambler_proxy", "status": status, "results": results[:limit]}


# ── Yandex Search ─────────────────────────────────────────────────────


def _yandex_search_configured() -> bool:
    api_key = _config_value("yandex_search", "api_key", "YANDEX_SEARCH_API_KEY", "YANDEX_API_KEY")
    folder_id = _config_value("yandex_search", "folder_id", "YANDEX_SEARCH_FOLDER_ID", "YANDEX_FOLDER_ID")
    return bool(api_key and folder_id and folder_id != "...")


def _yandex_search(args: dict[str, Any], *, query: str, limit: int) -> dict[str, Any]:
    api_key = _config_value("yandex_search", "api_key", "YANDEX_SEARCH_API_KEY", "YANDEX_API_KEY")
    folder_id = _config_value("yandex_search", "folder_id", "YANDEX_SEARCH_FOLDER_ID", "YANDEX_FOLDER_ID")
    if not api_key:
        raise ValueError("Yandex Search API key is not configured")
    if not folder_id or folder_id == "...":
        raise ValueError("Yandex Search folder_id is not configured")

    endpoint = (
        _config_value("yandex_search", "url", "YANDEX_SEARCH_URL")
        or "https://searchapi.api.cloud.yandex.net/v2/web/search"
    )
    search_type = str(
        _config_value("yandex_search", "search_type", "YANDEX_SEARCH_TYPE") or "SEARCH_TYPE_RU"
    )
    response_format = str(
        _config_value("yandex_search", "response_format", "YANDEX_SEARCH_RESPONSE_FORMAT")
        or "FORMAT_HTML"
    )
    query_text = query
    if args.get("time_range"):
        # Yandex query language: date:>YYYYMMDD keeps documents newer than that.
        query_text = f"{query} date:>{_time_range_since(args['time_range']):%Y%m%d}"
    payload = {
        "query": {
            "searchType": search_type,
            "queryText": query_text,
        },
        "folderId": folder_id,
        "responseFormat": response_format,
    }
    status, text = _http_post_text(
        str(endpoint),
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Api-Key {api_key}",
        },
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        timeout=int(args.get("timeout", 30)),
    )
    raw = json.loads(text)
    html_content = _decode_yandex_raw_data(raw)
    cleaned = _clean_html_content(html_content)
    content = cleaned["text"] if cleaned["is_html"] else html_content
    results = _extract_search_results(raw, limit=limit, engine="yandex")
    if html_content:
        html_results = _extract_html_search_results(html_content, limit=limit)
        if html_results:
            results = html_results
    if not results:
        results = [{
            "title": f"Yandex Search: {query}",
            "url": "",
            "snippet": content[:2000] if content else json.dumps(raw, ensure_ascii=False)[:2000],
            "content": content or json.dumps(raw, ensure_ascii=False),
            "engine": "yandex",
        }]
    return {
        "query": query,
        "provider": "yandex",
        "status": status,
        "results": results[:limit],
        "content": content[:12000],
        "cleaned": cleaned["is_html"],
    }


def _decode_yandex_raw_data(raw: dict[str, Any]) -> str:
    raw_data = raw.get("rawData")
    if not isinstance(raw_data, str) or not raw_data:
        return ""
    try:
        return base64.b64decode(raw_data).decode("utf-8", errors="replace")
    except Exception:
        return raw_data


# ── Ollama Cloud search/fetch ─────────────────────────────────────────


def _ollama_search_api_key() -> str | None:
    """Return Ollama Cloud API key for the web_search/web_fetch endpoints."""

    return (
        _config_value("ollama_search", "api_key", "OLLAMA_API_KEY", "CODEAGENTS_OLLAMA_API_KEY")
        or _config_value("ollama", "api_key", "OLLAMA_API_KEY", "CODEAGENTS_OLLAMA_API_KEY")
    )


def _ollama_search_configured() -> bool:
    return bool(_ollama_search_api_key())


def _ollama_search(args: dict[str, Any], *, query: str, limit: int) -> dict[str, Any]:
    api_key = _ollama_search_api_key()
    if not api_key:
        raise ValueError("Ollama web_search API key is not configured")
    endpoint = (
        _config_value("ollama_search", "url", "OLLAMA_SEARCH_URL")
        or "https://ollama.com/api/web_search"
    )
    payload = {"query": query, "max_results": max(1, min(limit, 10))}
    status, text = _http_post_text(
        str(endpoint),
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        timeout=int(args.get("timeout", 30)),
    )
    raw = json.loads(text)
    raw_results = raw.get("results") or []
    results: list[dict[str, Any]] = []
    for item in raw_results[:limit]:
        if not isinstance(item, dict):
            continue
        results.append(
            {
                "title": str(item.get("title") or "")[:300],
                "url": str(item.get("url") or ""),
                "snippet": str(item.get("content") or "")[:1500],
                "engine": "ollama",
            }
        )
    return {
        "query": query,
        "provider": "ollama",
        "status": status,
        "results": results,
        "content": "\n\n".join(r.get("snippet", "") for r in results)[:12000],
        "cleaned": False,
    }


def _ollama_fetch_raw(url: str, *, timeout: int) -> tuple[int, str]:
    api_key = _ollama_search_api_key()
    if not api_key:
        raise ValueError("Ollama web_fetch API key is not configured")
    endpoint = (
        _config_value("ollama_search", "fetch_url", "OLLAMA_FETCH_URL")
        or "https://ollama.com/api/web_fetch"
    )
    status, text = _http_post_text(
        endpoint,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        data=json.dumps({"url": url}, ensure_ascii=False).encode("utf-8"),
        timeout=timeout,
    )
    raw = json.loads(text)
    return status, str(raw.get("content") or "")


# ── HTML cleaning / extraction ────────────────────────────────────────


def _to_markdown(text: str, *, assume_html: bool = False) -> str:
    """Convert HTML to Markdown with ``markdownify``; passes plain text through."""

    if not text or not (assume_html or _looks_like_html(text)):
        return text or ""
    try:
        from markdownify import markdownify as _md  # type: ignore
    except ImportError:
        return text
    try:
        return _md(text, heading_style="ATX", strip=["script", "style"])
    except Exception:
        return text


def _extract_html_search_results(html: str, *, limit: int) -> list[dict[str, Any]]:
    if _looks_like_yandex_xml(html):
        return _extract_yandex_xml_results(html, limit=limit)
    if not _looks_like_html(html):
        return []
    soup = BeautifulSoup(html, "html.parser")
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    used_containers: set[int] = set()
    for anchor in soup.find_all("a", href=True):
        href = str(anchor.get("href") or "")
        if not href.startswith(("http://", "https://")):
            continue
        if href in seen or _is_low_value_search_url(href):
            continue
        title = " ".join(anchor.get_text(" ", strip=True).split())
        if not title:
            continue
        seen.add(href)
        # SERP items are <li> blocks: one result per block, its remaining
        # text is the snippet.
        container = anchor.find_parent("li")
        snippet = ""
        if container is not None:
            if id(container) in used_containers:
                continue
            used_containers.add(id(container))
            block = " ".join(container.get_text(" ", strip=True).split())
            snippet = block.replace(title, "", 1).strip()
        results.append({"title": title, "url": href, "snippet": snippet, "engine": "yandex"})
        if len(results) >= limit:
            break
    return results


def _looks_like_yandex_xml(text: str) -> bool:
    head = text[:2000].lower()
    return "<yandexsearch" in head or ("<?xml" in head and "<response" in head)


def _extract_yandex_xml_results(xml_text: str, *, limit: int) -> list[dict[str, Any]]:
    """Parse the classic Yandex XML response (``response_format=FORMAT_XML``)."""
    try:
        root = ET.fromstring(xml_text.encode("utf-8"))
    except ET.ParseError:
        return []
    results: list[dict[str, Any]] = []
    for doc in root.iter("doc"):
        url = (doc.findtext("url") or "").strip()
        title_el = doc.find("title")
        title = " ".join("".join(title_el.itertext()).split()) if title_el is not None else ""
        passages = [" ".join("".join(p.itertext()).split()) for p in doc.iter("passage")]
        headline = doc.find("headline")
        snippet = " ".join(passages) or (
            " ".join("".join(headline.itertext()).split()) if headline is not None else ""
        )
        if url:
            results.append({"title": title, "url": url, "snippet": snippet, "engine": "yandex"})
        if len(results) >= limit:
            break
    return results


def _clean_html_content(content: str, *, need_fallback: bool = True, base_url: str | None = None) -> dict[str, Any]:
    if not _looks_like_html(content):
        return {"is_html": False, "text": content, "links": [], "title": "", "markdown": content}

    soup = BeautifulSoup(content, "html.parser")
    title = _normalize_text(soup.title.get_text(" ", strip=True)) if soup.title else ""
    for tag in soup(
        [
            "head",
            "script",
            "style",
            "noscript",
            "template",
            "svg",
            "canvas",
            "form",
            "input",
            "button",
            "header",
            "footer",
            "nav",
            "aside",
        ]
    ):
        tag.decompose()

    links: list[dict[str, str]] = []
    seen: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        href = str(anchor.get("href") or "").strip()
        if base_url and href and not href.startswith("#"):
            href = urllib.parse.urljoin(base_url, href)
        if not href.startswith(("http://", "https://")):
            continue
        if href in seen or _is_low_value_search_url(href):
            continue
        text = _normalize_text(anchor.get_text(" ", strip=True))
        links.append({"text": text, "url": href})
        seen.add(href)
        if len(links) >= 50:
            break

    if not need_fallback:
        return {"is_html": True, "links": links, "title": title}

    markdown = _tidy_markdown(_to_markdown(str(soup), assume_html=True))
    text = _normalize_text(soup.get_text("\n", strip=True))
    if title and not text.startswith(title):
        text = f"{title}\n\n{text}" if text else title
    if links:
        link_lines = [
            f"- {item['text'] or item['url']}: {item['url']}"
            for item in links[:25]
        ]
        text = f"{text}\n\nLinks:\n" + "\n".join(link_lines)

    return {"is_html": True, "text": text, "links": links, "title": title, "markdown": markdown}


_MD_LINK_RE = re.compile(r"(?<!!)\[([^\]\n]{0,200})\]\((https?://[^)\s]+)\)")


def _tidy_markdown(markdown: str) -> str:
    markdown = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", markdown)  # images cost tokens
    markdown = re.sub(r"\[\s*\]\([^)]*\)", "", markdown)  # empty links
    markdown = re.sub(r"[ \t]+\n", "\n", markdown)
    markdown = re.sub(r"\n{3,}", "\n\n", markdown)
    return markdown.strip()


def _markdown_links(markdown: str, *, limit: int) -> list[dict[str, str]]:
    links: list[dict[str, str]] = []
    seen: set[str] = set()
    for m in _MD_LINK_RE.finditer(markdown):
        url = m.group(2)
        if url in seen or _is_low_value_search_url(url):
            continue
        seen.add(url)
        links.append({"text": " ".join(m.group(1).split()), "url": url})
        if len(links) >= limit:
            break
    return links


def _split_jina_reader(text: str) -> tuple[str, str]:
    """Strip r.jina.ai's ``Title: / URL Source: / Markdown Content:`` header."""
    if not text.startswith("Title:"):
        return "", text
    title = text.split("\n", 1)[0][len("Title:"):].strip()
    marker = "Markdown Content:"
    idx = text.find(marker)
    body = text[idx + len(marker):].lstrip("\n") if idx >= 0 else text
    return title, body


def _looks_like_html(content: str) -> bool:
    sample = content[:1000].lower()
    return any(marker in sample for marker in ("<html", "<body", "<!doctype html", "<head", "<script", "<div", "<p", "<a "))


def _normalize_text(text: str) -> str:
    lines = [" ".join(line.split()) for line in text.replace("\r", "\n").split("\n")]
    compact: list[str] = []
    previous_blank = False
    for line in lines:
        if not line:
            if not previous_blank:
                compact.append("")
            previous_blank = True
            continue
        compact.append(line)
        previous_blank = False
    return "\n".join(compact).strip()


def _extract_search_results(raw: Any, *, limit: int, engine: str) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        candidates = raw
    elif isinstance(raw, dict):
        candidates = []
        for key in ("results", "items", "documents", "data", "organic", "web"):
            value = raw.get(key)
            if isinstance(value, list):
                candidates = value
                break
            if isinstance(value, dict):
                nested = _extract_search_results(value, limit=limit, engine=engine)
                if nested:
                    return nested
        if not candidates and all(isinstance(raw.get(key), str) for key in ("title", "url")):
            candidates = [raw]
    else:
        return []

    results: list[dict[str, Any]] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or item.get("name") or item.get("heading") or "")
        url = str(item.get("url") or item.get("link") or item.get("href") or "")
        snippet = str(item.get("snippet") or item.get("content") or item.get("description") or item.get("text") or "")
        if not title and not url and not snippet:
            continue
        results.append({"title": title, "url": url, "snippet": snippet, "engine": engine})
        if len(results) >= limit:
            break
    return results


def _is_low_value_search_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    host = parsed.netloc.lower()
    return (
        host == "passport.yandex.ru"
        or host.endswith(".passport.yandex.ru")
        or url.startswith("https://yandex.ru/alice/")
        or url.startswith("https://ya.ru/alice/")
    )


def _title_from_markdown(markdown: str) -> str:
    heading = re.search(r"^#{1,2} +(.+)$", markdown, re.MULTILINE)
    return heading.group(1).strip() if heading else ""


# ── Main-content extraction ───────────────────────────────────────────


# Less extracted text than this from an HTML page that has scripts means a
# JavaScript app shell: only then is the URL handed to a cloud reader.
_MIN_LOCAL_TEXT_CHARS = 200


def extract_text(html: str, *, url: str | None = None) -> dict[str, Any]:
    """Main content of an HTML page: ``{title, text, published, links, extractor}``.

    ``text`` is markdown from trafilatura (drops menus, ads, footers, keeps
    headings, lists and tables); markdownify over the cleaned page is the
    fallback when trafilatura is missing or finds too little. ``published``
    is the page's date (YYYY-MM-DD) or None.
    """
    title = ""
    published: str | None = None
    text = ""
    extractor = "markdownify"
    try:
        import trafilatura
        from trafilatura.utils import load_html
    except ImportError:
        trafilatura = None  # type: ignore[assignment]
    if trafilatura is not None and _looks_like_html(html):
        try:
            tree = load_html(html)
            if tree is not None:
                meta = trafilatura.extract_metadata(tree, default_url=url)
                title = title or str(getattr(meta, "title", "") or "")
                published = getattr(meta, "date", None) or None
                text = trafilatura.extract(
                    tree,
                    url=url,
                    output_format="markdown",
                    include_tables=True,
                    include_formatting=True,
                    include_links=False,
                    include_images=False,
                    include_comments=False,
                    favor_recall=True,
                ) or ""
                extractor = "trafilatura"
        except Exception as exc:  # a parser bug must not lose the page
            logger.debug("trafilatura failed on %s: %s", url, exc)
            text = ""
    cleaned = _clean_html_content(html, need_fallback=len(text.strip()) < _MIN_LOCAL_TEXT_CHARS, base_url=url)
    title = cleaned.get("title") or title
    fallback = str(cleaned.get("markdown") or "")
    if len(text.strip()) < _MIN_LOCAL_TEXT_CHARS and len(fallback.strip()) > len(text.strip()):
        text, extractor = fallback, "markdownify"
    return {
        "title": title[:300],
        "text": _tidy_markdown(text),
        "published": published,
        "links": list(cleaned.get("links") or []),
        "extractor": extractor,
    }


# ── Local download ────────────────────────────────────────────────────


FETCH_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/129.0 Safari/537.36 CodeAgents/0.1"
)
FETCH_MAX_BYTES = 5_000_000
_FETCH_MAX_REDIRECTS = 5


class WebFetchError(RuntimeError):
    """A page could not be fetched. ``status`` is the HTTP code, if any."""

    def __init__(self, message: str, *, status: int | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable


def _fetch_client(timeout: float) -> Any:
    import httpx

    return httpx.Client(
        follow_redirects=False,
        timeout=httpx.Timeout(timeout, connect=min(timeout, 10.0)),
        headers={
            "User-Agent": FETCH_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5",
            "Accept-Language": "en,ru;q=0.9",
        },
        # SSRF guard: each request (every redirect hop in _download is one)
        # must target a public address, and so must the connected peer.
        event_hooks=netguard.httpx_event_hooks(),
    )


def _download(url: str, *, timeout: float = 30) -> dict[str, Any]:
    """GET ``url`` from this machine: the single entry point for page downloads.

    Redirects are followed here, hop by hop, so every URL that gets requested
    passes through this loop and the client's SSRF guard (netguard hooks):
    localhost / private / metadata targets raise BlockedURLError. The body is
    capped at FETCH_MAX_BYTES. Returns ``{url, status, content_type, body,
    truncated}`` where ``url`` is the final URL.
    """
    import httpx

    current = url
    try:
        with _fetch_client(timeout) as client:
            for _hop in range(_FETCH_MAX_REDIRECTS + 1):
                with client.stream("GET", current) as response:
                    location = response.headers.get("location")
                    if response.is_redirect and location:
                        current = urllib.parse.urljoin(current, location)
                        if urllib.parse.urlparse(current).scheme not in {"http", "https"}:
                            raise WebFetchError(f"redirect to a non-http(s) URL: {current}")
                        continue
                    if response.status_code >= 400:
                        code = response.status_code
                        raise WebFetchError(
                            f"HTTP {code} {response.reason_phrase}",
                            status=code,
                            retryable=code in {408, 425, 429} or code >= 500,
                        )
                    body = bytearray()
                    truncated = False
                    for chunk in response.iter_bytes():
                        body += chunk
                        if len(body) > FETCH_MAX_BYTES:
                            del body[FETCH_MAX_BYTES:]
                            truncated = True
                            break
                    return {
                        "url": str(response.url),
                        "status": response.status_code,
                        "content_type": response.headers.get("content-type", ""),
                        "body": bytes(body),
                        "truncated": truncated,
                    }
    except (httpx.HTTPError, httpx.InvalidURL, httpx.StreamError) as exc:
        raise WebFetchError(f"{type(exc).__name__}: {exc}", retryable=True) from exc
    raise WebFetchError(f"more than {_FETCH_MAX_REDIRECTS} redirects")


def _decode_page(body: bytes, content_type: str) -> str:
    match = re.search(r"charset=[\"']?([\w.:-]+)", content_type or "", re.IGNORECASE)
    if match:
        try:
            return body.decode(match.group(1))
        except (LookupError, UnicodeDecodeError):
            pass
    try:
        from trafilatura.utils import decode_file
    except ImportError:
        return body.decode("utf-8", errors="replace")
    # Sniffs <meta charset> and the bytes: windows-1251 pages stay readable.
    return decode_file(body)


_JS_REQUIRED_RE = re.compile(
    r"enable javascript|javascript is (?:required|disabled|not available)|requires javascript"
    r"|включите javascript|<div[^>]*\bid=[\"']?(?:root|app|__next|__nuxt)[\"']?[^>]*>\s*</div>",
    re.IGNORECASE,
)


def _needs_browser(html: str, text: str) -> bool:
    """Next to no text, and the page says so or is all scripts: a JavaScript app shell."""
    if len(text.strip()) >= _MIN_LOCAL_TEXT_CHARS:
        return False
    return bool(_JS_REQUIRED_RE.search(html)) or html.lower().count("<script") >= 3


def _page_from_download(download: dict[str, Any]) -> dict[str, Any]:
    content_type = str(download.get("content_type") or "")
    mime = content_type.split(";", 1)[0].strip().lower()
    body: bytes = download["body"]
    page: dict[str, Any] = {
        "url": download["url"],
        "title": "",
        "provider": "direct",
        "status": download["status"],
        "markdown": "",
        "links": [],
        "raw_html": "",
        "published": None,
        "needs_browser": False,
        "errors": [],
    }
    if mime == "application/pdf" or body[:5] == b"%PDF-":
        page["pdf"] = True
        return page
    textual = not mime or mime.startswith("text/") or any(
        kind in mime for kind in ("json", "xml", "javascript")
    )
    if not textual:
        page["errors"] = [f"unsupported content type: {mime}"]
        return page
    text = _decode_page(body, content_type)
    if "html" in mime or (not mime and _looks_like_html(text)):
        extracted = extract_text(text, url=download["url"])
        page.update(
            title=extracted["title"],
            markdown=extracted["text"],
            links=extracted["links"],
            raw_html=text,
            published=extracted["published"],
            needs_browser=_needs_browser(text, extracted["text"]),
        )
    else:
        markdown = _tidy_markdown(text)
        page.update(
            title=_title_from_markdown(markdown),
            markdown=markdown,
            links=_markdown_links(markdown, limit=WEB_FETCH_MAX_LINKS),
        )
    return page


def _cloud_page(url: str, provider: str, status: int, text: str) -> dict[str, Any]:
    """Page from a cloud reader (Jina / Ollama), which already returns markdown."""
    # Readers return markdown, which may contain "<div" etc. in code samples —
    # only HTML-clean real HTML.
    cleaned = _clean_html_content(text) if text.lstrip()[:1] == "<" else {"is_html": False}
    if cleaned["is_html"]:
        title, markdown, links = cleaned["title"], cleaned["markdown"], cleaned["links"]
    else:
        title, markdown = _split_jina_reader(text) if provider == "jina" else ("", text)
        markdown = _tidy_markdown(markdown)
        links = _markdown_links(markdown, limit=WEB_FETCH_MAX_LINKS)
        title = title or _title_from_markdown(markdown)
    return {
        "url": url,
        "title": title,
        "provider": provider,
        "status": status,
        "markdown": markdown,
        "links": links,
        "raw_html": text if cleaned["is_html"] else "",
        "published": None,
        "errors": [],
    }


def _cloud_fetch_enabled() -> bool:
    value = _config_value("web", "cloud_fetch", "CODEAGENTS_WEB_CLOUD_FETCH")
    return value is None or value.strip().lower() not in {"0", "false", "no", "off"}


def _fetch_page(
    url: str,
    *,
    provider: str = "auto",
    timeout: int = 30,
    retry_attempts: int = 2,
    retry_delay_seconds: float = 0.25,
) -> dict[str, Any]:
    """Fetch ``url`` as a page dict; raises WebFetchError when nothing worked.

    ``auto``: download locally; Jina, then Ollama (when keyed) only for a
    JavaScript-only page or a failed download. ``direct``: local only.
    ``jina`` / ``ollama``: that cloud reader only.
    """
    errors: list[str] = []
    local: dict[str, Any] | None = None
    if provider in {"auto", "direct"}:
        try:
            download = _call_with_retries(
                lambda: _download(url, timeout=timeout),
                attempts=min(retry_attempts, 2),
                delay_seconds=retry_delay_seconds,
            )
            local = _page_from_download(download)
        except netguard.BlockedURLError:
            raise  # the SSRF guard's verdict: no cloud reader for it either
        except Exception as exc:
            if provider == "direct":
                raise
            errors.append(f"direct: {exc}")
        if local is not None:
            if provider == "direct" or not local["needs_browser"]:
                return local
            errors.append("direct: the page shows next to no text without JavaScript")

    readers: list[str] = []
    if provider in {"auto", "jina"}:
        readers.append("jina")
    if provider == "ollama" or (provider == "auto" and _ollama_search_configured()):
        readers.append("ollama")
    if provider == "auto" and not _cloud_fetch_enabled():
        readers = []
    for reader in readers:
        try:
            if reader == "jina":
                status, text = _call_with_retries(
                    lambda: _jina_reader_fetch(url, timeout=timeout),
                    attempts=retry_attempts,
                    delay_seconds=retry_delay_seconds,
                )
            else:
                status, text = _ollama_fetch_raw(url, timeout=timeout)
        except Exception as exc:
            errors.append(f"{reader}: {exc}")
            continue
        page = _cloud_page(url, reader, status, text)
        if page["markdown"].strip():
            page["errors"] = errors
            return page
        errors.append(f"{reader}: empty page")
    if local is not None:
        local["errors"] = errors
        return local
    raise WebFetchError("; ".join(errors) or "no fetch provider")


# Called with (workspace or None, page) for every page web_fetch / fetch_text
# hands out, cache hits included: the hook for "the agent opened this URL".
_PAGE_FETCH_LISTENERS: list[Callable[[Workspace | None, dict[str, Any]], None]] = []


def add_page_fetch_listener(listener: Callable[[Workspace | None, dict[str, Any]], None]) -> None:
    if listener not in _PAGE_FETCH_LISTENERS:
        _PAGE_FETCH_LISTENERS.append(listener)


def _page_fetched(workspace: Workspace | None, page: dict[str, Any]) -> None:
    for listener in list(_PAGE_FETCH_LISTENERS):
        try:
            listener(workspace, page)
        except Exception as exc:
            logger.debug("page fetch listener failed: %s", exc)


def fetch_text(
    url: str,
    *,
    timeout: int = 20,
    provider: str = "auto",
    max_chars: int | None = None,
) -> dict[str, Any]:
    """Python API: the readable text of a web page.

    Returns ``{url, title, text, published, provider}``: ``text`` is markdown
    of the main content, ``published`` the page date (YYYY-MM-DD) or None,
    ``url`` the final URL after redirects. Local download and extraction
    first; cloud readers only as in :func:`_fetch_page`. Raises
    :class:`WebFetchError` (also for PDFs: use read_pdf) or ValueError.
    """
    url = _require_url({"url": url}, "url")
    page = _fetch_page(url, provider=provider, timeout=timeout)
    if page.get("pdf"):
        raise WebFetchError(f"{url} is a PDF: use codeagents.tools.pdf.read_pdf")
    text = str(page.get("markdown") or "")
    if not text.strip():
        raise WebFetchError("; ".join(page.get("errors") or []) or f"no text at {url}")
    _page_fetched(None, page)
    return {
        "url": page.get("url") or url,
        "title": page.get("title") or "",
        "text": text[:max_chars] if max_chars else text,
        "published": page.get("published"),
        "provider": page.get("provider", ""),
    }


# ── SQLite-backed cache ───────────────────────────────────────────────


def _web_cache_path(workspace: Workspace) -> Path:
    return workspace.root / ".codeagents" / "web_cache.sqlite3"


def _web_cache_get(workspace: Workspace, key: str, *, ttl_seconds: int) -> dict[str, Any] | None:
    path = _web_cache_path(workspace)
    if not path.exists():
        return None
    with sqlite3.connect(path) as conn:
        _init_web_cache(conn)
        row = conn.execute("select payload, created_at from web_cache where key = ?", (key,)).fetchone()
    if row is None:
        return None
    if ttl_seconds >= 0 and time.time() - float(row[1]) > ttl_seconds:
        return None
    try:
        return json.loads(row[0])
    except json.JSONDecodeError:
        return None


def _web_cache_put(workspace: Workspace, key: str, payload: dict[str, Any]) -> None:
    path = _web_cache_path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        _init_web_cache(conn)
        conn.execute(
            """
            insert into web_cache(key, payload, created_at)
            values (?, ?, ?)
            on conflict(key) do update set
              payload = excluded.payload,
              created_at = excluded.created_at
            """,
            (key, json.dumps(payload, ensure_ascii=False), time.time()),
        )


def _init_web_cache(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        create table if not exists web_cache (
          key text primary key,
          payload text not null,
          created_at real not null
        )
        """
    )


# ── Tool handlers ─────────────────────────────────────────────────────


WEB_FETCH_MAX_CHARS = 8000
WEB_FETCH_MAX_LINKS = 10
_CACHED_MARKDOWN_CHARS = 200_000
_CACHED_HTML_CHARS = 64_000


def _web_fetch_view(page: dict[str, Any], *, max_chars: int, include_html: bool, cached: bool) -> dict[str, Any]:
    """Model-facing web_fetch result: ONE text field + title + a few links."""
    markdown = str(page.get("markdown", ""))
    out: dict[str, Any] = {
        "url": page.get("url", ""),
        "title": page.get("title", ""),
        "provider": page.get("provider", ""),
        "markdown": markdown[:max_chars],
        "truncated": len(markdown) > max_chars,
        "links": list(page.get("links") or [])[:WEB_FETCH_MAX_LINKS],
        "cached": cached,
    }
    if out["truncated"]:
        out["total_chars"] = len(markdown)
    if page.get("published"):
        out["published"] = page["published"]
    if page.get("status") not in (None, 200):
        out["status"] = page.get("status")
    if page.get("errors") and not markdown.strip():
        out["errors"] = page["errors"]
    if include_html:
        out["raw_html"] = str(page.get("raw_html", ""))[:max_chars]
    return out


def _pdf_fetch_view(
    workspace: Workspace, url: str, *, max_chars: int, timeout: int
) -> dict[str, Any] | None:
    """web_fetch of a PDF through ``read_pdf``; None when it is not a PDF after all."""
    try:
        from codeagents.tools.pdf import read_pdf

        pdf_res = read_pdf(
            workspace,
            {"url": url, "max_chars": max_chars, "timeout": max(timeout, 45)},
        )
    except Exception as exc:
        return {"error": f"web_fetch->read_pdf failed: {exc}", "url": url}
    if "error" in pdf_res:
        if "bad signature" in str(pdf_res.get("error", "")):
            return None
        return {**pdf_res, "url": url, "provider": "pdf"}
    out = {
        "url": url,
        "title": pdf_res.get("title", ""),
        "provider": "pdf",
        "markdown": pdf_res.get("text", ""),
        "truncated": bool(pdf_res.get("truncated")),
        "n_pages": pdf_res.get("n_pages"),
        "pages_read": pdf_res.get("pages_read"),
        "hint": "Use read_pdf with find='Results' etc. to read other sections.",
    }
    if pdf_res.get("next"):
        out["next"] = pdf_res["next"]
    return out


def web_fetch(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    extra = args.get("additional_urls", [])
    if not isinstance(extra, list) or len(extra) > 7 or not all(
        isinstance(url, str) and url.strip() for url in extra
    ):
        raise ValueError("additional_urls must contain up to 7 non-empty URLs")
    if not extra:
        return _fetch_one(workspace, args)

    urls = list(dict.fromkeys([_require_url(args, "url"), *(url.strip() for url in extra)]))
    budget = max(1, min(int(args.get("max_chars") or WEB_FETCH_MAX_CHARS), 100_000))
    share, remainder = divmod(budget, len(urls))

    def fetch(index: int, url: str) -> dict[str, Any]:
        # Keep an entry for every source, even if it only has metadata.
        chars = share + int(index < remainder)
        try:
            page = _fetch_one(workspace, {**args, "url": url, "max_chars": max(chars, 1)})
        except Exception as exc:
            return {"url": url, "error": str(exc)}
        for field in ("markdown", "raw_html"):
            content = page.get(field)
            if isinstance(content, str) and len(content) > chars:
                page[field] = content[:chars]
                page["truncated"] = True
        # The batch is a source comparison; individual links remain available
        # by opening the cached page again through the single-URL form.
        page.pop("links", None)
        return page

    with ThreadPoolExecutor(max_workers=min(4, len(urls))) as pool:
        pending = [pool.submit(copy_context().run, fetch, i, url) for i, url in enumerate(urls)]
        return {"pages": [future.result() for future in pending]}


def _fetch_one(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    url = _require_url(args, "url")
    try:
        netguard.check_url(url)
    except netguard.BlockedURLError as exc:
        return {"error": str(exc), "url": url}
    max_chars = max(1, min(int(args.get("max_chars") or WEB_FETCH_MAX_CHARS), 100_000))
    include_html = bool(args.get("include_html", False))
    timeout = int(args.get("timeout", 30))
    no_cache = bool(args.get("no_cache", False))
    provider = str(args.get("provider", "auto")).lower()
    if provider not in {"auto", "jina", "direct", "ollama"}:
        raise ValueError("web_fetch provider must be auto, jina, direct, or ollama")

    # If the URL clearly points at a PDF (extension or arxiv.org/pdf path),
    # short-circuit to ``read_pdf`` so the model gets actual text instead
    # of a garbled binary blob from the HTML pipeline.
    if _looks_like_pdf_url(url):
        pdf_view = _pdf_fetch_view(workspace, url, max_chars=max_chars, timeout=timeout)
        if pdf_view is not None:
            return pdf_view

    cache_key = f"fetch_v5:{provider}:{url}"
    ttl_seconds = int(args.get("ttl_seconds", 86_400))
    if not no_cache:
        cached = _web_cache_get(workspace, cache_key, ttl_seconds=ttl_seconds)
        if cached is not None:
            _page_fetched(workspace, cached)
            return _web_fetch_view(cached, max_chars=max_chars, include_html=include_html, cached=True)

    try:
        fetched = _fetch_page(
            url,
            provider=provider,
            timeout=timeout,
            retry_attempts=_retry_attempts(args),
            retry_delay_seconds=_retry_delay_seconds(args),
        )
    except Exception as exc:
        return {"error": f"web_fetch failed: {exc}", "url": url, "provider": provider}
    if fetched.get("pdf"):
        pdf_view = _pdf_fetch_view(workspace, url, max_chars=max_chars, timeout=timeout)
        return pdf_view or {"error": "web_fetch failed: unreadable PDF", "url": url}
    page = {
        "url": url,
        "title": str(fetched.get("title") or "")[:300],
        "provider": fetched["provider"],
        "status": fetched.get("status"),
        "markdown": str(fetched.get("markdown") or "")[:_CACHED_MARKDOWN_CHARS],
        "links": list(fetched.get("links") or [])[:WEB_FETCH_MAX_LINKS],
        "raw_html": str(fetched.get("raw_html") or "")[:_CACHED_HTML_CHARS],
        "published": fetched.get("published"),
        "errors": fetched.get("errors") or [],
    }
    _web_cache_put(workspace, cache_key, page)
    _page_fetched(workspace, page)
    return _web_fetch_view(page, max_chars=max_chars, include_html=include_html, cached=False)


SEARCH_SNIPPET_CHARS = 300
SEARCH_ANSWER_CHARS = 2000


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _short_date(value: Any) -> str:
    """ISO / RFC 2822 timestamps → YYYY-MM-DD; other text ("2 days ago") is kept."""
    text = str(value or "").strip()
    if not text:
        return ""
    iso = re.match(r"\d{4}-\d{2}-\d{2}", text)
    if iso:
        return iso.group(0)
    try:
        return email.utils.parsedate_to_datetime(text).date().isoformat()
    except (TypeError, ValueError, IndexError):
        return text[:40]


def _slim_search_result(raw: dict[str, Any], *, limit: int) -> dict[str, Any]:
    """Model-facing web_search result: a structured list, no duplicated blobs.

    Provider items carrying a whole-page ``content`` blob (Jina fallback,
    GigaChat answer, unparsed proxy output) become a single ``answer``.
    """
    results: list[dict[str, str]] = []
    answer = ""
    for item in raw.get("results") or []:
        if not isinstance(item, dict):
            continue
        if item.get("content"):
            answer = answer or _normalize_text(str(item["content"]))
            continue
        title = " ".join(str(item.get("title") or "").split())
        snippet = " ".join(str(item.get("snippet") or "").split())
        if snippet == title:
            snippet = ""
        entry = {
            "title": _clip(title, 200),
            "url": str(item.get("url") or ""),
            "snippet": _clip(snippet, SEARCH_SNIPPET_CHARS),
        }
        published = _short_date(item.get("published"))
        if published:
            entry["published"] = published
        results.append(entry)
        if len(results) >= limit:
            break
    out: dict[str, Any] = {
        "query": raw.get("query", ""),
        "provider": raw.get("provider", ""),
        "results": results,
    }
    if answer:
        out["answer"] = _clip(answer, SEARCH_ANSWER_CHARS)
    return out


# Providers that honour time_range (natively or through a query operator).
_TIME_RANGE_PROVIDERS = frozenset({"searxng", "brave", "tavily", "yandex", "yandex_search", "jina"})


# Account and transport failures affect other queries too. Only automatic
# routing consults this short process-local cooldown; explicitly selecting
# an engine always probes it, including after a key change.
_SEARCH_RETRY_AT: dict[str, float] = {}
_SEARCH_HEALTH_LOCK = threading.Lock()


def _duckduckgo_search(query: str, *, limit: int, timeout: int) -> dict[str, Any]:
    """Read the lightweight public results page without caching challenges."""
    url = "https://lite.duckduckgo.com/lite/?" + urllib.parse.urlencode({"q": query})
    status, html = _http_get_text(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
    if status == 202:
        raise WebFetchError("DuckDuckGo returned a challenge", status=status)
    results = []
    seen: set[str] = set()
    current = None
    for row in BeautifulSoup(html, "html.parser").select("tr"):
        anchor = row.select_one("a.result-link[href]")
        if anchor is not None:
            current = None
            target = urllib.parse.urljoin(url, str(anchor["href"]))
            parsed = urllib.parse.urlsplit(target)
            if parsed.hostname in {"lite.duckduckgo.com", "duckduckgo.com"}:
                target = urllib.parse.parse_qs(parsed.query).get("uddg", [""])[0]
            if not target.startswith(("http://", "https://")) or target in seen:
                continue
            if len(results) == limit:
                break
            current = {"title": anchor.get_text(" ", strip=True), "url": target, "snippet": ""}
            results.append(current)
            seen.add(target)
        elif current is not None:
            snippet = row.select_one(".result-snippet")
            if snippet is not None:
                current["snippet"] = snippet.get_text(" ", strip=True)
    return {"query": query, "provider": "duckduckgo", "status": status, "results": results}


def _auto_search_providers(time_range: str | None) -> list[str]:
    """Prefer local and configured search providers, prioritizing date support when needed."""
    providers: list[str] = []
    if _searxng_available():
        providers.append("searxng")
    if _brave_api_key():
        providers.append("brave")
    if _ollama_search_configured():
        providers.append("ollama")
    if _yandex_search_configured():
        providers.append("yandex")
    if _tavily_api_key():
        providers.append("tavily")
    providers.extend(("duckduckgo", "jina"))
    if _rambler_proxy_configured():
        providers.append("rambler_proxy")
    if _gigachat_configured():
        providers.append("gigachat")
    if time_range:
        # Stable sort: providers that can filter by date go first.
        providers.sort(key=lambda name: name not in _TIME_RANGE_PROVIDERS)
    return providers


def search(
    query: str,
    *,
    limit: int = 5,
    time_range: str | None = None,
    language: str | None = None,
    provider: str = "auto",
    categories: str | list[str] | None = None,
    workspace: Workspace | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Python API over web_search for other tools (news, research).

    Returns ``{query, provider, results: [{title, url, snippet, published?}],
    answer?, time_range?, time_range_applied?, cached}``; when every provider
    failed, ``{error, errors, results: []}``. ``time_range`` is day, week,
    month or year; ``categories`` (e.g. "news") reaches SearXNG only. Pass a
    ``workspace`` to use the on-disk cache.
    """
    args: dict[str, Any] = {"query": query, "limit": limit, "provider": provider, "timeout": timeout}
    if time_range:
        args["time_range"] = time_range
    if language:
        args["language"] = language
    if categories:
        args["categories"] = categories
    return _run_search(workspace, args)


def web_search(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    extra = args.get("additional_queries", [])
    if not isinstance(extra, list) or len(extra) > 7 or not all(
        isinstance(query, str) and query.strip() for query in extra
    ):
        raise ValueError("additional_queries must contain up to 7 non-empty strings")
    if not extra:
        return _run_search(workspace, args)
    queries = list(dict.fromkeys(q.strip() for q in [_require_str(args, "query"), *extra]))
    limit = args.get("limit", 3)

    def run(query: str) -> dict[str, Any]:
        try:
            return _run_search(workspace, {**args, "query": query, "limit": limit})
        except Exception as exc:
            return {"query": query, "error": str(exc), "results": []}

    with ThreadPoolExecutor(max_workers=min(4, len(queries))) as pool:
        futures = [pool.submit(copy_context().run, run, query) for query in queries]
        return {"searches": [future.result() for future in futures]}


def _run_search(workspace: Workspace | None, args: dict[str, Any]) -> dict[str, Any]:
    query = _require_str(args, "query")
    limit = max(1, min(int(args.get("limit", 5)), 20))
    provider = str(args.get("provider", "auto")).lower()
    time_range = _normalize_time_range(args.get("time_range"))
    args = {**args, "time_range": time_range}
    # Try the next engine promptly during automatic failover.
    if provider == "auto":
        args.setdefault("retry_attempts", 1)
        args.setdefault("timeout", 6)
    retry_attempts = _retry_attempts(args)
    retry_delay_seconds = _retry_delay_seconds(args)
    no_cache = bool(args.get("no_cache", False)) or workspace is None
    ttl_seconds = (
        _search_cache_ttl(query, time_range)
        if args.get("ttl_seconds") is None
        else int(args["ttl_seconds"])
    )
    cache_key = "search_v4:" + json.dumps(
        {
            "provider": provider,
            "query": query,
            "limit": limit,
            "language": args.get("language"),
            "categories": args.get("categories"),
            "time_range": time_range,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    if not no_cache:
        cached = _web_cache_get(workspace, cache_key, ttl_seconds=ttl_seconds)
        if cached is not None:
            cached["cached"] = True
            return cached

    errors: list[str] = []
    providers = _auto_search_providers(time_range) if provider == "auto" else [provider]

    for index, candidate in enumerate(providers):
        if provider == "auto":
            with _SEARCH_HEALTH_LOCK:
                retry_at = _SEARCH_RETRY_AT.get(candidate, 0)
            if retry_at > time.monotonic():
                errors.append(f"{candidate}: temporarily unavailable")
                continue
        try:
            if candidate == "searxng":
                result = _call_with_retries(
                    lambda: _searxng_search(args, query=query, limit=limit),
                    attempts=retry_attempts,
                    delay_seconds=retry_delay_seconds,
                )
            elif candidate == "duckduckgo":
                result = _duckduckgo_search(query, limit=limit, timeout=int(args.get("timeout", 30)))
            elif candidate == "jina":
                result = _call_with_retries(
                    lambda: _jina_search(
                        query=query,
                        limit=limit,
                        timeout=int(args.get("timeout", 30)),
                        time_range=time_range,
                    ),
                    attempts=retry_attempts,
                    delay_seconds=retry_delay_seconds,
                )
            elif candidate == "tavily":
                result = _call_with_retries(
                    lambda: _tavily_search(args, query=query, limit=limit),
                    attempts=retry_attempts,
                    delay_seconds=retry_delay_seconds,
                )
            elif candidate == "brave":
                result = _call_with_retries(
                    lambda: _brave_search(args, query=query, limit=limit),
                    attempts=retry_attempts,
                    delay_seconds=retry_delay_seconds,
                )
            elif candidate == "gigachat":
                result = _call_with_retries(
                    lambda: _gigachat_search(args, query=query, limit=limit),
                    attempts=retry_attempts,
                    delay_seconds=retry_delay_seconds,
                )
            elif candidate in {"rambler", "rambler_proxy"}:
                result = _call_with_retries(
                    lambda: _rambler_proxy_search(args, query=query, limit=limit),
                    attempts=retry_attempts,
                    delay_seconds=retry_delay_seconds,
                )
            elif candidate in {"yandex", "yandex_search"}:
                result = _call_with_retries(
                    lambda: _yandex_search(args, query=query, limit=limit),
                    attempts=retry_attempts,
                    delay_seconds=retry_delay_seconds,
                )
            elif candidate in {"ollama", "ollama_search"}:
                result = _call_with_retries(
                    lambda: _ollama_search(args, query=query, limit=limit),
                    attempts=retry_attempts,
                    delay_seconds=retry_delay_seconds,
                )
            else:
                raise ValueError(f"Unknown web_search provider: {candidate}")
            result = _slim_search_result(result, limit=limit)
            if provider == "auto" and index + 1 < len(providers) and not (
                result["results"] or result.get("answer")
            ):
                # SearXNG answers [] when its engines are blocked: try the next one.
                errors.append(f"{candidate}: no results")
                continue
            if time_range:
                result["time_range"] = time_range
                if candidate not in _TIME_RANGE_PROVIDERS:
                    result["time_range_applied"] = False
            if workspace is not None:
                _web_cache_put(workspace, cache_key, result)
            result["cached"] = False
            return result
        except Exception as exc:
            errors.append(f"{candidate}: {exc}")
            if provider == "auto" and candidate != "searxng":
                account_error = isinstance(exc, urllib.error.HTTPError) and exc.code in {401, 402, 403, 429}
                if account_error or _is_retryable_web_error(exc):
                    with _SEARCH_HEALTH_LOCK:
                        _SEARCH_RETRY_AT[candidate] = time.monotonic() + 60
            if candidate == "searxng":
                _mark_searxng_down()
            if provider != "auto":
                break
    return {
        "error": "web_search failed",
        "query": query,
        "provider": provider,
        "errors": errors,
        "results": [],
    }


