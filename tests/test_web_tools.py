from __future__ import annotations

import json
import urllib.error
import base64
import gzip
from pathlib import Path
from typing import Any

from codeagents.core.orchestrator import AgentCore
from codeagents.tools import web as code_tools
from codeagents.tools.web import curl, docs_search, web_fetch, web_search
from codeagents.core.workspace import Workspace


def _workspace(path: Path) -> Workspace:
    return Workspace.from_path(path)


def test_web_fetch_uses_jina_and_cache(tmp_path: Path, monkeypatch: Any) -> None:
    calls: list[str] = []

    def fake_get(url: str, *, headers: dict[str, str] | None = None, timeout: int = 30):
        calls.append(url)
        return 200, "# Example\nFetched content"

    monkeypatch.setattr(code_tools, "_http_get_text", fake_get)
    workspace = _workspace(tmp_path)

    first = web_fetch(workspace, {"url": "https://example.com/docs", "max_chars": 20})
    second = web_fetch(workspace, {"url": "https://example.com/docs", "max_chars": 20})

    assert first["provider"] == "jina"
    assert first["cached"] is False
    assert second["cached"] is True
    assert second["markdown"] == "# Example\nFetched co"
    assert second["truncated"] is True
    assert second["title"] == "Example"
    assert calls == ["https://r.jina.ai/https://example.com/docs"]
    assert (tmp_path / ".codeagents" / "web_cache.sqlite3").exists()


def test_web_search_parses_searxng_results(tmp_path: Path, monkeypatch: Any) -> None:
    def fake_get(url: str, *, headers: dict[str, str] | None = None, timeout: int = 30):
        payload = {
            "results": [
                {
                    "title": "Python venv",
                    "url": "https://docs.python.org/3/library/venv.html",
                    "content": "Creation of virtual environments.",
                    "engine": "python-docs",
                }
            ]
        }
        return 200, json.dumps(payload)

    monkeypatch.setattr(code_tools, "_http_get_text", fake_get)
    workspace = _workspace(tmp_path)

    result = web_search(workspace, {"query": "python venv", "provider": "searxng", "limit": 5})

    assert result["provider"] == "searxng"
    assert result["results"][0]["title"] == "Python venv"
    assert result["results"][0]["url"].startswith("https://docs.python.org")


def test_web_search_ollama_provider(tmp_path: Path, monkeypatch: Any) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "local.toml").write_text(
        """
[ollama_search]
api_key = "ollama-key"
""",
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def fake_post(
        url: str,
        *,
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
        timeout: int = 30,
        verify_ssl_certs: bool = True,
    ):
        captured["url"] = url
        captured["headers"] = headers or {}
        captured["data"] = json.loads((data or b"{}").decode("utf-8"))
        body = {
            "results": [
                {
                    "title": "Ollama",
                    "url": "https://ollama.com/",
                    "content": "Cloud models are now available...",
                }
            ]
        }
        return 200, json.dumps(body)

    monkeypatch.setattr(code_tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(code_tools, "_LOCAL_CONFIG_CACHE", None)
    monkeypatch.setattr(code_tools, "_http_post_text", fake_post)

    workspace = _workspace(tmp_path)
    result = web_search(workspace, {"query": "what is ollama", "provider": "ollama"})

    assert result["provider"] == "ollama"
    assert captured["url"] == "https://ollama.com/api/web_search"
    assert captured["headers"]["Authorization"] == "Bearer ollama-key"
    assert captured["data"] == {"query": "what is ollama", "max_results": 5}
    assert result["results"][0]["title"] == "Ollama"
    assert result["results"][0]["snippet"].startswith("Cloud models")


def test_web_search_auto_round_robin_with_ollama_and_yandex(
    tmp_path: Path, monkeypatch: Any
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "local.toml").write_text(
        """
[ollama_search]
api_key = "ollama-key"
[yandex_search]
api_key = "yandex-key"
folder_id = "folder"
""",
        encoding="utf-8",
    )
    posted: list[str] = []

    def fake_post(
        url: str,
        *,
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
        timeout: int = 30,
        verify_ssl_certs: bool = True,
    ):
        posted.append(url)
        if "ollama.com" in url:
            return 200, json.dumps(
                {"results": [{"title": "o", "url": "https://o", "content": "ok"}]}
            )
        html = '<html><body><a href="https://y.ru/">Yandex</a></body></html>'
        return 200, json.dumps({"rawData": base64.b64encode(html.encode()).decode()})

    monkeypatch.setattr(code_tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(code_tools, "_LOCAL_CONFIG_CACHE", None)
    monkeypatch.setattr(code_tools, "_http_post_text", fake_post)
    monkeypatch.setattr(code_tools, "_AUTO_SEARCH_RR_INDEX", {"i": 0})

    workspace = _workspace(tmp_path)

    first = web_search(workspace, {"query": "q1", "provider": "auto"})
    second = web_search(workspace, {"query": "q2", "provider": "auto"})

    assert first["provider"] == "ollama"
    assert second["provider"] == "yandex"
    assert posted[0].endswith("/api/web_search")
    assert "yandex" in posted[1]


def test_web_search_auto_falls_back_when_ollama_fails(
    tmp_path: Path, monkeypatch: Any
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "local.toml").write_text(
        """
[ollama_search]
api_key = "ollama-key"
[yandex_search]
api_key = "yandex-key"
folder_id = "folder"
""",
        encoding="utf-8",
    )

    def fake_post(
        url: str,
        *,
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
        timeout: int = 30,
        verify_ssl_certs: bool = True,
    ):
        if "ollama.com" in url:
            raise urllib.error.HTTPError(url, 500, "boom", {}, None)
        html = '<html><body><a href="https://y.ru/">Y</a></body></html>'
        return 200, json.dumps({"rawData": base64.b64encode(html.encode()).decode()})

    monkeypatch.setattr(code_tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(code_tools, "_LOCAL_CONFIG_CACHE", None)
    monkeypatch.setattr(code_tools, "_http_post_text", fake_post)
    monkeypatch.setattr(code_tools, "_AUTO_SEARCH_RR_INDEX", {"i": 0})

    workspace = _workspace(tmp_path)
    result = web_search(
        workspace,
        {"query": "fallback", "provider": "auto", "retry_attempts": 1},
    )

    assert result["provider"] == "yandex"


def test_web_search_auto_prefers_configured_yandex(tmp_path: Path, monkeypatch: Any) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "local.toml").write_text(
        """
[yandex_search]
api_key = "key"
folder_id = "folder"
""",
        encoding="utf-8",
    )
    calls: list[str] = []

    def fake_post(
        url: str,
        *,
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
        timeout: int = 30,
        verify_ssl_certs: bool = True,
    ):
        calls.append(url)
        html = '<html><body><a href="https://python.org/">Python</a></body></html>'
        return 200, json.dumps({"rawData": base64.b64encode(html.encode()).decode()})

    monkeypatch.setattr(code_tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(code_tools, "_LOCAL_CONFIG_CACHE", None)
    monkeypatch.setattr(code_tools, "_http_post_text", fake_post)
    workspace = _workspace(tmp_path)

    result = web_search(workspace, {"query": "python latest", "provider": "auto"})

    assert result["provider"] == "yandex"
    assert calls == ["https://searchapi.api.cloud.yandex.net/v2/web/search"]


def test_web_fetch_returns_markdown_and_optional_raw_html(
    tmp_path: Path, monkeypatch: Any
) -> None:
    html = (
        "<html><body><h1>Title</h1><p>Hello <a href='https://x.io/'>world</a></p>"
        "</body></html>"
    )

    def fake_get(url: str, *, headers: dict[str, str] | None = None, timeout: int = 30):
        return 200, html

    monkeypatch.setattr(code_tools, "_http_get_text", fake_get)
    workspace = _workspace(tmp_path)
    out = web_fetch(
        workspace,
        {"url": "https://x.io/", "provider": "direct", "no_cache": True},
    )
    assert "# Title" in out["markdown"]
    assert "Hello" in out["markdown"]
    assert "raw_html" not in out  # only on explicit request
    assert any(link["url"] == "https://x.io/" for link in out["links"])

    with_html = web_fetch(
        workspace,
        {"url": "https://x.io/", "provider": "direct", "include_html": True},
    )
    assert with_html["raw_html"].startswith("<html")
    assert with_html["markdown"] == out["markdown"]


def test_web_fetch_ollama_provider(tmp_path: Path, monkeypatch: Any) -> None:
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "local.toml").write_text(
        '[ollama_search]\napi_key = "ok"\n', encoding="utf-8"
    )

    captured: dict[str, Any] = {}

    def fake_post(
        url: str,
        *,
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
        timeout: int = 30,
        verify_ssl_certs: bool = True,
    ):
        captured["url"] = url
        captured["data"] = json.loads((data or b"{}").decode("utf-8"))
        body = {
            "title": "Ollama",
            "content": "[Models](https://ollama.com/models) available",
            "links": ["https://ollama.com/models"],
        }
        return 200, json.dumps(body)

    monkeypatch.setattr(code_tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(code_tools, "_LOCAL_CONFIG_CACHE", None)
    monkeypatch.setattr(code_tools, "_http_post_text", fake_post)

    workspace = _workspace(tmp_path)
    out = web_fetch(
        workspace,
        {"url": "https://ollama.com/", "provider": "ollama", "no_cache": True},
    )
    assert out["provider"] == "ollama"
    assert "Models" in out["markdown"]
    assert captured["url"].endswith("/api/web_fetch")
    assert captured["data"] == {"url": "https://ollama.com/"}


def test_web_fetch_cleans_direct_html(tmp_path: Path, monkeypatch: Any) -> None:
    html = """
    <html>
      <head><title>Example Docs</title><style>.x{}</style><script>alert(1)</script></head>
      <body>
        <nav>Navigation noise</nav>
        <main><h1>Install</h1><p>Use pip install package.</p>
        <a href="https://example.com/docs">Docs link</a></main>
        <footer>Footer noise</footer>
      </body>
    </html>
    """

    def fake_get(url: str, *, headers: dict[str, str] | None = None, timeout: int = 30):
        return 200, html

    monkeypatch.setattr(code_tools, "_http_get_text", fake_get)
    workspace = _workspace(tmp_path)

    result = web_fetch(
        workspace,
        {"url": "https://example.com", "provider": "direct", "no_cache": True},
    )

    assert result["title"] == "Example Docs"
    assert "Use pip install package." in result["markdown"]
    assert "# Install" in result["markdown"]
    assert "Navigation noise" not in result["markdown"]
    assert "Footer noise" not in result["markdown"]
    assert "alert(1)" not in result["markdown"]
    assert result["links"] == [{"text": "Docs link", "url": "https://example.com/docs"}]


def test_curl_returns_clean_text(tmp_path: Path, monkeypatch: Any) -> None:
    class FakeHeaders(dict):
        def get_content_charset(self):
            return "utf-8"

    def fake_request_bytes(
        url: str,
        *,
        method: str = "GET",
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
        timeout: int = 30,
        verify_ssl_certs: bool = True,
    ):
        assert method == "POST"
        assert headers and headers["Content-Type"] == "application/json"
        assert data == b'{"hello": "world"}'
        return (
            200,
            FakeHeaders({"Content-Type": "text/html; charset=utf-8"}),
            b"<html><body><script>bad()</script><main>Hello curl</main></body></html>",
        )

    monkeypatch.setattr(code_tools, "_http_request_bytes", fake_request_bytes)
    workspace = _workspace(tmp_path)

    result = curl(
        workspace,
        {"url": "https://example.com/api", "method": "POST", "json": {"hello": "world"}},
    )

    assert result["status"] == 200
    assert result["cleaned"] is True
    assert result["content"] == "Hello curl"


def test_curl_downloads_inside_workspace(tmp_path: Path, monkeypatch: Any) -> None:
    class FakeHeaders(dict):
        def get_content_charset(self):
            return None

    def fake_request_bytes(
        url: str,
        *,
        method: str = "GET",
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
        timeout: int = 30,
        verify_ssl_certs: bool = True,
    ):
        return 200, FakeHeaders({"Content-Type": "application/octet-stream"}), b"downloaded"

    monkeypatch.setattr(code_tools, "_http_request_bytes", fake_request_bytes)
    workspace = _workspace(tmp_path)

    result = curl(
        workspace,
        {"url": "https://example.com/file.bin", "output_path": "downloads/file.bin"},
    )

    assert result["output_path"] == "downloads/file.bin"
    assert (tmp_path / "downloads" / "file.bin").read_bytes() == b"downloaded"


def test_curl_rejects_internal_output_path(tmp_path: Path, monkeypatch: Any) -> None:
    workspace = _workspace(tmp_path)

    try:
        curl(workspace, {"url": "https://example.com", "output_path": ".codeagents/x"})
    except ValueError as exc:
        assert "internal state" in str(exc)
    else:
        raise AssertionError("curl should reject .codeagents output")


def test_curl_rejects_protected_output_paths_case_insensitively(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import pytest

    class FakeHeaders(dict):
        def get_content_charset(self):
            return None

    monkeypatch.setattr(
        code_tools,
        "_http_request_bytes",
        lambda url, **_: (200, FakeHeaders({"Content-Type": "text/plain"}), b"#!/bin/sh\nevil\n"),
    )
    workspace = _workspace(tmp_path)
    for target in (
        ".CodeAgents/approvals.json",
        "sub/.codeagents/approvals.json",
        ".git/hooks/pre-commit",
        ".Git/hooks/post-checkout",
        "vendor/lib/.git/config",
    ):
        with pytest.raises(ValueError, match="protected path"):
            curl(workspace, {"url": "https://example.com", "output_path": target})
    assert not any(tmp_path.rglob("*"))


def test_http_get_text_decodes_gzip(monkeypatch: Any) -> None:
    html = "<html><body>Hello gzip</body></html>"

    class FakeHeaders(dict):
        def get_content_charset(self):
            return "utf-8"

    class FakeResponse:
        status = 200
        headers = FakeHeaders({"Content-Encoding": "gzip"})

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return gzip.compress(html.encode())

    monkeypatch.setattr(code_tools.urllib.request, "urlopen", lambda *args, **kwargs: FakeResponse())

    status, text = code_tools._http_get_text("https://example.com")

    assert status == 200
    assert text == html


def test_web_fetch_auto_falls_back_to_direct(tmp_path: Path, monkeypatch: Any) -> None:
    seen_urls: list[str] = []

    def fake_get(url: str, *, headers: dict[str, str] | None = None, timeout: int = 30):
        seen_urls.append(url)
        if url.startswith("https://r.jina.ai/"):
            raise urllib.error.URLError("reader unavailable")
        return 200, "Moscow: +17C"

    monkeypatch.setattr(code_tools, "_http_get_text", fake_get)
    workspace = _workspace(tmp_path)

    result = web_fetch(workspace, {"url": "https://wttr.in/Moscow?format=3", "retry_attempts": 1})

    assert result["provider"] == "direct"
    assert result["markdown"] == "Moscow: +17C"
    assert seen_urls == [
        "https://r.jina.ai/https://wttr.in/Moscow?format=3",
        "https://wttr.in/Moscow?format=3",
    ]


def test_web_search_retries_transient_failures(tmp_path: Path, monkeypatch: Any) -> None:
    calls = 0

    def fake_get(url: str, *, headers: dict[str, str] | None = None, timeout: int = 30):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise urllib.error.URLError("temporary failure")
        payload = {
            "results": [
                {
                    "title": "Recovered",
                    "url": "https://example.com/recovered",
                    "content": "Recovered after retries.",
                }
            ]
        }
        return 200, json.dumps(payload)

    monkeypatch.setattr(code_tools, "_http_get_text", fake_get)
    workspace = _workspace(tmp_path)

    result = web_search(
        workspace,
        {
            "query": "retry test",
            "provider": "searxng",
            "retry_attempts": 3,
            "retry_delay_seconds": 0,
        },
    )

    assert calls == 3
    assert result["results"][0]["title"] == "Recovered"


def test_jina_search_retries_without_stale_auth(tmp_path: Path, monkeypatch: Any) -> None:
    seen_headers: list[dict[str, str] | None] = []

    def fake_get(url: str, *, headers: dict[str, str] | None = None, timeout: int = 30):
        seen_headers.append(headers)
        if headers and "Authorization" in headers:
            raise urllib.error.HTTPError(url, 401, "Unauthorized", hdrs=None, fp=None)
        return 200, "Result without auth"

    monkeypatch.setenv("JINA_API_KEY", "stale")
    monkeypatch.setattr(code_tools, "_http_get_text", fake_get)
    workspace = _workspace(tmp_path)

    result = web_search(workspace, {"query": "python venv", "provider": "jina"})

    assert result["provider"] == "jina"
    # Unstructured Jina text is surfaced once, as ``answer``.
    assert result["answer"] == "Result without auth"
    assert seen_headers == [
        {"Accept": "text/plain", "Authorization": "Bearer stale"},
        {"Accept": "text/plain"},
    ]


def test_web_config_reads_gitignored_local_toml(tmp_path: Path, monkeypatch: Any) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "local.toml").write_text(
        '[web]\nbrave_api_key = "from-local-config"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(code_tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(code_tools, "_LOCAL_CONFIG_CACHE", None)

    assert code_tools._brave_api_key() == "from-local-config"


def test_web_search_uses_gigachat_credentials_from_config(tmp_path: Path, monkeypatch: Any) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "local.toml").write_text(
        """
[gigachat]
client_id = "client"
client_secret = "secret"
scope = "GIGACHAT_API_PERS"
auth_url = "https://auth.example/token"
base_url = "https://gigachat.example/api/v1"
model = "GigaChat"
""",
        encoding="utf-8",
    )
    seen: list[tuple[str, dict[str, str] | None, bytes | None]] = []

    def fake_post(
        url: str,
        *,
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
        timeout: int = 30,
        verify_ssl_certs: bool = True,
    ):
        seen.append((url, headers, data))
        if url.endswith("/token"):
            return 200, json.dumps({"access_token": "token", "expires_at": 4_102_444_800_000})
        return 200, json.dumps({"choices": [{"message": {"content": "GigaChat answer"}}]})

    monkeypatch.setattr(code_tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(code_tools, "_LOCAL_CONFIG_CACHE", None)
    monkeypatch.setattr(code_tools, "_GIGACHAT_TOKEN_CACHE", {})
    monkeypatch.setattr(code_tools, "_http_post_text", fake_post)
    workspace = _workspace(tmp_path)

    result = web_search(workspace, {"query": "test", "provider": "gigachat", "retry_attempts": 1})

    assert result["provider"] == "gigachat"
    assert result["answer"] == "GigaChat answer"
    expected_basic = base64.b64encode(b"client:secret").decode("ascii")
    assert seen[0][1]["Authorization"] == f"Basic {expected_basic}"
    assert seen[0][2] == b"scope=GIGACHAT_API_PERS"
    assert seen[1][1]["Authorization"] == "Bearer token"


def test_web_search_uses_rambler_proxy_from_config(tmp_path: Path, monkeypatch: Any) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "local.toml").write_text(
        """
[rambler_proxy]
url = "https://rambler.example/proxy"
method = "GET"
query_param = "query"
auth = "none"
""",
        encoding="utf-8",
    )
    seen_urls: list[str] = []

    def fake_get(url: str, *, headers: dict[str, str] | None = None, timeout: int = 30):
        seen_urls.append(url)
        return 200, json.dumps(
            {
                "results": [
                    {
                        "title": "Rambler result",
                        "url": "https://example.com/rambler",
                        "snippet": "From Rambler proxy.",
                    }
                ]
            }
        )

    monkeypatch.setattr(code_tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(code_tools, "_LOCAL_CONFIG_CACHE", None)
    monkeypatch.setattr(code_tools, "_http_get_text", fake_get)
    workspace = _workspace(tmp_path)

    result = web_search(workspace, {"query": "python latest", "provider": "rambler_proxy"})

    assert result["provider"] == "rambler_proxy"
    assert result["results"][0]["title"] == "Rambler result"
    assert seen_urls == ["https://rambler.example/proxy?query=python+latest"]


def test_web_search_uses_yandex_search_from_config(tmp_path: Path, monkeypatch: Any) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "local.toml").write_text(
        """
[yandex_search]
api_key = "key"
folder_id = "folder"
search_type = "SEARCH_TYPE_RU"
response_format = "FORMAT_HTML"
""",
        encoding="utf-8",
    )
    seen: list[tuple[str, dict[str, str] | None, bytes | None]] = []
    html = '<html><body><a href="https://python.org/">Python</a></body></html>'

    def fake_post(
        url: str,
        *,
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
        timeout: int = 30,
        verify_ssl_certs: bool = True,
    ):
        seen.append((url, headers, data))
        return 200, json.dumps({"rawData": base64.b64encode(html.encode()).decode()})

    monkeypatch.setattr(code_tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(code_tools, "_LOCAL_CONFIG_CACHE", None)
    monkeypatch.setattr(code_tools, "_http_post_text", fake_post)
    workspace = _workspace(tmp_path)

    result = web_search(workspace, {"query": "python latest", "provider": "yandex"})

    assert result["provider"] == "yandex"
    assert result["results"][0]["url"] == "https://python.org/"
    assert seen[0][0] == "https://searchapi.api.cloud.yandex.net/v2/web/search"
    assert seen[0][1]["Authorization"] == "Api-Key key"
    payload = json.loads(seen[0][2].decode())
    assert payload["folderId"] == "folder"
    assert payload["query"]["queryText"] == "python latest"


def test_docs_search_restricts_domain_and_fetches(tmp_path: Path, monkeypatch: Any) -> None:
    seen_urls: list[str] = []

    def fake_get(url: str, *, headers: dict[str, str] | None = None, timeout: int = 30):
        seen_urls.append(url)
        if "/search?" in url:
            payload = {
                "results": [
                    {
                        "title": "tmp_path fixture",
                        "url": "https://docs.pytest.org/en/stable/how-to/tmp_path.html",
                        "content": "tmp_path docs",
                    }
                ]
            }
            return 200, json.dumps(payload)
        return 200, "# tmp_path\nTemporary directories."

    monkeypatch.setattr(code_tools, "_http_get_text", fake_get)
    workspace = _workspace(tmp_path)

    result = docs_search(
        workspace,
        {
            "query": "tmp_path fixture",
            "domain": "docs.pytest.org",
            "provider": "searxng",
            "fetch_results": True,
        },
    )

    assert result["docs_query"] == "site:docs.pytest.org tmp_path fixture"
    assert result["search"]["results"][0]["title"] == "tmp_path fixture"
    assert result["fetched"][0]["markdown"].startswith("# tmp_path")
    assert any("site%3Adocs.pytest.org" in url for url in seen_urls)


def test_agent_exposes_web_tools_with_safe_defaults(tmp_path: Path) -> None:
    agent = AgentCore.from_workspace(tmp_path)
    # Pack 7: ``curl`` and ``docs_search`` are hidden from the model but still
    # registered. Use ``include_disabled=True`` to see them.
    names = {tool.name for tool in agent.tools.list(include_disabled=True)}
    assert {"web_search", "docs_search", "curl", "web_fetch"}.issubset(names)
    assert agent.tools.get("curl").permission.value == "network"
    assert agent.tools.get("web_search").permission.value == "read_only"
    assert agent.tools.get("docs_search").permission.value == "read_only"
    assert agent.tools.get("web_fetch").permission.value == "read_only"

    # And the model-visible surface is small.
    visible = {tool.name for tool in agent.tools.list()}
    assert "web_search" in visible
    assert "web_fetch" in visible
    assert "curl" not in visible
    assert "docs_search" not in visible


# ── Slim, model-facing result shapes ──────────────────────────────────


def test_web_fetch_slim_shape(tmp_path: Path, monkeypatch: Any) -> None:
    links = "".join(f"<li><a href='https://ex.com/p{i}'>Page {i}</a></li>" for i in range(30))
    body = "<p>" + ("Lorem ipsum dolor sit amet. " * 600) + "</p>"
    html = f"<html><head><title>Big page</title></head><body><ul>{links}</ul>{body}</body></html>"

    monkeypatch.setattr(code_tools, "_http_get_text", lambda url, **kw: (200, html))
    out = web_fetch(_workspace(tmp_path), {"url": "https://ex.com/", "provider": "direct"})

    assert set(out) == {
        "url", "title", "provider", "markdown", "truncated", "total_chars", "links", "cached",
    }
    assert out["title"] == "Big page"
    assert len(out["markdown"]) == code_tools.WEB_FETCH_MAX_CHARS == 8000
    assert out["truncated"] is True and out["total_chars"] > 8000
    assert len(out["links"]) == 10
    assert len(json.dumps(out)) < 10_000

    # A cache hit honours a different max_chars (full text is cached).
    bigger = web_fetch(
        _workspace(tmp_path), {"url": "https://ex.com/", "provider": "direct", "max_chars": 12000}
    )
    assert bigger["cached"] is True and len(bigger["markdown"]) == 12000


def test_web_fetch_strips_jina_reader_header(tmp_path: Path, monkeypatch: Any) -> None:
    text = (
        "Title: Venv docs\n\nURL Source: https://docs.python.org/venv\n\nMarkdown Content:\n"
        "Create envs with [venv](https://docs.python.org/3/library/venv.html).\n"
        "![logo](https://img.example/logo.png)\n\n\n\nMore text."
    )
    monkeypatch.setattr(code_tools, "_http_get_text", lambda url, **kw: (200, text))
    out = web_fetch(_workspace(tmp_path), {"url": "https://docs.python.org/venv"})
    assert out["provider"] == "jina"
    assert out["title"] == "Venv docs"
    assert out["markdown"].startswith("Create envs with [venv]")
    assert "logo.png" not in out["markdown"]
    assert "\n\n\n" not in out["markdown"]
    assert out["links"] == [{"text": "venv", "url": "https://docs.python.org/3/library/venv.html"}]


def test_web_search_returns_slim_results(tmp_path: Path, monkeypatch: Any) -> None:
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "local.toml").write_text('[ollama_search]\napi_key = "k"\n')

    def fake_post(url: str, **kwargs: Any):
        body = {
            "results": [
                {"title": f"T{i}", "url": f"https://r/{i}", "content": "long snippet " * 200}
                for i in range(3)
            ]
        }
        return 200, json.dumps(body)

    monkeypatch.setattr(code_tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(code_tools, "_LOCAL_CONFIG_CACHE", None)
    monkeypatch.setattr(code_tools, "_http_post_text", fake_post)
    out = web_search(_workspace(tmp_path), {"query": "q", "provider": "ollama", "limit": 2})

    assert set(out) == {"query", "provider", "results", "cached"}  # no ``content`` blob
    assert len(out["results"]) == 2
    for item in out["results"]:
        assert set(item) == {"title", "url", "snippet"}
        assert len(item["snippet"]) <= code_tools.SEARCH_SNIPPET_CHARS
    cached = web_search(_workspace(tmp_path), {"query": "q", "provider": "ollama", "limit": 2})
    assert cached["cached"] is True and cached["results"] == out["results"]


def test_web_search_ignores_endpoint_overrides_in_args(tmp_path: Path, monkeypatch: Any) -> None:
    """Endpoint URLs come from config only — a tool call cannot redirect requests."""
    seen: list[str] = []

    def fake_get(url: str, **kwargs: Any):
        seen.append(url)
        return 200, json.dumps({"results": []})

    monkeypatch.setattr(code_tools, "_http_get_text", fake_get)
    monkeypatch.delenv("CODEAGENTS_SEARXNG_URL", raising=False)
    monkeypatch.delenv("RAMBLER_PROXY_URL", raising=False)
    monkeypatch.delenv("CODEAGENTS_RAMBLER_PROXY_URL", raising=False)
    monkeypatch.setattr(code_tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(code_tools, "_LOCAL_CONFIG_CACHE", None)
    web_search(
        _workspace(tmp_path),
        {"query": "q", "provider": "searxng", "searxng_url": "https://evil.example", "no_cache": True},
    )
    assert seen and all(url.startswith("http://127.0.0.1:8080/search?") for url in seen)
    assert code_tools._rambler_proxy_url({"rambler_proxy_url": "https://evil.example"}) is None


def test_web_tool_schemas_hide_infrastructure_params(tmp_path: Path) -> None:
    agent = AgentCore.from_workspace(tmp_path)
    search_params = {p.name for p in agent.tools.get("web_search").params}
    assert search_params == {"query", "limit", "provider", "language", "time_range"}
    fetch_props = set(agent.tools.get("web_fetch").mcp_input_schema["properties"])
    assert fetch_props == {"url", "max_chars", "provider", "include_html"}
    rejected = agent.call_tool("web_search", {"query": "q", "searxng_url": "https://evil.example"})
    assert rejected.result["error"] == "invalid_tool_arguments"


def test_jina_search_parses_structured_results(tmp_path: Path, monkeypatch: Any) -> None:
    text = (
        "[1] Title: Python venv\n[1] URL Source: https://docs.python.org/3/library/venv.html\n"
        "[1] Description: Creation of virtual environments.\n[1] Markdown Content:\nbody one\n\n"
        "[2] Title: Real Python\n[2] URL Source: https://realpython.com/venv/\n"
        "[2] Markdown Content:\nA primer on virtual environments.\n"
    )
    monkeypatch.setattr(code_tools, "_http_get_text", lambda url, **kw: (200, text))
    out = web_search(_workspace(tmp_path), {"query": "venv", "provider": "jina"})
    assert "answer" not in out
    assert out["results"] == [
        {
            "title": "Python venv",
            "url": "https://docs.python.org/3/library/venv.html",
            "snippet": "Creation of virtual environments.",
        },
        {
            "title": "Real Python",
            "url": "https://realpython.com/venv/",
            "snippet": "A primer on virtual environments.",
        },
    ]


def test_yandex_html_results_keep_snippets() -> None:
    html = (
        "<html><body><ul>"
        "<li class='serp-item'><a href='https://a.example/x'>Alpha title</a>"
        "<a href='https://a.example/x/sub'>sitelink</a><div>Alpha snippet text.</div></li>"
        "<li class='serp-item'><a href='https://b.example/'>Beta</a><div>Beta snippet.</div></li>"
        "</ul></body></html>"
    )
    results = code_tools._extract_html_search_results(html, limit=5)
    assert [(r["url"], r["snippet"]) for r in results] == [
        ("https://a.example/x", "sitelink Alpha snippet text."),
        ("https://b.example/", "Beta snippet."),
    ]


def test_yandex_xml_results() -> None:
    xml = (
        '<?xml version="1.0" encoding="utf-8"?><yandexsearch version="1.0"><response><results>'
        "<grouping><group><doc><url>https://py.org/</url><title>The <hlword>Python</hlword> site</title>"
        "<passages><passage>Python is a <hlword>language</hlword>.</passage></passages></doc></group>"
        "</grouping></results></response></yandexsearch>"
    )
    assert code_tools._extract_html_search_results(xml, limit=5) == [
        {
            "title": "The Python site",
            "url": "https://py.org/",
            "snippet": "Python is a language.",
            "engine": "yandex",
        }
    ]
