"""chg-net: network tools under a NETWORK permission + SSRF guard."""

from __future__ import annotations

import socket
import threading
import urllib.request
from pathlib import Path
from typing import Any

import httpx
import pytest

from codeagents.core.orchestrator import AgentCore
from codeagents.core.permissions import (
    NetworkMode,
    NetworkPolicy,
    Permission,
    PermissionPolicy,
    default_policy_path,
    load_permission_policy,
    network_target,
)
from codeagents.core.workspace import Workspace
from codeagents.tools import netguard
from codeagents.tools import pdf as pdf_mod
from codeagents.tools import web


# ── policy ────────────────────────────────────────────────────────────


def test_default_policy_keeps_web_usable() -> None:
    policy = load_permission_policy(default_policy_path())
    assert policy.network.mode == NetworkMode.ALWAYS
    assert policy.network.block_private is True
    assert policy.requires_confirmation(Permission.NETWORK) is False
    assert policy.sandbox.bash is True


def test_policy_file_modes_and_legacy_switch(tmp_path: Path) -> None:
    path = tmp_path / "permissions.toml"
    path.write_text(
        '[permissions]\nallow_network = true\n[network]\npolicy = "never"\n'
        'allow_domains = ["arxiv.org", "https://wttr.in/Moscow", "*.python.org"]\n',
        encoding="utf-8",
    )
    policy = load_permission_policy(path)
    assert policy.network.mode == NetworkMode.NEVER
    assert policy.network.allow_domains == ("arxiv.org", "wttr.in", "python.org")

    # The legacy ``allow_network = false`` alone means "ask"…
    path.write_text("[permissions]\nallow_network = false\n", encoding="utf-8")
    assert load_permission_policy(path).network.mode == NetworkMode.ASK
    # …and is honoured even next to policy = "always".
    path.write_text(
        '[permissions]\nallow_network = false\n[network]\npolicy = "always"\n', encoding="utf-8"
    )
    assert load_permission_policy(path).network.mode == NetworkMode.ASK

    path.write_text('[network]\npolicy = "sometimes"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="always, ask or never"):
        load_permission_policy(path)


def test_network_policy_decide() -> None:
    policy = NetworkPolicy(mode=NetworkMode.ASK, allow_domains=("arxiv.org",))
    assert policy.decide("arxiv.org") == "allow"
    assert policy.decide("export.arxiv.org") == "allow"
    assert policy.decide("evilarxiv.org") == "ask"
    assert policy.decide(None) == "ask"
    never = NetworkPolicy(mode=NetworkMode.NEVER, allow_domains=("wttr.in",))
    assert never.decide("wttr.in") == "allow"
    assert never.decide("example.com") == "deny"
    assert NetworkPolicy().decide("example.com") == "allow"


def test_network_target() -> None:
    assert network_target("web_fetch", {"url": "https://Docs.Python.org/3/"}) == (
        True,
        "docs.python.org",
    )
    assert network_target("web_search", {"query": "weather"}) == (True, None)
    assert network_target("paper_search", {"query": "x"}) == (True, None)
    assert network_target("read_pdf", {"url": "2401.12345"}) == (True, "arxiv.org")
    assert network_target("read_pdf", {"url": "export.arxiv.org/abs/2401.12345"}) == (
        True,
        "arxiv.org",
    )
    assert network_target("read_pdf", {"path": "2401.12345"}) == (True, "arxiv.org")
    assert network_target("read_pdf", {"url": "https://example.org/a.pdf"}) == (
        True,
        "example.org",
    )
    # A PMCID is read from Europe PMC's full-text API.
    assert network_target("read_pdf", {"url": "PMC1234567"}) == (True, "www.ebi.ac.uk")
    assert network_target(
        "read_pdf", {"url": "https://europepmc.org/article/PMC/PMC1234567"}
    ) == (True, "www.ebi.ac.uk")
    # A local PDF never goes online, whatever the policy.
    assert network_target("read_pdf", {"path": "papers/a.pdf"}) == (False, None)


def _agent(tmp_path: Path, network: NetworkPolicy, *, allow_network: bool = True) -> AgentCore:
    return AgentCore(
        workspace=Workspace.from_path(tmp_path),
        policy=PermissionPolicy(allow_network=allow_network, network=network),
    )


def test_ask_policy_prompts_and_remembers_per_host(tmp_path: Path) -> None:
    agent = _agent(tmp_path, NetworkPolicy(mode=NetworkMode.ASK, allow_domains=("wttr.in",)))
    spec = agent.tools.get("web_fetch")
    ask, _ = agent._confirmation_requirements("web_fetch", {"url": "https://example.com/"}, spec)
    assert ask is True
    allowed, _ = agent._confirmation_requirements(
        "web_fetch", {"url": "https://wttr.in/Moscow?format=3"}, spec
    )
    assert allowed is False
    assert agent._remember_supported("web_fetch", {"url": "https://example.com/"})
    label = agent._persist_remembered_approval("web_fetch", {"url": "https://example.com/x"}, spec)
    assert label == "network access to example.com"
    again, _ = agent._confirmation_requirements("web_fetch", {"url": "https://example.com/y"}, spec)
    assert again is False
    other, _ = agent._confirmation_requirements("web_fetch", {"url": "https://other.org/"}, spec)
    assert other is True
    # Host-less tools remember per tool; a local read_pdf never asks.
    search = agent.tools.get("web_search")
    assert agent.call_tool("web_search", {"query": "x"}).confirmation_required is True
    agent._persist_remembered_approval("web_search", {"query": "x"}, search)
    assert agent._confirmation_requirements("web_search", {"query": "y"}, search) == (False, "")
    pdf = agent.tools.get("read_pdf")
    assert agent._confirmation_requirements("read_pdf", {"path": "a.pdf"}, pdf) == (False, "")


def test_never_policy_refuses_without_calling_the_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("no HTTP under policy=never")

    monkeypatch.setattr(web, "_download", boom)
    monkeypatch.setattr(web, "_http_get_text", boom)
    monkeypatch.setattr(web, "_http_post_text", boom)
    agent = _agent(tmp_path, NetworkPolicy(mode=NetworkMode.NEVER))
    result = agent.call_tool("web_fetch", {"url": "https://example.com/"})
    assert result.confirmation_required is False
    assert result.result["error"] == "network_disabled"
    assert "never" in result.result["message_to_model"]
    assert agent.call_tool("web_search", {"query": "q"}).result["error"] == "network_disabled"
    # A local PDF still reads under "never".
    local = agent.call_tool("read_pdf", {"path": "missing.pdf"})
    assert "network_disabled" not in str(local.result)


def test_always_policy_runs_web_tools_without_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        web,
        "_download",
        lambda url, **_k: {
            "url": url,
            "status": 200,
            "content_type": "text/plain",
            "body": b"# T\n\nhello",
            "truncated": False,
        },
    )
    agent = _agent(tmp_path, NetworkPolicy())
    result = agent.call_tool("web_fetch", {"url": "https://example.com/", "max_chars": 50})
    assert result.confirmation_required is False
    assert "hello" in result.result["markdown"]


def test_web_tools_visible_in_every_mode(tmp_path: Path) -> None:
    from codeagents.core.orchestrator import _allowed_permissions_for_mode

    agent = AgentCore.from_workspace(tmp_path)
    for mode in ("ask", "plan", "research", "agent"):
        names = {
            s.name
            for s in agent._agent_tools_as_specs(
                allowed_permissions=_allowed_permissions_for_mode(mode), mode=mode
            )
        }
        assert {"web_search", "web_fetch", "paper_search", "read_pdf"} <= names, mode
        assert ("bash" in names) == (mode in {"agent", "plan"})


# ── SSRF guard ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/x",
        "gopher://example.com/",
        "http://localhost:8765/chats",
        "http://api.localhost/",
        "http://127.0.0.1/",
        "http://127.1/",
        "http://2130706433/",
        "http://0x7f.1/",
        "http://10.0.0.1/",
        "http://192.168.1.1/admin",
        "http://172.16.0.5/",
        "http://100.64.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]:8080/",
        "http://[::ffff:127.0.0.1]/",
        "http://[fd00:ec2::254]/",
        "http://0.0.0.0/",
    ],
)
def test_check_url_blocks_local_and_non_http(url: str) -> None:
    with pytest.raises(netguard.BlockedURLError):
        netguard.check_url(url, allow_private=False)


def test_check_url_allows_public_and_respects_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    netguard.check_url("https://example.com/page", allow_private=False)
    netguard.check_url("http://8.8.8.8/", allow_private=False)
    monkeypatch.setattr(netguard, "_getaddrinfo", lambda host, port: ["93.184.215.14", "10.1.2.3"])
    with pytest.raises(netguard.BlockedURLError, match="10.1.2.3"):
        netguard.check_url("https://rebind.example/", allow_private=False)


def test_private_urls_allowed_by_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODEAGENTS_ALLOW_PRIVATE_URLS", "1")
    netguard.check_url("http://192.168.1.10/")
    with pytest.raises(netguard.BlockedURLError):
        netguard.check_url("file:///etc/passwd")


def test_redirect_to_private_address_is_refused() -> None:
    handler = netguard._GuardedRedirectHandler()
    req = urllib.request.Request("https://example.com/start")
    # A public hop is fine (example.com resolves publicly in tests).
    ok = handler.redirect_request(req, None, 302, "Found", {}, "https://example.com/next")
    assert ok is not None
    for target in ("http://127.0.0.1/admin", "http://[::1]/", "file:///etc/passwd"):
        with pytest.raises(netguard.BlockedURLError):
            handler.redirect_request(req, None, 302, "Found", {}, target)


def test_connect_time_peer_check_blocks_loopback() -> None:
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(8)
    port = server.getsockname()[1]
    try:
        conn = netguard._GuardedHTTPConnection("127.0.0.1", port, timeout=2)
        with pytest.raises(netguard.BlockedURLError, match="loopback"):
            conn.connect()
        # Without the peer check (behind a proxy) the connection is allowed.
        plain = netguard._GuardedHTTPConnection("127.0.0.1", port, timeout=2, check_peer=False)
        plain.connect()
        plain.close()
    finally:
        server.close()


def test_open_url_has_no_file_handler() -> None:
    opener = netguard.build_opener()
    assert not any(isinstance(h, urllib.request.FileHandler) for h in opener.handlers)
    assert not any(isinstance(h, urllib.request.FTPHandler) for h in opener.handlers)


def test_public_only_routes_http_through_guarded_opener(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    class Resp:
        status = 200
        headers: dict[str, str] = {}

        def __enter__(self) -> "Resp":
            return self

        def __exit__(self, *a: Any) -> None:
            return None

        def read(self) -> bytes:
            return b"ok"

    def fake_open(request: Any, *, timeout: float, context: Any = None) -> Resp:
        seen.append(request.full_url)
        return Resp()

    monkeypatch.setattr(netguard, "open_url", fake_open)
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("unguarded"))
    )
    with netguard.public_only():
        assert web._http_request_bytes("https://example.com/a")[2] == b"ok"
    assert seen == ["https://example.com/a"]
    assert netguard.public_only_active() is False


def test_web_fetch_refuses_local_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("must not fetch")

    monkeypatch.setattr(web, "_download", boom)
    monkeypatch.setattr(web, "_http_get_text", boom)
    monkeypatch.setattr(web, "_http_request_bytes", boom)
    ws = Workspace.from_path(tmp_path)
    out = web.web_fetch(ws, {"url": "http://127.0.0.1:8765/chats", "provider": "direct"})
    assert "SSRF" in out["error"]
    out = web.web_fetch(ws, {"url": "http://169.254.169.254/latest/meta-data/"})
    assert "blocked" in out["error"]


def test_web_fetch_redirect_to_private_is_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.host == "news.example":
            return httpx.Response(302, headers={"Location": "http://192.168.1.1/admin"})
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"router admin")

    real_client = httpx.Client

    def fake_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    def no_cloud(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("a blocked URL must not go to a cloud reader")

    monkeypatch.setattr(httpx, "Client", fake_client)
    monkeypatch.setattr(web, "_jina_reader_fetch", no_cloud)
    monkeypatch.setattr(web, "_ollama_fetch_raw", no_cloud)
    out = web.web_fetch(Workspace.from_path(tmp_path), {"url": "https://news.example/a"})
    assert "blocked" in out["error"] and "192.168.1.1" in out["error"]
    # The private hop was refused before any request went out.
    assert seen == ["https://news.example/a"]


def test_read_pdf_download_redirect_to_private_is_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "papers.example":
            return httpx.Response(302, headers={"Location": "http://10.0.0.7/secret.pdf"})
        return httpx.Response(200, content=b"%PDF-1.4 secret")

    real_client = httpx.Client

    def fake_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", fake_client)
    out = pdf_mod.read_pdf(Workspace.from_path(tmp_path), {"url": "https://papers.example/a.pdf"})
    assert "blocked" in out["error"] and "10.0.0.7" in out["error"]
    out = pdf_mod.read_pdf(Workspace.from_path(tmp_path), {"url": "http://localhost/a.pdf"})
    assert "blocked" in out["error"]


def test_httpx_response_hook_checks_connected_peer(monkeypatch: pytest.MonkeyPatch) -> None:
    # Behind an HTTP(S) proxy the peer is the proxy; this test is about the
    # direct connection.
    for name in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    hooks = netguard.httpx_event_hooks()

    class Stream:
        def get_extra_info(self, key: str) -> Any:
            return ("127.0.0.1", 80) if key == "server_addr" else None

    request = httpx.Request("GET", "https://example.com/")
    closed: list[bool] = []
    response = httpx.Response(200, request=request, extensions={"network_stream": Stream()})
    response.close = lambda: closed.append(True)  # type: ignore[method-assign]
    with pytest.raises(netguard.BlockedURLError):
        hooks["response"][0](response)
    assert closed == [True]


def test_guard_threads_do_not_leak_public_only() -> None:
    results: list[bool] = []
    with netguard.public_only():
        t = threading.Thread(target=lambda: results.append(netguard.public_only_active()))
        t.start()
        t.join()
    # Context vars do not cross into new threads: other threads keep their
    # own (unguarded) service calls.
    assert results == [False]


def test_mcp_run_tool_honours_never_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from codeagents.surfaces.mcp.server import _network_refusal
    from codeagents.tools import build_native_registry

    registry = build_native_registry(Workspace.from_path(tmp_path))
    monkeypatch.setattr(
        "codeagents.core.permissions.load_default_policy",
        lambda: PermissionPolicy(network=NetworkPolicy(mode=NetworkMode.NEVER)),
    )
    assert _network_refusal(registry, "web_fetch", {"url": "https://example.com/"})
    assert _network_refusal(registry, "read_pdf", {"path": "a.pdf"}) is None
    assert _network_refusal(registry, "read_file", {"path": "a"}) is None


def test_news_article_fetch_is_ssrf_guarded_on_every_hop() -> None:
    from codeagents.news.http import PoliteClient, fetch_text

    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.host == "feed-news.example":
            return httpx.Response(302, headers={"Location": "http://10.0.0.5/admin"})
        if request.url.path == "/old":
            return httpx.Response(301, headers={"Location": "/new"})
        return httpx.Response(
            200, headers={"content-type": "text/html"}, content=b"<html><body><p>ok</p></body></html>"
        )

    with PoliteClient(host_delay=0, transport=httpx.MockTransport(handler)) as client:
        # Article URLs come from third-party feeds: a LAN hop is refused…
        with pytest.raises(netguard.BlockedURLError, match="10.0.0.5"):
            fetch_text("https://feed-news.example/story", client=client)
        assert seen == ["https://feed-news.example/story"]
        with pytest.raises(netguard.BlockedURLError):
            fetch_text("http://localhost:8765/chats", client=client)
        # …public redirects are still followed.
        final, _text = fetch_text("https://pub.example/old", client=client)
    assert final == "https://pub.example/new"


def test_batch_fetch_checks_each_host_before_dispatch(tmp_path):
    args = {"url": "https://allowed.example/a", "additional_urls": ["https://other.example/b"]}
    agent = _agent(tmp_path, NetworkPolicy(mode=NetworkMode.NEVER, allow_domains=("allowed.example",)))
    assert agent.call_tool("web_fetch", args).result["host"] == "other.example"
    agent = _agent(tmp_path, NetworkPolicy(mode=NetworkMode.ASK, allow_domains=("allowed.example",)))
    spec = agent.tools.get("web_fetch")
    assert agent._confirmation_requirements("web_fetch", args, spec)[0]
    agent._persist_remembered_approval("web_fetch", args, spec)
    assert not agent._confirmation_requirements("web_fetch", args, spec)[0]
