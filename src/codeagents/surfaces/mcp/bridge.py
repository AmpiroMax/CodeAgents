"""Discover MCP servers from registry/mcp.toml and register proxied tools.

Reads ``[mcp.<server>]`` tables from the supplied config path (typically
``registry/mcp.toml``), connects to each enabled server (a stdio
``command`` or a streamable-HTTP ``url``), and registers each remote tool
as ``mcp__<server>__<tool>`` — OpenAI-style function names allow only
``[a-zA-Z0-9_-]``. :func:`mcp_tool_origin` maps a name back. The
server's ``modes = [...]`` decide which agent modes list its tools.

One client session per server lives on a background event loop for the
whole process, so a server keeps its state between calls (a Playwright
browser stays open) and new agents reuse the running server. Set the env
var ``CODEAGENTS_DISABLE_MCP=1`` to skip discovery entirely.
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED, CallToolResult, ImageContent, TextContent

from codeagents.core.modes import allow_tool_in_modes, mcp_visible
from codeagents.core.permissions import Permission
from codeagents.surfaces.mcp.adapter import MCPServerSpec, load_mcp_specs
from codeagents.tools import ToolRegistry, ToolSpec

logger = logging.getLogger(__name__)

MAX_TOOL_OUTPUT_CHARS = 200_000
# OpenAI-compatible APIs reject longer function names.
MAX_TOOL_NAME_CHARS = 64
# A server that failed to start is not retried for this long, so each new
# chat does not wait for it again.
FAILED_SERVER_RETRY_SECONDS = 300.0
# Where uvx / npx usually live when the app starts with a minimal PATH.
_EXTRA_BIN_DIRS = ("~/.local/bin", "~/.cargo/bin", "/opt/homebrew/bin", "/usr/local/bin")

def _sanitize_segment(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_") or "_"


def qualified_tool_name(server_name: str, tool_name: str) -> str:
    name = f"mcp__{_sanitize_segment(server_name)}__{_sanitize_segment(tool_name)}"
    if len(name) <= MAX_TOOL_NAME_CHARS:
        return name
    digest = hashlib.sha1(f"{server_name}\0{tool_name}".encode()).hexdigest()[:8]
    return f"{name[: MAX_TOOL_NAME_CHARS - 9]}_{digest}"


def mcp_tool_origin(name: str) -> tuple[str, str] | None:
    """``(server, tool)`` for a registered MCP tool name, else None."""
    return _HOST.tool_origin(name)


def _truncate_payload(text: str) -> str:
    if len(text) <= MAX_TOOL_OUTPUT_CHARS:
        return text
    return text[: MAX_TOOL_OUTPUT_CHARS - 80] + "\n... [truncated by CodeAgents MCP bridge]"


def _serialize_call_result(result: CallToolResult) -> dict[str, Any]:
    """Model-facing result: text blocks joined, images summarised, no null fields."""
    texts: list[str] = []
    blocks: list[dict[str, Any]] = []
    for block in result.content:
        if isinstance(block, TextContent):
            texts.append(block.text)
        elif isinstance(block, ImageContent):
            # Base64 screenshots would flood the context window.
            size = len(block.data) * 3 // 4 - block.data[-2:].count("=")
            blocks.append({"type": "image", "mimeType": block.mimeType, "bytes": size})
        else:
            blocks.append(block.model_dump(mode="json", exclude_none=True))
    text = "\n".join(texts)
    out: dict[str, Any] = {"isError": bool(result.isError)}
    if text:
        out["content"] = text
    if blocks:
        out["blocks"] = blocks
    if result.structuredContent is not None and not text:
        out["structuredContent"] = result.structuredContent
    raw = json.dumps(out, ensure_ascii=False)
    if len(raw) <= MAX_TOOL_OUTPUT_CHARS:
        return out
    return {
        "isError": bool(result.isError),
        "content": _truncate_payload(text or raw),
        "truncated": True,
    }


def _describe(exc: BaseException) -> str:
    """The first real error inside anyio's exception groups."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {exc}"


def _resolve_command(command: str) -> str | None:
    """Absolute path of ``command``: PATH first, then the usual install dirs."""
    if os.sep in command:
        return command if os.access(command, os.X_OK) else None
    found = shutil.which(command)
    if found:
        return found
    extra = [os.path.expanduser(d) for d in _EXTRA_BIN_DIRS] + [os.path.dirname(sys.executable)]
    return shutil.which(command, path=os.pathsep.join(extra))


def _stdio_params(spec: MCPServerSpec) -> StdioServerParameters:
    command = _resolve_command(spec.command) or spec.command
    env = {**os.environ, **spec.env}
    # npx / uvx found outside PATH need their siblings (node, uv) too.
    bin_dir = os.path.dirname(command)
    if bin_dir and bin_dir not in env.get("PATH", "").split(os.pathsep):
        env["PATH"] = os.pathsep.join(p for p in (bin_dir, env.get("PATH", "")) if p)
    return StdioServerParameters(command=command, args=list(spec.args), env=env, cwd=spec.cwd)


@asynccontextmanager
async def _open_transport(spec: MCPServerSpec) -> AsyncIterator[tuple[Any, Any]]:
    if spec.url:
        try:
            from mcp.client.streamable_http import streamable_http_client
        except ImportError:  # mcp < 1.24
            from mcp.client.streamable_http import streamablehttp_client

            headers = spec.headers or None
            async with streamablehttp_client(spec.url, headers=headers) as (read, write, _):
                yield read, write
            return
        import httpx

        async with httpx.AsyncClient(
            headers=spec.headers,
            timeout=httpx.Timeout(30.0, read=spec.timeout),
            follow_redirects=True,
        ) as client:
            async with streamable_http_client(spec.url, http_client=client) as (read, write, _):
                yield read, write
        return
    async with stdio_client(_stdio_params(spec)) as (read, write):
        yield read, write


class _ServerSession:
    """A long-lived client session to one MCP server.

    The transport is entered and left inside one task (anyio requires it);
    calls from other tasks on the same loop go through ``session``.
    """

    def __init__(self, spec: MCPServerSpec) -> None:
        self.spec = spec
        self.session: ClientSession | None = None
        self._task: asyncio.Task[None] | None = None
        self._stop: asyncio.Event | None = None
        self._lock: asyncio.Lock | None = None

    async def get(self) -> ClientSession:
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            if self.session is not None and self._task is not None and not self._task.done():
                return self.session
            ready: asyncio.Future[ClientSession] = asyncio.get_running_loop().create_future()
            # Marks a late failure as seen once nobody waits for it any more.
            ready.add_done_callback(lambda f: f.cancelled() or f.exception())
            self._stop = asyncio.Event()
            task = self._task = asyncio.create_task(self._serve(ready, self._stop))
            try:
                self.session = await asyncio.wait_for(
                    asyncio.shield(ready), self.spec.startup_timeout
                )
            except BaseException:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise
            return self.session

    async def _serve(self, ready: asyncio.Future[ClientSession], stop: asyncio.Event) -> None:
        session: ClientSession | None = None
        try:
            async with _open_transport(self.spec) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    ready.set_result(session)
                    await stop.wait()
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
            else:
                logger.warning("MCP server %r stopped: %s", self.spec.name, _describe(exc))
        finally:
            if session is not None and self.session is session:
                self.session = None
            if not ready.done():
                ready.cancel()

    async def call(self, tool: str, arguments: dict[str, Any]) -> CallToolResult:
        for attempt in (1, 2):
            session = await self.get()
            try:
                return await session.call_tool(
                    tool, arguments, read_timeout_seconds=timedelta(seconds=self.spec.timeout)
                )
            except McpError as exc:
                if exc.error.code != CONNECTION_CLOSED or attempt == 2:
                    raise
            except Exception:
                if attempt == 2:
                    raise
            # The server went away (crash, idle exit): start it again once.
            if self.session is session:
                await self.close()
        raise RuntimeError("unreachable")

    async def close(self) -> None:
        if self._stop is not None:
            self._stop.set()
        task, self._task, self.session = self._task, None, None
        if task is not None:
            try:
                await asyncio.wait_for(task, 5)
            except BaseException:
                pass


@dataclass(frozen=True)
class RemoteTool:
    spec: ToolSpec
    handler: Callable[[dict[str, Any]], dict[str, Any]]
    modes: tuple[str, ...]
    origin: tuple[str, str]


Catalog = dict[str, RemoteTool]


class _MCPHost:
    """MCP client sessions on one background event-loop thread, per process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._servers: dict[str, _ServerSession] = {}
        self._failed: dict[str, float] = {}
        self._catalogs: dict[str, Catalog] = {}
        self._pending: dict[str, concurrent.futures.Future[Catalog]] = {}
        self._requests: set[asyncio.Task] = set()
        self._closed = False

    @staticmethod
    def _key(spec: MCPServerSpec) -> str:
        return json.dumps(
            [spec.name, spec.command, spec.args, spec.url, spec.env, spec.headers, spec.cwd],
            sort_keys=True,
        )

    def _run(self, make: Callable[[], Awaitable[Any]], timeout: float) -> Any:
        async def runner() -> Any:
            task = asyncio.current_task()
            assert task is not None
            self._requests.add(task)
            try:
                return await make()
            finally:
                self._requests.discard(task)

        with self._lock:
            if self._closed:
                raise RuntimeError("MCP host is closed")
            if self._loop is None or self._thread is None or not self._thread.is_alive():
                self._loop = asyncio.new_event_loop()
                self._thread = threading.Thread(
                    target=self._loop.run_forever, name="codeagents-mcp", daemon=True
                )
                self._thread.start()
            future = asyncio.run_coroutine_threadsafe(runner(), self._loop)
        try:
            return future.result(timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError(f"no answer within {timeout:.0f} s") from None

    def _server(self, spec: MCPServerSpec) -> _ServerSession:
        # Only called on the host loop, including initial session creation.
        key = self._key(spec)
        if key not in self._servers:
            self._servers[key] = _ServerSession(spec)
        return self._servers[key]

    def list_tools(self, spec: MCPServerSpec) -> list[Any]:
        async def go() -> list[Any]:
            session = await self._server(spec).get()
            return list((await session.list_tools()).tools)

        return self._run(go, spec.startup_timeout + 5)

    def catalog(self, spec: MCPServerSpec, *, discover: bool, refresh: bool) -> Catalog:
        # Published dictionaries are immutable snapshots. Only the requesting
        # thread waits for I/O. Other chats share its in-flight result.
        key = json.dumps(asdict(spec), sort_keys=True)
        with self._lock:
            if self._closed:
                return {}
            cached = self._catalogs.get(key, {})
            if not discover:
                return cached
            failed_at = self._failed.get(key)
            if not refresh:
                if failed_at is None and key in self._catalogs:
                    return cached
                if failed_at is not None and time.monotonic() - failed_at < FAILED_SERVER_RETRY_SECONDS:
                    return cached
            pending = self._pending.get(key)
            if pending is None:
                self._pending[key] = concurrent.futures.Future()
        if pending is not None:
            return pending.result()
        try:
            if not spec.url and (not spec.command.strip() or not _resolve_command(spec.command)):
                return cached
            found = _build_catalog(spec, self.list_tools(spec), self)
            with self._lock:
                if not self._closed:
                    self._catalogs[key] = cached = found
                    self._failed.pop(key, None)
        except Exception as exc:
            with self._lock:
                if not self._closed:
                    self._failed[key] = time.monotonic()
            logger.warning("MCP server %r discovery failed: %s", spec.name, _describe(exc))
        finally:
            with self._lock:
                self._pending.pop(key).set_result(cached)
        return cached

    def tool_origin(self, name: str) -> tuple[str, str] | None:
        with self._lock:
            for catalog in self._catalogs.values():
                if name in catalog:
                    return catalog[name].origin
        return None

    def call_tool(
        self, spec: MCPServerSpec, tool: str, arguments: dict[str, Any]
    ) -> CallToolResult:
        timeout = spec.timeout + spec.startup_timeout + 10
        return self._run(lambda: self._server(spec).call(tool, arguments), timeout)

    def close(self) -> None:
        """Stop every server and the loop thread (at exit, and in tests)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            loop, thread = self._loop, self._thread
            self._loop, self._thread = None, None
            self._catalogs.clear()
            self._failed.clear()
        if loop is None or thread is None or not thread.is_alive():
            return

        async def close_all() -> None:
            requests = list(self._requests)
            for task in requests:
                task.cancel()
            await asyncio.gather(*requests, return_exceptions=True)
            await asyncio.gather(*(s.close() for s in self._servers.values()), return_exceptions=True)
            self._servers.clear()

        try:
            asyncio.run_coroutine_threadsafe(close_all(), loop).result()
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join()
            loop.close()


_HOST = _MCPHost()


def close_mcp_host() -> None:
    """The backend or CLI process owns sessions shared by all its chats."""
    _HOST.close()


atexit.register(close_mcp_host)


def _build_catalog(spec: MCPServerSpec, tools: list[Any], host: _MCPHost) -> Catalog:
    def invoke(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            return _serialize_call_result(host.call_tool(spec, tool_name, arguments))
        except Exception as exc:
            return {"error": f"MCP tool {spec.name}/{tool_name} failed: {_describe(exc)}"}

    catalog: Catalog = {}
    for tool in tools:
        name = qualified_tool_name(spec.name, tool.name)
        schema = (
            tool.inputSchema if isinstance(tool.inputSchema, dict)
            else {"type": "object", "properties": {}}
        )
        catalog[name] = RemoteTool(
            ToolSpec(
                name=name,
                kind="mcp",
                permission=spec.permission,
                description=(tool.description or spec.description or f"MCP tool {tool.name}").strip(),
                mcp_input_schema=schema,
            ),
            partial(invoke, tool.name),
            spec.modes,
            (spec.name, tool.name),
        )
    return catalog


class MCPToolRegistry(ToolRegistry):
    """Native handlers belong to a workspace. Remote catalogs belong to the process."""

    def __init__(self, config_path: Path) -> None:
        super().__init__()
        self.servers: list[MCPServerSpec] = []
        if os.environ.get("CODEAGENTS_DISABLE_MCP", "").lower() not in {"1", "true", "yes"}:
            try:
                self.servers = [s for s in load_mcp_specs(config_path) if s.enabled]
            except (OSError, TypeError, ValueError) as exc:
                logger.warning("Unable to load MCP configuration %s: %s", config_path, exc)

    def remote_tools(
        self, *, mode: str | None = None, permissions: set[Permission] | None = None,
        name: str | None = None, discover: bool = True, refresh: bool = False,
    ) -> Catalog:
        result: Catalog = {}
        for server in self.servers:
            if mode and not mcp_visible(mode, server.modes, server.permission):
                continue
            if permissions is not None and server.permission not in permissions:
                continue
            # Long qualified names truncate the prefix before adding their hash.
            prefix = f"mcp__{_sanitize_segment(server.name)}__"
            if name is not None and not name.startswith(prefix[:MAX_TOOL_NAME_CHARS - 9]):
                continue
            result.update(_HOST.catalog(server, discover=discover, refresh=refresh))
        return result

    def native_tools(self, *, include_disabled: bool = False) -> list[ToolSpec]:
        return super().list(include_disabled=include_disabled)

    def list(self, *, include_disabled: bool = False) -> list[ToolSpec]:
        tools = self.native_tools(include_disabled=include_disabled)
        tools.extend(t.spec for t in self.remote_tools().values())
        return sorted(tools, key=lambda t: t.name)

    def get(self, name: str) -> ToolSpec:
        if name.startswith("mcp__"):
            remote = self.remote_tools(name=name).get(name)
            if remote:
                return remote.spec
        return super().get(name)

    def handler(self, name: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
        if name.startswith("mcp__"):
            remote = self.remote_tools(name=name).get(name)
            if remote:
                return remote.handler
        return super().handler(name)


def register_mcp_tools(registry: ToolRegistry, config_path: Path) -> int:
    """Eager inventory for callers that explicitly request registration."""
    tools = MCPToolRegistry(config_path).remote_tools()
    for name, remote in tools.items():
        registry.register(remote.spec, handler=remote.handler)
        allow_tool_in_modes(name, remote.modes)
    return len(tools)
