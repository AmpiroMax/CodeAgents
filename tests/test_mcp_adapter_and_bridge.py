from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import pytest

from codeagents.surfaces.mcp.adapter import load_mcp_specs
from codeagents.surfaces.mcp import bridge as mcp_bridge
from codeagents.core.permissions import Permission
from codeagents.tools import ToolRegistry, ToolSpec


def test_load_mcp_specs_reads_env_and_cwd(tmp_path: Path) -> None:
    p = tmp_path / "tools.toml"
    p.write_text(
        """
[mcp.demo]
enabled = true
command = "echo"
args = ["hi"]
permission = "read_only"
description = "test"
env = { FOO = "bar" }
cwd = "/tmp"
""",
        encoding="utf-8",
    )
    specs = load_mcp_specs(p)
    assert len(specs) == 1
    s = specs[0]
    assert s.name == "demo"
    assert s.enabled is True
    assert s.command == "echo"
    assert s.args == ["hi"]
    assert s.permission == Permission.READ_ONLY
    assert s.env == {"FOO": "bar"}
    assert s.cwd == "/tmp"


def test_qualified_tool_name_sanitizes() -> None:
    assert mcp_bridge.qualified_tool_name("my server", "tool/name") == "mcp__my_server__tool_name"
    assert mcp_bridge.qualified_tool_name("time", "get.current-time") == "mcp__time__get_current-time"


def test_truncate_payload_short_unchanged() -> None:
    assert mcp_bridge._truncate_payload("abc") == "abc"


def test_register_mcp_tools_respects_disable_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "tools.toml"
    cfg.write_text(
        '[mcp.x]\nenabled = true\ncommand = "true"\nargs = []\npermission = "read_only"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("CODEAGENTS_DISABLE_MCP", "1")
    reg = ToolRegistry()
    n = mcp_bridge.register_mcp_tools(reg, cfg)
    assert n == 0
    assert not list(reg.list())


@pytest.mark.skipif(not os.environ.get("RUN_MCP_INTEGRATION"), reason="set RUN_MCP_INTEGRATION=1 to run")
def test_register_mcp_tools_discovers_when_enabled(tmp_path: Path) -> None:
    """Optional: requires a working MCP server on PATH."""
    reg = ToolRegistry()
    n = mcp_bridge.register_mcp_tools(reg, Path("registry/mcp.toml"))
    assert n >= 0


def test_serialize_call_result_small() -> None:
    from mcp.types import CallToolResult, TextContent

    r = CallToolResult(content=[TextContent(type="text", text="ok")], isError=False)
    d = mcp_bridge._serialize_call_result(r)
    assert d == {"isError": False, "content": "ok"}


def test_serialize_call_result_summarises_images() -> None:
    import base64

    from mcp.types import CallToolResult, ImageContent, TextContent

    png = base64.b64encode(b"\x89PNG" + b"0" * 3000).decode()
    r = CallToolResult(
        content=[
            TextContent(type="text", text="Page loaded"),
            ImageContent(type="image", data=png, mimeType="image/png"),
        ],
        isError=False,
    )
    d = mcp_bridge._serialize_call_result(r)
    assert d["content"] == "Page loaded"
    assert d["blocks"] == [{"type": "image", "mimeType": "image/png", "bytes": 3004}]
    assert png not in json.dumps(d)


# ── Names, config, mode filtering ─────────────────────────────────────


_OPENAI_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def test_qualified_names_are_valid_openai_function_names() -> None:
    names = {
        mcp_bridge.qualified_tool_name(server, tool)
        for server, tool in [
            ("playwright", "browser_navigate"),
            ("my.server", "a/b c"),
            ("x" * 40, "tool_" + "y" * 40),
            ("x" * 40, "tool_" + "y" * 41),
        ]
    }
    assert len(names) == 4  # long names stay unique
    assert all(_OPENAI_NAME.match(name) for name in names), names


def test_load_mcp_specs_reads_modes_url_and_expands_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DEMO_TOKEN", "s3cret")
    p = tmp_path / "mcp.toml"
    p.write_text(
        """
[mcp.remote]
enabled = true
url = "https://mcp.example/v1"
headers = { Authorization = "Bearer ${DEMO_TOKEN}" }
modes = ["Research", "agent"]
permission = "network"
timeout = 30

[mcp.local]
command = "uvx"
args = ["mcp-server-time"]
""",
        encoding="utf-8",
    )
    remote, local = load_mcp_specs(p)
    assert remote.url == "https://mcp.example/v1"
    assert remote.headers == {"Authorization": "Bearer s3cret"}
    assert remote.modes == ("research", "agent")
    assert remote.permission == Permission.NETWORK and remote.timeout == 30
    assert local.modes == ("agent",) and local.url is None and local.enabled is False


def test_registry_mcp_toml_is_valid() -> None:
    registry = Path(__file__).resolve().parents[1] / "registry" / "mcp.toml"
    specs = {s.name: s for s in load_mcp_specs(registry)}
    assert {"time", "playwright", "fetch", "git", "alphaxiv"} <= set(specs)
    assert specs["time"].modes == ("agent", "ask", "plan", "research")
    assert specs["playwright"].args[-1] == "--headless" and not specs["playwright"].enabled
    assert specs["alphaxiv"].url == "https://api.alphaxiv.org/mcp/v1"


class _S:
    def __init__(self, name: str) -> None:
        self.name = name


def test_filter_for_mode_shows_mcp_tools_in_declared_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    from codeagents.core import modes

    monkeypatch.setattr(modes, "_RUNTIME_TOOL_MODES", {})
    specs = [_S("read_file"), _S("mcp__time__get_current_time"), _S("mcp__other__tool")]
    assert {s.name for s in modes.filter_for_mode("ask", specs)} == {"read_file"}

    modes.allow_tool_in_modes("mcp__time__get_current_time", ["agent", "Ask"])
    assert {s.name for s in modes.filter_for_mode("ask", specs)} == {
        "read_file", "mcp__time__get_current_time",
    }
    assert {s.name for s in modes.filter_for_mode("plan", specs)} == {"read_file"}
    agent = {s.name for s in modes.filter_for_mode("agent", specs)}
    assert "mcp__time__get_current_time" in agent and "mcp__other__tool" not in agent


# ── A real stdio server ───────────────────────────────────────────────


_DEMO_SERVER = '''
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("demo")
calls = 0


@mcp.tool()
def counter() -> str:
    """Count calls in this server process."""
    global calls
    calls += 1
    return str(calls)


@mcp.tool(name="echo.text")
def echo(text: str) -> str:
    """Echo the text back."""
    return text


@mcp.tool()
def crash() -> str:
    """Exit the server process."""
    import os

    os._exit(0)


mcp.run(transport="stdio")
'''


@pytest.fixture
def mcp_host(monkeypatch: pytest.MonkeyPatch):
    """MCP on, with a private host whose servers stop after the test."""
    monkeypatch.delenv("CODEAGENTS_DISABLE_MCP", raising=False)
    host = mcp_bridge._MCPHost()
    monkeypatch.setattr(mcp_bridge, "_HOST", host)
    yield host
    host.close()


def _demo_config(tmp_path: Path, *, modes: str = '["agent", "ask"]') -> Path:
    script = tmp_path / "demo_server.py"
    script.write_text(_DEMO_SERVER, encoding="utf-8")
    cfg = tmp_path / "mcp.toml"
    cfg.write_text(
        f"""
[mcp.demo]
enabled = true
command = {json.dumps(sys.executable)}
args = [{json.dumps(str(script))}]
permission = "read_only"
modes = {modes}
startup_timeout = 30
timeout = 20
""",
        encoding="utf-8",
    )
    return cfg


def test_stdio_server_tools_are_registered_and_keep_state(tmp_path: Path, mcp_host) -> None:
    reg = ToolRegistry()
    n = mcp_bridge.register_mcp_tools(reg, _demo_config(tmp_path))

    assert n == 3
    assert {t.name for t in reg.list()} == {
        "mcp__demo__counter", "mcp__demo__echo_text", "mcp__demo__crash",
    }
    assert mcp_bridge.mcp_tool_origin("mcp__demo__echo_text") == ("demo", "echo.text")
    assert reg.get("mcp__demo__echo_text").mcp_input_schema["required"] == ["text"]

    echo = reg.handler("mcp__demo__echo_text")({"text": "привет"})
    assert echo == {"isError": False, "content": "привет"}
    # One server process for the whole run: its state survives between calls,
    # and a second registry (a new chat) reuses it.
    counter = reg.handler("mcp__demo__counter")
    assert counter({})["content"] == "1"
    reg2 = ToolRegistry()
    assert mcp_bridge.register_mcp_tools(reg2, _demo_config(tmp_path)) == 3
    assert reg2.handler("mcp__demo__counter")({})["content"] == "2"

    # A server that dies is started again on the next call.
    assert "error" in reg.handler("mcp__demo__crash")({})
    assert counter({})["content"] == "1"


def test_mcp_tools_visible_in_agent_modes(tmp_path: Path, mcp_host, monkeypatch) -> None:
    from codeagents.core import modes
    from codeagents.core.orchestrator import AgentCore

    monkeypatch.setattr(modes, "_RUNTIME_TOOL_MODES", {})
    monkeypatch.setenv("CODEAGENTS_DISABLE_MCP", "1")
    agent = AgentCore.from_workspace(tmp_path)
    monkeypatch.delenv("CODEAGENTS_DISABLE_MCP")
    assert mcp_bridge.register_mcp_tools(agent.tools, _demo_config(tmp_path, modes='["ask"]')) == 3

    read_only = {Permission.READ_ONLY}
    ask = {s.name for s in agent._agent_tools_as_specs(allowed_permissions=read_only, mode="ask")}
    plan = {s.name for s in agent._agent_tools_as_specs(allowed_permissions=read_only, mode="plan")}
    assert {"mcp__demo__counter", "mcp__demo__echo_text"} <= ask
    assert not {"mcp__demo__counter", "mcp__demo__echo_text"} & plan


def test_failed_server_is_not_retried_for_every_chat(tmp_path: Path, mcp_host) -> None:
    cfg = tmp_path / "mcp.toml"
    cfg.write_text(
        f"""
[mcp.broken]
enabled = true
command = {json.dumps(sys.executable)}
args = ["-c", "import sys; sys.exit(3)"]
startup_timeout = 10

[mcp.missing]
enabled = true
command = "definitely-not-an-mcp-server-binary"
""",
        encoding="utf-8",
    )
    reg = ToolRegistry()
    assert mcp_bridge.register_mcp_tools(reg, cfg) == 0
    assert len(mcp_host._failed) == 1  # "missing" is skipped before any start

    started = time.monotonic()
    assert mcp_bridge.register_mcp_tools(reg, cfg) == 0
    assert time.monotonic() - started < 1.0
