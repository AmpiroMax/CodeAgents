from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

import pytest

# ``enabled = "auto"`` LSP entries (registry/lsp.toml) would start any
# language server found on PATH; keep the suite hermetic. Tests that cover
# auto-enable override this with monkeypatch.
os.environ.setdefault("CODEAGENTS_LSP_AUTO", "0")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# registry/mcp.toml enables real MCP servers (uvx mcp-server-time): agents
# built in tests must not start them. MCP tests opt back in explicitly.
os.environ.setdefault("CODEAGENTS_DISABLE_MCP", "1")
# The stall watchdog's busy check looks at the machine's real Ollama
# processes; tests that cover it inject their own probe.
os.environ.setdefault("CODEAGENTS_ACTIVITY_PROBE", "0")


@pytest.fixture(autouse=True)
def _offline_safety(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Keep tests off the user's machine state and off real DNS.

    * the rm tool moves files to a temp "Trash", not ~/.Trash;
    * the job scheduler keeps its jobs file, state and logs in a temp dir;
    * the SSRF guard resolves names to a public address instead of asking
      real DNS; numeric hosts (``127.1``, ``0x7f.1``) still resolve locally.
    """
    monkeypatch.setenv("CODEAGENTS_TRASH_DIR", str(tmp_path_factory.mktemp("trash")))
    # The job scheduler's user file, state and logs (seeded from the real
    # registry/jobs.toml, which is only read).
    monkeypatch.setenv("CODEAGENTS_JOBS_DIR", str(tmp_path_factory.mktemp("jobs")))
    # Held-back jobs ask the power source and user idle time: not this Mac's.
    monkeypatch.setenv("CODEAGENTS_JOBS_ON_AC", "1")
    monkeypatch.setenv("CODEAGENTS_JOBS_IDLE_SECONDS", "0")
    # The bench's arXiv lookup cache (~/.cache/codeagents/arxiv.sqlite3).
    monkeypatch.setenv("CODEAGENTS_ARXIV_CACHE", str(tmp_path_factory.mktemp("arxiv") / "arxiv.sqlite3"))
    from codeagents.tools import netguard

    def fake_getaddrinfo(host: str, port: int | None) -> list[str]:
        try:
            infos = socket.getaddrinfo(
                host, port, type=socket.SOCK_STREAM, flags=socket.AI_NUMERICHOST
            )
        except socket.gaierror:
            return ["93.184.215.14"]
        return [str(info[4][0]) for info in infos]

    monkeypatch.setattr(netguard, "_getaddrinfo", fake_getaddrinfo)
