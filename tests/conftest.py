from __future__ import annotations

import os
import shutil
import socket
import sys
import tempfile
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


def pytest_configure(config: pytest.Config) -> None:
    # Set before test collection. Child Python processes inherit the same isolated log.
    directory = tempfile.TemporaryDirectory(prefix="codeagents-pytest-runtime-")
    config.add_cleanup(directory.cleanup)
    env = pytest.MonkeyPatch()
    env.setenv("CODEAGENTS_RUNTIME_LOG_PATH", str(Path(directory.name) / "runtime_requests.jsonl"))
    root = Path(directory.name)
    env.setenv("CODEAGENTS_CHATS_DIR", str(root / "chats"))
    registry = root / "chat_registry.jsonl"
    env.setenv("CODEAGENTS_CHAT_REGISTRY_PATH", str(registry))
    env.setattr("codeagents.stores.chat._GLOBAL_REGISTRY", registry)
    config.add_cleanup(env.undo)


@pytest.fixture(autouse=True)
def _isolated_model_params(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Keep runtime-created presets and migrations out of the checkout."""
    from codeagents.core.budget import params

    directory = tmp_path_factory.mktemp("model_params")
    # Tests exercising the configured model lineup still need its preset values.
    for source in params.list_param_files():
        shutil.copyfile(source, directory / source.name)
    # Spawned API processes import params afresh, outside this monkeypatch.
    monkeypatch.setenv("CODEAGENTS_MODEL_PARAMS_DIR", str(directory))
    monkeypatch.setattr(params, "PARAMS_DIR", directory)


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
