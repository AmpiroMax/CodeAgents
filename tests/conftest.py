from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def _offline_safety(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Keep tests off the user's machine state and off real DNS.

    * the rm tool moves files to a temp "Trash", not ~/.Trash;
    * the SSRF guard resolves names to a public address instead of asking
      real DNS; numeric hosts (``127.1``, ``0x7f.1``) still resolve locally.
    """
    monkeypatch.setenv("CODEAGENTS_TRASH_DIR", str(tmp_path_factory.mktemp("trash")))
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
