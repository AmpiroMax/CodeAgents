from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# registry/mcp.toml enables real MCP servers (uvx mcp-server-time): agents
# built in tests must not start them. MCP tests opt back in explicitly.
os.environ.setdefault("CODEAGENTS_DISABLE_MCP", "1")
