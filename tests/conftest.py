from __future__ import annotations

import os
import sys
from pathlib import Path

# ``enabled = "auto"`` LSP entries (registry/lsp.toml) would start any
# language server found on PATH; keep the suite hermetic. Tests that cover
# auto-enable override this with monkeypatch.
os.environ.setdefault("CODEAGENTS_LSP_AUTO", "0")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
