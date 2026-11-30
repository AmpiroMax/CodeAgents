from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from codeagents.core.config import PROJECT_ROOT
from codeagents.observability._jsonl import JsonlLogger, LogEntry


class RuntimeRequestLogEntry(LogEntry):
    runtime_url: str
    model: str
    payload: dict[str, Any]
    response: dict[str, Any] | None = None
    error: str | None = None
    elapsed_ms: float | None = None


class RuntimeRequestLogger(JsonlLogger[RuntimeRequestLogEntry]):
    def __init__(self, path: Path | None = None) -> None:
        if path is None and (override := os.environ.get("CODEAGENTS_RUNTIME_LOG_PATH")):
            path = Path(override)
        super().__init__(path or PROJECT_ROOT / ".codeagents" / "runtime_requests.jsonl")
