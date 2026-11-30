from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field

from codeagents.core.config import PROJECT_ROOT
from codeagents.observability._jsonl import JsonlLogger, LogEntry
from codeagents.core.schemas import InferenceRequest, InferenceResponse


class InferenceLogEntry(LogEntry):
    request: InferenceRequest
    response: InferenceResponse | None = None
    error: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class InferenceLogger(JsonlLogger[InferenceLogEntry]):
    def __init__(self, path: Path | None = None) -> None:
        super().__init__(path or PROJECT_ROOT / ".codeagents" / "inference.jsonl")

    def record_success(
        self,
        *,
        request: InferenceRequest,
        response: InferenceResponse,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.record(InferenceLogEntry(request=request, response=response, meta=meta or {}))

    def record_error(
        self,
        *,
        request: InferenceRequest,
        error: str,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.record(InferenceLogEntry(request=request, error=error, meta=meta or {}))

    def tail(self, limit: int = 20) -> list[dict[str, Any]]:
        return super().tail(limit)
