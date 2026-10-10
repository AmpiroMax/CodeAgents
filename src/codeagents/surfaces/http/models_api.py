"""HTTP endpoints of the model manager (the GUI's Models dialog).

* ``GET  /models/local[?ctx=N]`` — installed Ollama models with memory
  estimate and fit label, loaded models, the memory limit and free disk;
* ``POST /models/pull``   ``{"model"}`` — NDJSON progress stream; ``507``
  before anything is downloaded when the disk would drop under 10 GB;
* ``POST /models/delete`` ``{"model", "confirm"}`` — ``confirm`` must repeat
  the model name;
* ``POST /models/unload`` ``{"model"}`` — free its memory now.

Mixed into :class:`~codeagents.surfaces.http.server.AgentRequestHandler`;
routes are registered in that module's route tables.
"""

from __future__ import annotations

from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs, urlsplit

from codeagents.core.runtime.model_manager import (
    DiskSpaceError,
    ModelManagerError,
    OllamaModelManager,
    validate_model_name,
)


class ModelsApiMixin:
    """Handlers for ``/models/*``. Tests set ``model_manager`` on the handler class."""

    model_manager: OllamaModelManager | None = None

    def _models(self) -> OllamaModelManager:
        manager = type(self).model_manager
        # Built per request (cheap) so edits to config/models.toml apply.
        return manager if manager is not None else OllamaModelManager()

    def _get_models_local(self) -> None:
        raw = (parse_qs(urlsplit(self.path).query).get("ctx") or [""])[0]  # type: ignore[attr-defined]
        num_ctx: int | None = None
        if raw:
            try:
                num_ctx = int(raw)
            except ValueError as exc:
                raise ValueError("ctx must be an integer") from exc
            if not 256 <= num_ctx <= 4_194_304:
                raise ValueError("ctx must be between 256 and 4194304")
        self._respond(self._models().inventory(num_ctx=num_ctx))  # type: ignore[attr-defined]

    def _post_models_pull(self) -> None:
        payload: dict[str, Any] = self._payload  # type: ignore[attr-defined]
        name = validate_model_name(payload.get("model"))
        manager = self._models()
        stream = manager.pull(name, should_stop=self._client_gone)  # type: ignore[attr-defined]
        try:
            first = next(stream)
        except DiskSpaceError as exc:
            self._send_json(  # type: ignore[attr-defined]
                {
                    "error": "disk_space",
                    "message": str(exc),
                    "need_bytes": exc.need_bytes,
                    "free_bytes": exc.free_bytes,
                },
                status=HTTPStatus.INSUFFICIENT_STORAGE,
            )
            self._log_request(  # type: ignore[attr-defined]
                "POST", payload, 507, self._req_started, error="disk_space"  # type: ignore[attr-defined]
            )
            return
        self._begin_ndjson()  # type: ignore[attr-defined]
        try:
            if not self._write_ndjson(first):  # type: ignore[attr-defined]
                return
            for row in stream:
                if not self._write_ndjson(row):  # type: ignore[attr-defined]
                    return  # client left: closing the stream cancels the pull
        finally:
            stream.close()
            self._log_request("POST", payload, 200, self._req_started)  # type: ignore[attr-defined]

    def _post_models_delete(self) -> None:
        payload: dict[str, Any] = self._payload  # type: ignore[attr-defined]
        name = validate_model_name(payload.get("model"))
        if payload.get("confirm") != name:
            self._respond_coded(  # type: ignore[attr-defined]
                HTTPStatus.BAD_REQUEST,
                "confirmation_required",
                f"Repeat the model name in 'confirm' to delete {name}.",
            )
            return
        try:
            result = self._models().delete(name)
        except ModelManagerError as exc:
            self._respond_coded(HTTPStatus.BAD_GATEWAY, "ollama_error", str(exc))  # type: ignore[attr-defined]
            return
        self._respond(result)  # type: ignore[attr-defined]

    def _post_models_unload(self) -> None:
        payload: dict[str, Any] = self._payload  # type: ignore[attr-defined]
        name = validate_model_name(payload.get("model"))
        try:
            result = self._models().unload(name)
        except ModelManagerError as exc:
            self._respond_coded(HTTPStatus.BAD_GATEWAY, "ollama_error", str(exc))  # type: ignore[attr-defined]
            return
        self._respond(result)  # type: ignore[attr-defined]


__all__ = ["ModelsApiMixin"]
