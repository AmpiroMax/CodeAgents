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

from codeagents.core.budget.context_overrides import CONTEXT_FIELDS
from codeagents.core.config import ModelProfile, ProviderConfig
from codeagents.core.runtime.activation_capture import ActivationCapture
from codeagents.core.runtime.instrumentation import decoder_layer_count
from codeagents.core.runtime.model_insights import gguf_model_info
from codeagents.core.runtime.providers.llama_activations import LlamaActivationProvider
from codeagents.core.runtime.reasoning import CHAT_REASONING_KEY, ReasoningOptions, effort_name
from codeagents.core.runtime.router import AUTO_ALIASES, UTILITY_ROLES, ModelRouter
from codeagents.core.schemas import Chat
from codeagents.core.runtime.model_manager import (
    DiskSpaceError,
    ModelManagerError,
    OllamaModelManager,
    manifest_url,
    validate_model_name,
)
from codeagents.core.runtime.model_usage import RuntimeModelBusy
from codeagents.core.runtime.providers.openai_compat import detect_server
from codeagents.core.runtime.telemetry import RuntimeOperationUnsupported
from codeagents.platform.filelock import LockBusyError


def _gguf_activation_info(
    profile: ModelProfile, provider_config: ProviderConfig, dependency_issue: str | None,
    *, include_layer_count: bool = True,
) -> dict[str, Any]:
    info = {"default_layer": None, "layer_count": None, "reason_code": None, "reason": None}
    if dependency_issue:
        return {**info, "reason_code": "profiling_dependency_unavailable", "reason": dependency_issue}
    provider = LlamaActivationProvider(provider_config)
    try:
        path = provider.weights(profile.name)
    except ValueError as exc:
        return {**info, "reason_code": "gguf_unavailable", "reason": str(exc)}
    try:
        layer = provider.capture_parameters()["layer"]
        device = provider.display_device()
    except ValueError as exc:
        return {**info, "reason_code": "profiling_config_invalid", "reason": str(exc)}
    info.update(default_layer=layer, device=device, source_model=provider.source_model(profile.name))
    if not include_layer_count:
        return info
    try:
        count = decoder_layer_count(gguf_model_info(path))
    except (KeyError, TypeError, ValueError):
        pass  # The worker validates against the metadata of the loaded model.
    else:
        if count > 0:
            info["layer_count"] = count
    return info


class ModelsApiMixin:
    """Handlers for ``/models/*``. Tests set ``model_manager`` on the handler class."""

    model_manager: OllamaModelManager | None = None

    def _models(self) -> OllamaModelManager:
        manager = type(self).model_manager
        # Built per request (cheap) so edits to config/models.toml apply.
        return manager if manager is not None else OllamaModelManager()

    def _get_models_reasoning(self) -> None:
        model = (parse_qs(urlsplit(self.path).query).get("model") or [""])[0]  # type: ignore[attr-defined]
        if not model or model.lower() in AUTO_ALIASES:
            self._respond({"key": None, "levels": [], "default": None})  # type: ignore[attr-defined]
            return
        profile, options = self._reasoning_options(model)
        self._respond({  # type: ignore[attr-defined]
            "key": profile.key,
            "levels": list(options.choices()),
            "default": options.default_effort(profile.reasoning_effort),
        })

    def _reasoning_options(self, model: str) -> tuple[ModelProfile, ReasoningOptions]:
        service = self.model_service  # type: ignore[attr-defined]
        profile = ModelRouter(service.app_config).for_task(model)
        if profile.role in UTILITY_ROLES:
            return profile, ReasoningOptions()
        return profile, service.runtime.reasoning_options(profile)

    def _reasoning_preference(self, payload: dict[str, Any]) -> tuple[str, str | None]:
        model = self._runtime_string(payload, "model")
        if model.lower() in AUTO_ALIASES:
            raise ValueError("Select a model before setting reasoning effort")
        effort = payload[CHAT_REASONING_KEY]
        if effort is not None and not isinstance(effort, str):
            raise ValueError("reasoning_effort must be a level or null")
        profile, options = self._reasoning_options(model)
        if effort is not None:
            effort = effort_name(effort)
            if effort not in options.choices():
                raise ValueError(f"Reasoning effort '{effort}' is unavailable for {model}")
        return profile.key, effort

    def _patch_chat_reasoning(self, chat_id: str) -> None:
        payload = self._payload  # type: ignore[attr-defined]
        if CHAT_REASONING_KEY not in payload:
            raise ValueError("reasoning_effort is required")
        key, effort = self._reasoning_preference(payload)

        profile = self.model_service.app_config.models.get(key)  # type: ignore[attr-defined]
        default = profile.reasoning_effort if profile else None
        self._runs().update_reasoning(chat_id, key, effort, default=default)  # type: ignore[attr-defined]
        self._respond({"key": key, CHAT_REASONING_KEY: effort})  # type: ignore[attr-defined]

    def _activation_capture_status(self, chat: Chat) -> dict[str, Any]:
        config = self.model_service.app_config  # type: ignore[attr-defined]
        preference = ActivationCapture.from_meta(chat.meta)
        model = (parse_qs(urlsplit(self.path).query).get("model") or [""])[0].strip()  # type: ignore[attr-defined]
        model = model or str(chat.meta.get("last_model") or chat.meta.get("task") or "general")
        profile = None if model.lower() in AUTO_ALIASES else ModelRouter(config).for_task(model)
        provider = config.provider_for(profile) if profile else None
        current_manifest = None
        if provider and provider.locality == "local" and (
            provider.kind == "ollama" or (
                provider.kind == "openai_compat" and detect_server(provider) == "ollama"
            )
        ):
            current_manifest = manifest_url(profile.name)
        profiles = [
            (candidate, source) for candidate in config.models.values()
            if (source := config.provider_for(candidate)).kind == "llama_activations"
            and candidate.role not in UTILITY_ROLES
        ]
        dependency = (
            LlamaActivationProvider.dependency_issue()
            if profiles or (provider and provider.kind == "llama_activations") else None
        )
        resolved = {
            candidate.key: _gguf_activation_info(
                candidate, source, dependency, include_layer_count=candidate == profile,
            )
            for candidate, source in profiles
        }
        gguf_profiles = []
        for candidate, source in profiles:
            details = resolved[candidate.key]
            count = details["layer_count"]
            if details["reason_code"] or (count is not None and details["default_layer"] >= count):
                continue
            source_model = details["source_model"]
            gguf_profiles.append({
                "key": candidate.key, "name": candidate.name, "provider_kind": source.kind,
                "device": details["device"], "source_model": source_model,
                "matches_source_model": bool(
                    source_model and current_manifest and manifest_url(source_model) == current_manifest
                ),
            })
        gguf_profiles.sort(key=lambda option: not option["matches_source_model"])
        info = {"default_layer": None, "layer_count": None}
        if profile is None:
            info.update(reason_code="model_not_selected", reason="Select an explicit model profile.")
        elif provider.kind != "llama_activations" or profile.role in UTILITY_ROLES:
            info.update(
                reason_code="runtime_unsupported",
                reason="This model source does not expose FFN or MoE router tensors.",
            )
        else:
            info = resolved.get(profile.key) or _gguf_activation_info(profile, provider, dependency)
        supported = info["reason_code"] is None
        layer = preference.layer if preference.layer is not None else info["default_layer"]
        if supported and info["layer_count"] is not None and layer >= info["layer_count"]:
            info = {
                **info,
                "reason_code": "layer_out_of_range",
                "reason": f"Activation layer {layer} is outside the {info['layer_count']} decoder layers.",
            }
        return {
            "enabled": preference.enabled,
            "supported": supported,
            "effective": preference.enabled and info["reason_code"] is None,
            "model": profile.key if profile else None,
            "provider_kind": provider.kind if provider else None,
            "layer": preference.layer,
            "effective_layer": layer if info["reason_code"] is None else None,
            "applies_to": "next_model_request",
            "gguf_profiles": gguf_profiles,
            "default_layer": info["default_layer"],
            "layer_count": info["layer_count"],
            "reason_code": info["reason_code"],
            "reason": info["reason"],
        }

    def _get_chat_activation_capture(self, chat_id: str) -> None:
        chat = self.chat_store.load(chat_id)  # type: ignore[attr-defined]
        self._respond(self._activation_capture_status(chat))  # type: ignore[attr-defined]

    def _patch_chat_activation_capture(self, chat_id: str) -> None:
        changes = self._payload  # type: ignore[attr-defined]
        if not changes or changes.keys() - {"enabled", "layer"}:
            raise ValueError("Send enabled and/or layer.")
        if "enabled" in changes and type(changes["enabled"]) is not bool:
            raise ValueError("enabled must be a boolean.")
        layer = changes.get("layer")
        if layer is not None:
            if type(layer) is not int or layer < 0:
                raise ValueError("layer must be a non-negative integer or null.")
            chat = self.chat_store.load(chat_id)  # type: ignore[attr-defined]
            count = self._activation_capture_status(chat)["layer_count"]
            if count is not None and layer >= count:
                raise ValueError(f"Activation layer {layer} is outside the {count} decoder layers.")
        chat = self._runs().update_activation_capture(chat_id, **changes)  # type: ignore[attr-defined]
        self._respond(self._activation_capture_status(chat))  # type: ignore[attr-defined]

    def _get_runtime_models(self) -> None:
        model = (parse_qs(urlsplit(self.path).query).get("model") or [""])[0]  # type: ignore[attr-defined]
        self._respond(self.model_service.telemetry.inventory(model))  # type: ignore[attr-defined]

    def _post_runtime_context(self) -> None:
        payload = self._payload  # type: ignore[attr-defined]
        model = self._runtime_string(payload, "model")
        updates = {field: payload[field] for field in CONTEXT_FIELDS if field in payload}
        if not updates:
            raise ValueError("context_window or safe_max_tokens is required")
        try:
            result = self.model_service.telemetry.set_context(model, updates)  # type: ignore[attr-defined]
        except RuntimeModelBusy as exc:
            self._respond_coded(HTTPStatus.CONFLICT, "model_busy", str(exc))  # type: ignore[attr-defined]
            return
        except RuntimeOperationUnsupported as exc:
            self._respond_coded(HTTPStatus.CONFLICT, "unsupported_runtime_operation", str(exc))  # type: ignore[attr-defined]
            return
        except LockBusyError:
            self._respond_coded(HTTPStatus.CONFLICT, "context_config_busy", "Context windows are being updated. Try again.")  # type: ignore[attr-defined]
            return
        except OSError as exc:
            self._respond_coded(HTTPStatus.INTERNAL_SERVER_ERROR, "context_config_failed", str(exc))  # type: ignore[attr-defined]
            return
        self._respond(result)  # type: ignore[attr-defined]

    def _post_runtime_unload(self) -> None:
        payload = self._payload  # type: ignore[attr-defined]
        model = self._runtime_string(payload, "model")
        provider = self._runtime_string(payload, "provider")
        try:
            result = self.model_service.telemetry.unload(model, provider)  # type: ignore[attr-defined]
        except RuntimeModelBusy as exc:
            self._respond_coded(HTTPStatus.CONFLICT, "model_busy", str(exc))  # type: ignore[attr-defined]
            return
        except RuntimeOperationUnsupported as exc:
            self._respond_coded(HTTPStatus.CONFLICT, "unsupported_runtime_operation", str(exc))  # type: ignore[attr-defined]
            return
        except ModelManagerError as exc:
            self._respond_coded(HTTPStatus.BAD_GATEWAY, "runtime_error", str(exc))  # type: ignore[attr-defined]
            return
        self._respond(result)  # type: ignore[attr-defined]

    @staticmethod
    def _runtime_string(payload: dict[str, Any], field: str) -> str:
        value = payload.get(field)
        if not isinstance(value, str) or not value.strip() or len(value) > 512:
            raise ValueError(f"{field} must be a non-empty string of at most 512 characters")
        return value.strip()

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
