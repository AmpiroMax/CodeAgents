from __future__ import annotations

import subprocess
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import urlretrieve

from codeagents.core.budget.context_overrides import context_preferences
from codeagents.core.config import (
    PROJECT_ROOT,
    ModelProfile,
    RuntimeConfig,
    load_app_config,
    split_provider_prefix,
)
from codeagents.core.runtime.llama_server import ManagedLlamaServer, ModelPortConflict, local_gguf
from codeagents.core.runtime.model_usage import RequestModel, model_request
from codeagents.core.runtime.openai_client import OpenAICompatibleRuntime
from codeagents.core.runtime.providers import RoutedRuntime, RuntimeErrorWithHint, build_provider
from codeagents.core.runtime.providers.openai_compat import can_start_local, detect_server
from codeagents.core.runtime.telemetry import RuntimeTelemetry
from codeagents.core.schemas import (
    BatchInferenceRequest,
    BatchInferenceResponse,
    InferenceRequest,
    InferenceResponse,
)
from codeagents.observability.inference_log import InferenceLogger


@dataclass(frozen=True)
class RegisteredModel:
    key: str
    display_name: str
    backend: str
    runtime_model: str
    profile: str
    weights_path: str = ""
    source: str = ""
    notes: str = ""

    @classmethod
    def from_raw(cls, key: str, raw: dict[str, Any]) -> "RegisteredModel":
        return cls(
            key=key,
            display_name=raw.get("display_name", key),
            backend=raw.get("backend", "ollama"),
            runtime_model=raw["runtime_model"],
            profile=raw.get("profile", key),
            weights_path=raw.get("weights_path", ""),
            source=raw.get("source", ""),
            notes=raw.get("notes", ""),
        )


class ModelRegistry:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or PROJECT_ROOT / "config" / "model_registry.toml"
        self.models = self._load()

    def list(self) -> list[RegisteredModel]:
        return sorted(self.models.values(), key=lambda item: item.key)

    def get(self, key: str) -> RegisteredModel:
        try:
            return self.models[key]
        except KeyError as exc:
            available = ", ".join(sorted(self.models))
            raise ValueError(f"Unknown registered model '{key}'. Available: {available}") from exc

    def register(self, model: RegisteredModel) -> None:
        if model.key in self.models:
            raise ValueError(f"Model already exists in registry: {model.key}")
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write("\n")
            handle.write(f"[models.{_toml_string(model.key, bare=True)}]\n")
            handle.write(f"display_name = {_toml_string(model.display_name)}\n")
            handle.write(f"backend = {_toml_string(model.backend)}\n")
            handle.write(f"runtime_model = {_toml_string(model.runtime_model)}\n")
            handle.write(f"profile = {_toml_string(model.profile)}\n")
            handle.write(f"weights_path = {_toml_string(model.weights_path)}\n")
            handle.write(f"source = {_toml_string(model.source)}\n")
            handle.write(f"notes = {_toml_string(model.notes)}\n")
        self.models = self._load()

    def _load(self) -> dict[str, RegisteredModel]:
        with self.path.open("rb") as handle:
            raw = tomllib.load(handle)
        return {
            key: RegisteredModel.from_raw(key, value)
            for key, value in raw.get("models", {}).items()
        }


class LocalModelService:
    def __init__(
        self,
        *,
        registry: ModelRegistry | None = None,
        runtime_config: RuntimeConfig | None = None,
    ) -> None:
        self.registry = registry or ModelRegistry()
        app_config = load_app_config()
        self.app_config = app_config
        self.llama_server = ManagedLlamaServer()
        self.telemetry = RuntimeTelemetry(app_config, self.llama_server, self.llama_profile, self._llama_weights)
        self.runtime_config = runtime_config or app_config.runtime
        # An explicit RuntimeConfig pins one endpoint (old behaviour);
        # otherwise every model goes to its configured provider.
        self.runtime: OpenAICompatibleRuntime | RoutedRuntime = (
            OpenAICompatibleRuntime(runtime_config)
            if runtime_config is not None
            else RoutedRuntime(app_config)
        )
        self.logger = InferenceLogger()

    def list_models(self) -> list[RegisteredModel]:
        return self.registry.list()

    def register_model(self, model: RegisteredModel) -> RegisteredModel:
        self.registry.register(model)
        return self.registry.get(model.key)

    def llama_profile(self, key: str) -> ModelProfile | None:
        registered = self.registry.models.get(key)
        profile = self.app_config.models.get(key)
        if profile is None and registered and registered.backend == "llama_cpp":
            profile = self.app_config.models.get(registered.profile)
            if profile is not None:
                profile = replace(profile, key=key, name=registered.runtime_model)
        if profile is not None:
            provider = self.app_config.provider_for(profile)
            if provider.kind == "openai_compat" and detect_server(provider) == "llama.cpp":
                return profile
        if registered and registered.backend == "llama_cpp":
            raise ValueError(f"Configure {key} with a local llama.cpp provider and per-slot context")
        return None

    def stop(self, model_key: str) -> dict[str, bool]:
        profile = self.llama_profile(model_key)
        stopped = profile is not None and self.llama_server.stop(
            self.app_config.provider_for(profile), model_key
        )
        return {"stopped": stopped}

    def prepare_chat_model(self, model: ModelProfile) -> None:
        provider = self.app_config.provider_for(model)
        if model.key not in self.app_config.models or not can_start_local(provider):
            return
        active = self.llama_server.active_models().get((provider.id, provider.base_url))
        if active == model.key:
            return
        if active:
            raise ModelPortConflict(
                f"В llama.cpp загружена {active}. Остановите её в Providers и повторите запрос."
            )
        # Respect an independently served model, even if its GGUF is outside our registry.
        try:
            available = build_provider(provider).list_models()
        except RuntimeErrorWithHint:
            self.start(model.key)
            return
        if model.name not in available:
            raise ModelPortConflict(f"{provider.base_url} уже обслуживает другую модель.")

    def close(self) -> None:
        self.llama_server.close()

    def _llama_weights(self, profile: ModelProfile) -> Path:
        model_key = profile.key
        registered = self.registry.models.get(model_key)
        if registered is None:
            # A registry entry can have a different key from the GUI profile.
            registered = next((entry for entry in self.registry.models.values()
                               if entry.backend == "llama_cpp" and entry.profile == model_key
                               and entry.runtime_model == profile.name), None)
        source = profile.name
        weights_path = ""
        if registered and registered.backend == "llama_cpp":
            weights_path = registered.weights_path
            if registered.source.startswith("ollama:"):
                source = registered.source.removeprefix("ollama:")
        return local_gguf(source, weights_path)

    def start(self, model_key: str) -> dict[str, Any]:
        profile = self.llama_profile(model_key)
        if profile is not None:
            provider = self.app_config.provider_for(profile)
            with model_request(RequestModel(provider, "llama.cpp", profile.name, profile.key)):
                window = context_preferences(profile.key).request(profile.context_tokens)
                return self.llama_server.start(
                    provider, replace(profile, context_tokens=window),
                    self._llama_weights(profile), model_key=model_key,
                )
        model = self.registry.get(model_key)
        if model.backend == "ollama":
            command = ["ollama", "serve"]
            return _spawn_if_available(command)
        if model.backend == "mlx":
            command = ["python3", "-m", "mlx_lm.server"]
            return _spawn_if_available(command)
        raise ValueError(f"Unsupported backend: {model.backend}")

    def download(self, model_key: str, *, output_dir: Path | None = None) -> dict[str, Any]:
        model = self.registry.get(model_key)
        if model.source.startswith("ollama:"):
            return _pull_ollama(model.source.removeprefix("ollama:"))
        if not model.source:
            raise ValueError(f"Model '{model_key}' has no source configured")
        target_dir = output_dir or PROJECT_ROOT / ".codeagents" / "weights"
        target_dir.mkdir(parents=True, exist_ok=True)
        parsed = urlparse(model.source)
        filename = Path(parsed.path).name or f"{model.key}.weights"
        target = target_dir / filename
        urlretrieve(model.source, target)
        return {"exit_code": 0, "path": str(target)}

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        model = self._profile_for(request.model)
        try:
            if isinstance(self.runtime, RoutedRuntime):
                self.prepare_chat_model(model)
            response = self.runtime.infer(
                model=model,
                chat=request.chat,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
        except Exception as exc:
            self.logger.record_error(request=request, error=str(exc))
            raise
        self.logger.record_success(request=request, response=response)
        return response

    def batch(self, request: BatchInferenceRequest) -> BatchInferenceResponse:
        return BatchInferenceResponse(responses=[self.infer(item) for item in request.requests])

    def _profile_for(self, requested: str | None) -> ModelProfile:
        app_config = load_app_config()
        if requested is None:
            return app_config.model(None)
        if requested in app_config.models:
            return app_config.model(requested)
        if split_provider_prefix(requested, app_config.provider_ids())[0] is not None:
            from codeagents.core.runtime.router import ModelRouter

            return ModelRouter(app_config).for_task(requested)
        registered = self.registry.get(requested)
        if registered.backend == "llama_cpp":
            profile = self.llama_profile(requested)
            if profile is not None:
                return profile
        base = app_config.model(registered.profile if registered.profile in app_config.models else None)
        # The registry can reuse an unrelated profile for temperature and context.
        # Drafting belongs to the explicitly configured model and native endpoint.
        draft = None
        if (registered.backend == "ollama" and registered.profile == base.key
                and registered.runtime_model == base.name):
            draft = base.draft_num_predict
        return ModelProfile(
            key=registered.key,
            name=registered.runtime_model,
            role=base.role,
            context_tokens=base.context_tokens,
            temperature=base.temperature,
            notes=registered.notes,
            provider=base.provider if draft is not None else None,
            draft_num_predict=draft,
        )


def _spawn_if_available(command: list[str]) -> dict[str, Any]:
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except FileNotFoundError:
        return {
            "started": False,
            "command": command,
            "error": f"Executable not found: {command[0]}",
        }
    return {"started": True, "pid": process.pid, "command": command}


def _pull_ollama(name: str) -> dict[str, Any]:
    """Blocking pull through the model manager, so the disk-space guard of the
    GUI's Models dialog applies here too (``ollama pull`` had none)."""
    from codeagents.core.runtime.model_manager import DiskSpaceError, OllamaModelManager

    last: dict[str, Any] = {}
    try:
        for row in OllamaModelManager().pull(name):
            last = row
    except DiskSpaceError as exc:
        return {"exit_code": 1, "model": name, "error": "disk_space", "stderr": str(exc)}
    if last.get("type") == "done":
        return {"exit_code": 0, "model": name}
    return {"exit_code": 1, "model": name, "stderr": str(last.get("message") or "pull failed")}


def _toml_string(value: str, *, bare: bool = False) -> str:
    if bare:
        if not value.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"Model key is not safe for a TOML bare key: {value}")
        return value
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'
