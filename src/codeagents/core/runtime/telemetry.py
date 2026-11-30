"""Read live model state and administer idle local inference runtimes."""

from __future__ import annotations

import json
import re
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from codeagents.core.budget.context_overrides import (
    MAX_CONTEXT, MIN_CONTEXT, context_preferences, set_context_preferences,
)
from codeagents.core.config import AppConfig, ModelProfile
from codeagents.core.runtime.llama_server import ManagedLlamaServer
from codeagents.core.runtime.model_insights import architecture, gguf_model_info, inkling_architecture
from codeagents.core.runtime.model_manager import (
    ModelManagerError,
    kv_bytes_per_elem,
    kv_shape_from_model_info,
    validate_model_name,
)
from codeagents.core.runtime.model_usage import (
    RequestModel, RuntimeModelBusy, active_requests, model_identity, model_unload,
)
from codeagents.core.runtime.providers.activity import is_local_url
from codeagents.core.runtime.providers.base import BaseProvider, llama_context_size
from codeagents.core.runtime.providers.llama_activations import LlamaActivationProvider
from codeagents.core.runtime.providers.ollama import OllamaNativeProvider
from codeagents.core.runtime.providers.openai_compat import OpenAICompatProvider, can_start_local
from codeagents.core.runtime.providers.registry import ProviderRegistry
from codeagents.core.runtime.router import AUTO_ALIASES, ModelRouter

_POLL_SECONDS = 2.0
_TAG_SECONDS = 30.0
_ACTIVE_IN_NAME = re.compile(r"(?:^|[-_/])a(\d+(?:\.\d+)?)b(?=$|[-_/:.])", re.IGNORECASE)
_PARAMETER_SIZE = re.compile(r"\s*(\d+(?:\.\d+)?)\s*([KMBT])\s*", re.IGNORECASE)


class RuntimeOperationUnsupported(ValueError):
    pass


def _map(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _rows(value: Any) -> list[dict[str, Any]] | None:
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else None


def _positive(value: Any) -> int | None:
    return value if type(value) is int and value > 0 else None


def _metric(value: int | None = None, kind: str = "exact", source: str | None = None) -> dict[str, Any]:
    return {"value": value, "kind": kind if value is not None else "unknown", "source": source if value is not None else None}


def _name(row: dict[str, Any]) -> str:
    name = row.get("name") or row.get("model") or row.get("id")
    return name if isinstance(name, str) else ""


def _find_model(
    rows: list[dict[str, Any]], backend: str, identity: str,
) -> dict[str, Any] | None:
    return next((row for row in rows if model_identity(backend, _name(row)) == identity), None)


def _observed_models(rows: list[dict[str, Any]], backend: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        result.setdefault(model_identity(backend, _name(row)), row)
    return result


def _backend(provider: BaseProvider) -> str:
    return provider.server if isinstance(provider, OpenAICompatProvider) else provider.kind


def _ollama_context(show: dict[str, Any]) -> tuple[int | None, int | None]:
    info = _map(show.get("model_info"))
    details = _map(show.get("details"))
    architecture = info.get("general.architecture")
    nominal = _positive(info.get(f"{architecture}.context_length")) or _positive(details.get("context_length"))
    # Ollama clamps GGUF requests to the training window. MLX's /api/show
    # can report the manifest's context while the runner uses its own limit.
    engine_max = nominal if details.get("format") == "gguf" else None
    return nominal, engine_max


def _context_request_limit(
    provider: BaseProvider, model_max: int | None, engine_max: int | None,
) -> tuple[int, str]:
    limits = [(MAX_CONTEXT, "codeagents")]
    if isinstance(provider, OllamaNativeProvider):
        if cap := _positive(provider.quirks.get("max_num_ctx")):
            limits.append((cap, "provider"))
        if engine_max is not None:
            limits.append((engine_max, "ollama_engine"))
        elif model_max is not None:
            limits.append((model_max, "model_metadata"))
    return min(limits, key=lambda limit: limit[0])


def _get(provider: BaseProvider, url: str) -> Any:
    try:
        return provider._get_json(url, timeout=1.0)
    except Exception:
        return None


def _ollama_rows(provider: BaseProvider, endpoint: str) -> list[dict[str, Any]] | None:
    try:
        return provider._ollama_models(provider._root, endpoint, timeout=1.0)
    except Exception:
        return None


def _parameter_metrics(
    model: str, info: dict[str, Any], details: dict[str, Any], llama: dict[str, Any],
) -> dict[str, Any]:
    count = _positive(info.get("general.parameter_count"))
    total = _metric(count, source="Ollama /api/show model_info")
    if count is None:
        count = _positive(llama.get("n_params"))
        total = _metric(count, source="llama.cpp /v1/models meta.n_params")
    if count is None:
        size = _PARAMETER_SIZE.fullmatch(str(details.get("parameter_size", "")))
        if size:
            scale = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000, "T": 1_000_000_000_000}
            count = round(float(size[1]) * scale[size[2].upper()])
            total = _metric(count, "estimate", "Ollama model parameter_size")
    per_token = _positive(info.get("general.active_parameter_count"))
    source = "Model metadata (nominal per token)"
    if per_token is None:
        match = _ACTIVE_IN_NAME.search(model)
        if match:
            per_token = round(float(match[1]) * 1_000_000_000)
            source = "Model name (nominal per token)"
    active = _metric(per_token, "estimate", source) if per_token and (count is None or per_token <= count) else _metric()
    return {"total": total, "active": active}


class RuntimeTelemetry:
    def __init__(
        self, config: AppConfig, llama: ManagedLlamaServer,
        llama_profile: Callable[[str], ModelProfile | None],
        llama_weights: Callable[[ModelProfile], Path] | None = None,
    ) -> None:
        self.config = config
        self.providers = ProviderRegistry(config)
        self.llama = llama
        self.llama_profile = llama_profile
        self.llama_weights = llama_weights
        self.router = ModelRouter(config)
        self._probe_lock = threading.Lock()
        self._probes: dict[str, tuple[float, list[dict[str, Any]] | None]] = {}
        self._tags: dict[str, tuple[float, dict[str, dict[str, Any]]]] = {}

    def _profile(self, model: str) -> ModelProfile | None:
        if not model or model.lower() in AUTO_ALIASES:
            return None
        return self.config.models.get(model) or self.llama_profile(model) or self.router.for_task(model)

    def _editable(self, provider: BaseProvider, profile: ModelProfile) -> bool:
        if isinstance(provider, OllamaNativeProvider):
            return provider.config.locality == "local" and not profile.name.lower().endswith("-cloud")
        return can_start_local(provider.config) and self.llama_profile(profile.key) is not None

    def _poll(self, provider: BaseProvider) -> list[dict[str, Any]] | None:
        if provider.config.locality != "local":
            return None
        backend = _backend(provider)
        if backend == "ollama":
            return _ollama_rows(provider, "ps")
        if backend == "llama.cpp":
            data = _rows(_map(_get(provider, f"{provider._base}/models")).get("data"))
            if not data:
                return data
            props = _map(_get(provider, f"{provider._root}/props"))
            if len(data) == 1 and props:
                row = data[0]
                if props.get("is_sleeping") is True:
                    return []
                return [{**row, "context_length": llama_context_size(props)}]
            # Router-mode model listings include cold and loaded entries.
            return [row for row in data if _map(row.get("status")).get("value") == "loaded"] or None
        return None

    def _poll_all(self, providers: list[BaseProvider]) -> dict[str, list[dict[str, Any]] | None]:
        with self._probe_lock:
            now = time.monotonic()
            refresh = [item for item in providers if self._probes.get(item.id, (0, None))[0] <= now]
            if refresh:
                with ThreadPoolExecutor(max_workers=min(8, len(refresh))) as pool:
                    for provider, rows in zip(refresh, pool.map(self._poll, refresh)):
                        self._probes[provider.id] = (time.monotonic() + _POLL_SECONDS, rows)
            return {provider.id: self._probes[provider.id][1] for provider in providers}

    def _ollama_tag(self, provider: BaseProvider, model: str) -> dict[str, Any]:
        with self._probe_lock:
            now = time.monotonic()
            until, tags = self._tags.get(provider.id, (0, {}))
            if now >= until:
                tags = _observed_models(_ollama_rows(provider, "tags") or [], "ollama")
                self._tags[provider.id] = (now + _TAG_SECONDS, tags)
        return tags.get(model_identity("ollama", model), {})

    def _row(
        self, target: RequestModel, provider: BaseProvider, *, profile: ModelProfile | None,
        observed: dict[str, Any] | None, loaded: bool | None, requests: int, managed: bool,
        endpoint_busy: bool,
    ) -> dict[str, Any]:
        ollama = target.backend == "ollama"
        local = provider.config.locality == "local"
        record = observed or {}
        reported_ctx = _positive(record.get("context_length"))
        source = ("ollama_ps" if ollama else "llama_props") if reported_ctx is not None else None
        requested_ctx = None
        override_ctx = None
        next_ctx = None
        safe_max = None
        default_ctx = None
        nominal_ctx = None
        engine_max = None
        info: dict[str, Any] = {}
        show: dict[str, Any] = {}
        tag: dict[str, Any] = {}
        llama = _map(record.get("meta"))
        cloud_proxy = ollama and target.name.lower().endswith("-cloud")
        if ollama and local and not cloud_proxy:
            show = provider._ollama_show(provider._root, target.name, timeout=1.0) or {}
            info = _map(show.get("model_info"))
            nominal_ctx, engine_max = _ollama_context(show)
            if source and (record.get("runner") == "mlx" or _map(show.get("details")).get("format") == "safetensors"):
                source = "ollama_ps_mlx"
            if loaded:
                tag = self._ollama_tag(provider, target.name)
        elif target.backend == "llama.cpp":
            nominal_ctx = _positive(llama.get("n_ctx_train"))

        arch_info = info
        arch_source = "ollama_show"
        weight_file = _metric()
        if local and profile and not ollama:
            path = None
            try:
                if isinstance(provider, LlamaActivationProvider):
                    path = provider.weights(profile.name)
                elif (target.backend == "llama.cpp" and self.llama_weights and can_start_local(provider.config)
                      and (managed or observed is None)):
                    path = self.llama_weights(profile)
            except (OSError, ValueError):
                pass  # Missing local files still yield a valid runtime row.
            if path is not None:
                arch_info = gguf_model_info(path)
                arch_source = "gguf_header"
                if arch_info.get("general.architecture"):
                    try:
                        weight_file = _metric(_positive(path.stat().st_size), source="GGUF file size")
                    except OSError:
                        pass

        layout = architecture(arch_info, arch_source)
        if (layout["arch"] == "inkling2_loop" and is_local_url(provider.config.base_url)
                and _map(show.get("details")).get("format") == "safetensors"):
            # show is tag-based. If a tag moved since this runner loaded, the
            # two sources can describe different checkpoints with the same arch.
            installed = tag if loaded else self._ollama_tag(provider, target.name)
            digest = installed.get("digest")
            if not loaded or digest == record.get("digest"):
                layout = inkling_architecture(layout, digest)

        native = isinstance(provider, OllamaNativeProvider) and local
        editable = profile is not None and self._editable(provider, profile)
        maximum, limit_source = _context_request_limit(provider, nominal_ctx, engine_max) if editable else (None, None)
        request_max = maximum if editable else nominal_ctx
        if profile is not None:
            if editable:
                preferences = context_preferences(profile.key)
                default_ctx = provider.default_context_window(profile) if native else profile.context_tokens
                override_ctx = preferences.context_window
                safe_max = preferences.safe_max_tokens
                if maximum is not None and safe_max is not None:
                    request_max = min(maximum, safe_max)
                requested_ctx = override_ctx or default_ctx
                next_ctx = preferences.request(default_ctx)
                if native:
                    next_ctx = provider.cap_context_window(next_ctx)
            elif not ollama:
                requested_ctx = provider.context_window_hint(profile)
                if source is None and not local and requested_ctx:
                    source = "configured"

        kv_shape = kv_shape_from_model_info(info) if loaded and reported_ctx else None
        weights = _positive(tag.get("size")) or _positive(llama.get("n_bytes"))
        memory = {
            "total": _metric(_positive(record.get("size")), source="Ollama /api/ps size") if ollama else _metric(),
            "weights": _metric(weights, "estimate", "Ollama model file size" if ollama else "llama.cpp model size"),
            "kv_cache": _metric(
                kv_shape.bytes_for(reported_ctx, kv_bytes_per_elem()) if kv_shape else None,
                "estimate", "GGUF attention layout and configured KV precision for one context",
            ),
            "input": _metric(),
            "output": _metric(),
        }
        return {
            "model": target.name, "key": profile.key if profile else target.key,
            "provider": provider.id, "backend": target.backend,
            "active_requests": requests, "loaded": loaded,
            "can_unload": bool(loaded and not requests and (
                managed and not endpoint_busy or ollama and local and is_local_url(provider.config.base_url)
            )),
            "context": {
                "requested_tokens": requested_ctx, "effective_tokens": reported_ctx,
                "override_tokens": override_ctx, "next_request_tokens": next_ctx,
                "default_tokens": default_ctx, "nominal_tokens": nominal_ctx, "engine_max_tokens": engine_max,
                "safe_max_tokens": safe_max, "absolute_max_tokens": maximum, "absolute_max_source": limit_source,
                "max_tokens": request_max, "source": source, "editable": editable,
                "busy": endpoint_busy if editable and target.backend == "llama.cpp" else requests > 0,
            },
            "architecture": layout,
            "weight_file": weight_file,
            "memory": memory,
            "parameters": _parameter_metrics(target.name, info, _map(show.get("details") or record.get("details")), llama),
        }

    def inventory(self, model: str = "") -> dict[str, Any]:
        selected = self._profile(model)
        providers = {key: self.providers.get(key) for key in self.providers.ids()}
        polls = self._poll_all([
            provider for provider in providers.values()
            if provider.config.locality == "local" and _backend(provider) in {"ollama", "llama.cpp"}
        ])
        inflight = active_requests()
        owned = self.llama.active_models(wait=False)

        requests_by_endpoint: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
        for target, count in inflight.items():
            requests_by_endpoint[target.endpoint][target.identity] += count

        listed: dict[tuple[tuple[str, str, str], str], dict[str, Any]] = {}

        def row(
            target: RequestModel, provider: BaseProvider, profile: ModelProfile | None,
            endpoint: tuple[str, str, str], identity: str,
        ) -> dict[str, Any]:
            records = polls.get(provider.id)
            observation = _find_model(records, target.backend, identity) if records else None
            owner = owned.get((provider.id, provider.config.base_url))
            managed = bool(profile and owner == profile.key)
            loaded = observation is not None if records is not None else (True if managed else None)
            requests = requests_by_endpoint.get(endpoint)
            return self._row(
                target, provider, profile=profile, observed=observation, loaded=loaded, managed=managed,
                requests=requests.get(identity, 0) if requests else 0, endpoint_busy=bool(requests),
            )

        def add(target: RequestModel, provider: BaseProvider, profile: ModelProfile | None) -> None:
            key = target.endpoint, target.identity
            if key not in listed:
                listed[key] = row(target, provider, profile, *key)

        for provider in providers.values():
            backend = _backend(provider)
            owner = owned.get((provider.id, provider.config.base_url))
            owned_profile = self.llama_profile(owner) if owner else None
            profiles: dict[str, ModelProfile] = {}
            remaining_profiles = iter(self.config.models.values())
            for observation in polls.get(provider.id) or []:
                name = _name(observation)
                if not name:
                    continue
                target = RequestModel(provider.config, backend, name)
                identity = target.identity
                profile = owned_profile or profiles.get(identity)
                if profile is None:
                    # Advance only as far as the first match. Later rows reuse
                    # the profiles already seen, in configuration order.
                    for candidate in remaining_profiles:
                        if self.config.provider_for(candidate).id != provider.id:
                            continue
                        key = model_identity(backend, candidate.name)
                        profiles.setdefault(key, candidate)
                        if key == identity:
                            profile = candidate
                            break
                add(target, provider, profile)
            if owned_profile:
                add(RequestModel(provider.config, backend, owned_profile.name, owner), provider, owned_profile)
        for target in inflight:
            provider = providers.get(target.config.id)
            if provider is not None:
                add(target, provider, self.config.models.get(target.key or ""))

        selected_row = None
        if selected:
            provider = self.providers.for_model(selected)
            target = RequestModel(provider.config, _backend(provider), selected.name, selected.key)
            selected_row = row(target, provider, selected, target.endpoint, target.identity)
        return {
            "models": [item for item in listed.values() if item["loaded"] or item["active_requests"]],
            "selected": selected_row,
        }

    def set_context(self, model: str, updates: Mapping[str, int | None]) -> dict[str, Any]:
        profile = self._profile(model)
        if profile is None:
            raise RuntimeOperationUnsupported("This runtime does not accept context window requests for that model.")
        provider = self.providers.for_model(profile)
        if not self._editable(provider, profile):
            raise RuntimeOperationUnsupported("This runtime does not accept context window requests for that model.")
        target = RequestModel(provider.config, _backend(provider), profile.name, profile.key)
        with model_unload(target, whole_endpoint=target.backend == "llama.cpp"):
            maximum = MAX_CONTEXT
            if isinstance(provider, OllamaNativeProvider) and any(
                type(value) is int and MIN_CONTEXT <= value <= MAX_CONTEXT for value in updates.values()
            ):
                show = provider._ollama_show(provider._root, target.name, timeout=1.0) or {}
                maximum, _ = _context_request_limit(provider, *_ollama_context(show))
            set_context_preferences(profile.key, updates, absolute_max=maximum)
        return self.inventory(model)["selected"]

    def unload(self, model: str, provider_id: str) -> dict[str, str]:
        provider = self.providers.get(provider_id)
        backend = _backend(provider)
        if can_start_local(provider.config):
            owner = self.llama.active_models(wait=False).get((provider.id, provider.config.base_url))
            profile = self.llama_profile(owner) if owner else None
            if profile is None or profile.name != model:
                raise RuntimeOperationUnsupported("Only an app-managed llama.cpp model can be unloaded.")

            def check_slots() -> None:
                slots = _rows(_get(provider, f"{provider._root}/slots"))
                if slots is not None and any(slot.get("is_processing") is True for slot in slots):
                    raise RuntimeModelBusy(f"{model} is processing a request.")

            if not self.llama.stop(provider.config, owner, before_stop=check_slots):
                raise RuntimeOperationUnsupported("Only an app-managed llama.cpp model can be unloaded.")
        elif backend == "ollama" and provider.config.locality == "local" and is_local_url(provider.config.base_url):
            model = validate_model_name(model)
            target = RequestModel(provider.config, backend, model)
            with model_unload(target):
                rows = self._poll(provider)
                if rows is None:
                    raise ModelManagerError("Ollama did not report its loaded models.")
                loaded = _find_model(rows, backend, target.identity)
                if loaded is not None:
                    try:
                        request = provider._request(f"{provider._root}/api/generate", {"model": _name(loaded), "keep_alive": 0})
                        with provider.opener.open(request, timeout=5) as response:
                            result = _map(json.load(response))
                        if result.get("done") is not True or result.get("error"):
                            raise ValueError("Ollama did not acknowledge the unload.")
                    except Exception as exc:
                        raise ModelManagerError(f"Could not unload {model}: {exc}") from exc
                    for attempt in range(3):
                        remaining = self._poll(provider)
                        if remaining is None:
                            raise ModelManagerError("Ollama did not confirm that the model left memory.")
                        if _find_model(remaining, backend, target.identity) is None:
                            break
                        if attempt < 2:
                            time.sleep(0.1)
                    else:
                        raise RuntimeModelBusy(f"Ollama still reports {model} in memory after requesting an unload.")
        else:
            raise RuntimeOperationUnsupported("This runtime does not support model unloads.")
        with self._probe_lock:
            self._probes.clear()
        return {"unloaded": model}
