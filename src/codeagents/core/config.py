from __future__ import annotations

import ipaddress
import os
import re
import tomllib
from collections.abc import Container
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Provider id of the endpoint described by ``[runtime]`` (always present).
DEFAULT_PROVIDER_ID = "default"
PROVIDER_KINDS = ("openai_compat", "ollama", "anthropic", "llama_activations")
_KIND_ALIASES = {"openai": "openai_compat", "openai-compat": "openai_compat"}
_AUTH_SCHEMES = ("bearer", "api-key", "x-api-key", "none")
_PROVIDER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_DEFAULT_BASE_URLS = {
    "llama_activations": "gguf://localhost",
    "ollama": "http://127.0.0.1:11434",
    "anthropic": "https://api.anthropic.com",
}
# Seconds a streaming model request may stay silent (no byte from the
# runtime) before the agent cancels it; ``stall_timeout`` in [runtime] /
# [providers.<id>], ``CODEAGENTS_STALL_TIMEOUT`` overrides, 0 disables.
DEFAULT_STALL_TIMEOUT = 300.0


@dataclass(frozen=True)
class RuntimeConfig:
    base_url: str
    api_key: str | None = field(repr=False)
    default_model: str
    embedding_model: str | None = None
    # Provider used for models without an explicit ``provider`` (and for raw
    # model names without a ``<provider>/`` prefix).
    default_provider: str = DEFAULT_PROVIDER_ID
    # Provider that serves embeddings; ``default`` keeps them on [runtime].
    embedding_provider: str = DEFAULT_PROVIDER_ID
    api_key_env: str | None = None
    # Provider quirks for the [runtime] endpoint (e.g. ``server = "ollama"``
    # when Ollama listens on a non-default port).
    quirks: dict[str, Any] = field(default_factory=dict)
    # Adapter for the [runtime] endpoint. ``ollama`` = native /api/chat,
    # which (unlike Ollama's /v1) honours num_ctx from registry/model_params.
    kind: str = "openai_compat"
    stall_timeout: float = DEFAULT_STALL_TIMEOUT


@dataclass(frozen=True)
class ProviderConfig:
    """One inference endpoint from ``[providers.<id>]`` (or ``[runtime]``).

    The API key is never stored here when it comes from the environment or the
    Keychain — :meth:`resolve_api_key` looks it up at request time.
    """

    id: str
    kind: str = "openai_compat"
    base_url: str = ""
    locality: str = "local"
    api_key_env: str | None = None
    api_key_keychain: str | None = None
    api_key_account: str | None = None
    # Literal key: only for dummy keys of local servers (LM Studio, vLLM).
    api_key: str | None = field(default=None, repr=False)
    auth_scheme: str = "bearer"
    headers: dict[str, str] = field(default_factory=dict)
    quirks: dict[str, Any] = field(default_factory=dict)
    embedding_model: str | None = None
    keep_alive: str | int | None = None
    timeout: float = 1800.0
    stall_timeout: float = DEFAULT_STALL_TIMEOUT

    @classmethod
    def from_runtime(cls, runtime: RuntimeConfig) -> "ProviderConfig":
        return cls(
            id=DEFAULT_PROVIDER_ID,
            kind=runtime.kind,
            base_url=runtime.base_url,
            locality=_guess_locality(runtime.base_url),
            api_key=runtime.api_key,
            api_key_env=runtime.api_key_env,
            embedding_model=runtime.embedding_model,
            quirks=dict(runtime.quirks),
            stall_timeout=runtime.stall_timeout,
        )

    def resolve_api_key(self) -> str | None:
        from codeagents.core.secrets import (
            read_env_secret,
            read_keychain_secret,
            resolve_secret_ref,
        )

        if self.api_key:
            # ``api_key = "keychain:<service>/<account>"`` is a reference.
            return resolve_secret_ref(self.api_key)
        value = read_env_secret(self.api_key_env)
        if value:
            return value
        if self.api_key_keychain:
            return read_keychain_secret(self.api_key_keychain, self.api_key_account)
        return None

    @property
    def key_source(self) -> str:
        """Where the key comes from (for display; never the key itself)."""
        if self.api_key_env:
            return f"env:{self.api_key_env}"
        if self.api_key:
            from codeagents.core.secrets import parse_keychain_ref

            return "keychain" if parse_keychain_ref(self.api_key) else "inline"
        if self.api_key_keychain:
            return "keychain"
        return "none"


@dataclass(frozen=True)
class LlamaServerConfig:
    """Local launcher settings from models.toml, independent of wire parameters."""
    binary: str = "llama-server"
    mtp_draft_tokens: int = 0
    mtp_min_probability: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.binary, str) or not self.binary:
            raise ValueError("llama_server.binary must be a non-empty path")
        if type(self.mtp_draft_tokens) is not int or self.mtp_draft_tokens < 0:
            raise ValueError("llama_server.mtp_draft_tokens must be a non-negative integer")
        if not 0 <= self.mtp_min_probability <= 1:
            raise ValueError("llama_server.mtp_min_probability must be between 0 and 1")


@dataclass(frozen=True)
class ModelProfile:
    key: str
    name: str
    role: str
    context_tokens: int
    temperature: float
    notes: str = ""
    # Provider id serving this model; None = ``[runtime].default_provider``.
    provider: str | None = None
    # Declared capabilities that override runtime detection, e.g.
    # ``caps = ["audio_in"]`` for a model that accepts audio input.
    caps: tuple[str, ...] = ()
    # Default for requests that leave the effort unset.
    reasoning_effort: str | None = None
    # Profile keys or model names tried in order when this model is not
    # installed (see ModelRouter).
    fallback: tuple[str, ...] = ()
    llama_server: LlamaServerConfig = field(default_factory=LlamaServerConfig)
    # Accepted reasoning controls where the backend cannot discover them.
    reasoning_values: tuple[bool | str, ...] | None = None
    # Explicit native Ollama runner option. Omission keeps the model's default.
    draft_num_predict: int | None = None

    def for_runtime_model(
        self, *, key: str, name: str, notes: str, provider: str | None = None,
        caps: tuple[str, ...] = (), draft_num_predict: int | None = None,
    ) -> ModelProfile:
        """Use this profile's generation defaults for a separate runtime model."""
        return ModelProfile(
            key=key, name=name, role=self.role, context_tokens=self.context_tokens,
            temperature=self.temperature, notes=notes, provider=provider, caps=caps,
            draft_num_predict=draft_num_predict,
        )


# Shared names for legacy defaults and approximate level mapping.
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")
_REASONING_LEVEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


@dataclass(frozen=True)
class RoutingConfig:
    """``[routing]``: the "Auto" model choice (``ModelRouter.route``)."""

    # Profile that classifies requests the rules can't place; "" = rules only.
    classifier: str = ""
    classifier_timeout: float = 2.5
    # imp-architect: profile (or model) for plan-mode turns that did not name
    # a model explicitly; "" = plan with the same models as everything else.
    plan_model: str = ""


@dataclass(frozen=True)
class SttConfig:
    """``[stt]``: speech-to-text front end for voice messages (``core.stt``)."""

    # "auto" (Qwen3-ASR → GigaAM → native), "qwen3-asr", "gigaam", "native"
    # (an audio-capable chat model such as gemma4:e4b) or "off".
    engine: str = "auto"
    qwen3_asr_model: str = "mlx-community/Qwen3-ASR-1.7B-8bit"
    gigaam_model: str = "v3_e2e_rnnt"
    # Spoken language hint ("" = detect).
    language: str = ""
    # Profile/model for the native engine ("" = first model that can listen).
    native_model: str = ""
    # Seconds an idle in-process ASR model stays loaded.
    keep_loaded_s: float = 300.0


STT_ENGINES = ("auto", "qwen3-asr", "gigaam", "native", "off")


@dataclass(frozen=True)
class AppConfig:
    runtime: RuntimeConfig
    models: dict[str, ModelProfile]
    # Configured ``[providers.*]`` (without the implicit ``default``).
    providers: dict[str, ProviderConfig] = field(default_factory=dict)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    stt: SttConfig = field(default_factory=SttConfig)

    def model(self, key: str | None = None) -> ModelProfile:
        selected = key or self.runtime.default_model
        try:
            return self.models[selected]
        except KeyError as exc:
            available = ", ".join(sorted(self.models))
            raise ValueError(f"Unknown model profile '{selected}'. Available: {available}") from exc

    def provider(self, provider_id: str | None = None) -> ProviderConfig:
        selected = provider_id or self.runtime.default_provider or DEFAULT_PROVIDER_ID
        if selected == DEFAULT_PROVIDER_ID:
            return ProviderConfig.from_runtime(self.runtime)
        try:
            return self.providers[selected]
        except KeyError as exc:
            available = ", ".join(self.provider_ids())
            raise ValueError(f"Unknown provider '{selected}'. Available: {available}") from exc

    def provider_ids(self) -> list[str]:
        return [DEFAULT_PROVIDER_ID, *sorted(self.providers)]

    def split_model(self, name: str) -> tuple[str | None, str]:
        return split_provider_prefix(name, self.providers, implicit_default=True)

    def provider_for(self, model: ModelProfile) -> ProviderConfig:
        return self.provider(model.provider)


def load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def load_app_config(path: Path | None = None) -> AppConfig:
    config_path = path or PROJECT_ROOT / "config" / "models.toml"
    raw = load_toml(config_path)

    providers = _parse_providers(raw.get("providers", {}), config_path)
    known = {DEFAULT_PROVIDER_ID, *providers}

    runtime_raw = raw.get("runtime", {})
    api_key_env = runtime_raw.get("api_key_env", "CODEAGENTS_API_KEY")
    runtime = RuntimeConfig(
        base_url=runtime_raw.get("base_url", "http://localhost:11434/v1"),
        api_key=os.getenv(api_key_env),
        default_model=runtime_raw.get("default_model", "general"),
        embedding_model=runtime_raw.get("embedding_model"),
        default_provider=_known_provider(
            runtime_raw.get("default_provider", DEFAULT_PROVIDER_ID),
            known,
            "[runtime].default_provider",
        ),
        embedding_provider=_known_provider(
            runtime_raw.get("embedding_provider", DEFAULT_PROVIDER_ID),
            known,
            "[runtime].embedding_provider",
        ),
        api_key_env=api_key_env,
        quirks=dict(runtime_raw.get("quirks") or {}),
        kind=_parse_kind(runtime_raw.get("kind", "openai_compat"), "[runtime]"),
        stall_timeout=float(runtime_raw.get("stall_timeout", DEFAULT_STALL_TIMEOUT)),
    )

    models: dict[str, ModelProfile] = {}
    default_provider = None
    for key, value in raw.get("models", {}).items():
        provider = value.get("provider")
        if provider is not None:
            provider = _known_provider(str(provider), known, f"[models.{key}].provider")
        provider_id = provider or runtime.default_provider
        if provider_id == DEFAULT_PROVIDER_ID:
            if default_provider is None:
                default_provider = ProviderConfig.from_runtime(runtime)
            provider_config = default_provider
        else:
            provider_config = providers[provider_id]
        context_tokens = value.get("context_tokens")
        if context_tokens is None:
            context_tokens = _default_context_tokens(str(value["name"]), provider_config)
        reasoning_values = parse_reasoning_values(
            value.get("reasoning_values"), f"[models.{key}].reasoning_values"
        )
        options = value.get("options", {})
        if not isinstance(options, dict):
            raise ValueError(f"[models.{key}.options] must be a table")
        draft = options.get("draft_num_predict")
        if draft is not None:
            where = f"[models.{key}.options].draft_num_predict"
            if provider_config.kind != "ollama":
                raise ValueError(f"{where} requires a native Ollama provider")
            # The llama-server runner parses --spec-draft-n-max as a C++ int.
            if type(draft) is not int or not 0 <= draft <= 2**31 - 1:
                raise ValueError(f"{where} must be an integer from 0 to 2147483647")
        configured_values = reasoning_values
        if configured_values is None:
            configured_values = provider_reasoning_values(provider_config, value["name"])
        models[key] = ModelProfile(
            key=key,
            name=value["name"],
            role=value.get("role", key),
            context_tokens=int(context_tokens),
            temperature=float(value.get("temperature", 0.2)),
            notes=value.get("notes", ""),
            provider=provider,
            caps=_parse_caps(value.get("caps"), f"[models.{key}].caps"),
            reasoning_effort=_parse_effort(
                value.get("reasoning_effort", value.get("think")),
                f"[models.{key}].reasoning_effort",
                configured_values,
            ),
            fallback=_parse_names(value.get("fallback"), f"[models.{key}].fallback"),
            llama_server=LlamaServerConfig(**value.get("llama_server", {})),
            reasoning_values=reasoning_values,
            draft_num_predict=draft,
        )

    if not models:
        raise ValueError(f"No model profiles configured in {config_path}")

    return AppConfig(
        runtime=runtime,
        models=models,
        providers=providers,
        routing=_parse_routing(raw.get("routing", {}), config_path),
        stt=_parse_stt(raw.get("stt", {}), config_path),
    )


def parse_reasoning_values(raw: Any, where: str) -> tuple[bool | str, ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or any(
        not isinstance(v, bool) and not (isinstance(v, str) and _REASONING_LEVEL.fullmatch(v))
        for v in raw
    ):
        raise ValueError(f"{where} must be a list of booleans or level names")
    return tuple(dict.fromkeys(raw))


def provider_reasoning_values(provider: ProviderConfig, model_name: str) -> tuple[bool | str, ...] | None:
    raw = provider.quirks.get("reasoning_values")
    if isinstance(raw, dict):
        raw = raw.get(model_name)
    return parse_reasoning_values(raw, f"[providers.{provider.id}].quirks.reasoning_values")


def _parse_effort(raw: Any, where: str, values: tuple[bool | str, ...] | None = None) -> str | None:
    """``reasoning_effort`` (alias ``think``): a level; ``false`` = "none",
    ``true`` = the model's default."""
    if raw is None or raw == "" or raw is True:
        return None
    if raw is False:
        return "none"
    level = str(raw).strip().lower()
    if level in {"off", "false", "disabled"}:
        level = "none"
    declared = {v.lower() for v in values or () if isinstance(v, str)}
    if level not in {*REASONING_EFFORTS, "on", *declared}:
        raise ValueError(f"{where} must be a standard or explicitly declared reasoning level")
    return level


def _parse_names(raw: Any, where: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ValueError(f"{where} must be a list of strings")
    return tuple(item.strip() for item in raw if item.strip())


def _parse_routing(raw: Any, config_path: Path) -> RoutingConfig:
    if not isinstance(raw, dict):
        raise ValueError(f"[routing] must be a table in {config_path}")
    timeout = float(raw.get("classifier_timeout", RoutingConfig.classifier_timeout))
    if timeout <= 0:
        raise ValueError("[routing].classifier_timeout must be positive")
    return RoutingConfig(
        classifier=str(raw.get("classifier") or "").strip(),
        classifier_timeout=timeout,
        plan_model=str(raw.get("plan_model") or "").strip(),
    )


def _parse_stt(raw: Any, config_path: Path) -> SttConfig:
    if not isinstance(raw, dict):
        raise ValueError(f"[stt] must be a table in {config_path}")
    engine = str(raw.get("engine") or SttConfig.engine).strip().lower()
    if engine not in STT_ENGINES:
        raise ValueError(f"[stt].engine must be one of {', '.join(STT_ENGINES)}")
    defaults = SttConfig()
    return SttConfig(
        engine=engine,
        qwen3_asr_model=str(raw.get("qwen3_asr_model") or defaults.qwen3_asr_model),
        gigaam_model=str(raw.get("gigaam_model") or defaults.gigaam_model),
        language=str(raw.get("language") or "").strip(),
        native_model=str(raw.get("native_model") or "").strip(),
        keep_loaded_s=float(raw.get("keep_loaded_s", defaults.keep_loaded_s)),
    )


def _default_context_tokens(name: str, provider: ProviderConfig) -> int:
    """Window of a profile without ``context_tokens``.

    A local model's window is ``num_ctx`` in ``registry/model_params`` (what
    the runtime is sent), so the profile repeats it instead of carrying a
    second, drifting number. Cloud profiles must state theirs.
    """
    if provider.locality != "local":
        return 8192
    from codeagents.core.budget.params import context_window_for

    return context_window_for(name)


def _parse_kind(raw: Any, where: str) -> str:
    kind = str(raw or "openai_compat").strip().lower()
    kind = _KIND_ALIASES.get(kind, kind)
    if kind not in PROVIDER_KINDS:
        raise ValueError(f"{where}: kind must be one of {', '.join(PROVIDER_KINDS)}")
    return kind


def _parse_caps(raw: Any, where: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ValueError(f"{where} must be a list of strings")
    return tuple(item.strip().lower() for item in raw if item.strip())


def _parse_providers(raw: Any, config_path: Path) -> dict[str, ProviderConfig]:
    if not isinstance(raw, dict):
        raise ValueError(f"[providers] must be a table in {config_path}")
    providers: dict[str, ProviderConfig] = {}
    for provider_id, value in raw.items():
        where = f"[providers.{provider_id}]"
        if provider_id == DEFAULT_PROVIDER_ID:
            raise ValueError(
                f"{where}: the id '{DEFAULT_PROVIDER_ID}' is reserved for the [runtime] endpoint"
            )
        if not _PROVIDER_ID_RE.match(provider_id):
            raise ValueError(f"{where}: provider ids may only use letters, digits, '_', '-', '.'")
        if not isinstance(value, dict):
            raise ValueError(f"{where} must be a table")
        kind = _parse_kind(value.get("kind", "openai_compat"), where)
        base_url = str(value.get("base_url") or _DEFAULT_BASE_URLS.get(kind, "")).strip()
        if not base_url:
            raise ValueError(f"{where}: base_url is required")
        locality = str(value.get("locality") or _guess_locality(base_url)).lower()
        if locality not in {"local", "cloud"}:
            raise ValueError(f"{where}: locality must be 'local' or 'cloud'")
        auth_scheme = str(
            value.get("auth_scheme") or ("x-api-key" if kind == "anthropic" else "bearer")
        ).lower()
        if auth_scheme not in _AUTH_SCHEMES:
            raise ValueError(f"{where}: auth_scheme must be one of {', '.join(_AUTH_SCHEMES)}")
        service, account = _parse_keychain(value.get("api_key_keychain"), where)
        headers = value.get("headers", {})
        quirks = value.get("quirks", {})
        if not isinstance(headers, dict) or not isinstance(quirks, dict):
            raise ValueError(f"{where}: headers and quirks must be tables")
        keep_alive = value.get("keep_alive")
        providers[provider_id] = ProviderConfig(
            id=provider_id,
            kind=kind,
            base_url=base_url,
            locality=locality,
            api_key_env=value.get("api_key_env") or None,
            api_key_keychain=service,
            api_key_account=account or value.get("api_key_account") or None,
            api_key=value.get("api_key") or None,
            auth_scheme=auth_scheme,
            headers={str(k): str(v) for k, v in headers.items()},
            quirks=dict(quirks),
            embedding_model=value.get("embedding_model") or None,
            keep_alive=keep_alive if isinstance(keep_alive, (str, int)) else None,
            timeout=float(value.get("timeout", 1800)),
            stall_timeout=float(value.get("stall_timeout", DEFAULT_STALL_TIMEOUT)),
        )
    return providers


def _parse_keychain(raw: Any, where: str) -> tuple[str | None, str | None]:
    """``"service"`` or ``{ service = "...", account = "..." }``."""
    if raw is None or raw == "":
        return None, None
    if isinstance(raw, str):
        return raw, None
    if isinstance(raw, dict) and raw.get("service"):
        account = raw.get("account")
        return str(raw["service"]), str(account) if account else None
    raise ValueError(f"{where}: api_key_keychain must be a service name or {{service, account}}")


def _known_provider(provider_id: str, known: set[str], where: str) -> str:
    if provider_id not in known:
        raise ValueError(
            f"{where}: unknown provider '{provider_id}'. Configured: {', '.join(sorted(known))}"
        )
    return provider_id


def _guess_locality(base_url: str) -> str:
    host = (urlparse(base_url).hostname or "").lower()
    if not host or host == "localhost" or host.endswith(".local"):
        return "local"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return "cloud"
    return "local" if (address.is_loopback or address.is_private) else "cloud"


def split_provider_prefix(
    name: str, provider_ids: Container[str], *, implicit_default: bool = False
) -> tuple[str | None, str]:
    """Split ``"<provider>/<model>"`` on the first slash when the prefix is a
    configured provider id; otherwise return ``(None, name)`` unchanged
    (Hugging Face style ``org/model`` names stay intact)."""
    if "/" not in name:
        return None, name
    prefix, rest = name.split("/", 1)
    if rest and (prefix in provider_ids or (implicit_default and prefix == DEFAULT_PROVIDER_ID)):
        return prefix, rest
    return None, name
