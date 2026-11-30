"""Local model manager: what is installed in Ollama, will it fit, pull, delete.

Backs the GUI's Models dialog (``GET /models/local``, ``POST /models/pull``,
``POST /models/delete``, ``POST /models/unload``). Everything talks to
Ollama's native API directly:

* ``/api/tags`` — installed models (size, family, parameter size, quant);
* ``/api/show`` — architecture (layers, KV heads, head size) for the KV
  cache estimate, cached per digest;
* ``/api/ps`` — which models are loaded right now;
* ``/api/pull`` (streamed), ``/api/delete``, ``/api/generate`` with
  ``keep_alive: 0`` (unload).

Memory estimate = weights (the size on disk) + KV cache at the configured
context (``num_ctx`` from ``registry/model_params``) + 1 GB overhead. It is
compared against the GPU wired-memory limit (``sysctl iogpu.wired_limit_mb``,
or 75% of RAM when that is 0 — the macOS default) to label each model
"fits", "tight" or "won't fit".

A pull is refused up front when the free disk space minus the download size
(read from the registry manifest, minus blobs already on disk) would drop
below 10 GB, and aborted mid-way when the disk fills up from elsewhere.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from codeagents.core.config import AppConfig, ProviderConfig, load_app_config
from codeagents.core.runtime.model_usage import RequestModel, model_unload

GIB = 1024**3
# Never let a download leave less than this on the disk holding the models.
MIN_FREE_AFTER_PULL = 10 * GIB
# The GUI warns when the models disk has less than this free.
LOW_DISK_WARNING = 30 * GIB
# Runtime overhead on top of weights + KV cache (compute graph, buffers).
RUNTIME_OVERHEAD = 1 * GIB
# Above this share of the limit a model "fits" only tightly.
TIGHT_SHARE = 0.85
# Fallback KV size per token per sqrt(billion params) when the architecture
# is unknown: llama3-8B ≈ 128 KiB/token, qwen2.5-32B ≈ 256 KiB/token.
_KV_PER_TOKEN_PER_SQRT_B = 42 * 1024
_DEFAULT_NUM_CTX = 8192
# Sliding-window models whose GGUF has no per-layer pattern: every N-th
# layer attends to the whole context, the others only to the window.
_SWA_EVERY = {"gpt-oss": 2, "gemma2": 2, "gemma3": 6}
# Families where most layers are recurrent (no KV cache) — MLX builds of
# them report no attention metadata, so the fallback divides by 4.
_HYBRID_FAMILIES = (
    "qwen3_5", "qwen3next", "qwen3_next", "nemotron_h", "granitehybrid", "lfm2", "jamba",
    "falcon_h1", "mamba", "rwkv",
)

# Model names Ollama accepts: ``name[:tag]``, ``user/name:tag``,
# ``hf.co/org/repo:quant``. No whitespace, no ``..``.
_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/:]{0,199}$")
# Registries whose manifests we read for the pre-download size check.
_MANIFEST_HOSTS = frozenset({"registry.ollama.ai", "ollama.com", "hf.co", "huggingface.co"})
_MANIFEST_ACCEPT = (
    "application/vnd.docker.distribution.manifest.v2+json, "
    "application/vnd.oci.image.manifest.v1+json"
)


class ModelManagerError(RuntimeError):
    """Ollama is unreachable or answered with an error."""


class DiskSpaceError(ModelManagerError):
    """A pull would leave less than :data:`MIN_FREE_AFTER_PULL` on disk."""

    def __init__(self, message: str, *, need_bytes: int, free_bytes: int) -> None:
        super().__init__(message)
        self.need_bytes = need_bytes
        self.free_bytes = free_bytes


def validate_model_name(name: Any) -> str:
    if not isinstance(name, str) or not _MODEL_NAME_RE.match(name.strip()) or ".." in name:
        raise ValueError("model must be an Ollama model name like 'qwen2.5-coder:1.5b-base'")
    return name.strip()


def ollama_root(config: AppConfig | None = None) -> str:
    """Base URL of the native Ollama API (no ``/v1``).

    A provider of ``kind = "ollama"`` wins; otherwise the ``[runtime]``
    endpoint (Ollama's OpenAI-compatible ``/v1`` on port 11434 by default).
    """
    cfg = config or load_app_config()
    base = ""
    for provider in cfg.providers.values():
        if provider.kind == "ollama" and provider.base_url:
            base = provider.base_url
            break
    if not base:
        base = cfg.runtime.base_url
    root = base.rstrip("/")
    for suffix in ("/v1", "/api"):
        if root.endswith(suffix):
            root = root[: -len(suffix)]
    return root


def ollama_models_dir() -> Path:
    """Where Ollama keeps blobs: ``$OLLAMA_MODELS`` or ``~/.ollama/models``."""
    raw = os.environ.get("OLLAMA_MODELS", "").strip()
    return Path(raw).expanduser() if raw else Path.home() / ".ollama" / "models"


# ── pure helpers ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class KvShape:
    """What the KV cache size depends on, in K+V elements cached per token:
    layers attending to the whole context, and sliding-window layers that
    keep only the last ``window`` tokens."""

    full_elems: int
    window_elems: int = 0
    window: int = 0
    layers: int = 0
    source: str = "model_info"  # "model_info" | "estimate"

    def bytes_for(self, num_ctx: int, bytes_per_elem: float) -> int:
        window_tokens = min(num_ctx, self.window) if self.window > 0 else num_ctx
        return int((self.full_elems * num_ctx + self.window_elems * window_tokens) * bytes_per_elem)


def kv_shape_from_model_info(info: dict[str, Any]) -> KvShape | None:
    """Read the attention layout from ``/api/show``'s ``model_info``.

    Per layer: ``head_count_kv`` (an array for hybrid models, 0 for
    recurrent layers), key/value lengths (``*_swa`` variants for
    sliding-window layers), and which layers use the sliding window
    (``sliding_window_pattern``: per-layer booleans or "every N-th is
    global"; known defaults per architecture otherwise).
    """
    if not isinstance(info, dict):
        return None
    arch = info.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        return None

    def num(key: str) -> int | None:
        value = info.get(f"{arch}.{key}")
        return int(value) if isinstance(value, (int, float)) and value > 0 else None

    layers = num("block_count")
    if not layers:
        return None
    raw_kv = info.get(f"{arch}.attention.head_count_kv")
    if isinstance(raw_kv, list):
        kv_heads = [int(v) if isinstance(v, (int, float)) and v > 0 else 0 for v in raw_kv][:layers]
        kv_heads += [0] * (layers - len(kv_heads))
    elif isinstance(raw_kv, (int, float)) and raw_kv > 0:
        kv_heads = [int(raw_kv)] * layers
    else:
        kv_heads = [num("attention.head_count") or 0] * layers
    if sum(kv_heads) <= 0:
        return None
    key_len = num("attention.key_length")
    if not key_len:
        embedding, heads = num("embedding_length"), num("attention.head_count")
        if not embedding or not heads:
            return None
        key_len = embedding // heads
    value_len = num("attention.value_length") or key_len
    key_swa = num("attention.key_length_swa") or key_len
    value_swa = num("attention.value_length_swa") or value_len
    window = num("attention.sliding_window") or 0
    pattern = info.get(f"{arch}.attention.sliding_window_pattern")
    every = pattern if isinstance(pattern, int) and pattern > 1 else _SWA_EVERY.get(arch, 0)

    def sliding(layer: int) -> bool:
        if not window:
            return False
        if isinstance(pattern, list):
            return layer < len(pattern) and bool(pattern[layer])
        # Unknown layout: count every layer as full (never under-estimate).
        return bool(every) and (layer + 1) % every != 0

    full = swa = 0
    for layer, heads in enumerate(kv_heads):
        if sliding(layer):
            swa += heads * (key_swa + value_swa)
        else:
            full += heads * (key_len + value_len)
    return KvShape(
        full_elems=full, window_elems=swa, window=window, layers=layers, source="model_info"
    )


def parameter_billions(parameter_size: Any, size_bytes: int = 0, quant: str = "") -> float:
    """``"31.3B"`` → 31.3, ``"770M"`` → 0.77; else guessed from the file size."""
    if isinstance(parameter_size, str):
        match = re.match(r"^\s*([\d.]+)\s*([KMBT])", parameter_size.upper())
        if match:
            value = float(match.group(1))
            scale = {"K": 1e-6, "M": 1e-3, "B": 1.0, "T": 1e3}[match.group(2)]
            return value * scale
    if size_bytes > 0:
        bits = 16.0
        q = quant.upper()
        for marker, b in (("Q2", 2.6), ("Q3", 3.5), ("Q4", 4.5), ("FP4", 4.5), ("Q5", 5.5),
                          ("Q6", 6.6), ("Q8", 8.5), ("F16", 16.0), ("BF16", 16.0)):
            if marker in q:
                bits = b
                break
        return size_bytes * 8 / bits / 1e9
    return 0.0


def estimated_kv_shape(
    billions: float, info: dict[str, Any] | None = None, family: str = ""
) -> KvShape:
    """Rough KV size for models without attention metadata (MLX builds).

    With ``block_count`` and ``embedding_length``: K+V of a 4:1 grouped-query
    model (exact for llama3-8B, ~25% high for qwen2.5-32B); hybrid families
    keep KV in ~1/4 of their layers, Gemma in ~1/6 (sliding window). Without
    them: scaled from the parameter count.
    """
    arch = (info or {}).get("general.architecture")
    layers = embedding = 0
    if isinstance(arch, str) and arch:
        raw_layers = (info or {}).get(f"{arch}.block_count")
        raw_embedding = (info or {}).get(f"{arch}.embedding_length")
        layers = int(raw_layers) if isinstance(raw_layers, (int, float)) else 0
        embedding = int(raw_embedding) if isinstance(raw_embedding, (int, float)) else 0
    if layers > 0 and embedding > 0:
        elems = layers * embedding // 2
    else:
        elems = int(_KV_PER_TOKEN_PER_SQRT_B * math.sqrt(max(billions, 0.1)) / 2)
    kind = f"{family} {arch or ''}".lower()
    if any(name in kind for name in _HYBRID_FAMILIES):
        elems //= 4
    elif "gemma" in kind:
        elems //= 6
    return KvShape(full_elems=max(1, elems), layers=layers, source="estimate")


def kv_bytes_per_elem() -> float:
    """KV cache element size from ``OLLAMA_KV_CACHE_TYPE`` (default f16)."""
    kind = os.environ.get("OLLAMA_KV_CACHE_TYPE", "").strip().lower()
    return {"q8_0": 1.0, "q4_0": 0.5}.get(kind, 2.0)


def fit_label(total_bytes: int, limit_bytes: int) -> str:
    if limit_bytes <= 0:
        return "unknown"
    if total_bytes <= limit_bytes * TIGHT_SHARE:
        return "fits"
    if total_bytes <= limit_bytes:
        return "tight"
    return "wont_fit"


def configured_num_ctx(model_name: str) -> tuple[int, str]:
    """``num_ctx`` the app sends for ``model_name`` (never creates the file)."""
    try:
        import tomllib

        from codeagents.core.budget.params import _default_num_ctx_for, params_path

        path = params_path(model_name)
        if path.exists():
            with path.open("rb") as fh:
                raw = tomllib.load(fh)
            gen = raw.get("generation", raw)
            value = gen.get("num_ctx") if isinstance(gen, dict) else None
            if isinstance(value, int) and value > 0:
                return value, "model_params"
        return _default_num_ctx_for(model_name, fallback=_DEFAULT_NUM_CTX), "default"
    except Exception:
        return _DEFAULT_NUM_CTX, "default"


def manifest_url(name: str) -> str | None:
    """Registry manifest URL for ``name`` (``None`` for unknown registries)."""
    ref = name.strip()
    if "@" in ref:
        return None
    last = ref.rsplit("/", 1)[-1]
    tag = "latest"
    if ":" in last:
        repo_last, tag = last.rsplit(":", 1)
        ref = ref[: len(ref) - len(last)] + repo_last
    parts = [p for p in ref.split("/") if p]
    if not parts:
        return None
    # Only a leading segment followed by more is a registry host
    # (``qwen2.5-coder`` alone is a library model).
    if len(parts) > 1 and ("." in parts[0] or ":" in parts[0]):
        host, repo = parts[0].lower(), parts[1:]
    else:
        host, repo = "registry.ollama.ai", parts if len(parts) > 1 else ["library", parts[0]]
    if host not in _MANIFEST_HOSTS or not repo:
        return None
    return f"https://{host}/v2/{'/'.join(repo)}/manifests/{tag}"


def memory_limit(run: Callable[..., Any] = subprocess.run) -> dict[str, Any]:
    """GPU-usable memory: ``iogpu.wired_limit_mb`` when set, else 75% of RAM."""
    ram = _physical_ram(run)
    if platform.system() == "Darwin":
        wired = _sysctl_int("iogpu.wired_limit_mb", run)
        if wired and wired > 0:
            return {"bytes": wired * 1024 * 1024, "source": "iogpu.wired_limit_mb", "ram_bytes": ram}
    return {"bytes": int(ram * 0.75), "source": "75% of RAM", "ram_bytes": ram}


def _sysctl_int(key: str, run: Callable[..., Any]) -> int | None:
    try:
        done = run(["sysctl", "-n", key], capture_output=True, text=True, timeout=3, check=False)
        return int(str(done.stdout).strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _physical_ram(run: Callable[..., Any]) -> int:
    if platform.system() == "Darwin":
        value = _sysctl_int("hw.memsize", run)
        if value:
            return value
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):
        return 0


def disk_status(path: Path) -> dict[str, Any]:
    """Free space on the disk holding ``path`` (or its nearest existing parent)."""
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return {
        "path": str(path),
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
        "low": usage.free < LOW_DISK_WARNING,
        "warn_below_bytes": LOW_DISK_WARNING,
        "min_free_after_pull_bytes": MIN_FREE_AFTER_PULL,
    }


def _gb(n: float) -> str:
    return f"{n / GIB:.1f} GB"


# ── the manager ──────────────────────────────────────────────────────────


class OllamaModelManager:
    """Talks to one Ollama server. Thread-safe; cheap to construct."""

    _show_cache: dict[str, dict[str, Any]] = {}
    _show_lock = threading.Lock()

    def __init__(
        self,
        root: str | None = None,
        *,
        models_dir: Path | None = None,
        opener: urllib.request.OpenerDirector | None = None,
        registry_opener: urllib.request.OpenerDirector | None = None,
        limit_probe: Callable[[], dict[str, Any]] | None = None,
        disk_probe: Callable[[Path], dict[str, Any]] | None = None,
    ) -> None:
        self.root = (root or ollama_root()).rstrip("/")
        self.models_dir = models_dir or ollama_models_dir()
        # Ollama is local: never route it through HTTP(S)_PROXY. Registry
        # lookups are internet requests and honour the proxy.
        self.opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.registry_opener = registry_opener or urllib.request.build_opener()
        self._limit_probe = limit_probe or memory_limit
        self._disk_probe = disk_probe or disk_status

    # ── HTTP plumbing ───────────────────────────────────────────────────

    def _call(
        self, method: str, path: str, body: dict[str, Any] | None = None, *, timeout: float = 15
    ) -> Any:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(
            f"{self.root}{path}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"} if data is not None else {},
        )
        try:
            with self.opener.open(request, timeout=timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            raise ModelManagerError(_http_error_text(exc)) from exc
        except (urllib.error.URLError, OSError) as exc:
            raise ModelManagerError(f"Ollama is not reachable at {self.root} ({exc})") from exc
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except ValueError:
            return {}

    # ── reads ───────────────────────────────────────────────────────────

    def installed(self) -> list[dict[str, Any]]:
        raw = self._call("GET", "/api/tags", timeout=10)
        models = raw.get("models") if isinstance(raw, dict) else None
        return [m for m in models or [] if isinstance(m, dict) and (m.get("name") or m.get("model"))]

    def loaded(self) -> list[dict[str, Any]]:
        try:
            raw = self._call("GET", "/api/ps", timeout=3)
        except ModelManagerError:
            return []
        rows = []
        for item in raw.get("models", []) if isinstance(raw, dict) else []:
            if not isinstance(item, dict):
                continue
            rows.append(
                {
                    "name": str(item.get("name") or item.get("model") or ""),
                    "size_bytes": int(item.get("size") or 0),
                    "vram_bytes": int(item.get("size_vram") or 0),
                    "context_length": item.get("context_length"),
                    "expires_at": item.get("expires_at"),
                }
            )
        return rows

    def model_info(self, name: str, digest: str = "") -> dict[str, Any]:
        """``/api/show`` ``model_info`` (cached per digest; ``{}`` on failure)."""
        key = digest or name
        with self._show_lock:
            cached = self._show_cache.get(key)
        if cached is not None:
            return cached
        try:
            raw = self._call("POST", "/api/show", {"model": name}, timeout=10)
        except ModelManagerError:
            return {}
        info = raw.get("model_info") if isinstance(raw, dict) else None
        info = info if isinstance(info, dict) else {}
        if digest:
            with self._show_lock:
                self._show_cache[key] = info
        return info

    def inventory(self, *, num_ctx: int | None = None) -> dict[str, Any]:
        """Everything the Models dialog shows, in one payload."""
        limit = self._limit_probe()
        disk = self._disk_probe(self.models_dir)
        payload: dict[str, Any] = {
            "ollama": {"url": self.root, "ok": True},
            "memory_limit": limit,
            "disk": disk,
            "models": [],
            "loaded": [],
            "kv_bytes_per_elem": kv_bytes_per_elem(),
            "overhead_bytes": RUNTIME_OVERHEAD,
        }
        try:
            tags = self.installed()
        except ModelManagerError as exc:
            payload["ollama"] = {"url": self.root, "ok": False, "error": str(exc)}
            return payload
        loaded = self.loaded()
        payload["loaded"] = loaded
        loaded_by_name = {row["name"]: row for row in loaded}
        rows = [
            self._model_row(tag, limit_bytes=int(limit.get("bytes") or 0), num_ctx=num_ctx)
            for tag in tags
        ]
        for row in rows:
            row["loaded"] = loaded_by_name.get(row["name"])
        rows.sort(key=lambda r: r["name"])
        payload["models"] = rows
        return payload

    def _model_row(self, tag: dict[str, Any], *, limit_bytes: int, num_ctx: int | None) -> dict[str, Any]:
        name = str(tag.get("name") or tag.get("model"))
        details = tag.get("details") if isinstance(tag.get("details"), dict) else {}
        size = int(tag.get("size") or 0)
        quant = str(details.get("quantization_level") or "")
        info = self.model_info(name, str(tag.get("digest") or ""))
        shape = kv_shape_from_model_info(info) or estimated_kv_shape(
            parameter_billions(details.get("parameter_size"), size, quant),
            info,
            str(details.get("family") or ""),
        )
        if num_ctx and num_ctx > 0:
            ctx, ctx_source = int(num_ctx), "override"
        else:
            ctx, ctx_source = configured_num_ctx(name)
        arch = info.get("general.architecture") if isinstance(info, dict) else None
        max_ctx = info.get(f"{arch}.context_length") if isinstance(arch, str) else None
        # Ollama never allocates more context than the model was trained on.
        if isinstance(max_ctx, int) and max_ctx > 0:
            ctx = min(ctx, max_ctx)
        kv = shape.bytes_for(ctx, kv_bytes_per_elem())
        total = size + kv + RUNTIME_OVERHEAD
        return {
            "name": name,
            "size_bytes": size,
            "digest": tag.get("digest"),
            "modified_at": tag.get("modified_at"),
            "family": details.get("family") or "",
            "families": details.get("families") or [],
            "parameter_size": details.get("parameter_size") or "",
            "quantization": quant,
            "format": details.get("format") or "",
            "num_ctx": ctx,
            "ctx_source": ctx_source,
            "max_context": max_ctx if isinstance(max_ctx, int) else None,
            "memory": {
                "weights_bytes": size,
                "kv_cache_bytes": kv,
                "overhead_bytes": RUNTIME_OVERHEAD,
                "total_bytes": total,
                "kv_source": shape.source,
            },
            "fit": fit_label(total, limit_bytes),
        }

    # ── pull ────────────────────────────────────────────────────────────

    def download_size(self, name: str) -> int | None:
        """Bytes still to fetch for ``name`` (registry manifest minus blobs
        already on disk); ``None`` when the registry can't tell."""
        url = manifest_url(name)
        if url is None:
            return None
        request = urllib.request.Request(url, headers={"Accept": _MANIFEST_ACCEPT})
        try:
            with self.registry_opener.open(request, timeout=10) as resp:
                manifest = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None
        if not isinstance(manifest, dict):
            return None
        blobs = [manifest.get("config"), *(manifest.get("layers") or [])]
        need = 0
        for blob in blobs:
            if not isinstance(blob, dict):
                continue
            size = blob.get("size")
            digest = str(blob.get("digest") or "")
            if not isinstance(size, int) or size <= 0:
                continue
            if digest and (self.models_dir / "blobs" / digest.replace(":", "-")).exists():
                continue
            need += size
        return need

    def check_space(self, need: int, free: int) -> None:
        if free - need < MIN_FREE_AFTER_PULL:
            raise DiskSpaceError(
                f"Not enough disk space: the download needs {_gb(need)} and only "
                f"{_gb(free)} is free; at least {_gb(MIN_FREE_AFTER_PULL)} must stay free. "
                "Delete a model you don't use first.",
                need_bytes=need,
                free_bytes=free,
            )

    def pull(
        self,
        name: str,
        *,
        should_stop: Callable[[], bool] | None = None,
        check_interval: float = 3.0,
    ) -> Iterator[dict[str, Any]]:
        """Stream ``/api/pull`` as ``start`` / ``progress`` / ``done`` | ``error``
        rows. Raises :class:`DiskSpaceError` before anything is downloaded when
        the known size doesn't fit; aborts (closing the stream makes Ollama
        cancel) when the disk runs low mid-way."""
        name = validate_model_name(name)
        free = int(self._disk_probe(self.models_dir)["free_bytes"])
        need = self.download_size(name)
        if need is not None:
            self.check_space(need, free)
        yield {"type": "start", "model": name, "download_bytes": need, "free_bytes": free}

        request = urllib.request.Request(
            f"{self.root}/api/pull",
            data=json.dumps({"model": name, "stream": True}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            # Long timeout: Ollama goes quiet while it verifies big blobs.
            resp = self.opener.open(request, timeout=900)
        except urllib.error.HTTPError as exc:
            yield {"type": "error", "message": _http_error_text(exc)}
            return
        except (urllib.error.URLError, OSError) as exc:
            yield {"type": "error", "message": f"Ollama is not reachable at {self.root} ({exc})"}
            return
        layers: dict[str, tuple[int, int]] = {}
        last_check = 0.0
        try:
            for raw_line in resp:
                if should_stop is not None and should_stop():
                    yield {"type": "error", "message": "cancelled"}
                    return
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                if row.get("error"):
                    yield {"type": "error", "message": str(row["error"])}
                    return
                status = str(row.get("status") or "")
                digest = str(row.get("digest") or "")
                total = int(row.get("total") or 0)
                completed = int(row.get("completed") or 0)
                new_layer = bool(digest and total and digest not in layers)
                if digest and total:
                    layers[digest] = (total, min(completed, total))
                remaining = sum(t - c for t, c in layers.values())
                now = time.monotonic()
                if remaining and (new_layer or now - last_check >= check_interval):
                    last_check = now
                    free_now = int(self._disk_probe(self.models_dir)["free_bytes"])
                    if free_now - remaining < MIN_FREE_AFTER_PULL:
                        yield {
                            "type": "error",
                            "code": "disk_space",
                            "message": (
                                f"Stopped: {_gb(remaining)} still to download but only "
                                f"{_gb(free_now)} free; at least {_gb(MIN_FREE_AFTER_PULL)} "
                                "must stay free."
                            ),
                        }
                        return
                overall_total = sum(t for t, _ in layers.values())
                overall_done = sum(c for _, c in layers.values())
                yield {
                    "type": "progress",
                    "status": status,
                    "digest": digest or None,
                    "total": total or None,
                    "completed": completed if total else None,
                    "overall_total": overall_total or None,
                    "overall_completed": overall_done if overall_total else None,
                }
                if status == "success":
                    yield {"type": "done", "model": name}
                    return
            yield {"type": "error", "message": "Ollama closed the download stream early"}
        finally:
            resp.close()

    # ── delete / unload ─────────────────────────────────────────────────

    def delete(self, name: str) -> dict[str, Any]:
        name = validate_model_name(name)
        target = self._target(name)
        with model_unload(target):
            for tag in self.installed():
                if (tag.get("name") or tag.get("model")) == name:
                    size = int(tag.get("size") or 0)
                    break
            else:
                raise ModelManagerError(f"model '{name}' is not installed")
            if any(self._target(row["name"]).identity == target.identity for row in self.loaded()):
                try:
                    self._expire(name)
                except ModelManagerError:
                    pass
            self._call("DELETE", "/api/delete", {"model": name, "name": name}, timeout=30)
            return {"deleted": name, "freed_bytes": size}

    def unload(self, name: str) -> dict[str, Any]:
        name = validate_model_name(name)
        with model_unload(self._target(name)):
            self._expire(name)
        return {"unloaded": name}

    def _target(self, name: str) -> RequestModel:
        return RequestModel(ProviderConfig(id="ollama", kind="ollama", base_url=self.root), "ollama", name)

    def _expire(self, name: str) -> None:
        self._call("POST", "/api/generate", {"model": name, "keep_alive": 0}, timeout=30)


def _http_error_text(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace")
        parsed = json.loads(body)
        if isinstance(parsed, dict) and parsed.get("error"):
            return f"Ollama: {parsed['error']}"
    except Exception:
        pass
    return f"Ollama returned HTTP {exc.code}"


__all__ = [
    "DiskSpaceError",
    "KvShape",
    "LOW_DISK_WARNING",
    "MIN_FREE_AFTER_PULL",
    "ModelManagerError",
    "OllamaModelManager",
    "configured_num_ctx",
    "disk_status",
    "fit_label",
    "kv_shape_from_model_info",
    "manifest_url",
    "memory_limit",
    "ollama_root",
    "validate_model_name",
]
