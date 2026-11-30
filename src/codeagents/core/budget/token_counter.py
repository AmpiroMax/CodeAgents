"""Token budget estimation with EMA-calibration against ollama's prompt_eval_count.

Phase 2.A.1.

Pre-hoc token estimation is required for two upstream tasks:
  1. per-mode tool filtering (drop optional tools when the spec set is large);
  2. summarisation cap (compress old messages once estimated > 0.85 * ctx_window).

Strategy
--------
- Base estimate uses ``tiktoken``'s ``cl100k_base`` encoder. It is reasonably
  accurate (±10%) across modern open-source tokenizers (Llama-3, Qwen, Mistral,
  DeepSeek). When tiktoken is missing we fall back to a chars/3.5 heuristic.
- Each ollama turn returns ``prompt_eval_count`` (the *real* prompt size in
  the model's tokenizer). After every turn we update an EMA factor per model
  so the heuristic self-corrects over time.
- The factors are persisted to ``.codeagents/token_calibration.json`` so they
  survive restarts. The file is shared across workspaces (calibration is a
  property of the *model*, not the project).
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import Any

from codeagents.core.audio import AUDIO_TOKENS_PER_SECOND, audio_ref_tokens
from codeagents.core.conversation.tool_images import TOOL_IMAGE
from codeagents.platform.fileio import replace_text

# tiktoken is a hard dep in pyproject; guard against import errors so unit
# tests that skip it (e.g. minimal CI) still pass.
try:
    import tiktoken as _tiktoken
except Exception:  # pragma: no cover - environment-specific
    _tiktoken = None  # type: ignore[assignment]


# ── Configuration constants ───────────────────────────────────────────

# Per-model *native* context windows (in tokens). Source: model cards /
# ollama docs. Used only when no per-model TOML is present, and then capped
# at ``params.DEFAULT_LOCAL_NUM_CTX`` — the window a local runtime is asked
# to allocate, not what the architecture could do.
# Keys are matched case-insensitively, exactly first then by prefix
# (e.g. "qwen3:30b-instruct" → "qwen3:30b" → "qwen3"). All values are
# pulled from official model cards / Ollama library Parameters tab.
DEFAULT_CONTEXT_WINDOWS: dict[str, int] = {
    # ── Qwen ────────────────────────────────────────────────────────
    "qwen3-coder": 262144,   # Qwen3-Coder, native 256k (extendable to 1M).
    "qwen3:30b": 262144,
    "qwen3:14b": 131072,
    "qwen3:8b": 131072,
    "qwen3": 131072,         # Qwen3 chat models default to 128k.
    "qwen2.5-coder": 32768,
    "qwen2.5": 131072,       # Qwen2.5 instruct supports 128k via YaRN.
    "qwen2": 32768,
    # ── DeepSeek ────────────────────────────────────────────────────
    "deepseek-coder-v2": 163840,
    "deepseek-coder": 16384,
    "deepseek-v3": 131072,
    "deepseek-v2": 131072,
    "deepseek-r1": 131072,
    # ── Llama ───────────────────────────────────────────────────────
    "llama3.3": 131072,
    "llama3.2": 131072,
    "llama3.1": 131072,
    "llama3": 8192,
    "llama2": 4096,
    # ── Mistral / Mixtral ───────────────────────────────────────────
    "mistral-nemo": 131072,
    "mistral-small": 131072,
    "mistral-large": 131072,
    "mixtral": 32768,
    "mistral": 32768,
    # ── Phi ─────────────────────────────────────────────────────────
    "phi4": 16384,
    "phi3.5": 131072,
    "phi3": 131072,
    "phi": 4096,
    # ── Gemma (Google) ──────────────────────────────────────────────
    # Gemma 3 / 4 (1B–27B): 128k native context per model card.
    # ``embeddinggemma`` is the embedding-only build with a 2k window.
    "gemma4": 131072,
    "gemma3": 131072,
    "gemma2": 8192,
    "gemma": 8192,
    "embeddinggemma": 2048,
    # ── GPT-OSS (OpenAI) ────────────────────────────────────────────
    "gpt-oss:120b": 131072,
    "gpt-oss:20b": 131072,
    "gpt-oss": 131072,
    # ── NVIDIA Nemotron ─────────────────────────────────────────────
    "nemotron-mini": 4096,
    "nemotron-h": 131072,
    "nemotron3": 131072,
    "nemotron": 131072,
    # ── IBM Granite ─────────────────────────────────────────────────
    "granite4": 131072,
    "granite3.3": 131072,
    "granite3.2": 131072,
    "granite-code": 131072,
    "granite": 8192,
    # ── Cohere Command-R / Aya ──────────────────────────────────────
    "command-r-plus": 131072,
    "command-r": 131072,
    "aya": 32768,
    # ── Yi (01.AI) ──────────────────────────────────────────────────
    "yi-coder": 131072,
    "yi": 32768,
    # ── Other code-tuned models ─────────────────────────────────────
    "codestral": 32768,
    "codellama": 16384,
    "starcoder2": 16384,
    "starcoder": 8192,
    # Unknown model: the agent's own prompt + tools need ~7k tokens.
    "default": 32768,
}

EMA_ALPHA = 0.3  # weight of the new sample in EMA (0.7 history + 0.3 new).
MIN_CALIBRATION_SAMPLES = 3  # below this the factor stays at 1.0.

# Default chars-per-token when tiktoken is unavailable. Roughly matches
# ``cl100k_base`` for English; Russian/CJK lean closer to 2.5 — the EMA
# calibration narrows the gap automatically after the first turn.
FALLBACK_CHARS_PER_TOKEN = 3.5

# Per-message overhead introduced by chat-format markers (role, separator
# tokens). Mirrors OpenAI's "every message costs ~4 tokens of envelope".
PER_MESSAGE_OVERHEAD = 4

# Per-tool overhead for the JSON schema framing (``{"type":"function","function":{...}}``).
PER_TOOL_OVERHEAD = 8


# ── Calibration store ─────────────────────────────────────────────────


@dataclass
class _ModelCalibration:
    """Per-model calibration state."""

    factor: float = 1.0
    samples: int = 0
    last_real: int = 0  # last reported prompt_eval_count
    last_estimate: int = 0  # what we estimated for that turn

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor": round(self.factor, 4),
            "samples": self.samples,
            "last_real": self.last_real,
            "last_estimate": self.last_estimate,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "_ModelCalibration":
        return cls(
            factor=float(data.get("factor", 1.0)),
            samples=int(data.get("samples", 0)),
            last_real=int(data.get("last_real", 0)),
            last_estimate=int(data.get("last_estimate", 0)),
        )


@dataclass
class TokenBudget:
    """Token budget estimator with self-calibration.

    Use one instance per workspace (or per process if calibration should be
    shared). ``estimate(messages, tools)`` is cheap; ``record(...)`` should
    be called once per turn after the runtime reports ``prompt_eval_count``.
    """

    storage_path: Path | None = None
    _calibrations: dict[str, _ModelCalibration] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _encoder: Any | None = None
    _encoder_retry_at: float = field(default=0.0, init=False, repr=False, compare=False)
    _observed_ctx: dict[str, int] = field(default_factory=dict)
    # Only successful cl100k counts. Digests bound memory independently of tool output size.
    _counts: OrderedDict[bytes, int] = field(default_factory=OrderedDict, init=False, repr=False, compare=False)

    # ── Public API ────────────────────────────────────────────────────

    def observe_context_window(self, model: str, n_ctx: int | None) -> None:
        """Record the context window the runtime actually allocated."""
        if model and n_ctx and n_ctx > 0:
            self._observed_ctx[model] = int(n_ctx)

    @classmethod
    def for_workspace(cls, workspace_root: Path | str) -> "TokenBudget":
        budget = cls()
        budget.use_workspace(workspace_root)
        return budget

    def use_workspace(self, workspace_root: Path | str) -> None:
        """Switch calibration files while retaining the tokenizer, counts and live model window."""
        path = Path(workspace_root) / ".codeagents" / "token_calibration.json"
        with self._lock:
            if path != self.storage_path:
                self.storage_path = path
                self._calibrations = _read_calibrations(path)

    def context_window(self, model: str) -> int:
        """Return the context window for a model name.

        Resolution order:
          1. What the runtime reported or the provider hinted
             (:meth:`observe_context_window`: Ollama ``/api/ps``, a cloud
             profile's ``context_tokens``).
          2. :func:`codeagents.core.budget.params.context_window_for` —
             ``num_ctx`` of ``registry/model_params/<model>.toml`` (exactly
             what the native adapter sends), else the family default from
             ``DEFAULT_CONTEXT_WINDOWS`` capped at ``DEFAULT_LOCAL_NUM_CTX``,
             which is what that file would be created with.
        """
        from codeagents.core.budget.params import context_window_for

        if not model:
            return DEFAULT_CONTEXT_WINDOWS["default"]
        # What the runtime actually allocated wins over any config: Ollama's
        # OpenAI-compatible endpoint ignores ``num_ctx``, so the configured
        # value can be far from reality there.
        observed = self._observed_ctx.get(model)
        if observed:
            return observed
        return context_window_for(model)

    def estimate(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        extra_text: str = "",
    ) -> int:
        """Estimate prompt_tokens for the next call.

        ``messages`` and ``tools`` accept the same shape as OpenAI's chat
        completions API (``[{role,content}]`` and ``[{type,function:{...}}]``).
        """
        raw = self.estimate_raw(messages=messages, tools=tools, extra_text=extra_text)
        return self.calibrated(model, raw)

    def calibrated(self, model: str, raw: int) -> int:
        """Apply the observed tokenizer correction to an existing raw count."""
        return max(0, int(raw * self._factor(model)))

    def estimate_raw(
        self,
        *,
        messages: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        extra_text: str = "",
    ) -> int:
        """Uncalibrated tiktoken estimate — what ``record`` compares against."""
        tool_tokens, other_tokens = self.estimate_raw_parts(messages=messages, tools=tools, extra_text=extra_text)
        return tool_tokens + other_tokens

    def estimate_raw_parts(
        self, *, messages: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None, extra_text: str = "",
    ) -> tuple[int, int]:
        """Estimate tool schemas, calls and results separately from other prompt text."""
        tool_tokens = 0
        other_tokens = self._count_tokens(extra_text)
        for msg in messages or []:
            calls = msg.get("tool_calls")
            if isinstance(calls, list):
                tool_tokens += sum(self._count_tokens(json.dumps(call, ensure_ascii=False)) for call in calls)
            text, media_tokens = _message_parts(msg)
            tokens = PER_MESSAGE_OVERHEAD + self._count_tokens(text) + media_tokens
            if image := msg.get(TOOL_IMAGE):
                # Provider tokenizers vary by image resolution and tiling. Budget
                # by patch count rather than encoding the Base64 as text.
                columns = (image["width"] + 27) // 28
                rows = (image["height"] + 27) // 28
                tokens += max(256, columns * rows)
            if msg.get("role") in {"tool", "function"}:
                tool_tokens += tokens
            else:
                other_tokens += tokens
        for tool in tools or []:
            tool_tokens += PER_TOOL_OVERHEAD + self._count_tokens(json.dumps(tool, ensure_ascii=False))
        return tool_tokens, other_tokens

    def record(self, *, model: str, predicted: int, actual: int) -> None:
        """Update the EMA factor for ``model`` from one observed turn.

        ``predicted`` must be the *uncalibrated* ``estimate_raw(...)`` — passing
        the calibrated ``estimate(...)`` makes the EMA settle at the square
        root of the true ratio. ``actual`` is the
        ``prompt_eval_count`` reported by the runtime. We compute the
        correction factor ``actual/predicted`` and exponentially merge it
        into the stored factor.
        """
        if predicted <= 0 or actual <= 0:
            return
        with self._lock:
            cal = self._calibrations.setdefault(model, _ModelCalibration())
            sample_factor = actual / predicted
            # Bound the per-sample correction to avoid one outlier (e.g. a
            # truncated stream) wrecking the EMA.
            sample_factor = max(0.3, min(3.0, sample_factor))
            if cal.samples == 0:
                cal.factor = sample_factor
            else:
                cal.factor = (1 - EMA_ALPHA) * cal.factor + EMA_ALPHA * sample_factor
            cal.samples += 1
            cal.last_real = int(actual)
            cal.last_estimate = int(predicted)
            self._save()

    def calibration(self, model: str) -> dict[str, Any]:
        """Inspect the current calibration entry for ``model`` (debug/UX)."""
        cal = self._calibrations.get(model)
        if cal is None:
            return {"factor": 1.0, "samples": 0, "last_real": 0, "last_estimate": 0}
        return cal.to_dict()

    # ── Internals ─────────────────────────────────────────────────────

    def _factor(self, model: str) -> float:
        cal = self._calibrations.get(model)
        if cal is None or cal.samples < MIN_CALIBRATION_SAMPLES:
            return 1.0
        return cal.factor

    def _count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self._encoder is None and _tiktoken is not None and monotonic() >= self._encoder_retry_at:
            try:
                self._encoder = _tiktoken.get_encoding("cl100k_base")
            except Exception:
                # A missing offline vocabulary must not trigger a download for every message.
                self._encoder_retry_at = monotonic() + 30.0
        if self._encoder is not None:
            try:
                if len(text) < 64:
                    return len(self._encoder.encode_ordinary(text))
                key = hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).digest()
                with self._lock:
                    cached = self._counts.get(key)
                if cached is not None:
                    return cached
                count = len(self._encoder.encode_ordinary(text))
                with self._lock:
                    self._counts[key] = count
                    if len(self._counts) > 4096:
                        self._counts.popitem(last=False)
                return count
            except Exception:  # A missing encoder or unsupported input still has a size estimate.
                pass
        # Fallback: char-based heuristic.
        return max(1, int(len(text) / FALLBACK_CHARS_PER_TOKEN))

    # ── Persistence ───────────────────────────────────────────────────

    def _save(self) -> None:
        if self.storage_path is None:
            return
        try:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "models": {m: cal.to_dict() for m, cal in self._calibrations.items()},
            }
            replace_text(self.storage_path, json.dumps(payload, indent=2))
        except Exception:  # pragma: no cover - best-effort persistence
            pass


def _read_calibrations(path: Path) -> dict[str, _ModelCalibration]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        models = data.get("models") if isinstance(data, dict) else None
        if isinstance(models, dict):
            return {name: _ModelCalibration.from_dict(raw) for name, raw in models.items() if isinstance(raw, dict)}
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        pass
    return {}


def _message_parts(msg: dict[str, Any]) -> tuple[str, int]:
    """Text for the tokenizer and the separate cost of its inline media."""
    role = msg.get("role")
    parts = [role] if isinstance(role, str) else []
    media_tokens = 0
    content = msg.get("content")
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        for chunk in content:
            if isinstance(chunk, str):
                parts.append(chunk)
            elif isinstance(chunk, dict):
                kind = chunk.get("type")
                if kind == "image_url":
                    media_tokens += 1024
                elif kind == "input_audio":
                    cost = audio_ref_tokens(chunk)
                    data = (chunk.get("input_audio") or {}).get("data")
                    if not cost and isinstance(data, str):
                        # Materialized 16 kHz PCM16 WAV uses 32,000 bytes per second.
                        cost = int(len(data) * 3 / 4 / 32_000 * AUDIO_TOKENS_PER_SECOND)
                    media_tokens += cost
                else:
                    parts.append(json.dumps(chunk, ensure_ascii=False))
    for key in ("name", "tool_call_id"):
        if msg.get(key):
            parts.append(str(msg[key]))
    return "\n".join(parts), media_tokens
