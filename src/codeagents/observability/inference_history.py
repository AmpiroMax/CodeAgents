"""Inference samples, notices and persisted run history for the inspection panel."""

from __future__ import annotations

import math
import re
import time
from collections import deque
from typing import Any

from codeagents.observability.prompt_metrics import MAX_TOOL_NAME_LENGTH, MAX_TOOL_SCHEMA_NAMES


INFERENCE_HISTORY_KEY = "inference_history"
INFERENCE_USAGE_LIMIT = 512
INFERENCE_NOTICE_LIMIT = 32
INFERENCE_NOTICE_LENGTH = 512
_USAGE_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "context_window",
    "tokens_per_second",
    "prompt_tokens_per_second",
    "first_token_seconds",
    "first_text_seconds",
    "request_seconds",
    "context_fit_seconds",
    "model_prepare_seconds",
    "prompt_processed_tokens",
    "cached_prompt_tokens",
    "prefill_seconds",
    "model_load_seconds",
    "prompt_breakdown",
    "prompt_change",
)
_USAGE_MAP_KEYS = {"prompt_breakdown", "prompt_change"}
_METRIC_NAME = re.compile(r"[a-zA-Z_][a-zA-Z_0-9-]{0,63}")
_INFERENCE_NOTICE = re.compile(
    r"^(?:context(?:\s+\d|:| cap hit)|generation slowed|"
    r"model (?:is |still )?(?:thinking|loading|writing))",
    re.IGNORECASE,
)


def first_tool_timing(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("first_tool_seconds")
    if type(value) not in (int, float) or not 0 <= value < 2**53:
        return {}
    timing = {"first_tool_seconds": value}
    if row.get("first_tool_event_only") is True:
        timing["first_tool_event_only"] = True
    return timing


def estimated_usage(
    progress: dict[str, Any], prompt: int, timing: dict[str, Any]
) -> dict[str, Any]:
    output = progress.get("estimated_output_tokens", 0)
    return {
        "estimated": True,
        **timing,
        "prompt_tokens": prompt,
        "completion_tokens": output,
        "total_tokens": prompt + output,
        "context_window": progress.get("context_window"),
    }


def inference_usage(row: dict[str, Any]) -> dict[str, Any]:
    """Project a usage row onto bounded telemetry fields."""
    usage: dict[str, Any] = {"estimated": True} if row.get("estimated") is True else {}
    usage.update(first_tool_timing(row))
    if isinstance(names := row.get("tool_schema_names"), list):
        bounded = [n for n in names[:MAX_TOOL_SCHEMA_NAMES] if isinstance(n, str)
                   and 0 < len(n) <= MAX_TOOL_NAME_LENGTH and n.isprintable()]
        if bounded:
            usage["tool_schema_names"] = bounded
    for key in _USAGE_KEYS:
        value = row.get(key)
        if key in _USAGE_MAP_KEYS:
            if isinstance(value, dict):
                counts: dict[str, int] = {}
                for name, count in value.items():
                    if (
                        isinstance(name, str)
                        and _METRIC_NAME.fullmatch(name)
                        and type(count) is int
                        and abs(count) < 2**53
                    ):
                        counts[name] = count
                        if len(counts) == 32:
                            break
                usage[key] = counts
        elif (type(value) is int and abs(value) < 2**53) or (
            isinstance(value, float) and math.isfinite(value)
        ):
            usage[key] = value
    return usage


def inference_notice(row: dict[str, Any]) -> str | None:
    """Match the inference panel's categorized and legacy notices."""
    message = row.get("message")
    if isinstance(message, str) and message.strip() and (
        row.get("category") == "inference" or _INFERENCE_NOTICE.match(message)
    ):
        return message[:INFERENCE_NOTICE_LENGTH]
    return None


def drop_previous_schema_names(rows: list | deque) -> None:
    """The latest usage owns the disclosure. Keep older rows for numeric history only."""
    if rows and isinstance(usage := rows[-1].get("usage"), dict) and "tool_schema_names" in usage:
        counts = usage.copy()
        del counts["tool_schema_names"]
        rows[-1] = {**rows[-1], "usage": counts}


class RunInference:
    """Bounded measurements and outcome for one agent run."""

    def __init__(self, run_id: str, model: str | None) -> None:
        self.run_id = run_id
        self.model = model
        self.outcome: dict[str, Any] = {}
        self.pending: dict[str, Any] | None = None
        self.tool_sample_seq: int | None = None
        self.usage: deque[dict] = deque(maxlen=INFERENCE_USAGE_LIMIT)
        self.notices: deque[dict] = deque(maxlen=INFERENCE_NOTICE_LIMIT)

    def interrupted_usage(self) -> dict | None:
        row = self.pending
        if row is None:
            return None
        started = row.get("request_started_epoch_ms")
        return {
            "type": "context_usage",
            **estimated_usage(row, row.get("estimated_prompt_tokens", 0), first_tool_timing(row)),
            "request_seconds": max(0, time.time() - started / 1000) if started else None,
            "prompt_breakdown": row.get("prompt_breakdown"),
            "prompt_change": row.get("prompt_change"),
        }

    def _remember_usage(self, seq: int, usage: dict[str, Any]) -> None:
        self.outcome["usage"] = usage
        model = self.model
        drop_previous_schema_names(self.usage)
        self.usage.append({
            "run_id": self.run_id, "seq": seq,
            "model": model[:512] if isinstance(model, str) else None,
            "usage": usage,
        })

    def observe(self, row: dict[str, Any]) -> None:
        """Collect the run outcome and bounded inference events for the next save."""
        outcome = self.outcome
        etype = row.get("type")
        if etype == "model_info" and row.get("model"):
            outcome["model"] = row["model"]
            self.model = row["model"]
        elif etype == "inference_progress" and row.get("model"):
            previous = self.pending
            phase = row.get("phase")
            if phase in ("waiting", "preparing"):
                self.tool_sample_seq = None
            self.model = row["model"]
            started = row.get("request_started_epoch_ms")
            if (phase == "decoding" and started is not None and previous
                    and previous.get("request_started_epoch_ms") == started and previous.get("model") == row["model"]
                    and previous.get("tool_schema_names")):
                row = {**row, "tool_schema_names": previous["tool_schema_names"]}
            timing = first_tool_timing(row)
            if phase == "decoding" and timing and self.tool_sample_seq is None:
                # Save the observed timing before arguments or usage arrive.
                # Provider usage will replace this sample for the same request.
                prompt = row.get("estimated_prompt_tokens", 0)
                self.tool_sample_seq = row["seq"]
                self._remember_usage(row["seq"], inference_usage(estimated_usage(row, prompt, timing)))
            self.pending = row if (
                phase in ("waiting", "decoding")
                and (row.get("estimated_prompt_tokens") or row.get("tool_schema_names") or timing)
            ) else None
        elif etype == "error" and row.get("message"):
            outcome["error_message"] = str(row["message"])[:2000]
        elif etype == "context_usage":
            if self.pending and (names := self.pending.get("tool_schema_names")):
                row = {**row, "tool_schema_names": names}
            self.pending = None
            usage = inference_usage(row)
            if usage:
                if self.tool_sample_seq is not None:
                    self.usage.pop()
                    self.tool_sample_seq = None
                self._remember_usage(row["seq"], usage)
        elif etype == "notice":
            message = inference_notice(row)
            if message:
                self.notices.append({
                    "run_id": self.run_id, "seq": row["seq"], "message": message,
                })
        elif etype == "done":
            outcome["stop_reason"] = row.get("stop_reason") or "completed"
            if row.get("model"):
                outcome.setdefault("model", row["model"])

    def merge_into(self, meta: dict[str, Any]) -> None:
        stored = meta.get(INFERENCE_HISTORY_KEY)
        stored = stored if isinstance(stored, dict) else {}
        history: dict[str, list[dict[str, Any]]] = {}
        for kind, current in (("usage", self.usage), ("notices", self.notices)):
            limit = current.maxlen
            raw = stored.get(kind)
            rows = [row for row in raw[-limit:] if isinstance(row, dict)] if isinstance(raw, list) else []
            if kind == "usage" and not rows:
                # Older chats have one completed usage snapshot. Preserve it before
                # this run's final save replaces last_run.
                previous = meta.get("last_run")
                if isinstance(previous, dict) and isinstance(previous.get("usage"), dict):
                    usage = inference_usage(previous["usage"])
                    if usage:
                        run_id, model = previous.get("run_id"), previous.get("model")
                        rows = [{
                            "run_id": run_id[:64] if isinstance(run_id, str) else "",
                            "seq": 0,
                            "model": model[:512] if isinstance(model, str) else None,
                            "usage": usage,
                        }]
            if current:
                # Every flush has a bounded snapshot of the current run's rows.
                # Replace its previous contribution so repeats never add duplicates.
                rows = [row for row in rows if row.get("run_id") != self.run_id]
                if kind == "usage":
                    drop_previous_schema_names(rows)
                rows.extend(current)
            history[kind] = rows[-limit:]
        if any(history.values()):
            meta[INFERENCE_HISTORY_KEY] = history
