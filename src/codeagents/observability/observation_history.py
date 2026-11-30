"""Project run events into the bounded observation history consumed by the GUI."""

from __future__ import annotations

import json
from collections import deque
from typing import Any

from codeagents.core.stream_events import StreamActivationSampleEvent


OBSERVATION_HISTORY_KEY = "observation_history"
OBSERVATION_LIMIT = 256


def _result_markers(raw: Any) -> dict[str, Any]:
    """Only keep outcome evidence, never a copy of command output or arguments."""
    try:
        data = json.loads(raw) if isinstance(raw, str) else None
    except (ValueError, RecursionError):
        return {}
    if not isinstance(data, dict):
        return {}
    markers = {}
    if isinstance(data.get("error"), str) and data["error"]:
        markers["error"] = True
    if isinstance(data.get("status"), str):
        markers["status"] = data["status"][:64]
    code = data.get("exit_code")
    if type(code) is int and abs(code) < 2**53:
        markers["exit_code"] = code
    stages = data.get("pipeline_exit_codes")
    if isinstance(stages, list) and all(type(x) is int and abs(x) < 2**53 for x in stages):
        markers["pipeline_nonzero"] = any(stages)
    return markers


class ObservationHistory:
    """Compact, bounded positions used by the GUI to reconstruct temporal associations."""

    def __init__(self) -> None:
        self.rows: deque[dict[str, Any]] = deque(maxlen=OBSERVATION_LIMIT)
        self.thinking = False
        self.model: str | None = None

    def observe(self, event: dict[str, Any]) -> None:
        etype = event.get("type")
        row: dict[str, Any]
        if etype in ("run_start", "model_info"):
            model = event.get("model")
            if not isinstance(model, str) or model[:512] == self.model:
                return
            changed = self.model is not None
            self.model = model[:512]
            if not changed:
                return
            row = {"type": "break"}
        elif etype == "activation_sample":
            try:
                measured = StreamActivationSampleEvent.model_validate(event)
            except ValueError:
                return
            indices = measured.expert_ids or [n.index for n in measured.neurons]
            if len(measured.tensor) > 512 or max(measured.layer, measured.token_index, *indices) >= 2**53:
                return
            row = {**measured.model_dump(exclude_none=True), "model": self.model}
            self.rows.append({**row, "run_id": event["run_id"], "seq": event["seq"]})
            return
        elif etype == "tool_result":
            row = {"type": etype, "tool": str(event.get("name") or "")[:256],
                   "markers": _result_markers(event.get("result"))}
        elif etype in ("retract", "turn_restart", "done", "error"):
            row = {"type": "break"}
        elif etype == "thinking":
            if event.get("content"):
                self.thinking = True
            return
        elif self.thinking and etype == "delta" and str(event.get("content") or "").strip():
            row = {"type": "thought_end", "to": "answer"}
        elif self.thinking and etype in ("tool_call_start", "tool_call_delta", "tool_call", "tool_pending"):
            row = {"type": "thought_end", "to": "call"}
        else:
            return
        self.thinking = False
        self.rows.append({**row, "run_id": event["run_id"], "seq": event["seq"]})


def merge_observations(meta: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    saved = meta.get(OBSERVATION_HISTORY_KEY)
    previous = saved[-OBSERVATION_LIMIT:] if isinstance(saved, list) else []
    # The current run contributes its entire retained window at each flush.
    # Sequence numbers may restart in another process. Run IDs remain distinct.
    run_id = rows[0]["run_id"]
    keep = [r for r in previous if isinstance(r, dict) and r.get("run_id") != run_id]
    current = {r["seq"]: r for r in rows}
    meta[OBSERVATION_HISTORY_KEY] = (keep + list(current.values()))[-OBSERVATION_LIMIT:]
