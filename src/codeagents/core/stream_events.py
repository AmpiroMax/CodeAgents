"""Typed NDJSON stream events for the agent loop (Pydantic discriminated union)."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    AliasChoices, BaseModel, ConfigDict, Field, FiniteFloat, SerializerFunctionWrapHandler,
    model_serializer, model_validator,
)


class StreamModelInfoEvent(BaseModel):
    type: Literal["model_info"] = "model_info"
    model: str
    # Set when the router chose ("auto") or swapped a missing model:
    # the profile key, why, and the auto-route label.
    profile: str | None = None
    reason: str | None = None
    auto: bool | None = None
    route: str | None = None


class StreamTranscriptEvent(BaseModel):
    """Speech-to-text result for a voice message of the user's turn."""

    type: Literal["transcript"] = "transcript"
    message_index: int = 0
    attachment_id: str | None = None
    text: str = ""
    engine: str = ""
    model: str = ""
    language: str | None = None
    seconds: float | None = None


class StreamDeltaEvent(BaseModel):
    type: Literal["delta"] = "delta"
    content: str = ""


class StreamThinkingEvent(BaseModel):
    type: Literal["thinking"] = "thinking"
    content: str = ""


class StreamToolCallStartEvent(BaseModel):
    type: Literal["tool_call_start"] = "tool_call_start"
    index: int
    name: str = ""


class StreamToolCallDeltaEvent(BaseModel):
    type: Literal["tool_call_delta"] = "tool_call_delta"
    index: int
    delta: str = ""
    name: str = ""


class StreamToolCallEvent(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    type: Literal["tool_call"] = "tool_call"
    name: str
    arguments: str
    tool_call_id: str = Field(
        default="",
        serialization_alias="_id",
        validation_alias=AliasChoices("_id", "tool_call_id"),
    )


class StreamToolResultEvent(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    type: Literal["tool_result"] = "tool_result"
    name: str
    result: str
    parent_tool_call_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    tool_call_id: str = Field(
        default="",
        serialization_alias="_id",
        validation_alias=AliasChoices("_id", "tool_call_id"),
    )


class StreamToolAuthorizedEvent(BaseModel):
    type: Literal["tool_authorized"] = "tool_authorized"
    decision_id: str


class StreamToolPendingEvent(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    type: Literal["tool_pending"] = "tool_pending"
    decision_id: str
    name: str
    arguments: str
    remember_supported: bool = False
    # Broader "remember" offer for shell commands (``python3 -m pytest *``);
    # send it back as ``remember_pattern`` to remember the pattern instead
    # of the exact command.
    remember_pattern: str | None = None
    warning: str = ""
    tool_call_id: str = Field(
        default="",
        serialization_alias="_id",
        validation_alias=AliasChoices("_id", "tool_call_id"),
    )


class StreamNoticeEvent(BaseModel):
    type: Literal["notice"] = "notice"
    level: Literal["info", "warn", "error"] = "info"
    message: str
    category: Literal["inference"] | None = None


class StreamErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message: str


class StreamRetractEvent(BaseModel):
    """Discard what a cancelled model request streamed; it is being re-sent.

    The stall watchdog cancels a request that went silent and sends it
    again; the retry streams its whole reply anew. ``text`` / ``thinking``
    are exactly the ``delta`` / ``thinking`` content the cancelled request
    streamed, so each is a suffix of the reply text / thinking streamed
    since the last ``tool_result``. ``tool_calls`` counts the tool calls it
    opened with ``tool_call_start`` and never completed (a request that
    completed one is not retried). Clients drop those suffixes and the last
    ``tool_calls`` unfinished tool cards; persistence drops the same.
    """

    type: Literal["retract"] = "retract"
    reason: Literal["stalled"] | str = "stalled"
    text: str = ""
    thinking: str = ""
    tool_calls: int = 0


class StreamDoneEvent(BaseModel):
    type: Literal["done"] = "done"
    model: str = ""
    # ``stalled``: the model went silent twice in a row (stall watchdog);
    # ``stuck``: the loop guard stopped a repeating tool call.
    stop_reason: (
        Literal["completed", "empty_response", "max_turns", "error", "stalled", "stuck"] | str
    ) = "completed"


class StreamTerminalOutputEvent(BaseModel):
    """Reserved for future PTY streaming; additive API."""

    type: Literal["terminal_output"] = "terminal_output"
    session_id: str = ""
    chunk: str = ""


class StreamResearchProgressEvent(BaseModel):
    """Side-channel update from deep-research tools (Phase 2.B.3-4).

    Emitted whenever a research tool finishes successfully, so the GUI's
    ResearchViewer can render live progress (plan drafted, section drafted,
    report assembled, ...) without parsing tool JSON results in two places.
    """

    type: Literal["research_progress"] = "research_progress"
    chat_id: str = ""
    report_id: str = ""
    stage: str = ""  # plan_ready | queries_ready | section_drafted | assembled | ...
    section_idx: int | None = None
    detail: dict[str, Any] = {}


class NeuronActivation(BaseModel):
    index: int = Field(ge=0)
    value: FiniteFloat


class RankedNeuron(BaseModel):
    index: int = Field(ge=0)
    value: FiniteFloat | None = None
    mean_abs: FiniteFloat = Field(ge=0)
    strong_fraction: FiniteFloat = Field(ge=0, le=1)


class ActivationHistogram(BaseModel):
    edges: list[FiniteFloat] = Field(min_length=2, max_length=33)
    counts: list[Annotated[int, Field(ge=0)]] = Field(min_length=1, max_length=32)


class ActivationRowStats(BaseModel):
    width: int = Field(ge=1, le=131072)
    rows: int = Field(ge=1)
    strongest: list[RankedNeuron] = Field(min_length=1, max_length=8)
    weakest: list[RankedNeuron] = Field(min_length=1, max_length=8)
    frequent: list[RankedNeuron] = Field(min_length=1, max_length=8)
    rare: list[RankedNeuron] = Field(min_length=1, max_length=8)
    histogram: ActivationHistogram

    @model_validator(mode="after")
    def check_dimensions(self):
        h = self.histogram
        if (len(h.edges) != len(h.counts) + 1 or sum(h.counts) != self.width
                or h.edges[0] < 0 or any(b <= a for a, b in zip(h.edges, h.edges[1:]))):
            raise ValueError("Histogram must cover every channel exactly once")
        for group in (self.strongest, self.weakest, self.frequent, self.rare):
            indices = {n.index for n in group}
            if len(indices) != len(group) or max(indices) >= self.width:
                raise ValueError("Invalid channel ranking")
        return self


class StreamActivationSampleEvent(BaseModel):
    """One row of a layer tensor. Token positions include the rendered prompt."""

    type: Literal["activation_sample"] = "activation_sample"
    request_id: str | None = Field(default=None, min_length=1, max_length=64)
    layer: int = Field(ge=0)
    token_index: int = Field(ge=0)
    sample_kind: Literal["ffn", "moe_router"] = "ffn"
    neurons: list[NeuronActivation] = Field(default_factory=list, max_length=8)
    expert_ids: list[Annotated[int, Field(ge=0, strict=True)]] | None = Field(
        default=None, min_length=1, max_length=64,
    )
    tensor: str = Field(min_length=1)
    phase: Literal["prefill", "decode"] | None = None
    marker: Literal["</think>", "<tool_call>"] | None = None
    row_stats: ActivationRowStats | None = None

    @model_validator(mode="after")
    def check_sample(self):
        if self.sample_kind == "moe_router":
            if self.expert_ids is None or self.neurons or self.row_stats is not None:
                raise ValueError("MoE router samples carry only selected expert IDs")
        elif not self.neurons or self.expert_ids is not None:
            raise ValueError("FFN samples require neuron values")
        return self


class StreamContextUsageEvent(BaseModel):
    """Reports prompt/total token usage and the model context window.

    Emitted at most once per agent turn after the underlying LLM stream finishes
    (when the runtime has reported a usage block). Purely informational; older
    clients (TUI etc.) ignore unknown event types via ``parse_stream_event``.
    """

    type: Literal["context_usage"] = "context_usage"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    context_window: int = 0
    # Generation (decode) speed of this model turn, and prompt prefill speed
    # when the runtime reports it; a sudden drop means throttling or swap.
    first_token_seconds: float | None = None
    tokens_per_second: float | None = None
    prompt_tokens_per_second: float | None = None
    prompt_processed_tokens: int | None = None
    cached_prompt_tokens: int | None = None
    prefill_seconds: float | None = None
    model_load_seconds: float | None = None
    activation_samples: int | None = None
    activation_values: int | None = None
    router_samples: int | None = None
    router_expert_ids: int | None = None
    first_text_seconds: float | None = None
    first_tool_seconds: float | None = Field(default=None, exclude_if=lambda value: value is None)
    first_tool_event_only: Literal[True] | None = Field(default=None, exclude_if=lambda value: value is None)
    request_seconds: float | None = None
    context_fit_seconds: float | None = None
    model_prepare_seconds: float | None = None
    prompt_breakdown: dict[str, int] | None = None
    prompt_change: dict[str, int] | None = None

    @model_serializer(mode="wrap")
    def _serialize_usage(self, handler: SerializerFunctionWrapHandler):
        data = handler(self)
        # Older clients also use model_dump() without exclude_none. Preserve
        # the pre-profiling event shape, including its other nullable fields.
        for key in ("activation_samples", "activation_values", "router_samples", "router_expert_ids"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class StreamInferenceProgressEvent(BaseModel):
    """Live phase and estimated streamed output between provider usage blocks."""
    type: Literal["inference_progress"] = "inference_progress"
    model: str
    phase: Literal["preparing", "waiting", "decoding"]
    request_started_epoch_ms: int | None = None
    context_window: int = 0
    estimated_prompt_tokens: int = 0
    estimated_output_tokens: int = 0
    prompt_breakdown: dict[str, int] | None = None
    prompt_change: dict[str, int] | None = None
    tool_schema_names: list[str] | None = Field(default=None, exclude_if=lambda value: value is None)
    first_tool_seconds: float | None = None
    first_tool_event_only: Literal[True] | None = None
    rates: dict[str, float] = Field(default_factory=dict)


AgentStreamEvent = (
    StreamModelInfoEvent
    | StreamDeltaEvent
    | StreamThinkingEvent
    | StreamToolCallStartEvent
    | StreamToolCallDeltaEvent
    | StreamToolCallEvent
    | StreamToolResultEvent
    | StreamToolPendingEvent
    | StreamToolAuthorizedEvent
    | StreamNoticeEvent
    | StreamErrorEvent
    | StreamRetractEvent
    | StreamDoneEvent
    | StreamTerminalOutputEvent
    | StreamActivationSampleEvent
    | StreamContextUsageEvent
    | StreamInferenceProgressEvent
    | StreamResearchProgressEvent
    | StreamTranscriptEvent
)


def stream_event_to_json(event: AgentStreamEvent) -> dict[str, Any]:
    return event.model_dump(mode="json", exclude_none=True, by_alias=True)


def parse_stream_event(data: dict[str, Any]) -> AgentStreamEvent:
    """Parse a stream event dict (e.g. from NDJSON) into a typed model."""
    t = data.get("type")
    mapping: dict[str, type[BaseModel]] = {
        "model_info": StreamModelInfoEvent,
        "delta": StreamDeltaEvent,
        "thinking": StreamThinkingEvent,
        "tool_call_start": StreamToolCallStartEvent,
        "tool_call_delta": StreamToolCallDeltaEvent,
        "tool_call": StreamToolCallEvent,
        "tool_result": StreamToolResultEvent,
        "tool_pending": StreamToolPendingEvent,
        "tool_authorized": StreamToolAuthorizedEvent,
        "notice": StreamNoticeEvent,
        "error": StreamErrorEvent,
        "retract": StreamRetractEvent,
        "done": StreamDoneEvent,
        "terminal_output": StreamTerminalOutputEvent,
        "activation_sample": StreamActivationSampleEvent,
        "context_usage": StreamContextUsageEvent,
        "inference_progress": StreamInferenceProgressEvent,
        "research_progress": StreamResearchProgressEvent,
        "transcript": StreamTranscriptEvent,
    }
    cls = mapping.get(str(t))
    if cls is None:
        return StreamErrorEvent(message=f"unknown stream event type: {t!r}")
    return cls.model_validate(data)  # type: ignore[return-value]


def runtime_dict_to_stream_event(row: dict[str, Any]) -> AgentStreamEvent:
    """Map runtime.py chat_stream dict events to typed stream events."""
    et = row.get("type")
    if et == "activation_sample":
        return StreamActivationSampleEvent.model_validate(row)
    if et == "thinking":
        return StreamThinkingEvent(content=str(row.get("content", "")))
    if et == "delta":
        return StreamDeltaEvent(content=str(row.get("content", "")))
    if et == "tool_call_start":
        return StreamToolCallStartEvent(
            index=int(row.get("index", 0)),
            name=str(row.get("name", "")),
        )
    if et == "tool_call_delta":
        return StreamToolCallDeltaEvent(
            index=int(row.get("index", 0)),
            delta=str(row.get("delta", "")),
            name=str(row.get("name", "")),
        )
    if et == "tool_call":
        return StreamToolCallEvent(
            name=str(row.get("name", "")),
            arguments=str(row.get("arguments", "")),
            tool_call_id=str(row.get("_id", "")),
        )
    if et == "error":
        return StreamErrorEvent(message=str(row.get("message", "")))
    if et == "done":
        return StreamDoneEvent(model=str(row.get("model", "")))
    return StreamErrorEvent(message=f"unknown_runtime_event:{et}")
