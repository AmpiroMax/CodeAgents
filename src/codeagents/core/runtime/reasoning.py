"""Model-specific reasoning values shared by discovery and the adapters."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any

from codeagents.core.config import ModelProfile, REASONING_EFFORTS, parse_reasoning_values

CHAT_REASONING_KEY = "reasoning_effort"
# Request-only rendering choice for the previous assistant message in a
# native Ollama tool chain. Never part of the stored transcript.
OLLAMA_PREVIOUS_REASONING = "_ollama_previous_reasoning"
OFF = "none"
ON = "on"
_OFF_ALIASES = {OFF, "off", "false", "0", "disabled"}
_ON_ALIASES = {ON, "true", "1", "enabled"}
_LEVEL_ORDER = REASONING_EFFORTS[1:]


# The run owns this map. PATCH writes validated, profile-specific changes;
# each outgoing inference samples it once, leaving an open stream alone.
live_reasoning: ContextVar[dict[str, str | None] | None] = ContextVar("live_reasoning", default=None)


def request_profile(profile: ModelProfile) -> ModelProfile:
    updates = live_reasoning.get()
    if updates is None or profile.key not in updates:
        return profile
    return replace(profile, reasoning_effort=updates[profile.key])


@dataclass(frozen=True)
class ReasoningReplay:
    """How an adapter replays assistant reasoning in chat history."""

    send_back: bool = False
    qwen_variant: str | None = None
    history_model: str | None = None

    @property
    def latest(self) -> bool:
        return self.send_back or self.qwen_variant is not None


def effort_name(value: bool | str) -> str:
    if isinstance(value, bool):
        return ON if value else OFF
    name = value.strip().lower()
    if name in _OFF_ALIASES:
        return OFF
    if name in _ON_ALIASES:
        return ON
    return name


@dataclass(frozen=True)
class ReasoningOptions:
    values: tuple[bool | str, ...] = ()
    default: bool | str | None = None

    @classmethod
    def from_metadata(cls, metadata: Any) -> ReasoningOptions:
        if not isinstance(metadata, dict):
            return cls()
        try:
            values = parse_reasoning_values(metadata.get("values"), "thinking.values") or ()
        except ValueError:
            return cls()
        default = metadata.get("default")
        return cls(values, default if isinstance(default, (bool, str)) else None)

    def choices(self) -> tuple[str, ...]:
        choices = tuple(dict.fromkeys(effort_name(v) for v in self.values))
        return choices if len(choices) > 1 else ()

    def default_effort(self, configured: bool | str | None) -> str | None:
        default = self.default if configured is None else map_think_level(effort_name(configured), self.values)
        if not isinstance(default, (bool, str)):
            return None
        name = effort_name(default)
        return name if name in self.choices() else None


def map_think_level(effort: str, values: tuple[Any, ...] | list[Any] | None) -> bool | str | None:
    """Preserve exact advertised values and adapt conventional profile defaults."""
    level = effort_name(effort)
    by_name = {effort_name(v): v for v in values or () if isinstance(v, (str, bool))}
    if level in by_name:
        return by_name[level]
    if level == OFF:
        return False
    if level not in _LEVEL_ORDER:
        return None
    levels = [name for name in by_name if name in _LEVEL_ORDER]
    if not levels:
        return by_name.get(ON)
    want = _LEVEL_ORDER.index(level)
    lean = -1 if want > _LEVEL_ORDER.index("medium") else 1

    def distance(name: str) -> tuple[int, int]:
        index = _LEVEL_ORDER.index(name)
        return abs(index - want), lean * index

    return by_name[min(levels, key=distance)]
