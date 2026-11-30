"""Chat preference for sampling internal model activations."""

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

CHAT_ACTIVATION_CAPTURE_KEY = "activation_capture"


@dataclass(frozen=True)
class ActivationCapture:
    enabled: bool = False
    layer: int | None = None

    @classmethod
    def from_meta(cls, meta: dict[str, Any]) -> "ActivationCapture":
        stored = meta.get(CHAT_ACTIVATION_CAPTURE_KEY)
        if not isinstance(stored, dict):
            return cls()
        layer = stored.get("layer")
        return cls(
            enabled=stored.get("enabled") is True,
            layer=layer if type(layer) is int and layer >= 0 else None,
        )


# The v2 run manager supplies the latest setting between provider requests.
read_activation_capture: ContextVar[Callable[[], ActivationCapture] | None] = (
    ContextVar("read_activation_capture", default=None)
)
