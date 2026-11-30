"""User context requests, shared by the API and all inference entry points."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from codeagents.platform.filelock import wait_lock
from codeagents.stores.chat import default_chats_dir

MIN_CONTEXT = 256
MAX_CONTEXT = 4_194_304
CONTEXT_FIELDS = ("context_window", "safe_max_tokens")


@dataclass(frozen=True)
class ContextPreferences:
    context_window: int | None = None
    safe_max_tokens: int | None = None

    def request(self, default: int) -> int:
        return self.clamp(self.context_window or default)

    def clamp(self, tokens: int) -> int:
        if self.safe_max_tokens is None:
            return tokens
        return min(tokens, self.safe_max_tokens) if tokens > 0 else self.safe_max_tokens


def _path() -> Path:
    return default_chats_dir().parent / "context_windows.json"


def _read(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict):
        raise ValueError("Invalid context windows configuration")
    return value


def _valid(value: object) -> int | None:
    return value if type(value) is int and MIN_CONTEXT <= value <= MAX_CONTEXT else None


def _preferences(value: object) -> ContextPreferences:
    if isinstance(value, dict):
        return ContextPreferences(_valid(value.get("context_window")), _valid(value.get("safe_max_tokens")))
    return ContextPreferences(context_window=_valid(value))


def context_preferences(profile_key: str) -> ContextPreferences:
    try:
        return _preferences(_read(_path()).get(profile_key))
    except (OSError, ValueError):
        return ContextPreferences()


def context_override(profile_key: str) -> int | None:
    return context_preferences(profile_key).context_window


def set_context_override(profile_key: str, value: int | None) -> None:
    set_context_preferences(profile_key, {"context_window": value})


def set_context_preferences(
    profile_key: str, updates: Mapping[str, int | None], *, absolute_max: int = MAX_CONTEXT,
) -> None:
    for field, value in updates.items():
        if field not in CONTEXT_FIELDS:
            raise ValueError(f"Unknown context setting: {field}")
        if value is not None:
            if _valid(value) is None:
                raise ValueError(f"{field} must be null or an integer between {MIN_CONTEXT} and {MAX_CONTEXT}")
            if value > absolute_max:
                raise ValueError(f"{field} cannot exceed {absolute_max} tokens")
    path = _path()
    with wait_lock(path.with_suffix(".lock"), timeout=2):
        windows = _read(path)
        previous = _preferences(windows.get(profile_key))
        requested = updates.get("context_window", previous.context_window)
        safe_max = updates.get("safe_max_tokens", previous.safe_max_tokens)
        # A ceiling change can clamp an existing request without erasing it.
        # An explicitly submitted request must fit the resulting ceiling.
        new_window = updates.get("context_window")
        if new_window is not None and safe_max is not None and new_window > safe_max:
            raise ValueError(f"context_window cannot exceed the memory ceiling of {safe_max} tokens")
        if (requested, safe_max) == (previous.context_window, previous.safe_max_tokens):
            return
        if safe_max is not None:
            windows[profile_key] = {"context_window": requested, "safe_max_tokens": safe_max}
        elif requested is not None:
            windows[profile_key] = requested
        else:
            windows.pop(profile_key, None)
        handle = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False,
        )
        tmp = Path(handle.name)
        try:
            with handle:
                json.dump(windows, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
