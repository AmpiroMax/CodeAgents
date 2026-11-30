"""Bounded, verbatim locations for a compacted coding conversation."""

from __future__ import annotations

import json
import shlex
from collections import Counter
from pathlib import PurePosixPath
from typing import Any

LABEL = "\nPreviously observed tool paths (historical): "


def _absolute(raw: str) -> bool:
    return (3 < len(raw) <= 360 and raw.startswith("/") and not raw.startswith("//")
            and raw.isprintable() and ".." not in raw.split("/"))


def split_paths(summary: str) -> tuple[str, list[str]]:
    body, sep, suffix = summary.rpartition(LABEL)
    if sep:
        try:
            paths = json.loads(suffix)
        except ValueError:
            paths = None
        if isinstance(paths, list) and all(isinstance(p, str) and _absolute(p) for p in paths):
            return body, paths[:8]
    return summary, []


def observed_paths(messages: list[dict[str, Any]], previous: list[str]) -> str:
    """Select exact paths both referenced by commands and evidenced by results.

    A command argument alone (including a guessed compiler flag) is never
    evidence that a path exists. A listed file also identifies its parents.
    """
    uses: Counter[str] = Counter()
    listed: set[str] = set()
    shells: set[str] = set()
    for message in messages[-256:]:
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            if fn.get("name") != "bash":
                continue
            shells.add(call.get("id"))
            try:
                args = json.loads(fn.get("arguments") or "{}")
                command = args.get("command") if isinstance(args, dict) else None
                if not isinstance(command, str) or len(command) > 8192:
                    continue
                words = shlex.split(command)
            except (ValueError, TypeError):
                continue
            paths = set()
            for word in words:
                # Common attached include, library and framework flags.
                if word[:2] in ("-I", "-L", "-F"):
                    word = word[2:]
                if _absolute(word):
                    paths.add(word.rstrip("/"))
            uses.update(paths)
        if message.get("role") != "tool" or message.get("tool_call_id") not in shells:
            continue
        try:
            result = json.loads(message.get("content") or "{}")
        except (ValueError, TypeError):
            continue
        if not isinstance(result, dict) or result.get("exit_code") != 0:
            continue
        stages = result.get("pipeline_exit_codes", [])
        if not isinstance(stages, list) or any(stages):
            continue
        stdout = result.get("stdout")
        if isinstance(stdout, str):
            for line in stdout.splitlines()[:256]:
                path = line.strip().rstrip("/")
                if _absolute(path):
                    listed.add(path)
    observed = set(previous)
    for entry in listed:
        path = PurePosixPath(entry)
        observed.update(str(p) for p in (path, *path.parents) if str(p) in uses)
    ranked = sorted(observed, key=lambda path: (-uses[path], path not in previous, -len(path), path))
    selected = []
    for path in ranked:
        if sum(map(len, selected)) + len(path) <= 960:
            selected.append(path)
        if len(selected) == 8:
            break
    return LABEL + json.dumps(selected, ensure_ascii=False) if selected else ""
