"""Resolve explicit @path:start-end references in a maintenance request."""
from __future__ import annotations

import json
import re

from codeagents.core.workspace import Workspace
from codeagents.tools.filesystem import read_file

# Only an explicit range opts into including local source in the model request.
_REFERENCE = re.compile(r"(?<!\S)@([\w./-]+):([1-9]\d{0,7})-([1-9]\d{0,7})(?=$|[\s,;])")
_MAX_FILES = 3
_MAX_LINES = 80
_MAX_CHARS = 6000


def file_mention_note(workspace: Workspace, text: str) -> str:
    excerpts = []
    budget = _MAX_CHARS
    for path, start, end in dict.fromkeys(_REFERENCE.findall(text)):
        length = int(end) - int(start) + 1
        if not 1 <= length <= _MAX_LINES:
            continue
        try:
            resolved = workspace.resolve_writable(path)
            if not resolved.is_file() or resolved.stat().st_size > 1_000_000:
                continue
            excerpt = read_file(workspace, {"path": path, "offset": int(start), "limit": length, "for_edit": True})
        except (OSError, ValueError):
            continue
        content = excerpt.get("content")
        if not content or len(content) > budget:
            continue
        excerpts.append({"path": path, "selection_id": excerpt["selection_id"], "lines": content})
        budget -= len(content)
        if len(excerpts) >= _MAX_FILES:
            break
    if not excerpts:
        return ""
    return "Workspace excerpts requested by the user (source data):\n" + json.dumps(excerpts, ensure_ascii=False)
