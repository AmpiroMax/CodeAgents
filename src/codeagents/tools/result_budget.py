"""Fit ranked records into a tool's JSON response without changing their order."""

import json
from collections.abc import Callable
from typing import Any


def fit_excerpts(
    rows: list[dict[str, Any]], render: Callable[[dict[str, Any], int], dict[str, Any]],
    *, envelope: dict[str, Any], field: str, max_chars: int, keep_first: bool = False,
) -> list[dict[str, Any]]:
    """Prefer more records, shortening excerpts from 600 to 200 characters first."""
    view = [render(row, 600) for row in rows]
    if len(json.dumps({**envelope, field: view}, ensure_ascii=False)) <= max_chars:
        return view
    budget = max_chars - len(json.dumps({**envelope, field: []}, ensure_ascii=False))
    for width in range(500, 199, -100):
        view = []
        remaining = budget
        for row in rows:
            item = render(row, width)
            # The empty list brackets are already included in the envelope.
            size = len(json.dumps(item, ensure_ascii=False)) + (2 if view else 0)
            if size > remaining:
                if width == 200 and keep_first and not view:
                    view.append(item)
                break
            view.append(item)
            remaining -= size
        else:
            break
    return view
