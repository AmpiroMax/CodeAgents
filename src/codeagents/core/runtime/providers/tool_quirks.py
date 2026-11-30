"""Tool schemas adjusted for model families whose tool-call format cannot
carry them as they are.

gemma4 on Ollama: Gemma 4 writes tool calls in its own syntax
(``call:edit_file{path:<|"|>a.py<|"|>,...}``) and Ollama's gemma4 parser turns
that into JSON. Inside nested arrays of objects gemma mixes in plain JSON
quotes (``edits:[{line:24,old_lines":["..."]}]``), the parser fails ("gemma4
tool call parsing failed: invalid character 'o' looking for beginning of
object key string") and drops the whole call: the agent sees an empty turn.
All 12 such failures in ollama.log on 2026-10-10..13 were edit_file calls
with ``edits``; bugfix x gemma4 ended at 4/6 tests every night because none
of its fixes arrived, and a prompt asking for old_text instead did not stop
it (live check, 2026-10-14). So gemma4 gets an edit_file without ``edits``:
both the selected-range and substring forms use only flat strings.
"""

from __future__ import annotations

from typing import Any

GEMMA4_EDIT_FILE_DESCRIPTION = (
    "Replace selected lines. Pass path, selection_id from read_file(for_edit=true), and "
    "new_text without line numbers. Re-read on conflict. For a unique substring, use "
    "old_text instead of selection_id. Returns a unified diff."
)


def is_gemma4(model_name: str) -> bool:
    name = model_name.lower().rsplit("/", 1)[-1]
    return name.startswith("gemma4")


def _flat_edit_file(schema: dict[str, Any]) -> dict[str, Any]:
    fn = dict(schema.get("function") or {})
    params = dict(fn.get("parameters") or {})
    props = {k: dict(v) for k, v in (params.get("properties") or {}).items() if k != "edits"}
    if "old_text" not in props or "new_text" not in props:
        return schema
    if "selection_id" in props:
        description = GEMMA4_EDIT_FILE_DESCRIPTION
        required = ["path", "new_text"]
    else:
        # Older tool catalogs only offer the substring form.
        description = "Replace a unique old_text substring with new_text. Returns a unified diff."
        required = ["path", "old_text", "new_text"]
    params.update(properties=props, required=[key for key in required if key in props])
    fn.update(description=description, parameters=params)
    return {**schema, "function": fn}


def adapt_tool_schemas(
    model_name: str, schemas: list[dict[str, Any]] | None
) -> list[dict[str, Any]] | None:
    """``schemas`` as ``model_name`` can call them through Ollama."""
    if not schemas or not is_gemma4(model_name):
        return schemas
    return [
        _flat_edit_file(schema) if (schema.get("function") or {}).get("name") == "edit_file" else schema
        for schema in schemas
    ]


__all__ = ["GEMMA4_EDIT_FILE_DESCRIPTION", "adapt_tool_schemas", "is_gemma4"]
