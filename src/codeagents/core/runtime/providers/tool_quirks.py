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
flat ``old_text`` / ``new_text`` strings parse fine.
"""

from __future__ import annotations

from typing import Any

GEMMA4_EDIT_FILE_DESCRIPTION = (
    "Replace text in a file: old_text is an exact snippet of the file that occurs once "
    "(copy it from read_file without the line numbers; add a neighbouring line if it is not "
    "unique), new_text is what replaces it. One snippet per call. Returns a unified diff.\n\n"
    'Example: edit_file {"path": "src/app.py", "old_text": "def hello():", '
    '"new_text": "def hello(name: str):"}'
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
    props["old_text"]["description"] = "Exact text to replace; must occur exactly once in the file."
    props["new_text"]["description"] = "Replacement text."
    required = [r for r in params.get("required") or [] if r in props]
    for name in ("path", "old_text", "new_text"):
        if name in props and name not in required:
            required.append(name)
    params.update(properties=props, required=required)
    fn.update(description=GEMMA4_EDIT_FILE_DESCRIPTION, parameters=params)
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
