"""Tool-call repair: fix what a model got almost right before running the tool.

In one overnight Tetris run gpt-oss made 4 failed calls out of 10: an extra
``query`` argument, ``file`` instead of ``path``, ``path`` inside the edit
item. The repair ladder, cheapest first:

1. Arguments that are not valid JSON go through ``json_repair`` (trailing
   commas, single quotes, raw newlines, unescaped backslashes) — but only
   when the object is closed: a cut-off ``write_file`` must not be
   "completed" into a truncated file.
2. Unambiguous fixes against the tool's parameters: a well-known alias for a
   missing parameter (``file`` → ``path``, ``cmd`` → ``command``), ``"10"``
   for an integer, ``"true"`` for a boolean, a JSON string where an array or
   object is expected, unknown arguments whose value is empty.
3. Whatever still does not fit the schema is rejected with an error that
   shows a correct example call (the tool description's ``Example:`` line
   closest to what the model tried).
4. Arguments that cannot be parsed at all get one constrained re-ask for
   just that tool's arguments (Ollama ``format`` / OpenAI ``response_format``
   json_schema). Never on normal turns: constrained decoding there
   suppresses tool calls in open models ("Constraint Tax").
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from codeagents.core.model_confirmation import ASK_USER_REASON

if TYPE_CHECKING:
    from codeagents.tools import ToolSpec

# Canonical parameter -> names models use for it instead.
PARAM_ALIASES: dict[str, tuple[str, ...]] = {
    "path": ("file", "file_path", "filepath", "filename", "file_name"),
    "command": ("cmd",),
}
# Re-asking for arguments longer than this would regenerate a whole file.
REASK_MAX_CHARS = 6_000

_EXAMPLE_RE = re.compile(r"^Example:\s*(\S+)\s+(\{.*\})\s*$", re.M)
_INT_RE = re.compile(r"^\s*-?\d+\s*$")
_NUM_RE = re.compile(r"^\s*-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\s*$")
_PLACEHOLDERS: dict[str, Any] = {"integer": 1, "number": 1, "boolean": True, "array": [], "object": {}}


# ── parsing ─────────────────────────────────────────────────────────────


def parse_arguments(raw: Any) -> tuple[Any, bool]:
    """``(value, repaired)`` for a tool call's raw arguments.

    ``value`` is None when no JSON can be recovered; it may be a non-object
    (the caller rejects those). A JSON-encoded string holding an object (a
    common double-encoding) is unwrapped.
    """
    if isinstance(raw, dict):
        return raw, False
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}, False
    if not isinstance(raw, str):
        return None, False
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return _json_repair(raw), True
    if isinstance(value, str) and value.strip().startswith("{"):
        try:
            inner = json.loads(value)
        except (ValueError, TypeError):
            return value, False
        if isinstance(inner, dict):
            return inner, True
    return value, False


def _json_repair(raw: str) -> dict[str, Any] | None:
    if not raw.rstrip().endswith("}"):
        return None  # cut off, not malformed
    try:
        import json_repair
    except Exception:  # optional dependency
        return None
    try:
        value = json_repair.loads(raw)
    except Exception:
        return None
    return value if isinstance(value, dict) and value else None


# ── schema ──────────────────────────────────────────────────────────────


def tool_parameters(spec: ToolSpec) -> tuple[dict[str, Any], list[str]]:
    """``({param: json-schema type}, required)`` of a tool."""
    if spec.mcp_input_schema:
        props = spec.mcp_input_schema.get("properties")
        props = props if isinstance(props, dict) else {}
        types = {k: (v.get("type") if isinstance(v, dict) else None) for k, v in props.items()}
        required = spec.mcp_input_schema.get("required")
        return types, [r for r in required or [] if isinstance(r, str)]
    return {p.name: p.type for p in spec.params}, [p.name for p in spec.params if p.required]


def tool_json_schema(spec: ToolSpec) -> dict[str, Any]:
    """The tool's parameters as a JSON schema (for constrained decoding)."""
    if spec.mcp_input_schema:
        return spec.mcp_input_schema
    properties = {p.name: p.json_schema() for p in spec.params}
    return {
        "type": "object",
        "properties": properties,
        "required": [p.name for p in spec.params if p.required],
        "additionalProperties": False,
    }


def coerce_arguments(spec: ToolSpec, args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Apply unambiguous fixes; returns the new arguments and what changed."""
    types, _required = tool_parameters(spec)
    if not types:
        return args, []
    out = dict(args)
    fixes: list[str] = []
    # Some Qwen templates label the sole shell payload "query", even for a
    # complete heredoc. Preserve its bytes and the normal confirmation path.
    if (spec.kind == "native" and spec.name == "bash" and isinstance(out.get("query"), str)
            and out["query"].strip() and "command" not in out and "cmd" not in out):
        out["command"] = out.pop("query")
        fixes.append("query → command")
    for canonical, aliases in PARAM_ALIASES.items():
        if canonical not in types or canonical in out:
            continue
        for alias in aliases:
            if alias in out and alias not in types:
                out[canonical] = out.pop(alias)
                fixes.append(f"{alias} → {canonical}")
                break
    for key in [k for k in out if k not in types]:
        if key == ASK_USER_REASON and spec.kind == "native":
            continue  # Even malformed approval metadata must reach validation.
        if out[key] in ("", None, [], {}):
            del out[key]
            fixes.append(f"dropped empty {key}")
    for key, value in list(out.items()):
        fixed = _coerce(value, types.get(key))
        if fixed is not _UNCHANGED:
            out[key] = fixed
            fixes.append(f"{key} as {types[key]}")
    return out, fixes


_UNCHANGED = object()


def _coerce(value: Any, typ: Any) -> Any:
    if typ == "integer":
        if isinstance(value, str) and _INT_RE.match(value):
            return int(value)
        if isinstance(value, float) and value.is_integer():
            return int(value)
    elif typ == "number":
        if isinstance(value, str) and _NUM_RE.match(value):
            number = float(value)
            return int(number) if number.is_integer() and "." not in value else number
    elif typ == "boolean":
        if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
            return value.strip().lower() == "true"
        if isinstance(value, int) and not isinstance(value, bool) and value in (0, 1):
            return bool(value)
    elif typ == "string":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
    elif typ in {"array", "object"} and isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            return _UNCHANGED
        if isinstance(parsed, list if typ == "array" else dict):
            return parsed
    return _UNCHANGED


_TYPE_CHECKS: dict[str, Any] = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}


def schema_problems(spec: ToolSpec, args: dict[str, Any]) -> tuple[list[str], list[str]]:
    """``(missing required parameters, "param: expected type" mismatches)``."""
    return _schema_problems(args, *tool_parameters(spec))


def _schema_problems(
    args: dict[str, Any], types: dict[str, Any], required: list[str]
) -> tuple[list[str], list[str]]:
    # Absent only: "" can be meant (write_file of an empty __init__.py).
    missing = [name for name in required if args.get(name) is None]
    wrong = [
        f"{key}: expected {types[key]}, got {type(value).__name__}"
        for key, value in args.items()
        if isinstance(types.get(key), str)
        and types[key] in _TYPE_CHECKS
        and value is not None
        and not _TYPE_CHECKS[types[key]](value)
    ]
    return missing, wrong


def invalid_tool_arguments(
    tool_name: str, arguments: Any, spec: ToolSpec, *, strict: bool = False,
) -> dict[str, Any] | None:
    """Validate a call before execution. Examples are generated only for rejected calls."""
    types, required = tool_parameters(spec)
    details: dict[str, Any]
    if not isinstance(arguments, dict):
        reason = "The arguments are not valid JSON." if arguments is None else "Tool arguments must be a JSON object."
        details = {"allowed_arguments": sorted(types)}
        advice = f"{reason} Retry {tool_name} with one JSON object matching the tool schema"
    elif extra := sorted(arguments.keys() - types.keys()):
        allowed = sorted(types)
        reason = "The model passed unsupported extra arguments to the tool."
        details = {"extra_arguments": extra, "allowed_arguments": allowed}
        advice = (
            f"Do not call {tool_name} with unsupported arguments: {', '.join(extra)}. "
            f"Allowed arguments are: {', '.join(allowed) or '(none)'}. "
            "Retry the tool call using only the declared schema fields"
        )
    elif strict:
        missing, wrong = _schema_problems(arguments, types, required)
        if not missing and not wrong:
            return None
        problems = [f"missing required: {', '.join(missing)}"] if missing else []
        reason = "; ".join(problems + wrong)
        details = {"missing_arguments": missing, "wrong_types": wrong}
        advice = f"The {tool_name} call does not match its schema ({reason}). Retry with all required arguments at the top level"
    else:
        return None

    example = example_call(spec, arguments)
    return {
        "error": "invalid_tool_arguments", "status": "rejected_invalid_arguments",
        "tool": tool_name, "reason": reason, **details,
        "example": example, "message_to_model": f"{advice}, for example: {example}",
    }


# ── examples ────────────────────────────────────────────────────────────


def example_call(spec: ToolSpec, attempted: Any = None) -> str:
    """A correct call of ``spec``: the description's ``Example:`` line that
    shares the most arguments with ``attempted``, else one built from the
    required parameters."""
    best: tuple[int, str] | None = None
    keys = set(attempted) if isinstance(attempted, dict) else set()
    for match in _EXAMPLE_RE.finditer(spec.description or ""):
        if match.group(1) != spec.name:
            continue
        try:
            example = json.loads(match.group(2))
        except ValueError:
            continue
        overlap = len(keys & set(example)) if isinstance(example, dict) else 0
        if best is None or overlap > best[0]:
            best = (overlap, f"{spec.name} {match.group(2)}")
    if best is not None:
        return best[1]
    types, required = tool_parameters(spec)
    sample = {name: _PLACEHOLDERS.get(str(types.get(name)), f"<{name}>") for name in required}
    return f"{spec.name} {json.dumps(sample, ensure_ascii=False)}"


# ── constrained re-ask ──────────────────────────────────────────────────


def reask_messages(spec: ToolSpec, raw: str) -> list[dict[str, Any]]:
    """Prompt for one constrained request that rewrites broken arguments."""
    summary = (spec.description or "").split("\n\n", 1)[0][:600]
    return [
        {
            "role": "system",
            "content": (
                "You repair tool-call arguments. Reply with one JSON object that matches "
                "the given schema and nothing else."
            ),
        },
        {
            "role": "user",
            "content": (
                f"The arguments written for the tool `{spec.name}` are not valid JSON:\n\n"
                f"{raw[:REASK_MAX_CHARS]}\n\nTool: {summary}\n\n"
                "Rewrite them as one valid JSON object with the same values and intent."
            ),
        },
    ]


__all__ = [
    "PARAM_ALIASES",
    "REASK_MAX_CHARS",
    "coerce_arguments",
    "example_call",
    "parse_arguments",
    "reask_messages",
    "schema_problems",
    "tool_json_schema",
    "tool_parameters",
]
