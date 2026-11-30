"""Tool declarations and the argument schemas used by providers, validation and repair."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

from codeagents.core.permissions import Permission


def object_schema(
    properties: dict[str, Any], *, required: list[str] | None = None
) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required is not None:
        schema["required"] = required
    schema["additionalProperties"] = False
    return schema


@dataclass(frozen=True)
class ParamSpec:
    """Schema for a single tool parameter."""

    name: str
    type: str = "string"
    description: str = ""
    required: bool = True
    enum: tuple[str, ...] | None = None
    items: dict[str, Any] | None = None

    def json_schema(self) -> dict[str, Any]:
        schema: dict[str, Any] = {"type": self.type}
        if self.enum:
            schema["enum"] = list(self.enum)
        if self.items is not None:
            schema["items"] = self.items
        return schema


@dataclass(frozen=True)
class ToolSpec:
    name: str
    kind: str
    permission: Permission
    description: str
    enabled: bool = True
    params: tuple[ParamSpec, ...] = ()
    # Explicit schema for MCP tools and native tools with nested arguments.
    mcp_input_schema: dict[str, Any] | None = None


def _parameter(
    name: str, description: str, *, required: bool, type: str = "string",
    enum: tuple[str, ...] | None = None, items: dict[str, Any] | None = None,
) -> ParamSpec:
    return ParamSpec(name=name, type=type, description=description, required=required, enum=enum, items=items)


required_param = partial(_parameter, required=True)
optional_param = partial(_parameter, required=False)


def native_tool(
    name: str, description: str, *params: ParamSpec, permission: Permission = Permission.READ_ONLY,
    input_schema: dict[str, Any] | None = None,
) -> ToolSpec:
    return ToolSpec(
        name=name, kind="native", permission=permission, description=description,
        params=params, mcp_input_schema=input_schema,
    )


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
    return object_schema(properties, required=[p.name for p in spec.params if p.required])
