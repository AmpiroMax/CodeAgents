"""Tool schemas and their in-memory mapping to handlers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Iterable

from codeagents.core.permissions import Permission

if TYPE_CHECKING:
    from codeagents.core.workspace import Workspace

ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]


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
    # When set (MCP tools), used to build OpenAI tool JSON instead of params.
    mcp_input_schema: dict[str, Any] | None = None


class ToolRegistry:
    def __init__(self) -> None:
        self.revision = 0
        self._tools: dict[str, ToolSpec] = {}
        self._handlers: dict[str, ToolHandler] = {}

    def register(self, spec: ToolSpec, handler: ToolHandler | None = None) -> None:
        existing = self._tools.get(spec.name)
        if existing is not None and existing is not spec:
            spec = ToolSpec(
                name=spec.name,
                kind=spec.kind,
                permission=spec.permission,
                description=existing.description or spec.description,
                enabled=spec.enabled,
                params=existing.params if not spec.params and existing.params else spec.params,
                mcp_input_schema=spec.mcp_input_schema or existing.mcp_input_schema,
            )
        if existing is not spec:
            self.revision += 1
        self._tools[spec.name] = spec
        if handler is not None:
            self._handlers[spec.name] = handler

    def detach_handler(self, name: str) -> None:
        self._handlers.pop(name, None)

    def unregister(self, name: str) -> None:
        if self._tools.pop(name, None) is not None:
            self.revision += 1
        self.detach_handler(name)

    def list(self, *, include_disabled: bool = False) -> list[ToolSpec]:
        tools = self._tools.values()
        if include_disabled:
            return sorted(tools, key=lambda item: item.name)
        return sorted((tool for tool in tools if tool.enabled), key=lambda item: item.name)

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ValueError(f"Unknown tool '{name}'") from exc

    def handler(self, name: str) -> ToolHandler:
        try:
            return self._handlers[name]
        except KeyError as exc:
            raise ValueError(f"Tool '{name}' has no local handler") from exc


class WorkspaceTool:
    """Static schema and implementation shared by all workspace registries."""

    def __init__(
        self, name: str, handler: Callable[[Workspace, dict[str, Any]], dict[str, Any]], *,
        permission: Permission, description: str, params: tuple[ParamSpec, ...] = (),
    ) -> None:
        self.spec = ToolSpec(name=name, kind="native", permission=permission, description=description, params=params)
        self.handler = handler

    def bind(self, registry: ToolRegistry, workspace: Workspace) -> None:
        registry.register(self.spec, handler=partial(self.handler, workspace))


def register_native_specs(registry: ToolRegistry, specs: Iterable[ToolSpec]) -> None:
    """Make core schemas available before workspace handlers are attached."""
    for spec in specs:
        registry.register(spec)


__all__ = [
    "ParamSpec",
    "ToolHandler",
    "ToolRegistry",
    "ToolSpec",
    "register_native_specs",
]
