"""Tool schemas and their in-memory mapping to handlers."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Iterable

from codeagents.core.permissions import Permission
from codeagents.core.tool_schema import ParamSpec, ToolSpec, native_tool

if TYPE_CHECKING:
    from codeagents.core.workspace import Workspace

ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]


class ToolRegistry:
    def __init__(self) -> None:
        self.revision = 0
        self._tools: dict[str, ToolSpec] = {}
        self._handlers: dict[str, ToolHandler] = {}

    def register(self, spec: ToolSpec, handler: ToolHandler | None = None) -> None:
        existing = self._tools.get(spec.name)
        if existing is not None and existing is not spec:
            spec = replace(
                spec,
                description=existing.description or spec.description,
                params=spec.params or existing.params,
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
        self.spec = native_tool(name, description, *params, permission=permission)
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
