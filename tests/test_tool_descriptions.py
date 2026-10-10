from __future__ import annotations

import json
import re

from codeagents.tools._native_specs import NATIVE_TOOL_SPECS

EXAMPLE_RE = re.compile(r"Example:\s*([a-zA-Z0-9_\.]+)\s*(\{[^\n]*\})")


# Some tools intentionally keep only a handful of params in their minimal
# description but still accept more options (e.g. web_fetch's provider,
# bash's timeout/cwd). For these we only require examples to be valid; we
# don't require every param to appear in an example.
_TOOLS_WITH_HIDDEN_PARAMS = {"web_search", "web_fetch", "bash"}

# Tools whose description documents params in prose ("Params: ...") or via
# a JSON schema, without an ``Example:`` line.
_TOOLS_WITHOUT_EXAMPLES = {
    "recall_chat",
    "search_code",
    "create_plan",
    "patch_plan",
    "mark_step",
    "list_plans",
    "list_sessions",
    "read_session",
    "send_to_session",
}


def _declared_args(spec) -> tuple[set[str], set[str]]:
    """(declared, required) argument names, from the JSON schema or params."""
    if spec.mcp_input_schema:
        schema = spec.mcp_input_schema
        return set(schema.get("properties") or {}), set(schema.get("required") or [])
    return {p.name for p in spec.params}, {p.name for p in spec.params if p.required}


def test_native_spec_names_are_unique() -> None:
    names = [spec.name for spec in NATIVE_TOOL_SPECS]
    assert len(names) == len(set(names))


def test_tool_descriptions_match_declared_arguments() -> None:
    """Every tool's ``Example:`` lines must use only declared params, and
    every declared param must appear in the description."""
    for spec in NATIVE_TOOL_SPECS:
        params, required = _declared_args(spec)
        description = spec.description
        assert description.strip(), f"{spec.name}: empty description"
        examples = EXAMPLE_RE.findall(description)
        used_args: set[str] = set()

        for example_tool, raw_args in examples:
            assert example_tool == spec.name, (
                f"Example for {spec.name!r} references {example_tool!r}"
            )
            args = json.loads(raw_args)
            assert isinstance(args, dict)
            assert not (set(args) - params), (
                f"{spec.name}: example uses undeclared params {set(args) - params}"
            )
            assert not (required - set(args)), (
                f"{spec.name}: example missing required params {required - set(args)}"
            )
            used_args.update(args)

        if spec.name in _TOOLS_WITHOUT_EXAMPLES:
            assert not examples, f"{spec.name} has examples now; drop it from the exemption"
            continue
        assert examples, f"{spec.name}: description has no Example: line"
        if spec.name in _TOOLS_WITH_HIDDEN_PARAMS:
            continue
        assert not (params - used_args), (
            f"{spec.name}: declared params {params - used_args} never appear in any Example"
        )
        for param_name in params:
            assert param_name in description, (
                f"{spec.name}: param {param_name!r} not mentioned in description"
            )


def test_native_code_registers_specs_verbatim(tmp_path) -> None:
    """native_code only attaches handlers: description, params and permission
    of every tool it registers come from ``_native_specs`` unchanged."""
    from codeagents.core.workspace import Workspace
    from codeagents.tools import ToolRegistry
    from codeagents.tools.native_code import register_code_tools

    registry = ToolRegistry()
    register_code_tools(registry, Workspace.from_path(tmp_path))
    by_name = {spec.name: spec for spec in NATIVE_TOOL_SPECS}
    registered = {spec.name: spec for spec in registry.list(include_disabled=True)}
    for name, spec in registered.items():
        if name in by_name:
            assert spec == by_name[name], name
            assert registry.handler(name)
    # Only the LSP-backed tools need more than a workspace to get a handler.
    assert set(by_name) - set(registered) == {
        "lsp_definition",
        "lsp_references",
        "lsp_hover",
        "lsp_workspace_symbol",
        "lsp_diagnostics",
        "code_context",
    }
