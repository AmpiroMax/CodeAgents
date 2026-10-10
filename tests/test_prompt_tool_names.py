"""Lint: mode prompts may only name tools that mode can actually call.

Scans every shipped mode prompt (the default and each model profile) and
the plan-execution addendum for tool names:

* a name of a registered tool must be in that mode's whitelist;
* any other snake_case identifier must be a parameter name or enum value
  of some registered tool (``plan_id``, ``max_chars``, ``in_progress``) or
  appear in ``_NOT_TOOLS`` — otherwise it is a tool that doesn't exist,
  like the ``run_command`` the plan addendum used to mention.

Single-word tool names (``bash``, ``task``, ``cd``) are only checked where
they are clearly used as tools: in backticks or followed by ``{`` / ``(``,
so plain English ("the whole task") doesn't trip the lint.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from codeagents.core.conversation.policies import EXECUTE_PLAN_SYSTEM_ADDENDUM
from codeagents.core.modes import MODE_REGISTRY
from codeagents.core.modes.prompts import reload_prompts, resolve_prompt
from codeagents.core.workspace import Workspace
from codeagents.tools import build_native_registry

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "registry" / "prompts" / "modes"

# snake_case words in prompts that are neither tools nor tool arguments.
_NOT_TOOLS = {
    "py_compile",  # `python3 -m py_compile file.py`
    "arxiv_id",  # paper_search result fields
    "pdf_url",
    "cite_as",  # read_pdf / web_fetch result field: the evidence-ledger key
}

_SNAKE_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_CODE_SPAN_RE = re.compile(r"`([a-z][a-z0-9_]*)`")
_CALL_RE = re.compile(r"\b([a-z][a-z0-9_]*)\s?[{(]")


def _schema_words(schema: object, out: set[str]) -> None:
    """Property names and enum values anywhere in a JSON schema."""
    if isinstance(schema, dict):
        out.update((schema.get("properties") or {}).keys())
        out.update(v for v in schema.get("enum") or [] if isinstance(v, str))
        for value in schema.values():
            _schema_words(value, out)
    elif isinstance(schema, list):
        for value in schema:
            _schema_words(value, out)


@pytest.fixture(scope="module")
def registry_words(tmp_path_factory):
    registry = build_native_registry(Workspace.from_path(tmp_path_factory.mktemp("ws")))
    tools: set[str] = set()
    args: set[str] = set()
    for spec in registry.list(include_disabled=True):
        tools.add(spec.name)
        for param in spec.params:
            args.add(param.name)
            args.update(param.enum or ())
        _schema_words(spec.mcp_input_schema, args)
    return tools, args


def _mentions(text: str, tools: set[str]) -> set[str]:
    found = set(_SNAKE_RE.findall(text))
    for word in _CODE_SPAN_RE.findall(text) + _CALL_RE.findall(text):
        if word in tools:
            found.add(word)
    return found


def _problems(text: str, mode: str, tools: set[str], args: set[str]) -> list[str]:
    whitelist = set(MODE_REGISTRY[mode].tool_whitelist)
    problems = []
    for word in sorted(_mentions(text, tools)):
        if word in tools:
            if word not in whitelist:
                problems.append(f"{word!r} is not in the {mode} whitelist")
        elif word not in args and word not in _NOT_TOOLS:
            problems.append(f"{word!r} is not a registered tool")
    return problems


def _shipped_prompts():
    for path in sorted(PROMPTS_DIR.glob("*.json")):
        mode = path.stem
        data = json.loads(path.read_text(encoding="utf-8"))
        for model in [""] + sorted(data.get("models") or {}):
            yield mode, model


def test_every_mode_has_a_prompt_file() -> None:
    assert {path.stem for path in PROMPTS_DIR.glob("*.json")} == set(MODE_REGISTRY)


@pytest.mark.parametrize(("mode", "model"), list(_shipped_prompts()))
def test_mode_prompt_names_only_callable_tools(mode: str, model: str, registry_words) -> None:
    tools, args = registry_words
    reload_prompts()
    prompt = resolve_prompt(mode, model or None)
    assert prompt
    assert _problems(prompt, mode, tools, args) == []


def test_plan_execution_addendum_names_only_agent_tools(registry_words) -> None:
    tools, args = registry_words
    assert _problems(EXECUTE_PLAN_SYSTEM_ADDENDUM, "agent", tools, args) == []
    assert "mark_step" in EXECUTE_PLAN_SYSTEM_ADDENDUM


def test_lint_catches_unknown_and_out_of_mode_tools(registry_words) -> None:
    tools, args = registry_words
    text = "Use run_command, then `bash` and patch_plan. Cover the whole task."
    assert _problems(text, "agent", tools, args) == [
        "'patch_plan' is not in the agent whitelist",
        "'run_command' is not a registered tool",
    ]
    assert _problems(text, "ask", tools, args) == [
        "'bash' is not in the ask whitelist",
        "'patch_plan' is not in the ask whitelist",
        "'run_command' is not a registered tool",
    ]
