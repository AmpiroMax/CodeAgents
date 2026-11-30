"""Run-local schema selection for Agent. The mode's catalog still authorizes calls."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from codeagents.core.model_confirmation import ASK_USER_REASON, reason_parameter
from codeagents.core.schemas import Chat, FunctionMessage, FunctionParameter, FunctionSpec, Message

DISCOVER = FunctionSpec(
    name="discover_tools",
    description="Find tools by name or description. Matching schemas are available on the next step.",
    parameters=[
        FunctionParameter(name="query", schema={"type": "string"}, description="Tool name or keywords")
    ],
)
CODING_FOCUS = ("edit_file", "write_file", "bash")
_AGENT_START = {
    "repo_map", "grep", "read_file", *CODING_FOCUS,
    "use_skill", "view_image", "screenshot",
}
_MAX_MATCHES = 4
_RECENT_TOOLS = 2 * _MAX_MATCHES


class ToolDiscovery:
    def __init__(
        self, catalog: Callable[[], list[FunctionSpec]], *, maintenance: bool,
        supplied: list[FunctionSpec] | None,
    ) -> None:
        self._catalog = catalog
        self._supplied = {t.name: t for t in supplied} if supplied is not None else None
        self._initial = set(_AGENT_START)
        if not maintenance:
            self._initial.add("ls")
        self._extra: list[str] = []
        self._focused_prefix: tuple[str, ...] | None = None
        self._refresh()

    def _refresh(self) -> None:
        catalog = self._catalog()
        if self._supplied is None:
            self._tools = {spec.name: spec for spec in catalog}
            return
        self._tools = {}
        for spec in catalog:
            supplied = self._supplied.get(spec.name)
            if supplied is None:
                continue
            if not spec.name.startswith("mcp__"):
                # Older caller schemas may predate the approval field.
                params = [p for p in supplied.parameters if p.name != ASK_USER_REASON]
                if any(p.name == ASK_USER_REASON for p in spec.parameters):
                    params.append(reason_parameter())
                supplied = supplied.model_copy(update={"parameters": params})
            self._tools[spec.name] = supplied

    @property
    def searchable(self) -> bool:
        # A small explicit caller list is already the desired toolbox.
        return self._supplied is None or len(self._supplied) > len(self._initial)

    def allowed_names(self) -> set[str]:
        names = set(self._tools)
        if self.searchable:
            names.add(DISCOVER.name)
        return names

    def schemas(self) -> list[dict[str, Any]] | None:
        if not self.searchable:
            return [t.to_json_schema() for t in self._tools.values()] or None
        initial = {"read_file", "view_image"} if self._focused_prefix is not None else self._initial
        # Keep the selected prefix stable across discovery calls.
        specs = [t for t in self._tools.values() if t.name in initial]
        specs.append(DISCOVER)
        for name in (*(self._focused_prefix or ()), *self._extra):
            if name in self._tools and name not in initial:
                specs.append(self._tools[name])
        return [t.to_json_schema() for t in specs]

    @property
    def focused_extras(self) -> tuple[str, ...] | None:
        if self._focused_prefix is None:
            return None
        return (*self._focused_prefix, *self._extra)

    def focus(self, extras: tuple[str, ...] = ()) -> list[dict[str, Any]] | None:
        """Keep evidence access and discovery when the regular catalog crowds the prompt."""
        if self.searchable:
            permitted = tuple(name for name in extras if name in self._tools)
            coding = tuple(name for name in CODING_FOCUS if name in self._tools)
            # The saved tuple is also the wire order, including older minimal focuses.
            self._focused_prefix = coding if permitted[:len(coding)] == coding else ()
            self._extra = list(permitted[len(self._focused_prefix):])
        return self.schemas()

    def _saved_matches(self, messages: Iterable[Message]) -> Iterator[list[str]]:
        last_payload = None
        for message in messages:
            if not isinstance(message, FunctionMessage) or message.name != DISCOVER.name:
                continue
            payload = message.text()
            if payload == last_payload:
                continue  # Consecutive identical searches leave the same wire order.
            last_payload = payload
            try:
                result = json.loads(payload)
            except ValueError:
                continue
            matches = result.get("matches") if isinstance(result, dict) else None
            if isinstance(matches, list):
                yield list(dict.fromkeys(name for name in matches[:_MAX_MATCHES]
                                         if isinstance(name, str) and name in self._tools))

    def restore(self, chat: Chat) -> None:
        """Restore the most recent tools allowed in this run, in their original wire order."""
        if not self.searchable:
            return
        if self._extra:
            for matches in self._saved_matches(chat.messages):
                self._remember(matches)
            return
        base = self._initial if self._focused_prefix is None else self._focused_prefix
        newest: dict[str, None] = {}
        for matches in self._saved_matches(reversed(chat.messages)):
            for name in reversed(matches):
                if name not in base:
                    newest[name] = None
            if len(newest) >= _RECENT_TOOLS:
                break
        self._extra = list(newest)[:_RECENT_TOOLS][::-1]

    def discover(self, args: Any) -> dict[str, Any]:
        query = args.get("query") if isinstance(args, dict) else None
        if not isinstance(query, str) or not query.strip() or set(args) != {"query"}:
            return {"error": "Pass a non-empty string query."}
        self._refresh()  # Includes MCP servers recovered or refreshed during this run.
        query = query.strip().casefold()
        exact = next((name for name in self._tools if name.casefold() == query), None)
        if exact is not None:
            matches = [exact]
        elif query == "plan":
            matches = [name for name in ("create_plan", "mark_step", "patch_plan", "list_plans") if name in self._tools]
        else:
            matches = self._ranked_matches(query)
        self._remember(matches)
        return {"matches": matches}

    def _ranked_matches(self, query: str) -> list[str]:
        words = set(re.findall(r"[^\W_]+", query))

        def score(tool: FunctionSpec) -> tuple[bool, int, int]:
            name = tool.name.casefold()
            description = tool.description.casefold()
            return (
                query in name, sum(w in name for w in words),
                sum(w in description for w in words),
            )

        ranked = [(score(t), t.name) for t in self._tools.values()]
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [name for relevance, name in ranked if any(relevance)][:_MAX_MATCHES]

    def _remember(self, matches: list[str]) -> None:
        # Keep room for two searches while preserving the initial coding tools.
        self._extra = [n for n in self._extra if n not in matches]
        base = self._initial if self._focused_prefix is None else self._focused_prefix
        self._extra.extend(n for n in matches if n not in base)
        self._extra = self._extra[-_RECENT_TOOLS:]
