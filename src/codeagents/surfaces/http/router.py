"""Route table primitives for the HTTP surface.

A route matches when its ``method`` equals the request's HTTP method AND
one of:

* ``path`` equals the request path exactly (an optional ``?query`` is
  allowed unless ``allow_query=False``);
* ``prefix`` matches the start of the raw target, optionally with a ``suffix``;
* ``pattern`` — a template such as ``/chats/{chat_id}/events`` — matches
  the request path (optional trailing ``/`` and ``?query`` allowed). Each
  ``{name}`` captures one non-empty, percent-decoded path segment.

The matched route's ``handler`` attribute name is looked up on the
request-handler instance and called with the captured path parameters as
keyword arguments (none for ``path``/``prefix`` routes). The handler is
responsible for sending its own response; :func:`dispatch` returns
``True`` to signal that a route handled the request.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable
from urllib.parse import unquote

_PARAM_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _compile(pattern: str) -> re.Pattern[str]:
    out: list[str] = []
    pos = 0
    for match in _PARAM_RE.finditer(pattern):
        out.append(re.escape(pattern[pos : match.start()]))
        out.append(f"(?P<{match.group(1)}>[^/?#]+)")
        pos = match.end()
    out.append(re.escape(pattern[pos:]))
    return re.compile("^" + "".join(out) + r"/?(?:\?.*)?$")


@dataclass(frozen=True)
class Route:
    method: str
    handler: str  # name of the bound method on the handler instance
    path: str | None = None  # exact match
    prefix: str | None = None  # prefix match (used with /chats/<id> etc.)
    pattern: str | None = None  # template with {params}
    allow_query: bool = True
    suffix: str | None = None
    _regex: re.Pattern[str] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.pattern is not None:
            object.__setattr__(self, "_regex", _compile(self.pattern))

    def match(self, method: str, path: str) -> dict[str, str] | None:
        """Return the captured params if this route matches, else ``None``."""
        if method != self.method:
            return None
        if self.path is not None:
            if path == self.path or (self.allow_query and path.startswith(self.path + "?")):
                return {}
            return None
        if self.prefix is not None:
            if path.startswith(self.prefix) and (self.suffix is None or path.endswith(self.suffix)):
                return {}
            return None
        if self._regex is not None:
            found = self._regex.match(path)
            if found is None:
                return None
            return {k: unquote(v) for k, v in found.groupdict().items()}
        return None

    def matches(self, method: str, path: str) -> bool:
        return self.match(method, path) is not None


class RouteIndex:
    """Narrow candidates by raw first segment, preserving declaration order."""

    def __init__(self, routes: Iterable[Route]) -> None:
        keyed = [(self._route_segment(route), route) for route in routes]
        self._fallback = tuple(route for key, route in keyed if key is None)
        self._by_segment = {
            segment: tuple(route for key, route in keyed if key is None or key == segment)
            for segment in {key for key, _ in keyed if key is not None}
        }

    @staticmethod
    def _route_segment(route: Route) -> str | None:
        target = route.path if route.path is not None else route.prefix
        if target is None:
            target = route.pattern or ""
        if not target.startswith("/"):
            return None
        segment, boundary, _ = target[1:].partition("/")
        # A raw prefix without a slash can also match longer segments.
        # Patterns without one can match a trailing newline via the regex $.
        if route.path is None and not boundary:
            return None
        if not segment or "?" in segment or _PARAM_RE.search(segment):
            return None
        return segment

    def candidates(self, path: str) -> tuple[Route, ...]:
        segment = path[1:].partition("/")[0].partition("?")[0]
        return self._by_segment.get(segment, self._fallback)


def dispatch(handler, routes: Iterable[Route], method: str, path: str) -> bool:
    """Run the first matching route; return True iff a route handled it."""
    for route in routes:
        params = route.match(method, path)
        if params is not None:
            getattr(handler, route.handler)(**params)
            return True
    return False


__all__ = ["Route", "dispatch"]
