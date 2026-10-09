"""Route table primitives for the HTTP surface.

Stage-4 of the refactor introduces a router-table pattern: each route is
declared once as a :class:`Route` and the request handler dispatches by
walking the table instead of a ~280-line ``if/elif`` chain in ``do_GET``.

A route matches when its ``method`` equals the request's HTTP method AND
one of:

* ``path`` equals the request path exactly (an optional ``?query`` is
  allowed);
* ``prefix`` is a prefix of the request path (``/chats/<id>`` style);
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
            # Allow exact match with optional ``?query`` suffix.
            if path == self.path or path.startswith(self.path + "?"):
                return {}
            return None
        if self.prefix is not None:
            return {} if path.startswith(self.prefix) else None
        if self._regex is not None:
            found = self._regex.match(path)
            if found is None:
                return None
            return {k: unquote(v) for k, v in found.groupdict().items()}
        return None

    def matches(self, method: str, path: str) -> bool:
        return self.match(method, path) is not None


def dispatch(handler, routes: Iterable[Route], method: str, path: str) -> bool:
    """Run the first matching route; return True iff a route handled it."""
    for route in routes:
        params = route.match(method, path)
        if params is not None:
            getattr(handler, route.handler)(**params)
            return True
    return False


__all__ = ["Route", "dispatch"]
