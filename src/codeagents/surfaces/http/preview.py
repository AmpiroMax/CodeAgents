"""Live preview of a workspace HTML page (the GUI's Preview panel).

* ``GET /chats/{chat_id}/preview[?path=index.html][&list=1]`` — picks the page
  (the given one, else ``index.html`` in the chat's directory or the
  workspace root, else the newest ``.html``), and returns a preview URL plus
  a ``stamp`` that changes whenever a file in the page's folder changes (the
  panel polls it and reloads the frame);
* ``GET /preview/{token}/{path}`` — serves that workspace's files.

The ``token`` is an unguessable capability bound to one workspace root, minted
by the chat-scoped endpoint above, so the frame (which can't send headers)
needs no other credential. Files are served only from inside that root:
``..``, hidden segments (``.git``, ``.env``, ``.codeagents``) and symlinks
leading outside are refused. Every response carries a CSP with ``sandbox``
(an opaque origin: the page can't touch the GUI or call the API) and no
network access beyond the workspace's own files; scripts, styles and fonts
may still come from https CDNs, which agent-built pages commonly use.
"""

from __future__ import annotations

import mimetypes
import os
import secrets
import threading
import time
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlsplit

PREVIEW_PREFIX = "/preview/"
TOKEN_TTL_SECONDS = 12 * 3600
MAX_FILE_BYTES = 50 * 1024 * 1024
# Folders never walked for page discovery / change stamps.
_SKIP_DIRS = frozenset({"node_modules", "__pycache__", "target", "venv", ".venv"})
_MAX_STAMP_FILES = 3000
_MAX_CANDIDATES = 50
# The iframe gets the same sandbox flags (see gui PreviewPanel).
SANDBOX_FLAGS = "allow-scripts allow-forms allow-modals allow-pointer-lock"


def preview_csp(origin: str, frame_ancestors: str) -> str:
    """CSP for preview responses; ``origin`` is the server's own origin."""
    own = f"'self' {origin}".strip()
    return "; ".join(
        [
            f"sandbox {SANDBOX_FLAGS}",
            f"default-src {own}",
            f"script-src {own} 'unsafe-inline' 'unsafe-eval' blob: https:",
            f"style-src {own} 'unsafe-inline' https:",
            f"img-src {own} data: blob: https:",
            f"font-src {own} data: https:",
            f"media-src {own} data: blob:",
            f"connect-src {own}",
            f"worker-src {own} blob:",
            "frame-src 'none'",
            "object-src 'none'",
            f"base-uri {own}",
            "form-action 'none'",
            frame_ancestors,
        ]
    )


# ── tokens ───────────────────────────────────────────────────────────────


class _Tokens:
    """token → (workspace root, expiry). One live token per root."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_token: dict[str, tuple[Path, float]] = {}
        self._by_root: dict[Path, str] = {}

    def issue(self, root: Path) -> str:
        root = Path(root).resolve()
        now = time.time()
        with self._lock:
            for token, (_, expires) in list(self._by_token.items()):
                if expires < now:
                    del self._by_token[token]
            token = self._by_root.get(root)
            if token is None or token not in self._by_token:
                token = secrets.token_urlsafe(24)
                self._by_root[root] = token
            self._by_token[token] = (root, now + TOKEN_TTL_SECONDS)
            return token

    def resolve(self, token: str) -> Path | None:
        with self._lock:
            hit = self._by_token.get(token)
        if hit is None or hit[1] < time.time():
            return None
        return hit[0]


TOKENS = _Tokens()


# ── paths ────────────────────────────────────────────────────────────────


class PreviewPathError(ValueError):
    """The requested path is not a servable workspace file."""


def safe_relpath(raw: str) -> str:
    """Normalise a request path; refuse ``..``, hidden segments, NULs."""
    rel = unquote(raw or "").replace("\\", "/").strip("/")
    parts = [p for p in rel.split("/") if p not in ("", ".")]
    for part in parts:
        if part == ".." or part.startswith(".") or "\x00" in part:
            raise PreviewPathError("path not allowed")
    return "/".join(parts)


def resolve_in_root(root: Path, rel: str) -> Path:
    """``root/rel`` with symlinks resolved, guaranteed to stay inside ``root``."""
    base = Path(root).resolve()
    candidate = (base / safe_relpath(rel)).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise PreviewPathError("path escapes the workspace") from exc
    return candidate


def _walk(root: Path, limit: int):
    """Visible files under ``root`` (no hidden/vendor dirs), at most ``limit``."""
    count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d not in _SKIP_DIRS
        )
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            yield Path(dirpath) / name
            count += 1
            if count >= limit:
                return


def html_candidates(root: Path, limit: int = _MAX_CANDIDATES) -> list[str]:
    """Workspace ``.html`` files, newest first (relative paths)."""
    base = Path(root).resolve()
    found: list[tuple[float, str]] = []
    for path in _walk(base, _MAX_STAMP_FILES):
        if path.suffix.lower() not in (".html", ".htm"):
            continue
        try:
            found.append((path.stat().st_mtime, path.relative_to(base).as_posix()))
        except OSError:
            continue
    found.sort(key=lambda item: (-item[0], item[1]))
    return [rel for _, rel in found[:limit]]


def pick_page(root: Path, requested: str | None, cwd: Path | None = None) -> str | None:
    """Relative path of the page to show (``None`` when there is none).

    ``requested`` may be relative to the workspace root, relative to the
    chat's directory (the agent's tool arguments are), or absolute inside
    the workspace.
    """
    base = Path(root).resolve()
    if requested:
        options: list[str] = []
        raw = Path(requested)
        if raw.is_absolute():
            try:
                options.append(raw.resolve().relative_to(base).as_posix())
            except ValueError as exc:
                raise PreviewPathError("path is outside the workspace") from exc
        else:
            options.append(requested)
            if cwd is not None:
                joined = Path(os.path.normpath(Path(cwd).resolve() / requested))
                try:
                    options.append(joined.relative_to(base).as_posix())
                except ValueError:
                    pass
        for rel in options:
            try:
                target = resolve_in_root(base, rel)
            except PreviewPathError:
                continue
            if target.is_dir():
                target = target / "index.html"
            if target.is_file():
                return target.relative_to(base).as_posix()
        raise PreviewPathError(f"{requested} is not a file in the workspace")
    if cwd is not None:
        try:
            index = Path(cwd).resolve() / "index.html"
            index.relative_to(base)
            if index.is_file():
                return index.relative_to(base).as_posix()
        except (ValueError, OSError):
            pass
    if (base / "index.html").is_file():
        return "index.html"
    candidates = html_candidates(base, limit=1)
    return candidates[0] if candidates else None


def change_stamp(root: Path, page: str) -> float:
    """Newest mtime under the page's folder (reload when it moves)."""
    base = Path(root).resolve()
    folder = resolve_in_root(base, page).parent
    newest = 0.0
    for path in _walk(folder, _MAX_STAMP_FILES):
        try:
            newest = max(newest, path.stat().st_mtime)
        except OSError:
            continue
    return newest


# ── HTTP ─────────────────────────────────────────────────────────────────


class PreviewApiMixin:
    """Handlers for the preview. Routes live in ``server.py``'s tables."""

    def _get_chat_preview(self, chat_id: str) -> None:
        root = self._runs().workspace_for_chat(chat_id)  # type: ignore[attr-defined]
        query = parse_qs(urlsplit(self.path).query)  # type: ignore[attr-defined]
        requested = (query.get("path") or [""])[0].strip()
        chat = self.chat_store.load(chat_id)  # type: ignore[attr-defined]
        raw_cwd = (chat.meta or {}).get("cwd")
        cwd = Path(raw_cwd) if isinstance(raw_cwd, str) and raw_cwd else None
        try:
            page = pick_page(root, requested or None, cwd)
        except PreviewPathError as exc:
            self._respond_coded(HTTPStatus.NOT_FOUND, "not_found", str(exc))  # type: ignore[attr-defined]
            return
        body: dict[str, Any] = {"root": str(root), "path": page, "url": None, "stamp": None}
        if page is not None:
            token = TOKENS.issue(root)
            body["url"] = f"{PREVIEW_PREFIX}{token}/{quote(page)}"
            body["stamp"] = change_stamp(root, page)
        if (query.get("list") or ["0"])[0] in ("1", "true"):
            body["candidates"] = html_candidates(root)
        self._respond(body)  # type: ignore[attr-defined]

    def _get_preview_file(self) -> None:
        from codeagents.surfaces.http.server import GUI_FRAME_ANCESTORS

        started = self._req_started  # type: ignore[attr-defined]
        path_only = urlsplit(self.path).path  # type: ignore[attr-defined]
        token, _, rel = path_only[len(PREVIEW_PREFIX):].partition("/")
        root = TOKENS.resolve(token) if token else None
        if root is None:
            self._preview_error(HTTPStatus.NOT_FOUND, "preview_expired", started)
            return
        try:
            target = resolve_in_root(root, rel)
        except PreviewPathError:
            self._preview_error(HTTPStatus.FORBIDDEN, "path_not_allowed", started)
            return
        if target.is_dir():
            if not path_only.endswith("/"):
                # Relative links in an index.html need the trailing slash.
                self.send_response(HTTPStatus.MOVED_PERMANENTLY)  # type: ignore[attr-defined]
                self.send_header("Location", f"{path_only}/")  # type: ignore[attr-defined]
                self.send_header("Content-Length", "0")  # type: ignore[attr-defined]
                self.end_headers()  # type: ignore[attr-defined]
                self._log_request("GET", {}, 301, started)  # type: ignore[attr-defined]
                return
            target = target / "index.html"
        try:
            size = target.stat().st_size
        except OSError:
            size = -1
        if not target.is_file() or size < 0:
            self._preview_error(HTTPStatus.NOT_FOUND, "not_found", started)
            return
        if size > MAX_FILE_BYTES:
            self._preview_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "file_too_large", started)
            return
        data = target.read_bytes()
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if target.suffix.lower() in (".js", ".mjs"):
            ctype = "text/javascript"
        if ctype.startswith("text/") or ctype in ("application/json", "image/svg+xml"):
            ctype = f"{ctype}; charset=utf-8"
        host = (self.headers.get("Host") or "").strip()  # type: ignore[attr-defined]
        origin = f"http://{host}" if host else ""
        self.send_response(HTTPStatus.OK)  # type: ignore[attr-defined]
        self.send_header("Content-Type", ctype)  # type: ignore[attr-defined]
        self.send_header("Content-Length", str(len(data)))  # type: ignore[attr-defined]
        self.send_header("Cache-Control", "no-store")  # type: ignore[attr-defined]
        self.send_header("X-Content-Type-Options", "nosniff")  # type: ignore[attr-defined]
        self.send_header("Referrer-Policy", "no-referrer")  # type: ignore[attr-defined]
        self.send_header(  # type: ignore[attr-defined]
            "Content-Security-Policy", preview_csp(origin, GUI_FRAME_ANCESTORS)
        )
        # The sandboxed page has an opaque origin ("null"): module scripts
        # and fetch() of its own files are CORS requests from it.
        if (self.headers.get("Origin") or "") == "null":  # type: ignore[attr-defined]
            self.send_header("Access-Control-Allow-Origin", "null")  # type: ignore[attr-defined]
        self.end_headers()  # type: ignore[attr-defined]
        self.wfile.write(data)  # type: ignore[attr-defined]
        self._log_request("GET", {}, 200, started)  # type: ignore[attr-defined]

    def _preview_error(self, status: HTTPStatus, error: str, started: float) -> None:
        body = error.encode("utf-8")
        self.send_response(status)  # type: ignore[attr-defined]
        self.send_header("Content-Type", "text/plain; charset=utf-8")  # type: ignore[attr-defined]
        self.send_header("Content-Length", str(len(body)))  # type: ignore[attr-defined]
        self.send_header("X-Content-Type-Options", "nosniff")  # type: ignore[attr-defined]
        self.end_headers()  # type: ignore[attr-defined]
        self.wfile.write(body)  # type: ignore[attr-defined]
        self._log_request("GET", {}, int(status), started, error=error)  # type: ignore[attr-defined]


__all__ = [
    "PREVIEW_PREFIX",
    "PreviewApiMixin",
    "PreviewPathError",
    "SANDBOX_FLAGS",
    "TOKENS",
    "change_stamp",
    "html_candidates",
    "pick_page",
    "preview_csp",
    "resolve_in_root",
    "safe_relpath",
]
