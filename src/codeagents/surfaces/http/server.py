from __future__ import annotations

import json
import mimetypes
import os
import queue
import select
import signal
import socket
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from codeagents.core.workspace import Workspace
from codeagents.core.modes import normalize_mode
from codeagents.core.orchestrator import AgentCore
from codeagents.core.audio import (
    ModelCannotListenError,
    NoAudioModelError,
    audio_family,
    decode_base64_payload,
    transcribe_bytes,
)
from codeagents.core.chat_attachments import (
    AttachmentNotFoundError,
    attachment_file,
    chat_attachments_dir,
    load_attachment,
    public_attachment,
    save_audio_attachment,
    save_chat_base64_upload,
)
from codeagents.core.sessions import ChatBusyError, set_session_host, unread_inbox_count
from codeagents.stores.chat import ChatNotFoundError, ChatStore, validate_chat_id
from codeagents.stores.projects import ProjectNotFoundError, ProjectStore
from codeagents.surfaces.http.persistence import (
    BOUNDARY_TYPES,
    FLUSH_INTERVAL,
    IN_FLIGHT_RUN_KEY,
    append_compact,
    index_new_messages_async,
    persist_client_chat,
)
from codeagents.surfaces.http import auth as api_auth
from codeagents.surfaces.http.background_api import BackgroundApiMixin
from codeagents.surfaces.http.edits_api import EditsApiMixin
from codeagents.surfaces.http.messages_api import MessagesApiMixin
from codeagents.surfaces.http.models_api import ModelsApiMixin
from codeagents.core.runtime.activation_capture import ActivationCapture, read_activation_capture
from codeagents.core.runtime.reasoning import CHAT_REASONING_KEY
from codeagents.surfaces.http.news_routes import NewsRoutesMixin
from codeagents.surfaces.http.preview import PREVIEW_PREFIX, PreviewApiMixin
from codeagents.surfaces.http.runs import VALID_MODES, AgentPool, RunManager, StaleRunError
from codeagents.stores.plan import (
    PlanLimitError,
    PlanNotFoundError,
    PlanStore,
)
from codeagents.core.config import SttConfig, load_app_config
from codeagents.core.stt import SttError, describe as describe_stt, transcribe_file as stt_transcribe_file
from codeagents.rag.workspace_index import build_index, index_summary, search_index
from codeagents.observability.inference_log import InferenceLogger
from codeagents.core.runtime.llama_server import ModelPortConflict
from codeagents.core.runtime.model_usage import RuntimeModelBusy
from codeagents.core.runtime.service import LocalModelService, RegisteredModel
from codeagents.observability.request_log import ServiceRequestLogger, ServiceRequestLogEntry
from codeagents.observability.resource_metrics import collect_resource_snapshot
from codeagents.core.runtime.openai_client import RuntimeErrorWithHint
from codeagents.core.stream_events import StreamErrorEvent, stream_event_to_json
from codeagents.core.schemas import BatchInferenceRequest, Chat, InferenceRequest
from codeagents.core.conversation.compaction import delete_spill_dir, prune_spill_dirs
from codeagents.tools.processes import (
    kill_all_processes,
    kill_chat_processes,
    prune_process_logs,
)


def make_chat_agent(workspace: Path, service: LocalModelService) -> AgentCore:
    return AgentCore(
        workspace=Workspace.from_path(workspace),
        config=service.app_config,
        prepare_model=service.prepare_chat_model,
    )


def chat_summary_payload(
    *, chat_id: str, title: str, updated_at: str, meta: dict[str, Any], status: str
) -> dict[str, Any]:
    """``ChatSummary`` as defined in ``docs/api-sessions-v2.md``."""
    return {
        "id": chat_id,
        "project_id": meta.get("project_id") or None,
        "title": title,
        "updated_at": updated_at,
        "status": status,
        "mode": normalize_mode(meta.get("mode", "agent")),
        "last_model": meta.get("last_model") or None,
        "inbox_unread": unread_inbox_count(meta),
    }


# Guards lazy creation of per-handler-class stores/managers (tests build
# handler subclasses without going through ``serve()``). Re-entrant because
# building the run manager also builds the project store.
_LAZY_LOCK = threading.RLock()


# Browser-borne requests are the threat model for a localhost API: any web
# page can POST "simple" requests (text/plain, form) without a CORS
# preflight, and DNS rebinding makes a hostile page same-origin with
# 127.0.0.1. The agent behind this API can write files and run commands.
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
# Bind addresses that are not a name clients can use in ``Host``.
_WILDCARD_HOSTS = frozenset({"0.0.0.0", "::", "[::]"})
# Who may frame the web UI (``/ui/``): the GUI itself and VS Code webviews
# (desktop: vscode-webview:// inside vscode-file://; web: *.vscode-cdn.net).
GUI_FRAME_ANCESTORS = (
    "frame-ancestors 'self' vscode-webview: vscode-file: https://*.vscode-cdn.net"
)
_SIMPLE_BODY_TYPES = frozenset(
    {"text/plain", "application/x-www-form-urlencoded", "multipart/form-data"}
)


def _host_only(netloc: str) -> str:
    value = netloc.strip().lower()
    if value.startswith("["):
        return value.split("]", 1)[0] + "]"
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def _extra_allowed_hosts() -> frozenset[str]:
    raw = os.environ.get("CODEAGENTS_ALLOWED_HOSTS", "")
    return frozenset(part.strip().lower() for part in raw.split(",") if part.strip())


def cors_origins_from_env() -> frozenset[str]:
    """Origins allowed for browser clients (Vite dev server, etc.).

    Set ``CODEAGENTS_CORS_ORIGINS`` to a comma-separated list. Empty string
    disables CORS reflection (CLI/TUI clients do not send ``Origin``).
    """
    raw = os.environ.get(
        "CODEAGENTS_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:3000,http://127.0.0.1:3000",
    )
    return frozenset(part.strip() for part in raw.split(",") if part.strip())


class AgentRequestHandler(
    ModelsApiMixin,
    PreviewApiMixin,
    EditsApiMixin,
    MessagesApiMixin,
    NewsRoutesMixin,
    BackgroundApiMixin,
    BaseHTTPRequestHandler,
):
    # Disable output buffering so NDJSON events flush immediately.
    wbufsize = 0

    agent: AgentCore
    model_service: LocalModelService
    chat_store: ChatStore
    plan_store: PlanStore
    request_logger: ServiceRequestLogger
    allowed_cors_origins: frozenset[str] = frozenset()
    gui_static_dir: Path | None = None
    # API token (see :mod:`.auth`); ``serve()`` sets it. None = not enforced
    # (handler subclasses built by tests).
    api_token: str | None = None
    # Sessions API v2. ``serve()`` sets both; handler subclasses built
    # elsewhere (tests) get lazily-created ones next to their chat store.
    project_store: ProjectStore | None = None
    run_manager: RunManager | None = None
    sessions_ping_interval: float = 15.0

    def _projects(self) -> ProjectStore:
        cls = type(self)
        if cls.project_store is None:
            with _LAZY_LOCK:
                if cls.project_store is None:
                    cls.project_store = ProjectStore(
                        self.chat_store.root.parent / "projects.json"
                    )
        return cls.project_store

    def _runs(self) -> RunManager:
        cls = type(self)
        if cls.run_manager is None:
            with _LAZY_LOCK:
                if cls.run_manager is None:
                    cls.run_manager = RunManager(
                        chat_store=self.chat_store,
                        default_workspace=self.agent.workspace.root,
                        projects=self._projects(),
                    )
        return cls.run_manager

    def _chat_workspaces(self, chat_id: str) -> list[Path]:
        """Workspaces a chat's agent may have used: its own (meta / project)
        and the server's."""
        roots = [Path(self.agent.workspace.root)]
        try:
            roots.append(self._runs().workspace_for_chat(chat_id))
        except Exception:
            pass
        return list(dict.fromkeys(roots))

    def _serve_gui_static(self, started: float) -> bool:
        """Serve the built SPA from ``Handler.gui_static_dir`` under ``/ui/``."""
        base = type(self).gui_static_dir
        if base is None:
            return False
        root = Path(base)
        if not root.is_dir():
            return False
        req_path = self.path.split("?", 1)[0]
        if req_path == "/ui":
            self.send_response(HTTPStatus.MOVED_PERMANENTLY)
            self.send_header("Location", "/ui/")
            self.end_headers()
            self._log_request("GET", {}, 301, started)
            return True
        if not req_path.startswith("/ui/"):
            return False
        rel = req_path.removeprefix("/ui/").strip()
        if not rel or rel.endswith("/"):
            rel = "index.html"
        root_r = root.resolve()
        try:
            candidate = (root_r / rel).resolve()
            candidate.relative_to(root_r)
        except ValueError:
            self.send_error(HTTPStatus.NOT_FOUND)
            self._log_request("GET", {}, 404, started, error="gui_bad_path")
            return True
        if candidate.is_file():
            return self._send_static_file(candidate, started)
        index = root_r / "index.html"
        if index.is_file():
            return self._send_static_file(index, started)
        self.send_error(HTTPStatus.NOT_FOUND)
        self._log_request("GET", {}, 404, started, error="gui_missing")
        return True

    def _send_static_file(self, path: Path, started: float) -> bool:
        data = path.read_bytes()
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype == "application/javascript":
            ctype = f"{ctype}; charset=utf-8"
        # The same-origin GUI gets the API token with its HTML shell; only
        # clients on this machine (LAN clients must bring the token).
        token = type(self).api_token
        hand_token = (
            token is not None
            and path.name == "index.html"
            and api_auth.is_loopback_client(str(self.client_address[0]))
        )
        if hand_token:
            data = api_auth.inject_meta(data, token)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if hand_token:
            self.send_header("Set-Cookie", api_auth.cookie_header(token))
            self.send_header("Cache-Control", "no-store")
        # No clickjacking: only our own pages and the VS Code webview (the
        # extension's session panel iframes the GUI) may frame the GUI.
        self.send_header("Content-Security-Policy", GUI_FRAME_ANCESTORS)
        self.end_headers()
        self.wfile.write(data)
        self._log_request("GET", {}, 200, started)
        return True

    def end_headers(self) -> None:
        origin = self.headers.get("Origin")
        if origin and origin in self.allowed_cors_origins:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header(
                "Access-Control-Allow-Methods",
                "GET, POST, PATCH, DELETE, OPTIONS",
            )
            self.send_header(
                "Access-Control-Allow-Headers",
                f"Content-Type, Authorization, {api_auth.HEADER}",
            )
            self.send_header("Access-Control-Max-Age", "86400")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.end_headers()

    def _trusted_hosts(self) -> frozenset[str]:
        """Names this server may be addressed by: loopback, the bound address
        (unless it is a wildcard) and ``CODEAGENTS_ALLOWED_HOSTS``."""
        hosts = set(_LOOPBACK_HOSTS) | _extra_allowed_hosts()
        bound = str(self.server.server_address[0]).strip().lower()
        if bound and bound not in _WILDCARD_HOSTS:
            hosts.add(f"[{bound}]" if ":" in bound else bound)
        return frozenset(hosts)

    def _origin_allowed(self, origin: str) -> bool:
        if origin in self.allowed_cors_origins:
            return True
        if origin == "null" and self.command == "GET" and self.path.startswith(PREVIEW_PREFIX):
            return True  # a sandboxed preview page loading its own files
        parts = urlsplit(origin)
        try:
            port = parts.port
        except ValueError:
            return False
        if parts.scheme not in ("http", "https"):
            return False
        host = _host_only(parts.netloc)
        if host in _LOOPBACK_HOSTS and port == self.server.server_address[1]:
            return True
        # Same origin through a forwarded port (VS Code Remote-SSH
        # ``asExternalUri`` serves us as localhost:<other port>): the page's
        # origin is exactly the Host it talks to. Host was already checked
        # against the trusted names, so DNS rebinding stays refused.
        request_host = (self.headers.get("Host") or "").strip().lower()
        return (
            bool(request_host)
            and parts.netloc.lower() == request_host
            and host in self._trusted_hosts()
        )

    def _reject_untrusted_request(self) -> bool:
        """Refuse cross-site / rebinding requests; True when a response was sent."""
        self._req_started = getattr(self, "_req_started", time.perf_counter())
        self._payload = {}
        host = _host_only(self.headers.get("Host", ""))
        # Checked whatever the bind address: on 0.0.0.0 a rebinding page is
        # just as able to reach the API through localhost.
        if host and host not in self._trusted_hosts():
            self._respond_error(HTTPStatus.FORBIDDEN, "host_not_allowed")
            return True
        origin = self.headers.get("Origin")
        if origin and not self._origin_allowed(origin):
            self._respond_error(HTTPStatus.FORBIDDEN, "origin_not_allowed")
            return True
        if self.command in ("POST", "PATCH", "DELETE", "PUT"):
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype in _SIMPLE_BODY_TYPES:
                self._respond_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "json_body_required")
                return True
        # Every endpoint but /health and the /ui/ shell needs the API token,
        # including ones added later: this runs before any routing.
        # GET /preview/<token>/... is exempt: the preview iframe cannot send
        # headers, and its URL token (minted by the token-checked
        # /chats/{id}/preview) is its own credential for one workspace.
        token = type(self).api_token
        if (
            token is not None
            and not api_auth.is_public_path(self.path)
            and not (self.command == "GET" and self.path.startswith(PREVIEW_PREFIX))
            and not api_auth.token_matches(
                token, api_auth.presented_token(self.headers, self.path, self.command)
            )
        ):
            self._send_json(
                {
                    "error": "unauthorized",
                    "message": (
                        "Missing or wrong API token. Send 'Authorization: Bearer <token>'; "
                        f"the token is in {api_auth.token_path()}."
                    ),
                },
                status=HTTPStatus.UNAUTHORIZED,
            )
            self._log_request(
                self.command, {}, int(HTTPStatus.UNAUTHORIZED), self._req_started,
                error="unauthorized",
            )
            return True
        return False

    def do_GET(self) -> None:
        if self._reject_untrusted_request():
            return
        started = time.perf_counter()
        self._req_started = started
        if self._serve_gui_static(started):
            return
        from codeagents.surfaces.http.router import dispatch

        self._payload = {}
        try:
            if dispatch(self, self._GET_ROUTES, "GET", self.path):
                return
        except (ChatNotFoundError, ProjectNotFoundError) as exc:
            self._respond_error(HTTPStatus.NOT_FOUND, str(exc))
            return
        except ValueError as exc:
            self._respond_error(HTTPStatus.BAD_REQUEST, str(exc))
            return
        self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)
        self._log_request("GET", {}, 404, started, error="not_found")

    # ── GET route handlers ─────────────────────────────────────────────
    # The route table at the bottom of this class maps each path to one
    # of these methods. Add a new endpoint by:
    #   1. writing a ``_get_<name>`` method here,
    #   2. registering a ``Route("GET", "_get_<name>", path=..., prefix=...)``
    #      in :data:`_GET_ROUTES`.

    def _get_health(self) -> None:
        from codeagents import __version__ as _v

        self._send_json({"ok": True, "version": _v})
        self._log_request("GET", {}, 200, self._req_started)

    def _get_version(self) -> None:
        from codeagents import __version__ as _v

        self._send_json({"version": _v})
        self._log_request("GET", {}, 200, self._req_started)

    def _get_models(self) -> None:
        from codeagents.core.runtime.providers import build_provider

        config = load_app_config()
        default_provider = config.runtime.default_provider
        # Activation providers list only local files. Listing chat choices must
        # never load weights or probe the network providers.
        profiling_models = {
            p.id: set(build_provider(p).list_models())
            for p in config.providers.values() if p.kind == "llama_activations"
        }
        self._send_json(
            {
                "models": [
                    {
                        "key": model.key,
                        "name": model.name,
                        "role": model.role,
                        "context_tokens": model.context_tokens,
                        "provider": model.provider or default_provider,
                        "locality": config.provider_for(model).locality,
                        "reasoning_effort": model.reasoning_effort,
                        "fallback": list(model.fallback),
                    }
                    for model in config.models.values()
                    if ((provider_id := model.provider or default_provider) not in profiling_models
                        or model.name in profiling_models[provider_id])
                ]
            }
        )
        self._log_request("GET", {}, 200, self._req_started)

    def _get_providers(self) -> None:
        # Inference Gateway: configured providers (never their keys).
        # ``?health=1`` also probes each one (lists models, short timeout).
        from urllib.parse import parse_qs, urlparse

        from codeagents.core.runtime.providers import describe_providers

        query = parse_qs(urlparse(self.path).query)
        health = (query.get("health") or ["0"])[0].lower() in {"1", "true", "yes"}
        providers = describe_providers(load_app_config(), health=health)
        active = self.model_service.llama_server.active_models()
        for provider in providers:
            provider["active_model"] = active.get((provider["id"], provider["base_url"]))
        self._send_json({"providers": providers})
        self._log_request("GET", {}, 200, self._req_started)

    def _get_tools(self) -> None:
        # Returns BOTH:
        #   ``tools``: flat list of every registered tool (legacy
        #             diagnostic shape, includes disabled ones).
        #   ``modes``: per-mode view (ask / agent / plan) of the
        #             exact tool surface the model sees, with parameter
        #             schemas. Consumed by the GUI command palette to
        #             render "Available tools" → mode → tool → details.
        from codeagents.core.orchestrator import _allowed_permissions_for_mode

        # The desktop requests this during boot. Show the same published
        # catalog to every section; explicit refresh waits for rediscovery.
        refresh = (parse_qs(urlsplit(self.path).query).get("refresh") or [""])[0] == "1"
        remote = self.agent.tools.remote_tools(discover=refresh, refresh=refresh)
        inventory = {t.name: t for t in self.agent.tools.native_tools(include_disabled=True)}
        inventory.update((name, tool.spec) for name, tool in remote.items())
        payload: dict[str, Any] = {
            "tools": [
                {
                    "name": tool.name,
                    "kind": tool.kind,
                    "permission": tool.permission.value,
                    "enabled": tool.enabled,
                    "description": tool.description,
                }
                for tool in sorted(inventory.values(), key=lambda t: t.name)
            ],
            "modes": {},
        }
        for mode_name in VALID_MODES:
            allowed = _allowed_permissions_for_mode(mode_name)
            specs = self.agent._agent_tools_as_specs(
                allowed_permissions=allowed, mode=mode_name, mcp_snapshot=remote
            )
            tools_payload: list[dict[str, Any]] = []
            for spec in specs:
                ts = inventory[spec.name]
                tools_payload.append(
                    {
                        "name": spec.name,
                        "description": spec.description or "",
                        "permission": ts.permission.value,
                        "kind": ts.kind,
                        "parameters": [
                            {
                                "name": p.name,
                                "type": (p.schema_ or {}).get("type", "string"),
                                "description": p.description or "",
                                "required": bool(p.required),
                                "enum": list((p.schema_ or {}).get("enum") or []) or None,
                            }
                            for p in spec.parameters
                        ],
                    }
                )
            payload["modes"][mode_name] = tools_payload
        self._send_json(payload)
        self._log_request("GET", {}, 200, self._req_started)

    def _get_modes(self) -> None:
        # Static descriptors: tool whitelists, allowed permissions and UI
        # accent colours. Consumed by the GUI to replace the hard-coded
        # ``MODES`` / ``MODE_COLORS`` constants.
        from codeagents.core.modes import list_modes

        self._send_json({"modes": list_modes()})
        self._log_request("GET", {}, 200, self._req_started)

    def _get_inference_models(self) -> None:
        registry_models = [
            {
                "key": item.key,
                "display_name": item.display_name,
                "backend": item.backend,
                "runtime_model": item.runtime_model,
                "profile": item.profile,
                "weights_path": item.weights_path,
                "source": item.source,
                "notes": item.notes,
            }
            for item in self.model_service.list_models()
        ]
        registry_runtime_names = {m["runtime_model"] for m in registry_models}
        ollama_models = []
        try:
            from codeagents.core.budget.params import ensure_for_models
            installed = list(self.model_service.runtime.list_models())
            try:
                ensure_for_models(
                    installed + [m["runtime_model"] for m in registry_models]
                )
            except Exception:
                pass
            for name in installed:
                if name not in registry_runtime_names:
                    ollama_models.append({
                        "key": name,
                        "display_name": name,
                        "backend": "ollama",
                        "runtime_model": name,
                        "profile": name,
                        "source": f"ollama:{name}",
                        "notes": "Installed in Ollama",
                    })
        except Exception:
            pass
        self._send_json({"models": registry_models + ollama_models})
        self._log_request("GET", {}, 200, self._req_started)

    def _get_inference_logs(self) -> None:
        self._send_json({"logs": InferenceLogger().tail()})
        self._log_request("GET", {}, 200, self._req_started)

    def _get_service_logs(self) -> None:
        self._send_json({"logs": self.request_logger.tail()})
        self._log_request("GET", {}, 200, self._req_started)

    def _get_metrics_resources(self) -> None:
        self._send_json(
            collect_resource_snapshot(workspace_root=self.agent.workspace.root)
        )
        self._log_request("GET", {}, 200, self._req_started)

    def _get_metrics_history(self) -> None:
        from codeagents.observability.metrics_sampler import get_global_sampler

        sampler = get_global_sampler(
            jsonl_path=self.agent.workspace.root / ".codeagents" / "metrics.jsonl"
        )
        self._send_json({"samples": sampler.history()})
        self._log_request("GET", {}, 200, self._req_started)

    def _get_metrics_stream(self) -> None:
        self._stream_metrics_ndjson(self._req_started)

    def _get_budget_preview(self) -> None:
        # Phase 2.A.5: report last observed prompt_tokens and a quick
        # estimate for the next turn so the GUI can show
        # ``tokens: last X · next ~Y / ctx``.
        last = int(getattr(self.agent, "_last_prompt_tokens", 0) or 0)
        est = int(getattr(self.agent, "_last_estimate", 0) or 0)
        cw = int(getattr(self.agent, "_last_context_window", 0) or 0)
        model = getattr(self.agent, "_last_model", "") or ""
        if cw == 0 and model:
            try:
                cw = self.agent.token_budget.context_window(model)
            except Exception:
                cw = 0
        cal = {}
        if model:
            try:
                cal = self.agent.token_budget.calibration(model)
            except Exception:
                cal = {}
        self._send_json(
            {
                "model": model,
                "last_prompt_tokens": last,
                "estimated_next": est,
                "context_window": cw,
                "warn": bool(cw > 0 and (max(last, est) > cw * 0.85)),
                "calibration": cal,
            }
        )
        self._log_request("GET", {}, 200, self._req_started)

    def _get_research(self) -> None:
        # ``GET /research/<chat_id>`` -> list of reports.
        # ``GET /research/<chat_id>/<rid>`` -> a specific report + markdown.
        tail = self.path.removeprefix("/research/").strip("/").split("/")
        if not (1 <= len(tail) <= 2 and tail[0]):
            self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)
            self._log_request("GET", {}, 404, self._req_started, error="not_found")
            return
        chat_id = validate_chat_id(tail[0])
        from codeagents.stores.chat import default_chats_dir
        from codeagents.stores.research import ResearchStore

        rstore = ResearchStore(default_chats_dir())
        if len(tail) == 1:
            items = [r.to_dict() for r in rstore.list(chat_id)]
            self._send_json({"chat_id": chat_id, "reports": items})
            self._log_request("GET", {}, 200, self._req_started)
            return
        report_id = tail[1]
        try:
            rep = rstore.load(chat_id, report_id)
        except FileNotFoundError:
            self.send_error(HTTPStatus.NOT_FOUND, "report not found")
            return
        markdown = rstore.read_markdown(chat_id, report_id)
        self._send_json({"report": rep.to_dict(), "markdown": markdown})
        self._log_request("GET", {}, 200, self._req_started)

    def _get_chats_list(self) -> None:
        # ``?project_id=<id>`` filters to one project, ``?project_id=none``
        # to chats without one. Items keep the legacy fields (path,
        # message_count, meta, …) and gain the v2 ``ChatSummary`` ones.
        wanted = (parse_qs(urlsplit(self.path).query).get("project_id") or [None])[0]
        chats: list[dict[str, Any]] = []
        for item in self.chat_store.list():
            project_id = (item.meta or {}).get("project_id") or None
            if wanted == "none" and project_id is not None:
                continue
            if wanted not in (None, "none") and project_id != wanted:
                continue
            row = item.model_dump(mode="json", exclude_none=True)
            row.update(self._chat_summary(item))
            chats.append(row)
        self._respond({"chats": chats})

    def _get_chat_one(self, chat_id: str) -> None:
        chat = self.chat_store.load(chat_id)
        self._send_json({"chat": chat.model_dump(mode="json", exclude_none=True)})
        self._log_request("GET", {}, 200, self._req_started)

    # ── Sessions API v2: projects, runs, status stream ─────────────────

    def _chat_summary(self, item: Any) -> dict[str, Any]:
        return chat_summary_payload(
            chat_id=item.id,
            title=item.title,
            updated_at=item.updated_at,
            meta=item.meta or {},
            status=self._runs().status(item.id),
        )

    def _get_projects(self) -> None:
        store = self._projects()
        projects = store.list()
        if not projects:
            # First contact: adopt the folder the server was started with.
            store.create(self.agent.workspace.root)
            projects = store.list()
        self._respond({"projects": [p.to_dict() for p in projects]})

    def _get_project_chats(self, project_id: str) -> None:
        project = self._projects().get(project_id)
        chats = [
            self._chat_summary(item)
            for item in self.chat_store.list()
            if (item.meta or {}).get("project_id") == project.id
        ]
        self._respond({"chats": chats})

    def _get_chat_events(self, chat_id: str) -> None:
        validate_chat_id(chat_id)
        raw_after = (parse_qs(urlsplit(self.path).query).get("after") or ["0"])[0]
        try:
            after = int(raw_after)
        except ValueError:
            raise ValueError("after must be an integer") from None
        runs = self._runs()
        if not runs.is_active(chat_id) and not self.chat_store.exists(chat_id):
            raise ChatNotFoundError(chat_id)
        self._begin_ndjson()
        for event in runs.iter_events(chat_id, after, should_stop=self._client_gone):
            if not self._write_ndjson(event):
                break
        self._log_request("GET", {}, 200, self._req_started)

    def _get_sessions_stream(self) -> None:
        runs = self._runs()
        sub = runs.bus.subscribe()
        interval = max(0.05, float(self.sessions_ping_interval))
        try:
            self._begin_ndjson()
            # Late joiners first learn what is already busy.
            for event in runs.status_snapshot():
                if not self._write_ndjson(event):
                    return
            next_ping = time.monotonic() + interval
            while True:
                wait = min(1.0, max(0.0, next_ping - time.monotonic()))
                try:
                    event = sub.get(timeout=wait)
                except queue.Empty:
                    event = None
                if event is not None:
                    if not self._write_ndjson(event):
                        return
                if time.monotonic() >= next_ping:
                    if not self._write_ndjson({"type": "ping"}):
                        return
                    next_ping = time.monotonic() + interval
                elif event is None and self._client_gone():
                    return
        finally:
            runs.bus.unsubscribe(sub)
            self._log_request("GET", {}, 200, self._req_started)

    def _post_projects(self) -> None:
        payload = self._payload
        root = payload.get("root")
        standalone = payload.get("new_workspace") is True
        if standalone and root is not None:
            raise ValueError("Specify either root or new_workspace")
        name = payload.get("name")
        if name is not None and not isinstance(name, str):
            raise ValueError("name must be a string")
        store = self._projects()
        if standalone:
            project = store.create_workspace(name)
        elif root is None and name and name.strip():
            project = store.create_workspace(name, named=True)
        elif isinstance(root, str) and root.strip():
            project = store.create(root, name=name)
        else:
            raise ValueError("Supply a project name or folder path")
        self._respond(project.to_dict())

    def _patch_project(self, project_id: str) -> None:
        name = self._payload.get("name")
        store = self._projects()
        if name is None:
            project = store.get(project_id)
        elif not isinstance(name, str):
            raise ValueError("name must be a string")
        else:
            project = store.rename(project_id, name)
        self._respond(project.to_dict())

    def _delete_project(self, project_id: str) -> None:
        if not self._projects().delete(project_id):
            raise ProjectNotFoundError(project_id)
        # Chats outlive their project; they just become project-less.
        for item in self.chat_store.list():
            if (item.meta or {}).get("project_id") != project_id:
                continue

            def _unlink(chat: Chat) -> Chat | None:
                meta = dict(chat.meta or {})
                if meta.get("project_id") != project_id:
                    return None
                meta.pop("project_id", None)
                return Chat(id=chat.id, messages=chat.messages, meta=meta, functions=chat.functions)

            try:
                chat = self.chat_store.mutate(item.id, _unlink)
            except (ChatNotFoundError, ValueError):
                continue
            self._publish_chat_updated(chat)
        self._respond({"deleted": True})

    def _post_project_chats(self, project_id: str) -> None:
        project = self._projects().get(project_id)
        payload = self._payload
        title, mode, model = payload.get("title"), payload.get("mode"), payload.get("model")
        if title is not None and not isinstance(title, str):
            raise ValueError("title must be a string")
        if mode is not None:
            mode = normalize_mode(mode)
        if model is not None and not isinstance(model, str):
            raise ValueError("model must be a string")
        meta: dict[str, Any] = {
            "project_id": project.id,
            "workspace": project.root,
            "mode": mode or "agent",
        }
        if model:
            meta["last_model"] = model
        if payload.get(CHAT_REASONING_KEY) is not None:
            key, effort = self._reasoning_preference(payload)
            meta[CHAT_REASONING_KEY] = {key: effort}
        chat = self.chat_store.create(title=(title or "").strip() or "New chat", meta=meta)
        self._publish_chat_updated(chat)
        self._respond(
            chat_summary_payload(
                chat_id=chat.id,
                title=str(chat.meta.get("title") or ""),
                updated_at=str(chat.meta.get("created_at") or ""),
                meta=chat.meta,
                status="idle",
            )
        )

    def _patch_run_permissions(self, chat_id: str, run_id: str) -> None:
        level = self._payload.get("permission_level")
        try:
            self._runs().set_run_permissions(chat_id, run_id, level)
        except StaleRunError:
            self._respond_error(HTTPStatus.CONFLICT, "stale_run")
            return
        self._respond({"permission_level": level})

    def _post_chat_messages(self, chat_id: str) -> None:
        payload = self._payload
        text, attachments = payload.get("text"), payload.get("attachments")
        if text is not None and not isinstance(text, str):
            raise ValueError("text must be a string")
        if attachments is not None and (
            not isinstance(attachments, list) or not all(isinstance(a, str) for a in attachments)
        ):
            raise ValueError("attachments must be a list of attachment ids")
        if not (text or "").strip() and not attachments:
            raise ValueError("Missing required string field: text")
        mode, model = payload.get("mode"), payload.get("model")
        if model is not None and not isinstance(model, str):
            raise ValueError("model must be a string")
        try:
            started = self._runs().start_run(
                chat_id,
                text=text or None,
                mode=mode,
                model=model or None,
                attachments=attachments or None,
                when_busy=payload.get("when_busy", "reject"),
                expected_run_id=payload.get("expected_run_id"),
                permission_level=payload.get("permission_level", "default"),
            )
        except StaleRunError:
            self._respond_error(HTTPStatus.CONFLICT, "stale_run")
            return
        except ChatBusyError:
            self._respond_error(HTTPStatus.CONFLICT, "busy")
            return
        self._respond(started, status=HTTPStatus.ACCEPTED)

    # ── audio: attachments, transcription, capabilities ───────────────

    def _post_chat_attachments(self, chat_id: str) -> None:
        # First, so the 400/404 below don't log the whole recording.
        payload = self._payload
        content = _take_base64(payload)
        validate_chat_id(chat_id)
        if not self.chat_store.exists(chat_id):
            raise ChatNotFoundError(chat_id)
        filename, mime = payload.get("filename"), payload.get("mime")
        if filename is not None and not isinstance(filename, str):
            raise ValueError("filename must be a string")
        if mime is not None and not isinstance(mime, str):
            raise ValueError("mime must be a string")
        meta = save_audio_attachment(
            chat_attachments_dir(self.chat_store.root, chat_id),
            content_base64=content,
            filename=filename,
            mime=mime,
        )
        self._respond(public_attachment(meta))

    def _get_chat_attachment(self, chat_id: str, attachment_id: str) -> None:
        # The original upload (``?format=wav``: the 16 kHz copy models get),
        # usable as ``<audio src>``; single byte ranges for WebKit players.
        directory = chat_attachments_dir(self.chat_store.root, validate_chat_id(chat_id))
        wav = (parse_qs(urlsplit(self.path).query).get("format") or [""])[0] == "wav"
        try:
            meta = load_attachment(directory, attachment_id)
            path = attachment_file(directory, meta, normalized=wav)
        except AttachmentNotFoundError:
            self._respond_error(HTTPStatus.NOT_FOUND, "attachment_not_found")
            return
        data = path.read_bytes()
        ctype = "audio/wav" if wav else str(meta.get("mime") or "application/octet-stream")
        status, body, content_range = _byte_range(data, self.headers.get("Range"))
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        if content_range:
            self.send_header("Content-Range", content_range)
        self.send_header("Cache-Control", "private, max-age=3600")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)
        self._log_request("GET", {}, int(status), self._req_started)

    def _get_chat_workspace_image(self, chat_id: str) -> None:
        from codeagents.tools.vision import render_workspace_image

        root = self._runs().workspace_for_chat(chat_id)
        paths = parse_qs(urlsplit(self.path).query, keep_blank_values=True).get("path", [])
        if len(paths) != 1 or not paths[0].strip():
            self._respond_error(HTTPStatus.BAD_REQUEST, "workspace_image_path_required")
            return
        # The reader's descriptor-relative open protects against symlink swaps.
        if os.open not in os.supports_dir_fd:
            self._respond_error(HTTPStatus.SERVICE_UNAVAILABLE, "workspace_image_unavailable")
            return
        try:
            workspace = Workspace.from_path(root)
            if workspace.root != root:
                raise ValueError("Workspace root changed")
            _, _, mime, data = render_workspace_image(workspace, paths[0])
        except (OSError, ValueError, RuntimeError) as exc:
            if isinstance(exc.__cause__, FileNotFoundError):
                self._respond_error(HTTPStatus.NOT_FOUND, "workspace_image_not_found")
            else:
                self._respond_error(HTTPStatus.BAD_REQUEST, "workspace_image_unreadable")
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)
        self._log_request("GET", {}, 200, self._req_started)

    def _post_audio_transcribe(self) -> None:
        payload = self._payload
        data, data_mime = decode_base64_payload(_take_base64(payload))
        fields = {key: payload.get(key) for key in ("model", "language", "filename", "mime")}
        for key, value in fields.items():
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{key} must be a string")
        try:
            if fields["model"]:
                # A named model transcribes itself (it must be able to listen).
                result = transcribe_bytes(
                    data,
                    runtime=self.agent.runtime,
                    router=self.agent.router,
                    config=self.agent.config,
                    filename=fields["filename"],
                    mime=fields["mime"] or data_mime,
                    model=fields["model"],
                    language=fields["language"] or None,
                )
                result["engine"] = "native"
            else:
                result = self._stt_transcribe(
                    data,
                    filename=fields["filename"],
                    mime=fields["mime"] or data_mime,
                    language=fields["language"] or "",
                )
        except NoAudioModelError as exc:
            self._respond_coded(HTTPStatus.SERVICE_UNAVAILABLE, "no_audio_model", str(exc))
            return
        except ModelCannotListenError as exc:
            self._respond_coded(HTTPStatus.BAD_REQUEST, "model_cannot_listen", str(exc))
            return
        except SttError as exc:
            self._respond_coded(HTTPStatus.SERVICE_UNAVAILABLE, "stt_failed", str(exc))
            return
        self._respond(result)

    def _stt_transcribe(
        self, data: bytes, *, filename: str | None, mime: str | None, language: str
    ) -> dict[str, Any]:
        """Dictation through the ``[stt]`` engines (``core/stt.py``)."""
        import tempfile

        from codeagents.core.audio import audio_extension, normalize_audio

        agent = self.agent
        stt_config = getattr(agent.config, "stt", None) or SttConfig()
        with tempfile.TemporaryDirectory(prefix="codeagents-dictation-") as tmp:
            source = Path(tmp) / f"upload{audio_extension(filename, mime)}"
            source.write_bytes(data)
            normalized = normalize_audio(source, Path(tmp) / "input.wav")
            transcript = stt_transcribe_file(
                normalized.path,
                stt=stt_config,
                language=language,
                runtime=agent.runtime,
                router=agent.router,
                config=agent.config,
            )
        return {
            "text": transcript.text,
            "model": transcript.model,
            "duration_s": round(normalized.duration_s, 2),
            "engine": transcript.engine,
        }

    def _get_audio_models(self) -> None:
        # Which models can listen (``?model=<name or key>`` for one). Probes
        # Ollama ``/api/show`` / llama-server ``/props``; never loads a model.
        agent = self.agent
        wanted = (parse_qs(urlsplit(self.path).query).get("model") or [""])[0]
        if wanted:
            profiles = [agent.router.for_task(wanted)]
        else:
            profiles = list(agent.config.models.values())
            known = {p.name for p in profiles}
            try:
                installed = agent.runtime.list_models()
            except Exception:
                installed = []
            profiles += [
                agent.router.for_task(name)
                for name in installed
                if name not in known and audio_family(name) is not None
            ]
        default_provider = agent.config.runtime.default_provider
        rows = []
        for profile in profiles:
            try:
                caps = agent.runtime.audio_caps(profile).to_dict()
            except Exception as exc:
                caps = {"can_listen": False, "max_clip_s": None, "source": f"error: {exc}"[:200]}
            rows.append(
                {
                    "key": profile.key,
                    "name": profile.name,
                    "provider": profile.provider or default_provider,
                    **caps,
                }
            )
        transcriber = next((row["name"] for row in rows if row["can_listen"]), None)
        # Speech-to-text front end: voice messages reach every model as text.
        stt = describe_stt(getattr(agent.config, "stt", None) or SttConfig())
        body: dict[str, Any] = {"models": rows, "transcribe_model": transcriber or (stt or {}).get("model")}
        if stt is not None:
            body["stt"] = stt
        self._respond(body)

    def _respond_coded(self, status: HTTPStatus, error: str, message: str) -> None:
        self._send_json({"error": error, "message": message}, status=status)
        self._log_request(
            self.command, getattr(self, "_payload", {}), int(status), self._req_started, error=error
        )

    def _post_chat_cancel(self, chat_id: str) -> None:
        validate_chat_id(chat_id)
        run_id = self._payload.get("run_id")
        if "run_id" in self._payload and (not isinstance(run_id, str) or not run_id):
            raise ValueError("run_id must be a non-empty string")
        self._respond({"cancelled": self._runs().cancel(chat_id, run_id)})

    def _publish_chat_updated(self, chat: Chat) -> None:
        meta = chat.meta or {}
        self._runs().bus.publish(
            {
                "type": "chat_updated",
                "chat_id": chat.id,
                "project_id": meta.get("project_id") or None,
                "title": meta.get("title") or "",
            }
        )

    # ── response helpers ───────────────────────────────────────────────

    def _respond(self, body: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send_json(body, status=status)
        self._log_request(
            self.command, getattr(self, "_payload", {}), int(status), self._req_started
        )

    def _respond_error(self, status: HTTPStatus, error: str) -> None:
        self._send_json({"error": error}, status=status)
        self._log_request(
            self.command,
            getattr(self, "_payload", {}),
            int(status),
            self._req_started,
            error=error,
        )

    def _begin_ndjson(self) -> None:
        """Start a long-lived NDJSON response delimited by connection close."""
        self.protocol_version = "HTTP/1.1"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _write_ndjson(self, row: dict[str, Any]) -> bool:
        try:
            self.wfile.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()
            return True
        except OSError:  # BrokenPipe / ConnectionReset: the client left
            return False

    def _client_gone(self) -> bool:
        """True once the peer closed its end (readable socket with EOF).

        Lets idle streams notice a disconnect without writing to it.
        """
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def _get_plans_list(self) -> None:
        from urllib.parse import parse_qs, urlsplit

        q = parse_qs(urlsplit(self.path).query)
        status_filter = (q.get("status") or ["all"])[0].lower()
        chat_filter = (q.get("chat_id") or [""])[0]
        plans = self.plan_store.list()
        if status_filter == "active":
            from codeagents.stores.plan import ACTIVE_STATUSES
            plans = [p for p in plans if p.status in ACTIVE_STATUSES]
        elif status_filter in {"draft", "building", "completed", "rejected"}:
            plans = [p for p in plans if p.status == status_filter]
        if chat_filter:
            plans = [p for p in plans if p.chat_id == chat_filter]
        self._send_json({"plans": [p.to_dict() for p in plans]})
        self._log_request("GET", {}, 200, self._req_started)

    def _get_plan_one(self) -> None:
        tail = self.path.removeprefix("/plans/").strip("/")
        if tail.endswith("/history"):
            plan_id = tail.removesuffix("/history")
            try:
                versions = self.plan_store.history(plan_id)
            except PlanNotFoundError:
                self._respond_error(HTTPStatus.NOT_FOUND, "plan_not_found")
                return
            self._respond({"versions": versions})
            return
        if tail.endswith("/markdown"):
            plan_id = tail[: -len("/markdown")].strip("/")
            try:
                plan = self.plan_store.load(plan_id)
            except PlanNotFoundError:
                self._send_json({"error": "plan_not_found"}, status=HTTPStatus.NOT_FOUND)
                self._log_request(
                    "GET", {}, 404, self._req_started, error="plan_not_found"
                )
                return
            self._send_json({"id": plan.id, "markdown": plan.to_markdown()})
            self._log_request("GET", {}, 200, self._req_started)
            return
        try:
            plan = self.plan_store.load(tail)
        except PlanNotFoundError:
            self._send_json({"error": "plan_not_found"}, status=HTTPStatus.NOT_FOUND)
            self._log_request(
                "GET", {}, 404, self._req_started, error="plan_not_found"
            )
            return
        self._send_json({"plan": plan.to_dict()})
        self._log_request("GET", {}, 200, self._req_started)

    # ── POST/PATCH/DELETE ──────────────────────────────────────────────
    # New endpoints go into the ``_POST_ROUTES`` / ``_PATCH_ROUTES`` /
    # ``_DELETE_ROUTES`` tables at the bottom of this module (handlers read
    # the parsed body from ``self._payload``). The older endpoints below
    # still use an inline ``if/elif`` chain; moving them over is a
    # follow-up once their bodies are extracted into helper methods.

    def do_POST(self) -> None:
        if self._reject_untrusted_request():
            return
        from codeagents.surfaces.http.router import dispatch

        started = time.perf_counter()
        self._req_started = started
        payload: dict[str, Any] = {}
        self._payload = payload
        try:
            payload = self._read_json()
            self._payload = payload
            if dispatch(self, self._POST_ROUTES, "POST", self.path):
                return
            if self.path == "/chat":
                if "chat" in payload:
                    chat = Chat.model_validate(payload["chat"])
                    task = payload.get("task", "general")
                    workspace = payload.get("workspace")
                    agent = self.agent
                    if workspace:
                        agent = make_chat_agent(Path(str(workspace)), self.model_service)
                    with self._runs().lock_chat_run(chat.id):
                        answer = agent.complete_chat(chat, task=str(task))
                        chat.meta.pop(IN_FLIGHT_RUN_KEY, None)
                        self.chat_store.save_assistant_reply(chat, answer)
                    self._send_json({"answer": answer, "chat_id": chat.id})
                    self._log_request("POST", payload, 200, started)
                    return
                prompt = _require_str(payload, "prompt")
                task = payload.get("task", "general")
                workspace = payload.get("workspace")
                agent = self.agent
                if workspace:
                    agent = make_chat_agent(Path(str(workspace)), self.model_service)
                answer = agent.chat(prompt, task=str(task))
                self._send_json({"answer": answer})
                self._log_request("POST", payload, 200, started)
                return
            if self.path.startswith("/providers/") and self.path.endswith("/test"):
                from codeagents.core.runtime.providers import probe_provider

                provider_id = self.path[len("/providers/"):-len("/test")].strip("/")
                try:
                    result = probe_provider(load_app_config(), provider_id)
                except KeyError:
                    self._send_json({"error": "unknown_provider"}, status=HTTPStatus.NOT_FOUND)
                    self._log_request("POST", payload, 404, started, error="unknown_provider")
                    return
                self._send_json(result)
                self._log_request("POST", payload, 200, started)
                return
            if self.path == "/chats":
                title = str(payload.get("title", "New chat"))
                meta = payload.get("meta", {})
                if not isinstance(meta, dict):
                    raise ValueError("meta must be an object")
                chat = self.chat_store.create(title=title, meta=meta)
                self._publish_chat_updated(chat)
                self._send_json({"chat": chat.model_dump(mode="json", exclude_none=True)})
                self._log_request("POST", payload, 200, started)
                return
            if self.path.startswith("/research/") and self.path.endswith("/cancel"):
                # Phase 2.B.4: POST /research/<chat>/<rid>/cancel.
                trimmed = self.path[len("/research/"):-len("/cancel")].strip("/").split("/")
                if len(trimmed) == 2 and all(trimmed):
                    chat_id, report_id = trimmed
                    validate_chat_id(chat_id)
                    from codeagents.stores.chat import default_chats_dir
                    from codeagents.stores.research import ResearchStore

                    rstore = ResearchStore(default_chats_dir())
                    try:
                        rep = rstore.set_status(chat_id, report_id, "cancelled")
                    except FileNotFoundError:
                        self.send_error(HTTPStatus.NOT_FOUND, "report not found")
                        return
                    self._send_json({"report": rep.to_dict()})
                    self._log_request("POST", payload, 200, started)
                    return
            if self.path.startswith("/plans/") and self.path.endswith("/reject"):
                plan_id = self.path[len("/plans/"):-len("/reject")].strip("/")
                if not plan_id:
                    raise ValueError("Missing plan id in path")
                try:
                    plan = self.plan_store.reject(plan_id)
                except PlanNotFoundError:
                    self._send_json({"error": "plan_not_found"}, status=HTTPStatus.NOT_FOUND)
                    self._log_request("POST", payload, 404, started, error="plan_not_found")
                    return
                self._send_json({"plan": plan.to_dict()})
                self._log_request("POST", payload, 200, started)
                return
            if self.path == "/chats/save":
                chat = Chat.model_validate(payload["chat"])
                with self._runs().lock_chat_run(chat.id):
                    chat.meta.pop(IN_FLIGHT_RUN_KEY, None)
                    self.chat_store.save(chat)
                self._send_json({"chat": chat.model_dump(mode="json", exclude_none=True)})
                self._log_request("POST", payload, 200, started)
                return
            if self.path.startswith("/chats/") and self.path.endswith("/title"):
                chat_id = self.path[len("/chats/"):-len("/title")].strip("/")
                if not chat_id:
                    raise ValueError("Missing chat id in path")
                prompt = _require_str(payload, "prompt")
                model_name = payload.get("model")
                # A voice message is titled by what was said, not "Voice message".
                chat = self.chat_store.load(chat_id)
                prompt = _title_source(chat) or prompt
                last_run = chat.meta.get("last_run")
                if isinstance(last_run, dict) and last_run.get("status") in {"cancelled", "error"}:
                    # Naming an interrupted chat must not start another inference request.
                    title = _normalize_title(prompt[:500]) or "New chat"
                else:
                    title = self._generate_chat_title(
                        prompt,
                        model_name if isinstance(model_name, str) else None,
                    )
                patched = self.chat_store.update_meta(chat_id, title=title)
                self._publish_chat_updated(patched)
                self._send_json({
                    "title": title,
                    "chat": patched.model_dump(mode="json", exclude_none=True),
                })
                self._log_request("POST", payload, 200, started)
                return
            if self.path == "/inference/chat":
                request = InferenceRequest.model_validate(payload)
                response = self.model_service.infer(request)
                self._send_json(response.model_dump(mode="json", exclude_none=True))
                self._log_request("POST", payload, 200, started)
                return
            if self.path == "/inference/batch":
                request = BatchInferenceRequest.model_validate(payload)
                response = self.model_service.batch(request)
                self._send_json(response.model_dump(mode="json", exclude_none=True))
                self._log_request("POST", payload, 200, started)
                return
            if self.path == "/inference/stop":
                key = _require_str(payload, "model")
                self._respond(self.model_service.stop(key))
                return
            if self.path == "/inference/start":
                key = _require_str(payload, "model")
                try:
                    result = self.model_service.start(key)
                except ModelPortConflict as exc:
                    self._respond_error(HTTPStatus.CONFLICT, str(exc))
                    return
                self._send_json(result)
                self._log_request("POST", payload, 200, started)
                return
            if self.path == "/inference/download":
                key = _require_str(payload, "model")
                # Weights always land in the default weights dir: a caller-chosen
                # output_dir turned this endpoint into "write any URL to any path".
                self._send_json(self.model_service.download(key))
                self._log_request("POST", payload, 200, started)
                return
            if self.path == "/inference/register":
                model = RegisteredModel.from_raw(_require_str(payload, "key"), payload)
                registered = self.model_service.register_model(model)
                self._send_json(registered.__dict__)
                self._log_request("POST", payload, 200, started)
                return
            if self.path == "/chat/stream":
                if "chat" not in payload:
                    raise ValueError("Missing 'chat' field")
                chat = Chat.model_validate(payload["chat"])
                if "mode" in payload:
                    chat = chat.model_copy(
                        update={"meta": {**chat.meta, "mode": normalize_mode(payload["mode"])}}
                    )
                task = payload.get("task", "general")
                # Workspace precedence: explicit request → the chat's own
                # workspace → the folder the server was started with (the one
                # pinned in the app via `serve --workspace`).
                workspace = (
                    payload.get("workspace")
                    or (chat.meta or {}).get("workspace")
                    or str(self.agent.workspace.root)
                )
                # A chat runs at most one turn at a time, whichever API
                # started it.
                if chat.id and self._runs().is_active(chat.id):
                    self._respond_error(HTTPStatus.CONFLICT, "busy")
                    return
                with self._runs().lock_chat_run(chat.id):
                    agent = self._runs().agent_pool.get(Path(str(workspace)), chat.id)
                    self._stream_ndjson(agent, chat, str(task))
                self._log_request("POST", payload, 200, started)
                return
            if self.path == "/chat/upload":
                raw_b64 = _take_base64(payload)
                filename = _require_str(payload, "filename")
                if not isinstance(raw_b64, str):
                    raise ValueError("content_base64 must be a string")
                sub = str(payload.get("subdir", "uploads"))
                chat_id = payload.get("chat_id")
                if chat_id is not None and not isinstance(chat_id, str):
                    raise ValueError("chat_id must be a string")
                # With a chat id the file lands where that chat's runs work
                # (its project's root), not in the server's pinned workspace.
                ws = (
                    self._runs().workspace_for_chat(chat_id)
                    if chat_id
                    else self.agent.workspace.root
                )
                out = save_chat_base64_upload(
                    ws,
                    filename=filename,
                    content_base64=raw_b64,
                    subdir=sub,
                )
                self._send_json(out)
                self._log_request("POST", payload, 200, started)
                return
            if self.path == "/chat/confirm":
                from codeagents.core.routing import decision_status, submit_confirmation

                decision_id = _require_str(payload, "decision_id")
                approved = payload.get("approved") is True
                remember = bool(payload.get("remember", False))
                pattern = payload.get("remember_pattern")
                delivered = submit_confirmation(
                    decision_id,
                    approved,
                    remember=remember,
                    remember_pattern=pattern if isinstance(pattern, str) else None,
                )
                status = "answered" if delivered else decision_status(decision_id)
                if status in ("cancelled", "expired"):
                    # The run stopped (or gave up waiting) while the prompt
                    # showed: the answer can no longer take effect.
                    message = (
                        "The run was stopped before this approval was answered."
                        if status == "cancelled"
                        else "This approval expired and was rejected."
                    )
                    self._send_json(
                        {"error": "decision_closed", "status": status, "message": message},
                        status=HTTPStatus.GONE,
                    )
                    self._log_request("POST", payload, 410, started, error=f"decision_{status}")
                    return
                if status is None:
                    self._send_json(
                        {
                            "error": "decision_not_found",
                            "message": "No such approval prompt (or the server restarted).",
                        },
                        status=HTTPStatus.NOT_FOUND,
                    )
                    self._log_request("POST", payload, 404, started, error="decision_not_found")
                    return
                # Delivered, or already answered (e.g. from another window).
                self._send_json({"delivered": delivered})
                self._log_request("POST", payload, 200, started)
                return
            if self.path == "/tool":
                name = _require_str(payload, "name")
                arguments = payload.get("arguments", {})
                if not isinstance(arguments, dict):
                    raise ValueError("arguments must be an object")
                if "mode" in payload:
                    from codeagents.core.modes import allowed_permissions_for

                    mode = normalize_mode(payload["mode"])
                    allowed = allowed_permissions_for(mode)
                    remote = self.agent.tools.remote_tools(
                        mode=mode, permissions=allowed, name=name,
                    ) if name.startswith("mcp__") else {}
                    specs = self.agent._agent_tools_as_specs(
                        mode=mode, allowed_permissions=allowed, mcp_snapshot=remote,
                    )
                    if not any(spec.name == name for spec in specs):
                        self._respond_error(HTTPStatus.FORBIDDEN, f"{name} is unavailable in {mode}")
                        return
                result = self.agent.call_tool(name, arguments)
                self._send_json(
                    {
                        "tool": result.tool_name,
                        "confirmation_required": result.confirmation_required,
                        "result": result.result,
                    }
                )
                self._log_request("POST", payload, 200, started)
                return
            if self.path == "/index/refresh":
                worker = getattr(type(self), "index_worker", None)
                if worker is None:
                    self._send_json({"refreshed": False, "reason": "no_worker"})
                    self._log_request("POST", payload, 200, started)
                    return
                worker.request_refresh()
                self._send_json({"refreshed": True, "status": worker.status()})
                self._log_request("POST", payload, 200, started)
                return
            if self.path == "/index":
                path = Path(str(payload.get("path", self.agent.workspace.root)))
                embeddings = bool(payload.get("embeddings", False))
                config = load_app_config()
                embedding_error = None
                try:
                    index = build_index(
                        path,
                        embeddings=embeddings,
                        embedding_client=self.agent.runtime if embeddings else None,
                        embedding_model=config.runtime.embedding_model if embeddings else None,
                    )
                except RuntimeErrorWithHint as exc:
                    if not embeddings:
                        raise
                    embedding_error = str(exc)
                    index = build_index(path)
                response = json.loads(index.to_json())
                response["summary"] = index_summary(Path(index.root))
                if embedding_error:
                    response["embedding_error"] = embedding_error
                self._send_json(response)
                self._log_request("POST", payload, 200, started)
                return
            if self.path == "/search":
                query = _require_str(payload, "query")
                workspace = Path(str(payload.get("workspace", self.agent.workspace.root)))
                semantic = bool(payload.get("semantic", False))
                limit = int(payload.get("limit", 10))
                config = load_app_config()
                semantic_error = None
                try:
                    results = search_index(
                        workspace,
                        query,
                        semantic=semantic,
                        embedding_client=self.agent.runtime if semantic else None,
                        embedding_model=config.runtime.embedding_model if semantic else None,
                        limit=limit,
                    )
                except RuntimeErrorWithHint as exc:
                    if not semantic:
                        raise
                    semantic_error = str(exc)
                    results = search_index(workspace, query, semantic=False, limit=limit)
                response = {"results": [result.__dict__ for result in results]}
                if semantic_error:
                    response["semantic_error"] = semantic_error
                self._send_json(response)
                self._log_request("POST", payload, 200, started)
                return
            self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)
            self._log_request("POST", payload, 404, started, error="not_found")
        except (ChatNotFoundError, ProjectNotFoundError) as exc:
            self._respond_error(HTTPStatus.NOT_FOUND, str(exc))
        except ChatBusyError:
            self._respond_error(HTTPStatus.CONFLICT, "busy")
        except RuntimeModelBusy as exc:
            self._respond_coded(HTTPStatus.CONFLICT, "model_busy", str(exc))
        except RuntimeErrorWithHint as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_GATEWAY)
            self._log_request("POST", payload, 502, started, error=str(exc))
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            self._log_request("POST", payload, 400, started, error=str(exc))

    def do_PATCH(self) -> None:
        if self._reject_untrusted_request():
            return
        from codeagents.surfaces.http.router import dispatch

        started = time.perf_counter()
        self._req_started = started
        payload: dict[str, Any] = {}
        self._payload = payload
        try:
            payload = self._read_json()
            self._payload = payload
            if dispatch(self, self._PATCH_ROUTES, "PATCH", self.path):
                return
            if self.path.startswith("/chats/"):
                chat_id = self.path.removeprefix("/chats/").strip("/")
                if not chat_id:
                    raise ValueError("Missing chat id in path")
                title = payload.get("title")
                meta = payload.get("meta")
                if title is not None and not isinstance(title, str):
                    raise ValueError("title must be a string")
                if meta is not None and not isinstance(meta, dict):
                    raise ValueError("meta must be an object")
                chat = self.chat_store.update_meta(
                    chat_id,
                    title=title if isinstance(title, str) else None,
                    meta=meta if isinstance(meta, dict) else None,
                )
                self._publish_chat_updated(chat)
                self._send_json({"chat": chat.model_dump(mode="json", exclude_none=True)})
                self._log_request("PATCH", payload, 200, started)
                return
            self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)
            self._log_request("PATCH", payload, 404, started, error="not_found")
        except ProjectNotFoundError as exc:
            self._respond_error(HTTPStatus.NOT_FOUND, str(exc))
        except FileNotFoundError as exc:
            self._send_json({"error": str(exc) or "chat_not_found"}, status=HTTPStatus.NOT_FOUND)
            self._log_request("PATCH", payload, 404, started, error=str(exc))
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            self._log_request("PATCH", payload, 400, started, error=str(exc))

    def do_DELETE(self) -> None:
        if self._reject_untrusted_request():
            return
        from codeagents.surfaces.http.router import dispatch

        started = time.perf_counter()
        self._req_started = started
        self._payload = {}
        try:
            if dispatch(self, self._DELETE_ROUTES, "DELETE", self.path):
                return
            if self.path.startswith("/plans/"):
                plan_id = self.path.removeprefix("/plans/").strip("/")
                if not plan_id:
                    raise ValueError("Missing plan id in path")
                removed = self.plan_store.delete(plan_id)
                if not removed:
                    self._send_json({"error": "plan_not_found"}, status=HTTPStatus.NOT_FOUND)
                    self._log_request("DELETE", {}, 404, started, error="plan_not_found")
                    return
                self._send_json({"deleted": plan_id})
                self._log_request("DELETE", {}, 200, started)
                return
            if self.path.startswith("/chats/"):
                chat_id = self.path.removeprefix("/chats/").strip("/")
                if not chat_id:
                    raise ValueError("Missing chat id in path")
                # Stop a run first; its final flush skips deleted chats.
                self._runs().cancel(validate_chat_id(chat_id), discard_queue=True)
                kill_chat_processes(chat_id)
                workspaces = self._chat_workspaces(chat_id)  # needs the chat's meta
                removed = self.chat_store.delete(chat_id)
                if not removed:
                    self._send_json({"error": "chat_not_found"}, status=HTTPStatus.NOT_FOUND)
                    self._log_request("DELETE", {}, 404, started, error="chat_not_found")
                    return
                for root in workspaces:
                    delete_spill_dir(root, chat_id)
                self._send_json({"deleted": chat_id})
                self._log_request("DELETE", {}, 200, started)
                return
            self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)
            self._log_request("DELETE", {}, 404, started, error="not_found")
        except ProjectNotFoundError as exc:
            self._respond_error(HTTPStatus.NOT_FOUND, str(exc))
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            self._log_request("DELETE", {}, 400, started, error=str(exc))

    def _generate_chat_title(self, prompt: str, model_name: str | None = None) -> str:
        """Ask the chat's active model for a short 3-5 word title.

        Bypasses the agent's tool-loop and turns reasoning off via
        ``reasoning_effort=none`` (Ollama OpenAI-compat) so naming stays
        cheap even on thinking models. If the call fails, falls back to a
        truncated version of the user prompt so the GUI never blocks.
        """
        from codeagents.core.schemas import (
            Chat as _Chat,
            SystemMessage,
            TextContent,
            UserMessage,
        )

        system_text = (
            "You generate ultra-short chat titles. "
            "Reply with a single line of 3 to 5 words in the user's language. "
            "No quotes, no trailing punctuation, no markdown. Title-case it. "
            "Do not think out loud; output only the title."
        )
        user_text = prompt.strip()[:500]
        title_chat = _Chat(
            messages=[
                SystemMessage(index=0, content=[TextContent(text=system_text)]),
                UserMessage(index=1, content=[TextContent(text=user_text)]),
            ],
            meta={"task": "general", "mode": "ask"},
        )
        answer = ""
        try:
            profile = self._title_profile(model_name)
            answer = self.agent.runtime.chat(
                model=profile,
                chat=title_chat,
                reasoning_effort="none",
            )
        except Exception:
            answer = ""
        title = _normalize_title(answer) or _normalize_title(user_text) or "New chat"
        return title

    def _title_profile(self, model_name: str | None) -> Any:
        """The model the GUI is using; on "auto" (or none) the small
        ``titles`` profile, if configured and installed. ``for_task`` builds
        an ad-hoc profile for any installed Ollama model name."""
        from codeagents.core.runtime.router import AUTO_ALIASES

        router = self.agent.router
        config = getattr(self.agent, "config", None)
        auto = not model_name or model_name.strip().lower() in AUTO_ALIASES
        if auto and "titles" in (getattr(config, "models", None) or {}) and hasattr(router, "route"):
            return router.route("titles").profile
        return router.for_task(model_name or "general")

    def log_message(self, format: str, *args: Any) -> None:
        # Keep stdout useful for API responses and explicit logs.
        return

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        value = json.loads(raw or "{}")
        if not isinstance(value, dict):
            raise ValueError("Request body must be a JSON object")
        return value

    def _stream_ndjson(self, agent: AgentCore, chat: Chat, task: str) -> None:
        self.protocol_version = "HTTP/1.1"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        # Persist the chat incrementally during long agent turns so users
        # don't lose work if the client disconnects, the daemon crashes, or
        # the agent times out: after every "boundary" event (tool_result,
        # tool_call, notice, done, error) and every FLUSH_INTERVAL seconds
        # while tokens stream. ``log`` folds token runs so each flush is
        # cheap even on very long generations.
        log: list[dict[str, Any]] = []
        last_flush = time.monotonic()

        def _try_persist(*, final: bool = False) -> None:
            try:
                saved, new_messages = persist_client_chat(
                    self.chat_store, chat, log, agent=agent
                )
            except Exception:
                # Persistence must never break the live stream.
                return
            if final and saved is not None:
                index_new_messages_async(saved, new_messages)
                self._publish_chat_updated(saved)

        def current_capture() -> ActivationCapture:
            if chat.id:
                try:
                    return ActivationCapture.from_meta(self.chat_store.load(chat.id).meta)
                except ChatNotFoundError:
                    pass
            return ActivationCapture.from_meta(chat.meta)

        capture = read_activation_capture.set(current_capture)
        stream = agent.complete_chat_stream(chat, task=task)
        try:
            for event in stream:
                row = stream_event_to_json(event)
                append_compact(log, row)
                line = json.dumps(row, ensure_ascii=False) + "\n"
                try:
                    self.wfile.write(line.encode("utf-8"))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    # Client went away — persist what we have. (Clients that
                    # need turns to outlive the connection use the v2
                    # ``POST /chats/{id}/messages`` runs instead.)
                    _try_persist(final=True)
                    return

                etype = row.get("type")
                now = time.monotonic()
                if etype in BOUNDARY_TYPES or (now - last_flush) >= FLUSH_INTERVAL:
                    _try_persist()
                    last_flush = now
        except Exception as exc:
            err = json.dumps(
                stream_event_to_json(StreamErrorEvent(message=str(exc))),
                ensure_ascii=False,
            ) + "\n"
            try:
                self.wfile.write(err.encode("utf-8"))
                self.wfile.flush()
            except Exception:
                pass
        finally:
            # A client that went away mid-run leaves the agent suspended at
            # its last event (maybe an approval prompt): end it now.
            try:
                stream.close()
            except Exception:
                pass
            read_activation_capture.reset(capture)
        _try_persist(final=True)

    def _stream_metrics_ndjson(self, started: float) -> None:
        """NDJSON stream for ``GET /metrics/stream`` — one snapshot per second.

        Writes are best-effort: any pipe error breaks the loop cleanly so the
        connection slot is freed.
        """

        from codeagents.observability.metrics_sampler import get_global_sampler, stream_snapshots

        sampler = get_global_sampler(
            jsonl_path=self.agent.workspace.root / ".codeagents" / "metrics.jsonl"
        )
        stop = threading.Event()
        self.protocol_version = "HTTP/1.1"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            for snap in stream_snapshots(sampler, stop=stop):
                line = json.dumps(snap, ensure_ascii=False) + "\n"
                try:
                    self.wfile.write(line.encode("utf-8"))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    break
        finally:
            stop.set()
        self._log_request("GET", {}, 200, started)

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _log_request(
        self,
        method: str,
        payload: dict[str, Any],
        status: int,
        started: float,
        *,
        error: str | None = None,
    ) -> None:
        raw = payload.get("content_base64") if isinstance(payload, dict) else None
        if isinstance(raw, str) and not raw.startswith("<"):
            # Never log an uploaded file (base64 has no "<"; a stub from
            # _take_base64 does), whichever path logs the request.
            payload = {**payload, "content_base64": f"<{len(raw)} chars>"}
        self.request_logger.record(
            ServiceRequestLogEntry(
                service="codeagents-api",
                path=api_auth.redact_token(self.path),
                method=method,
                payload=payload,
                status=status,
                error=error,
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )
        )


# ── HTTP route tables ──────────────────────────────────────────────────
# Single source of truth for "where does <METHOD> <path> dispatch?". The
# router walks each list in order; the first matching route wins, and
# ``{param}`` segments are passed to the handler as keyword arguments.
# POST, PATCH and DELETE fall back to the inline if/elif chains in their
# ``do_*`` methods for the older endpoints.

from codeagents.surfaces.http.router import Route as _Route  # noqa: E402

AgentRequestHandler._GET_ROUTES = (  # type: ignore[attr-defined]
    _Route("GET", "_get_projects", path="/projects"),
    _Route("GET", "_get_project_chats", pattern="/projects/{project_id}/chats"),
    _Route("GET", "_get_sessions_stream", path="/sessions/stream"),
    _Route("GET", "_get_chat_events", pattern="/chats/{chat_id}/events"),
    _Route("GET", "_get_health", path="/health"),
    _Route("GET", "_get_version", path="/version"),
    _Route("GET", "_get_models", path="/models"),
    _Route("GET", "_get_models_reasoning", path="/models/reasoning"),
    _Route("GET", "_get_providers", path="/providers"),
    _Route("GET", "_get_tools", path="/tools"),
    _Route("GET", "_get_modes", path="/modes"),
    _Route("GET", "_get_inference_models", path="/inference/models"),
    _Route("GET", "_get_runtime_models", path="/runtime/models"),
    _Route("GET", "_get_inference_logs", path="/inference/logs"),
    _Route("GET", "_get_service_logs", path="/service/logs"),
    _Route("GET", "_get_metrics_resources", path="/metrics/resources"),
    _Route("GET", "_get_metrics_history", path="/metrics/history"),
    _Route("GET", "_get_metrics_stream", path="/metrics/stream"),
    _Route("GET", "_get_budget_preview", prefix="/budget/preview"),
    _Route("GET", "_get_research", prefix="/research/"),
    _Route("GET", "_get_chats_list", path="/chats"),
    _Route(
        "GET", "_get_chat_attachment", pattern="/chats/{chat_id}/attachments/{attachment_id}"
    ),
    _Route("GET", "_get_chat_one", pattern="/chats/{chat_id}"),
    _Route("GET", "_get_chat_activation_capture", pattern="/chats/{chat_id}/activation-capture"),
    _Route("GET", "_get_audio_models", path="/audio/models"),
    _Route("GET", "_get_plans_list", path="/plans"),
    _Route("GET", "_get_plan_one", prefix="/plans/"),
    _Route("GET", "_get_models_local", path="/models/local"),
    _Route("GET", "_get_chat_edits", pattern="/chats/{chat_id}/edits"),
    _Route("GET", "_get_chat_workspace_image", pattern="/chats/{chat_id}/workspace-image"),
    _Route("GET", "_get_chat_preview", pattern="/chats/{chat_id}/preview"),
    _Route("GET", "_get_preview_file", prefix=PREVIEW_PREFIX),
)

AgentRequestHandler._POST_ROUTES = (  # type: ignore[attr-defined]
    _Route("POST", "_post_projects", path="/projects"),
    _Route("POST", "_post_project_chats", pattern="/projects/{project_id}/chats"),
    _Route("POST", "_post_chat_messages", pattern="/chats/{chat_id}/messages"),
    _Route("POST", "_post_chat_message_rerun", pattern="/chats/{chat_id}/messages/{index}/rerun"),
    _Route("POST", "_post_chat_cancel", pattern="/chats/{chat_id}/cancel"),
    _Route("POST", "_post_chat_attachments", pattern="/chats/{chat_id}/attachments"),
    _Route("POST", "_post_audio_transcribe", path="/audio/transcribe"),
    _Route("POST", "_post_models_pull", path="/models/pull"),
    _Route("POST", "_post_models_delete", path="/models/delete"),
    _Route("POST", "_post_models_unload", path="/models/unload"),
    _Route("POST", "_post_runtime_context", path="/runtime/context"),
    _Route("POST", "_post_runtime_unload", path="/runtime/unload"),
    _Route("POST", "_post_chat_edit_accept", pattern="/chats/{chat_id}/edits/{edit_id}/accept"),
    _Route("POST", "_post_chat_edit_reject", pattern="/chats/{chat_id}/edits/{edit_id}/reject"),
)

AgentRequestHandler._PATCH_ROUTES = (  # type: ignore[attr-defined]
    _Route("PATCH", "_patch_run_permissions", pattern="/chats/{chat_id}/runs/{run_id}/permissions"),
    _Route("PATCH", "_patch_project", pattern="/projects/{project_id}"),
    _Route("PATCH", "_patch_chat_reasoning", pattern="/chats/{chat_id}/reasoning"),
    _Route("PATCH", "_patch_chat_activation_capture", pattern="/chats/{chat_id}/activation-capture"),
    _Route("PATCH", "_patch_chat_message", pattern="/chats/{chat_id}/messages/{index}"),
)

AgentRequestHandler._DELETE_ROUTES = (  # type: ignore[attr-defined]
    _Route("DELETE", "_delete_project", pattern="/projects/{project_id}"),
)

# News feed («Лента»); handlers live in .news_routes.
AgentRequestHandler._GET_ROUTES += (  # type: ignore[attr-defined]
    _Route("GET", "_get_news_status", path="/news/status"),
    _Route("GET", "_get_news_clusters", path="/news/clusters"),
    _Route("GET", "_get_news_digest", path="/news/digest"),
    _Route("GET", "_get_news_digests", path="/news/digests"),
    _Route("GET", "_get_news_watchlists", path="/news/watchlists"),
)
AgentRequestHandler._POST_ROUTES += (  # type: ignore[attr-defined]
    _Route("POST", "_post_news_watchlists", path="/news/watchlists"),
    _Route("POST", "_post_news_fetch", path="/news/fetch"),
    _Route("POST", "_post_news_digest", path="/news/digest"),
)
AgentRequestHandler._DELETE_ROUTES += (  # type: ignore[attr-defined]
    _Route("DELETE", "_delete_news_watchlist", pattern="/news/watchlists/{name}"),
)

# «Фоновые задачи»: scheduled jobs and agent background processes; handlers
# live in .background_api. ``/jobs/scheduler`` comes before ``/jobs/{name}``.
AgentRequestHandler._GET_ROUTES += (  # type: ignore[attr-defined]
    _Route("GET", "_get_jobs", path="/jobs"),
    _Route("GET", "_get_jobs_scheduler", path="/jobs/scheduler"),
    _Route("GET", "_get_job_log", pattern="/jobs/{name}/log"),
    _Route("GET", "_get_processes", path="/processes"),
    _Route("GET", "_get_process_log", pattern="/processes/{proc_id}/log"),
)
AgentRequestHandler._POST_ROUTES += (  # type: ignore[attr-defined]
    _Route("POST", "_post_jobs", path="/jobs"),
    _Route("POST", "_post_jobs_scheduler", path="/jobs/scheduler"),
    _Route("POST", "_post_job_run", pattern="/jobs/{name}/run"),
    _Route("POST", "_post_job_stop", pattern="/jobs/{name}/stop"),
    _Route("POST", "_post_process_kill", pattern="/processes/{proc_id}/kill"),
)
AgentRequestHandler._PATCH_ROUTES += (  # type: ignore[attr-defined]
    _Route("PATCH", "_patch_job", pattern="/jobs/{name}"),
)
AgentRequestHandler._DELETE_ROUTES += (  # type: ignore[attr-defined]
    _Route("DELETE", "_delete_job", pattern="/jobs/{name}"),
)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def prune_workspace_leftovers(roots: list[Path]) -> None:
    """Drop what chats leave behind in these workspaces: context spill dirs
    untouched for 14 days and logs of background processes finished 7 days
    ago. Best effort; run once at server start."""
    for root in dict.fromkeys(Path(r) for r in roots):
        for prune in (prune_spill_dirs, prune_process_logs):
            try:
                prune(root)
            except Exception:
                pass


def serve(
    *,
    host: str,
    port: int,
    workspace: Path,
    gui_dir: Path | None = None,
) -> None:
    service = LocalModelService()
    agent = make_chat_agent(workspace, service)

    class Handler(AgentRequestHandler):
        pass

    Handler.agent = agent
    Handler.model_service = service
    # Single global library — shared between TUI / GUI / SDK regardless of
    # the agent's workspace. Override via ``CODEAGENTS_CHATS_DIR`` env var.
    Handler.chat_store = ChatStore.global_default()
    Handler.plan_store = PlanStore.global_default()
    Handler.request_logger = ServiceRequestLogger()
    Handler.allowed_cors_origins = cors_origins_from_env()
    Handler.api_token = api_auth.server_token()
    # Sessions API v2: projects.json sits next to the chat library; the run
    # manager owns background agent runs and is exposed to the agents'
    # inter-session tools through the process-global session host hook.
    Handler.project_store = ProjectStore.global_default()
    Handler.run_manager = RunManager(
        chat_store=Handler.chat_store,
        default_workspace=agent.workspace.root,
        projects=Handler.project_store,
        agent_pool=AgentPool(factory=lambda path: make_chat_agent(path, service)),
    )
    set_session_host(Handler.run_manager)
    leftover_roots = [agent.workspace.root]
    try:
        leftover_roots += [Path(p.root) for p in Handler.project_store.list()]
    except Exception:
        pass
    threading.Thread(
        target=prune_workspace_leftovers, args=(leftover_roots,), name="prune", daemon=True
    ).start()
    gui_path: Path | None = gui_dir
    if gui_path is None and os.environ.get("CODEAGENTS_GUI_DIR"):
        gui_path = Path(os.environ["CODEAGENTS_GUI_DIR"])
    if gui_path is not None:
        gui_path = gui_path.expanduser().resolve()
        if not gui_path.is_dir():
            print(f"Warning: --gui-dir is not a directory, ignoring: {gui_path}")
            gui_path = None
        elif not (gui_path / "index.html").is_file():
            print(f"Warning: no index.html in GUI dir, ignoring: {gui_path}")
            gui_path = None
    Handler.gui_static_dir = gui_path

    try:
        from codeagents.core.budget.params import ensure_for_models, PARAMS_DIR

        registry_names = [m.runtime_model for m in Handler.model_service.list_models()]
        ollama_names: list[str] = []
        try:
            ollama_names = list(Handler.model_service.runtime.list_models())
        except Exception:
            pass
        ensure_for_models(registry_names + ollama_names)
        print(f"Model params dir: {PARAMS_DIR}")
    except Exception as exc:
        print(f"Warning: failed to ensure model param files: {exc}")
    try:
        from codeagents.observability.metrics_sampler import get_global_sampler

        get_global_sampler(
            jsonl_path=workspace / ".codeagents" / "metrics.jsonl"
        )
    except Exception as exc:
        print(f"Warning: metrics sampler did not start: {exc}")
    server = ReusableThreadingHTTPServer((host, port), Handler)
    index_worker = None
    try:
        from codeagents.rag.background_worker import WorkspaceIndexWorker

        index_worker = WorkspaceIndexWorker(workspace=workspace)
        index_worker.start()
        Handler.index_worker = index_worker  # type: ignore[attr-defined]
    except Exception as exc:
        print(f"Warning: background indexer did not start: {exc}")
    print(f"CodeAgents API listening on http://{host}:{port}")
    if host.strip().lower() in _WILDCARD_HOSTS:
        print(
            "Note: requests are accepted only for Host localhost/127.0.0.1/[::1]; add the "
            "LAN names or IPs clients use to CODEAGENTS_ALLOWED_HOSTS (comma-separated)."
        )
    print(f"Workspace: {agent.workspace.root}")
    if Handler.api_token is None:
        print(f"Warning: API token check is OFF ({api_auth.DISABLED_ENV}=1).")
    else:
        source = (
            f"${api_auth.TOKEN_ENV}"
            if os.environ.get(api_auth.TOKEN_ENV, "").strip()
            else str(api_auth.token_path())
        )
        print(
            f"API token: {source} (send 'Authorization: Bearer <token>'; "
            "/health and /ui/ need none)"
        )
    if gui_path is not None:
        print(f"Web UI: http://{host}:{port}/ui/")

    def stop(signum: int, _frame: Any) -> None:
        print(f"\nReceived signal {signum}; shutting down CodeAgents API...")
        Handler.run_manager.begin_shutdown()
        threading.Thread(target=server.shutdown, daemon=True).start()

    previous_sigint = signal.signal(signal.SIGINT, stop)
    previous_sigterm = signal.signal(signal.SIGTERM, stop)
    try:
        server.serve_forever()
    finally:
        from codeagents.surfaces.mcp.bridge import close_mcp_host

        if index_worker is not None:
            index_worker.stop()
        Handler.model_service.close()
        # Release MCP waiters and stdio children before waiting on active runs.
        close_mcp_host()
        # Cancel in-flight runs so their final flush lands on disk.
        Handler.run_manager.shutdown(timeout=3.0)
        kill_all_processes()
        set_session_host(None)
        server.server_close()
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)
        print("CodeAgents API stopped.")


def _take_base64(payload: dict[str, Any]) -> Any:
    """Return ``content_base64``, replacing it in the request payload (which
    gets logged, also on errors) with a size stub."""
    raw = payload.get("content_base64")
    if isinstance(raw, str):
        payload["content_base64"] = f"<{len(raw)} chars>"
    return raw


def _byte_range(data: bytes, header: str | None) -> tuple[HTTPStatus, bytes, str | None]:
    """Honour a single ``Range: bytes=a-b`` request (media players need it)."""
    size = len(data)
    if not header or not header.startswith("bytes=") or "," in header or not size:
        return HTTPStatus.OK, data, None
    start_raw, _, end_raw = header[len("bytes="):].strip().partition("-")
    try:
        if start_raw:
            start = int(start_raw)
            end = int(end_raw) if end_raw else size - 1
        else:  # suffix range: the last N bytes
            start = max(0, size - int(end_raw))
            end = size - 1
    except ValueError:
        return HTTPStatus.OK, data, None
    end = min(end, size - 1)
    if start > end or start >= size:
        return HTTPStatus.OK, data, None
    return HTTPStatus.PARTIAL_CONTENT, data[start : end + 1], f"bytes {start}-{end}/{size}"


def _require_str(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing required string field: {key}")
    return value


def _title_source(chat: Chat) -> str:
    """Typed text plus transcripts of the chat's first user message when it
    carries a transcribed recording; "" otherwise (the client's prompt is
    used then)."""
    from codeagents.core.schemas import AudioContent, TextContent, UserMessage

    first = next((m for m in chat.messages if isinstance(m, UserMessage)), None)
    if first is None:
        return ""
    texts = [c.text for c in first.content if isinstance(c, TextContent) and c.text.strip()]
    spoken = [
        c.audio for c in first.content if isinstance(c, AudioContent) and c.path and c.audio.strip()
    ]
    return "\n".join([*texts, *spoken]).strip() if spoken else ""


def _normalize_title(raw: str) -> str:
    """Normalize a model-produced chat title: first non-empty line, max 5 words."""
    if not raw:
        return ""
    line = ""
    for candidate in raw.splitlines():
        candidate = candidate.strip().strip("\"'`*_#-").strip()
        if candidate:
            line = candidate
            break
    if not line:
        return ""
    while line and line[-1] in ".,;:!?…":
        line = line[:-1].rstrip()
    words = line.split()
    if len(words) > 5:
        words = words[:5]
    return " ".join(words)
