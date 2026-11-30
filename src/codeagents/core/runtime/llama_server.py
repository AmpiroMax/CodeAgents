"""Lifetime of the optional llama-server child of the local inference API."""

from __future__ import annotations

import http.client
import json
import re
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import psutil

from codeagents.core.config import PROJECT_ROOT, ModelProfile, ProviderConfig
from codeagents.core.runtime.model_manager import manifest_url, ollama_models_dir
from codeagents.core.runtime.model_usage import RequestModel, model_unload
from codeagents.core.runtime.providers.base import RuntimeErrorWithHint


class ModelPortConflict(ValueError):
    pass


def _blob(root: Path, digest: str) -> Path:
    if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("Invalid digest in local model manifest")
    return root / "blobs" / digest.replace(":", "-")


def _manifest(path: Path) -> dict[str, Any]:
    # Descriptors are small. A bad digest can point at multi-GB weights.
    with path.open("rb") as handle:
        raw = handle.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError(f"Oversized model manifest: {path}")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid model manifest: {path}")
    return data


def local_gguf(name: str, weights_path: str = "") -> Path:
    """Resolve the text-model layer only. Ollama manifests may also contain a projector."""
    try:
        if weights_path:
            path = Path(weights_path).expanduser()
        else:
            url = manifest_url(name)
            if not url or any(part in {"", ".", ".."} for part in name.split("/")):
                raise ValueError(f"Invalid Ollama model reference: {name}")
            ref = urlsplit(url)
            repo, tag = ref.path.removeprefix("/v2/").rsplit("/manifests/", 1)
            parts = [*repo.split("/"), tag]
            if any(not re.fullmatch(r"[\w-][\w.-]*", part) for part in parts):
                raise ValueError(f"Invalid local model reference: {name}")
            root = ollama_models_dir()
            manifest = root.joinpath("manifests", ref.netloc, *parts)
            layers = _manifest(manifest)["layers"]
            # Multi-runner tags can expose the GGML conversion at top level.
            # Prefer the locally cached llama.cpp build designated by the index.
            for layer in layers:
                if layer["mediaType"] == "application/vnd.ollama.manifest.list.v2+json":
                    index = _manifest(_blob(root, layer["digest"]))
                    matches = [m for m in index["manifests"] if m.get("runner") == "llamacpp"
                               and m.get("format") == "gguf"]
                    if len(matches) > 1:
                        raise ValueError(f"Ambiguous llama.cpp manifests in {manifest}")
                    if matches:
                        layers = _manifest(_blob(root, matches[0]["digest"]))["layers"]
                    break
            digests = [layer["digest"] for layer in layers
                       if layer["mediaType"] == "application/vnd.ollama.image.model"]
            if len(digests) != 1:
                raise ValueError(f"Expected one GGUF weights layer in {manifest}")
            path = _blob(root, digests[0])
        if not path.is_file():
            raise ValueError(f"Missing local weights: {path}")
        with path.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError(f"Expected a GGUF model: {path}")
    except (OSError, TypeError, KeyError) as exc:
        raise ValueError(f"Cannot read local GGUF for {name}: {exc}") from exc
    return path.resolve()


class ManagedLlamaServer:
    """Serialise starts. Shutdown interrupts readiness waits and reaps only our Popen."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._closing = threading.Event()
        self._child: subprocess.Popen | None = None
        self._owner: tuple[str, str, str] | None = None

    def start(self, provider: ProviderConfig, profile: ModelProfile, weights: Path,
              *, model_key: str | None = None) -> dict[str, Any]:
        owner = (provider.id, provider.base_url, model_key or profile.key)
        url = urlsplit(provider.base_url)
        host = url.hostname
        if (provider.locality != "local" or url.scheme != "http"
                or host not in {"localhost", "127.0.0.1", "::1"}
                or url.username is not None or url.query or url.fragment
                or url.path.rstrip("/") != "/v1"):
            raise ValueError("Managed llama.cpp requires a loopback http://host:port/v1 provider")
        port = url.port if url.port is not None else 80
        if not port or profile.context_tokens < 1:
            raise ValueError("llama.cpp requires a positive port and per-slot context")
        host = "127.0.0.1" if host == "localhost" else host
        command = [
            str(Path(profile.llama_server.binary).expanduser()), "-m", str(weights), "--host", host, "--port", str(port),
            "--alias", profile.name, "-np", "2", "-c", str(2 * profile.context_tokens),
            "-cb", "--jinja", "--reasoning", "on", "--offline", "--no-ui", "--no-mmproj",
            "--cache-ram", "0", "--context-shift", "-n", "-1",
        ]
        if profile.llama_server.mtp_draft_tokens:
            command.extend([
                "--flash-attn", "on", "--spec-type", "draft-mtp",
                "--spec-draft-n-max", str(profile.llama_server.mtp_draft_tokens),
                "--spec-draft-p-min", str(profile.llama_server.mtp_min_probability),
            ])
        template = provider.quirks.get("chat_templates", {}).get(profile.key)
        if profile.key in provider.quirks.get("special_token_output", ()):
            command.append("--special")
        if template is not None:
            if not isinstance(template, str) or not re.fullmatch(r"[\w-]+\.jinja", template):
                raise ValueError("Expected a Jinja filename from registry/chat_templates")
            template_path = PROJECT_ROOT / "registry" / "chat_templates" / template
            if not template_path.is_file():
                raise ValueError(f"Missing llama.cpp chat template: {template_path}")
            command.extend(["--chat-template-file", str(template_path)])
        with self._lock:
            if self._closing.is_set():
                raise RuntimeErrorWithHint("The inference service is shutting down")
            if self._child is not None and self._child.poll() is None:
                if self._owner != owner or self._child.args != command:
                    raise ModelPortConflict("Another managed llama.cpp model is already running")
                return {"started": True, "already_running": True, "pid": self._child.pid}
            family = socket.AF_INET6 if host == "::1" else socket.AF_INET
            with socket.socket(family) as check:
                check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try:
                    check.bind((host, port))
                except OSError as exc:
                    raise ModelPortConflict(f"Cannot bind llama.cpp to {host}:{port}: {exc}") from exc
            try:
                # Inherit the backend's process group, including ca-services' forced shutdown.
                self._child = subprocess.Popen(command, stdin=subprocess.DEVNULL)
            except OSError as exc:
                raise RuntimeErrorWithHint(f"Cannot start llama-server: {exc}") from exc
            try:
                deadline = time.monotonic() + 90
                while not self._closing.is_set() and time.monotonic() < deadline:
                    if self._child.poll() is not None:
                        raise RuntimeErrorWithHint(f"llama-server exited with code {self._child.returncode}")
                    conn = http.client.HTTPConnection(host, port, timeout=0.5)
                    try:
                        conn.request("GET", "/health")
                        if conn.getresponse().status == 200 and self._child.poll() is None:
                            # A foreign listener could win the race after the bind check.
                            proc = psutil.Process(self._child.pid)
                            connections = getattr(proc, "net_connections", None) or proc.connections
                            if not any(c.status == psutil.CONN_LISTEN and c.laddr.port == port
                                       for c in connections(kind="tcp")):
                                raise ModelPortConflict(f"Another process serves {host}:{port}")
                            self._owner = owner
                            return {"started": True, "pid": self._child.pid, "command": command}
                    except psutil.Error as exc:
                        raise RuntimeErrorWithHint(f"Cannot verify llama-server listener: {exc}") from exc
                    except (OSError, http.client.HTTPException):
                        pass
                    finally:
                        conn.close()
                    self._closing.wait(0.1)
                raise RuntimeErrorWithHint("llama-server startup timed out or was cancelled")
            except BaseException:
                self._stop_child()
                raise

    def _stop_child(self) -> None:
        child = self._child
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=1)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        self._child = None
        self._owner = None

    def active_models(self, *, wait: bool = True) -> dict[tuple[str, str], str]:
        """Snapshot keyed by provider id and endpoint, including its configured port."""
        if not self._lock.acquire(blocking=wait):
            return {}
        try:
            if self._owner is None or self._child is None or self._child.poll() is not None:
                return {}
            provider_id, endpoint, key = self._owner
            return {(provider_id, endpoint): key}
        finally:
            self._lock.release()

    def stop(self, provider: ProviderConfig, model_key: str, *, before_stop: Callable[[], None] | None = None) -> bool:
        with self._lock:
            if self._owner != (provider.id, provider.base_url, model_key):
                return False
            with model_unload(RequestModel(provider, "llama.cpp", model_key), whole_endpoint=True):
                running = self._child is not None and self._child.poll() is None
                if running and before_stop is not None:
                    before_stop()
                self._stop_child()
                return running

    def close(self) -> None:
        self._closing.set()
        with self._lock:
            self._stop_child()
