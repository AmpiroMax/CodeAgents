"""What a night ran on: Ollama version, model digests, harness commit.

Recorded in ``environment.json`` next to the results so that a regression can
be told apart from "the model or Ollama changed under us" (the 2026-10-10 runs
straddled an Ollama 0.32.5 → 0.40.2 upgrade).
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
import urllib.request
from typing import Any, Iterable

from codeagents.core.config import PROJECT_ROOT

DEFAULT_OLLAMA = "http://127.0.0.1:11434"


def is_fake_model(model: str) -> bool:
    return model == "fake" or model.startswith("fake:")


def ollama_root(base_url: str | None = None) -> str:
    """Native Ollama root from an OpenAI-compatible base URL (``…/v1``)."""
    if not base_url:
        try:
            from codeagents.core.config import load_app_config

            base_url = load_app_config().runtime.base_url
        except Exception:
            base_url = DEFAULT_OLLAMA
    root = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
    return root.replace("://localhost", "://127.0.0.1")


def _get_json(url: str, timeout: float = 10.0) -> Any:
    # Local server: never through the HTTP(S)_PROXY the shell may export.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def ollama_snapshot(models: Iterable[str], *, root: str | None = None) -> dict[str, Any]:
    """Ollama version and the digest of every requested model (missing ones
    are listed under ``missing``)."""
    wanted = [m for m in models if not is_fake_model(m)]
    root = root or ollama_root()
    snapshot: dict[str, Any] = {"root": root, "version": None, "models": {}, "missing": []}
    installed: dict[str, dict[str, Any]] = {}
    try:
        snapshot["version"] = _get_json(f"{root}/api/version").get("version")
        for entry in _get_json(f"{root}/api/tags").get("models", []):
            details = entry.get("details") or {}
            installed[entry.get("name", "")] = {
                "digest": entry.get("digest", ""),
                "size": entry.get("size"),
                "parameter_size": details.get("parameter_size"),
                "quantization": details.get("quantization_level"),
                "modified_at": entry.get("modified_at"),
            }
    except Exception as exc:
        snapshot["error"] = f"{type(exc).__name__}: {exc}"
        installed = _ollama_cli_models()
        snapshot["version"] = snapshot["version"] or _ollama_cli_version()
    for model in wanted:
        info = installed.get(model) or installed.get(f"{model}:latest")
        if info is None:
            snapshot["missing"].append(model)
        else:
            snapshot["models"][model] = info
    return snapshot


def _ollama_cli_version() -> str | None:
    try:
        out = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"(\d+\.\d+\.\d+\S*)", out)
    return match.group(1) if match else None


def _ollama_cli_models() -> dict[str, dict[str, Any]]:
    """``ollama list`` fallback: only the 12-character ID prefix of the digest."""
    try:
        out = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    models = {}
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2:
            models[parts[0]] = {"digest": parts[1]}
    return models


def git_state(root=PROJECT_ROOT) -> dict[str, Any]:
    def git(*args: str) -> str:
        try:
            proc = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.SubprocessError):
            return ""
        return proc.stdout.strip() if proc.returncode == 0 else ""

    return {
        "commit": git("rev-parse", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


def host_info() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }


def pin_changes(previous: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """Human-readable differences in Ollama version / model digests."""
    changes = []
    old_ollama = (previous.get("ollama") or {})
    new_ollama = (current.get("ollama") or {})
    if old_ollama.get("version") and old_ollama.get("version") != new_ollama.get("version"):
        changes.append(f"Ollama {old_ollama.get('version')} → {new_ollama.get('version')}")
    old_models = old_ollama.get("models") or {}
    for model, info in (new_ollama.get("models") or {}).items():
        old = old_models.get(model)
        if old and old.get("digest") and not _same_digest(old.get("digest", ""), info.get("digest", "")):
            changes.append(f"{model}: digest {old['digest'][:12]} → {info.get('digest', '')[:12]}")
    return changes


def _same_digest(a: str, b: str) -> bool:
    # ``ollama list`` shows a 12-character prefix of the full sha256.
    a, b = a.removeprefix("sha256:"), b.removeprefix("sha256:")
    return a.startswith(b) or b.startswith(a)
