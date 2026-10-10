"""Model manager: inventory + memory fit, guarded pulls, delete — Ollama faked."""

from __future__ import annotations

import http.client
import io
import json
import threading
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from codeagents.core.runtime import model_manager as mm
from codeagents.core.runtime.model_manager import (
    GIB,
    MIN_FREE_AFTER_PULL,
    DiskSpaceError,
    ModelManagerError,
    OllamaModelManager,
    fit_label,
    kv_shape_from_model_info,
    manifest_url,
    memory_limit,
    validate_model_name,
)


class _Resp(io.BytesIO):
    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def _llama_info(layers: int = 32, kv: int = 8, head: int = 128, ctx: int = 131072) -> dict:
    return {
        "general.architecture": "llama",
        "llama.block_count": layers,
        "llama.attention.head_count": 32,
        "llama.attention.head_count_kv": kv,
        "llama.attention.key_length": head,
        "llama.attention.value_length": head,
        "llama.embedding_length": 4096,
        "llama.context_length": ctx,
    }


class FakeOllama:
    """Stands in for the opener: answers /api/* like Ollama does."""

    def __init__(self) -> None:
        self.tags: list[dict] = [
            {
                "name": "small:8b",
                "size": 5 * GIB,
                "digest": "d-small",
                "details": {"family": "llama", "parameter_size": "8.0B", "quantization_level": "Q4_K_M"},
            },
            {
                "name": "huge:70b",
                "size": 51 * GIB,
                "digest": "d-huge",
                "details": {"family": "llama", "parameter_size": "70.6B", "quantization_level": "Q5_K_M"},
            },
        ]
        self.ps: list[dict] = [{"name": "small:8b", "size": 6 * GIB, "size_vram": 6 * GIB}]
        self.show: dict[str, dict] = {"small:8b": _llama_info()}
        self.pull_lines: list[dict] = []
        self.calls: list[tuple[str, str, Any]] = []
        self.down = False
        self.closed = False

    def open(self, request: Any, timeout: float | None = None) -> _Resp:
        path = request.full_url.split("11434", 1)[-1]
        body = json.loads(request.data) if request.data else None
        self.calls.append((request.get_method(), path, body))
        if self.down:
            raise urllib.error.URLError("connection refused")
        if path == "/api/tags":
            return _Resp(json.dumps({"models": self.tags}).encode())
        if path == "/api/ps":
            return _Resp(json.dumps({"models": self.ps}).encode())
        if path == "/api/show":
            info = self.show.get(body["model"])
            if info is None:
                raise urllib.error.HTTPError(
                    request.full_url, 404, "nf", {}, io.BytesIO(b'{"error":"not found"}')  # type: ignore[arg-type]
                )
            return _Resp(json.dumps({"model_info": info}).encode())
        if path == "/api/pull":
            fake = self

            class _Stream(_Resp):
                def close(self) -> None:
                    fake.closed = True
                    super().close()

            return _Stream(b"\n".join(json.dumps(r).encode() for r in self.pull_lines))
        if path in ("/api/delete", "/api/generate"):
            return _Resp(b"")
        raise AssertionError(f"unexpected call {path}")


class FakeRegistry:
    def __init__(self, manifest: dict | None) -> None:
        self.manifest = manifest
        self.urls: list[str] = []

    def open(self, request: Any, timeout: float | None = None) -> _Resp:
        self.urls.append(request.full_url)
        if self.manifest is None:
            raise urllib.error.URLError("offline")
        return _Resp(json.dumps(self.manifest).encode())


@pytest.fixture(autouse=True)
def _clear_show_cache() -> None:
    OllamaModelManager._show_cache.clear()


def _manager(
    tmp_path: Path,
    fake: FakeOllama,
    *,
    free: list[int] | None = None,
    manifest: dict | None = None,
    limit: int = 27 * GIB,
) -> OllamaModelManager:
    free_box = free if free is not None else [500 * GIB]

    def disk(path: Path) -> dict:
        value = free_box[0] if len(free_box) == 1 else free_box.pop(0)
        return {"path": str(path), "free_bytes": value, "total_bytes": 1000 * GIB, "low": value < 30 * GIB}

    return OllamaModelManager(
        "http://127.0.0.1:11434",
        models_dir=tmp_path / "models",
        opener=fake,  # type: ignore[arg-type]
        registry_opener=FakeRegistry(manifest),  # type: ignore[arg-type]
        limit_probe=lambda: {"bytes": limit, "source": "test", "ram_bytes": 36 * GIB},
        disk_probe=disk,
    )


# ── pure helpers ─────────────────────────────────────────────────────────


def test_kv_shape_from_llama_model_info() -> None:
    shape = kv_shape_from_model_info(_llama_info())
    assert shape is not None and shape.source == "model_info"
    # 32 layers × 8 KV heads × (128 + 128) × 2 bytes = 128 KiB per token.
    assert shape.bytes_for(1, 2.0) == 131072
    assert shape.bytes_for(32768, 2.0) == 4 * GIB


def test_kv_shape_per_layer_array_and_fallback_head_size() -> None:
    hybrid = {
        "general.architecture": "qwen3next",
        "qwen3next.block_count": 4,
        "qwen3next.attention.head_count_kv": [0, 2, 0, 2],
        "qwen3next.attention.key_length": 256,
    }
    assert kv_shape_from_model_info(hybrid).bytes_for(1, 2.0) == 4 * 512 * 2  # type: ignore[union-attr]
    no_key_len = {
        "general.architecture": "x",
        "x.block_count": 2,
        "x.attention.head_count": 8,
        "x.attention.head_count_kv": 4,
        "x.embedding_length": 1024,
    }
    # head size = 1024 / 8 = 128 → 2 layers × 4 heads × 256 elems
    assert kv_shape_from_model_info(no_key_len).full_elems == 2048  # type: ignore[union-attr]
    assert kv_shape_from_model_info({}) is None


def test_kv_shape_sliding_window_layers() -> None:
    # gemma4:31b as Ollama reports it: 5 of every 6 layers use a 1024-token
    # window with 16 KV heads of 256; the global ones 4 heads of 512.
    pattern = [(i + 1) % 6 != 0 for i in range(60)]
    gemma = {
        "general.architecture": "gemma4",
        "gemma4.block_count": 60,
        "gemma4.attention.head_count": 32,
        "gemma4.attention.head_count_kv": [16 if swa else 4 for swa in pattern],
        "gemma4.attention.key_length": 512,
        "gemma4.attention.value_length": 512,
        "gemma4.attention.key_length_swa": 256,
        "gemma4.attention.value_length_swa": 256,
        "gemma4.attention.sliding_window": 1024,
        "gemma4.attention.sliding_window_pattern": pattern,
    }
    shape = kv_shape_from_model_info(gemma)
    assert shape is not None
    assert shape.full_elems == 10 * 4 * 1024 and shape.window_elems == 50 * 16 * 512
    at_32k = shape.bytes_for(32768, 2.0)
    assert at_32k == (40960 * 32768 + 409600 * 1024) * 2  # ≈ 3.3 GiB, not 52
    # gpt-oss: no pattern in the metadata; every other layer is global.
    gpt_oss = {
        "general.architecture": "gpt-oss",
        "gpt-oss.block_count": 24,
        "gpt-oss.attention.head_count_kv": 8,
        "gpt-oss.attention.key_length": 64,
        "gpt-oss.attention.value_length": 64,
        "gpt-oss.attention.sliding_window": 128,
    }
    shape = kv_shape_from_model_info(gpt_oss)
    assert shape.full_elems == shape.window_elems == 12 * 8 * 128  # type: ignore[union-attr]
    # Unknown architecture with a window but no pattern: all layers count as full.
    other = {**gpt_oss, "general.architecture": "x"}
    other = {k.replace("gpt-oss.", "x."): v for k, v in other.items()}
    assert kv_shape_from_model_info(other).window_elems == 0  # type: ignore[union-attr]


def test_estimated_kv_shape_for_mlx_models() -> None:
    from codeagents.core.runtime.model_manager import estimated_kv_shape

    info = {"general.architecture": "qwen3_5", "qwen3_5.block_count": 64, "qwen3_5.embedding_length": 5120}
    hybrid = estimated_kv_shape(27.4, info, "qwen3_5")
    assert hybrid.source == "estimate" and hybrid.full_elems == 64 * 5120 // 2 // 4
    dense = estimated_kv_shape(8.0, {"general.architecture": "llama", "llama.block_count": 32,
                                     "llama.embedding_length": 4096})
    assert dense.bytes_for(1, 2.0) == 131072  # matches llama3-8B
    assert estimated_kv_shape(8.0).full_elems > 0  # no metadata at all


def test_fit_labels() -> None:
    assert fit_label(10 * GIB, 27 * GIB) == "fits"
    assert fit_label(25 * GIB, 27 * GIB) == "tight"
    assert fit_label(53 * GIB, 27 * GIB) == "wont_fit"
    assert fit_label(1, 0) == "unknown"


def test_manifest_urls() -> None:
    assert manifest_url("qwen2.5-coder:1.5b-base") == (
        "https://registry.ollama.ai/v2/library/qwen2.5-coder/manifests/1.5b-base"
    )
    assert manifest_url("gemma4") == "https://registry.ollama.ai/v2/library/gemma4/manifests/latest"
    assert manifest_url("someone/model:q4") == "https://registry.ollama.ai/v2/someone/model/manifests/q4"
    assert manifest_url("hf.co/org/repo:Q4_K_M") == "https://hf.co/v2/org/repo/manifests/Q4_K_M"
    assert manifest_url("evil.example/a:b") is None  # not a known registry
    assert manifest_url("model@sha256:abc") is None


def test_validate_model_name() -> None:
    assert validate_model_name(" qwen2.5-coder:1.5b-base ") == "qwen2.5-coder:1.5b-base"
    for bad in ("", "a b", "../x", "x;rm -rf", None, "-x"):
        with pytest.raises(ValueError):
            validate_model_name(bad)


def test_memory_limit_uses_wired_limit_or_75_percent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mm.platform, "system", lambda: "Darwin")
    values = {"hw.memsize": str(36 * GIB), "iogpu.wired_limit_mb": "0"}

    def run(cmd: list[str], **_kw: Any) -> SimpleNamespace:
        return SimpleNamespace(stdout=values[cmd[-1]] + "\n")

    limit = memory_limit(run)
    assert limit["bytes"] == int(36 * GIB * 0.75) and limit["source"] == "75% of RAM"
    values["iogpu.wired_limit_mb"] = "30000"
    limit = memory_limit(run)
    assert limit["bytes"] == 30000 * 1024 * 1024 and limit["source"] == "iogpu.wired_limit_mb"


def test_configured_num_ctx_reads_model_params(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from codeagents.core.budget import params

    monkeypatch.setattr(params, "PARAMS_DIR", tmp_path)
    monkeypatch.setattr(params, "LEGACY_PARAMS_DIR", tmp_path / "legacy")
    (tmp_path / "small-8b.toml").write_text("[generation]\nnum_ctx = 16384\n", encoding="utf-8")
    assert mm.configured_num_ctx("small:8b") == (16384, "model_params")
    ctx, source = mm.configured_num_ctx("unknown-model:1b")
    assert source == "default" and ctx > 0
    assert not (tmp_path / "unknown-model-1b.toml").exists()  # never created


# ── inventory ────────────────────────────────────────────────────────────


def test_inventory_estimates_memory_and_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mm, "configured_num_ctx", lambda name: (32768, "model_params"))
    monkeypatch.delenv("OLLAMA_KV_CACHE_TYPE", raising=False)
    fake = FakeOllama()
    payload = _manager(tmp_path, fake).inventory()
    assert payload["ollama"]["ok"] is True
    rows = {r["name"]: r for r in payload["models"]}
    small = rows["small:8b"]
    assert small["memory"]["kv_source"] == "model_info"
    assert small["memory"]["kv_cache_bytes"] == 131072 * 32768  # 4 GiB at 32k
    assert small["memory"]["total_bytes"] == 5 * GIB + 4 * GIB + 1 * GIB
    assert small["fit"] == "fits"
    assert small["num_ctx"] == 32768 and small["max_context"] == 131072
    assert small["loaded"]["vram_bytes"] == 6 * GIB
    huge = rows["huge:70b"]
    assert huge["memory"]["kv_source"] == "estimate"  # /api/show 404
    assert huge["fit"] == "wont_fit"
    assert huge["loaded"] is None
    assert payload["loaded"][0]["name"] == "small:8b"


def test_inventory_context_override_and_cache(tmp_path: Path) -> None:
    fake = FakeOllama()
    manager = _manager(tmp_path, fake)
    row = manager.inventory(num_ctx=8192)["models"][1]
    assert row["name"] == "small:8b" and row["num_ctx"] == 8192 and row["ctx_source"] == "override"
    assert row["memory"]["kv_cache_bytes"] == 131072 * 8192
    manager.inventory(num_ctx=8192)
    shows = [c for c in fake.calls if c[1] == "/api/show" and c[2]["model"] == "small:8b"]
    assert len(shows) == 1  # cached per digest


def test_inventory_when_ollama_is_down(tmp_path: Path) -> None:
    fake = FakeOllama()
    fake.down = True
    payload = _manager(tmp_path, fake).inventory()
    assert payload["ollama"]["ok"] is False and "not reachable" in payload["ollama"]["error"]
    assert payload["models"] == [] and payload["disk"]["free_bytes"] > 0


# ── pull ─────────────────────────────────────────────────────────────────


def _manifest(*sizes: int) -> dict:
    return {
        "config": {"digest": "sha256:cfg", "size": 100},
        "layers": [{"digest": f"sha256:l{i}", "size": s} for i, s in enumerate(sizes)],
    }


def test_download_size_skips_blobs_already_on_disk(tmp_path: Path) -> None:
    fake = FakeOllama()
    manager = _manager(tmp_path, fake, manifest=_manifest(4 * GIB, 1000))
    blobs = tmp_path / "models" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "sha256-l1").write_bytes(b"x")
    assert manager.download_size("qwen2.5-coder:1.5b-base") == 4 * GIB + 100


def test_pull_refused_before_download_when_disk_would_drop_under_10gb(tmp_path: Path) -> None:
    fake = FakeOllama()
    manager = _manager(tmp_path, fake, free=[40 * GIB], manifest=_manifest(35 * GIB))
    with pytest.raises(DiskSpaceError) as info:
        list(manager.pull("big:70b"))
    assert info.value.need_bytes == 35 * GIB + 100
    assert "Not enough disk space" in str(info.value)
    assert not any(c[1] == "/api/pull" for c in fake.calls)


def test_pull_streams_progress_until_success(tmp_path: Path) -> None:
    fake = FakeOllama()
    fake.pull_lines = [
        {"status": "pulling manifest"},
        {"status": "pulling abc", "digest": "sha256:abc", "total": 1000, "completed": 0},
        {"status": "pulling abc", "digest": "sha256:abc", "total": 1000, "completed": 1000},
        {"status": "verifying sha256 digest"},
        {"status": "success"},
    ]
    rows = list(_manager(tmp_path, fake, manifest=_manifest(1000)).pull("small:8b"))
    assert rows[0]["type"] == "start" and rows[0]["download_bytes"] == 1100
    progress = [r for r in rows if r["type"] == "progress"]
    assert progress[2]["overall_completed"] == 1000 and progress[2]["overall_total"] == 1000
    assert rows[-1] == {"type": "done", "model": "small:8b"}
    assert fake.calls[-1][2] == {"model": "small:8b", "stream": True}
    assert fake.closed


def test_pull_aborts_when_disk_runs_low_midway(tmp_path: Path) -> None:
    fake = FakeOllama()
    fake.pull_lines = [
        {"status": "pulling manifest"},
        {"status": "pulling abc", "digest": "sha256:abc", "total": 20 * GIB, "completed": 0},
        {"status": "success"},
    ]
    # Size unknown up front (registry offline): checked once the layer shows up.
    manager = _manager(tmp_path, fake, free=[100 * GIB, 25 * GIB], manifest=None)
    rows = list(manager.pull("small:8b"))
    assert rows[-1]["type"] == "error" and rows[-1]["code"] == "disk_space"
    assert not any(r["type"] == "done" for r in rows)
    assert fake.closed  # closing the stream makes Ollama cancel the download


def test_pull_reports_ollama_error_rows(tmp_path: Path) -> None:
    fake = FakeOllama()
    fake.pull_lines = [{"error": "pull model manifest: file does not exist"}]
    rows = list(_manager(tmp_path, fake).pull("nope:1b"))
    assert rows[-1] == {"type": "error", "message": "pull model manifest: file does not exist"}


# ── delete / unload ──────────────────────────────────────────────────────


def test_delete_unloads_first_and_reports_freed_space(tmp_path: Path) -> None:
    fake = FakeOllama()
    result = _manager(tmp_path, fake).delete("small:8b")
    assert result == {"deleted": "small:8b", "freed_bytes": 5 * GIB}
    paths = [c[1] for c in fake.calls]
    assert paths.index("/api/generate") < paths.index("/api/delete")
    assert fake.calls[-1][2]["model"] == "small:8b"


def test_delete_unknown_model(tmp_path: Path) -> None:
    with pytest.raises(ModelManagerError, match="not installed"):
        _manager(tmp_path, FakeOllama()).delete("ghost:1b")


def test_inference_download_uses_guarded_pull(monkeypatch: pytest.MonkeyPatch) -> None:
    from codeagents.core.runtime import service

    class Refusing:
        def pull(self, name: str):
            raise DiskSpaceError("Not enough disk space", need_bytes=1, free_bytes=2)
            yield  # pragma: no cover

    monkeypatch.setattr(mm, "OllamaModelManager", Refusing)
    out = service._pull_ollama("big:70b")
    assert out["exit_code"] == 1 and out["error"] == "disk_space"


# ── HTTP ─────────────────────────────────────────────────────────────────


@pytest.fixture
def http_server(tmp_path: Path):
    from codeagents.observability.request_log import ServiceRequestLogger
    from codeagents.surfaces.http.server import AgentRequestHandler, ReusableThreadingHTTPServer

    fake = FakeOllama()
    free = [500 * GIB]

    class H(AgentRequestHandler):
        pass

    H.request_logger = ServiceRequestLogger(tmp_path / "requests.jsonl")
    H.allowed_cors_origins = frozenset()
    H.model_manager = _manager(tmp_path, fake, free=free, manifest=_manifest(2 * GIB))
    server = ReusableThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SimpleNamespace(server=server, fake=fake, free=free, port=server.server_address[1])
    server.shutdown()
    server.server_close()


def _req(port: int, method: str, path: str, body: dict | None = None) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Content-Type": "application/json"} if body is not None else {}
    conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, data


def test_http_models_local(http_server: SimpleNamespace) -> None:
    status, raw = _req(http_server.port, "GET", "/models/local?ctx=4096")
    assert status == 200
    body = json.loads(raw)
    assert {m["name"] for m in body["models"]} == {"small:8b", "huge:70b"}
    assert all(m["num_ctx"] == 4096 for m in body["models"])
    assert body["disk"]["free_bytes"] == 500 * GIB
    status, _ = _req(http_server.port, "GET", "/models/local?ctx=abc")
    assert status == 400


def test_http_pull_streams_ndjson(http_server: SimpleNamespace) -> None:
    http_server.fake.pull_lines = [
        {"status": "pulling x", "digest": "sha256:x", "total": 10, "completed": 10},
        {"status": "success"},
    ]
    status, raw = _req(http_server.port, "POST", "/models/pull", {"model": "small:8b"})
    assert status == 200
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    assert [r["type"] for r in rows] == ["start", "progress", "progress", "done"]


def test_http_pull_refused_with_507(http_server: SimpleNamespace) -> None:
    http_server.free[0] = 11 * GIB
    status, raw = _req(http_server.port, "POST", "/models/pull", {"model": "big:70b"})
    assert status == 507
    body = json.loads(raw)
    assert body["error"] == "disk_space" and body["free_bytes"] == 11 * GIB
    assert MIN_FREE_AFTER_PULL == 10 * GIB


def test_http_delete_requires_confirmation(http_server: SimpleNamespace) -> None:
    status, raw = _req(http_server.port, "POST", "/models/delete", {"model": "small:8b"})
    assert status == 400 and json.loads(raw)["error"] == "confirmation_required"
    assert not any(c[1] == "/api/delete" for c in http_server.fake.calls)
    status, raw = _req(
        http_server.port, "POST", "/models/delete", {"model": "small:8b", "confirm": "small:8b"}
    )
    assert status == 200 and json.loads(raw)["deleted"] == "small:8b"
    status, _ = _req(http_server.port, "POST", "/models/delete", {"model": "a b", "confirm": "a b"})
    assert status == 400


def test_http_unload(http_server: SimpleNamespace) -> None:
    status, raw = _req(http_server.port, "POST", "/models/unload", {"model": "small:8b"})
    assert status == 200 and json.loads(raw) == {"unloaded": "small:8b"}
    assert http_server.fake.calls[-1] == ("POST", "/api/generate", {"model": "small:8b", "keep_alive": 0})
