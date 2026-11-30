"""Exercise real child ownership and sockets without loading a model."""

import concurrent.futures
import json
import os
import socket
import sys
import time

import psutil
import pytest

from codeagents.core.config import load_app_config
from codeagents.core.runtime import service
from codeagents.core.runtime.llama_server import ModelPortConflict, local_gguf
from codeagents.core.runtime.providers.base import RuntimeErrorWithHint


@pytest.fixture
def local(tmp_path, monkeypatch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = tmp_path / "models.toml"
    config.write_text(f"""
[runtime]
default_model = "selected"
[providers.private]
base_url = "http://127.0.0.1:{port}/v1"
quirks = {{ server = "llama.cpp" }}
[models.selected]
name = "registry.ollama.ai/library/demo:latest"
provider = "private"
context_tokens = 3072
""")
    cfg = load_app_config(config)
    monkeypatch.setattr(service, "load_app_config", lambda: cfg)
    root = tmp_path / "store"
    monkeypatch.setenv("OLLAMA_MODELS", str(root))
    manifest = root / "manifests/registry.ollama.ai/library/demo/latest"
    manifest.parent.mkdir(parents=True)
    digest = "a" * 64
    manifest.write_text(json.dumps({"layers": [
        {"mediaType": "application/vnd.ollama.image.projector", "digest": "sha256:" + "b" * 64},
        {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:" + digest},
    ]}))
    weights = root / "blobs" / ("sha256-" + digest)
    weights.parent.mkdir()
    weights.write_bytes(b"GGUFfixture")
    exe = tmp_path / "llama-server"
    marker = tmp_path / "pid"
    exe.write_text(f"#!{sys.executable}\n" + """
import os, sys, time, signal
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(os.environ["TEST_LLAMA_PID"]).write_text(str(os.getpid()))
if os.getenv("TEST_LLAMA_LOADING"):
    time.sleep(90)
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port")+1])), Handler).serve_forever()
""")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TEST_LLAMA_PID", str(marker))
    registry = tmp_path / "registry.toml"
    registry.write_text("")
    model_service = service.LocalModelService(registry=service.ModelRegistry(registry))
    try:
        yield model_service, port, weights, marker
    finally:
        model_service.close()


def test_start_concurrently_and_close_owned_process(local):
    model_service, port, weights, marker = local
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(model_service.start, ["selected"] * 2))
    first, repeat = sorted(rows, key=lambda r: r.get("already_running", False))
    assert first["pid"] == repeat["pid"] == int(marker.read_text())
    assert repeat["already_running"] is True
    args = first["command"]
    expected = {"-m": str(weights), "--port": str(port), "--alias": "registry.ollama.ai/library/demo:latest",
                "-np": "2", "-c": "6144", "--reasoning": "on"}
    assert {key: args[args.index(key) + 1] for key in expected} == expected
    assert "--context-shift" in args and args[args.index("-n") + 1] == "-1"
    assert "--jinja" in args and "--offline" in args
    model_service.close()
    assert not psutil.pid_exists(first["pid"])
    with pytest.raises(RuntimeErrorWithHint, match="shutting down"):
        model_service.start("selected")


def test_bonsai_uses_its_configured_runtime_and_mtp_head(local, tmp_path):
    from dataclasses import replace

    svc, _, weights, _ = local
    bonsai = load_app_config().model("bonsai25_mtp")
    # Make PATH lookup fail if the launcher ignores the configured executable.
    binary = (tmp_path / "llama-server").rename(tmp_path / "prism-server")
    profile = replace(bonsai, llama_server=replace(bonsai.llama_server, binary=str(binary)))
    args = svc.llama_server.start(svc.app_config.provider("private"), profile, weights)["command"]
    assert args[0] == str(binary)
    assert args[args.index("--spec-type") + 1] == "draft-mtp"
    assert args[args.index("--spec-draft-n-max") + 1] == "1"
    assert args[args.index("--spec-draft-p-min") + 1] == "0.6"


def test_conflict_never_adopts_or_stops_listener(local):
    model_service, port, _, marker = local
    with socket.socket() as external:
        external.bind(("127.0.0.1", port))
        external.listen()
        with pytest.raises(ModelPortConflict):
            model_service.start("selected")
        model_service.close()
        with socket.create_connection(external.getsockname(), timeout=1):
            pass
    assert not marker.exists()


def test_close_interrupts_loading(local, monkeypatch):
    model_service, _, _, marker = local
    monkeypatch.setenv("TEST_LLAMA_LOADING", "1")
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        loading = pool.submit(model_service.start, "selected")
        deadline = time.monotonic() + 4
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert marker.exists()
        model_service.close()
        with pytest.raises(RuntimeErrorWithHint, match="cancelled"):
            loading.result(timeout=2)
    assert not psutil.pid_exists(int(marker.read_text()))


def test_registry_gguf_and_missing_weights(local):
    model_service, _, weights, marker = local
    reg = service.RegisteredModel("other", "Other", "llama_cpp", "other-alias", "selected",
                                  weights_path=str(weights))
    model_service.register_model(reg)
    assert model_service._profile_for("other").provider == "private"
    args = model_service.start("other")["command"]
    assert args[args.index("--alias") + 1] == "other-alias"
    assert args[args.index("-m") + 1] == str(weights)
    weights.unlink()
    with pytest.raises(ValueError, match="Missing local weights"):
        local_gguf("demo:latest")


def test_http_conflict_keeps_foreign_listener(local, tmp_path):
    import http.client
    import threading

    from codeagents.observability.request_log import ServiceRequestLogger
    from codeagents.surfaces.http.server import AgentRequestHandler, ReusableThreadingHTTPServer

    model_service, port, _, marker = local

    class Handler(AgentRequestHandler):
        request_logger = ServiceRequestLogger(tmp_path / "requests.jsonl")
        api_token = None

    Handler.model_service = model_service
    with socket.socket() as external, ReusableThreadingHTTPServer(("127.0.0.1", 0), Handler) as api:
        external.bind(("127.0.0.1", port))
        external.listen()
        serving = threading.Thread(target=api.serve_forever)
        serving.start()
        conn = http.client.HTTPConnection(*api.server_address, timeout=2)
        try:
            conn.request("POST", "/inference/start", json.dumps({"model": "selected"}),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            assert response.status == 409
            assert str(port) in json.load(response)["error"]
            assert not marker.exists()
        finally:
            conn.close()
            api.shutdown()
            serving.join()


def test_authenticated_switch_and_provider_status(local, tmp_path, monkeypatch):
    import http.client
    import threading
    from dataclasses import replace

    from codeagents.observability.request_log import ServiceRequestLogger
    from codeagents.surfaces.http import server

    svc, port, _, _ = local
    cfg = svc.app_config
    # Same endpoint, alias, and weights. Only the requested profile key differs.
    cfg.models["second"] = replace(cfg.model("selected"), key="second")
    monkeypatch.setattr(server, "load_app_config", lambda: cfg)

    class Handler(server.AgentRequestHandler):
        model_service = svc
        api_token = "test-token"
        request_logger = ServiceRequestLogger(tmp_path / "requests.jsonl")

    with server.ReusableThreadingHTTPServer(("127.0.0.1", 0), Handler) as api:
        serving = threading.Thread(target=api.serve_forever)
        serving.start()

        def request(path, model=None, *, auth=True):
            headers = {"Content-Type": "application/json"}
            if auth:
                headers["Authorization"] = "Bearer test-token"
            conn = http.client.HTTPConnection(*api.server_address, timeout=4)
            try:
                conn.request("POST" if model else "GET", path,
                             json.dumps({"model": model}) if model else None, headers)
                response = conn.getresponse()
                return response.status, json.load(response)
            finally:
                conn.close()

        def active():
            status, data = request("/providers")
            assert status == 200
            return {p["id"]: p["active_model"] for p in data["providers"]}

        try:
            first = request("/inference/start", "selected")[1]["pid"]
            assert active() == {"default": None, "private": "selected"}
            assert request("/inference/stop", "selected", auth=False)[0] == 401
            assert request("/inference/stop", "second") == (200, {"stopped": False})
            assert request("/inference/start", "second")[0] == 409
            assert not svc.llama_server.stop(replace(cfg.provider("private"),
                base_url="http://127.0.0.1:1/v1"), "selected")
            assert psutil.pid_exists(first)
            assert request("/inference/stop", "selected") == (200, {"stopped": True})
            assert not psutil.pid_exists(first)
            assert request("/inference/stop", "selected") == (200, {"stopped": False})
            second = request("/inference/start", "second")[1]["pid"]
            assert active()["private"] == "second"
            assert request("/inference/stop", "selected") == (200, {"stopped": False})
            assert psutil.pid_exists(second)
            assert request("/inference/stop", "second") == (200, {"stopped": True})
            assert active()["private"] is None
            with socket.socket() as foreign:
                foreign.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                foreign.bind(("127.0.0.1", port))
                foreign.listen()
                assert request("/inference/stop", "second") == (200, {"stopped": False})
                with socket.create_connection(foreign.getsockname(), timeout=1):
                    pass
        finally:
            api.shutdown()
            serving.join()


def test_chat_prepares_the_routed_model_on_first_request(local, tmp_path):
    from codeagents.core.loop.prepare import prepare_run
    from codeagents.core.schemas import Chat
    from codeagents.surfaces.http.server import make_chat_agent

    svc, _, _, marker = local
    agent = make_chat_agent(tmp_path, svc)
    assert not marker.exists()
    pids = []
    for task in ("selected", svc.app_config.model("selected").name):
        # The fixture serves health but no completions. Stop at model preparation.
        list(prepare_run(agent, Chat.from_prompt("привет ты кто"), task=task))
        pid = int(marker.read_text())
        pids.append(pid)
    assert pids[0] == pids[1]
    assert svc.start("selected")["pid"] == pids[0]


def test_chat_keeps_active_model_when_another_profile_is_requested(local):
    from dataclasses import replace

    svc, _, _, marker = local
    first = svc.app_config.model("selected")
    second = replace(first, key="other", name="other")
    svc.app_config.models[second.key] = second
    svc.prepare_chat_model(first)
    with pytest.raises(ModelPortConflict, match="selected"):
        svc.prepare_chat_model(second)
    assert svc.start(first.key)["pid"] == int(marker.read_text())


def test_chat_reuses_external_server_serving_requested_model(local):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    svc, port, _, marker = local
    selected = svc.app_config.model("selected")

    class External(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.path == "/v1/models"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": selected.name}]}).encode())

    with HTTPServer(("127.0.0.1", port), External) as server:
        worker = threading.Thread(target=server.handle_request)
        worker.start()
        try:
            svc.prepare_chat_model(selected)
            assert not marker.exists()
            assert svc.stop(selected.key) == {"stopped": False}
        finally:
            worker.join(timeout=2)
