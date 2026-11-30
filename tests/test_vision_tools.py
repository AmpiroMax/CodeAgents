from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from codeagents.core.audio import redact_audio_payload
from codeagents.core.budget.token_counter import TokenBudget
from codeagents.core.config import AppConfig, ModelProfile, ProviderConfig, RuntimeConfig
from codeagents.core.conversation.compaction import archive_history
from codeagents.core.conversation.tool_images import TOOL_IMAGE
from codeagents.core.orchestrator import AgentCore
from codeagents.core.runtime.providers.anthropic import convert_messages
from codeagents.core.runtime.providers.ollama import OllamaNativeProvider
from codeagents.core.runtime.providers.openai_compat import OpenAICompatProvider
from codeagents.core.workspace import Workspace
from codeagents.surfaces.http.runs import AgentPool
from codeagents.tools import vision
from sessions_fakes import FakeFactory, say
from test_agent_loop_characterization import call
from test_sessions_http import Harness


@pytest.fixture(autouse=True)
def simulated_screen_permission(monkeypatch):
    monkeypatch.setattr(vision, "_screen_capture_allowed", lambda: True)


def _image_bytes() -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (5, 4), "red").save(stream, format="PNG")
    return stream.getvalue()


def _image_url() -> str:
    return "data:image/png;base64," + base64.b64encode(_image_bytes()).decode()


def test_view_image_verifies_image_and_workspace(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    workspace = Workspace.from_path(root)
    outside = tmp_path / "outside.png"
    outside.write_bytes(_image_bytes())
    (root / "escape.png").symlink_to(outside)
    workspace.full_access = True
    assert "escapes workspace" in vision.view_image(workspace, {"path": "escape.png"})["error"]
    assert "escapes workspace" in vision.view_image(workspace, {"path": str(outside)})["error"]

    fake = root / "fake.png"
    fake.write_text("non-image content")
    assert "supported" in vision.view_image(workspace, {"path": fake.name})["error"]

    image = root / "valid.png"
    image.write_bytes(_image_bytes())
    result = vision.view_image(workspace, {"path": image.name})
    assert isinstance(result, vision.ImageResult)
    assert json.loads(json.dumps(result)) == {"status": "ok", "path": str(image), "width": 5, "height": 4}
    with Image.open(io.BytesIO(base64.b64decode(result.image_url.split(",", 1)[1]))) as decoded:
        assert decoded.getpixel((0, 0)) == (255, 0, 0)

    if hasattr(os, "mkfifo"):
        os.mkfifo(root / "blocking.png")
        assert "regular image files" in vision.view_image(workspace, {"path": "blocking.png"})["error"]


def test_view_image_detects_empty_frame_without_rejecting_visible_black_pixels(tmp_path):
    image = Image.new("RGBA", (8, 8))
    target = tmp_path / "shot.png"
    workspace = Workspace.from_path(tmp_path)
    image.save(target)
    assert "fully transparent" in vision.view_image(workspace, {"path": target.name})["error"]
    image.putpixel((2, 3), (0, 0, 0, 255))
    image.save(target)
    assert vision.view_image(workspace, {"path": target.name})["status"] == "ok"


def test_screenshot_region_scope_and_capture_errors(tmp_path, monkeypatch):
    workspace = Workspace.from_path(tmp_path)
    monkeypatch.setattr(vision, "screenshot_available", lambda: True)
    commands = []

    def capture(command, **options):
        commands.append(command)
        assert options["timeout"] == 15
        Path(command[-1]).write_bytes(_image_bytes())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(vision.subprocess, "run", capture)
    assert "error" in vision.screenshot(workspace, {"region": [0, 0, 0, 10]})
    assert "error" in vision.screenshot(workspace, {"region": [True, 0, 10, 10]})
    assert not commands
    for args, option in (({}, "-m"), ({"region": [-10, 20, 100, 90]}, "-R-10,20,100,90")):
        result = vision.screenshot(workspace, args)
        path = Path(result["path"])
        assert path.parent == tmp_path / "screenshots"
        assert path.read_bytes() == _image_bytes()
        assert path.stat().st_mode & 0o777 == 0o600
        assert commands[-1][:-1] == ["/usr/sbin/screencapture", "-x", "-tpng", option]
    assert len(list(path.parent.glob("*.png"))) == 2
    assert all(not Path(command[-1]).exists() for command in commands)

    monkeypatch.setattr(vision.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1))
    assert "Screen Recording" in vision.screenshot(workspace, {})["error"]
    assert len(list(path.parent.glob("*.png"))) == 2
    monkeypatch.setattr(vision, "screenshot_available", lambda: False)
    assert vision.screenshot(workspace, {})["status"] == "unavailable"


@pytest.mark.parametrize("args", [{}, {"region": [0, 0, 50, 50]}, {"process_id": "p1"}])
def test_screen_permission_denial_is_silent_and_rechecked(tmp_path, monkeypatch, args):
    from codeagents.tools.processes import PROCESS_MANAGER

    workspace = Workspace.from_path(tmp_path)
    workspace.chat_id = "game"
    proc = SimpleNamespace(owner="game", cwd=tmp_path, running=True, id="p1", member_pids=lambda: [42])
    monkeypatch.setattr(PROCESS_MANAGER, "get", lambda _: proc)
    monkeypatch.setattr(vision, "screenshot_available", lambda: True)
    allowed = False
    monkeypatch.setattr(vision, "_screen_capture_allowed", lambda: allowed)
    def unexpected(*args, **kwargs):
        pytest.fail("Attempted screen access before permission was granted")
    monkeypatch.setattr(vision.subprocess, "run", unexpected)
    for _ in range(2):
        assert vision.screenshot(workspace, args)["status"] == "permission_required"
    assert not (tmp_path / "screenshots").exists()

    allowed = True
    monkeypatch.setattr(vision, "_process_window", lambda _: 71)
    def capture(argv, **kwargs):
        Path(argv[-1]).write_bytes(_image_bytes())
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(vision.subprocess, "run", capture)
    assert vision.screenshot(workspace, args)["status"] == "ok"


def test_bash_capture_retry_checks_permission_before_launch(tmp_path, monkeypatch):
    from codeagents.tools import shell
    from codeagents.tools.shell_background import invokes_screencapture

    assert not invokes_screencapture("which screencapture; echo /usr/sbin/screencapture")
    assert not invokes_screencapture("cat <<'TEXT'\nscreencapture -x test.png\nTEXT")
    monkeypatch.setattr(shell.sys, "platform", "darwin")
    monkeypatch.setattr(vision, "_screen_capture_allowed", lambda: False)
    workspace = Workspace.from_path(tmp_path)
    for cmd in ("sleep 8; screencapture -l $(echo 42) /tmp/shot.png 2>&1",
                '"/usr/sbin/screencapture" -x test.png', "echo $(screencapture -x test.png)"):
        assert shell.dangerous_shell(workspace, {"command": cmd})["status"] == "permission_required"


def test_screenshot_refuses_redirected_storage(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "screenshots").symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setattr(vision, "screenshot_available", lambda: True)

    def must_not_capture(*args, **kwargs):
        pytest.fail("Screen capture started before checking the destination")

    monkeypatch.setattr(vision.subprocess, "run", must_not_capture)
    assert "error" in vision.screenshot(Workspace.from_path(root), {})
    assert not (tmp_path / "screenshots").exists()


def test_window_screenshot_targets_only_this_chats_process(tmp_path, monkeypatch):
    from codeagents.tools.processes import PROCESS_MANAGER

    workspace = Workspace.from_path(tmp_path)
    workspace.chat_id = "game"
    game_dir = tmp_path / "card-game"
    game_dir.mkdir()
    proc = SimpleNamespace(pid=os.getpid(), cwd=game_dir, running=True, owner="other", id="p1", member_pids=lambda: [os.getpid()])
    monkeypatch.setattr(PROCESS_MANAGER, "get", lambda key: proc if key == "p1" else None)
    monkeypatch.setattr(vision, "screenshot_available", lambda: True)
    commands = []
    window = b"71"

    def capture(argv, **kwargs):
        commands.append(argv)
        if argv[0] == "/usr/bin/osascript":
            assert str(proc.pid) in argv
            return SimpleNamespace(returncode=0, stdout=window)
        assert argv[3] == "-l71"
        Path(argv[-1]).write_bytes(_image_bytes())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(vision.subprocess, "run", capture)
    args = {"process_id": "p1"}
    assert "error" in vision.screenshot(workspace, args)
    proc.owner = workspace.chat_id
    assert "error" in vision.screenshot(workspace, {**args, "region": [0, 0, 30, 30]})
    assert commands == []
    result = vision.screenshot(workspace, args)
    assert Path(result["path"]).parent == game_dir / "screenshots"
    assert result["window_id"] == 71 and result["process_id"] == "p1"
    assert vision.view_image(workspace, result)["width"] == 5
    window = b"null"
    assert "no visible window" in vision.screenshot(workspace, args)["error"]
    assert commands[-1][0] == "/usr/bin/osascript"


@pytest.mark.parametrize(("stage", "code"), [
    ("already_exited", 0), ("process_tree", -11), ("no_window", 1),
    ("found_window", 2), ("lookup_failed", 3), ("timeout", 4),
])
def test_screenshot_reports_owned_exit_before_or_during_lookup(tmp_path, monkeypatch, stage, code):
    import psutil
    from codeagents.tools.processes import BackgroundProcess, PROCESS_MANAGER

    workspace = Workspace.from_path(tmp_path)
    workspace.chat_id = "mine"
    popen = SimpleNamespace(pid=314, returncode=code if stage == "already_exited" else None)
    popen.poll = lambda: popen.returncode
    log = tmp_path / "p1.log"
    proc = BackgroundProcess("p1", "mine", "test", tmp_path, tmp_path, log, popen)
    monkeypatch.setattr("codeagents.tools.processes._group_alive", lambda _: False)

    def finish_log(timeout):
        assert 0 < timeout < 1
        if stage != "already_exited":
            line = "x" * 2000 if stage == "found_window" else "short"
            log.write_text("early output\n" * 20 + (line + "\n") * 7 + "last diagnostic\n")

    proc.pump = SimpleNamespace(join=finish_log)
    monkeypatch.setattr(PROCESS_MANAGER, "get", lambda key: proc if key == proc.id else None)
    monkeypatch.setattr(vision, "screenshot_available", lambda: True)

    def process(pid):
        assert pid == proc.pid and stage != "already_exited"
        if stage == "process_tree":
            popen.returncode = code
            raise psutil.NoSuchProcess(pid)
        return SimpleNamespace(pid=pid, children=lambda recursive: [])

    def lookup(argv, **kwargs):
        assert argv[0] == "/usr/bin/osascript" and stage not in ("already_exited", "process_tree")
        popen.returncode = code
        if stage == "timeout":
            raise vision.subprocess.TimeoutExpired(argv, kwargs["timeout"])
        return SimpleNamespace(returncode=int(stage == "lookup_failed"),
                               stdout=b"71" if stage == "found_window" else b"null")

    monkeypatch.setattr(psutil, "Process", process)
    monkeypatch.setattr(vision.subprocess, "run", lookup)
    result = vision.screenshot(workspace, {"process_id": proc.id})
    assert result["status"] == "process_exited" and result["process_id"] == "p1"
    assert result["exit_code"] == code and result["error"]
    if stage == "already_exited":
        assert result["log_tail"] == ""
    elif stage == "found_window":
        assert len(result["log_tail"]) == 1024 and result["log_tail"].endswith("last diagnostic")
    else:
        assert result["log_tail"].splitlines() == ["short"] * 7 + ["last diagnostic"]
    assert "window_id" not in result and "path" not in result


def test_screenshot_hides_foreign_and_unowned_processes(tmp_path, monkeypatch):
    from codeagents.tools.processes import PROCESS_MANAGER

    workspace = Workspace.from_path(tmp_path)
    monkeypatch.setattr(vision, "screenshot_available", lambda: True)
    monkeypatch.setattr(vision, "_process_window", lambda *_: pytest.fail("Unexpected window lookup"))
    monkeypatch.setattr(PROCESS_MANAGER, "tail", lambda *a, **kw: pytest.fail("Unexpected log read"))
    # Ownership must be checked even before polling the process.
    foreign = SimpleNamespace(owner="other")
    monkeypatch.setattr(PROCESS_MANAGER, "get", lambda key: foreign if key == "p1" else None)
    workspace.chat_id = "mine"
    missing = vision.screenshot(workspace, {"process_id": "missing"})
    assert set(missing) == {"error"}
    assert vision.screenshot(workspace, {"process_id": "p1"}) == missing
    foreign.owner = ""
    workspace.chat_id = None
    assert vision.screenshot(workspace, {"process_id": "p1"}) == missing


def _tool_batch() -> list[dict]:
    calls = [
        {"id": "call_one", "type": "function", "function": {"name": "view_image", "arguments": "{}"}},
        {"id": "call_two", "type": "function", "function": {"name": "ls", "arguments": "{}"}},
    ]
    return [
        {"role": "user", "content": "look at the image"},
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "call_one", "content": "image result", TOOL_IMAGE: {
            "url": _image_url(), "width": 5, "height": 4,
        }},
        {"role": "tool", "tool_call_id": "call_two", "content": "directory result"},
    ]


def test_image_results_use_native_wire_formats_and_logs_hide_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr("codeagents.core.runtime.providers.base.RuntimeRequestLogger", lambda: None)
    messages = _tool_batch()
    compat = OpenAICompatProvider(ProviderConfig(id="compat", base_url="http://127.0.0.1:8888/v1"))
    wire = compat._prepare_messages(messages)
    assert [m["role"] for m in wire] == ["user", "assistant", "tool", "tool", "user"]
    assert [m["tool_call_id"] for m in wire[2:4]] == ["call_one", "call_two"]
    assert TOOL_IMAGE not in wire[2]
    assert wire[-1]["content"][1] == {"type": "image_url", "image_url": {"url": _image_url()}}

    ollama = OllamaNativeProvider(ProviderConfig(id="ollama", base_url="http://127.0.0.1:11434"))
    native = ollama._convert_messages(messages)
    data = _image_url().split(",", 1)[1]
    assert [m["role"] for m in native] == ["user", "assistant", "tool", "tool", "user"]
    assert native[2]["tool_name"] == "view_image" and native[-1]["images"] == [data]

    _, anthropic = convert_messages(messages)
    image, directory = anthropic[-1]["content"]
    assert image["type"] == "tool_result" and image["tool_use_id"] == "call_one"
    assert image["content"][1] == {
        "type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data},
    }
    assert directory == {"type": "tool_result", "tool_use_id": "call_two", "content": "directory result"}
    for adapted in (wire, native, anthropic):
        assert data not in json.dumps(redact_audio_payload({"messages": adapted}))
        assert data in json.dumps(adapted)
    assert messages == _tool_batch()

    plain = [{k: v for k, v in msg.items() if k != TOOL_IMAGE} for msg in messages]
    budget = TokenBudget.for_workspace(tmp_path)
    assert budget.estimate_raw(messages=messages) - budget.estimate_raw(messages=plain) == 256
    archive = archive_history(tmp_path, messages, previous=None)
    assert archive == archive_history(tmp_path, plain, previous=None)
    assert data not in archive.read_text()


def _pending_tool(harness: Harness, chat_id: str) -> dict:
    conn, response = harness.stream(f"/chats/{chat_id}/events")
    try:
        for line in response:
            event = json.loads(line)
            if event["type"] == "tool_pending":
                return event
    finally:
        conn.close()
    pytest.fail("Run did not publish a pending tool approval")


@pytest.mark.parametrize("kind", ["ollama", "openai_compat"])
@pytest.mark.parametrize("mode", ["ask", "agent"])
def test_ollama_infers_vision_for_model_selected_by_name(tmp_path, monkeypatch, kind, mode):
    harness = Harness(tmp_path, FakeFactory(say("unused")))
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(harness.store.root))
    monkeypatch.setattr("codeagents.core.runtime.providers.base.RuntimeRequestLogger", lambda: None)
    profile = ModelProfile("general", "configured", "general", 8192, 0.2)
    config = AppConfig(RuntimeConfig("http://127.0.0.1:11434/v1", None, "general", kind=kind), {
        "general": profile,
    })
    agent = AgentCore(workspace=Workspace.from_path(harness.ws), config=config)
    harness.runs.agent_pool = AgentPool(factory=lambda _: agent)
    provider = agent.runtime.provider_for(profile)
    probes, visible = [], {}

    def show(request, *, timeout):
        assert request.full_url == "http://127.0.0.1:11434/api/show"
        assert timeout == 0.5
        name = json.loads(request.data)["model"]
        probes.append(name)
        metadata = {"capabilities": ["completion", "tools"]}
        if name == "chosen:vision":
            metadata["capabilities"].append("vision")
        if name == "chosen-proxy":
            metadata["remote_host"] = "https://upstream.example.invalid"
        return io.BytesIO(json.dumps(metadata).encode())

    def stream(**request):
        visible[request["model"].name] = {item["function"]["name"] for item in request["tool_schemas"]}
        yield {"type": "delta", "content": "Done."}
        yield {"type": "done"}

    monkeypatch.setattr(provider.opener, "open", show)
    monkeypatch.setattr(agent.runtime, "chat_stream", stream)
    monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _: None)
    try:
        chat = harness.store.create(title="Picker test")
        route = f"/chats/{chat.id}/messages"
        for name in ("chosen:vision", "chosen:text", "chosen:vision"):
            assert harness.request("POST", route, {"text": "inspect", "mode": mode, "model": name})[0] == 202
            assert harness.runs.wait_idle(chat.id, timeout=5)
        assert "view_image" in visible["chosen:vision"]
        assert "view_image" not in visible["chosen:text"]
        assert probes == ["chosen:vision", "chosen:text"]
        assert provider.remote_model_host(agent.router.for_task("chosen-proxy")) == "upstream.example.invalid"
        assert provider.remote_model_host(agent.router.for_task("chosen:cloud")) == "Ollama Cloud"
    finally:
        harness.close()


@pytest.mark.parametrize("caps,endpoint,permission,approved", [
    (("vision",), "http://127.0.0.1:8081/v1", "default", True),
    (("vision",), "https://vision.example.invalid/v1", "default", True),
    (("vision",), "https://vision.example.invalid/v1", "default", False),
    (("vision",), "https://vision.example.invalid/v1", "full_access", True),
    ((), "http://127.0.0.1:8081/v1", "default", False),
])
def test_isolated_session_view_image_wire_and_replay(tmp_path, monkeypatch, caps, endpoint, permission, approved):
    harness = Harness(tmp_path, FakeFactory(say("unused")))
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(harness.store.root))
    monkeypatch.setattr("codeagents.core.runtime.providers.base.RuntimeRequestLogger", lambda: None)
    profile = ModelProfile("general", "test", "general", 8192, 0.2, caps=caps)
    config = AppConfig(RuntimeConfig(endpoint, None, "general"), {"general": profile})
    agent = AgentCore(workspace=Workspace.from_path(harness.ws), config=config)
    harness.runs.agent_pool = AgentPool(factory=lambda _: agent)
    (harness.ws / "visual.png").write_bytes(_image_bytes())
    provider = OpenAICompatProvider(config.provider_for(profile))
    wire_requests = []
    mode = "agent" if permission == "full_access" else "ask"
    needs_approval = endpoint.startswith("https:") and permission == "default"

    def stream(**request):
        wire_requests.append(provider._prepare_messages(request["messages"]))
        if len(wire_requests) == 1:
            names = {item["function"]["name"] for item in request["tool_schemas"]}
            if mode == "ask":
                assert ("view_image" in names) == bool(caps)
            yield call("view_image", {"path": "visual.png"})
        else:
            yield {"type": "delta", "content": "Done."}
        yield {"type": "done"}

    monkeypatch.setattr(agent.runtime, "chat_stream", stream)
    monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _: None)
    try:
        chat = harness.store.create(title="Vision test")
        route = f"/chats/{chat.id}/messages"
        assert harness.request("POST", route, {
            "text": "look at the image", "mode": mode, "permission_level": permission,
        })[0] == 202
        if needs_approval:
            pending = _pending_tool(harness, chat.id)
            assert pending["name"] == "view_image" and not pending["remember_supported"]
            assert "vision.example.invalid" in pending["warning"]
            assert harness.request("POST", "/chat/confirm", {
                "decision_id": pending["decision_id"], "approved": approved,
            })[0] == 200
        assert harness.runs.wait_idle(chat.id, timeout=5)
        assert not agent.workspace.full_access
        assert len(wire_requests) == 2
        assert ("data:image/png;base64," in json.dumps(wire_requests[1])) == approved
        if not caps:
            assert "vision_unavailable" in json.dumps(wire_requests[1])
        events = harness.events(chat.id)
        assert any(event["type"] == "tool_pending" for event in events) == needs_approval
        assert "data:image/" not in json.dumps(events)

        assert harness.request("POST", route, {"text": "follow-up", "mode": "ask"})[0] == 202
        assert harness.runs.wait_idle(chat.id, timeout=5)
        assert len(wire_requests) == 3
        assert "data:image/" not in json.dumps(wire_requests[2])
        assert "data:image/" not in harness.store.load(chat.id).model_dump_json()
    finally:
        harness.close()


@pytest.mark.parametrize("permission,approved", [("default", True), ("default", False), ("full_access", True)])
@pytest.mark.parametrize("caps,endpoint", [
    ((), "http://127.0.0.1:8081/v1"),
    (("vision",), "http://127.0.0.1:8081/v1"),
    (("vision",), "https://vision.example.invalid/v1"),
])
def test_isolated_screenshot_respects_run_permission(tmp_path, monkeypatch, permission, approved, caps, endpoint):
    harness = Harness(tmp_path, FakeFactory(say("unused")))
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(harness.store.root))
    monkeypatch.setattr(vision, "screenshot_available", lambda: True)
    profile = ModelProfile("general", "test", "general", 8192, 0.2, caps=caps)
    config = AppConfig(RuntimeConfig(endpoint, None, "general"), {"general": profile})
    agent = AgentCore(workspace=Workspace.from_path(harness.ws), config=config)
    harness.runs.agent_pool = AgentPool(factory=lambda _: agent)

    def capture(command, **options):
        Path(command[-1]).write_bytes(_image_bytes())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(vision.subprocess, "run", capture)
    requests = []
    ollama = OllamaNativeProvider(ProviderConfig(id="ollama", base_url="http://127.0.0.1:11434"))

    def stream(**request):
        requests.append(ollama._convert_messages(request["messages"]))
        if len(requests) == 1:
            yield call("screenshot", {})
        else:
            yield {"type": "delta", "content": "Done."}
        yield {"type": "done"}

    monkeypatch.setattr(agent.runtime, "chat_stream", stream)
    monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _: None)
    try:
        assert agent.call_tool("screenshot", {}).confirmation_required
        chat = harness.store.create(title="Screenshot test")
        route = f"/chats/{chat.id}/messages"
        assert harness.request("POST", route, {
            "text": "capture the screen", "mode": "agent", "permission_level": permission,
        })[0] == 202
        if permission == "default":
            pending = _pending_tool(harness, chat.id)
            assert pending["name"] == "screenshot" and not pending["remember_supported"]
            assert "entire main display" in pending["warning"]
            if caps and endpoint.startswith("https:"):
                assert "vision.example.invalid" in pending["warning"]
            assert not list(harness.ws.glob("screenshots/*.png"))
            assert harness.request("POST", "/chat/confirm", {
                "decision_id": pending["decision_id"], "approved": approved, "remember": True,
            })[0] == 200
        assert harness.runs.wait_idle(chat.id, timeout=5)
        pending_count = sum(event["type"] == "tool_pending" for event in harness.events(chat.id))
        assert pending_count == int(permission == "default")
        shots = list(harness.ws.glob("screenshots/*.png"))
        assert len(shots) == int(approved)
        assert len(requests) == 2
        images = [data for m in requests[-1] for data in m.get("images", [])]
        assert len(images) == int(bool(caps) and approved)
        if images:
            with Image.open(io.BytesIO(base64.b64decode(images[0]))) as pixels:
                assert pixels.size == (5, 4) and pixels.getpixel((2, 1)) == (255, 0, 0)
            assert images[0] not in harness.store.load(chat.id).model_dump_json()
            assert images[0] not in json.dumps(harness.events(chat.id))
        assert agent.call_tool("screenshot", {}).confirmation_required
    finally:
        harness.close()


def test_show_image_rejects_unsafe_sources(tmp_path, monkeypatch):
    from codeagents.stores.chat import ChatStore

    root = tmp_path / "workspace"
    root.mkdir()
    workspace = Workspace.from_path(root)
    store = ChatStore(root=tmp_path / "chats")
    workspace.chat_store_root = store.root
    assert "saved chat" in vision.show_image(workspace, {"path": "image.png"})["error"]
    workspace.chat_id = store.create().id
    workspace.full_access = True
    outside = tmp_path / "private.png"
    outside.write_bytes(_image_bytes())
    (root / "escape.png").symlink_to(outside)
    assert "escapes workspace" in vision.show_image(workspace, {"path": "escape.png"})["error"]
    (root / "fake.png").write_text("<svg/>")
    assert "not a supported" in vision.show_image(workspace, {"path": "fake.png"})["error"]
    (root / "image.png").write_bytes(_image_bytes())
    monkeypatch.setattr(vision, "MAX_FILE_BYTES", 8)
    assert "file limit" in vision.show_image(workspace, {"path": "image.png"})["error"]
    assert not (store.root / workspace.chat_id / "attachments").exists()


def test_model_shares_workspace_images_in_markdown(tmp_path):
    profile = ModelProfile("general", "test", "general", 8192, 0.2)
    config = AppConfig(RuntimeConfig("https://example.invalid/v1", None, "general"), {"general": profile})
    agent = AgentCore(workspace=Workspace.from_path(tmp_path), config=config)
    for mode in ("ask", "agent", "plan"):
        assert "show_image" not in {tool.name for tool in agent._agent_tools_as_specs(mode=mode)}
    assert "![Short description](<path/to/frame.png>)" in agent._environment_block()


def test_legacy_image_history_and_authenticated_snapshot(tmp_path):
    import http.client

    from codeagents.core.schemas import FunctionContent, FunctionMessage
    from codeagents.surfaces.http.followups import fork_chat

    harness = Harness(tmp_path, FakeFactory(say("unused")))
    try:
        chat = harness.store.create(title="Image display")
        workspace = Workspace.from_path(harness.ws)
        workspace.chat_store_root = harness.store.root
        workspace.chat_id = chat.id
        image = harness.ws / "visual.png"
        image.write_bytes(_image_bytes())
        result = vision.show_image(workspace, {"path": "visual.png"})
        assert result == {"attachment_id": result["attachment_id"], "mime": "image/png", "name": "visual.png"}
        message = FunctionMessage(index=0, name="show_image", content=[FunctionContent(function=json.dumps(result))])
        history = chat.model_copy(update={"messages": [message]})
        harness.store.save(history)
        path = f"/chats/{chat.id}"
        other = harness.store.create(title="Another chat")
        suffix = "/attachments/" + result["attachment_id"]
        assert harness.request("POST", path + "/messages", {"attachments": [result["attachment_id"]]})[0] == 400
        child = fork_chat(harness.store, history, "Follow-up", [])
        image.unlink()

        harness.handler.api_token = "fixture-token"

        def fetch(route, *, authenticated=True):
            conn = http.client.HTTPConnection(harness.host, harness.port, timeout=5)
            try:
                headers = {"Authorization": "Bearer fixture-token"} if authenticated else {}
                conn.request("GET", route, headers=headers)
                response = conn.getresponse()
                return response.status, response.getheader("Content-Type"), response.read()
            finally:
                conn.close()

        assert fetch(path + suffix, authenticated=False)[0] == 401
        assert fetch(f"/chats/{other.id}" + suffix)[0] == 404
        assert fetch(path + suffix + "?format=wav")[0] == 404
        status, mime, data = fetch(path + suffix)
        assert (status, mime) == (200, "image/png")
        with Image.open(io.BytesIO(data)) as decoded:
            assert decoded.getpixel((0, 0)) == (255, 0, 0)
        assert harness.store.delete(chat.id)
        assert fetch(path + suffix)[0] == 404
        assert fetch(f"/chats/{child.id}" + suffix) == (200, mime, data)
    finally:
        harness.close()
