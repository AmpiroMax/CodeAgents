"""Browser regression for manually reading a chat during streamed output."""

import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from codeagents.stores import chat as chat_store
from codeagents.stores.plan import PlanStore
from sessions_fakes import FakeFactory
from test_sessions_http import Harness

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not os.getenv("PLAYWRIGHT_MODULE"), reason="Playwright browser fixture not configured")
def test_manual_scroll_during_stream(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    monkeypatch.setattr(chat_store, "_GLOBAL_DIR", tmp_path)
    monkeypatch.setattr(chat_store, "_GLOBAL_REGISTRY", tmp_path / "registry.jsonl")

    def stream(agent, chat, task):
        rows = [
            {"type": "thinking", "content": "An earlier thought.\n\n" * 80},
            {"type": "thinking", "content": "New thought.\n\n" * 4},
            {"type": "delta", "content": "Streaming answer.\n\n" * 4},
            {"type": "tool_call_start", "name": "bash", "index": 0},
            {"type": "tool_call_delta", "index": 0, "delta": '{"command":' + json.dumps("echo hello\n" * 80)[:-1]},
            {"type": "tool_call_delta", "index": 0, "delta": 'echo world\\n'},
            {"type": "tool_call_delta", "index": 0, "delta": 'echo end"}'},
            {"type": "done"},
        ]
        for index, row in enumerate(rows):
            if index:
                deadline = time.monotonic() + 15
                while not (tmp_path / str(index)).exists():
                    if time.monotonic() > deadline:
                        return
                    time.sleep(.02)
            yield row

    api = Harness(tmp_path, FakeFactory(stream))
    try:
        ui = tmp_path / "ui"
        subprocess.run(["node_modules/.bin/vite", "build", "--outDir", str(ui)], cwd=ROOT / "gui", check=True)
        api.handler.gui_static_dir = ui
        api.handler.plan_store = PlanStore(root=tmp_path / "plans")
        project = api.projects.create(api.ws)
        status, chat = api.request("POST", f"/projects/{project.id}/chats", {"title": "Scroll fixture"})
        assert status == 200
        subprocess.run(["node", str(ROOT / "tests/fixtures/stream_scroll_browser.mjs"),
                        f"http://127.0.0.1:{api.port}/ui/?chat={chat['id']}"], cwd=tmp_path, check=True, timeout=75)
    finally:
        for i in range(1, 8):
            (tmp_path / str(i)).touch()
        api.close()
