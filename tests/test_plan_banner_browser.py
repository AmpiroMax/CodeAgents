"""Exercise docking against an isolated HTTP API and a scripted model.

Set PLAYWRIGHT_MODULE for Chromium or CODEAGENTS_WKWEBVIEW_SMOKE=1 for a
native macOS run. The native opt-in requires a GUI session and swiftc.
"""

import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from codeagents.core.schemas import AssistantMessage, TextContent
from codeagents.stores import chat as chat_store
from codeagents.stores.plan import PlanStore
from sessions_fakes import FakeFactory, say
from test_sessions_http import Harness

ROOT = Path(__file__).resolve().parents[1]
MOCK_REPLY = "Response from the isolated test model."


@pytest.fixture
def isolated_dock(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    monkeypatch.setattr(chat_store, "_GLOBAL_DIR", tmp_path)
    monkeypatch.setattr(chat_store, "_GLOBAL_REGISTRY", tmp_path / "registry.jsonl")
    factory = FakeFactory(say(MOCK_REPLY))
    api = Harness(tmp_path, factory)
    try:
        ui = tmp_path / "ui"
        subprocess.run(
            ["node_modules/.bin/vite", "build", "--outDir", str(ui)],
            cwd=ROOT / "gui",
            check=True,
        )
        api.handler.gui_static_dir = ui
        api.handler.plan_store = PlanStore(root=tmp_path / "plans")
        (api.ws / "index.html").write_text(
            '<!doctype html><meta charset="utf-8"><title>Dock fixture</title>'
            "<h1>Isolated workspace preview</h1>",
            encoding="utf-8",
        )
        project = api.projects.create(api.ws)
        status, created = api.request(
            "POST", f"/projects/{project.id}/chats", {"title": "Long transcript"}
        )
        assert status == 200
        chat_id = created["id"]
        chat = api.store.load(chat_id)
        chat.messages = [
            AssistantMessage(
                index=i, content=[TextContent(text=f"Build {i}. " + "Build output. " * 35)]
            )
            for i in range(250)
        ]
        api.store.save(chat)
        step_names = ("Setup", "Cards", "Render", "Combat", "AI", "Polish")
        long_step_text = "Review generated output and document results. " * 7
        api.handler.plan_store.create(
            chat_id=chat_id,
            title="Game checklist",
            summary="",
            kind="checklist",
            steps=[{"title": f"{name}. {long_step_text}"} for name in step_names],
        )
        api.handler.plan_store.create(
            chat_id=chat_id,
            title="Formal game plan",
            summary="",
            kind="plan",
            steps=[{"title": name} for name in step_names],
        )
        # The native WKWebView fixture cannot intercept HTTP like Playwright.
        # Keep model/provider/telemetry endpoints out of either test's API.
        get = api.handler.do_GET
        post = api.handler.do_POST
        read_paths = re.compile(r"^/(ui/|sessions/stream$|projects(?:/|$)|chats(?:/|$)|health$|version$|plans(?:/|$)|preview/)")

        def fixture_get(handler):
            if read_paths.match(urlsplit(handler.path).path):
                return get(handler)
            handler.send_error(404, "Unused fixture endpoint")

        def fixture_post(handler):
            if urlsplit(handler.path).path == f"/chats/{chat_id}/messages":
                return post(handler)
            handler.send_error(404, "Unused fixture endpoint")

        api.handler.do_GET = fixture_get
        api.handler.do_POST = fixture_post
        yield f"http://127.0.0.1:{api.port}/ui/?chat={chat_id}", factory
    finally:
        api.close()


@pytest.mark.skipif(
    not os.getenv("PLAYWRIGHT_MODULE"), reason="Playwright browser fixture not configured"
)
def test_plan_docking(tmp_path, isolated_dock):
    url, factory = isolated_dock
    subprocess.run(
        ["node", str(ROOT / "tests/fixtures/plan_banner_browser.mjs"), url, MOCK_REPLY],
        cwd=tmp_path,
        check=True,
        timeout=75,
    )
    assert sum(len(agent.calls) for agent in factory.agents) == 1


@pytest.mark.skipif(
    sys.platform != "darwin" or os.getenv("CODEAGENTS_WKWEBVIEW_SMOKE") != "1",
    reason="Set CODEAGENTS_WKWEBVIEW_SMOKE=1 in a macOS GUI session",
)
def test_native_dock_pointer_smoke(tmp_path, isolated_dock):
    url, factory = isolated_dock
    executable = tmp_path / "DockSmoke"
    subprocess.run(
        [
            "/usr/bin/swiftc", str(ROOT / "tests/fixtures/dock_pointer_smoke.swift"),
            "-framework", "AppKit", "-framework", "WebKit", "-o", str(executable),
        ],
        check=True,
        timeout=45,
    )
    subprocess.run(
        [str(executable), url],
        cwd=tmp_path,
        check=True,
        timeout=35,
    )
    assert sum(len(agent.calls) for agent in factory.agents) == 0
