"""Optional GUI integration test. Set PLAYWRIGHT_MODULE to an installed playwright ESM entry."""

import os
import subprocess
from pathlib import Path

import pytest

from codeagents.stores import chat as chat_store
from codeagents.stores.plan import PlanStore
from sessions_fakes import FakeFactory
from test_sessions_http import Harness

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not os.getenv("PLAYWRIGHT_MODULE"), reason="Playwright browser fixture not configured")
def test_architecture_map_in_isolated_chat(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    monkeypatch.setattr(chat_store, "_GLOBAL_DIR", tmp_path / "registry")
    monkeypatch.setattr(chat_store, "_GLOBAL_REGISTRY", tmp_path / "registry/events.jsonl")
    def live(agent, chat, task):
        yield {"type": "model_info", "model": "map-fixture"}
        yield {"type": "activation_sample", "layer": 2, "tensor": "ffn-2", "request_id": "request-live",
               "token_index": 14, "neurons": [{"index": 19, "value": -7.125}]}
        yield {"type": "done", "model": "map-fixture"}

    api = Harness(tmp_path, FakeFactory(live))
    try:
        ui = tmp_path / "ui"
        subprocess.run(["node_modules/.bin/vite", "build", "--outDir", str(ui)], cwd=ROOT / "gui", check=True)
        api.handler.gui_static_dir = ui
        api.handler.plan_store = PlanStore(root=tmp_path / "plans")
        project = api.request("GET", "/projects")[1]["projects"][0]
        chat = api.request("POST", f"/projects/{project['id']}/chats", {"title": "Architecture fixture"})[1]["id"]
        row = dict(type="activation_sample", model="map-fixture", layer=2, run_id="r_map",
                   phase="decode", tensor="ffn-2", neurons=[{"index": 0, "value": 0}])
        ranked = [dict(index=19, value=-2.25, mean_abs=2.25, strong_fraction=1)]
        stats = dict(width=32, rows=2, strongest=ranked, weakest=ranked, frequent=ranked,
                     rare=ranked, histogram={"edges": [0, 1, 3], "counts": [31, 1]})
        saved = api.store.load(chat)
        saved.meta["last_model"] = "ollama-fixture"
        saved.meta["observation_history"] = [
            {**row, "seq": 1, "token_index": 49},  # legacy request
            {**row, "seq": 2, "token_index": 9, "request_id": "req-b", "row_stats": stats},
            {**row, "seq": 3, "token_index": 10, "request_id": "req-b", "row_stats": stats},
            {**row, "seq": 4, "token_index": 64, "request_id": "req-b", "row_stats": stats},
            {**row, "seq": 5, "token_index": 64, "request_id": "req-b", "sample_kind": "moe_router",
             "tensor": "topk-2", "neurons": [], "expert_ids": [17, 0]},
        ]
        api.store.save(saved)
        direct = api.request("POST", f"/projects/{project['id']}/chats", {"title": "Supported fixture"})[1]["id"]
        supported_chat = api.store.load(direct)
        supported_chat.meta["last_model"] = "map-fixture"
        api.store.save(supported_chat)
        subprocess.run(["node", str(ROOT / "tests/fixtures/architecture_map_browser.mjs"),
                        f"http://127.0.0.1:{api.port}/ui/?chat={chat}", direct], cwd=tmp_path, check=True, timeout=100)
    finally:
        api.close()
