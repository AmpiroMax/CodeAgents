from codeagents.observability.observation_history import ObservationHistory as AnalyticsObservationHistory
from codeagents.stores import chat as chat_module
from codeagents.surfaces.http.persistence import (
    OBSERVATION_HISTORY_KEY,
    OBSERVATION_LIMIT,
    ObservationHistory,
    _merge_observations,
)
from sessions_fakes import FakeFactory
from test_sessions_http import Harness


def test_http_persistence_exports_observation_projector():
    assert ObservationHistory is AnalyticsObservationHistory


def sample(token=0):
    return dict(type="activation_sample", layer=0, tensor="ffn-0", token_index=token,
                neurons=[{"index": 0, "value": -0.003125}])


def test_store_and_reload_measurements_and_links_after_api_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    monkeypatch.setattr(chat_module, "_GLOBAL_DIR", tmp_path)
    monkeypatch.setattr(chat_module, "_GLOBAL_REGISTRY", tmp_path / "registry.jsonl")

    def script(agent, chat, task):
        yield {"type": "model_info", "model": "measured"}
        yield {"type": "thinking", "content": "x"}
        yield sample()
        yield {"type": "tool_call", "name": "bash", "arguments": "{}"}
        yield {**sample(1), "tensor": "topk-0", "sample_kind": "moe_router",
               "neurons": [], "expert_ids": [5, 0, 3], "phase": "decode"}
        yield {"type": "tool_result", "name": "bash", "result": '{"exit_code":1,"stdout":"private output"}'}
        yield {"type": "done"}

    def read(api, cid):
        return api.request("GET", f"/chats/{cid}")[1]["chat"]["meta"].get(OBSERVATION_HISTORY_KEY)

    factory = FakeFactory(script)
    api = Harness(tmp_path, factory)
    try:
        chat = api.store.create(title="sampled").id
        other = api.store.create(title="empty").id
        assert api.request("POST", f"/chats/{chat}/messages", {"text": "test"})[0] == 202
        assert api.runs.wait_idle(chat)
        rows = read(api, chat)
        assert [r["type"] for r in rows] == ["activation_sample", "thought_end", "activation_sample", "tool_result", "break"]
        assert rows[0]["neurons"] == sample()["neurons"]
        assert rows[0]["model"] == "measured"
        assert rows[1]["to"] == "call" and rows[2]["expert_ids"] == [5, 0, 3]
        assert rows[3]["markers"] == {"exit_code": 1}
        assert read(api, other) is None
        stream = api.events(chat)
        assert [r["seq"] for r in rows] == [r["seq"] for r in stream if r["type"] in
            ("activation_sample", "tool_call", "tool_result", "done")]
    finally:
        api.close()

    restarted = Harness(tmp_path, factory)
    try:
        assert restarted.events(chat) == [{"type":"idle", "seq":0}]
        assert read(restarted, other) is None
        assert read(restarted, chat) == rows
        assert restarted.request("POST", f"/chats/{chat}/messages", {"text":"again"})[0] == 202
        assert restarted.runs.wait_idle(chat)
        both = read(restarted, chat)
        assert len(both) == 2 * len(rows)
        assert both[:len(rows)] == rows
        assert len({(r["run_id"], r["seq"]) for r in both}) == len(both)
        assert both[-1]["seq"] == rows[-1]["seq"]
    finally:
        restarted.close()


def test_observation_history_is_bounded_and_flush_is_idempotent():
    history = ObservationHistory()
    for seq in range(1, OBSERVATION_LIMIT + 6):
        history.observe({**sample(seq), "seq":seq, "run_id":"a"})
    assert len(history.rows) == OBSERVATION_LIMIT
    assert history.rows[0]["seq"] == 6
    meta = {}
    rows = list(history.rows)
    _merge_observations(meta, rows)
    _merge_observations(meta, [*rows, rows[-1]])
    assert meta[OBSERVATION_HISTORY_KEY] == rows
    _merge_observations(meta, [{**rows[-1], "run_id":"b", "seq":1}])
    assert len(meta[OBSERVATION_HISTORY_KEY]) == OBSERVATION_LIMIT
    assert meta[OBSERVATION_HISTORY_KEY][0]["seq"] == 7
