"""Run the optional end-to-end check with CODEAGENTS_ACTIVATION_TEST_GGUF set."""

import ctypes
import json
import os

import pytest

from codeagents.core.runtime.instrumentation import (
    MAX_NEURONS,
    MAX_SAMPLES,
    ActivationSampler,
    TensorHeader,
)
from codeagents.core.stream_events import (
    parse_stream_event,
    runtime_dict_to_stream_event,
    stream_event_to_json,
)


def test_scheduler_reads_only_selected_row_and_stops_at_budget():
    class TensorAPI:
        name = b"ffn_swiglu-1"
        reads = 0

        def ggml_get_name(self, tensor):
            return self.name

        def ggml_backend_tensor_get(self, tensor, dest, offset, size):
            assert offset == 32 * 4 and size == MAX_NEURONS * 4
            self.reads += 1
            dest[0], dest[1] = -1.25, float("nan")

    ggml = TensorAPI()
    events = []
    sampler = ActivationSampler(ggml, 0, events.append)
    dtype = TensorHeader(ne=(32, 2, 1, 1), nb=(4, 128, 256, 256))
    pointer = ctypes.addressof(dtype)
    for i in range(MAX_SAMPLES + 2):
        args = {"first": i * 2, "end": i * 2 + 2, "batch_size": 2, "phase": "prefill"}
        ggml.name = b"ffn_swiglu-1"
        assert not sampler.observe(pointer, True, **args)
        ggml.name = b"ffn_swiglu-0"
        if sampler.observe(pointer, True, **args):
            assert sampler.observe(pointer, False, **args)
            assert not sampler.observe(pointer, True, **args)
    assert ggml.reads == len(events) == MAX_SAMPLES
    assert sampler.values == MAX_SAMPLES * (MAX_NEURONS - 1)
    assert events[0]["token_index"] == 1
    assert events[0]["neurons"][0] == {"index": 0, "value": -1.25}
    assert stream_event_to_json(parse_stream_event(events[0])) == events[0]
    assert stream_event_to_json(runtime_dict_to_stream_event(events[0])) == events[0]

    # The model may emit its first closing think token thousands of steps
    # after the early sample window. Keep a bounded measurement at that token.
    from codeagents.core.runtime.instrumentation import MAX_MARKER_SAMPLES

    sampler.marker = "</think>"
    for i in range(MAX_MARKER_SAMPLES + 3):
        args = dict(first=2048 + i, end=2050 + i, batch_size=2, phase="decode")
        if sampler.observe(pointer, True, **args):
            sampler.observe(pointer, False, **args)
    later = events[MAX_SAMPLES:]
    assert len(later) == MAX_MARKER_SAMPLES
    assert later[0]["token_index"] == 2049
    assert stream_event_to_json(parse_stream_event(later[0]))["marker"] == "</think>"


def test_router_uses_token_stride_and_caps_all_layers():
    from codeagents.core.runtime.instrumentation import MAX_ROUTER_SAMPLES

    header = TensorHeader(type=26, ne=(2, 3, 1, 1), nb=(4, 16, 48, 48))
    storage = (ctypes.c_int32 * 12)(1, 2, 90, 91, 2, 3, 92, 93, 3, 0, 94, 95)

    class StridedTopK:
        def ggml_get_name(self, tensor):
            return b"ffn_moe_topk-5"

        def ggml_backend_tensor_get(self, tensor, dest, offset, size):
            assert (offset, size) == (32, 8)
            ctypes.memmove(dest, ctypes.addressof(storage) + offset, size)

    events = []
    sampler = ActivationSampler(StridedTopK(), 0, events.append)
    sampler.configure_layers(
        {
            "general.architecture": "m",
            "m.block_count": "7",
            "m.nextn_predict_layers": "1",
            "m.expert_used_count": "2",
        },
        True,
    )
    assert sampler.last_layer == 5
    pointer = ctypes.addressof(header)
    for first in range(MAX_ROUTER_SAMPLES + 1):
        args = {"first": first, "end": first + 3, "batch_size": 4, "phase": "prefill"}
        if sampler.observe(pointer, True, **args):
            assert sampler.observe(pointer, False, **args)
    assert len(events) == MAX_ROUTER_SAMPLES
    assert events[0]["expert_ids"] == [3, 0]
    assert events[0]["token_index"] == 2
    assert stream_event_to_json(parse_stream_event(events[0])) == events[0]


def test_live_ffn_ranks_entire_row_and_keeps_sampling_after_initial_window():
    from codeagents.core.runtime.instrumentation import LIVE_SAMPLE_INTERVAL

    width = 12
    header = TensorHeader(type=0, ne=(width, 1, 1, 1), nb=(4, width * 4, width * 4, width * 4))
    class TensorAPI:
        def ggml_get_name(self, tensor):
            return b"ffn_swiglu-0"

        def ggml_backend_tensor_get(self, tensor, dest, offset, size):
            assert offset == 0 and size == width * 4
            dest[10] = -6
            if not events:
                dest[11] = 24

    events = []
    sampler = ActivationSampler(TensorAPI(), 0, events.append, full_rows=True)
    for index in range(LIVE_SAMPLE_INTERVAL + 1):
        pointer = ctypes.addressof(header)
        args = dict(first=index, end=index + 1, batch_size=1, phase="decode")
        if sampler.observe(pointer, True, **args):
            sampler.observe(pointer, False, **args)
    assert len(events) == MAX_SAMPLES + 1 and events[-1]["token_index"] == LIVE_SAMPLE_INTERVAL
    first, last = events[0]["row_stats"], events[-1]["row_stats"]
    assert first["strongest"][0]["index"] == 11
    assert last["strongest"][0] == {"index": 10, "value": -6, "mean_abs": 6, "strong_fraction": MAX_SAMPLES / (MAX_SAMPLES + 1)}
    assert last["frequent"][0]["index"] == 10 and last["weakest"][0]["mean_abs"] == 0
    assert sum(last["histogram"]["counts"]) == last["width"] == width
    assert parse_stream_event(events[-1]).row_stats.rows == MAX_SAMPLES + 1


@pytest.mark.skipif(
    not os.getenv("CODEAGENTS_ACTIVATION_TEST_GGUF"), reason="requires a local GGUF"
)
def test_gguf_samples_in_isolated_chat_api(tmp_path, monkeypatch):
    events = _run_chat(tmp_path, monkeypatch, os.environ["CODEAGENTS_ACTIVATION_TEST_GGUF"])
    _check_dense_samples(events)


@pytest.mark.parametrize("device", ["cpu", "auto"])
@pytest.mark.parametrize("capture", [False, True], ids=["off", "on"])
def test_real_moe_top_k_in_isolated_chat_api(tmp_path, monkeypatch, device, capture):
    import importlib.util

    if importlib.util.find_spec("llama_cpp") is None:
        pytest.skip("requires the optional llama-cpp-python profiling runtime")
    from activation_moe_fixture import write_moe

    path = tmp_path / "tiny-qwen35moe.gguf"
    write_moe(path, pytest.importorskip("gguf"), pytest.importorskip("numpy"))
    events = _run_chat(tmp_path, monkeypatch, str(path), layer=1, device=device, enabled=capture)
    usage = next(e for e in events if e["type"] == "context_usage")
    assert "".join(e["content"] for e in events if e["type"] == "delta") == "X"
    if not capture:
        assert not any(e["type"] == "activation_sample" for e in events)
        assert "activation_samples" not in usage
        return
    samples = [e for e in events if e.get("sample_kind") == "moe_router"]
    assert usage["router_samples"] == len(samples) == 4, samples
    assert usage["router_expert_ids"] == 8
    expected = {
        ("prefill", 0): [1, 2],
        ("prefill", 1): [2, 3],
        ("decode", 0): [0, 3],
        ("decode", 1): [1, 0],
    }
    assert {(s["phase"], s["layer"]): s["expert_ids"] for s in samples} == expected
    for s in samples:
        assert s["token_index"] == usage["prompt_tokens"] - (s["phase"] == "prefill")
        assert s["neurons"] == [] and s["tensor"] == f"ffn_moe_topk-{s['layer']}"
    overview = [e for e in events if e.get("sample_kind") == "ffn" and e.get("phase") == "prefill"]
    assert {e["layer"] for e in overview} == {0, 1}
    for sample in overview:
        stats = sample["row_stats"]
        assert stats["width"] == 16 and sum(stats["histogram"]["counts"]) == 16
        assert stats["strongest"][0]["index"] == 15 and stats["strongest"][0]["mean_abs"] > 0
    assert {
        e["layer"] for e in events if e.get("sample_kind") == "ffn" and e.get("phase") == "decode"
    } == {1}


def _run_chat(tmp_path, monkeypatch, gguf_path, *, layer=None, device="auto", enabled=True):
    from types import SimpleNamespace

    from test_sessions_http import Harness

    from codeagents.core.budget import params
    from codeagents.core.config import load_app_config
    from codeagents.core.orchestrator import AgentCore
    from codeagents.core.workspace import Workspace

    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    monkeypatch.setattr(params, "PARAMS_DIR", tmp_path / "params")
    path = tmp_path / "models.toml"
    path.write_text(
        '[runtime]\ndefault_model="profile"\nbase_url="http://127.0.0.1:1/v1"\n'
        '[providers.probe]\nkind="llama_activations"\n'
        f'[providers.probe.quirks]\nchat_format="chatml"\ndevice="{device}"\n'
        "[providers.probe.quirks.models]\nprobe="
        + json.dumps(gguf_path)
        + '\n[models.profile]\nprovider="probe"\nname="probe"\ntemperature=0\ncontext_tokens=8192\n'
    )
    config = load_app_config(path)
    api = Harness(
        tmp_path, lambda root: AgentCore(workspace=Workspace.from_path(root), config=config)
    )
    api.handler.model_service = SimpleNamespace(app_config=config)
    try:
        chat = api.store.create(title="FFN activation check")
        capture_url = f"/chats/{chat.id}/activation-capture?model=profile"
        assert api.request("GET", capture_url)[1]["enabled"] is False
        status, capture = api.request("PATCH", capture_url, {"enabled": enabled, "layer": layer})
        assert status == 200 and capture["effective"] is enabled, capture
        resolved = capture["gguf_profiles"][0]["device"]
        assert resolved in (("metal", "gpu", "cpu", "auto") if device == "auto" else ("cpu",))
        status, _ = api.request(
            "POST",
            f"/chats/{chat.id}/messages",
            {
                "mode": "ask",
                "model": "profile",
                "text": "Reply with exactly the word Paris.",
            },
        )
        assert status == 202
        assert api.runs.wait_idle(chat.id, timeout=120)
        events = api.events(chat.id)
        assert not [e for e in events if e["type"] == "error"], events[-12:]
        return events
    finally:
        api.close()


def _check_dense_samples(events):
    samples = [row for row in events if row["type"] == "activation_sample"]
    usage = [row for row in events if row["type"] == "context_usage"]
    assert len(usage) == 1, [(e["type"], e.get("message")) for e in events[-20:]]
    assert 1 <= len(samples) == usage[0]["activation_samples"]
    assert sum(len(s["neurons"]) for s in samples) == usage[0]["activation_values"]
    assert samples[0]["phase"] == "prefill"
    assert samples[0]["token_index"] == usage[0]["prompt_tokens"] - 1
    for sample in samples:
        assert sample["token_index"] >= usage[0]["prompt_tokens"] - 1
        assert sample["row_stats"]["width"] >= len(sample["neurons"])
    assert any(n["value"] for s in samples for n in s["neurons"])
    assert any(e["type"] == "delta" and e["content"] for e in events)
    assert events[-1]["status"] == "completed"
    print(
        json.dumps(
            {
                "first_sample": samples[0],
                "usage": usage[0],
                "text": "".join(e["content"] for e in events if e["type"] == "delta")[:100],
            }
        )
    )


def test_profile_discovery_validates_header_without_starting_worker(tmp_path, monkeypatch):
    import multiprocessing

    from codeagents.core.config import ProviderConfig
    from codeagents.core.runtime.providers.registry import build_provider

    monkeypatch.setattr(multiprocessing, "get_context", lambda *_: pytest.fail("worker started"))
    good = tmp_path / "local-blob"
    good.write_bytes(b"GGUF")
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"data")
    provider = build_provider(
        ProviderConfig(
            id="probe",
            kind="llama_activations",
            quirks={
                "models": {"good": str(good), "bad": str(bad), "absent": str(tmp_path / "missing")}
            },
        )
    )
    assert provider.list_models() == ["good"]


@pytest.mark.parametrize(
    "update",
    [
        {"expert_ids": []},
        {"expert_ids": [0.5]},
        {"expert_ids": [-1]},
        {"expert_ids": list(range(65))},
        {"neurons": [{"index": 0, "value": 1}]},
    ],
)
def test_router_schema_rejects_invalid_payloads(update):
    from pydantic import ValidationError

    row = {
        "type": "activation_sample",
        "sample_kind": "moe_router",
        "layer": 0,
        "token_index": 0,
        "tensor": "ffn_moe_topk-0",
        "expert_ids": [0, 1],
        "neurons": [],
    }
    with pytest.raises(ValidationError):
        parse_stream_event({**row, **update})


def test_usage_serializes_only_measured_activation_counts():
    from codeagents.core.stream_events import StreamContextUsageEvent

    counts = dict.fromkeys(("activation_samples", "activation_values", "router_samples", "router_expert_ids"), 0)
    plain = StreamContextUsageEvent()
    profiled = StreamContextUsageEvent(**counts)
    for encode in (lambda event: event.model_dump(mode="json"), stream_event_to_json):
        assert counts.keys().isdisjoint(encode(plain))
        assert {key: encode(profiled)[key] for key in counts} == counts
