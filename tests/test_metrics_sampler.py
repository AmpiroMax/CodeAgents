from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from codeagents.observability import macos_metrics, metrics_sampler as ms


@pytest.fixture(autouse=True)
def _reset_globals(monkeypatch: Any) -> None:
    monkeypatch.setattr(ms, "_GLOBAL_SAMPLER", None)
    monkeypatch.setattr(ms, "SAMPLE_INTERVAL_S", 0.05)
    monkeypatch.setattr(ms, "GPU_SAMPLE_EVERY", 1000)
    monkeypatch.setattr(ms, "nvidia_gpu_summary", lambda: {"ok": False, "gpus": []})
    monkeypatch.setattr(ms, "ollama_ps_models", lambda origin: {"ok": True, "models": []})
    monkeypatch.setattr(macos_metrics, "sys", SimpleNamespace(platform="test"))


def test_sampler_collects_history_and_persists_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "metrics.jsonl"
    sampler = ms.MetricsSampler(jsonl_path=path)
    subscriber = sampler.subscribe()
    sampler.start()
    try:
        subscriber.get(timeout=3)
        subscriber.get(timeout=3)
    finally:
        sampler.stop()
        sampler.unsubscribe(subscriber)

    history = sampler.history()
    assert len(history) >= 2
    assert all("t" in s for s in history)

    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 2
    parsed = [json.loads(line) for line in lines]
    assert parsed[0]["ollama_ps"]["ok"] is True


def test_stream_snapshots_pushes_new_samples(tmp_path: Path) -> None:
    sampler = ms.MetricsSampler(jsonl_path=tmp_path / "m.jsonl")
    stop = threading.Event()
    timeout = threading.Timer(3, stop.set)
    gen = ms.stream_snapshots(sampler, stop=stop)
    sampler.start()
    timeout.start()
    try:
        assert next(gen, None) is not None
    finally:
        timeout.cancel()
        gen.close()
        sampler.stop()


def test_metrics_continue_during_mac_probe_initialization(tmp_path: Path, monkeypatch: Any) -> None:
    initializing = threading.Event()
    release_probe = threading.Event()
    finished = threading.Event()

    def slow_thermal_reader():
        initializing.set()
        release_probe.wait(timeout=10)
        return lambda: "fair"

    def empty_frequency_tables():
        finished.set()
        return {}

    monkeypatch.setattr(macos_metrics, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(macos_metrics, "_thermal_reader", slow_thermal_reader)
    monkeypatch.setattr(macos_metrics, "_frequency_tables", empty_frequency_tables)

    sampler = ms.MetricsSampler(jsonl_path=tmp_path / "metrics.jsonl")
    subscriber = sampler.subscribe()
    sampler.start()
    try:
        assert initializing.wait(timeout=3)
        first = subscriber.get(timeout=3)
        second = subscriber.get(timeout=3)
        assert first["mac"]["thermal_state"] is None and second["mac"]["thermal_state"] is None
        assert not finished.is_set()
    finally:
        release_probe.set()
        sampler.stop()
        sampler.unsubscribe(subscriber)
        assert finished.wait(timeout=3)


def test_inventory_is_reused_between_cpu_samples(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ms, "ollama_ps_models", lambda origin: calls.append(origin) or {"models": []})
    sampler = ms.MetricsSampler(jsonl_path=tmp_path / "metrics.jsonl")
    first = sampler._sample()
    second = sampler._sample()
    assert len(calls) == 1
    assert second["ollama_ps_sampled_at"] == first["ollama_ps_sampled_at"]
    sampler._next_model_sample = 0.0
    sampler._sample()
    assert len(calls) == 2


def test_subscriber_replays_recent_samples_in_order(tmp_path):
    sampler = ms.MetricsSampler(jsonl_path=tmp_path / "metrics.jsonl")
    for i in range(100):
        sampler._publish({"t": i})
    sub = sampler.subscribe()
    assert [sub.get_nowait()["t"] for _ in range(sub.maxsize)] == list(range(100 - sub.maxsize, 100))
    sampler._publish({"t": 100})
    assert sub.get_nowait()["t"] == 100
    sampler.unsubscribe(sub)
