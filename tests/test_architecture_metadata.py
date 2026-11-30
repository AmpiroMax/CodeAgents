import struct
from io import BytesIO

import pytest

from codeagents.core.runtime.model_insights import _header, architecture, gguf_model_info


@pytest.mark.parametrize("endian", ["<", ">"])
def test_gguf_reads_only_metadata_and_preserves_layer_variation(endian, tmp_path):
    def pack(fmt, *values):
        return struct.pack(endian + fmt, *values)

    def string(value):
        data = value.encode()
        return pack("Q", len(data)) + data

    entries = [
        ("q.expert_count", 4, pack("I", 128)),
        ("general.architecture", 8, string("q")),
        ("tokenizer.ggml.tokens", 9, pack("IQ", 8, 2) + string("one") + string("two")),
        ("other.expert_used_count", 4, pack("I", 1)),
        ("q.block_count", 4, pack("I", 2)),
        ("q.attention.head_count_kv", 9, pack("IQ2I", 4, 2, 0, 4)),
        ("q.expert_feed_forward_length", 4, pack("I", 512)),
        ("q.nextn_predict_layers", 4, pack("I", 0)),
    ]
    data = b"GGUF" + pack("IQQ", 3, 1, len(entries))
    data += b"".join(string(key) + pack("I", kind) + value for key, kind, value in entries)
    stream = BytesIO(data + b"tensor section")
    info = _header(stream, len(stream.getvalue()))
    assert stream.tell() == len(data)
    row = architecture(info, "gguf_header")
    assert row["arch"] == "q" and row["source"] == "gguf_header"
    assert row["nextn_predict_layers"] == 0 and row["expert_count"] == 128
    assert row["expert_feed_forward_length"] == 512 and row["feed_forward_length"] is None
    assert row["expert_used_count"] is None and row["attention_head_count_kv"] is None
    assert row["by_block"] == {"attention_head_count_kv": [0, 4]}

    path = tmp_path / "weights.gguf"
    path.write_bytes(data)
    assert gguf_model_info(path) == info
    path.write_bytes(data[:-1])
    assert gguf_model_info(path) == {}


def test_unknown_and_malformed_fields_do_not_invent_a_topology():
    row = architecture({"family": "mixtral", "mixtral.expert_count": 8}, "ollama_show")
    assert row["source"] is None and row["arch"] is None and row["expert_count"] is None
    row = architecture({"general.architecture": "q", "q.block_count": 2, "q.expert_count": True,
                        "q.attention.head_count": [4], "q.embedding_length": "256"}, "ollama_show")
    assert row["expert_count"] is row["attention_head_count"] is row["embedding_length"] is None
    assert row["by_block"] == {}


@pytest.mark.parametrize("provider_kind", ["llama_activations", "openai_compat"])
def test_cold_profile_reads_only_its_configured_gguf(tmp_path, monkeypatch, provider_kind):
    from codeagents.core.config import load_app_config
    from codeagents.core.runtime.llama_server import ManagedLlamaServer
    from codeagents.core.runtime.telemetry import RuntimeTelemetry

    key = b"general.architecture"
    weights = tmp_path / "model.gguf"
    weights.write_bytes(b"GGUF" + struct.pack("<IQQQ", 3, 0, 1, len(key)) + key
                        + struct.pack("<IQ", 8, 4) + b"demo")
    config_path = tmp_path / "models.toml"
    config_path.write_text(f"""
[runtime]
default_model = "probe"
[providers.profile]
kind = "{provider_kind}"
base_url = "http://127.0.0.1:18089/v1"
[providers.profile.quirks]
server = "llama.cpp"
[providers.profile.quirks.models]
demo = "{weights}"
[models.probe]
provider = "profile"
name = "demo"
""")
    config = load_app_config(config_path)
    llama = ManagedLlamaServer()
    monkeypatch.setattr(llama, "start", lambda *_args, **_kwargs: pytest.fail("metadata started inference"))
    telemetry = RuntimeTelemetry(config, llama, config.models.get, lambda _: weights)
    monkeypatch.setattr(telemetry, "_poll_all", lambda _: {})
    row = telemetry.inventory("probe")["selected"]
    assert row["architecture"]["arch"] == "demo"
    assert row["architecture"]["source"] == "gguf_header"
    assert row["weight_file"] == {"value": weights.stat().st_size, "kind": "exact", "source": "GGUF file size"}
    assert row["memory"]["weights"]["kind"] == "unknown"
    assert row["active_requests"] == 0 and not row["loaded"]
    weights.unlink()
    row = telemetry.inventory("probe")["selected"]
    assert row["architecture"]["source"] is None and row["architecture"]["arch"] is None
    assert row["weight_file"]["kind"] == "unknown"


def test_mlx_uses_pinned_main_text_config_only(tmp_path, monkeypatch):
    import json
    from hashlib import sha256

    from codeagents.core.runtime.model_insights import inkling_architecture

    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path))
    blobs = tmp_path / "blobs"
    blobs.mkdir()

    def store(value):
        raw = json.dumps(value).encode()
        digest = sha256(raw).hexdigest()
        (blobs / ("sha256-" + digest)).write_bytes(raw)
        return "sha256:" + digest

    def descriptor(name, config):
        return {"name": name, "mediaType": "application/vnd.ollama.image.json", "digest": store(config)}

    def manifest(layers):
        return store({"runner": "mlx", "format": "safetensors", "layers": layers})

    loop = {"num_passes": 3, "core_start": 6, "core_end": 18, "is_varloop": False}
    text = {"num_hidden_layers": 24, "n_routed_experts": 128, "num_experts_per_tok": 8,
            "loop_config": loop, "num_attention_heads": 24}
    config = {"model_type": "inkling2_loop", "mtp_config": {"num_hidden_layers": 3},
              "vision_config": {"hidden_size": 1024}, "text_config": text}
    main = descriptor("config.json", config)
    draft = descriptor("draft/config.json", {**config, "text_config": {"n_routed_experts": 1}})
    row = architecture({"general.architecture": "inkling2_loop", "inkling2_loop.block_count": 24}, "ollama_show")
    digest = manifest([draft, main, {"mediaType": "application/vnd.ollama.image.tensor"}])
    result = inkling_architecture(row, digest.removeprefix("sha256:"))
    assert (result["decoder_block_count"], result["expert_count"], result["expert_used_count"]) == (24, 128, 8)
    assert result["loop"] == {"num_passes": 3, "core_start": 6, "core_end": 18}
    assert result["embedding_length"] is result["nextn_predict_layers"] is None
    assert result["source"] == "ollama_show+mlx_config"
    assert inkling_architecture(row, manifest([draft])) == row
    assert inkling_architecture(row, manifest([main, main])) == row
    assert inkling_architecture(row, "e" * 64) == row
    assert inkling_architecture({**row, "arch": "qwen35moe"}, digest)["expert_count"] is None
    assert inkling_architecture({**row, "block_count": 23}, digest)["expert_count"] is None

    loop["is_varloop"] = True
    assert inkling_architecture(row, manifest([descriptor("config.json", config)]))["loop"] is None
    # A small JSON file at the wrong digest is not the runner's config.
    bad = "0" * 64
    (blobs / ("sha256-" + bad)).write_text(json.dumps(config))
    assert inkling_architecture(row, manifest([{**main, "digest": "sha256:" + bad}])) == row


def test_qwen_decoder_count_requires_consistent_nextn_metadata():
    info = {"general.architecture": "qwen35moe", "qwen35moe.block_count": 41,
            "qwen35moe.full_attention_interval": 4}
    assert architecture(info, "ollama_show")["decoder_block_count"] is None
    for mtp, expected in [(1, 40), (0, 41), (42, None)]:
        row = architecture({**info, "qwen35moe.nextn_predict_layers": mtp}, "gguf_header")
        assert row["decoder_block_count"] == expected and row["full_attention_interval"] == 4
