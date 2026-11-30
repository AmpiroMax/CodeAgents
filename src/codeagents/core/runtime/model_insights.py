"""Architecture fields from Ollama show, a pinned MLX config, or a GGUF header."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO

from codeagents.core.runtime.llama_server import _blob
from codeagents.core.runtime.model_manager import ollama_models_dir

_FIELDS = {
    "block_count": "block_count",
    "full_attention_interval": "full_attention_interval",
    "nextn_predict_layers": "nextn_predict_layers",
    "expert_count": "expert_count",
    "expert_used_count": "expert_used_count",
    "embedding_length": "embedding_length",
    "feed_forward_length": "feed_forward_length",
    "expert_feed_forward_length": "expert_feed_forward_length",
    "expert_shared_feed_forward_length": "expert_shared_feed_forward_length",
    "attention_head_count": "attention.head_count",
    "attention_head_count_kv": "attention.head_count_kv",
}
_INTEGER = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 10: "Q", 11: "q"}
_FORMAT = {**_INTEGER, 6: "f", 7: "?", 12: "d"}
_MAX_BLOCKS = 16_384


def architecture(info: dict[str, Any], source: str) -> dict[str, Any]:
    arch = info.get("general.architecture")
    arch = arch if isinstance(arch, str) and arch.strip() else None
    result: dict[str, Any] = {"arch": arch, "source": source if arch else None}
    by_block = {}
    for field, suffix in _FIELDS.items():
        value = info.get(f"{arch}.{suffix}") if arch else None
        if (isinstance(value, list) and 0 < len(value) <= _MAX_BLOCKS
                and len(value) == result.get("block_count")
                and all(type(n) is int and n >= 0 for n in value)):
            by_block[field] = value
            value = value[0] if all(n == value[0] for n in value) else None
        result[field] = value if type(value) is int and value >= 0 else None
    # Qwen35MoE's GGUF block count includes the trailing NextN blocks.
    blocks, mtp = result["block_count"], result["nextn_predict_layers"]
    result["decoder_block_count"] = (blocks - mtp if arch == "qwen35moe"
                                     and blocks is not None and mtp is not None and mtp < blocks else None)
    result["loop"] = None
    result["by_block"] = by_block
    return result


def _digest_json(root: Path, digest: str, limit: int) -> dict[str, Any]:
    path = _blob(root, digest)
    if path.stat().st_size > limit:
        raise ValueError("Oversized metadata blob")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit or "sha256:" + hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Metadata digest mismatch")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Expected metadata object")
    return data


@lru_cache(maxsize=32)
def _mlx_config(root: Path, digest: str) -> dict[str, Any]:
    manifest = _digest_json(root, "sha256:" + digest.removeprefix("sha256:"), 2 << 20)
    if manifest.get("runner") != "mlx" or manifest.get("format") != "safetensors":
        return {}
    layers = [entry for entry in manifest["layers"] if isinstance(entry, dict)
              and entry.get("mediaType") == "application/vnd.ollama.image.json"
              and entry.get("name") == "config.json"]
    if len(layers) != 1:
        return {}
    return _digest_json(root, layers[0]["digest"], 128 << 10)


def inkling_architecture(row: dict[str, Any], digest: str | None) -> dict[str, Any]:
    """Enrich show from the exact MLX runner manifest and its main text config."""
    if row["arch"] != "inkling2_loop" or not isinstance(digest, str) or not digest:
        return row
    try:
        config = _mlx_config(ollama_models_dir(), digest)
    except (ValueError, KeyError, OSError, TypeError):
        return row
    text = config.get("text_config")
    if config.get("model_type") != row["arch"] or not isinstance(text, dict):
        return row
    fields = {"block_count": "num_hidden_layers", "embedding_length": "hidden_size",
              "expert_count": "n_routed_experts", "expert_used_count": "num_experts_per_tok",
              "expert_feed_forward_length": "intermediate_size",
              "attention_head_count": "num_attention_heads", "attention_head_count_kv": "num_key_value_heads"}
    values = {key: text[name] for key, name in fields.items()
              if type(text.get(name)) is int and text[name] > 0}
    if any(row[key] is not None and row[key] != value for key, value in values.items()):
        return row
    enriched = {**row, **values, "source": "ollama_show+mlx_config",
                "decoder_block_count": values.get("block_count")}
    loop = text.get("loop_config")
    if isinstance(loop, dict) and loop.get("is_varloop") is False:
        start, end, passes = (loop.get(key) for key in ("core_start", "core_end", "num_passes"))
        if (all(type(n) is int for n in (start, end, passes)) and passes > 0
                and 0 <= start < end <= (enriched["decoder_block_count"] or 0)):
            enriched["loop"] = {"core_start": start, "core_end": end, "num_passes": passes}
    return enriched


def _header(stream: BinaryIO, size: int) -> dict[str, Any]:
    # Bound both offset and iteration count on corrupt files. Read keys/values
    # only through the declared metadata count, never visit tensor descriptors.
    limit = min(size, 256 << 20)

    def read(count: int) -> bytes:
        if count > limit - stream.tell():
            raise ValueError("GGUF metadata exceeds bounds")
        data = stream.read(count)
        if len(data) != count:
            raise ValueError("Truncated GGUF metadata")
        return data

    if read(4) != b"GGUF":
        raise ValueError("Expected GGUF")
    version = read(4)
    endian = "<" if version[0] else ">"
    if struct.unpack(endian + "I", version)[0] not in (2, 3):
        raise ValueError("Unsupported GGUF version")

    def number(fmt: str) -> int:
        return struct.unpack(endian + fmt, read(struct.calcsize("=" + fmt)))[0]

    def skip(count: int) -> None:
        if count > limit - stream.tell():
            raise ValueError("Truncated GGUF value")
        stream.seek(count, os.SEEK_CUR)

    def string() -> str:
        length = number("Q")
        if length > 4096:
            raise ValueError("Oversized architecture name or key")
        return read(length).decode("utf-8")

    number("Q")  # tensor count
    entries = number("Q")
    if entries > 65536:
        raise ValueError("Oversized GGUF dictionary")
    remaining_strings = 2_000_000
    info = {}
    for _ in range(entries):
        key = string()
        kind = number("I")
        wanted = key.partition(".")[2] in _FIELDS.values()
        if kind == 8:
            if key == "general.architecture":
                info[key] = string()
            else:
                skip(number("Q"))
        elif kind == 9:
            element, count = number("I"), number("Q")
            if element == 8:
                remaining_strings -= count
                if remaining_strings < 0:
                    raise ValueError("Oversized GGUF string arrays")
                for _ in range(count):
                    skip(number("Q"))
            elif element in _FORMAT:
                if wanted and element in _INTEGER and count <= _MAX_BLOCKS:
                    info[key] = [number(_INTEGER[element]) for _ in range(count)]
                else:
                    skip(count * struct.calcsize("=" + _FORMAT[element]))
            else:
                raise ValueError("Unsupported GGUF array")
        elif kind in _FORMAT:
            if wanted and kind in _INTEGER:
                info[key] = number(_INTEGER[kind])
            else:
                skip(struct.calcsize("=" + _FORMAT[kind]))
        else:
            raise ValueError("Unsupported GGUF value")
    return info


@lru_cache(maxsize=64)
def _cached_header(path: Path, size: int, inode: int, mtime_ns: int) -> dict[str, Any]:
    try:
        with path.open("rb") as stream:
            return _header(stream, size)
    except (OSError, ValueError, struct.error):
        return {}


def gguf_model_info(path: Path) -> dict[str, Any]:
    try:
        stat = path.stat()
    except OSError:
        return {}
    return _cached_header(path, stat.st_size, stat.st_ino, stat.st_mtime_ns)
