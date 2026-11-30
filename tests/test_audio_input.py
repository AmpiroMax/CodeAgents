"""Native audio input: preprocessing, chunking, capability detection, provider
payloads and the HTTP attachment flow. No models and no network: provider
HTTP is faked, the agent is scripted, ffmpeg/afconvert tests skip if absent.
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import math
import threading
import wave
from array import array
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from codeagents.core import audio as audio_mod
from codeagents.core.audio import (
    AudioCaps,
    AudioError,
    audio_family,
    audio_ref_part,
    decode_base64_payload,
    encode_chunks,
    materialize_audio,
    normalize_audio,
    parse_silencedetect,
    plan_chunks,
    read_wav_info,
    redact_audio_payload,
    resolve_audio_caps,
)
from codeagents.core.budget.params import ModelParams
from codeagents.core.budget.token_counter import TokenBudget
from codeagents.core.chat_attachments import resolve_audio_path
from codeagents.core.config import ModelProfile, ProviderConfig, SttConfig
from codeagents.core.runtime.providers import anthropic as anthropic_mod
from codeagents.core.runtime.providers import ollama as ollama_mod
from codeagents.core.runtime.providers import openai_compat as openai_mod
from codeagents.core.runtime.providers.anthropic import AnthropicProvider
from codeagents.core.runtime.providers.ollama import OllamaNativeProvider
from codeagents.core.runtime.providers.openai_compat import OpenAICompatProvider
from codeagents.core.schemas import AudioContent, Chat, TextContent, UserMessage
from codeagents.core.workspace import Workspace
from codeagents.observability.request_log import ServiceRequestLogger
from codeagents.stores.chat import ChatStore
from codeagents.stores.projects import ProjectStore
from codeagents.surfaces.http.runs import AgentPool, EventBus, RunManager
from codeagents.surfaces.http.server import AgentRequestHandler, ReusableThreadingHTTPServer

from sessions_fakes import FakeFactory, say, wait_for

HAS_FFMPEG = audio_mod.find_tool("ffmpeg") is not None
HAS_AFCONVERT = audio_mod.find_tool("afconvert") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
needs_afconvert = pytest.mark.skipif(not HAS_AFCONVERT, reason="afconvert not available")


# ── helpers ─────────────────────────────────────────────────────────────


def wav_bytes(
    segments: list[tuple[float, bool]], *, rate: int = 16_000, channels: int = 1
) -> bytes:
    """PCM16 WAV of (seconds, tone?) segments: a 400/441 Hz tone or silence."""
    freq = 400 if rate % 400 == 0 else 441
    period = rate // freq
    one = array("h")
    for i in range(period):
        value = int(8000 * math.sin(2 * math.pi * i / period))
        one.extend([value] * channels)
    samples = array("h")
    for seconds, tone in segments:
        frames = int(round(seconds * rate))
        if tone:
            block = one * (frames // period + 1)
            samples.extend(block[: frames * channels])
        else:
            samples.extend(array("h", bytes(2 * frames * channels)))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(samples.tobytes())
    return buffer.getvalue()


def write_wav(path: Path, segments: list[tuple[float, bool]], **kwargs: Any) -> Path:
    path.write_bytes(wav_bytes(segments, **kwargs))
    return path


def wav_header(data: bytes) -> tuple[int, int, int, float]:
    """(channels, rate, sample width, seconds) of in-memory WAV bytes."""
    with wave.open(io.BytesIO(data), "rb") as reader:
        frames, rate = reader.getnframes(), reader.getframerate()
        return reader.getnchannels(), rate, reader.getsampwidth(), frames / rate


def decoded_seconds(data_b64: str) -> float:
    channels, rate, width, seconds = wav_header(base64.b64decode(data_b64))
    assert (channels, rate, width) == (1, 16_000, 2)
    return seconds


def profile(name: str, *, provider: str | None = "p", caps: tuple[str, ...] = ()) -> ModelProfile:
    return ModelProfile(
        key=name, name=name, role="general", context_tokens=32768, temperature=0.2,
        provider=provider, caps=caps,
    )


class FakeResponse:
    def __init__(self, *, lines: list[str] | None = None, body: Any = None) -> None:
        self._lines = [(line + "\n").encode("utf-8") for line in (lines or [])]
        self._body = body

    def __iter__(self):
        return iter(self._lines)

    def read(self) -> bytes:
        return json.dumps(self._body).encode("utf-8")

    def close(self) -> None:
        pass

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *_: Any) -> bool:
        return False


class FakeOpener:
    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.requests: list[dict[str, Any]] = []

    def open(self, request: Any, timeout: float | None = None) -> FakeResponse:
        import urllib.error

        url = request.full_url
        self.requests.append(
            {"url": url, "body": json.loads(request.data) if request.data else None}
        )
        for suffix, response in self.routes.items():
            if url.endswith(suffix):
                return response() if callable(response) else response
        raise urllib.error.URLError(f"no fake route for {url}")

    def calls(self, suffix: str) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["url"].endswith(suffix)]


class CapturingLogger:
    def __init__(self) -> None:
        self.entries: list[Any] = []

    def record(self, entry: Any) -> None:
        self.entries.append(entry)


def make_provider(cls: type, opener: FakeOpener, **config: Any):
    config.setdefault("base_url", "http://127.0.0.1:9999")
    provider = cls(ProviderConfig(id="p", **config))
    provider.opener = opener
    provider.logger = CapturingLogger()
    return provider


SSE_OK = ['data: {"choices":[{"delta":{"content":"ok"}}]}', "data: [DONE]"]
NDJSON_OK = ['{"message":{"content":"ok"}}', '{"done":true,"prompt_eval_count":5,"eval_count":1}']


@pytest.fixture
def fixed_params(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep adapters away from registry/model_params on disk."""
    params = ModelParams(temperature=0.3, num_ctx=16384)
    for mod in (ollama_mod, anthropic_mod, openai_mod):
        monkeypatch.setattr(mod, "load_params", lambda *_a, **_k: params)


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    """A 3 s normalized recording (tone, pause, tone)."""
    return write_wav(tmp_path / "clip.wav", [(1.2, True), (0.6, False), (1.2, True)])


def audio_messages(path: Path | str | None, *, duration: float = 3.0, text: str = "What is said?") -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                audio_ref_part(path=str(path) if path else None, name="clip.wav", duration_s=duration),
            ],
        },
    ]


# ── capability table ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "name, family, limit",
    [
        ("gemma4:e4b", "gemma4", 30.0),
        ("gemma4:e2b", "gemma4", 30.0),
        ("gemma4:e4b-mlx-bf16", "gemma4", 30.0),
        ("google/gemma-4-E4B-it", "gemma4", 30.0),
        ("gemma-4-12b-it-Q4_K_M.gguf", "gemma4", 30.0),
        ("Qwen3-Omni-30B-A3B-Instruct", "qwen-omni", None),
        ("qwen2.5-omni:7b", "qwen-omni", None),
        ("gemma4:31b", None, None),
        ("gemma4:26b", None, None),
        ("qwen3.6:27b-coding-nvfp4", None, None),
    ],
)
def test_audio_family_table(name: str, family: str | None, limit: float | None) -> None:
    found = audio_family(name)
    assert (found.name if found else None) == family
    if found:
        assert found.max_clip_s == limit


def test_resolve_audio_caps_precedence() -> None:
    # config override beats a runtime that says no
    assert resolve_audio_caps("gemma4:31b", declared=("audio_in",), reported=False) == AudioCaps(
        True, 30.0, "config"
    )
    # the runtime beats the family table (Ollama 0.32.5 + gemma4:e4b → no audio)
    assert resolve_audio_caps("gemma4:e4b", reported=False) == AudioCaps(False, 30.0, "runtime")
    assert resolve_audio_caps("gemma4:e4b") == AudioCaps(True, 30.0, "family")
    assert resolve_audio_caps("qwen3-omni-30b").max_clip_s is None
    # unknown models: no audio unless the runtime reports it
    assert resolve_audio_caps("mystery:7b") == AudioCaps(False, 30.0, "none")
    assert resolve_audio_caps("mystery:7b", reported=True).can_listen


# ── chunking math ───────────────────────────────────────────────────────


def _assert_covers(chunks: list[tuple[float, float]], duration: float, limit: float) -> None:
    assert chunks[0][0] == 0.0 and chunks[-1][1] == pytest.approx(duration)
    for (a, b), (c, _d) in zip(chunks, chunks[1:]):
        assert c <= b  # no gaps
    assert all(0 < b - a <= limit for a, b in chunks)


def test_plan_chunks_keeps_short_and_unlimited_clips_whole() -> None:
    assert plan_chunks(12.3, 30.0) == [(0.0, 12.3)]
    assert plan_chunks(29.9, 30.0) == [(0.0, 29.9)]
    assert plan_chunks(600.0, None) == [(0.0, 600.0)]
    assert plan_chunks(0.0, 30.0) == []


def test_plan_chunks_fixed_windows_overlap_one_second() -> None:
    chunks = plan_chunks(60.0, 30.0)
    assert chunks == [(0.0, 28.0), (27.0, 55.0), (54.0, 60.0)]
    _assert_covers(chunks, 60.0, 28.0)
    long = plan_chunks(1000.0, 30.0)
    _assert_covers(long, 1000.0, 28.0)
    assert all(b - c == pytest.approx(1.0) for (_, b), (c, _) in zip(long, long[1:]))


def test_plan_chunks_prefers_silences() -> None:
    chunks = plan_chunks(60.0, 30.0, silences=[(20.0, 21.0), (45.0, 46.0), (5.0, 6.0)])
    assert chunks == [(0.0, 20.5), (20.5, 45.5), (45.5, 60.0)]
    # a silence in the first half of the window is not worth a short clip
    assert plan_chunks(40.0, 30.0, silences=[(3.0, 4.0)]) == [(0.0, 28.0), (27.0, 40.0)]


def test_plan_chunks_merges_or_drops_tiny_tail() -> None:
    # the second silence cut would leave 0.2 s: merged into the previous clip (≤ 30 s)
    assert plan_chunks(50.0, 30.0, silences=[(21.7, 21.9), (49.7, 49.9)]) == [
        (0.0, 21.8),
        (21.8, 50.0),
    ]
    # …unless that clip would exceed the model's limit: the scrap is dropped
    assert plan_chunks(59.9, 30.0, silences=[(29.6, 29.8), (59.5, 59.7)], margin=0.1) == [
        (0.0, 29.7),
        (29.7, 59.6),
    ]
    # fixed windows never leave a scrap: the last one is ≥ the overlap
    assert plan_chunks(30.2, 30.0, silences=[(29.8, 29.9)]) == [(0.0, 28.0), (27.0, 30.2)]


def test_parse_silencedetect_output() -> None:
    stderr = """
[silencedetect @ 0x6000] silence_start: 1.0
[silencedetect @ 0x6000] silence_end: 1.60006 | silence_duration: 0.60006
size=N/A time=00:00:03.00 bitrate=N/A speed= 600x
[silencedetect @ 0x6000] silence_start: 2.5
"""
    assert parse_silencedetect(stderr, duration=3.0) == [(1.0, 1.60006), (2.5, 3.0)]
    assert parse_silencedetect("") == []


# ── preprocessing ───────────────────────────────────────────────────────


@needs_ffmpeg
def test_normalize_converts_stereo_44k_with_ffmpeg(tmp_path: Path) -> None:
    src = write_wav(tmp_path / "in.wav", [(1.5, True), (0.5, False)], rate=44_100, channels=2)
    out = normalize_audio(src, tmp_path / "out.wav")
    assert out.converter == "ffmpeg"
    assert out.duration_s == pytest.approx(2.0, abs=0.05)
    info = read_wav_info(out.path)
    assert info is not None and info.is_normalized


@needs_afconvert
def test_normalize_falls_back_to_afconvert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = audio_mod.find_tool
    monkeypatch.setattr(audio_mod, "find_tool", lambda name: None if name == "ffmpeg" else real(name))
    src = write_wav(tmp_path / "in.wav", [(1.0, True)], rate=44_100, channels=2)
    out = normalize_audio(src, tmp_path / "out.wav")
    assert out.converter == "afconvert"
    assert out.duration_s == pytest.approx(1.0, abs=0.05)
    assert read_wav_info(out.path).is_normalized  # type: ignore[union-attr]


@needs_ffmpeg
@pytest.mark.parametrize("ext, codec", [(".webm", "libopus"), (".m4a", "aac"), (".mp3", "libmp3lame"), (".flac", "flac")])
def test_normalize_compressed_formats(tmp_path: Path, ext: str, codec: str) -> None:
    src = write_wav(tmp_path / "src.wav", [(2.0, True)], rate=48_000 if ext == ".webm" else 44_100)
    encoded = tmp_path / f"enc{ext}"
    ok, _ = audio_mod._run(
        [audio_mod.find_tool("ffmpeg"), "-nostdin", "-loglevel", "error", "-y", "-i", str(src),
         "-c:a", codec, str(encoded)]  # type: ignore[list-item]
    )
    if not ok:
        pytest.skip(f"this ffmpeg build cannot encode {codec}")
    out = normalize_audio(encoded, tmp_path / "out.wav")
    assert out.duration_s == pytest.approx(2.0, abs=0.15)
    assert read_wav_info(out.path).is_normalized  # type: ignore[union-attr]


def test_normalized_wav_needs_no_converter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio_mod, "find_tool", lambda name: None)
    src = write_wav(tmp_path / "in.wav", [(1.0, True)])
    out = normalize_audio(src, tmp_path / "out.wav")
    assert (out.converter, out.duration_s) == ("copy", 1.0)
    # anything else without ffmpeg/afconvert: a clear error
    stereo = write_wav(tmp_path / "st.wav", [(1.0, True)], rate=44_100, channels=2)
    with pytest.raises(AudioError, match="neither ffmpeg nor afconvert"):
        normalize_audio(stereo, tmp_path / "x.wav")


def test_normalize_rejects_short_and_broken_input(tmp_path: Path) -> None:
    short = write_wav(tmp_path / "short.wav", [(0.3, True)])
    with pytest.raises(AudioError, match="too short"):
        normalize_audio(short, tmp_path / "out.wav")
    assert not (tmp_path / "out.wav").exists()
    if HAS_FFMPEG or HAS_AFCONVERT:
        junk = tmp_path / "junk.webm"
        junk.write_bytes(b"definitely not audio" * 10)
        with pytest.raises(AudioError, match="could not decode"):
            normalize_audio(junk, tmp_path / "junk.wav")


@needs_ffmpeg
def test_encode_chunks_cuts_long_audio_at_silences(tmp_path: Path) -> None:
    segments: list[tuple[float, bool]] = []
    for _ in range(3):
        segments += [(19.0, True), (0.8, False)]
    path = write_wav(tmp_path / "long.wav", segments)  # 59.4 s
    chunks = encode_chunks(path, 30.0)
    assert len(chunks) == 3
    for chunk in chunks:
        assert chunk.end_s - chunk.start_s <= 28.0
        assert decoded_seconds(chunk.data_b64) == pytest.approx(chunk.end_s - chunk.start_s, abs=0.01)
    # cuts land inside the pauses (19.0–19.8 s and 38.8–39.6 s)
    assert 19.0 <= chunks[0].end_s <= 19.8 and 38.8 <= chunks[1].end_s <= 39.6
    whole = encode_chunks(path, None)
    assert len(whole) == 1 and decoded_seconds(whole[0].data_b64) == pytest.approx(59.4, abs=0.01)


def test_decode_base64_payload_accepts_data_urls() -> None:
    raw = wav_bytes([(0.1, True)])
    data, mime = decode_base64_payload(
        "data:audio/webm;codecs=opus;base64," + base64.b64encode(raw).decode()
    )
    assert (data, mime) == (raw, "audio/webm")
    unpadded = base64.b64encode(raw).decode().rstrip("=")
    assert decode_base64_payload(unpadded) == (raw, None)
    for bad in ("", "!!!not base64!!!", 42, "data:audio/wav,plain"):
        with pytest.raises(AudioError):
            decode_base64_payload(bad)
    with pytest.raises(AudioError, match="too large"):
        decode_base64_payload(base64.b64encode(b"x" * 2048).decode(), max_bytes=1024)


# ── schema ──────────────────────────────────────────────────────────────


def test_legacy_audio_content_still_renders_as_text() -> None:
    message = UserMessage.model_validate(
        {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "audio", "audio": "transcript"}]}
    )
    assert message.to_openai() == {"role": "user", "content": "hi\ntranscript"}
    plain = UserMessage(content=[TextContent(text="just text")])
    assert Chat(messages=[plain]).to_openai_messages() == [{"role": "user", "content": "just text"}]


def test_file_audio_becomes_reference_parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chats = tmp_path / "chats"
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(chats))
    stored = chats / "c1" / "attachments" / "a_0123456789ab.wav"
    stored.parent.mkdir(parents=True)
    write_wav(stored, [(1.0, True)])
    content = AudioContent(
        path="a_0123456789ab.wav", attachment_id="a_0123456789ab", name="voice.webm", duration_s=1.0
    )
    chat = Chat(id="c1", messages=[UserMessage(content=[TextContent(text="listen"), content])])
    [payload] = chat.to_openai_messages()
    assert payload["content"][0] == {"type": "text", "text": "listen"}
    ref = payload["content"][1]
    assert ref["type"] == "input_audio" and "data" not in ref["input_audio"]
    assert ref["x_audio_ref"] == {"path": str(stored.resolve()), "name": "voice.webm", "duration_s": 1.0}
    assert chat.messages[0].text() == "listen\n[audio attachment: voice.webm, 1.0 s]"
    # round-trips through the chat file format
    again = Chat.model_validate(json.loads(chat.model_dump_json(exclude_none=True)))
    assert again.messages[0].content[1] == content

    # traversal and absolute paths never resolve
    for bad in ("../c2/attachments/x.wav", "/etc/passwd", "a/../../x.wav"):
        assert resolve_audio_path(AudioContent(path=bad), chat_id="c1", workspace=None) is None
    escape = AudioContent(path=".codeagents/../secret.wav", base="workspace")
    assert resolve_audio_path(escape, chat_id=None, workspace=str(tmp_path)) is None
    inside = AudioContent(path=".codeagents/uploads/x.wav", base="workspace")
    assert resolve_audio_path(inside, chat_id=None, workspace=str(tmp_path)) == str(
        (tmp_path / ".codeagents/uploads/x.wav").resolve()
    )


def test_materialize_and_placeholders(clip: Path) -> None:
    listens = AudioCaps(True, 30.0, "family")
    out, report = materialize_audio(audio_messages(clip), listens)
    parts = out[1]["content"]
    assert parts[0] == {"type": "text", "text": "What is said?"}
    assert parts[1]["type"] == "input_audio" and parts[1]["input_audio"]["format"] == "wav"
    assert "x_audio_ref" not in parts[1]
    assert not parts[1]["input_audio"]["data"].startswith("data:")
    assert base64.b64decode(parts[1]["input_audio"]["data"])[:4] == b"RIFF"
    assert (report.clips, report.chunks, report.degraded) == (1, 1, 0)

    deaf, report = materialize_audio(audio_messages(clip), AudioCaps(False, 30.0, "runtime"))
    assert deaf[1]["content"] == (
        "What is said?\n[audio attachment: clip.wav, 3.0 s — this model cannot listen to audio]"
    )
    assert report.degraded == 1 and "cannot listen" in report.notice("m")

    missing, report = materialize_audio(audio_messages(None), listens)
    assert "recording file is missing" in missing[1]["content"]

    plain = [{"role": "user", "content": "hi"}]
    assert materialize_audio(plain, listens)[0] is plain


def test_replay_budget_keeps_the_newest_recordings(clip: Path) -> None:
    messages = [
        {"role": "user", "content": [audio_ref_part(path=str(clip), name="old.wav", duration_s=3.0)]},
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": [audio_ref_part(path=str(clip), name="new.wav", duration_s=3.0)]},
    ]
    out, report = materialize_audio(messages, AudioCaps(True, 30.0, "family"), max_replay_s=4.0)
    assert out[2]["content"][0]["type"] == "input_audio"
    assert "old.wav" in out[0]["content"] and "not replayed" in out[0]["content"]
    assert (report.clips, report.skipped, report.degraded) == (1, 1, 0)
    assert report.notice("m") == ""  # by design, not worth a warning on every turn


def test_token_budget_counts_audio_by_duration(clip: Path) -> None:
    budget = TokenBudget()
    text_only = budget.estimate_raw(messages=[{"role": "user", "content": "What is said?"}])
    with_ref = budget.estimate_raw(messages=audio_messages(clip, duration=10.0)[1:])
    assert 250 <= with_ref - text_only <= 280  # 25 tokens/s, not the path's JSON
    materialized, _ = materialize_audio(audio_messages(clip), AudioCaps(True, 30.0, "family"))
    sent = budget.estimate_raw(messages=materialized[1:])
    assert sent - text_only < 120  # 3 s of audio ≈ 75 tokens, not 130 kB of base64


def test_redaction_shortens_audio_and_images() -> None:
    payload = {
        "model": "m",
        "messages": [
            {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "A" * 5000, "format": "wav"}}]},
            {"role": "user", "content": "x", "images": ["B" * 5000]},
        ],
    }
    out = redact_audio_payload(payload)
    assert out["messages"][0]["content"][0]["input_audio"]["data"] == "<5000 chars base64>"
    assert out["messages"][1]["images"] == ["<5000 chars base64>"]
    assert payload["messages"][0]["content"][0]["input_audio"]["data"] == "A" * 5000  # untouched
    malformed = {"messages": [{"content": [{"type": "input_audio", "input_audio": "sensitive"}]}]}
    assert "sensitive" not in str(redact_audio_payload(malformed))
    assert redact_audio_payload({"model": "m"}) == {"model": "m"}


# ── provider payloads ───────────────────────────────────────────────────


def test_openai_compat_sends_input_audio_parts(fixed_params: None, clip: Path) -> None:
    opener = FakeOpener({"/chat/completions": lambda: FakeResponse(lines=SSE_OK)})
    provider = make_provider(OpenAICompatProvider, opener, base_url="http://127.0.0.1:9999/v1")
    events = list(provider.chat_stream(model=profile("gemma4:e4b"), messages=audio_messages(clip)))
    assert [e["type"] for e in events] == ["delta", "done"]
    body = opener.calls("/chat/completions")[0]["body"]
    content = body["messages"][1]["content"]
    assert content[0] == {"type": "text", "text": "What is said?"}
    assert content[1] == {
        "type": "input_audio",
        "input_audio": {"data": content[1]["input_audio"]["data"], "format": "wav"},
    }
    assert decoded_seconds(content[1]["input_audio"]["data"]) == pytest.approx(3.0)
    assert "reasoning_effort" not in body  # generic server: thinking untouched
    # logs never carry the base64
    logged = provider.logger.entries[0].payload
    assert logged["messages"][1]["content"][1]["input_audio"]["data"].endswith("chars base64>")


def test_openai_compat_ollama_detects_audio_and_disables_thinking(fixed_params: None, clip: Path) -> None:
    opener = FakeOpener(
        {
            "/api/show": lambda: FakeResponse(body={"capabilities": ["completion", "audio", "thinking"]}),
            "/chat/completions": lambda: FakeResponse(lines=SSE_OK),
        }
    )
    provider = make_provider(OpenAICompatProvider, opener, base_url="http://127.0.0.1:11434/v1")
    model = profile("gemma4:e4b")
    for _ in range(2):
        list(provider.chat_stream(model=model, messages=audio_messages(clip), reasoning_effort="high"))
    shows = opener.calls("/api/show")
    assert len(shows) == 1  # cached
    assert shows[0]["url"] == "http://127.0.0.1:11434/api/show"
    assert shows[0]["body"] == {"model": "gemma4:e4b"}
    body = opener.calls("/chat/completions")[-1]["body"]
    assert body["reasoning_effort"] == "none"
    assert body["messages"][1]["content"][1]["type"] == "input_audio"


def test_openai_compat_degrades_when_ollama_reports_no_audio(fixed_params: None, clip: Path) -> None:
    # Ollama 0.32.5: gemma4:e4b has no "audio" capability.
    opener = FakeOpener(
        {
            "/api/show": lambda: FakeResponse(body={"capabilities": ["completion", "tools", "thinking"]}),
            "/chat/completions": lambda: FakeResponse(lines=SSE_OK),
        }
    )
    provider = make_provider(OpenAICompatProvider, opener, base_url="http://127.0.0.1:11434/v1")
    events = list(provider.chat_stream(model=profile("gemma4:e4b"), messages=audio_messages(clip)))
    assert events[0]["type"] == "notice" and "cannot listen" in events[0]["message"]
    body = opener.calls("/chat/completions")[0]["body"]
    assert body["messages"][1]["content"] == (
        "What is said?\n[audio attachment: clip.wav, 3.0 s — this model cannot listen to audio]"
    )
    assert "reasoning_effort" not in body
    assert provider.audio_caps(profile("gemma4:e4b")).source == "runtime"


def test_unknown_model_gets_a_placeholder(fixed_params: None, clip: Path) -> None:
    opener = FakeOpener({"/chat/completions": lambda: FakeResponse(lines=SSE_OK)})
    provider = make_provider(OpenAICompatProvider, opener, base_url="https://api.example.com/v1")
    list(provider.chat_stream(model=profile("qwen3.6:27b"), messages=audio_messages(clip)))
    content = opener.calls("/chat/completions")[0]["body"]["messages"][1]["content"]
    assert isinstance(content, str) and "cannot listen" in content


def test_config_caps_and_provider_quirk_override_detection(fixed_params: None, clip: Path) -> None:
    opener = FakeOpener(
        {
            "/api/show": lambda: FakeResponse(body={"capabilities": ["completion"]}),
            "/chat/completions": lambda: FakeResponse(lines=SSE_OK),
        }
    )
    provider = make_provider(OpenAICompatProvider, opener, base_url="http://127.0.0.1:11434/v1")
    caps = provider.audio_caps(profile("my-omni", caps=("audio_in",)))
    assert caps == AudioCaps(True, 30.0, "config")
    assert not opener.calls("/api/show")  # declared caps skip the probe
    deaf = make_provider(
        OpenAICompatProvider, FakeOpener({}), base_url="http://127.0.0.1:8081/v1", quirks={"audio_in": False}
    )
    assert deaf.audio_caps(profile("gemma4:e4b")) == AudioCaps(False, 30.0, "runtime")


def test_llama_server_props_and_per_family_chunking(fixed_params: None, tmp_path: Path) -> None:
    long = write_wav(tmp_path / "long.wav", [(65.0, True)])
    opener = FakeOpener(
        {
            "/props": lambda: FakeResponse(body={"modalities": {"vision": False, "audio": True}}),
            "/chat/completions": lambda: FakeResponse(lines=SSE_OK),
        }
    )
    provider = make_provider(
        OpenAICompatProvider, opener, base_url="http://127.0.0.1:8080/v1", quirks={"server": "llama.cpp"}
    )
    list(provider.chat_stream(model=profile("gemma-4-e4b-it"), messages=audio_messages(long, duration=65.0)))
    gemma_parts = opener.calls("/chat/completions")[0]["body"]["messages"][1]["content"][1:]
    seconds = [decoded_seconds(p["input_audio"]["data"]) for p in gemma_parts]
    assert len(seconds) == 3 and max(seconds) <= 28.0
    list(provider.chat_stream(model=profile("qwen3-omni-30b-a3b"), messages=audio_messages(long, duration=65.0)))
    qwen_parts = opener.calls("/chat/completions")[1]["body"]["messages"][1]["content"][1:]
    assert len(qwen_parts) == 1 and decoded_seconds(qwen_parts[0]["input_audio"]["data"]) == pytest.approx(65.0)
    assert opener.calls("/props")[0]["url"] == "http://127.0.0.1:8080/props"


def test_ollama_native_sends_audio_in_images_without_thinking(fixed_params: None, clip: Path) -> None:
    opener = FakeOpener(
        {
            "/api/show": lambda: FakeResponse(body={"capabilities": ["completion", "audio"]}),
            "/api/chat": lambda: FakeResponse(lines=NDJSON_OK),
            "/api/ps": lambda: FakeResponse(body={}),
        }
    )
    provider = make_provider(OllamaNativeProvider, opener, kind="ollama")
    list(provider.chat_stream(model=profile("gemma4:e4b"), messages=audio_messages(clip), reasoning_effort="high"))
    body = opener.calls("/api/chat")[0]["body"]
    user = body["messages"][1]
    assert user["content"] == "What is said?"
    assert len(user["images"]) == 1 and base64.b64decode(user["images"][0])[:4] == b"RIFF"
    assert body["think"] is False
    assert provider.logger.entries[0].payload["messages"][1]["images"][0].endswith("chars base64>")


def test_ollama_native_without_audio_capability(fixed_params: None, clip: Path) -> None:
    opener = FakeOpener(
        {
            "/api/show": lambda: FakeResponse(body={"capabilities": ["completion", "thinking"]}),
            "/api/chat": lambda: FakeResponse(lines=NDJSON_OK),
            "/api/ps": lambda: FakeResponse(body={}),
        }
    )
    provider = make_provider(OllamaNativeProvider, opener, kind="ollama")
    events = list(provider.chat_stream(model=profile("gemma4:e4b"), messages=audio_messages(clip), reasoning_effort="high"))
    assert events[0]["type"] == "notice"
    user = opener.calls("/api/chat")[0]["body"]["messages"][1]
    assert "images" not in user and "cannot listen" in user["content"]
    assert opener.calls("/api/chat")[0]["body"]["think"] is True


def test_anthropic_gets_text_placeholder(fixed_params: None, clip: Path) -> None:
    provider = make_provider(
        AnthropicProvider, FakeOpener({}), kind="anthropic", base_url="https://api.anthropic.com",
        auth_scheme="x-api-key",
    )
    model = profile("claude-x", caps=("audio_in",))  # declared caps can't add an audio API
    payload = provider.build_payload(model=model, messages=audio_messages(clip))
    assert payload["system"][0]["text"] == "sys"
    [user] = payload["messages"]
    assert user["content"][0]["type"] == "text"
    assert "this model cannot listen to audio" in user["content"][0]["text"]
    assert provider.audio_caps(model).can_listen is False


# ── agent loop ──────────────────────────────────────────────────────────


def test_agent_loop_passes_references_and_surfaces_notice_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import textwrap

    from codeagents.core.config import load_app_config
    from codeagents.core.orchestrator import AgentCore

    config_path = tmp_path / "models.toml"
    config_path.write_text(
        textwrap.dedent(
            """
            [runtime]
            base_url = "http://localhost:11434/v1"
            default_model = "general"

            [providers.cloud]
            base_url = "https://api.example-llm.com/v1"

            [models.general]
            name = "gemma4:31b"

            [models.big]
            name = "big-model-1"
            provider = "cloud"
            context_tokens = 100000

            [stt]
            engine = "off"
            """
        ),
        encoding="utf-8",
    )
    agent = AgentCore(workspace=Workspace.from_path(tmp_path), config=load_app_config(config_path))
    cloud = agent.runtime.providers.get("cloud")
    turns = iter(
        [
            [{"type": "tool_call", "name": "safe_shell", "arguments": '{"command": "id"}'}],
            [{"type": "delta", "content": "done"}],
        ]
    )
    seen: list[list[dict[str, Any]]] = []

    def fake_stream(**kwargs: Any):
        seen.append(kwargs["messages"])
        yield {"type": "notice", "level": "warn", "message": "1 audio attachment sent as a placeholder."}
        yield from next(turns)
        yield {"type": "done"}

    monkeypatch.setattr(cloud, "chat_stream", fake_stream)
    uploads = tmp_path / ".codeagents" / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    write_wav(uploads / "q.wav", [(1.0, True)])
    chat = Chat(
        messages=[
            UserMessage(
                content=[
                    TextContent(text="hi"),
                    AudioContent(path=".codeagents/uploads/q.wav", base="workspace", name="q.wav", duration_s=1.0),
                ]
            )
        ],
        meta={"mode": "ask", "workspace": str(tmp_path)},
    )
    events = list(agent.complete_chat_stream(chat, task="big"))
    notices = [e for e in events if e.type == "notice" and "placeholder" in e.message]
    assert len(notices) == 1
    assert len(seen) == 2
    user = next(m for m in seen[0] if m.get("role") == "user")
    assert user["content"][1]["x_audio_ref"]["path"] == str((tmp_path / ".codeagents/uploads/q.wav").resolve())


# ── HTTP: attachments, messages, transcription ──────────────────────────


class FakeAudioRuntime:
    """Just enough RoutedRuntime for /audio/transcribe and /audio/models."""

    def __init__(self, listening: set[str], installed: list[str] | None = None) -> None:
        self.listening = listening
        self.installed = installed or []
        self.calls: list[dict[str, Any]] = []

    def audio_caps(self, model: ModelProfile) -> AudioCaps:
        return AudioCaps(model.name in self.listening, 30.0, "runtime")

    def list_models(self) -> list[str]:
        return list(self.installed)

    def chat(self, *, model: ModelProfile, chat: Chat, reasoning_effort: str | None = None) -> str:
        messages = chat.to_openai_messages()
        ref = messages[-1]["content"][-1]["x_audio_ref"]
        self.calls.append(
            {
                "model": model.name,
                "reasoning_effort": reasoning_effort,
                "messages": messages,
                "file_ok": read_wav_info(ref["path"]) is not None,
            }
        )
        return '"hello world"'


class FakeRouter:
    def for_task(self, name: str | None) -> ModelProfile:
        return profile(name or "general", provider=None)


class AudioHarness:
    def __init__(self, tmp_path: Path, runtime: FakeAudioRuntime) -> None:
        self.ws = tmp_path / "pinned"
        self.ws.mkdir()
        self.factory = FakeFactory(say("I heard you"))
        store = ChatStore(root=tmp_path / "chats")
        projects = ProjectStore(tmp_path / "projects.json")
        config = SimpleNamespace(
            models={
                "general": profile("gemma4:31b", provider=None),
                "listen": profile("gemma4:e4b", provider=None),
            },
            runtime=SimpleNamespace(default_provider="default"),
            # Only the chat model transcribes here (no in-process ASR engine).
            stt=SttConfig(engine="native"),
        )

        class H(AgentRequestHandler):
            pass

        H.agent = SimpleNamespace(  # type: ignore[assignment]
            workspace=Workspace.from_path(self.ws), runtime=runtime, router=FakeRouter(), config=config
        )
        H.chat_store = store
        H.project_store = projects
        H.request_logger = ServiceRequestLogger(tmp_path / "requests.jsonl")
        H.allowed_cors_origins = frozenset()
        H.run_manager = RunManager(
            chat_store=store,
            default_workspace=self.ws,
            projects=projects,
            agent_pool=AgentPool(factory=self.factory),
            bus=EventBus(),
            indexer=None,
            flush_interval=0.05,
        )
        self.store = store
        self.runs = H.run_manager
        self.log_path = tmp_path / "requests.jsonl"
        self.server = ReusableThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.host, self.port = self.server.server_address[:2]

    def raw(self, method: str, path: str, body: Any = None, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=20)
        send_headers = dict(headers or {})
        data = None
        if body is not None:
            data = json.dumps(body)
            send_headers["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=send_headers)
        resp = conn.getresponse()
        payload = resp.read()
        out = (resp.status, {k.lower(): v for k, v in resp.getheaders()}, payload)
        conn.close()
        return out

    def request(self, method: str, path: str, body: Any = None) -> tuple[int, dict]:
        status, _, payload = self.raw(method, path, body)
        return status, (json.loads(payload) if payload else {})

    def events(self, chat_id: str) -> list[dict]:
        status, _, payload = self.raw("GET", f"/chats/{chat_id}/events?after=0")
        assert status == 200
        return [json.loads(line) for line in payload.decode().splitlines() if line.strip()]

    def close(self) -> None:
        self.runs.shutdown(timeout=2)
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def audio_harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Chat attachments resolve under the global chats dir; point it here.
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    h = AudioHarness(tmp_path, FakeAudioRuntime({"gemma4:e4b"}))
    yield h
    h.close()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def test_attachment_upload_message_and_history(audio_harness: AudioHarness) -> None:
    h = audio_harness
    chat = h.store.create(title="voice")
    recording = wav_bytes([(1.0, True), (0.5, False), (1.0, True)])
    status, att = h.request(
        "POST",
        f"/chats/{chat.id}/attachments",
        {"filename": "question.wav", "content_base64": _b64(recording), "mime": "audio/wav"},
    )
    assert status == 200, att
    assert set(att) == {"attachment_id", "kind", "name", "mime", "bytes", "duration_s"}
    assert att["kind"] == "audio" and att["name"] == "question.wav"
    assert att["duration_s"] == 2.5 and att["bytes"] == len(recording)
    folder = h.store.root / chat.id / "attachments"
    assert (folder / f"{att['attachment_id']}.wav").is_file()
    # the request log keeps a size stub, not the recording (logged after the reply)
    wait_for(lambda: h.log_path.is_file() and "/attachments" in h.log_path.read_text())
    log = h.log_path.read_text()
    assert _b64(recording) not in log and "chars>" in log

    status, body = h.request(
        "POST", f"/chats/{chat.id}/messages", {"text": "What did I say?", "attachments": [att["attachment_id"]]}
    )
    assert status == 202, body
    events = h.events(chat.id)
    start = events[0]
    assert start["type"] == "run_start" and start["user_text"] == "What did I say?"
    assert start["attachments"] == [att]
    assert events[-1]["type"] == "run_end" and events[-1]["status"] == "completed"

    _, detail = h.request("GET", f"/chats/{chat.id}")
    user = detail["chat"]["messages"][0]
    assert user["content"][0] == {"type": "text", "text": "What did I say?", "trainable": False}
    audio = user["content"][1]
    assert audio["type"] == "audio" and audio["attachment_id"] == att["attachment_id"]
    assert audio["path"] == f"{att['attachment_id']}.wav" and audio["duration_s"] == 2.5

    # what the agent got resolves to the stored WAV
    sent_chat, _task = h.factory.agents[0].calls[0]
    ref = sent_chat.to_openai_messages()[-1]["content"][1]["x_audio_ref"]
    assert ref["path"] == str((folder / f"{att['attachment_id']}.wav").resolve())

    # deleting the chat removes its recordings
    assert h.request("DELETE", f"/chats/{chat.id}")[0] == 200
    assert not folder.exists()


def test_voice_only_message_and_errors(audio_harness: AudioHarness) -> None:
    h = audio_harness
    chat = h.store.create(title="voice")
    data_url = "data:audio/wav;base64," + _b64(wav_bytes([(1.0, True)]))
    status, att = h.request("POST", f"/chats/{chat.id}/attachments", {"content_base64": data_url})
    assert status == 200 and att["mime"] == "audio/wav" and att["name"] == "recording.wav"

    assert h.request("POST", f"/chats/{chat.id}/messages", {"attachments": [att["attachment_id"]]})[0] == 202
    wait_for(lambda: not h.runs.is_active(chat.id))
    assert h.events(chat.id)[0]["user_text"] == ""
    stored = h.store.load(chat.id).messages[0]
    assert [c.type for c in stored.content] == ["audio"]

    bad = [
        ({"text": "x", "attachments": ["a_000000000000"]}, 400),  # unknown id
        ({"text": "x", "attachments": ["../../etc"]}, 400),
        ({"attachments": "a_000000000000"}, 400),
        ({}, 400),
    ]
    for body, expected in bad:
        assert h.request("POST", f"/chats/{chat.id}/messages", body)[0] == expected, body
    wav = _b64(wav_bytes([(1.0, True)]))
    assert h.request("POST", "/chats/missing/attachments", {"content_base64": wav}) == (
        404, {"error": "chat_not_found"}
    )
    status, body = h.request(
        "POST", f"/chats/{chat.id}/attachments", {"content_base64": wav, "mime": "image/png"}
    )
    assert status == 400 and "only audio" in body["error"]
    status, body = h.request(
        "POST", f"/chats/{chat.id}/attachments", {"content_base64": _b64(wav_bytes([(0.2, True)]))}
    )
    assert status == 400 and "too short" in body["error"]
    assert h.request("POST", f"/chats/{chat.id}/attachments", {})[0] == 400


def test_rejected_uploads_never_log_the_file(audio_harness: AudioHarness) -> None:
    h = audio_harness
    recording = _b64(wav_bytes([(1.0, True)]))
    for path, expected in (
        ("/chats/deadbeef0000/attachments", 404),  # no such chat
        ("/chats/bad..id/attachments", 400),  # malformed id
        ("/chat/upload", 400),  # legacy upload without a filename
    ):
        status, _ = h.request("POST", path, {"content_base64": recording, "filename": None})
        assert status == expected, path
    wait_for(lambda: h.log_path.is_file() and h.log_path.read_text().count("\n") >= 3)
    log = h.log_path.read_text()
    assert recording not in log and recording[:200] not in log
    entries = [json.loads(line) for line in log.splitlines()]
    assert [e["status"] for e in entries] == [404, 400, 400]
    assert all(e["payload"]["content_base64"] == f"<{len(recording)} chars>" for e in entries)


def test_attachment_download_with_ranges(audio_harness: AudioHarness) -> None:
    h = audio_harness
    chat = h.store.create(title="voice")
    recording = wav_bytes([(1.0, True)])
    _, att = h.request(
        "POST", f"/chats/{chat.id}/attachments", {"content_base64": _b64(recording), "mime": "audio/wav"}
    )
    url = f"/chats/{chat.id}/attachments/{att['attachment_id']}"
    status, headers, body = h.raw("GET", url)
    assert status == 200 and body == recording
    assert headers["content-type"] == "audio/wav" and headers["accept-ranges"] == "bytes"
    status, headers, body = h.raw("GET", url, headers={"Range": "bytes=0-1"})
    assert status == 206 and body == recording[:2]
    assert headers["content-range"] == f"bytes 0-1/{len(recording)}"
    status, headers, body = h.raw("GET", url, headers={"Range": "bytes=-3"})
    assert (status, body) == (206, recording[-3:])
    assert headers["content-range"] == f"bytes {len(recording)-3}-{len(recording)-1}/{len(recording)}"
    status, headers, body = h.raw("GET", url, headers={"Range": f"bytes={len(recording)}-"})
    assert (status, body) == (200, recording)
    assert "content-range" not in headers
    status, headers, body = h.raw("GET", url + "?format=wav")
    assert status == 200 and wav_header(body)[:3] == (1, 16_000, 2)
    assert h.raw("GET", f"/chats/{chat.id}/attachments/a_ffffffffffff")[0] == 404
    assert h.raw("GET", f"/chats/{chat.id}/attachments/..%2F..%2Fchat.json")[0] == 404


def test_transcribe_endpoint(audio_harness: AudioHarness) -> None:
    h = audio_harness
    runtime: FakeAudioRuntime = h.server.RequestHandlerClass.agent.runtime  # type: ignore[attr-defined]
    recording = "data:audio/wav;base64," + _b64(wav_bytes([(1.5, True)]))
    status, body = h.request("POST", "/audio/transcribe", {"content_base64": recording, "language": "ru"})
    assert status == 200, body
    assert body == {"text": "hello world", "model": "gemma4:e4b", "duration_s": 1.5, "engine": "native"}
    [call] = runtime.calls
    assert call["model"] == "gemma4:e4b" and call["reasoning_effort"] == "none" and call["file_ok"]
    assert "ru" in call["messages"][0]["content"]

    status, body = h.request(
        "POST", "/audio/transcribe", {"content_base64": recording, "model": "gemma4:31b"}
    )
    assert status == 400 and body["error"] == "model_cannot_listen"

    runtime.listening.clear()
    status, body = h.request("POST", "/audio/transcribe", {"content_base64": recording})
    assert status == 503 and body["error"] == "no_audio_model" and "docs/audio.md" in body["message"]
    assert h.request("POST", "/audio/transcribe", {"content_base64": "%%%"})[0] == 400


def test_transcribe_finds_installed_audio_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    runtime = FakeAudioRuntime({"qwen3-omni-30b-a3b"}, installed=["llama3:8b", "qwen3-omni-30b-a3b"])
    h = AudioHarness(tmp_path, runtime)
    try:
        status, body = h.request("GET", "/audio/models")
        assert status == 200
        names = {row["name"]: row for row in body["models"]}
        assert set(names) == {"gemma4:31b", "gemma4:e4b", "qwen3-omni-30b-a3b"}  # llama3 is no audio family
        assert names["qwen3-omni-30b-a3b"]["can_listen"] is True
        assert body["transcribe_model"] == "qwen3-omni-30b-a3b"
        status, one = h.request("GET", "/audio/models?model=gemma4:e4b")
        assert [row["name"] for row in one["models"]] == ["gemma4:e4b"]
        assert one["models"][0]["can_listen"] is False

        recording = _b64(wav_bytes([(1.0, True)]))
        status, body = h.request("POST", "/audio/transcribe", {"content_base64": recording})
        assert status == 200 and body["model"] == "qwen3-omni-30b-a3b"
    finally:
        h.close()


# ── CLI ─────────────────────────────────────────────────────────────────


def test_cli_ask_with_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from codeagents import cli

    seen: list[dict[str, Any]] = []

    class FakeRouted:
        def __init__(self, config: Any) -> None:
            pass

        def audio_caps(self, model: ModelProfile) -> AudioCaps:
            return AudioCaps(True, 30.0, "runtime")

        def chat(self, *, model: ModelProfile, chat: Chat, reasoning_effort: str | None = None) -> str:
            messages = chat.to_openai_messages()
            ref = messages[-1]["content"][-1]["x_audio_ref"]
            seen.append({"model": model.name, "messages": messages, "exists": Path(ref["path"]).is_file()})
            return "Paris"

    monkeypatch.setattr(cli, "RoutedRuntime", FakeRouted)
    monkeypatch.chdir(tmp_path)
    recording = write_wav(tmp_path / "q.wav", [(1.5, True)])
    cli.ask("Answer the question.", model_key="gemma4:e4b", audio=[recording])
    out = capsys.readouterr()
    assert out.out.strip() == "Paris"
    assert "q.wav, 1.5 s" in out.err
    [call] = seen
    assert call["model"] == "gemma4:e4b" and call["exists"]
    assert call["messages"][-1]["content"][0] == {"type": "text", "text": "Answer the question."}
    assert not (tmp_path / ".codeagents").exists()  # recordings went to a throwaway dir
