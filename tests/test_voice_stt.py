"""Voice messages: speech-to-text first, then the chosen or auto model (add-voice).

Engines are fakes registered in ``stt.ENGINES``; no model is loaded or called.
"""

from __future__ import annotations

import math
import sys
import textwrap
import types
import wave
from array import array
from pathlib import Path
from typing import Any

import pytest

from codeagents.core import stt
from codeagents.core.audio import NoAudioModelError
from codeagents.core.chat_attachments import (
    audio_content_from_attachment,
    chat_attachments_dir,
    load_attachment,
    public_attachment,
    store_audio_bytes,
)
from codeagents.core.config import SttConfig, load_app_config
from codeagents.core.schemas import AssistantMessage, AudioContent, Chat, TextContent, UserMessage
from codeagents.core.stream_events import stream_event_to_json
from codeagents.core.workspace import Workspace


def wav_bytes(seconds: float = 1.0) -> bytes:
    samples = array("h", (int(8000 * math.sin(2 * math.pi * 400 * i / 16_000))
                          for i in range(int(seconds * 16_000))))
    import io

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16_000)
        writer.writeframes(samples.tobytes())
    return buffer.getvalue()


WEATHER = "Алло, привет. Слушай, можешь мне найти погоду в Москве за сегодня?"


class FakeEngine(stt.Engine):
    name = "qwen3-asr"
    text = WEATHER
    calls: list[str] = []
    fail: Exception | None = None

    @classmethod
    def installed(cls) -> bool:
        return True

    def model_name(self) -> str:
        return "fake-asr"

    def transcribe(self, wav: Path, *, language: str = "", **context: Any) -> stt.Transcript:
        type(self).calls.append(str(wav))
        if type(self).fail is not None:
            raise type(self).fail
        return stt.Transcript(text=type(self).text, engine=self.name, model="fake-asr", language="Russian")


class FakeNative(stt.Engine):
    name = "native"
    calls: list[dict[str, Any]] = []

    def transcribe(self, wav: Path, *, language: str = "", **context: Any) -> stt.Transcript:
        type(self).calls.append(context)
        return stt.Transcript(text="native text", engine="native", model="gemma4:e4b")


@pytest.fixture
def engines(monkeypatch: pytest.MonkeyPatch) -> dict[str, type[stt.Engine]]:
    FakeEngine.calls, FakeEngine.fail, FakeEngine.text = [], None, WEATHER
    FakeNative.calls = []
    monkeypatch.setitem(stt.ENGINES, "qwen3-asr", FakeEngine)
    monkeypatch.setitem(stt.ENGINES, "native", FakeNative)
    return stt.ENGINES


@pytest.fixture
def chats_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "chats"
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(root))
    return root


def _voice_chat(chats_dir: Path, *, text: str = "", chat_id: str = "c0ffee000000000000000001",
                mode: str = "agent") -> tuple[Chat, dict[str, Any]]:
    meta = store_audio_bytes(chat_attachments_dir(chats_dir, chat_id), wav_bytes(), filename="v.wav")
    content: list[Any] = [TextContent(text=text)] if text else []
    content.append(audio_content_from_attachment(meta))
    chat = Chat(id=chat_id, messages=[UserMessage(index=0, content=content)], meta={"mode": mode})
    return chat, meta


# ── engines ─────────────────────────────────────────────────────────────


def test_engine_order(engines: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    assert stt.engine_order(SttConfig(engine="auto")) == ["qwen3-asr", "native"]
    assert stt.engine_order(SttConfig(engine="native")) == ["native"]
    assert stt.engine_order(SttConfig(engine="off")) == []
    # GigaAM is offered only where torch and gigaam already are.
    monkeypatch.setattr(stt.GigaAmEngine, "installed", classmethod(lambda cls: False))
    assert stt.engine_order(SttConfig(engine="gigaam")) == ["native"]
    assert stt.describe(SttConfig()) == {"engine": "qwen3-asr", "model": "fake-asr"}
    assert stt.describe(SttConfig(engine="native")) is None


def test_transcribe_file_falls_through(engines: Any, tmp_path: Path) -> None:
    wav = tmp_path / "v.wav"
    wav.write_bytes(wav_bytes())
    FakeEngine.fail = RuntimeError("weights missing")
    result = stt.transcribe_file(wav, stt=SttConfig(), runtime=1, router=2, config=3)
    assert result.engine == "native" and result.text == "native text"
    assert FakeNative.calls == [{"runtime": 1, "router": 2, "config": 3}]


def test_transcribe_file_errors(engines: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wav = tmp_path / "v.wav"
    wav.write_bytes(wav_bytes())

    class NoListener(FakeNative):
        def transcribe(self, wav: Path, *, language: str = "", **context: Any) -> stt.Transcript:
            raise NoAudioModelError("nobody listens")

    monkeypatch.setitem(stt.ENGINES, "native", NoListener)
    FakeEngine.fail = RuntimeError("weights missing")
    with pytest.raises(stt.SttError) as info:
        stt.transcribe_file(wav, stt=SttConfig())
    assert set(info.value.errors) == {"qwen3-asr", "native"}
    # Only the native engine: its own error (HTTP maps it to no_audio_model).
    with pytest.raises(NoAudioModelError):
        stt.transcribe_file(wav, stt=SttConfig(engine="native"))
    with pytest.raises(stt.SttError, match="off"):
        stt.transcribe_file(wav, stt=SttConfig(engine="off"))


def test_gigaam_cuts_long_recordings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[float] = []

    class Model:
        def transcribe(self, path: str) -> str:
            with wave.open(path, "rb") as reader:
                seen.append(reader.getnframes() / reader.getframerate())
            return "часть"

    fake = types.ModuleType("gigaam")
    fake.load_model = lambda name: Model()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gigaam", fake)
    wav = tmp_path / "long.wav"
    wav.write_bytes(wav_bytes(60.0))
    result = stt.GigaAmEngine(SttConfig(keep_loaded_s=0)).transcribe(wav)
    assert result.engine == "gigaam" and result.text.startswith("часть часть")
    assert len(seen) >= 3 and max(seen) <= stt.GIGAAM_MAX_CLIP_S


def test_models_that_cannot_listen_get_the_transcript(tmp_path: Path) -> None:
    from codeagents.core.audio import AudioCaps, audio_ref_part, materialize_audio

    clip = tmp_path / "v.wav"
    clip.write_bytes(wav_bytes())
    messages = [{"role": "user", "content": [
        audio_ref_part(path=str(clip), name="v.wav", duration_s=1.0, transcript=WEATHER)
    ]}]
    out, report = materialize_audio(messages, AudioCaps(False, source="runtime"))
    assert out[0]["content"] == f"[voice message: v.wav, 1.0 s; speech-to-text transcript]\n{WEATHER}"
    assert report.transcribed == 1 and report.degraded == 0 and report.notice("m") == ""
    # A model that listens still hears the recording itself.
    out, report = materialize_audio(messages, AudioCaps(True, 30.0, "runtime"))
    assert out[0]["content"][0]["type"] == "input_audio" and report.clips == 1


# ── chats ───────────────────────────────────────────────────────────────


def test_transcribe_chat_fills_the_message_and_the_attachment(engines: Any, chats_dir: Path) -> None:
    chat, meta = _voice_chat(chats_dir)
    rows = list(stt.transcribe_chat(chat, stt=SttConfig()))
    assert [r["type"] for r in rows] == ["notice", "transcript"]
    assert rows[1]["text"] == WEATHER and rows[1]["attachment_id"] == meta["attachment_id"]
    audio = chat.messages[0].content[0]
    assert isinstance(audio, AudioContent) and audio.audio == WEATHER
    stored = load_attachment(chat_attachments_dir(chats_dir, chat.id), meta["attachment_id"])
    assert stored["transcript"] == WEATHER and stored["transcript_engine"]["engine"] == "qwen3-asr"
    assert public_attachment(stored)["transcript"] == WEATHER
    # Re-attaching the recording reuses the transcript; nothing is redone.
    assert audio_content_from_attachment(stored).audio == WEATHER
    assert list(stt.transcribe_chat(chat, stt=SttConfig())) == []
    assert len(FakeEngine.calls) == 1


def test_transcribe_chat_reports_failures(engines: Any, chats_dir: Path) -> None:
    chat, _ = _voice_chat(chats_dir)
    FakeEngine.fail = RuntimeError("boom")
    rows = list(stt.transcribe_chat(chat, stt=SttConfig(engine="qwen3-asr"), skip_native=True))
    assert rows[-1]["type"] == "notice" and "could not transcribe" in rows[-1]["message"]
    assert chat.messages[0].content[0].audio == ""


# ── agent loop ──────────────────────────────────────────────────────────

CONFIG = """
[runtime]
base_url = "http://localhost:11434/v1"
default_model = "general"

[stt]
engine = "auto"

[models.general]
name = "gemma4:31b"

[models.code]
name = "qwen3.8:27b-mlx"
reasoning_effort = "medium"

[models.listen]
name = "gemma4:e4b"
caps = ["audio_in"]
"""


def _agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str = CONFIG):
    from codeagents.core.orchestrator import AgentCore

    path = tmp_path / "models.toml"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    (tmp_path / "ws").mkdir(exist_ok=True)
    agent = AgentCore(workspace=Workspace.from_path(tmp_path / "ws"), config=load_app_config(path))
    seen: list[dict[str, Any]] = []

    def fake_stream(**kwargs: Any):
        seen.append(kwargs)
        yield {"type": "delta", "content": "Сейчас посмотрю."}
        yield {"type": "done"}

    monkeypatch.setattr(agent.runtime, "chat_stream", fake_stream)
    monkeypatch.setattr(agent.runtime, "loaded_context_length", lambda _m: None)
    monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _m: None)
    monkeypatch.setattr(agent.router, "_installed_names", lambda *_a: None)
    return agent, seen


def test_voice_message_is_transcribed_then_auto_routed(
    engines: Any, chats_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, seen = _agent(tmp_path, monkeypatch)
    chat, meta = _voice_chat(chats_dir)
    rows = [stream_event_to_json(e) for e in agent.complete_chat_stream(chat, task="auto")]
    types_ = [r["type"] for r in rows]
    assert types_.index("transcript") < types_.index("model_info")
    info = next(r for r in rows if r["type"] == "model_info")
    assert info["model"] == "gemma4:31b" and info["auto"] is True
    assert "voice transcript" in info["reason"] and info["profile"] == "general"
    # The strong model gets the transcript, not "this model cannot listen".
    [call] = seen
    user = next(m for m in call["messages"] if m.get("role") == "user")
    [ref] = [part["x_audio_ref"] for part in user["content"] if "x_audio_ref" in part]
    assert ref["transcript"] == WEATHER
    assert chat.messages[0].content[0].audio == WEATHER  # the caller persists this


def test_explicit_listening_model_skips_native_stt(
    engines: Any, chats_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, _ = _agent(tmp_path, monkeypatch, CONFIG.replace('engine = "auto"', 'engine = "native"'))
    monkeypatch.setattr(agent.runtime, "supports_audio", lambda profile: profile.name == "gemma4:e4b")
    chat, _ = _voice_chat(chats_dir)
    rows = [stream_event_to_json(e) for e in agent.complete_chat_stream(chat, task="listen")]
    assert "transcript" not in [r["type"] for r in rows]
    assert FakeNative.calls == []
    # A model that can't listen still gets a transcript from the native engine.
    chat2, _ = _voice_chat(chats_dir, chat_id="c0ffee000000000000000002")
    rows = [stream_event_to_json(e) for e in agent.complete_chat_stream(chat2, task="general")]
    assert "transcript" in [r["type"] for r in rows] and len(FakeNative.calls) == 1


def test_stt_off_leaves_recordings_alone(
    engines: Any, chats_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, _ = _agent(tmp_path, monkeypatch, CONFIG.replace('engine = "auto"', 'engine = "off"'))
    chat, _ = _voice_chat(chats_dir, text="hi")
    rows = [stream_event_to_json(e) for e in agent.complete_chat_stream(chat, task="general")]
    assert "transcript" not in [r["type"] for r in rows] and FakeEngine.calls == []


def test_explicit_model_info_is_unchanged(
    engines: Any, chats_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, _ = _agent(tmp_path, monkeypatch)
    chat = Chat(id="c1", messages=[UserMessage(index=0, content=[TextContent(text="hi")])])
    rows = [stream_event_to_json(e) for e in agent.complete_chat_stream(chat, task="general")]
    assert rows[0] == {"type": "model_info", "model": "gemma4:31b"}


# ── server: titles, auto stays auto ─────────────────────────────────────


def test_voice_chat_title_uses_the_transcript(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_server_chats_crud import _request, _start_server

    # Patched on the base class: the default runtime may be any adapter
    # (config/models.toml uses native Ollama).
    from codeagents.core.runtime.providers.base import BaseProvider

    captured: dict[str, Any] = {}

    def fake_chat(self, *, model, chat, reasoning_effort=None):
        captured["model"] = model.name
        captured["prompt"] = chat.messages[-1].text()
        return "Погода в Москве сегодня"

    monkeypatch.setattr(BaseProvider, "chat", fake_chat)
    server = _start_server(tmp_path)
    try:
        handler = server.RequestHandlerClass
        monkeypatch.setattr(handler.agent.router, "_installed_names", lambda *_a: None)
        _, created = _request(server, "POST", "/chats", {"title": "New chat"})
        chat_id = created["chat"]["id"]
        store = handler.chat_store
        stored = store.load(chat_id)
        store.save(Chat(id=chat_id, meta=stored.meta, messages=[UserMessage(index=0, content=[
            AudioContent(path="a_000000000001.wav", attachment_id="a_000000000001", audio=WEATHER)
        ])]))
        status, body = _request(server, "POST", f"/chats/{chat_id}/title",
                                {"prompt": "Voice message", "model": "auto"})
        assert status == 200 and body["title"] == "Погода в Москве сегодня"
        assert captured["prompt"] == WEATHER
        # On "auto" the small titles model names the chat.
        assert captured["model"] == load_app_config().models["titles"].name
    finally:
        server.shutdown()
        server.server_close()


def test_auto_run_keeps_last_model_auto(tmp_path: Path) -> None:
    from sessions_fakes import FakeFactory, collect, make_manager, say

    manager = make_manager(tmp_path, FakeFactory(say("Hi", model="gemma4:31b")))
    chat = manager.chat_store.create(title="t")
    manager.start_run(chat.id, text="hello", model="auto")
    collect(manager, chat.id)
    saved = manager.chat_store.load(chat.id)
    assert saved.meta["last_model"] == "auto"
    # The answer still records the model that ran (follow-ups stay on it).
    assert isinstance(saved.messages[1], AssistantMessage) and saved.messages[1].model == "gemma4:31b"
