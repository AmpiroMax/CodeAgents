"""Speech-to-text front end for voice messages (add-voice).

A recording becomes text first; the text then goes to the chosen (or auto)
model, which no longer has to be one of the few small models that can
listen. The user message keeps the recording and gets the transcript
(:attr:`AudioContent.audio`), so the chat shows it, routing and chat titles
use it, and models that can't listen get it instead of a placeholder.

Engines (``[stt].engine`` in ``config/models.toml``; ``auto`` tries them in
this order and falls through on errors):

* ``qwen3-asr`` — Qwen3-ASR-1.7B in-process on MLX via ``mlx-qwen3-asr``
  (``pip install 'codeagents[stt]'``). Russian and English, punctuation
  included. The 8-bit weights (same output as fp16, ~2.5 GB) come from
  Hugging Face on first use and stay loaded for ``[stt].keep_loaded_s``.
* ``gigaam`` — GigaAM-v3 (Russian only, best Russian WER); needs ``torch``
  and ``gigaam`` already installed, offered only then.
* ``native`` — an audio-capable chat model (Gemma 4 E2B/E4B, Qwen3-Omni)
  asked to transcribe (:func:`codeagents.core.audio.transcribe_wav`).

``off`` disables the step; recordings then reach models as before
(natively or as a placeholder).
"""

from __future__ import annotations

import gc
import importlib.util
import platform
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from codeagents.core.config import SttConfig

IN_PROCESS_ENGINES = ("qwen3-asr", "gigaam")
# GigaAM's encoder works on short windows; longer recordings are cut.
GIGAAM_MAX_CLIP_S = 25.0
_LANGUAGES = {"ru": "Russian", "en": "English", "de": "German", "fr": "French", "es": "Spanish",
              "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "it": "Italian", "pt": "Portuguese"}


class SttError(RuntimeError):
    """No engine could transcribe the recording (``errors`` per engine)."""

    def __init__(self, message: str, errors: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.errors = dict(errors or {})


@dataclass(frozen=True)
class Transcript:
    text: str
    engine: str
    model: str
    language: str = ""
    seconds: float = 0.0  # time spent transcribing

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "engine": self.engine,
            "model": self.model,
            "language": self.language,
            "seconds": round(self.seconds, 2),
        }


# ── engines ─────────────────────────────────────────────────────────────


class Engine:
    """One way to turn a 16 kHz mono WAV into text."""

    name = ""

    def __init__(self, config: SttConfig) -> None:
        self.config = config

    @classmethod
    def installed(cls) -> bool:
        return True

    def model_name(self) -> str:
        return ""

    def transcribe(self, wav: Path, *, language: str = "", **context: Any) -> Transcript:
        raise NotImplementedError


class _Holder:
    """A lazily loaded in-process model, released after ``keep_loaded_s`` idle."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.key: str = ""
        self.model: Any = None
        self.timer: threading.Timer | None = None

    def get(self, key: str, load: Callable[[], Any], keep_s: float) -> Any:
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        if self.model is None or self.key != key:
            self.model = None
            gc.collect()
            self.model = load()
            self.key = key
        if keep_s > 0:
            self.timer = threading.Timer(keep_s, self.release)
            self.timer.daemon = True
            self.timer.start()
        return self.model

    def release(self) -> None:
        if not self.lock.acquire(blocking=False):
            return  # in use: the next call re-arms the timer
        try:
            self.model = None
            self.key = ""
            gc.collect()
            try:
                import mlx.core as mx  # type: ignore

                mx.clear_cache()
            except Exception:
                pass
        finally:
            self.lock.release()


class Qwen3AsrEngine(Engine):
    name = "qwen3-asr"
    _holder = _Holder()

    @classmethod
    def installed(cls) -> bool:
        apple = sys.platform == "darwin" and platform.machine() == "arm64"
        return apple and importlib.util.find_spec("mlx_qwen3_asr") is not None

    def model_name(self) -> str:
        return self.config.qwen3_asr_model

    def transcribe(self, wav: Path, *, language: str = "", **context: Any) -> Transcript:
        def load() -> Any:
            from mlx_qwen3_asr import Session  # type: ignore

            return Session(self.config.qwen3_asr_model)

        started = time.perf_counter()
        holder = self._holder
        with holder.lock:
            session = holder.get(self.config.qwen3_asr_model, load, self.config.keep_loaded_s)
            lang = _LANGUAGES.get(language.lower(), language) if language else None
            result = session.transcribe(str(wav), language=lang or None)
        return Transcript(
            text=str(getattr(result, "text", "") or "").strip(),
            engine=self.name,
            model=self.config.qwen3_asr_model,
            language=str(getattr(result, "language", "") or ""),
            seconds=time.perf_counter() - started,
        )


class GigaAmEngine(Engine):
    name = "gigaam"
    _holder = _Holder()

    @classmethod
    def installed(cls) -> bool:
        # Never pulls torch in: only offered where it already is.
        return (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("gigaam") is not None
        )

    def model_name(self) -> str:
        return f"GigaAM {self.config.gigaam_model}"

    def transcribe(self, wav: Path, *, language: str = "", **context: Any) -> Transcript:
        from codeagents.core.audio import plan_chunks, read_wav_info, slice_wav

        def load() -> Any:
            import gigaam  # type: ignore

            return gigaam.load_model(self.config.gigaam_model)

        started = time.perf_counter()
        info = read_wav_info(wav)
        duration = info.duration_s if info is not None else 0.0
        holder = self._holder
        with holder.lock:
            model = holder.get(self.config.gigaam_model, load, self.config.keep_loaded_s)
            if duration <= GIGAAM_MAX_CLIP_S:
                texts = [str(model.transcribe(str(wav)))]
            else:
                texts = []
                with tempfile.TemporaryDirectory(prefix="codeagents-gigaam-") as tmp:
                    for n, (start, end) in enumerate(plan_chunks(duration, GIGAAM_MAX_CLIP_S)):
                        part = Path(tmp) / f"part{n}.wav"
                        part.write_bytes(slice_wav(wav, start, end))
                        texts.append(str(model.transcribe(str(part))))
        return Transcript(
            text=" ".join(t.strip() for t in texts if t.strip()),
            engine=self.name,
            model=self.model_name(),
            language="ru",
            seconds=time.perf_counter() - started,
        )


class NativeEngine(Engine):
    """An audio-capable chat model transcribes (the pre-STT behaviour)."""

    name = "native"

    def transcribe(self, wav: Path, *, language: str = "", **context: Any) -> Transcript:
        from codeagents.core.audio import transcribe_wav

        runtime, router, config = context.get("runtime"), context.get("router"), context.get("config")
        if runtime is None or router is None or config is None:
            raise SttError("the native engine needs the agent's runtime")
        started = time.perf_counter()
        result = transcribe_wav(
            wav,
            runtime=runtime,
            router=router,
            config=config,
            model=self.config.native_model or None,
            language=language or None,
        )
        return Transcript(
            text=str(result.get("text") or "").strip(),
            engine=self.name,
            model=str(result.get("model") or ""),
            language=language,
            seconds=time.perf_counter() - started,
        )


ENGINES: dict[str, type[Engine]] = {
    "qwen3-asr": Qwen3AsrEngine,
    "gigaam": GigaAmEngine,
    "native": NativeEngine,
}


def engine_order(config: SttConfig) -> list[str]:
    """Engines to try, best first (``native`` is the last resort)."""
    engine = config.engine
    if engine == "off":
        return []
    if engine == "auto":
        chosen = [name for name in IN_PROCESS_ENGINES if ENGINES[name].installed()]
    elif engine in IN_PROCESS_ENGINES:
        chosen = [engine] if ENGINES[engine].installed() else []
    else:
        chosen = []
    return [*chosen, "native"]


def describe(config: SttConfig) -> dict[str, Any] | None:
    """What transcribes voice messages here (``GET /audio/models`` → ``stt``);
    None when only an audio-capable chat model could (or nothing)."""
    for name in engine_order(config):
        if name != "native":
            engine = ENGINES[name](config)
            return {"engine": name, "model": engine.model_name()}
    return None


def transcribe_file(
    wav: Path | str,
    *,
    stt: SttConfig,
    language: str = "",
    engines: list[str] | None = None,
    **context: Any,
) -> Transcript:
    """Transcribe a 16 kHz WAV with the first engine that works.

    ``context`` (``runtime``, ``router``, ``config``) is what the native
    engine needs. Raises :class:`SttError` when every engine fails; when the
    only failure is "no model can listen", that error is raised as is.
    """
    order = engine_order(stt) if engines is None else engines
    if not order:
        raise SttError("speech-to-text is off ([stt].engine = \"off\")")
    errors: dict[str, str] = {}
    last: Exception | None = None
    for name in order:
        try:
            transcript = ENGINES[name](stt).transcribe(
                Path(wav), language=language or stt.language, **context
            )
        except Exception as exc:  # next engine
            errors[name] = str(exc) or exc.__class__.__name__
            last = exc
            continue
        if transcript.text:
            return transcript
        errors[name] = "empty transcript"
    if len(errors) == 1 and last is not None and not isinstance(last, SttError):
        raise last
    detail = "; ".join(f"{name}: {message}" for name, message in errors.items())
    raise SttError(f"transcription failed ({detail})", errors)


# ── chats ───────────────────────────────────────────────────────────────


def pending_recordings(chat: Any) -> list[tuple[int, Any]]:
    """``(content index, AudioContent)`` of the last user message's
    recordings that have no transcript yet."""
    from codeagents.core.schemas import AudioContent, UserMessage

    for message in reversed(list(getattr(chat, "messages", None) or [])):
        if isinstance(message, UserMessage):
            return [
                (i, item)
                for i, item in enumerate(message.content)
                if isinstance(item, AudioContent) and item.path and not item.audio.strip()
            ]
    return []


def transcribe_chat(
    chat: Any,
    *,
    stt: SttConfig,
    skip_native: bool = False,
    **context: Any,
) -> Iterator[dict[str, Any]]:
    """Transcribe the last user message's new recordings in place.

    Each :class:`AudioContent` gets its transcript in ``audio`` (the stored
    chat keeps it once the caller persists ``chat``) and, for chat
    attachments, in the attachment's metadata. Yields ``transcript`` rows
    (``message_index``, ``attachment_id``, ``text``, ``engine``, ``model``)
    and ``notice`` rows for failures. ``skip_native`` leaves recordings
    alone when only the native engine is left (the chosen model listens
    itself).
    """
    from codeagents.core.chat_attachments import save_attachment_transcript
    from codeagents.core.schemas import UserMessage

    pending = pending_recordings(chat)
    if not pending:
        return
    order = engine_order(stt)
    if skip_native:
        order = [name for name in order if name != "native"]
    if not order:
        return
    message = next(m for m in reversed(chat.messages) if isinstance(m, UserMessage))
    names = ", ".join(order)
    yield {
        "type": "notice",
        "level": "info",
        "message": f"transcribing {len(pending)} voice message{'s' if len(pending) > 1 else ''} ({names})…",
    }
    for index, content in pending:
        path = chat._resolve_audio(content) if hasattr(chat, "_resolve_audio") else None
        if not path:
            yield {"type": "notice", "level": "warn",
                   "message": f"voice message {content.name or ''} not found; not transcribed"}
            continue
        try:
            transcript = transcribe_file(path, stt=stt, engines=order, **context)
        except Exception as exc:
            yield {"type": "notice", "level": "warn",
                   "message": f"could not transcribe {content.name or 'the recording'}: {exc}"}
            continue
        message.content[index] = content.model_copy(update={"audio": transcript.text})
        if content.attachment_id and (content.base or "chat") == "chat":
            try:
                save_attachment_transcript(Path(path).parent, content.attachment_id, transcript.to_dict())
            except Exception:
                pass
        yield {
            "type": "transcript",
            "message_index": message.index,
            "attachment_id": content.attachment_id,
            "text": transcript.text,
            "engine": transcript.engine,
            "model": transcript.model,
            "language": transcript.language,
            "seconds": round(transcript.seconds, 2),
        }


def transcribe_turn(
    chat: Any,
    *,
    task: str | None,
    config: Any,
    runtime: Any,
    router: Any,
) -> Iterator[Any]:
    """The agent loop's speech-to-text step, as typed stream events.

    Runs before routing so "auto" (and the model) see the text. When the
    user explicitly chose a model that listens, the native engine would only
    repeat what the model hears itself, so only in-process engines run.
    """
    from codeagents.core.runtime.router import AUTO_ALIASES
    from codeagents.core.stream_events import StreamNoticeEvent, StreamTranscriptEvent

    if not pending_recordings(chat):
        return
    skip_native = False
    if (task or "").strip().lower() not in AUTO_ALIASES:
        try:
            skip_native = bool(runtime.supports_audio(router.for_task(task)))
        except Exception:
            skip_native = False
    stt = getattr(config, "stt", None) or SttConfig()
    for row in transcribe_chat(
        chat, stt=stt, skip_native=skip_native, runtime=runtime, router=router, config=config
    ):
        if row.get("type") == "transcript":
            yield StreamTranscriptEvent.model_validate(row)
        else:
            yield StreamNoticeEvent(level=row.get("level", "info"), message=str(row.get("message", "")))


__all__ = [
    "ENGINES",
    "Engine",
    "GigaAmEngine",
    "NativeEngine",
    "Qwen3AsrEngine",
    "SttError",
    "Transcript",
    "describe",
    "engine_order",
    "pending_recordings",
    "transcribe_chat",
    "transcribe_file",
    "transcribe_turn",
]
