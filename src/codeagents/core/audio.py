"""Native audio input for models with their own audio encoders.

Audio-capable models (Gemma 4 E2B/E4B/12B, Qwen3-Omni, ...) receive the
recording itself as OpenAI-style ``input_audio`` parts. Voice messages are
also transcribed first (:mod:`codeagents.core.stt`); models that can't
listen get that transcript instead of a placeholder. See ``docs/audio.md``.

Flow::

    upload / CLI file ──normalize_audio()──▶ 16 kHz mono PCM16 WAV on disk
    UserMessage(AudioContent(path=…)) ──Chat.to_openai_messages()──▶ audio *reference* part
    provider adapter ──materialize_audio()──▶ base64 WAV chunks (≤ 28 s each for Gemma)
                                              or a text placeholder (model can't listen)

The reference part (``{"type": "input_audio", "x_audio_ref": {...}}``, no
data) keeps the agent's message list light: token estimates, request logs
and context compaction never see megabytes of base64, and "audio or
placeholder" is decided per request by the provider that knows the model.

Only the standard library is used; conversion shells out to ``ffmpeg``
(fallback: macOS ``afconvert``).
"""

from __future__ import annotations

import base64
import binascii
import io
import os
import re
import shutil
import subprocess
import tempfile
import threading
import wave
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ── limits ──────────────────────────────────────────────────────────────

TARGET_RATE = 16_000
MIN_CLIP_S = 0.5
# Per-clip limit assumed for a model that can listen but is not in the
# family table (most audio encoders work on 30 s windows).
DEFAULT_MAX_CLIP_S = 30.0
# Windows are cut a little below the model's limit (28 s for 30 s).
CHUNK_MARGIN_S = 2.0
# Overlap between fixed windows when no silence is found to cut at.
CHUNK_OVERLAP_S = 1.0
# Gemma's audio encoder emits ~25 tokens per second of audio.
AUDIO_TOKENS_PER_SECOND = 25
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_DURATION_S = 20 * 60.0
# Audio replayed per request, newest first; older clips become placeholders.
MAX_REPLAY_S = 300.0
CONVERT_TIMEOUT_S = 180

AUDIO_REF_KEY = "x_audio_ref"


class AudioError(ValueError):
    """Bad, unsupported or undecodable audio (maps to HTTP 400)."""


class NoAudioModelError(RuntimeError):
    """No configured or installed model can listen to audio."""


class ModelCannotListenError(ValueError):
    """The explicitly requested model has no audio input."""


# ── capability table ────────────────────────────────────────────────────


@dataclass(frozen=True)
class AudioFamily:
    name: str
    pattern: re.Pattern[str]
    # Longest clip the model accepts in one ``input_audio`` part; None means
    # whole recordings (the runtime windows them itself).
    max_clip_s: float | None


AUDIO_FAMILIES: tuple[AudioFamily, ...] = (
    # Gemma 4 E2B / E4B / 12B carry the audio encoder; 26B and 31B do not.
    AudioFamily("gemma4", re.compile(r"gemma[-_]?4[-_:.]?(?:e2b|e4b|12b)(?![0-9a-z])"), 30.0),
    # Qwen3-Omni / Qwen2.5-Omni: long recordings (llama-server windows them).
    AudioFamily("qwen-omni", re.compile(r"qwen[0-9.]*[-_]?omni"), None),
)


def audio_family(model_name: str) -> AudioFamily | None:
    name = (model_name or "").lower()
    for family in AUDIO_FAMILIES:
        if family.pattern.search(name):
            return family
    return None


@dataclass(frozen=True)
class AudioCaps:
    can_listen: bool
    max_clip_s: float | None = DEFAULT_MAX_CLIP_S
    # "config" (caps = ["audio_in"]), "runtime" (Ollama /api/show, llama-server
    # /props, provider quirk), "family" (table above), "provider" (no audio API)
    # or "none".
    source: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return {"can_listen": self.can_listen, "max_clip_s": self.max_clip_s, "source": self.source}


def resolve_audio_caps(
    model_name: str,
    *,
    declared: Iterable[str] = (),
    reported: bool | None = None,
) -> AudioCaps:
    """Config override → what the runtime reports → family table → no audio."""
    family = audio_family(model_name)
    limit = family.max_clip_s if family is not None else DEFAULT_MAX_CLIP_S
    if "audio_in" in {str(c).strip().lower() for c in declared}:
        return AudioCaps(True, limit, "config")
    if reported is not None:
        return AudioCaps(bool(reported), limit, "runtime")
    if family is not None:
        return AudioCaps(True, limit, "family")
    return AudioCaps(False, limit, "none")


# ── external tools ──────────────────────────────────────────────────────

# A server started from the desktop app may run with a minimal PATH.
_TOOL_DIRS = ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin")


def find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for directory in _TOOL_DIRS:
        candidate = Path(directory) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _run(cmd: list[str], *, timeout: float = CONVERT_TIMEOUT_S) -> tuple[bool, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    err = proc.stderr.decode("utf-8", errors="replace").strip()
    return proc.returncode == 0, err


def _last_line(text: str, limit: int = 200) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    line = lines[-1] if lines else "unknown error"
    return line if len(line) <= limit else line[:limit] + "…"


# ── normalization: anything → 16 kHz mono PCM16 WAV ─────────────────────


@dataclass(frozen=True)
class WavInfo:
    channels: int
    rate: int
    sampwidth: int
    frames: int

    @property
    def duration_s(self) -> float:
        return self.frames / self.rate if self.rate else 0.0

    @property
    def is_normalized(self) -> bool:
        return self.channels == 1 and self.rate == TARGET_RATE and self.sampwidth == 2


def read_wav_info(path: Path | str) -> WavInfo | None:
    """Header of a PCM WAV file, or None if it is not one."""
    try:
        with wave.open(str(path), "rb") as reader:
            if reader.getcomptype() != "NONE":
                return None
            params = reader.getparams()
            return WavInfo(params.nchannels, params.framerate, params.sampwidth, params.nframes)
    except (wave.Error, EOFError, OSError, ValueError):
        return None


@dataclass(frozen=True)
class NormalizedAudio:
    path: Path
    duration_s: float
    converter: str  # "copy" | "ffmpeg" | "afconvert"


def normalize_audio(
    src: Path | str,
    dest: Path | str,
    *,
    min_s: float = MIN_CLIP_S,
    max_s: float | None = MAX_DURATION_S,
) -> NormalizedAudio:
    """Convert ``src`` (wav/mp3/m4a/ogg/webm/flac/aiff/…) to a 16 kHz mono
    PCM16 WAV at ``dest`` and measure it.

    Raises :class:`AudioError` for undecodable input, recordings shorter
    than ``min_s`` or longer than ``max_s``.
    """
    src, dest = Path(src), Path(dest)
    info = read_wav_info(src)
    if info is not None and info.is_normalized:
        if src != dest and src.resolve() != dest.resolve():
            shutil.copyfile(src, dest)
        converter = "copy"
    else:
        converter = _convert(src, dest)
        info = read_wav_info(dest)
        if info is None or not info.is_normalized:
            dest.unlink(missing_ok=True)
            raise AudioError(f"{converter} produced an unexpected WAV file")
    duration = info.duration_s
    problem = ""
    if duration < min_s:
        problem = f"recording is too short ({duration:.2f} s; the minimum is {min_s:g} s)"
    elif max_s and duration > max_s:
        problem = (
            f"recording is too long ({duration / 60:.1f} min; the limit is {max_s / 60:g} min)"
        )
    if problem:
        if src != dest and src.resolve() != dest.resolve():
            dest.unlink(missing_ok=True)
        raise AudioError(problem)
    return NormalizedAudio(path=dest, duration_s=round(duration, 3), converter=converter)


def _convert(src: Path, dest: Path) -> str:
    tmp = dest.with_name(f".{dest.stem}.{os.getpid()}.{threading.get_ident()}.tmp.wav")
    errors: list[str] = []
    try:
        commands = (
            ("ffmpeg", [
                "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(src), "-vn", "-map_metadata", "-1",
                "-ac", "1", "-ar", str(TARGET_RATE), "-c:a", "pcm_s16le",
                "-fflags", "+bitexact", "-f", "wav", str(tmp),
            ]),
            ("afconvert", [
                "-f", "WAVE", "-d", f"LEI16@{TARGET_RATE}", "-c", "1", str(src), str(tmp),
            ]),
        )
        for name, args in commands:
            tool = find_tool(name)
            if tool is None:
                continue
            ok, err = _run([tool, *args])
            if ok and tmp.is_file():
                os.replace(tmp, dest)
                return name
            errors.append(f"{name}: {_last_line(err)}")
    finally:
        tmp.unlink(missing_ok=True)
    if not errors:
        raise AudioError(
            "cannot convert audio: neither ffmpeg nor afconvert is available "
            "(install ffmpeg, or upload 16 kHz mono 16-bit WAV)"
        )
    raise AudioError("could not decode audio — " + "; ".join(errors))


# ── silence detection and chunking ──────────────────────────────────────

_SILENCE_START = re.compile(r"silence_start:\s*(-?\d+(?:\.\d+)?)")
_SILENCE_END = re.compile(r"silence_end:\s*(-?\d+(?:\.\d+)?)")


def parse_silencedetect(text: str, duration: float | None = None) -> list[tuple[float, float]]:
    """``(start, end)`` silences from ffmpeg ``silencedetect`` output."""
    out: list[tuple[float, float]] = []
    start: float | None = None
    for line in text.splitlines():
        found = _SILENCE_START.search(line)
        if found:
            start = max(0.0, float(found.group(1)))
            continue
        found = _SILENCE_END.search(line)
        if found and start is not None:
            out.append((start, float(found.group(1))))
            start = None
    if start is not None and duration is not None:
        out.append((start, duration))  # silent until the end
    return out


def detect_silences(
    path: Path | str,
    duration: float | None = None,
    *,
    noise_db: float = -35.0,
    min_silence_s: float = 0.3,
) -> list[tuple[float, float]] | None:
    """Silences via ffmpeg ``silencedetect``; None without ffmpeg."""
    ffmpeg = find_tool("ffmpeg")
    if not ffmpeg:
        return None
    ok, err = _run(
        [
            ffmpeg, "-nostdin", "-hide_banner", "-nostats", "-i", str(path),
            "-af", f"silencedetect=noise={noise_db:g}dB:d={min_silence_s:g}",
            "-f", "null", "-",
        ],
        timeout=60,
    )
    if not ok:
        return None
    return parse_silencedetect(err, duration)


def plan_chunks(
    duration: float,
    max_clip_s: float | None,
    *,
    silences: Iterable[tuple[float, float]] = (),
    overlap: float = CHUNK_OVERLAP_S,
    min_len: float = MIN_CLIP_S,
    margin: float = CHUNK_MARGIN_S,
) -> list[tuple[float, float]]:
    """Split ``[0, duration]`` into clips the model accepts.

    A recording within ``max_clip_s`` (or any length when it is None) stays
    whole. Longer ones are cut into windows of ``max_clip_s - margin``
    seconds, preferably in the middle of a silence in the second half of
    the window (no overlap needed there); otherwise at the window end with
    ``overlap`` seconds repeated in the next window so no word is lost at
    the seam. A scrap shorter than ``min_len`` is merged into the previous
    clip when that stays within ``max_clip_s``, else dropped.
    """
    if duration <= 0:
        return []
    if max_clip_s is None or duration <= max_clip_s:
        return [(0.0, round(duration, 3))]
    target = max(1.0, max_clip_s - margin)
    overlap = max(0.0, min(overlap, target / 4))
    gaps = sorted(silences)
    chunks: list[tuple[float, float]] = []
    start = 0.0
    while duration - start > target:
        limit = start + target
        floor = start + target / 2
        cut: float | None = None
        for silence_start, silence_end in gaps:
            mid = (silence_start + silence_end) / 2
            if floor <= mid <= limit:
                cut = mid  # gaps are sorted: keep the latest one
        if cut is not None:
            chunks.append((start, cut))
            start = cut
        else:
            chunks.append((start, limit))
            start = limit - overlap
    if chunks and duration - start < min_len:
        first = chunks[-1][0]
        if duration - first <= max_clip_s:
            chunks[-1] = (first, duration)
    else:
        chunks.append((start, duration))
    return [(round(a, 3), round(b, 3)) for a, b in chunks]


def _slice_wav(reader: wave.Wave_read, start_s: float, end_s: float) -> bytes:
    params = reader.getparams()
    first = min(params.nframes, max(0, int(round(start_s * params.framerate))))
    last = min(params.nframes, max(first, int(round(end_s * params.framerate))))
    reader.setpos(first)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setparams(params._replace(nframes=last - first))
        writer.writeframes(reader.readframes(last - first))
    return buffer.getvalue()


def slice_wav(path: Path | str, start_s: float, end_s: float) -> bytes:
    """``[start_s, end_s)`` of a PCM WAV file as a complete WAV file."""
    with wave.open(str(path), "rb") as reader:
        return _slice_wav(reader, start_s, end_s)


def iter_wav_slices(path: Path | str, spans: Iterable[tuple[float, float]]) -> Iterator[bytes]:
    """Read multiple complete WAV slices through one open file."""
    with wave.open(str(path), "rb") as reader:
        for start, end in spans:
            yield _slice_wav(reader, start, end)


@dataclass(frozen=True)
class AudioChunk:
    start_s: float
    end_s: float
    data_b64: str  # a complete 16 kHz mono WAV file, base64 (no data: prefix)


_CHUNK_CACHE: OrderedDict[tuple[Any, ...], tuple[AudioChunk, ...]] = OrderedDict()
_CHUNK_CACHE_MAX = 8
_CHUNK_CACHE_LOCK = threading.Lock()


def encode_chunks(path: Path | str, max_clip_s: float | None) -> tuple[AudioChunk, ...]:
    """Base64 WAV clips of ``path`` sized for a model's per-clip limit.

    Cached by (path, mtime, size, limit): the agent re-sends the same
    history on every tool turn.
    """
    path = Path(path)
    try:
        stat = path.stat()
    except OSError as exc:
        raise AudioError(f"recording not found: {path.name}") from exc
    key = (str(path), stat.st_mtime_ns, stat.st_size, max_clip_s)
    with _CHUNK_CACHE_LOCK:
        cached = _CHUNK_CACHE.get(key)
        if cached is not None:
            _CHUNK_CACHE.move_to_end(key)
            return cached
    info = read_wav_info(path)
    if info is not None and info.is_normalized:
        chunks = _encode_normalized(path, info, max_clip_s)
    else:
        # Not produced by normalize_audio (hand-made chat, foreign file).
        with tempfile.TemporaryDirectory(prefix="codeagents-audio-") as tmp:
            normalized = normalize_audio(path, Path(tmp) / "clip.wav", max_s=None)
            info = read_wav_info(normalized.path)
            assert info is not None
            chunks = _encode_normalized(normalized.path, info, max_clip_s)
    with _CHUNK_CACHE_LOCK:
        _CHUNK_CACHE[key] = chunks
        while len(_CHUNK_CACHE) > _CHUNK_CACHE_MAX:
            _CHUNK_CACHE.popitem(last=False)
    return chunks


def _encode_normalized(
    path: Path, info: WavInfo, max_clip_s: float | None
) -> tuple[AudioChunk, ...]:
    duration = info.duration_s
    silences: list[tuple[float, float]] = []
    if max_clip_s is not None and duration > max_clip_s:
        silences = detect_silences(path, duration) or []
    spans = plan_chunks(duration, max_clip_s, silences=silences)
    if not spans:
        return ()
    return tuple(
        AudioChunk(start, end, base64.b64encode(data).decode("ascii"))
        for (start, end), data in zip(spans, iter_wav_slices(path, spans), strict=True)
    )


# ── uploads ─────────────────────────────────────────────────────────────

MIME_BY_EXTENSION = {
    ".wav": "audio/wav",
    ".wave": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".webm": "audio/webm",
    ".flac": "audio/flac",
    ".aif": "audio/aiff",
    ".aiff": "audio/aiff",
    ".caf": "audio/x-caf",
}

AUDIO_EXTENSIONS = frozenset(MIME_BY_EXTENSION)
# Use the first canonical extension for each MIME, with explicit exceptions.
AUDIO_MIME_EXTENSIONS = {mime: ext for ext, mime in reversed(MIME_BY_EXTENSION.items())}
AUDIO_MIME_EXTENSIONS.update({
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/vnd.wave": ".wav",
    "audio/mp3": ".mp3",
    "audio/x-m4a": ".m4a",
    "audio/m4a": ".m4a",
    "audio/opus": ".opus",
    "video/webm": ".webm",  # some MediaRecorder builds label audio-only webm this way
    "audio/x-flac": ".flac",
    "audio/aiff": ".aiff",
    "audio/x-aiff": ".aiff",
})


def base_mime(mime: str | None) -> str:
    """``"audio/webm;codecs=opus"`` → ``"audio/webm"``."""
    return (mime or "").split(";", 1)[0].strip().lower()


def audio_extension(filename: str | None, mime: str | None) -> str:
    """File extension to store an upload under; rejects non-audio types."""
    ext = Path(filename or "").suffix.lower()
    kind = base_mime(mime)
    if ext in AUDIO_EXTENSIONS:
        return ext
    if kind in AUDIO_MIME_EXTENSIONS:
        return AUDIO_MIME_EXTENSIONS[kind]
    if kind.startswith("audio/") or (kind in {"", "application/octet-stream"} and not ext):
        return ".bin"  # ffmpeg probes the content; the extension is cosmetic
    raise AudioError(
        f"only audio attachments are supported (got {kind or ext or 'an unknown type'})"
    )


def _upload_too_large(max_bytes: int) -> AudioError:
    return AudioError(f"upload is too large (limit {max_bytes // (1024 * 1024)} MB)")


def decode_base64_payload(
    raw: Any, *, max_bytes: int = MAX_UPLOAD_BYTES
) -> tuple[bytes, str | None]:
    """Raw base64 or a ``data:<mime>;base64,…`` URL (FileReader.readAsDataURL)
    → ``(bytes, mime from the data URL or None)``."""
    if not isinstance(raw, str) or not raw.strip():
        raise AudioError("content_base64 must be a non-empty base64 string")
    text = raw.strip()
    mime: str | None = None
    if text[:5].lower() == "data:":
        header, sep, text = text.partition(",")
        if not sep or ";base64" not in header.lower():
            raise AudioError("data URLs must be base64-encoded")
        mime = base_mime(header[5:]) or None
    text = "".join(text.split())
    if len(text) > (max_bytes * 4) // 3 + 4:
        raise _upload_too_large(max_bytes)
    text += "=" * (-len(text) % 4)
    try:
        if "-" in text or "_" in text:
            data = base64.urlsafe_b64decode(text)
        else:
            data = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise AudioError(f"content_base64 is not valid base64 ({exc})") from exc
    if not data:
        raise AudioError("the upload is empty")
    if len(data) > max_bytes:
        raise _upload_too_large(max_bytes)
    return data, mime


# ── message parts ───────────────────────────────────────────────────────


def describe_clip(name: str | None, duration_s: float | None) -> str:
    label = name or "recording"
    if isinstance(duration_s, (int, float)) and duration_s > 0:
        return f"{label}, {duration_s:.1f} s"
    return label


def audio_ref_part(
    *,
    path: str | None,
    name: str | None,
    duration_s: float | None = None,
    mime: str | None = None,
    transcript: str = "",
    transcript_edited: bool = False,
) -> dict[str, Any]:
    """Internal ``input_audio`` part without data; providers materialize it.

    ``transcript_edited``: the user corrected the speech-to-text transcript,
    so a model that listens gets it as text next to the recording too.
    """
    ref: dict[str, Any] = {"path": path, "name": name or "recording"}
    if duration_s is not None:
        ref["duration_s"] = duration_s
    if mime:
        ref["mime"] = mime
    if transcript:
        ref["transcript"] = transcript
        if transcript_edited:
            ref["transcript_edited"] = True
    return {"type": "input_audio", "input_audio": {"format": "wav"}, AUDIO_REF_KEY: ref}


def is_audio_ref(part: Any) -> bool:
    return isinstance(part, dict) and isinstance(part.get(AUDIO_REF_KEY), dict)


def has_audio_refs(messages: Iterable[Any]) -> bool:
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(is_audio_ref(part) for part in content):
            return True
    return False


def audio_placeholder(ref: dict[str, Any], reason: str) -> str:
    text = f"[audio attachment: {describe_clip(ref.get('name'), ref.get('duration_s'))} — {reason}]"
    transcript = ref.get("transcript")
    if isinstance(transcript, str) and transcript.strip():
        text += f"\nTranscript: {transcript.strip()}"
    return text


def audio_ref_tokens(part: Any) -> int:
    """Prompt tokens an audio reference will cost once materialized."""
    if not is_audio_ref(part):
        return 0
    duration = part[AUDIO_REF_KEY].get("duration_s")
    if not isinstance(duration, (int, float)) or duration <= 0:
        return 0
    return int(duration * AUDIO_TOKENS_PER_SECOND)


@dataclass
class AudioReport:
    clips: int = 0  # recordings sent as audio
    chunks: int = 0  # input_audio parts they became
    seconds: float = 0.0
    degraded: int = 0  # recordings replaced by a placeholder: can't listen / unreadable
    skipped: int = 0  # older recordings left out by the replay budget (by design)
    transcribed: int = 0  # sent as their speech-to-text transcript (can't listen)
    reasons: list[str] = field(default_factory=list)

    @property
    def sent(self) -> bool:
        return self.clips > 0

    def notice(self, model_name: str = "") -> str:
        if not self.degraded:
            return ""
        who = f"'{model_name}'" if model_name else "the model"
        reason = self.reasons[0] if self.reasons else "unavailable"
        count = "1 audio attachment" if self.degraded == 1 else f"{self.degraded} audio attachments"
        return f"{count} sent to {who} as a text placeholder: {reason}."


def materialize_audio(
    messages: list[dict[str, Any]],
    caps: AudioCaps,
    *,
    max_replay_s: float = MAX_REPLAY_S,
) -> tuple[list[dict[str, Any]], AudioReport]:
    """Replace audio reference parts with wire ``input_audio`` parts
    (base64 WAV, one per clip window) or, when the model cannot listen,
    with a text placeholder.

    Recordings are decided newest first: once ``max_replay_s`` seconds are
    queued, older ones become placeholders (the newest is always sent).
    Messages left with text parts only are collapsed back to a plain string.
    Returns the input list unchanged when it holds no references.
    """
    report = AudioReport()
    out = messages
    for mi in range(len(messages) - 1, -1, -1):
        message = messages[mi]
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        replacements = {
            pi: _materialize_one(content[pi][AUDIO_REF_KEY], caps, report, max_replay_s)
            for pi in reversed(range(len(content))) if is_audio_ref(content[pi])
        }
        if replacements:
            if out is messages:
                out = messages.copy()
            parts = [item for pi, part in enumerate(content) for item in replacements.get(pi, (part,))]
            out[mi] = {**message, "content": _collapse_text(parts)}
    return out, report


def voice_transcript_text(ref: dict[str, Any]) -> str:
    """What a model that can't listen gets for a transcribed recording."""
    label = describe_clip(ref.get("name"), ref.get("duration_s"))
    kind = "transcript corrected by the user" if ref.get("transcript_edited") else "speech-to-text transcript"
    return f"[voice message: {label}; {kind}]\n{str(ref['transcript']).strip()}"


def corrected_transcript_text(ref: dict[str, Any]) -> str:
    """Sent after the recording to a model that listens when the user
    corrected the transcript: their text wins over what the model hears."""
    return f"[the user corrected the transcript of this voice message:]\n{str(ref['transcript']).strip()}"


def _materialize_one(
    ref: dict[str, Any], caps: AudioCaps, report: AudioReport, max_replay_s: float
) -> list[dict[str, Any]]:
    path = ref.get("path")
    transcript = ref.get("transcript")
    if not caps.can_listen and isinstance(transcript, str) and transcript.strip():
        # Speech-to-text already turned it into text (core/stt.py): the
        # user's words, not a degraded placeholder.
        report.transcribed += 1
        return [{"type": "text", "text": voice_transcript_text(ref)}]
    if not caps.can_listen:
        reason = "this model cannot listen to audio"
    elif not isinstance(path, str) or not path or not Path(path).is_file():
        reason = "the recording file is missing"
    else:
        duration = ref.get("duration_s")
        if not isinstance(duration, (int, float)) or duration <= 0:
            info = read_wav_info(path)
            duration = info.duration_s if info is not None else 0.0
        if report.clips and report.seconds + duration > max_replay_s:
            report.skipped += 1
            reason = "older recording, not replayed to save context"
            return [{"type": "text", "text": audio_placeholder(ref, reason)}]
        try:
            chunks = encode_chunks(path, caps.max_clip_s)
        except AudioError as exc:
            reason = f"could not be read ({exc})"
        else:
            report.clips += 1
            report.chunks += len(chunks)
            report.seconds += duration
            parts: list[dict[str, Any]] = [
                {"type": "input_audio", "input_audio": {"data": c.data_b64, "format": "wav"}}
                for c in chunks
            ]
            if ref.get("transcript_edited") and isinstance(transcript, str) and transcript.strip():
                parts.append({"type": "text", "text": corrected_transcript_text(ref)})
            return parts
    report.degraded += 1
    report.reasons.append(reason)
    return [{"type": "text", "text": audio_placeholder(ref, reason)}]


def _collapse_text(parts: list[Any]) -> Any:
    if all(isinstance(p, dict) and p.get("type") == "text" for p in parts):
        return "\n".join(str(p.get("text", "")) for p in parts)
    return parts


def redact_audio_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Copy of a request body with base64 audio/images shortened (for logs)."""
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return payload
    changed = False
    out: list[Any] = []
    for message in messages:
        new = message
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, list):
                parts = [_redact_part(part) for part in content]
                if any(old is not redacted for old, redacted in zip(content, parts, strict=True)):
                    new = {**new, "content": parts}
            images = message.get("images")
            if isinstance(images, list) and any(isinstance(image, str) for image in images):
                new = {
                    **new,
                    "images": [
                        f"<{len(i)} chars base64>" if isinstance(i, str) else i
                        for i in images
                    ],
                }
        changed = changed or new is not message
        out.append(new)
    return {**payload, "messages": out} if changed else payload


def _redact_part(part: Any) -> Any:
    if isinstance(part, dict):
        if part.get("type") == "input_audio":
            audio = part.get("input_audio")
            if isinstance(audio, dict) and isinstance(data := audio.get("data"), str):
                return {**part, "input_audio": {**audio, "data": f"<{len(data)} chars base64>"}}
            if audio and not isinstance(audio, dict):
                return {**part, "input_audio": "<invalid audio payload>"}
        if part.get("type") == "image_url":
            ref = part.get("image_url")
            url = ref.get("url") if isinstance(ref, dict) else ref
            if isinstance(url, str) and url.startswith("data:image/") and (comma := url.find(",")) >= 0:
                redacted = f"{url[:comma]},<{len(url) - comma - 1} chars base64>"
                return {**part, "image_url": {**ref, "url": redacted} if isinstance(ref, dict) else redacted}
        if part.get("type") == "image":
            source = part.get("source")
            if isinstance(source, dict) and source.get("type") == "base64" and isinstance(data := source.get("data"), str):
                return {**part, "source": {**source, "data": f"<{len(data)} chars base64>"}}
        if part.get("type") == "tool_result" and isinstance(content := part.get("content"), list):
            return {**part, "content": [_redact_part(block) for block in content]}
    return part


# ── transcription (dictation) ───────────────────────────────────────────

TRANSCRIBE_SYSTEM_PROMPT = (
    "You are a speech-to-text engine. Transcribe the recording verbatim in the "
    "language it is spoken{language}. Output only the transcript: no comments, "
    "no timestamps, no quotes, no translation."
)


def audio_profiles(config: Any, router: Any, runtime: Any, requested: list[str], *,
                   listing_error: type[Exception] = Exception) -> list[Any]:
    """Resolve explicit names or list configured profiles and additional installed audio families."""
    if requested:
        return [router.for_task(name) for name in requested]
    profiles = list(config.models.values())
    known = {p.name for p in profiles}
    try:
        installed = runtime.list_models()
    except listing_error:
        installed = []
    profiles.extend(router.for_task(name) for name in installed if name not in known and audio_family(name))
    return profiles


def pick_audio_model(
    *,
    config: Any,
    runtime: Any,
    router: Any,
    requested: str | None = None,
) -> tuple[Any, AudioCaps]:
    """The model to listen with: ``requested`` if given, else the first
    configured profile that can listen, else an installed model of a known
    audio family that the runtime confirms.

    Raises :class:`ModelCannotListenError` / :class:`NoAudioModelError`.
    """
    if requested:
        profile = router.for_task(requested)
        caps = _safe_caps(runtime, profile)
        if not caps.can_listen:
            raise ModelCannotListenError(
                f"model '{profile.name}' cannot listen to audio ({caps.source}); "
                "see docs/audio.md for audio-capable models"
            )
        return profile, caps
    seen: set[tuple[str, str | None]] = set()
    for profile in config.models.values():
        key = (profile.name, profile.provider)
        if key in seen:
            continue
        seen.add(key)
        caps = _safe_caps(runtime, profile)
        if caps.can_listen:
            return profile, caps
    try:
        installed = list(runtime.list_models())
    except Exception:
        installed = []
    for name in installed:
        if audio_family(name) is None:
            continue
        profile = router.for_task(name)
        if (profile.name, profile.provider) in seen:
            continue
        caps = _safe_caps(runtime, profile)
        if caps.can_listen:
            return profile, caps
    raise NoAudioModelError(
        "No audio-capable model is available. Run Gemma 4 E2B/E4B/12B on Ollama >= 0.40 "
        "or Qwen3-Omni on llama-server, or mark a model with caps = [\"audio_in\"] in "
        "config/models.toml (see docs/audio.md)."
    )


def _safe_caps(runtime: Any, profile: Any) -> AudioCaps:
    try:
        return runtime.audio_caps(profile)
    except Exception:
        return AudioCaps(False, source="none")


def transcribe_bytes(
    data: bytes,
    *,
    runtime: Any,
    router: Any,
    config: Any,
    filename: str | None = None,
    mime: str | None = None,
    model: str | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    """Ask an audio-capable model to transcribe ``data``.

    Returns ``{"text", "model", "duration_s"}``. Raises
    :class:`NoAudioModelError`, :class:`ModelCannotListenError`,
    :class:`AudioError` or the runtime's error.
    """
    return _transcribe(
        data, runtime=runtime, router=router, config=config, model=model,
        filename=filename, mime=mime, language=language,
    )


def transcribe_wav(
    path: Path | str,
    *,
    runtime: Any,
    router: Any,
    config: Any,
    model: str | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    """:func:`transcribe_bytes` for a 16 kHz WAV already on disk (a chat
    attachment): no conversion. Same result and errors."""
    return _transcribe(Path(path), runtime=runtime, router=router, config=config, model=model, language=language)


def _transcribe(
    source: bytes | Path,
    *,
    runtime: Any,
    router: Any,
    config: Any,
    model: str | None,
    language: str | None,
    filename: str | None = None,
    mime: str | None = None,
) -> dict[str, Any]:
    from codeagents.core.schemas import (
        AudioContent,
        Chat,
        SystemMessage,
        TextContent,
        UserMessage,
    )

    profile, _ = pick_audio_model(config=config, runtime=runtime, router=router, requested=model)
    ext = audio_extension(filename, mime) if not isinstance(source, Path) else None
    with tempfile.TemporaryDirectory(prefix="codeagents-transcribe-") as tmp:
        workspace = Path(tmp)
        uploads = workspace / ".codeagents" / "uploads"
        uploads.mkdir(parents=True)
        wav = uploads / "input.wav"
        if isinstance(source, Path):
            info = read_wav_info(source)
            duration_s = info.duration_s if info is not None else 0.0
            name = source.name
            shutil.copyfile(source, wav)
        else:
            upload = workspace / f"upload{ext}"
            upload.write_bytes(source)
            duration_s = normalize_audio(upload, upload).duration_s
            upload.replace(wav)
            name = Path(filename).name if filename else "recording"
        hint = f" (expected language: {language})" if language else ""
        chat = Chat(
            messages=[
                SystemMessage(
                    index=0,
                    content=[TextContent(text=TRANSCRIBE_SYSTEM_PROMPT.format(language=hint))],
                ),
                UserMessage(
                    index=1,
                    content=[
                        TextContent(text="Transcribe this recording."),
                        AudioContent(
                            path=".codeagents/uploads/input.wav",
                            base="workspace",
                            name=name,
                            duration_s=duration_s,
                            mime="audio/wav",
                        ),
                    ],
                ),
            ],
            meta={"workspace": tmp, "task": "transcribe"},
        )
        text = runtime.chat(model=profile, chat=chat, reasoning_effort="none")
    return {"text": clean_transcript(text), "model": profile.name, "duration_s": round(duration_s, 2)}


_QUOTE_PAIRS = {('"', '"'), ("'", "'"), ("«", "»"), ("“", "”"), ("„", "“")}


def clean_transcript(text: str) -> str:
    """Drop stray ``<think>`` blocks and quotes wrapped around the whole answer."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    if len(text) >= 2 and (text[0], text[-1]) in _QUOTE_PAIRS:
        text = text[1:-1].strip()
    return text


__all__ = [
    "AUDIO_FAMILIES",
    "AUDIO_REF_KEY",
    "AudioCaps",
    "AudioChunk",
    "AudioError",
    "AudioFamily",
    "AudioReport",
    "ModelCannotListenError",
    "NoAudioModelError",
    "NormalizedAudio",
    "WavInfo",
    "audio_extension",
    "audio_family",
    "audio_placeholder",
    "audio_ref_part",
    "audio_ref_tokens",
    "decode_base64_payload",
    "detect_silences",
    "encode_chunks",
    "has_audio_refs",
    "is_audio_ref",
    "iter_wav_slices",
    "materialize_audio",
    "normalize_audio",
    "parse_silencedetect",
    "pick_audio_model",
    "plan_chunks",
    "read_wav_info",
    "redact_audio_payload",
    "resolve_audio_caps",
    "slice_wav",
    "transcribe_bytes",
]
