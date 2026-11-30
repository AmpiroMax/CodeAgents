"""Workspace uploads and chat-owned audio and image attachments.

* :func:`save_chat_base64_upload` — ``<workspace>/.codeagents/<subdir>/<name>``
  (legacy ``POST /chat/upload``).
* Audio attachments (``POST /chats/{id}/attachments``) live next to the chat
  file, in ``<chats_root>/<chat_id>/attachments/``::

      a_<12 hex>.src.<ext>   the upload as received (served back for playback)
      a_<12 hex>.wav         16 kHz mono PCM16 copy that models receive
      a_<12 hex>.json        metadata (name, mime, duration, …)

  A message refers to one with :class:`~codeagents.core.schemas.AudioContent`
  (``path`` relative to that folder). Tool results refer to image snapshots by
  attachment ID. Deleting the chat deletes its folder.
"""

from __future__ import annotations

import base64
import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from codeagents.core.audio import (
    MAX_UPLOAD_BYTES,
    MIME_BY_EXTENSION,
    AudioError,
    audio_extension,
    base_mime,
    decode_base64_payload,
    normalize_audio,
)

ATTACHMENTS_DIRNAME = "attachments"
WORKSPACE_UPLOADS = ".codeagents/uploads"
_ATTACHMENT_ID_RE = re.compile(r"^a_[0-9a-f]{12}$")


class AttachmentNotFoundError(ValueError):
    """Unknown or malformed attachment id."""

    def __str__(self) -> str:
        return f"unknown attachment: {self.args[0] if self.args else ''}"


def save_chat_base64_upload(
    workspace_root: Path,
    *,
    filename: str,
    content_base64: str,
    subdir: str = "uploads",
) -> dict[str, Any]:
    """Decode base64 and write to ``<workspace>/.codeagents/<subdir>/<basename>``.

    Returns ``{"saved": relative_path_str, "bytes": n}``. Raises ``ValueError`` on bad input.
    """
    if not isinstance(content_base64, str):
        raise ValueError("content_base64 must be a string")
    data = base64.b64decode(content_base64, validate=False)
    sub = str(subdir)
    if not sub or any(sep in sub for sep in ("/", "\\")) or sub.startswith("."):
        raise ValueError("subdir must be a single path segment")
    ws = workspace_root.resolve()
    dest_dir = (ws / ".codeagents" / sub).resolve()
    if not str(dest_dir).startswith(str(ws)):
        raise ValueError("invalid destination")
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    if not safe_name or safe_name in (".", ".."):
        raise ValueError("invalid filename")
    dest = dest_dir / safe_name
    dest.write_bytes(data)
    return {"saved": str(dest.relative_to(ws)), "bytes": len(data)}


# ── audio attachments ───────────────────────────────────────────────────


def chat_attachments_dir(chats_root: Path, chat_id: str) -> Path:
    from codeagents.stores.chat import validate_chat_id

    return Path(chats_root) / validate_chat_id(chat_id) / ATTACHMENTS_DIRNAME


def save_audio_attachment(
    directory: Path,
    *,
    content_base64: Any,
    filename: str | None = None,
    mime: str | None = None,
) -> dict[str, Any]:
    """Decode an upload (raw base64 or a ``data:`` URL) and store it with
    its normalized WAV in ``directory``. Returns the attachment metadata.

    Raises :class:`~codeagents.core.audio.AudioError` (a ``ValueError``)
    for anything that is not decodable audio of an acceptable length.
    """
    data, data_mime = decode_base64_payload(content_base64)
    return store_audio_bytes(directory, data, filename=filename, mime=mime or data_mime)


def store_audio_bytes(
    directory: Path,
    data: bytes,
    *,
    filename: str | None = None,
    mime: str | None = None,
) -> dict[str, Any]:
    if len(data) > MAX_UPLOAD_BYTES:
        raise AudioError(f"upload is too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)")
    ext = audio_extension(filename, mime)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    attachment_id = f"a_{uuid.uuid4().hex[:12]}"
    source = directory / f"{attachment_id}.src{ext}"
    wav = directory / f"{attachment_id}.wav"
    source.write_bytes(data)
    try:
        normalized = normalize_audio(source, wav)
    except BaseException:
        source.unlink(missing_ok=True)
        wav.unlink(missing_ok=True)
        raise
    name = Path(filename).name if filename and Path(filename).name not in {"", ".", ".."} else ""
    meta = {
        "attachment_id": attachment_id,
        "kind": "audio",
        "name": name or f"recording{ext if ext != '.bin' else ''}",
        "mime": base_mime(mime) or MIME_BY_EXTENSION.get(ext, "application/octet-stream"),
        "bytes": len(data),
        "duration_s": round(normalized.duration_s, 2),
        "path": wav.name,
        "source": source.name,
        "converter": normalized.converter,
        "created_at": datetime.now(UTC).isoformat(),
    }
    (directory / f"{attachment_id}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def store_image_snapshot(directory: Path, data: bytes, *, mime: str, name: str) -> dict[str, str]:
    """Store a bounded, re-encoded raster from the workspace image tool."""
    ext = {"image/png": ".png", "image/jpeg": ".jpg"}[mime]
    if directory.parent.is_symlink() or directory.is_symlink():
        raise ValueError("Invalid chat attachment directory.")
    directory.mkdir(parents=True, exist_ok=True)
    attachment_id = f"a_{uuid.uuid4().hex[:12]}"
    source = directory / f"{attachment_id}.src{ext}"
    result = {"attachment_id": attachment_id, "mime": mime, "name": Path(name).stem + ext}
    meta = {**result, "kind": "image", "bytes": len(data), "source": source.name}
    metadata = directory / f"{attachment_id}.json"
    staging = directory / f".{attachment_id}.tmp"
    with source.open("xb") as file:
        try:
            file.write(data)
            file.flush()
            with staging.open("x", encoding="utf-8") as pending:
                json.dump(meta, pending, ensure_ascii=False)
            staging.replace(metadata)
        except BaseException:
            source.unlink(missing_ok=True)
            staging.unlink(missing_ok=True)
            raise
    return result


def load_attachment(directory: Path, attachment_id: Any) -> dict[str, Any]:
    if not isinstance(attachment_id, str) or not _ATTACHMENT_ID_RE.fullmatch(attachment_id):
        raise AttachmentNotFoundError(attachment_id)
    try:
        meta = json.loads((Path(directory) / f"{attachment_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AttachmentNotFoundError(attachment_id) from exc
    if not isinstance(meta, dict) or meta.get("attachment_id") != attachment_id:
        raise AttachmentNotFoundError(attachment_id)
    return meta


def attachment_file(directory: Path, meta: dict[str, Any], *, normalized: bool = False) -> Path:
    """Stored file of an attachment (the original upload unless ``normalized``)."""
    if normalized and meta.get("kind") == "image":
        raise AttachmentNotFoundError(meta.get("attachment_id"))
    name = str(meta.get("path" if normalized else "source") or "")
    if not name or Path(name).name != name:
        raise AttachmentNotFoundError(meta.get("attachment_id"))
    path = Path(directory) / name
    if not path.is_file():
        raise AttachmentNotFoundError(meta.get("attachment_id"))
    return path


def public_attachment(meta: dict[str, Any]) -> dict[str, Any]:
    """What the HTTP API returns for an attachment."""
    out = {
        "attachment_id": meta["attachment_id"],
        "kind": meta.get("kind", "audio"),
        "name": meta.get("name"),
        "mime": meta.get("mime"),
        "bytes": meta.get("bytes"),
        "duration_s": meta.get("duration_s"),
    }
    if meta.get("transcript"):
        out["transcript"] = meta["transcript"]
    return out


def save_attachment_transcript(
    directory: Path, attachment_id: str, transcript: dict[str, Any]
) -> dict[str, Any]:
    """Store a speech-to-text result (:mod:`codeagents.core.stt`) in the
    attachment's metadata, so the recording is not transcribed twice."""
    meta = load_attachment(directory, attachment_id)
    meta["transcript"] = str(transcript.get("text") or "")
    meta["transcript_engine"] = {
        key: transcript[key] for key in ("engine", "model", "language") if transcript.get(key)
    }
    path = Path(directory) / f"{attachment_id}.json"
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return meta


def audio_content_from_attachment(meta: dict[str, Any]) -> Any:
    from codeagents.core.schemas import AudioContent

    return AudioContent(
        path=str(meta["path"]),
        base="chat",
        attachment_id=meta["attachment_id"],
        name=meta.get("name"),
        duration_s=meta.get("duration_s"),
        mime=meta.get("mime"),
        audio=str(meta.get("transcript") or ""),
    )


def save_workspace_audio(workspace_root: Path, source: Path) -> Any:
    """Normalize a local file into ``<workspace>/.codeagents/uploads/`` and
    return the :class:`AudioContent` that refers to it (CLI helper)."""
    from codeagents.core.schemas import AudioContent

    source = Path(source)
    try:
        data = source.read_bytes()
    except OSError as exc:
        raise AudioError(f"cannot read {source}: {exc.strerror or exc}") from exc
    meta = store_audio_bytes(Path(workspace_root) / WORKSPACE_UPLOADS, data, filename=source.name)
    return AudioContent(
        path=f"{WORKSPACE_UPLOADS}/{meta['path']}",
        base="workspace",
        attachment_id=meta["attachment_id"],
        name=meta.get("name"),
        duration_s=meta.get("duration_s"),
        mime=meta.get("mime"),
    )


def resolve_audio_path(content: Any, *, chat_id: str | None, workspace: str | None) -> str | None:
    """Absolute path of an :class:`AudioContent` file, or None.

    ``base="chat"`` (default): relative to ``<chats_root>/<chat_id>/attachments``;
    ``base="workspace"``: relative to the chat's workspace and inside its
    ``.codeagents/``. Absolute paths and ``..`` are refused.
    """
    raw = getattr(content, "path", None)
    if not isinstance(raw, str) or not raw.strip():
        return None
    rel = PurePosixPath(raw.replace("\\", "/"))
    if rel.is_absolute() or not rel.parts or any(part in {"..", ""} for part in rel.parts):
        return None
    if (getattr(content, "base", None) or "chat") == "workspace":
        if not workspace:
            return None
        root = Path(workspace).expanduser()
        allowed = (root / ".codeagents").resolve()
        candidate = (root / rel).resolve()
    else:
        if not chat_id:
            return None
        from codeagents.stores.chat import default_chats_dir

        try:
            allowed = chat_attachments_dir(default_chats_dir(), chat_id).resolve()
        except ValueError:
            return None
        candidate = (allowed / rel).resolve()
    try:
        candidate.relative_to(allowed)
    except ValueError:
        return None
    return str(candidate)


__all__ = [
    "ATTACHMENTS_DIRNAME",
    "AttachmentNotFoundError",
    "attachment_file",
    "audio_content_from_attachment",
    "chat_attachments_dir",
    "load_attachment",
    "public_attachment",
    "resolve_audio_path",
    "save_attachment_transcript",
    "save_audio_attachment",
    "save_chat_base64_upload",
    "save_workspace_audio",
    "store_audio_bytes",
    "store_image_snapshot",
]
