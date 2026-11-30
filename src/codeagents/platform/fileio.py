"""Atomic publication of UTF-8 files on the destination filesystem."""

from __future__ import annotations

import os
import secrets
from pathlib import Path


def _publish(path: Path, body: str | bytes, *, seed_only: bool = False) -> None:
    # Reuse one directory entry for sequential writes. Exclusive creation
    # keeps an in-progress or leftover file owned by another writer.
    name = ".codeagents-write.tmp"
    while True:
        if name != path.name:
            temporary = path.with_name(name)
            try:
                # Preserve the normal 0666 masked by umask.
                handle = temporary.open("xb")
            except FileExistsError:
                pass
            else:
                break
        name = f".codeagents-{secrets.token_hex(12)}.tmp"
    try:
        with handle:
            if isinstance(body, str):
                if os.linesep != "\n":
                    body = body.replace("\n", os.linesep)
                body = body.encode("utf-8")
            handle.write(body)
        if seed_only:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
            temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def replace_text(path: Path, text: str) -> None:
    """Publish a complete replacement. Callers own any read-modify-write lock."""
    _publish(path, text)


def replace_bytes(path: Path, body: bytes) -> None:
    """Publish already-encoded contents as a complete replacement."""
    _publish(path, body)


def create_text(path: Path, text: str) -> None:
    """Publish the initial contents atomically. An existing destination wins."""
    try:
        _publish(path, text, seed_only=True)
    except FileExistsError:
        pass


def ensure_seeded(path: Path, seed: Path | None) -> Path | None:
    """Resolve the user file, publishing the seed only if its name is free."""
    if path.exists():
        return path
    if seed is None or not seed.exists() or seed.resolve() == path.resolve():
        return None
    try:
        text = seed.read_text(encoding="utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        create_text(path, text)
    except OSError:
        return path if path.exists() else seed
    return path
