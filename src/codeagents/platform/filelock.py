"""Advisory file locks shared by the job scheduler and the news pipeline.

``try_lock`` is non-blocking: a second ``codeagents jobs run`` (or a second
``news fetch``) started while the first is still busy sees the lock held and
backs off instead of doing the same work twice. ``wait_lock`` blocks with a
timeout and guards short read-modify-write sections such as the scheduler's
state file. Locks are ``flock``-based, so they vanish with the process.
"""

from __future__ import annotations

import fcntl
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


class LockBusyError(RuntimeError):
    """Another process holds the lock."""


def _open(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    return os.open(path, os.O_RDWR | os.O_CREAT, 0o644)


@contextmanager
def try_lock(path: Path) -> Iterator[None]:
    """Hold an exclusive lock on ``path`` or raise :class:`LockBusyError` at once."""
    fd = _open(path)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise LockBusyError(str(path)) from exc
        try:
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode())
        except OSError:
            pass
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


@contextmanager
def wait_lock(path: Path, timeout: float = 30.0) -> Iterator[None]:
    """Hold an exclusive lock on ``path``, waiting up to ``timeout`` seconds."""
    fd = _open(path)
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as exc:
                if time.monotonic() >= deadline:
                    raise LockBusyError(str(path)) from exc
                time.sleep(0.05)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def is_locked(path: Path) -> bool:
    """True when another process currently holds the lock on ``path``."""
    if not path.exists():
        return False
    try:
        with try_lock(path):
            return False
    except LockBusyError:
        return True


__all__ = ["LockBusyError", "is_locked", "try_lock", "wait_lock"]
