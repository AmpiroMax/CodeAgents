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


def _write_owner(fd: int, pid: int | None) -> None:
    try:
        os.ftruncate(fd, 0)
        if pid:
            os.pwrite(fd, f"{pid}\n".encode(), 0)
    except OSError:
        pass


def acquire_for_child(path: Path) -> int:
    """Take the lock on ``path`` now and return its file descriptor.

    Pass the descriptor to a child process (``Popen(pass_fds=...)``) that
    picks it up with :func:`adopt_lock`, then close it here: the lock is held
    from before the child starts until it exits, so a second launcher cannot
    slip in while the child is still starting. Raises :class:`LockBusyError`
    when the lock is taken. Record the child with :func:`set_owner`.
    """
    fd = _open(path)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise LockBusyError(str(path)) from exc
    _write_owner(fd, None)  # "starting": no process to signal yet
    return fd


def set_owner(fd: int, pid: int) -> None:
    """Record ``pid`` as the holder of the lock open as ``fd``."""
    _write_owner(fd, pid)


@contextmanager
def adopt_lock(fd: int, path: Path) -> Iterator[None]:
    """Hold the lock on ``path`` inherited as ``fd`` (see :func:`acquire_for_child`).

    Raises :class:`LockBusyError` when ``fd`` is not that lock and another
    process holds it, ``OSError`` when ``fd`` is not open.
    """
    try:
        same = os.path.samestat(os.fstat(fd), os.stat(path))
    except OSError:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    if not same:
        os.close(fd)
        raise LockBusyError(f"{path}: inherited descriptor is another file")
    try:
        # Our open file description already holds it: this is a no-op.
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise LockBusyError(str(path)) from exc
    _write_owner(fd, os.getpid())
    try:
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def lock_owner(path: Path) -> int | None:
    """The pid the current holder wrote into ``path`` (None if unknown).

    Only meaningful while :func:`is_locked` is true: a free lock file keeps
    whoever touched it last.
    """
    try:
        text = path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return int(text) if text.isdigit() and int(text) > 0 else None


__all__ = [
    "LockBusyError",
    "acquire_for_child",
    "adopt_lock",
    "is_locked",
    "lock_owner",
    "set_owner",
    "try_lock",
    "wait_lock",
]
