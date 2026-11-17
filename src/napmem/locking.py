"""Cross-process locking that behaves the same on Linux, macOS, WSL and Windows.

Two uses, one mechanism (an exclusive OS lock on a small file, released by the OS
if the holder dies -- so a crash can never leave a stale lock behind):

* :func:`device_lock` -- the critical section "allocate the next sequence number
  and append the resulting line to the active segment", the same pattern
  OpenHands's own ``EventLog`` uses. Keeps two processes (or two threads racing
  past the in-process lock in :class:`napmem.sequence.DeviceSequence`) from ever
  interleaving.
* :func:`hold_exclusive` / :func:`is_held_elsewhere` -- liveness of a capture
  process. A recorder holds a lock for as long as it lives; "is another recorder
  alive?" is "can I NOT take that lock?". This replaces probing a PID with
  ``os.kill(pid, 0)``, which is unsafe on Windows (there ``os.kill`` with a
  non-console signal *terminates* the process) and PID-reuse-prone everywhere.

Implementation: ``fcntl.flock`` on POSIX, ``msvcrt.locking`` (byte 0 of the lock
file) on Windows. Both are per open handle, so two handles in one process conflict
exactly as two processes do.
"""

from __future__ import annotations

import contextlib
import errno
import os
import time
from pathlib import Path
from typing import Iterator, Optional

from napmem.osutil import IS_WINDOWS, O_BINARY

if IS_WINDOWS:
    import msvcrt
else:
    import fcntl

_LOCK_BUSY_ERRNOS = {errno.EACCES, errno.EAGAIN, errno.EDEADLK}


def _try_lock(fd: int) -> bool:
    """Take the exclusive lock without waiting. False if someone else holds it."""
    if IS_WINDOWS:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError as exc:
            if exc.errno in _LOCK_BUSY_ERRNOS:
                return False
            raise
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def _unlock(fd: int) -> None:
    if IS_WINDOWS:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)


def _lock(fd: int, timeout: Optional[float]) -> None:
    """Take the exclusive lock, waiting up to ``timeout`` seconds (forever if None)."""
    if timeout is None and not IS_WINDOWS:
        fcntl.flock(fd, fcntl.LOCK_EX)  # native blocking wait
        return
    deadline = None if timeout is None else time.monotonic() + timeout
    delay = 0.002
    while not _try_lock(fd):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("timed out waiting for lock")
        time.sleep(delay)
        delay = min(delay * 2, 0.05)


def _open_lock_file(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    return os.open(path, os.O_RDWR | os.O_CREAT | O_BINARY, 0o600)


@contextlib.contextmanager
def device_lock(events_device_dir: Path, timeout: float | None = None) -> Iterator[None]:
    """Hold an exclusive lock on ``{events_device_dir}/.write.lock``.

    Blocks until the lock is available unless ``timeout`` is given, in which case a
    :class:`TimeoutError` is raised if it can't be acquired in time.
    """
    fd = _open_lock_file(events_device_dir / ".write.lock")
    try:
        try:
            _lock(fd, timeout)
        except TimeoutError:
            raise TimeoutError("timed out waiting for device write lock") from None
        try:
            yield
        finally:
            _unlock(fd)
    finally:
        os.close(fd)


class HeldLock:
    """An exclusive lock held until :meth:`release` (or process exit)."""

    def __init__(self, fd: int):
        self._fd: Optional[int] = fd

    def release(self) -> None:
        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        try:
            _unlock(fd)
        except OSError:
            pass
        finally:
            os.close(fd)

    def __del__(self) -> None:  # best-effort; the OS also drops it at process exit
        try:
            self.release()
        except Exception:
            pass


def hold_exclusive(path: Path, wait: float = 0.25) -> Optional[HeldLock]:
    """Take an exclusive lock on ``path`` and keep it. ``None`` if another handle
    (this process or another) already holds it after ``wait`` seconds."""
    fd = _open_lock_file(path)
    try:
        _lock(fd, wait)
    except TimeoutError:
        os.close(fd)
        return None
    except BaseException:
        os.close(fd)
        raise
    return HeldLock(fd)


def is_held_elsewhere(path: Path) -> bool:
    """True if some other handle currently holds the lock on ``path``.

    Probes by trying to take (and immediately release) the lock; a missing file
    means nobody holds it. Never creates the file.
    """
    try:
        fd = os.open(path, os.O_RDWR | O_BINARY)
    except FileNotFoundError:
        return False
    try:
        if _try_lock(fd):
            _unlock(fd)
            return False
        return True
    finally:
        os.close(fd)
