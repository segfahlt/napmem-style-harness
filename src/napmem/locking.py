"""Cross-process critical section for sequence-increment + segment-append.

A single ``flock``-based advisory lock per device, held for the duration of
"allocate the next sequence number and append the resulting line to the
active segment" -- the same pattern OpenHands's own ``EventLog`` uses
(confirmed in the PoC this plan is based on), which is what keeps two
processes (or two threads racing past the in-process lock in
:class:`napmem.sequence.DeviceSequence`) from ever interleaving badly.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
from pathlib import Path
from typing import Iterator


@contextlib.contextmanager
def device_lock(events_device_dir: Path, timeout: float | None = None) -> Iterator[None]:
    """Hold an exclusive flock on ``{events_device_dir}/.write.lock``.

    Blocks until the lock is available unless ``timeout`` is given, in
    which case a :class:`TimeoutError` is raised if it can't be acquired in
    time (polled acquisition -- flock itself has no native timeout).
    """
    events_device_dir.mkdir(parents=True, exist_ok=True)
    lock_path = events_device_dir / ".write.lock"
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if timeout is None:
            fcntl.flock(fd, fcntl.LOCK_EX)
        else:
            _flock_with_timeout(fd, timeout)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _flock_with_timeout(fd: int, timeout: float) -> None:
    import time

    deadline = time.monotonic() + timeout
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for device write lock")
            time.sleep(0.01)
