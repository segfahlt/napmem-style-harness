"""Per-device monotonic sequence numbers.

AGENTS.md: "Do not rely exclusively on wall-clock order ... use event
relationships and per-device sequence numbers when reconstructing
sessions." This module hands out that number.

On-disk format: a single fixed-width 20-digit zero-padded ASCII integer in
``seq/{device_id}.state``. Fixed width means every update is an in-place
``seek(0)`` + write of the same number of bytes -- the file's length never
changes, so there is no window where a crash could leave a truncated,
partially-written value on disk (unlike append- or rewrite-based counters).

Durability protocol: the incremented value is written and fsync'd *before*
``next()`` returns it. That means a crash between "value durable on disk"
and "value handed to the caller" can produce a *gap* (a sequence number that
was persisted but never used for an event) but never a *duplicate* or a
*regression* -- a deliberate, documented tradeoff matching AGENTS.md's
sequencing requirement.

Cross-process safety is provided by the caller wrapping ``next()`` in
:func:`napmem.locking.device_lock`. Within a single process, this class is
also safe to call from multiple threads concurrently (an internal lock
guards the read-modify-write), which the test suite exercises directly.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

from napmem.osutil import O_BINARY, validate_safe_id, write_all

_WIDTH = 20


class SequenceCorruptionError(RuntimeError):
    """Raised when a sequence state file exists but is not a valid counter.

    Deliberately loud: a corrupted counter must never be silently treated
    as zero, since that would produce duplicate sequence numbers for
    already-recorded events.
    """


class DeviceSequence:
    """A single device's monotonic event-sequence counter."""

    def __init__(self, state_path: Path):
        self._path = state_path
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def _read_current(self, fd: int) -> int:
        os.lseek(fd, 0, os.SEEK_SET)
        raw = os.read(fd, _WIDTH + 16)  # a little slack in case of trailing junk
        if not raw:
            return 0
        try:
            text = raw.decode("ascii", errors="strict").strip()
        except UnicodeDecodeError as exc:
            raise SequenceCorruptionError(
                f"sequence state file {self._path} contains non-ASCII bytes: {raw!r}"
            ) from exc
        if not text or not text.isdigit() or len(raw.rstrip(b"\n")) != _WIDTH:
            raise SequenceCorruptionError(
                f"sequence state file {self._path} does not contain a valid "
                f"{_WIDTH}-digit counter: {raw!r}"
            )
        return int(text)

    def next(self) -> int:
        """Atomically increment, persist (fsync), and return the new value.

        Must be called with the caller holding the appropriate
        :func:`napmem.locking.device_lock` for cross-process safety; this
        method alone only guarantees thread-safety within one process.
        """
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self._path, os.O_RDWR | os.O_CREAT | O_BINARY, 0o600)
            try:
                current = self._read_current(fd)
                new_value = current + 1
                encoded = f"{new_value:0{_WIDTH}d}".encode("ascii")
                assert len(encoded) == _WIDTH
                os.lseek(fd, 0, os.SEEK_SET)
                write_all(fd, encoded)
                os.fsync(fd)
                return new_value
            finally:
                os.close(fd)

    def peek(self) -> int:
        """Return the current value without incrementing (0 if unset)."""
        with self._lock:
            if not self._path.exists():
                return 0
            fd = os.open(self._path, os.O_RDONLY | O_BINARY)
            try:
                return self._read_current(fd)
            finally:
                os.close(fd)


def sequence_for_device(seq_root: Path, device_id: str) -> DeviceSequence:
    validate_safe_id(device_id, "device_id")
    return DeviceSequence(seq_root / f"{device_id}.state")
