"""Append-only JSONL event segments, with rotation and crash recovery.

Layout: ``events/v1/{device_id}/{yyyy}/{mm}/{dd}/{segment_id}.jsonl.part``
for the segment currently being written, dated by the local day it was
opened in. Once rotated it becomes
``events/v1/{device_id}/{yyyy}/{mm}/{dd}/{segment_id}.jsonl.zst`` and is
never touched again -- immutable, per AGENTS.md's synchronization
requirements ("no overwrite of an object with different bytes").

Rotation happens when any of these trip, checked before each append:
size (default 16 MB), age (default 1 hour, measured from the ULID segment
id's embedded timestamp), or a local-midnight day-boundary crossing --
segments never straddle a date bucket, so a day's events always live under
that day's directory.

Crash recovery: on resuming an existing ``.part`` (this device's process
restarted, or a previous run crashed mid-write), any truncated trailing
line is dropped *before* further appends -- corrupted bytes are never
reinterpreted as data. ``recover_orphaned_segments`` sweeps a device's
whole tree for stale ``.part`` files (e.g. left behind by an unclean
shutdown on a previous day) and finalizes them into ``.zst``; this runs
automatically when :class:`napmem.recorder.EventRecorder` starts up, and
explicitly via ``napmem doctor``.

Sweep safety: each :class:`SegmentStore` keeps a ``.active`` pidfile naming
the ``.part`` it currently owns. ``recover_orphaned_segments`` honors that
pidfile, so a sweep from a *different* process (``napmem doctor``) while
another capture is still running will skip the live segment and never race
it -- finalizing a concurrently-written segment would drop its unwritten
events. When the owning process dies the pid goes stale and the segment is
swept normally on a later run.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol

import zstandard
from ulid import ULID

from napmem.locking import HeldLock, hold_exclusive, is_held_elsewhere
from napmem.osutil import (
    O_BINARY,
    publish_create_only,
    read_text_shared,
    replace_atomic,
    unlink_quiet,
    validate_safe_id,
    write_all,
)

DEFAULT_MAX_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_AGE = timedelta(hours=1)

_PART_SUFFIX = ".jsonl.part"
_ZST_SUFFIX = ".jsonl.zst"
_ACTIVE_MARKER_NAME = ".active"
_ACTIVE_LOCK_NAME = ".active.lock"


class AppendableRecord(Protocol):
    """Structural type for anything a :class:`SegmentStore` can append.

    Both ``napmem.events.envelope.EventEnvelope`` (raw) and
    ``napmem.derived.record.DerivedRecord`` (derived) satisfy this -- the
    store itself doesn't care which, it only needs one JSON line per record.
    """

    def model_dump_json(self) -> str: ...


def _day_dir(events_root: Path, device_id: str, when: datetime) -> Path:
    validate_safe_id(device_id, "device_id")
    return events_root / device_id / f"{when.year:04d}" / f"{when.month:02d}" / f"{when.day:02d}"


def _part_to_zst_name(part_name: str) -> str:
    assert part_name.endswith(_PART_SUFFIX)
    base = part_name[: -len(_PART_SUFFIX)]
    return base + _ZST_SUFFIX


def _fix_truncated_tail(part_path: Path) -> bool:
    """Drop any trailing bytes after the last syntactically valid JSON line.

    Returns True if the file was modified. Uses tmp-then-rename so the fix
    itself can never leave a partially-rewritten ``.part`` behind.
    """
    data = part_path.read_bytes()
    if not data:
        return False

    good_lines: list[bytes] = []
    for line in data.split(b"\n"):
        if line == b"":
            continue
        try:
            json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        good_lines.append(line)

    fixed = b"".join(line + b"\n" for line in good_lines)
    if fixed == data:
        return False

    tmp = part_path.with_name(f".{part_path.name}.fix-{os.getpid()}-{os.urandom(4).hex()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_BINARY, 0o600)
    try:
        write_all(fd, fixed)
        os.fsync(fd)
    finally:
        os.close(fd)
    replace_atomic(tmp, part_path)
    return True


def _finalize_segment(part_path: Path) -> Path:
    """Compress a ``.part`` file into an immutable ``.zst`` and remove the ``.part``."""
    zst_path = part_path.with_name(_part_to_zst_name(part_path.name))
    tmp_path = zst_path.with_name(f".{zst_path.name}.tmp-{os.getpid()}-{os.urandom(4).hex()}")

    data = part_path.read_bytes()
    compressor = zstandard.ZstdCompressor(level=10)
    compressed = compressor.compress(data)

    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_BINARY, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(compressed)
            f.flush()
            os.fsync(f.fileno())
        publish_create_only(tmp_path, zst_path)
    finally:
        unlink_quiet(tmp_path)

    part_path.unlink(missing_ok=True)
    return zst_path


def write_finalized_segment(
    events_root: Path, device_id: str, lines: list[bytes], when: datetime
) -> Path:
    """Write already-serialized event lines straight to an immutable ``.zst``.

    Used by :mod:`napmem.imports` for events captured on *another* device.
    The segment is never a ``.part``: nothing is ever appended to it, no
    ``.active`` marker is involved, and :func:`recover_orphaned_segments`
    has nothing to sweep -- so importing can never race a live recorder.

    ``when`` picks the ``{yyyy}/{mm}/{dd}`` bucket. Write is tmp-then-rename
    with fsync, so a reader never sees a partial segment; the segment id is a
    fresh ULID, so two imports never overwrite each other.

    ``lines`` are the exact bytes (without trailing newline) to store, one
    event per entry.
    """
    if not lines:
        raise ValueError("refusing to write an empty segment")
    day_dir = _day_dir(events_root, device_id, when)
    day_dir.mkdir(parents=True, exist_ok=True)
    zst_path = day_dir / f"{ULID()}{_ZST_SUFFIX}"
    tmp_path = zst_path.with_name(f".{zst_path.name}.tmp-{os.getpid()}-{os.urandom(4).hex()}")

    payload = b"".join(line + b"\n" for line in lines)
    compressed = zstandard.ZstdCompressor(level=10).compress(payload)

    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_BINARY, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(compressed)
            f.flush()
            os.fsync(f.fileno())
        publish_create_only(tmp_path, zst_path)
    finally:
        unlink_quiet(tmp_path)
    return zst_path


def _live_active_segment(device_dir: Path) -> Path | None:
    """Return the ``.part`` a currently-running recorder owns, if any.

    A live :class:`SegmentStore` holds an exclusive OS lock on ``.active.lock``
    for as long as it lives; the OS drops it if the process dies, however it
    dies. So "is a recorder alive?" is "is that lock held by someone else?" --
    portable (Linux/macOS/WSL/Windows), immune to PID reuse, and it never signals
    a process (``os.kill(pid, 0)`` would *terminate* the process on Windows).
    The ``.active`` marker only says *which* segment the live owner has open.
    (A recorder from before this lock existed holds none and is treated as not
    live; upgrade with no capture running.)
    """
    if not is_held_elsewhere(device_dir / _ACTIVE_LOCK_NAME):
        return None
    marker = device_dir / _ACTIVE_MARKER_NAME
    try:
        _pid_s, seg_name = read_text_shared(marker).strip().split()
    except (OSError, ValueError):
        return None
    # Locate the owned segment under its actual day directory.
    matches = list(device_dir.glob(f"*/*/*/{seg_name}"))
    return matches[0] if matches else None


def recover_orphaned_segments(events_root: Path, device_id: str, exclude: Path | None = None) -> list[str]:
    """Finalize any stale ``.part`` files for a device, fixing truncation first.

    ``exclude`` lets a live :class:`SegmentStore` skip its own currently-open
    active segment when it calls this at startup. Independently, the ``.active``
    pidfile is honored so a *different* concurrently-running capture process's
    active segment is never finalized either -- finalizing it would race the
    live writer and silently drop its events (the failure mode fixed here).
    """
    validate_safe_id(device_id, "device_id")
    device_dir = events_root / device_id
    finalized: list[str] = []
    if not device_dir.exists():
        return finalized

    live = _live_active_segment(device_dir)

    def _is_live(part_path: Path) -> bool:
        if exclude is not None and part_path.resolve() == exclude.resolve():
            return True
        return live is not None and part_path.resolve() == live.resolve()

    for part_path in sorted(device_dir.glob("*/*/*/*" + _PART_SUFFIX)):
        if _is_live(part_path):
            continue
        _fix_truncated_tail(part_path)
        zst_path = _finalize_segment(part_path)
        finalized.append(zst_path.name)
    return finalized


class SegmentStore:
    """Manages one device's active JSONL segment and its rotation lifecycle.

    Not internally locked: callers (the recorder) are expected to hold
    :func:`napmem.locking.device_lock` around ``append`` so
    sequence-allocation and segment-append form one critical section, as
    specified in the plan.
    """

    def __init__(
        self,
        events_root: Path,
        device_id: str,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_age: timedelta = DEFAULT_MAX_AGE,
    ):
        self._events_root = events_root
        self._device_id = device_id
        self._max_bytes = max_bytes
        self._max_age = max_age
        self._active_path: Path | None = None
        self._liveness: HeldLock | None = None
        self._open_or_resume_active(datetime.now())

    @property
    def active_path(self) -> Path | None:
        return self._active_path

    def _marker_path(self) -> Path:
        return (self._events_root / self._device_id) / _ACTIVE_MARKER_NAME

    def _write_active_marker(self) -> None:
        """Record which ``.part`` this store owns, so orphan-recovery won't touch it."""
        assert self._active_path is not None
        if self._liveness is None:
            # Held for this store's whole life so other processes can tell a live
            # recorder from a dead one's leftovers. If another handle already
            # holds it (a second store in the same process) we simply don't own
            # it: that other holder is the live one.
            self._liveness = hold_exclusive(self._marker_path().with_name(_ACTIVE_LOCK_NAME))
        marker = self._marker_path()
        tmp = marker.with_name(f".active.tmp-{os.getpid()}-{os.urandom(4).hex()}")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_BINARY, 0o600)
        try:
            write_all(fd, f"{os.getpid()} {self._active_path.name}\n".encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            replace_atomic(tmp, marker)
        except BaseException:
            unlink_quiet(tmp)
            raise

    def _drop_active_marker(self) -> None:
        """Remove the pidfile only if this store holds liveness and still owns it."""
        if self._liveness is None:
            return
        marker = self._marker_path()
        try:
            if marker.exists() and self._active_path is not None:
                if read_text_shared(marker).strip().endswith(self._active_path.name):
                    marker.unlink(missing_ok=True)
        except OSError:
            pass

    def close(self) -> None:
        self._drop_active_marker()
        if self._liveness is not None:
            self._liveness.release()
            self._liveness = None

    def __del__(self) -> None:  # noqa: D105 - best-effort pidfile hygiene
        try:
            self.close()
        except Exception:
            pass

    def _open_or_resume_active(self, now: datetime) -> None:
        day_dir = _day_dir(self._events_root, self._device_id, now)
        day_dir.mkdir(parents=True, exist_ok=True)

        parts = sorted(day_dir.glob("*" + _PART_SUFFIX))
        if parts:
            *stale, resume = parts
            for p in stale:
                _fix_truncated_tail(p)
                _finalize_segment(p)
            _fix_truncated_tail(resume)
            self._active_path = resume
        else:
            segment_id = str(ULID())
            self._active_path = day_dir / f"{segment_id}{_PART_SUFFIX}"
            self._write_active_marker()
            self._active_path.touch(mode=0o600, exist_ok=True)
            return
        self._write_active_marker()

    def _segment_id(self) -> str:
        assert self._active_path is not None
        return self._active_path.name[: -len(_PART_SUFFIX)]

    def _segment_open_time(self) -> datetime:
        return ULID.from_str(self._segment_id()).datetime

    def _needs_rotation(self, now: datetime) -> bool:
        assert self._active_path is not None
        if self._active_path.exists():
            if self._active_path.stat().st_size >= self._max_bytes:
                return True
        # Age comes from the segment id's embedded ULID timestamp, which is
        # always tz-aware (UTC) -- compare against a tz-aware "now" too,
        # independent of `now` (local, naive) used below for day bucketing.
        if datetime.now(timezone.utc) - self._segment_open_time() >= self._max_age:
            return True
        day_dir = _day_dir(self._events_root, self._device_id, now)
        if self._active_path.parent != day_dir:
            return True
        return False

    def _rotate(self, now: datetime) -> None:
        assert self._active_path is not None
        if self._active_path.exists() and self._active_path.stat().st_size > 0:
            _finalize_segment(self._active_path)
        else:
            # empty segment, nothing worth keeping
            self._active_path.unlink(missing_ok=True)
        self._open_or_resume_active(now)

    def append(self, envelope: AppendableRecord) -> Path:
        """Append one record as a single JSON line, rotating first if needed.

        Returns the path of the segment the line was actually written to.
        """
        now = datetime.now()
        if self._active_path is None or not self._active_path.exists():
            # Another process rotated/finalized the segment we had cached;
            # never recreate an already-finalized ULID's .part file.
            self._open_or_resume_active(now)
        if self._needs_rotation(now):
            self._rotate(now)

        assert self._active_path is not None
        line = envelope.model_dump_json().encode("utf-8") + b"\n"
        fd = os.open(self._active_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | O_BINARY, 0o600)
        try:
            write_all(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)
        return self._active_path

    def recover_orphans(self) -> list[str]:
        """Finalize any stale ``.part`` files belonging to this device, excluding ours."""
        return recover_orphaned_segments(self._events_root, self._device_id, exclude=self._active_path)
