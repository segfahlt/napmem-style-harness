from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import zstandard

from napmem.events.envelope import EventEnvelope, EventType
from napmem.store.segment_store import SegmentStore, recover_orphaned_segments


def _envelope(seq: int, session_id: str = "sess-1") -> EventEnvelope:
    return EventEnvelope.create(
        event_type=EventType.MESSAGE_USER,
        device_id="dev-1",
        session_id=session_id,
        seq=seq,
        source_harness="openhands",
        payload={"n": seq},
    )


def test_append_writes_valid_jsonl(tmp_path: Path):
    store = SegmentStore(tmp_path, "dev-1")
    path = store.append(_envelope(1))
    assert path.name.endswith(".jsonl.part")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["seq"] == 1


def test_multiple_appends_same_segment(tmp_path: Path):
    store = SegmentStore(tmp_path, "dev-1")
    p1 = store.append(_envelope(1))
    p2 = store.append(_envelope(2))
    assert p1 == p2
    lines = p1.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["seq"] for line in lines] == [1, 2]


def test_rotation_by_size(tmp_path: Path):
    store = SegmentStore(tmp_path, "dev-1", max_bytes=200)
    first_path = store.append(_envelope(1))
    # Keep appending until size rotation triggers (each envelope line is
    # comfortably >20 bytes, so this will exceed max_bytes quickly).
    last_path = first_path
    for i in range(2, 30):
        last_path = store.append(_envelope(i))
        if last_path != first_path:
            break
    assert last_path != first_path
    # The original segment must have been finalized to .zst, immutable.
    zst_path = first_path.with_name(first_path.name[: -len(".jsonl.part")] + ".jsonl.zst")
    assert zst_path.exists()
    assert not first_path.exists()


def test_rotation_by_age(tmp_path: Path):
    store = SegmentStore(tmp_path, "dev-1", max_age=timedelta(seconds=0))
    p1 = store.append(_envelope(1))
    # max_age=0 means the very next append should rotate immediately.
    p2 = store.append(_envelope(2))
    assert p1 != p2
    zst_path = p1.with_name(p1.name[: -len(".jsonl.part")] + ".jsonl.zst")
    assert zst_path.exists()


def test_finalized_segment_is_valid_zstd(tmp_path: Path):
    store = SegmentStore(tmp_path, "dev-1", max_age=timedelta(seconds=0))
    p1 = store.append(_envelope(1))
    store.append(_envelope(2))  # forces rotation of p1
    zst_path = p1.with_name(p1.name[: -len(".jsonl.part")] + ".jsonl.zst")
    raw = zstandard.ZstdDecompressor().decompress(zst_path.read_bytes())
    line = json.loads(raw.decode("utf-8").strip())
    assert line["seq"] == 1


def test_day_boundary_never_straddled(tmp_path: Path):
    # Large max_age so only the day-boundary condition can trigger rotation
    # here -- isolates this check from age-based rotation.
    store = SegmentStore(tmp_path, "dev-1", max_age=timedelta(days=10))
    p1 = store.append(_envelope(1))
    day1 = p1.parent

    # Simulate the active segment having been opened on a previous day: move
    # its file into "yesterday"'s day-dir and repoint the in-memory handle,
    # without touching its embedded open-time (so the age check stays cold).
    yesterday = datetime.now() - timedelta(days=1)
    yesterday_dir = tmp_path / "dev-1" / f"{yesterday.year:04d}" / f"{yesterday.month:02d}" / f"{yesterday.day:02d}"
    yesterday_dir.mkdir(parents=True, exist_ok=True)
    moved_path = yesterday_dir / p1.name
    p1.rename(moved_path)
    store._active_path = moved_path  # type: ignore[attr-defined]

    p2 = store.append(_envelope(2))
    # p2 belongs to *today*'s day-dir (same as day1, since "today" is still
    # today) but must be a brand-new segment file, not a continuation of the
    # one that was living in yesterday's directory.
    assert p2.parent == day1
    assert p2 != moved_path
    assert p2.parent != yesterday_dir
    # the (moved) original segment must have been finalized, immutable
    zst_path = moved_path.with_name(moved_path.name[: -len(".jsonl.part")] + ".jsonl.zst")
    assert zst_path.exists()
    assert not moved_path.exists()


def test_crash_recovery_truncates_partial_trailing_line(tmp_path: Path):
    store = SegmentStore(tmp_path, "dev-1")
    good_path = store.append(_envelope(1))
    store.append(_envelope(2))

    # Simulate a crash mid-write: append a truncated (invalid JSON) line.
    with open(good_path, "ab") as f:
        f.write(b'{"seq": 3, "incomplete')

    # A fresh SegmentStore instance over the same device dir must resume
    # the existing .part, fixing the truncated tail before continuing.
    store2 = SegmentStore(tmp_path, "dev-1")
    lines = good_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["seq"] for line in lines] == [1, 2]

    # And it must remain appendable afterward.
    store2.append(_envelope(4))
    lines = good_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["seq"] for line in lines] == [1, 2, 4]


def test_recover_orphaned_segments_finalizes_stale_parts(tmp_path: Path):
    store = SegmentStore(tmp_path, "dev-1")
    part_path = store.append(_envelope(1))
    # Simulate the process dying: nothing finalizes this .part.
    del store

    recovered = recover_orphaned_segments(tmp_path, "dev-1")
    assert len(recovered) == 1
    assert not part_path.exists()
    zst_path = part_path.with_name(part_path.name[: -len(".jsonl.part")] + ".jsonl.zst")
    assert zst_path.exists()


def test_recover_orphaned_segments_excludes_active(tmp_path: Path):
    store = SegmentStore(tmp_path, "dev-1")
    store.append(_envelope(1))
    recovered = recover_orphaned_segments(tmp_path, "dev-1", exclude=store.active_path)
    assert recovered == []
    assert store.active_path.exists()


def test_recover_does_not_finalize_segment_of_live_recorder(tmp_path: Path):
    # A live SegmentStore owns its active .part (marker names a live pid).
    # Recovery from another process (e.g. `napmem doctor`) must NOT finalize
    # it -- that races the concurrent writer and drops its events. This is
    # the regression for the data-loss bug: doctor finalizing a live .part.
    store = SegmentStore(tmp_path, "dev-1")
    live_part = store.append(_envelope(1))

    recovered = recover_orphaned_segments(tmp_path, "dev-1")
    assert recovered == [], "live recorder's active segment must not be finalized"
    assert live_part.exists(), "live .part must still be on disk, waiting for rotation"
    # The store keeps serving the same active segment.
    assert store.append(_envelope(2)) == live_part
    assert [json.loads(line)["seq"] for line in live_part.read_text(encoding="utf-8").splitlines()] == [1, 2]


def test_recover_finalizes_after_recorder_stops(tmp_path: Path):
    store = SegmentStore(tmp_path, "dev-1")
    part_path = store.append(_envelope(1))
    store.close()  # clean stop: pidfile removed -> recovery may sweep
    assert not (tmp_path / "dev-1" / ".active").exists()

    recovered = recover_orphaned_segments(tmp_path, "dev-1")
    assert len(recovered) == 1
    assert not part_path.exists()
    zst_path = part_path.with_name(part_path.name[: -len(".jsonl.part")] + ".jsonl.zst")
    assert zst_path.exists()
