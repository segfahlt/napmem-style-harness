from __future__ import annotations

import os
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
import zstandard

from napmem.store.segment_store import SegmentStore, recover_orphaned_segments, write_finalized_segment


def _read(path: Path) -> list[dict]:
    data = zstandard.ZstdDecompressor().decompress(path.read_bytes())
    return [json.loads(line) for line in data.split(b"\n") if line]


def test_writes_immutable_zst_in_day_bucket(tmp_path: Path):
    when = datetime(2026, 10, 12, 20, 0, tzinfo=timezone.utc)
    path = write_finalized_segment(tmp_path, "dev-x", [b'{"a":1}', b'{"a":2}'], when)

    assert path.name.endswith(".jsonl.zst")
    assert path.parent == tmp_path / "dev-x" / "2026" / "10" / "12"
    assert _read(path) == [{"a": 1}, {"a": 2}]
    if os.name != "nt":  # POSIX mode bits; Windows uses ACLs
        assert oct(path.stat().st_mode & 0o777) == "0o600"
    assert not list(path.parent.glob("*.tmp"))


def test_two_writes_never_overwrite(tmp_path: Path):
    when = datetime(2026, 10, 12, tzinfo=timezone.utc)
    a = write_finalized_segment(tmp_path, "d", [b'{"n":1}'], when)
    b = write_finalized_segment(tmp_path, "d", [b'{"n":2}'], when)
    assert a != b
    assert _read(a) == [{"n": 1}] and _read(b) == [{"n": 2}]


def test_empty_segment_refused(tmp_path: Path):
    with pytest.raises(ValueError):
        write_finalized_segment(tmp_path, "d", [], datetime(2026, 1, 1, tzinfo=timezone.utc))


def test_recovery_sweep_leaves_finalized_segments_alone(tmp_path: Path):
    when = datetime(2026, 10, 12, tzinfo=timezone.utc)
    path = write_finalized_segment(tmp_path, "d", [b'{"n":1}'], when)
    before = path.read_bytes()
    assert recover_orphaned_segments(tmp_path, "d") == []
    assert path.read_bytes() == before


def test_live_recorder_on_same_device_dir_is_unaffected(tmp_path: Path):
    """An imported .zst next to a live .part must not confuse resume or rotation."""
    when = datetime.now(timezone.utc)
    imported = write_finalized_segment(tmp_path, "d", [b'{"n":1}'], when)
    store = SegmentStore(tmp_path, "d")
    assert store.active_path is not None and store.active_path.name.endswith(".jsonl.part")
    assert imported.exists()
    store.close()
