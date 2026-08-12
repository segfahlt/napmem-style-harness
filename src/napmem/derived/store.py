"""Segment storage for the derived-data tree.

``napmem.store.segment_store.SegmentStore`` already takes its root directory
as a parameter -- it has no hardcoded dependency on ``events/v1`` -- so the
derived layer reuses it directly against ``napmem.config.derived_root``
rather than forking or generalizing it. These are thin, discoverable
wrappers so callers (the recorder, the CLI's read-side scans) don't each
re-derive "which root do derived segments live under."
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from napmem.config import derived_root
from napmem.store.segment_store import SegmentStore, recover_orphaned_segments


def derived_segment_store(home: Optional[Path], device_id: str) -> SegmentStore:
    return SegmentStore(derived_root(home), device_id)


def recover_orphaned_derived_segments(
    home: Optional[Path], device_id: str, exclude: Optional[Path] = None
) -> list[str]:
    return recover_orphaned_segments(derived_root(home), device_id, exclude=exclude)
