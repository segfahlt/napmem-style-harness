"""Read-side helpers for scanning captured raw events directly off disk.

No local index database yet (see ``docs/architecture.md``'s "no local index
database" section) -- personal-scale capture volume doesn't need one.
Originally lived only in ``napmem.cli.main``; factored out here so the
derived-data layer (episode assembly, provenance lookups) has exactly one
raw-event-scanning implementation to reuse instead of a second copy.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

import zstandard

from napmem.config import events_root
from napmem.events.envelope import EventEnvelope


def iter_segment_files_for_device(device_dir: Path) -> list[Path]:
    files = list(device_dir.glob("*/*/*/*.jsonl.part")) + list(device_dir.glob("*/*/*/*.jsonl.zst"))
    files.sort()
    return files


def iter_segment_files(home: Path, device: Optional[str] = None) -> list[Path]:
    root = events_root(home)
    if not root.exists():
        return []
    files: list[Path] = []
    for device_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if device is not None and device_dir.name != device:
            continue
        files.extend(iter_segment_files_for_device(device_dir))
    return files


def read_events_from_file(path: Path) -> Iterator[EventEnvelope]:
    if path.name.endswith(".jsonl.zst"):
        data = zstandard.ZstdDecompressor().decompress(path.read_bytes())
    else:
        data = path.read_bytes()
    for line in data.split(b"\n"):
        if not line.strip():
            continue
        yield EventEnvelope.model_validate_json(line)


def iter_all_events(
    home: Path, device: Optional[str] = None, since: Optional[datetime] = None
) -> Iterator[EventEnvelope]:
    for path in iter_segment_files(home, device):
        for env in read_events_from_file(path):
            if since is not None and env.observed_at < since:
                continue
            yield env


def events_by_id(home: Path, event_ids: set[str]) -> dict[str, EventEnvelope]:
    """Look up a specific set of raw events by ``event_id`` in one scan.

    Used by the derived-data layer to resolve provenance (e.g. inheriting
    classification/training-eligibility from the raw events a derived
    record cites) without needing an index.
    """
    remaining = set(event_ids)
    found: dict[str, EventEnvelope] = {}
    if not remaining:
        return found
    for env in iter_all_events(home):
        if env.event_id in remaining:
            found[env.event_id] = env
            remaining.discard(env.event_id)
            if not remaining:
                break
    return found
