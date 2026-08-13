"""Read-side helpers for scanning the derived-data tree directly off disk.

Mirrors ``napmem.query``'s "no index, personal-scale direct scan" approach
(see ``docs/architecture.md``'s "no local index database" section), applied
to ``derived/v1`` instead of ``events/v1``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import zstandard

from napmem.config import derived_root
from napmem.derived.record import DerivedKind, DerivedRecord
from napmem.query import iter_segment_files_for_device


def iter_derived_segment_files(home: Path, device: Optional[str] = None) -> list[Path]:
    root = derived_root(home)
    if not root.exists():
        return []
    files: list[Path] = []
    for device_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if device is not None and device_dir.name != device:
            continue
        files.extend(iter_segment_files_for_device(device_dir))
    return files


def read_derived_records_from_file(path: Path) -> Iterator[DerivedRecord]:
    if path.name.endswith(".jsonl.zst"):
        data = zstandard.ZstdDecompressor().decompress(path.read_bytes())
    else:
        data = path.read_bytes()
    for line in data.split(b"\n"):
        if not line.strip():
            continue
        yield DerivedRecord.model_validate_json(line)


def iter_all_derived(home: Path, device: Optional[str] = None) -> Iterator[DerivedRecord]:
    for path in iter_derived_segment_files(home, device):
        yield from read_derived_records_from_file(path)


def derived_by_id(home: Path, derived_id: str) -> Optional[DerivedRecord]:
    for rec in iter_all_derived(home):
        if rec.derived_id == derived_id:
            return rec
    return None


def members_of_episode(home: Path, episode_id: str) -> list[DerivedRecord]:
    """All node/relationship records belonging to ``episode_id``."""
    return [r for r in iter_all_derived(home) if r.episode_id == episode_id]


def latest_episode(home: Path, device: Optional[str] = None) -> Optional[DerivedRecord]:
    """The most recently produced episode record, or ``None`` if there are none.

    Used to let ``napmem episodes show``/``extract`` default to "whatever I
    just assembled" instead of requiring a copy-pasted episode_id.
    """
    episodes = (r for r in iter_all_derived(home, device) if r.derived_type == DerivedKind.EPISODE)
    return max(episodes, key=lambda r: r.produced_at, default=None)
