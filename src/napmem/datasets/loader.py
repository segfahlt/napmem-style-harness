"""Load every captured event from every device, validated and de-duplicated.

The compiler never trusts what is on disk blindly (AGENTS.md: "Validate schemas and
integrity hashes. Deduplicate by IDs and hashes."):

* each line must parse as an :class:`EventEnvelope` and its integrity hash must
  verify; anything else is **quarantined** (reported, never used);
* the same ``event_id`` with identical content is a harmless duplicate (the same
  event reached this machine twice, e.g. via two syncs);
* the same ``event_id`` with *different* content is a **conflict**: every copy is
  dropped and reported, because there is no way to know which is true.

Both closed ``.jsonl.zst`` segments and live ``.jsonl.part`` segments are read (a
live segment may end in a truncated line; that line is simply quarantined).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import zstandard
from pydantic import ValidationError

from napmem.config import events_root
from napmem.events.envelope import EventEnvelope
from napmem.query import iter_segment_files

MAX_SEGMENT_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class Quarantined:
    reason: str
    where: str  # "<relative segment path>:<line>"
    event_id: str | None = None


@dataclass
class Corpus:
    events: dict[str, EventEnvelope] = field(default_factory=dict)
    quarantined: list[Quarantined] = field(default_factory=list)
    duplicates: int = 0
    conflicts: list[str] = field(default_factory=list)  # event_ids whose copies disagreed
    files_scanned: int = 0

    def summary(self) -> dict:
        return {
            "events": len(self.events),
            "files_scanned": self.files_scanned,
            "duplicates": self.duplicates,
            "conflicts": len(self.conflicts),
            "quarantined": len(self.quarantined),
        }


def _read_lines(path: Path) -> list[bytes]:
    data = path.read_bytes()
    if path.name.endswith(".jsonl.zst"):
        data = zstandard.ZstdDecompressor().decompress(data, max_output_size=MAX_SEGMENT_BYTES)
    return data.split(b"\n")


def load_corpus(home: Path) -> Corpus:
    corpus = Corpus()
    conflicted: set[str] = set()
    root = events_root(home)
    for path in iter_segment_files(home):
        corpus.files_scanned += 1
        rel = path.relative_to(root).as_posix() if root in path.parents else path.name
        try:
            lines = _read_lines(path)
        except (zstandard.ZstdError, OSError) as exc:
            corpus.quarantined.append(Quarantined(f"unreadable segment: {type(exc).__name__}", rel))
            continue
        for lineno, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            where = f"{rel}:{lineno}"
            try:
                env = EventEnvelope.model_validate_json(line)
            except ValidationError:
                corpus.quarantined.append(Quarantined("invalid or truncated envelope", where))
                continue
            if not env.verify_integrity():
                corpus.quarantined.append(Quarantined("integrity hash mismatch", where, env.event_id))
                continue
            if env.event_id in conflicted:
                continue
            prior = corpus.events.get(env.event_id)
            if prior is None:
                corpus.events[env.event_id] = env
            elif prior.integrity_hash == env.integrity_hash:
                corpus.duplicates += 1
            else:
                conflicted.add(env.event_id)
                del corpus.events[env.event_id]
                corpus.conflicts.append(env.event_id)
                corpus.quarantined.append(Quarantined("conflicting content for one event_id", where, env.event_id))
    return corpus
