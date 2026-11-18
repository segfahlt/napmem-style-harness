"""Shared builders for dataset-compiler tests (exact control over device/seq/time)."""

from __future__ import annotations

import itertools
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from napmem.config import events_root
from napmem.events.envelope import (
    ArtifactRef,
    DataClassification,
    EventEnvelope,
    EventType,
    TrainingEligibility,
)
from napmem.store.segment_store import write_finalized_segment

T0 = datetime(2026, 11, 1, 12, 0, 0, tzinfo=timezone.utc)
_counter = itertools.count(1)


class Builder:
    """Builds envelopes with monotone ids/seq per device and writes them as segments."""

    def __init__(self, home: Path, device_id: str = "dev-A"):
        self.home = home
        self.device_id = device_id
        self.seq = 0
        self.events: list[EventEnvelope] = []

    def ev(
        self,
        event_type: EventType,
        session: str = "S1",
        payload: Optional[dict] = None,
        *,
        parent: Optional[str] = None,
        references: tuple[str, ...] = (),
        classification: DataClassification = DataClassification.UNCLASSIFIED,
        eligible: TrainingEligibility = TrainingEligibility.ELIGIBLE,
        harness: str = "openhands",
        artifact: Optional[ArtifactRef] = None,
        at: Optional[datetime] = None,
        event_id: Optional[str] = None,
        device_id: Optional[str] = None,
        seq: Optional[int] = None,
    ) -> EventEnvelope:
        n = next(_counter)
        if seq is None:
            self.seq += 1
            seq = self.seq
        e = EventEnvelope.create(
            event_id=event_id or f"01TEST{n:020d}",
            event_type=event_type,
            device_id=device_id or self.device_id,
            session_id=session,
            seq=seq,
            observed_at=at or (T0 + timedelta(seconds=seq)),
            source_harness=harness,
            payload=payload or {},
            parent_event_id=parent,
            references=list(references),
            artifact_ref=artifact,
            classification=classification,
            training_eligible=eligible,
        )
        self.events.append(e)
        return e

    def flush(self) -> None:
        """Write everything built so far as immutable segments (one per device/day)."""
        by_device: dict[str, list[EventEnvelope]] = {}
        for e in self.events:
            by_device.setdefault(e.device_id, []).append(e)
        for device, envs in by_device.items():
            envs.sort(key=lambda e: e.seq)
            write_finalized_segment(
                events_root(self.home), device, [e.model_dump_json().encode("utf-8") for e in envs], when=envs[0].observed_at
            )
        self.events = []
