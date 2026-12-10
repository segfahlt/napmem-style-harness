"""EventRecorder: the single write path for captured events, fail-open by design.

OpenHands invokes the capture callback synchronously inside its own agent
loop (confirmed in the PoC this plan is based on), so a bug in capture must
never be allowed to abort or corrupt the user's live session. Every code
path inside :meth:`EventRecorder.record` is therefore wrapped in a single
``try/except Exception``: any internal failure (disk full, a corrupted
sequence file, a lock timeout, ...) is logged to ``capture.errors.log``
(exception type/message + event_type only -- never payload content, which
could contain secrets) and swallowed. ``record`` returns the written
:class:`~napmem.events.envelope.EventEnvelope` on success or ``None`` on
either an incognito no-op or a swallowed failure.

Incognito sessions never touch disk under ``events/`` or ``artifacts/``:
the store/sequence/artifact objects are never even constructed, and
``record`` short-circuits to ``None`` before anything else runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

from ulid import ULID

from napmem.artifacts.store import ArtifactStore
from napmem.config import (
    append_capture_log,
    artifacts_root,
    events_root,
    napmem_home,
    seq_root,
)
from napmem.device import get_or_create_device_identity
from napmem.events.envelope import (
    ArtifactRef,
    DataClassification,
    EventEnvelope,
    EventType,
    TrainingEligibility,
)
from napmem.events.scrubber import redact_pure, scrub_bytes, scrub_payload
from napmem.locking import device_lock
from napmem.sequence import sequence_for_device
from napmem.store.segment_store import SegmentStore, recover_orphaned_segments


class EventRecorder:
    def __init__(
        self,
        source_harness: str,
        session_id: str,
        source_harness_version: Optional[str] = None,
        home: Optional[Path] = None,
        device_id: Optional[str] = None,
        incognito: bool = False,
    ):
        self.source_harness = source_harness
        self.source_harness_version = source_harness_version
        self.session_id = session_id
        self.incognito = incognito
        self._home = home or napmem_home()
        self._closed = False

        if incognito:
            # device.json is install-identity metadata, not captured
            # interaction content, so it IS still written here (per
            # AGENTS.md / the plan) -- but events/, artifacts/, and seq/
            # are never touched: nothing under them is created or opened.
            identity = get_or_create_device_identity(self._home)
            self.device_id = device_id or identity.device_id
            self._segment_store = None
            self._sequence = None
            self._artifact_store = None
            self._events_device_dir = None
            return

        identity = get_or_create_device_identity(self._home)
        self.device_id = device_id or identity.device_id

        self._events_root = events_root(self._home)
        self._events_device_dir = self._events_root / self.device_id
        self._sequence = sequence_for_device(seq_root(self._home), self.device_id)
        self._artifact_store = ArtifactStore(artifacts_root(self._home))

        with device_lock(self._events_device_dir):
            self._segment_store = SegmentStore(self._events_root, self.device_id)
            # Sweep for anything left behind by an unclean shutdown, on
            # every startup, as specified in the plan.
            recover_orphaned_segments(
                self._events_root, self.device_id, exclude=self._segment_store.active_path
            )

    def close(self) -> None:
        """Release this recorder's claim on the active segment.

        Drops the liveness lock and marker so other processes (``napmem sync
        push``, orphan recovery) can tell this capture has ended and finalize its
        segment. Safe to call more than once; recording afterwards is not supported.
        """
        self._closed = True
        if self._segment_store is not None:
            self._segment_store.close()

    def record(
        self,
        event_type: EventType,
        payload: Optional[dict] = None,
        large_payload: Optional[bytes | str] = None,
        large_payload_content_type: str = "text/plain",
        parent_event_id: Optional[str] = None,
        references: Iterable[str] = (),
        classification: DataClassification = DataClassification.UNCLASSIFIED,
        training_eligible: TrainingEligibility = TrainingEligibility.UNKNOWN,
    ) -> Optional[EventEnvelope]:
        if self.incognito or self._closed:
            return None
        try:
            return self._record(
                event_type=event_type,
                payload=payload or {},
                large_payload=large_payload,
                large_payload_content_type=large_payload_content_type,
                parent_event_id=parent_event_id,
                references=list(references),
                classification=classification,
                training_eligible=training_eligible,
            )
        except Exception as exc:  # noqa: BLE001 - deliberate catch-all, see module docstring
            safe_msg, _ = redact_pure(str(exc))
            append_capture_log(
                {
                    "type": "capture_failure",
                    "event_type": getattr(event_type, "value", str(event_type)),
                    "exception_type": type(exc).__name__,
                    "exception_message": safe_msg,
                },
                home=self._home,
            )
            return None

    def _record(
        self,
        *,
        event_type: EventType,
        payload: dict,
        large_payload: Optional[bytes | str],
        large_payload_content_type: str,
        parent_event_id: Optional[str],
        references: list[str],
        classification: DataClassification,
        training_eligible: TrainingEligibility,
    ) -> EventEnvelope:
        assert self._sequence is not None
        assert self._segment_store is not None
        assert self._artifact_store is not None
        assert self._events_device_dir is not None

        event_id = str(ULID())
        scrubbed_payload = scrub_payload(payload, event_id, home=self._home)

        artifact_ref: Optional[ArtifactRef] = None
        if large_payload is not None:
            data = (
                large_payload.encode("utf-8")
                if isinstance(large_payload, str)
                else large_payload
            )
            data = scrub_bytes(data, event_id, home=self._home)
            artifact_ref = self._artifact_store.put(data, large_payload_content_type)

        with device_lock(self._events_device_dir):
            seq = self._sequence.next()
            envelope = EventEnvelope.create(
                event_id=event_id,
                event_type=event_type,
                device_id=self.device_id,
                session_id=self.session_id,
                seq=seq,
                source_harness=self.source_harness,
                source_harness_version=self.source_harness_version,
                parent_event_id=parent_event_id,
                references=references,
                payload=scrubbed_payload,
                artifact_ref=artifact_ref,
                classification=classification,
                training_eligible=training_eligible,
            )
            self._segment_store.append(envelope)

        return envelope
