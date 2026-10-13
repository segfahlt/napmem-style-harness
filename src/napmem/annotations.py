"""Explicit accept/reject/edit/correction/rating annotations.

The direct implementation of AGENTS.md's "corrections are new events
referencing earlier events, never in-place mutation": :func:`annotate`
never reads, let alone rewrites, the original event's bytes on disk. It
only ever appends a brand-new :class:`~napmem.events.envelope.EventEnvelope`
whose ``references`` list points at ``target_event_id``.

This is also the *only* way ``accept``/``edit`` ever get captured at all --
OpenHands gives no native signal for a user accepting or hand-editing a
proposed patch, only for outright rejection and hard errors (see the
adapter's dispatch table in :mod:`napmem.adapters.openhands`).

Unlike :meth:`napmem.recorder.EventRecorder.record`, this function does
*not* swallow exceptions. A capture bug during a live, synchronous harness
callback must not blow up the user's session (that's what makes the
recorder fail-open), but an explicit, interactive CLI annotation call is
different: the user is directly waiting on it, so a failure here should be
reported, not silently dropped.

Each call mints a fresh one-shot ``session_id`` (decided in the plan:
simpler than indexing ``event_id -> original session_id``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from ulid import ULID

from napmem.artifacts.store import ArtifactStore
from napmem.config import artifacts_root, events_root, napmem_home, seq_root
from napmem.device import get_or_create_device_identity
from napmem.events.envelope import ArtifactRef, EventEnvelope, EventType
from napmem.events.scrubber import scrub_bytes, scrub_payload
from napmem.locking import device_lock
from napmem.sequence import sequence_for_device
from napmem.store.segment_store import SegmentStore

SOURCE_HARNESS = "napmem-cli"

AnnotationKind = Literal["accept", "reject", "edit", "correct", "rate", "label"]

_KIND_TO_EVENT_TYPE: dict[AnnotationKind, EventType] = {
    "accept": EventType.PATCH_ACCEPTED,
    "reject": EventType.PATCH_REJECTED,
    "edit": EventType.PATCH_EDITED,
    "correct": EventType.USER_CORRECTION,
    "rate": EventType.USER_RATING,
    # Ground-truth label on a ``decision.made`` event: what the human says the
    # decision *should* have been. This is the evaluation signal, so it gets
    # its own event type rather than overloading ``user.correction``.
    "label": EventType.DECISION_LABELED,
}


def annotate(
    home: Optional[Path],
    target_event_id: str,
    kind: AnnotationKind,
    note: Optional[str] = None,
    rating: Optional[int] = None,
    edited_content: Optional[str] = None,
    expected_decision: Optional[dict] = None,
) -> EventEnvelope:
    if kind not in _KIND_TO_EVENT_TYPE:
        raise ValueError(f"unknown annotation kind: {kind!r}")
    if kind == "rate" and rating is None:
        raise ValueError("kind='rate' requires a rating")
    if kind == "label" and expected_decision is None:
        raise ValueError("kind='label' requires expected_decision")

    home = home or napmem_home()
    identity = get_or_create_device_identity(home)
    device_id = identity.device_id
    session_id = str(ULID())
    event_id = str(ULID())

    payload: dict = {"target_event_id": target_event_id}
    if note is not None:
        payload["note"] = note
    if rating is not None:
        payload["score"] = rating
    if expected_decision is not None:
        payload["expected_decision"] = expected_decision
        payload["label_source"] = "cli"

    payload = scrub_payload(payload, event_id, home=home)

    artifact_ref: Optional[ArtifactRef] = None
    artifact_store = ArtifactStore(artifacts_root(home))
    if edited_content is not None:
        data = scrub_bytes(edited_content.encode("utf-8"), event_id, home=home)
        artifact_ref = artifact_store.put(data, "text/plain")

    ev_root = events_root(home)
    events_device_dir = ev_root / device_id
    sequence = sequence_for_device(seq_root(home), device_id)

    with device_lock(events_device_dir):
        segment_store = SegmentStore(ev_root, device_id)
        seq = sequence.next()
        envelope = EventEnvelope.create(
            event_id=event_id,
            event_type=_KIND_TO_EVENT_TYPE[kind],
            device_id=device_id,
            session_id=session_id,
            seq=seq,
            source_harness=SOURCE_HARNESS,
            parent_event_id=None,
            references=[target_event_id],
            payload=payload,
            artifact_ref=artifact_ref,
        )
        segment_store.append(envelope)

    return envelope
