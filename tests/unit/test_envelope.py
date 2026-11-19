from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from napmem.events.envelope import (
    ArtifactRef,
    DataClassification,
    EventEnvelope,
    EventType,
    TrainingEligibility,
)
from napmem.events.hashing import compute_integrity_hash


def _make(**overrides):
    kwargs = dict(
        event_type=EventType.MESSAGE_USER,
        device_id="dev-1",
        session_id="sess-1",
        seq=1,
        source_harness="openhands",
        payload={"text": "hi"},
    )
    kwargs.update(overrides)
    return EventEnvelope.create(**kwargs)


def test_defaults():
    env = _make()
    assert env.schema_version == 1
    assert env.classification == DataClassification.UNCLASSIFIED
    assert env.training_eligible == TrainingEligibility.UNKNOWN
    assert env.parent_event_id is None
    assert env.references == []
    assert env.artifact_ref is None
    assert env.source_harness_version is None


def test_event_id_is_ulid_like_and_unique():
    a = _make()
    b = _make()
    assert a.event_id != b.event_id
    assert len(a.event_id) == 26  # ULID canonical string length


def test_frozen_immutable():
    env = _make()
    with pytest.raises(ValidationError):
        env.payload = {"changed": True}  # type: ignore[misc]


def test_integrity_hash_verifies():
    env = _make()
    assert env.verify_integrity() is True


def test_integrity_hash_changes_if_field_tampered():
    env = _make()
    tampered = env.model_copy(update={"payload": {"text": "tampered"}})
    assert tampered.verify_integrity() is False


def test_integrity_hash_recipe_is_reproducible_externally():
    """The recipe documented in docs/event-schema.md must be independently
    reproducible from the raw JSON alone, without importing napmem."""
    env = _make()
    raw = json.loads(env.model_dump_json())
    fields = dict(raw)
    fields.pop("integrity_hash")
    recomputed = compute_integrity_hash(fields)
    assert recomputed == env.integrity_hash


def test_compute_integrity_hash_rejects_hash_key_present():
    with pytest.raises(ValueError):
        compute_integrity_hash({"integrity_hash": "x"})


def test_artifact_ref_round_trip():
    ref = ArtifactRef(sha256="a" * 64, size=10, content_type="text/plain")
    env = _make(artifact_ref=ref)
    assert env.artifact_ref is not None
    assert env.artifact_ref.sha256 == "a" * 64
    assert env.verify_integrity()


def test_event_type_values_cover_phase1_subset():
    expected = {
        "session.started",
        "session.ended",
        "message.user",
        "message.assistant",
        "system_prompt.reference",
        "model.request_metadata",
        "mode.switch",
        "tool.advertised",
        "tool.invoked",
        "tool.completed",
        "tool.denied",
        "tool.failed",
        "patch.proposed",
        "patch.accepted",
        "patch.edited",
        "patch.rejected",
        "patch.reverted",
        "command.outcome",
        "user.correction",
        "user.rating",
        # Additive types for the memory -> decision -> action -> outcome loop.
        # schema_version stays 1: no existing event changed meaning.
        "decision.made",
        "decision.labeled",
        "memory.recalled",
        "memory.retained",
        # Additive data-governance annotations (immutable raw events are never
        # edited, so deleting / invalidating / re-classifying / pinning to the
        # evaluation set is itself an event). See docs/dataset-contract.md.
        "data.invalidated",
        "data.eligibility_set",
        "data.revoked",
        "eval.pinned",
    }
    assert {e.value for e in EventType} == expected


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        EventEnvelope(
            event_id="x",
            event_type=EventType.MESSAGE_USER,
            device_id="d",
            session_id="s",
            seq=1,
            observed_at="2026-01-01T00:00:00+00:00",
            source_harness="openhands",
            integrity_hash="0" * 64,
            unexpected_field="nope",  # type: ignore[call-arg]
        )
