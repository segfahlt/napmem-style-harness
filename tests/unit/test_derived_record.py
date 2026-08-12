from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from napmem.derived.record import DerivedKind, DerivedRecord
from napmem.events.envelope import DataClassification, TrainingEligibility
from napmem.events.hashing import compute_integrity_hash


def _make(**overrides):
    kwargs = dict(
        derived_type=DerivedKind.NODE,
        device_id="dev-1",
        seq=1,
        source_harness="napmem-cli",
        derivation_method="manual",
        derivation_version="manual",
        content={"node_type": "constraint", "text": "must be idempotent"},
    )
    kwargs.update(overrides)
    return DerivedRecord.create(**kwargs)


def test_defaults():
    rec = _make()
    assert rec.schema_version == 1
    assert rec.classification == DataClassification.UNCLASSIFIED
    assert rec.training_eligible == TrainingEligibility.UNKNOWN
    assert rec.episode_id is None
    assert rec.source_event_ids == []
    assert rec.source_derived_ids == []
    assert rec.artifact_ref is None
    assert rec.supersedes is None


def test_derived_id_is_ulid_like_and_unique():
    a = _make()
    b = _make()
    assert a.derived_id != b.derived_id
    assert len(a.derived_id) == 26  # ULID canonical string length


def test_frozen_immutable():
    rec = _make()
    with pytest.raises(ValidationError):
        rec.content = {"changed": True}  # type: ignore[misc]


def test_integrity_hash_verifies():
    rec = _make()
    assert rec.verify_integrity() is True


def test_integrity_hash_changes_if_field_tampered():
    rec = _make()
    tampered = rec.model_copy(update={"content": {"node_type": "constraint", "text": "tampered"}})
    assert tampered.verify_integrity() is False


def test_integrity_hash_recipe_matches_raw_event_recipe():
    """Same recipe as EventEnvelope (docs/event-schema.md) -- one auditor,
    one implementation, for both raw and derived records."""
    rec = _make()
    raw = json.loads(rec.model_dump_json())
    fields = dict(raw)
    fields.pop("integrity_hash")
    recomputed = compute_integrity_hash(fields)
    assert recomputed == rec.integrity_hash


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        DerivedRecord(
            derived_id="x",
            derived_type=DerivedKind.NODE,
            device_id="d",
            seq=1,
            produced_at="2026-01-01T00:00:00+00:00",
            source_harness="napmem-cli",
            derivation_method="manual",
            derivation_version="manual",
            integrity_hash="0" * 64,
            unexpected_field="nope",  # type: ignore[call-arg]
        )


def test_episode_kind_has_no_episode_id_by_convention():
    rec = _make(derived_type=DerivedKind.EPISODE, episode_id=None, content={"session_ids": ["s1"]})
    assert rec.derived_type == DerivedKind.EPISODE
    assert rec.episode_id is None


def test_supersedes_round_trips():
    original = _make()
    replacement = _make(supersedes=original.derived_id)
    assert replacement.supersedes == original.derived_id
    assert replacement.derived_id != original.derived_id
