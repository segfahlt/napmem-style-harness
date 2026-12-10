"""The canonical, harness-agnostic capture event envelope.

Every event napmem ever writes -- regardless of which harness adapter
produced it -- is one of these. This is the seam ADR 0001 calls out: a thin
per-harness adapter maps native events onto this one schema, so other harnesses (OpenClaw,
CFPairAgent, DSH, ...) plug into the same recorder/store/CLI
without rewriting them.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator
from ulid import ULID

from napmem.events.hashing import compute_integrity_hash
from napmem.osutil import validate_safe_id, validate_sha256

SCHEMA_VERSION = 1


class EventType(str, Enum):
    """Phase 1 event-type subset (see AGENTS.md's "Capture Schema").

    Dataset-inclusion/memory-record event types belong to later phases and
    are intentionally not present here.

    The ``decision.*`` and ``memory.*`` types were added for the
    memory -> decision -> action -> outcome -> evidence loop (a runtime asks
    a decision model what to do, optionally recalls long-term memory, and
    records both). They are *additive*: ``schema_version`` stays 1 because no
    existing event changes meaning. Payload shapes are specified in
    ``docs/event-schema.md``.
    """

    SESSION_STARTED = "session.started"
    SESSION_ENDED = "session.ended"
    MESSAGE_USER = "message.user"
    MESSAGE_ASSISTANT = "message.assistant"
    SYSTEM_PROMPT_REFERENCE = "system_prompt.reference"
    MODEL_REQUEST_METADATA = "model.request_metadata"
    MODE_SWITCH = "mode.switch"
    TOOL_ADVERTISED = "tool.advertised"
    TOOL_INVOKED = "tool.invoked"
    TOOL_COMPLETED = "tool.completed"
    TOOL_DENIED = "tool.denied"
    TOOL_FAILED = "tool.failed"
    PATCH_PROPOSED = "patch.proposed"
    PATCH_ACCEPTED = "patch.accepted"
    PATCH_EDITED = "patch.edited"
    PATCH_REJECTED = "patch.rejected"
    PATCH_REVERTED = "patch.reverted"
    COMMAND_OUTCOME = "command.outcome"
    USER_CORRECTION = "user.correction"
    USER_RATING = "user.rating"
    DECISION_MADE = "decision.made"
    DECISION_LABELED = "decision.labeled"
    MEMORY_RECALLED = "memory.recalled"
    MEMORY_RETAINED = "memory.retained"
    # Data-governance annotations (additive; see docs/dataset-contract.md). Raw
    # events are immutable, so deleting, invalidating, re-classifying or
    # pinning-to-evaluation something is itself a new event that references it.
    DATA_INVALIDATED = "data.invalidated"
    DATA_ELIGIBILITY_SET = "data.eligibility_set"
    DATA_REVOKED = "data.revoked"
    EVAL_PINNED = "eval.pinned"


class DataClassification(str, Enum):
    """Coarse Phase-1 classification. Full policy enforcement is Phase 3's job."""

    UNCLASSIFIED = "unclassified"
    SENSITIVE = "sensitive"
    EXCLUDED = "excluded"


class TrainingEligibility(str, Enum):
    """Whether this event may ever be used for training.

    ``UNKNOWN`` is the default and is deliberately *not* eligible -- the
    Phase 3 dataset compiler must treat unknown the same as excluded, per
    AGENTS.md ("Never train on events marked excluded, unknown-license,
    sensitive, or ineligible.").
    """

    UNKNOWN = "unknown"
    ELIGIBLE = "eligible"
    INELIGIBLE = "ineligible"


class ArtifactRef(BaseModel):
    """A reference to a large payload stored in the content-addressed artifact store."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sha256: str
    size: int
    content_type: str

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, v: str) -> str:
        return validate_sha256(v)


class EventEnvelope(BaseModel):
    """The canonical capture event. Frozen: events are never mutated in place.

    Corrections/annotations are new envelopes referencing this one's
    ``event_id`` via their own ``references`` list (see
    :mod:`napmem.annotations`) -- never an in-place rewrite of an existing
    envelope, per AGENTS.md.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str
    schema_version: int = SCHEMA_VERSION
    event_type: EventType
    device_id: str
    session_id: str
    seq: int
    observed_at: datetime
    source_harness: str
    source_harness_version: Optional[str] = None
    parent_event_id: Optional[str] = None
    references: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)
    artifact_ref: Optional[ArtifactRef] = None
    classification: DataClassification = DataClassification.UNCLASSIFIED
    training_eligible: TrainingEligibility = TrainingEligibility.UNKNOWN
    integrity_hash: str

    @field_validator("device_id")
    @classmethod
    def _validate_device_id(cls, v: str) -> str:
        return validate_safe_id(v, "device_id")

    @field_validator("session_id")
    @classmethod
    def _validate_session_id(cls, v: str) -> str:
        return validate_safe_id(v, "session_id")

    @field_validator("observed_at")
    @classmethod
    def _validate_observed_at(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v

    @classmethod
    def create(
        cls,
        *,
        event_type: EventType,
        device_id: str,
        session_id: str,
        seq: int,
        source_harness: str,
        source_harness_version: Optional[str] = None,
        parent_event_id: Optional[str] = None,
        references: Optional[list[str]] = None,
        payload: Optional[dict[str, Any]] = None,
        artifact_ref: Optional[ArtifactRef] = None,
        classification: DataClassification = DataClassification.UNCLASSIFIED,
        training_eligible: TrainingEligibility = TrainingEligibility.UNKNOWN,
        observed_at: Optional[datetime] = None,
        event_id: Optional[str] = None,
    ) -> "EventEnvelope":
        """Build a fully-populated, correctly-hashed envelope.

        The only supported construction path outside of tests: computes
        ``event_id`` (ULID) and ``observed_at`` (tz-aware, UTC "now") when
        not supplied, then computes ``integrity_hash`` over every other
        field per the recipe in ``docs/event-schema.md``.
        """
        provisional = cls(
            event_id=event_id or str(ULID()),
            schema_version=SCHEMA_VERSION,
            event_type=event_type,
            device_id=device_id,
            session_id=session_id,
            seq=seq,
            observed_at=observed_at or datetime.now(timezone.utc),
            source_harness=source_harness,
            source_harness_version=source_harness_version,
            parent_event_id=parent_event_id,
            references=list(references or []),
            payload=dict(payload or {}),
            artifact_ref=artifact_ref,
            classification=classification,
            training_eligible=training_eligible,
            integrity_hash="0" * 64,  # placeholder, replaced below
        )
        fields = provisional.model_dump(mode="json")
        fields.pop("integrity_hash")
        digest = compute_integrity_hash(fields)
        return provisional.model_copy(update={"integrity_hash": digest})

    def verify_integrity(self) -> bool:
        """Recompute the hash from this envelope's current fields and compare."""
        fields = self.model_dump(mode="json")
        fields.pop("integrity_hash")
        return compute_integrity_hash(fields) == self.integrity_hash
