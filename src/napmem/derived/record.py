"""The canonical derived-data record: episodes, nodes, and relationships.

Per ``NapMemCaptureRedesign.md``, raw captured events (``napmem.events.envelope
.EventEnvelope``) stay exactly as they are -- untouched by this module. This
is the *derived* layer built on top of them: structured interpretation that
is explicitly separate from, and fully regenerable from, raw events plus the
artifact store. See ``docs/episode-architecture.md`` for the full design
rationale.

Three kinds share one record shape (:class:`DerivedKind`) so that new
vocabulary (a new ``node_type`` or ``relationship_type`` string) never
requires a schema migration -- only the three *kinds* themselves are a closed
enum, per the redesign doc's "avoid migrations for future relationship
types":

- ``episode``: identity + membership (which raw ``event_id``s this episode
  was assembled from).
- ``node``: one structured element -- objective, constraint, observation,
  alternative, decision, action reference, or outcome. ``content["node_type"]``
  carries the open-vocabulary kind.
- ``relationship``: a typed edge between any two IDs (raw event or derived
  node/episode). ``content["relationship_type"]`` is open vocabulary
  (``supports``, ``contradicts``, ``corrects``, ``preferred_over``, ...).
  Preferences and corrections are just relationships -- there is no separate
  preference/correction record shape.

Every record carries its own derivation provenance (``source_event_ids``,
``source_derived_ids``, ``derivation_method``, ``derivation_version``,
``derivation_tool``) and is frozen/hashed exactly like ``EventEnvelope``:
corrections to derived data are new records with ``supersedes`` set, never
in-place mutation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field
from ulid import ULID

from napmem.events.envelope import ArtifactRef, DataClassification, TrainingEligibility
from napmem.events.hashing import compute_integrity_hash

SCHEMA_VERSION = 1

DerivationMethod = Literal["manual", "heuristic", "model"]


class DerivedKind(str, Enum):
    """The three derived-record kinds. Deliberately closed (unlike
    ``node_type``/``relationship_type``, which are open strings inside
    ``content``) -- these three cover every shape the redesign doc asks for,
    per its own preference for the smallest architecture that preserves
    future optionality."""

    EPISODE = "episode"
    NODE = "node"
    RELATIONSHIP = "relationship"


class DerivedRecord(BaseModel):
    """The canonical derived-data record. Frozen: never mutated in place.

    A correction to a derived record (e.g. a smarter episode assembler
    re-running over the same session) is a new record whose ``supersedes``
    field names the ``derived_id`` it replaces -- the superseded record's
    bytes are never touched, matching ``EventEnvelope``'s "corrections are
    new events, never in-place mutation" discipline.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    derived_id: str
    schema_version: int = SCHEMA_VERSION
    derived_type: DerivedKind
    episode_id: Optional[str] = None
    device_id: str
    seq: int
    produced_at: datetime
    source_harness: str
    source_event_ids: list[str] = Field(default_factory=list)
    source_derived_ids: list[str] = Field(default_factory=list)
    derivation_method: DerivationMethod
    derivation_version: str
    derivation_tool: Optional[str] = None
    content: dict[str, Any] = Field(default_factory=dict)
    artifact_ref: Optional[ArtifactRef] = None
    classification: DataClassification = DataClassification.UNCLASSIFIED
    training_eligible: TrainingEligibility = TrainingEligibility.UNKNOWN
    supersedes: Optional[str] = None
    integrity_hash: str

    @classmethod
    def create(
        cls,
        *,
        derived_type: DerivedKind,
        device_id: str,
        seq: int,
        source_harness: str,
        derivation_method: DerivationMethod,
        derivation_version: str,
        episode_id: Optional[str] = None,
        source_event_ids: Optional[list[str]] = None,
        source_derived_ids: Optional[list[str]] = None,
        derivation_tool: Optional[str] = None,
        content: Optional[dict[str, Any]] = None,
        artifact_ref: Optional[ArtifactRef] = None,
        classification: DataClassification = DataClassification.UNCLASSIFIED,
        training_eligible: TrainingEligibility = TrainingEligibility.UNKNOWN,
        supersedes: Optional[str] = None,
        produced_at: Optional[datetime] = None,
        derived_id: Optional[str] = None,
    ) -> "DerivedRecord":
        """Build a fully-populated, correctly-hashed record.

        Mirrors ``EventEnvelope.create``: computes ``derived_id`` (ULID) and
        ``produced_at`` when not supplied, then computes ``integrity_hash``
        over every other field per the same recipe documented in
        ``docs/event-schema.md``.
        """
        provisional = cls(
            derived_id=derived_id or str(ULID()),
            schema_version=SCHEMA_VERSION,
            derived_type=derived_type,
            episode_id=episode_id,
            device_id=device_id,
            seq=seq,
            produced_at=produced_at or datetime.now(timezone.utc),
            source_harness=source_harness,
            source_event_ids=list(source_event_ids or []),
            source_derived_ids=list(source_derived_ids or []),
            derivation_method=derivation_method,
            derivation_version=derivation_version,
            derivation_tool=derivation_tool,
            content=dict(content or {}),
            artifact_ref=artifact_ref,
            classification=classification,
            training_eligible=training_eligible,
            supersedes=supersedes,
            integrity_hash="0" * 64,  # placeholder, replaced below
        )
        fields = provisional.model_dump(mode="json")
        fields.pop("integrity_hash")
        digest = compute_integrity_hash(fields)
        return provisional.model_copy(update={"integrity_hash": digest})

    def verify_integrity(self) -> bool:
        """Recompute the hash from this record's current fields and compare."""
        fields = self.model_dump(mode="json")
        fields.pop("integrity_hash")
        return compute_integrity_hash(fields) == self.integrity_hash
