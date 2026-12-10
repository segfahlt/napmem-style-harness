"""Explicit writers for the derived-data layer: episodes, nodes, relationships.

Unlike ``napmem.recorder.EventRecorder`` (which must never break a live,
synchronous harness callback and so is deliberately fail-open), every
function here is a direct, explicit, interactive action -- a CLI command
assembling an episode, or a human (or later, a model-based enrichment step)
recording a node or relationship. That puts it in the same category as
``napmem.annotations.annotate``: it does **not** swallow exceptions. A
caller who explicitly asked for a derivation to be durable should see a
failure, not have it silently dropped.

Classification/training-eligibility inheritance: unless the caller passes
an explicit override, a derived record inherits the *most restrictive*
classification/eligibility among the raw events it cites
(``source_event_ids``) -- see ``docs/episode-architecture.md``. This
prevents derivation from ever laundering sensitive raw content into a
"clean"-looking derived record.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Literal, Optional

from ulid import ULID

from napmem.config import derived_root, derived_seq_root, napmem_home
from napmem.derived.record import DerivationMethod, DerivedKind, DerivedRecord
from napmem.device import get_or_create_device_identity
from napmem.events.envelope import DataClassification, TrainingEligibility
from napmem.events.scrubber import scrub_payload
from napmem.locking import device_lock
from napmem.query import events_by_id
from napmem.sequence import sequence_for_device
from napmem.store.segment_store import SegmentStore

SOURCE_HARNESS = "napmem-cli"

EndpointKind = Literal["event", "derived"]

_CLASSIFICATION_RANK: dict[DataClassification, int] = {
    DataClassification.UNCLASSIFIED: 0,
    DataClassification.SENSITIVE: 1,
    DataClassification.EXCLUDED: 2,
}
_ELIGIBILITY_RANK: dict[TrainingEligibility, int] = {
    TrainingEligibility.ELIGIBLE: 0,
    TrainingEligibility.UNKNOWN: 1,
    TrainingEligibility.INELIGIBLE: 2,
}


def _inherit_from_events(
    home: Path, event_ids: Iterable[str]
) -> tuple[DataClassification, TrainingEligibility]:
    """Most-restrictive classification/eligibility among the cited raw events.

    Defaults to the same defaults as a fresh raw event (unclassified/unknown)
    when there are no source events to inherit from.
    """
    ids = set(event_ids)
    if not ids:
        return DataClassification.UNCLASSIFIED, TrainingEligibility.UNKNOWN

    found = events_by_id(home, ids)
    classification = DataClassification.UNCLASSIFIED
    training_eligible = TrainingEligibility.UNKNOWN
    for env in found.values():
        if _CLASSIFICATION_RANK[env.classification] > _CLASSIFICATION_RANK[classification]:
            classification = env.classification
        if _ELIGIBILITY_RANK[env.training_eligible] > _ELIGIBILITY_RANK[training_eligible]:
            training_eligible = env.training_eligible
    return classification, training_eligible


def _inherit_from_sources(
    home: Path,
    event_ids: Iterable[str] = (),
    derived_ids: Iterable[str] = (),
) -> tuple[DataClassification, TrainingEligibility]:
    """Most-restrictive classification/eligibility across cited raw events and derived records."""
    classification, training_eligible = _inherit_from_events(home, event_ids)
    d_ids = set(derived_ids)
    if d_ids:
        from napmem.derived.query import iter_all_derived

        remaining = set(d_ids)
        for rec in iter_all_derived(home):
            if rec.derived_id in remaining:
                if _CLASSIFICATION_RANK[rec.classification] > _CLASSIFICATION_RANK[classification]:
                    classification = rec.classification
                if _ELIGIBILITY_RANK[rec.training_eligible] > _ELIGIBILITY_RANK[training_eligible]:
                    training_eligible = rec.training_eligible
                remaining.discard(rec.derived_id)
                if not remaining:
                    break
    return classification, training_eligible


def _write(
    home: Path,
    *,
    derived_type: DerivedKind,
    episode_id: Optional[str],
    source_event_ids: list[str],
    source_derived_ids: list[str],
    derivation_method: DerivationMethod,
    derivation_version: str,
    derivation_tool: Optional[str],
    content: dict,
    classification: DataClassification,
    training_eligible: TrainingEligibility,
    supersedes: Optional[str],
    device_id: Optional[str] = None,
) -> DerivedRecord:
    # Mirrors napmem.recorder.EventRecorder's device_id override: real usage
    # always uses this installation's own identity, but multi-machine
    # merge/rebuild scenarios (and tests simulating them) need to attribute
    # a derived record to a specific device explicitly.
    identity = get_or_create_device_identity(home)
    device_id = device_id or identity.device_id
    derived_id = str(ULID())

    scrubbed_content = scrub_payload(content, derived_id, home=home)

    root = derived_root(home)
    device_dir = root / device_id
    sequence = sequence_for_device(derived_seq_root(home), device_id)

    with device_lock(device_dir):
        store = SegmentStore(root, device_id)
        try:
            seq = sequence.next()
            record = DerivedRecord.create(
                derived_id=derived_id,
                derived_type=derived_type,
                device_id=device_id,
                episode_id=episode_id,
                seq=seq,
                source_harness=SOURCE_HARNESS,
                source_event_ids=source_event_ids,
                source_derived_ids=source_derived_ids,
                derivation_method=derivation_method,
                derivation_version=derivation_version,
                derivation_tool=derivation_tool,
                content=scrubbed_content,
                classification=classification,
                training_eligible=training_eligible,
                supersedes=supersedes,
            )
            store.append(record)
        finally:
            store.close()  # release the liveness lock now, not whenever the GC runs

    return record


def record_episode(
    home: Optional[Path],
    session_ids: list[str],
    member_event_ids: list[str],
    derivation_method: DerivationMethod = "heuristic",
    derivation_version: str = "manual",
    derivation_tool: Optional[str] = None,
    note: Optional[str] = None,
    supersedes: Optional[str] = None,
    device_id: Optional[str] = None,
    provenance: Optional[dict] = None,
) -> DerivedRecord:
    """Record a new episode: identity + which raw events it was assembled from.

    ``episode_id`` for the episode record itself is ``None`` -- the record's
    own ``derived_id`` *is* its episode id (node/relationship records that
    belong to this episode reference it via their ``episode_id`` field).
    """
    home = home or napmem_home()
    classification, training_eligible = _inherit_from_events(home, member_event_ids)
    content: dict = {"session_ids": list(session_ids)}
    if note is not None:
        content["note"] = note
    if provenance:
        for pkey in ("models", "providers"):
            if provenance.get(pkey):
                content[pkey] = list(provenance[pkey])
    return _write(
        home,
        derived_type=DerivedKind.EPISODE,
        episode_id=None,
        source_event_ids=list(member_event_ids),
        source_derived_ids=[],
        derivation_method=derivation_method,
        derivation_version=derivation_version,
        derivation_tool=derivation_tool,
        content=content,
        classification=classification,
        training_eligible=training_eligible,
        supersedes=supersedes,
        device_id=device_id,
    )


def record_node(
    home: Optional[Path],
    episode_id: str,
    node_type: str,
    content: dict,
    source_event_ids: Iterable[str] = (),
    source_derived_ids: Iterable[str] = (),
    derivation_method: DerivationMethod = "manual",
    derivation_version: str = "manual",
    derivation_tool: Optional[str] = None,
    classification: Optional[DataClassification] = None,
    training_eligible: Optional[TrainingEligibility] = None,
    device_id: Optional[str] = None,
    supersedes: Optional[str] = None,
) -> DerivedRecord:
    """Record one structured element: an objective, constraint, observation,
    alternative, decision, action reference, or outcome (any open-vocabulary
    ``node_type`` -- see ``docs/episode-architecture.md``)."""
    home = home or napmem_home()
    source_event_ids = list(source_event_ids)
    source_derived_ids = list(source_derived_ids)

    if classification is None or training_eligible is None:
        inherit_derived = list(source_derived_ids)
        if supersedes:
            inherit_derived.append(supersedes)
        inh_classification, inh_training = _inherit_from_sources(
            home, source_event_ids, inherit_derived
        )
        classification = classification if classification is not None else inh_classification
        training_eligible = training_eligible if training_eligible is not None else inh_training

    full_content = {"node_type": node_type, **content}
    return _write(
        home,
        derived_type=DerivedKind.NODE,
        episode_id=episode_id,
        source_event_ids=source_event_ids,
        source_derived_ids=source_derived_ids,
        derivation_method=derivation_method,
        derivation_version=derivation_version,
        derivation_tool=derivation_tool,
        content=full_content,
        classification=classification,
        training_eligible=training_eligible,
        supersedes=supersedes,
        device_id=device_id,
    )


def record_relationship(
    home: Optional[Path],
    from_id: str,
    from_kind: EndpointKind,
    to_id: str,
    to_kind: EndpointKind,
    relationship_type: str,
    episode_id: Optional[str] = None,
    reason: Optional[str] = None,
    derivation_method: DerivationMethod = "manual",
    derivation_version: str = "manual",
    derivation_tool: Optional[str] = None,
    device_id: Optional[str] = None,
) -> DerivedRecord:
    """Record a typed edge between any two IDs (raw event or derived
    node/episode) -- e.g. ``constrained_by``, ``corrects``, ``preferred_over``.

    Open vocabulary by design: ``relationship_type`` is a plain string, not
    an enum, so new relationship types never require a schema migration.
    Preferences (``preferred_over``) and corrections (``corrects``) are just
    relationships -- there is no separate record shape for either.
    """
    home = home or napmem_home()
    source_event_ids = [i for i, k in ((from_id, from_kind), (to_id, to_kind)) if k == "event"]
    source_derived_ids = [i for i, k in ((from_id, from_kind), (to_id, to_kind)) if k != "event"]
    inherit_derived = list(source_derived_ids)
    if episode_id:
        inherit_derived.append(episode_id)
    classification, training_eligible = _inherit_from_sources(
        home, source_event_ids, inherit_derived
    )

    content: dict = {
        "relationship_type": relationship_type,
        "from_id": from_id,
        "from_kind": from_kind,
        "to_id": to_id,
        "to_kind": to_kind,
    }
    if reason is not None:
        content["reason"] = reason

    return _write(
        home,
        derived_type=DerivedKind.RELATIONSHIP,
        episode_id=episode_id,
        source_event_ids=source_event_ids,
        source_derived_ids=source_derived_ids,
        derivation_method=derivation_method,
        derivation_version=derivation_version,
        derivation_tool=derivation_tool,
        content=content,
        classification=classification,
        training_eligible=training_eligible,
        supersedes=None,
        device_id=device_id,
    )
