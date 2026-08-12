"""End-to-end coverage of NapMemCaptureRedesign.md's Phase 5 validation list.

Each test below maps directly to one bullet in the redesign doc's "Phase 5 -
Validate" section.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from napmem.derived.assembler import assemble_episode_from_session
from napmem.derived.query import derived_by_id, members_of_episode
from napmem.derived.record import DerivedKind
from napmem.derived.recorder import record_episode, record_node, record_relationship
from napmem.events.envelope import DataClassification, EventType
from napmem.query import iter_segment_files
from napmem.recorder import EventRecorder


def _snapshot_raw_bytes(home: Path) -> dict[str, bytes]:
    return {str(p): p.read_bytes() for p in iter_segment_files(home)}


# ---------------------------------------------------------------------------
# "a simple successful episode"
# ---------------------------------------------------------------------------


def test_simple_successful_episode(napmem_home: Path):
    recorder = EventRecorder(source_harness="openhands", session_id="sess-ok", home=napmem_home)
    recorder.record(EventType.MESSAGE_USER, payload={"text": "add a health endpoint"})
    recorder.record(EventType.PATCH_PROPOSED, payload={"path": "app.py"})
    outcome = recorder.record(EventType.COMMAND_OUTCOME, payload={"category": "test", "is_error": False})
    assert outcome is not None

    episode = assemble_episode_from_session(napmem_home, "sess-ok")
    outcome_node = record_node(
        napmem_home,
        episode_id=episode.derived_id,
        node_type="outcome",
        content={"text": "tests passed"},
        source_event_ids=[outcome.event_id],
    )

    assert episode.derived_type == DerivedKind.EPISODE
    assert outcome.event_id in episode.source_event_ids
    assert outcome_node.episode_id == episode.derived_id


# ---------------------------------------------------------------------------
# "an episode containing a failed action followed by a correction"
# ---------------------------------------------------------------------------


def test_failed_action_followed_by_correction(napmem_home: Path):
    recorder = EventRecorder(source_harness="openhands", session_id="sess-fail", home=napmem_home)
    recorder.record(EventType.MESSAGE_USER, payload={"text": "convert media idempotently"})
    proposal_a = recorder.record(
        EventType.PATCH_PROPOSED, payload={"path": "convert.py", "approach": "marker file"}
    )
    failure = recorder.record(
        EventType.TOOL_FAILED, payload={"error": "marker files are prohibited"}
    )
    correction = recorder.record(
        EventType.USER_CORRECTION,
        payload={"note": "marker files are explicitly prohibited"},
        references=[proposal_a.event_id],
    )
    assert proposal_a is not None and failure is not None and correction is not None

    episode = assemble_episode_from_session(napmem_home, "sess-fail")
    proposal_a_node = record_node(
        napmem_home,
        episode_id=episode.derived_id,
        node_type="decision",
        content={"text": "write a .done marker after conversion"},
        source_event_ids=[proposal_a.event_id],
    )
    correction_rel = record_relationship(
        napmem_home,
        from_id=correction.event_id,
        from_kind="event",
        to_id=proposal_a_node.derived_id,
        to_kind="derived",
        relationship_type="corrects",
        episode_id=episode.derived_id,
        reason="marker files are explicitly prohibited",
    )

    assert correction_rel.content["relationship_type"] == "corrects"
    assert correction_rel.content["to_id"] == proposal_a_node.derived_id
    members = members_of_episode(napmem_home, episode.derived_id)
    assert correction_rel.derived_id in {m.derived_id for m in members}


# ---------------------------------------------------------------------------
# "an episode containing a user rejection and replacement solution"
# ---------------------------------------------------------------------------


def test_user_rejection_and_replacement_solution(napmem_home: Path):
    recorder = EventRecorder(source_harness="openhands", session_id="sess-reject", home=napmem_home)
    proposal_a = recorder.record(EventType.PATCH_PROPOSED, payload={"path": "convert.py"})
    reject = recorder.record(EventType.PATCH_REJECTED, payload={"reason": "marker files prohibited"})
    proposal_b = recorder.record(EventType.PATCH_PROPOSED, payload={"path": "convert.py", "v": 2})
    accept = recorder.record(EventType.PATCH_ACCEPTED, payload={})
    assert all(e is not None for e in (proposal_a, reject, proposal_b, accept))

    episode = assemble_episode_from_session(napmem_home, "sess-reject")
    node_a = record_node(
        napmem_home, episode_id=episode.derived_id, node_type="alternative",
        content={"text": "write a marker file"}, source_event_ids=[proposal_a.event_id],
    )
    node_b = record_node(
        napmem_home, episode_id=episode.derived_id, node_type="decision",
        content={"text": "inspect target output instead"}, source_event_ids=[proposal_b.event_id],
    )
    preferred = record_relationship(
        napmem_home,
        from_id=node_b.derived_id, from_kind="derived",
        to_id=node_a.derived_id, to_kind="derived",
        relationship_type="preferred_over",
        episode_id=episode.derived_id,
        reason="marker files explicitly prohibited",
    )

    assert preferred.content["relationship_type"] == "preferred_over"
    assert preferred.content["from_id"] == node_b.derived_id
    assert preferred.content["to_id"] == node_a.derived_id


# ---------------------------------------------------------------------------
# "records from two machines can coexist without ID collision"
# ---------------------------------------------------------------------------


def test_two_devices_coexist_without_id_collision(napmem_home: Path):
    rec_a = EventRecorder(
        source_harness="openhands", session_id="sess-dev-a", home=napmem_home, device_id="device-A"
    )
    rec_b = EventRecorder(
        source_harness="openhands", session_id="sess-dev-b", home=napmem_home, device_id="device-B"
    )
    ev_a = rec_a.record(EventType.MESSAGE_USER, payload={"text": "from A"})
    ev_b = rec_b.record(EventType.MESSAGE_USER, payload={"text": "from B"})
    assert ev_a is not None and ev_b is not None
    assert ev_a.device_id == "device-A"
    assert ev_b.device_id == "device-B"
    assert ev_a.event_id != ev_b.event_id

    episode_a = record_episode(
        napmem_home, session_ids=["sess-dev-a"], member_event_ids=[ev_a.event_id], device_id="device-A"
    )
    episode_b = record_episode(
        napmem_home, session_ids=["sess-dev-b"], member_event_ids=[ev_b.event_id], device_id="device-B"
    )

    assert episode_a.device_id == "device-A"
    assert episode_b.device_id == "device-B"
    assert episode_a.derived_id != episode_b.derived_id
    # Each device gets its own independent, non-colliding sequence stream.
    assert episode_a.seq == 1
    assert episode_b.seq == 1


# ---------------------------------------------------------------------------
# "schema version is persisted"
# ---------------------------------------------------------------------------


def test_schema_version_is_persisted(napmem_home: Path):
    recorder = EventRecorder(source_harness="openhands", session_id="sess-ver", home=napmem_home)
    ev = recorder.record(EventType.MESSAGE_USER, payload={"text": "hi"})
    assert ev is not None

    episode = assemble_episode_from_session(napmem_home, "sess-ver")
    assert episode.schema_version == 1

    reloaded = derived_by_id(napmem_home, episode.derived_id)
    assert reloaded is not None
    assert reloaded.schema_version == 1


# ---------------------------------------------------------------------------
# "derived data points back to its source data"
# ---------------------------------------------------------------------------


def test_derived_data_points_back_to_source(napmem_home: Path):
    recorder = EventRecorder(source_harness="openhands", session_id="sess-prov", home=napmem_home)
    ev = recorder.record(EventType.MESSAGE_USER, payload={"text": "must run locally"})
    assert ev is not None

    episode = assemble_episode_from_session(napmem_home, "sess-prov")
    node = record_node(
        napmem_home,
        episode_id=episode.derived_id,
        node_type="constraint",
        content={"text": "must run locally"},
        source_event_ids=[ev.event_id],
    )

    assert ev.event_id in episode.source_event_ids
    assert ev.event_id in node.source_event_ids
    assert node.episode_id == episode.derived_id
    assert node.derivation_method == "manual"
    assert node.derivation_version == "manual"


# ---------------------------------------------------------------------------
# "raw records remain unchanged when derived interpretation changes"
# ---------------------------------------------------------------------------


def test_raw_records_unchanged_when_derived_interpretation_changes(napmem_home: Path):
    recorder = EventRecorder(source_harness="openhands", session_id="sess-stable", home=napmem_home)
    recorder.record(EventType.MESSAGE_USER, payload={"text": "hello"})

    before = _snapshot_raw_bytes(napmem_home)
    before_hash = {k: hashlib.sha256(v).hexdigest() for k, v in before.items()}

    first = assemble_episode_from_session(napmem_home, "sess-stable")
    # Regenerate the derived interpretation (e.g. a smarter future assembler
    # re-running over the same raw events) -- a *new* record, never a rewrite.
    second = assemble_episode_from_session(napmem_home, "sess-stable", supersedes=first.derived_id)

    after = _snapshot_raw_bytes(napmem_home)
    after_hash = {k: hashlib.sha256(v).hexdigest() for k, v in after.items()}

    assert before_hash == after_hash, "raw segment bytes changed after regenerating derived data"
    assert first.verify_integrity()
    assert second.supersedes == first.derived_id
    assert second.derived_id != first.derived_id


# ---------------------------------------------------------------------------
# "sensitive-field handling works as designed"
# ---------------------------------------------------------------------------


def test_sensitive_classification_inherited_not_laundered(napmem_home: Path):
    recorder = EventRecorder(source_harness="openhands", session_id="sess-sensitive", home=napmem_home)
    sensitive_ev = recorder.record(
        EventType.MESSAGE_USER,
        payload={"text": "here is a secret"},
        classification=DataClassification.SENSITIVE,
    )
    assert sensitive_ev is not None

    episode = assemble_episode_from_session(napmem_home, "sess-sensitive")
    node = record_node(
        napmem_home,
        episode_id=episode.derived_id,
        node_type="observation",
        content={"text": "user shared credentials inline"},
        source_event_ids=[sensitive_ev.event_id],
    )

    # The episode and the node both inherit the source event's classification
    # rather than defaulting to "clean" unclassified.
    assert episode.classification == DataClassification.SENSITIVE
    assert node.classification == DataClassification.SENSITIVE

    # An explicit override is still respected (e.g. a human reviewing and
    # downgrading a false positive).
    downgraded = record_node(
        napmem_home,
        episode_id=episode.derived_id,
        node_type="observation",
        content={"text": "reviewed: not actually sensitive"},
        source_event_ids=[sensitive_ev.event_id],
        classification=DataClassification.UNCLASSIFIED,
    )
    assert downgraded.classification == DataClassification.UNCLASSIFIED
