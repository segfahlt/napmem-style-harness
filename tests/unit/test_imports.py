from __future__ import annotations

import base64
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from napmem.annotations import annotate
from napmem.artifacts.store import ArtifactStore
from napmem.config import artifacts_root, events_root
from napmem.events.envelope import ArtifactRef, EventEnvelope, EventType
from napmem.imports import ImportRejected, import_lines
from napmem.query import iter_all_events
from napmem.recorder import EventRecorder

REMOTE_DEVICE = "remote-device-0001"
REMOTE_SESSION = "01JAZ3M5Q8R2T4V6X8Z0B2D4F6"


def _env(seq: int, event_type: EventType = EventType.MESSAGE_USER, **kw) -> EventEnvelope:
    defaults = dict(
        event_id=f"01JB0000000000000000{seq:06d}",
        event_type=event_type,
        device_id=REMOTE_DEVICE,
        session_id=REMOTE_SESSION,
        seq=seq,
        observed_at=datetime(2026, 10, 12, 20, 0, seq % 60, 123000, tzinfo=timezone.utc),
        source_harness="cfpairagent",
        payload={"text": f"msg {seq}"},
    )
    defaults.update(kw)
    return EventEnvelope.create(**defaults)


def _line(env: EventEnvelope, **extra) -> str:
    record = env.model_dump(mode="json")
    record.update(extra)
    return json.dumps(record, sort_keys=True)


def _stored(home: Path) -> list[EventEnvelope]:
    return list(iter_all_events(home))


def _segment_files(home: Path) -> list[Path]:
    return sorted(p for p in events_root(home).rglob("*") if p.is_file())


# ── happy path ───────────────────────────────────────────────────────────────


def test_imports_foreign_events_as_finalized_segments(napmem_home: Path):
    envs = [_env(i) for i in (1, 2, 3)]
    result = import_lines(napmem_home, [_line(e) for e in envs])

    assert result.events_imported == 3
    assert result.events_duplicate == 0
    assert result.devices == (REMOTE_DEVICE,)
    assert {e.event_id for e in _stored(napmem_home)} == {e.event_id for e in envs}

    files = _segment_files(napmem_home)
    assert files and all(p.name.endswith(".jsonl.zst") for p in files)
    assert not list(events_root(napmem_home).rglob("*.part"))
    assert not list(events_root(napmem_home).rglob(".active"))
    # stored under the SOURCE device's directory, not ours
    assert all(REMOTE_DEVICE in p.parts for p in files)


def test_stored_events_verify_and_equal_the_input(napmem_home: Path):
    env = _env(1, payload={"text": "café 😀", "n": 3})
    import_lines(napmem_home, [_line(env)])
    (stored,) = _stored(napmem_home)
    assert stored == env
    assert stored.verify_integrity()


def test_reimport_is_idempotent(napmem_home: Path):
    lines = [_line(_env(i)) for i in (1, 2)]
    first = import_lines(napmem_home, lines)
    segments_after_first = _segment_files(napmem_home)
    second = import_lines(napmem_home, lines)

    assert (first.events_imported, second.events_imported) == (2, 0)
    assert second.events_duplicate == 2
    assert _segment_files(napmem_home) == segments_after_first
    assert len(_stored(napmem_home)) == 2


def test_partial_overlap_imports_only_new_events(napmem_home: Path):
    import_lines(napmem_home, [_line(_env(1)), _line(_env(2))])
    result = import_lines(napmem_home, [_line(_env(2)), _line(_env(3))])
    assert (result.events_imported, result.events_duplicate) == (1, 1)
    assert len(_stored(napmem_home)) == 3


def test_blank_lines_are_ignored(napmem_home: Path):
    result = import_lines(napmem_home, ["", _line(_env(1)), "   ", "\n"])
    assert result.events_imported == 1


def test_new_event_types_import(napmem_home: Path):
    envs = [
        _env(1, EventType.DECISION_MADE, payload={"decision_type": "memory_gate", "confidence_bp": 8725}),
        _env(2, EventType.DECISION_LABELED, references=[_env(1).event_id], payload={"expected_decision": {"needs_memory": False}}),
        _env(3, EventType.MEMORY_RECALLED, payload={"bank_id": "repo--a--b", "result_count": 0}),
        _env(4, EventType.MEMORY_RETAINED, payload={"update_mode": "append"}),
    ]
    assert import_lines(napmem_home, [_line(e) for e in envs]).events_imported == 4


def test_events_from_two_devices_coexist_without_collision(napmem_home: Path):
    recorder = EventRecorder(source_harness="openhands", session_id="local-sess", home=napmem_home)
    local = recorder.record(EventType.MESSAGE_USER, payload={"text": "local"})
    assert local is not None
    # Same seq number on a different device must not collide.
    remote = _env(local.seq)
    import_lines(napmem_home, [_line(remote)])

    stored = {(e.device_id, e.seq) for e in _stored(napmem_home)}
    assert (local.device_id, local.seq) in stored
    assert (REMOTE_DEVICE, local.seq) in stored
    assert len(stored) == 2


# ── fail closed ──────────────────────────────────────────────────────────────


def test_tampered_payload_rejects_whole_batch_and_writes_nothing(napmem_home: Path):
    good = _line(_env(1))
    tampered = json.loads(_line(_env(2)))
    tampered["payload"]["text"] = "changed after hashing"

    with pytest.raises(ImportRejected) as exc:
        import_lines(napmem_home, [good, json.dumps(tampered)])

    assert "integrity hash mismatch" in str(exc.value)
    assert not events_root(napmem_home).exists() or not _segment_files(napmem_home)
    assert not artifacts_root(napmem_home).exists()


def test_tampered_hash_field_rejected(napmem_home: Path):
    record = json.loads(_line(_env(1)))
    record["integrity_hash"] = "0" * 64
    with pytest.raises(ImportRejected):
        import_lines(napmem_home, [json.dumps(record)])


def test_missing_hash_rejected(napmem_home: Path):
    record = json.loads(_line(_env(1)))
    del record["integrity_hash"]
    with pytest.raises(ImportRejected, match="missing integrity_hash"):
        import_lines(napmem_home, [json.dumps(record)])


def test_unknown_event_type_rejected_even_with_valid_hash(napmem_home: Path):
    record = json.loads(_line(_env(1)))
    record["event_type"] = "decision.invented"
    from napmem.events.hashing import compute_integrity_hash

    del record["integrity_hash"]
    record["integrity_hash"] = compute_integrity_hash(record)
    with pytest.raises(ImportRejected, match="invalid envelope"):
        import_lines(napmem_home, [json.dumps(record)])


def test_unsupported_schema_version_rejected(napmem_home: Path):
    record = json.loads(_line(_env(1)))
    record["schema_version"] = 2
    from napmem.events.hashing import compute_integrity_hash

    del record["integrity_hash"]
    record["integrity_hash"] = compute_integrity_hash(record)
    with pytest.raises(ImportRejected, match="unsupported schema_version"):
        import_lines(napmem_home, [json.dumps(record)])


def test_extra_field_rejected_even_with_valid_hash(napmem_home: Path):
    record = json.loads(_line(_env(1)))
    from napmem.events.hashing import compute_integrity_hash

    del record["integrity_hash"]
    record["surprise"] = 1
    record["integrity_hash"] = compute_integrity_hash(record)
    with pytest.raises(ImportRejected, match="invalid envelope"):
        import_lines(napmem_home, [json.dumps(record)])


def test_non_canonical_timestamp_rejected(napmem_home: Path):
    """A producer hashing '.123Z' (JS toISOString) instead of '.123000Z' must be refused."""
    from napmem.events.hashing import compute_integrity_hash

    record = json.loads(_line(_env(1)))
    record["observed_at"] = "2026-10-12T20:00:01.123Z"
    del record["integrity_hash"]
    record["integrity_hash"] = compute_integrity_hash(record)  # consistent with raw JSON...
    with pytest.raises(ImportRejected, match="not in canonical form"):  # ...but not canonical
        import_lines(napmem_home, [json.dumps(record)])


def test_invalid_json_rejected(napmem_home: Path):
    with pytest.raises(ImportRejected, match="invalid JSON"):
        import_lines(napmem_home, ["{not json"])


def test_same_event_id_different_content_in_bundle_rejected(napmem_home: Path):
    a = _env(1)
    b = _env(1, payload={"text": "different"})
    assert a.event_id == b.event_id
    with pytest.raises(ImportRejected, match="twice with different content"):
        import_lines(napmem_home, [_line(a), _line(b)])


def test_same_event_id_different_content_vs_local_store_rejected(napmem_home: Path):
    import_lines(napmem_home, [_line(_env(1))])
    with pytest.raises(ImportRejected, match="already exists locally with different content"):
        import_lines(napmem_home, [_line(_env(1, payload={"text": "different"}))])


def test_events_claiming_our_own_device_are_refused_unless_allowed(napmem_home: Path):
    recorder = EventRecorder(source_harness="openhands", session_id="s", home=napmem_home)
    mine = recorder.device_id
    forged = _env(99, device_id=mine)

    with pytest.raises(ImportRejected, match="own device_id"):
        import_lines(napmem_home, [_line(forged)])
    assert import_lines(napmem_home, [_line(forged)], allow_own_device=True).events_imported == 1


def test_import_does_not_create_device_identity(napmem_home: Path):
    import_lines(napmem_home, [_line(_env(1))])
    assert not (napmem_home / "device.json").exists()


# ── artifacts ────────────────────────────────────────────────────────────────


def _artifact_env(seq: int, data: bytes, content_type: str = "text/plain") -> EventEnvelope:
    ref = ArtifactRef(sha256=hashlib.sha256(data).hexdigest(), size=len(data), content_type=content_type)
    return _env(seq, EventType.TOOL_COMPLETED, artifact_ref=ref)


def test_inline_text_artifact_is_stored(napmem_home: Path):
    data = "tool output ✓".encode()
    env = _artifact_env(1, data)
    result = import_lines(napmem_home, [_line(env, artifact_content=data.decode())])
    assert result.artifacts_written == 1
    assert ArtifactStore(artifacts_root(napmem_home)).get(env.artifact_ref.sha256) == data


def test_inline_base64_artifact_is_stored(napmem_home: Path):
    data = b"\x00\x01\xffbinary"
    env = _artifact_env(1, data, "application/octet-stream")
    import_lines(napmem_home, [_line(env, artifact_content_base64=base64.b64encode(data).decode())])
    assert ArtifactStore(artifacts_root(napmem_home)).get(env.artifact_ref.sha256) == data


def test_artifact_hash_mismatch_rejects_batch(napmem_home: Path):
    env = _artifact_env(1, b"real content")
    with pytest.raises(ImportRejected, match="artifact content does not match"):
        import_lines(napmem_home, [_line(env, artifact_content="swapped content")])
    assert not artifacts_root(napmem_home).exists()


def test_artifact_content_without_ref_rejected(napmem_home: Path):
    with pytest.raises(ImportRejected, match="no artifact_ref"):
        import_lines(napmem_home, [_line(_env(1), artifact_content="orphan")])


def test_invalid_base64_rejected(napmem_home: Path):
    env = _artifact_env(1, b"abc")
    with pytest.raises(ImportRejected, match="not valid base64"):
        import_lines(napmem_home, [_line(env, artifact_content_base64="!!!notbase64")])


def test_missing_artifact_is_a_warning_not_a_rejection(napmem_home: Path):
    """Content withheld at the source (e.g. GitHub file bytes) is legitimate."""
    env = _artifact_env(1, b"withheld")
    result = import_lines(napmem_home, [_line(env)])
    assert result.events_imported == 1
    assert result.artifacts_missing == 1
    assert result.warnings


def test_duplicate_event_can_backfill_a_missing_artifact(napmem_home: Path):
    data = b"late arrival"
    env = _artifact_env(1, data)
    import_lines(napmem_home, [_line(env)])
    result = import_lines(napmem_home, [_line(env, artifact_content=data.decode())])
    assert result.events_duplicate == 1
    assert result.artifacts_written == 1


# ── interplay with the rest of NapMem ────────────────────────────────────────


def test_imported_events_can_be_annotated_and_labelled(napmem_home: Path):
    decision = _env(1, EventType.DECISION_MADE, payload={"decision": {"needs_memory": True}})
    import_lines(napmem_home, [_line(decision)])

    label = annotate(
        napmem_home,
        decision.event_id,
        "label",
        note="did not need memory",
        expected_decision={"needs_memory": False},
    )
    assert label.event_type is EventType.DECISION_LABELED
    assert label.references == [decision.event_id]
    assert label.payload["expected_decision"] == {"needs_memory": False}
    assert label.verify_integrity()


def test_label_requires_expected_decision(napmem_home: Path):
    with pytest.raises(ValueError, match="requires expected_decision"):
        annotate(napmem_home, "01JB0000000000000000000001", "label")
