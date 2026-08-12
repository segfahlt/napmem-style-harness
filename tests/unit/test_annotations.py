from __future__ import annotations

from pathlib import Path

import pytest

from napmem.annotations import annotate
from napmem.events.envelope import EventType
from napmem.recorder import EventRecorder


def _seed_event(napmem_home: Path) -> str:
    recorder = EventRecorder(source_harness="openhands", session_id="sess-1", home=napmem_home)
    env = recorder.record(EventType.PATCH_PROPOSED, payload={"path": "foo.py"})
    assert env is not None
    return env.event_id


@pytest.mark.parametrize(
    "kind,expected_type",
    [
        ("accept", EventType.PATCH_ACCEPTED),
        ("reject", EventType.PATCH_REJECTED),
        ("edit", EventType.PATCH_EDITED),
        ("correct", EventType.USER_CORRECTION),
    ],
)
def test_annotation_kind_maps_to_expected_event_type(napmem_home: Path, kind, expected_type):
    target_id = _seed_event(napmem_home)
    result = annotate(napmem_home, target_id, kind, note="looks good")
    assert result.event_type == expected_type
    assert result.references == [target_id]


def test_rate_requires_score(napmem_home: Path):
    target_id = _seed_event(napmem_home)
    result = annotate(napmem_home, target_id, "rate", rating=5)
    assert result.event_type == EventType.USER_RATING
    assert result.payload["score"] == 5

    with pytest.raises(ValueError):
        annotate(napmem_home, target_id, "rate")


def test_unknown_kind_raises(napmem_home: Path):
    target_id = _seed_event(napmem_home)
    with pytest.raises(ValueError):
        annotate(napmem_home, target_id, "bogus-kind")  # type: ignore[arg-type]


def test_annotation_mints_fresh_session_id(napmem_home: Path):
    target_id = _seed_event(napmem_home)
    a = annotate(napmem_home, target_id, "accept")
    b = annotate(napmem_home, target_id, "accept")
    assert a.session_id != b.session_id
    # also distinct from the session the original event was captured under
    assert a.session_id != "sess-1"


def test_original_event_bytes_untouched_by_annotation(napmem_home: Path):
    from napmem.cli.main import _iter_segment_files

    target_id = _seed_event(napmem_home)
    files_before = _iter_segment_files(napmem_home)
    assert len(files_before) == 1
    before_bytes = files_before[0].read_bytes()

    annotate(napmem_home, target_id, "accept", note="fine")

    files_after = _iter_segment_files(napmem_home)
    # still exactly one file for this device+day (annotation appended to the
    # same active segment, not a new one) -- but the point of this test is
    # that the ORIGINAL bytes are an untouched prefix of the new content.
    assert len(files_after) == 1
    after_bytes = files_after[0].read_bytes()
    assert after_bytes.startswith(before_bytes)
    assert after_bytes != before_bytes  # the annotation was appended


def test_annotate_never_mutates_in_place(napmem_home: Path):
    """References the original event; never rewrites or deletes it."""
    from napmem.cli.main import _iter_all_events

    target_id = _seed_event(napmem_home)
    annotate(napmem_home, target_id, "edit", edited_content="corrected content")

    all_events = list(_iter_all_events(napmem_home))
    original = next(e for e in all_events if e.event_id == target_id)
    assert original.event_type == EventType.PATCH_PROPOSED  # unchanged
    assert original.verify_integrity()

    edited = next(e for e in all_events if e.event_type == EventType.PATCH_EDITED)
    assert edited.references == [target_id]
    assert edited.artifact_ref is not None
