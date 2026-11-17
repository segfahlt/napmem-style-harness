"""Full fixture replay through the capture path used by
`napmem.adapters.openhands.captured_conversation` (session bracket +
callback dispatch), without needing a live LLM/Conversation.

Verifies: correct on-disk file path shape, every line parses as a valid
EventEnvelope, seq is gapless for the whole session, and session.started /
session.ended bracket the rest of the sequence.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

openhands_sdk = pytest.importorskip("openhands.sdk")

from napmem.adapters.base import SessionCapture  # noqa: E402
from napmem.adapters.openhands import OpenHandsCaptureCallback  # noqa: E402
from napmem.events.envelope import EventEnvelope, EventType  # noqa: E402
from napmem.recorder import EventRecorder  # noqa: E402


def _load_fixture_events(fixtures_dir: Path) -> list:
    import openhands.tools.file_editor  # noqa: F401
    import openhands.tools.terminal  # noqa: F401

    from openhands.sdk.event import Event

    fixture_dir = fixtures_dir / "openhands_events"
    files = sorted(fixture_dir.glob("event-*.json"))
    return [Event.model_validate_json(f.read_text(encoding="utf-8")) for f in files]


def test_full_session_bracket_and_gapless_seq(napmem_home: Path, fixtures_dir: Path):
    events = _load_fixture_events(fixtures_dir)

    recorder = EventRecorder(source_harness="openhands", session_id="sess-int-1", home=napmem_home)
    capture = SessionCapture(recorder)
    callback = OpenHandsCaptureCallback(recorder, model="deepseek/deepseek-chat", provider="deepseek")

    capture.session_started(model="deepseek/deepseek-chat", provider="deepseek")
    for ev in events:
        callback(ev)
    capture.session_ended(status="ok")

    # -- correct on-disk file path shape --
    device_dir = next((napmem_home / "events" / "v1").iterdir())
    part_files = list(device_dir.glob("*/*/*/*.jsonl.part"))
    assert len(part_files) == 1
    segment_path = part_files[0]
    assert segment_path.name.endswith(".jsonl.part")
    # events/v1/{device_id}/{yyyy}/{mm}/{dd}/{segment_id}.jsonl.part
    rel = segment_path.relative_to(napmem_home / "events" / "v1")
    parts = rel.parts
    assert len(parts) == 5  # device_id/yyyy/mm/dd/segment.jsonl.part
    assert len(parts[1]) == 4 and parts[1].isdigit()  # yyyy
    assert len(parts[2]) == 2 and parts[2].isdigit()  # mm
    assert len(parts[3]) == 2 and parts[3].isdigit()  # dd

    # -- every line parses as a valid EventEnvelope with a verifiable hash --
    lines = segment_path.read_text(encoding="utf-8").splitlines()
    envelopes = [EventEnvelope.model_validate_json(line) for line in lines]
    assert len(envelopes) >= 7  # started + 5 mapped fixture events + ended
    for env in envelopes:
        assert env.verify_integrity()

    # -- seq is gapless for the whole session --
    seqs = [e.seq for e in envelopes]
    assert seqs == list(range(1, len(seqs) + 1))

    # -- session.started / session.ended bracket the rest --
    assert envelopes[0].event_type == EventType.SESSION_STARTED
    assert envelopes[-1].event_type == EventType.SESSION_ENDED
    middle_types = {e.event_type for e in envelopes[1:-1]}
    assert EventType.SESSION_STARTED not in middle_types
    assert EventType.SESSION_ENDED not in middle_types


def test_exception_inside_session_still_records_session_ended_with_error_status(
    napmem_home: Path,
):
    recorder = EventRecorder(source_harness="openhands", session_id="sess-int-2", home=napmem_home)
    capture = SessionCapture(recorder)

    capture.session_started()
    try:
        raise RuntimeError("boom")
    except RuntimeError as exc:
        capture.session_ended(status=f"error:{type(exc).__name__}", message=str(exc))

    device_dir = next((napmem_home / "events" / "v1").iterdir())
    segment_path = next(device_dir.glob("*/*/*/*.jsonl.part"))
    lines = [json.loads(line) for line in segment_path.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["event_type"] == "session.started"
    assert lines[-1]["event_type"] == "session.ended"
    assert lines[-1]["payload"]["status"] == "error:RuntimeError"
