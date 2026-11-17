from __future__ import annotations

import json
from pathlib import Path

from napmem.config import capture_errors_log
from napmem.events.envelope import EventType
from napmem.recorder import EventRecorder


def test_record_returns_envelope_on_success(napmem_home: Path):
    recorder = EventRecorder(source_harness="openhands", session_id="s1", home=napmem_home)
    env = recorder.record(EventType.MESSAGE_USER, payload={"text": "hi"})
    assert env is not None
    assert env.event_type == EventType.MESSAGE_USER


def test_broken_segment_store_is_swallowed(napmem_home: Path):
    recorder = EventRecorder(source_harness="openhands", session_id="s1", home=napmem_home)

    def _broken_append(envelope):
        raise OSError("disk full (simulated)")

    recorder._segment_store.append = _broken_append  # type: ignore[method-assign]

    # Must not raise -- this is the safety-critical fail-open guarantee.
    result = recorder.record(EventType.MESSAGE_USER, payload={"text": "hi", "secret": "sk-should-not-leak-in-log-xxxx"})
    assert result is None

    log_path = capture_errors_log(napmem_home)
    assert log_path.exists()
    entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    failures = [e for e in entries if e.get("type") == "capture_failure"]
    assert len(failures) == 1
    entry = failures[0]
    assert entry["event_type"] == EventType.MESSAGE_USER.value
    assert entry["exception_type"] == "OSError"
    assert "disk full" in entry["exception_message"]
    # payload content (and definitely the "secret" value) must never appear
    assert "sk-should-not-leak-in-log-xxxx" not in json.dumps(entry)
    assert "secret" not in entry


def test_broken_sequence_is_swallowed(napmem_home: Path):
    recorder = EventRecorder(source_harness="openhands", session_id="s1", home=napmem_home)

    def _broken_next():
        raise RuntimeError("sequence file corrupted (simulated)")

    recorder._sequence.next = _broken_next  # type: ignore[method-assign]

    result = recorder.record(EventType.TOOL_INVOKED, payload={})
    assert result is None


def test_multiple_failures_all_swallowed_and_logged(napmem_home: Path):
    recorder = EventRecorder(source_harness="openhands", session_id="s1", home=napmem_home)
    recorder._segment_store.append = lambda envelope: (_ for _ in ()).throw(OSError("boom"))  # type: ignore

    for _ in range(3):
        assert recorder.record(EventType.TOOL_INVOKED, payload={}) is None

    log_path = capture_errors_log(napmem_home)
    entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len([e for e in entries if e.get("type") == "capture_failure"]) == 3


def test_incognito_never_touches_events_or_artifacts(napmem_home: Path):
    recorder = EventRecorder(
        source_harness="openhands", session_id="s1", home=napmem_home, incognito=True
    )
    result = recorder.record(EventType.MESSAGE_USER, payload={"text": "private"})
    assert result is None
    # device.json IS written (install-identity metadata, not captured
    # content -- see napmem.device) but nothing under events/ or
    # artifacts/ is ever created.
    assert (napmem_home / "device.json").exists()
    assert not (napmem_home / "events").exists()
    assert not (napmem_home / "artifacts").exists()
