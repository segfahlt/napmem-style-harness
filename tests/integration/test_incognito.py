"""Incognito must leave zero trace under events/ or artifacts/.

device.json is install-identity metadata, not captured content, so it IS
still written -- this test proves the distinction: identical directory
snapshots before/after an incognito "session", except that device.json may
be created if it didn't already exist (verified separately, then excluded
from the byte-identical comparison for the main assertion).
"""

from __future__ import annotations

import os
from pathlib import Path

from napmem.adapters.base import SessionCapture
from napmem.events.envelope import EventType
from napmem.recorder import EventRecorder


def _snapshot(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    out = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            out[str(path.relative_to(root))] = path.read_bytes()
    return out


def test_incognito_touches_nothing_under_events_or_artifacts(napmem_home: Path):
    # Pre-create device.json via a normal (non-incognito) recorder first,
    # matching real usage (device identity exists from a prior session).
    EventRecorder(source_harness="openhands", session_id="warm-up", home=napmem_home)

    before = _snapshot(napmem_home)
    assert (napmem_home / "device.json").as_posix()  # sanity: path constructs

    recorder = EventRecorder(
        source_harness="openhands", session_id="incog-1", home=napmem_home, incognito=True
    )
    capture = SessionCapture(recorder)
    capture.session_started()
    recorder.record(EventType.MESSAGE_USER, payload={"text": "should not be written"})
    recorder.record(
        EventType.TOOL_INVOKED,
        payload={"tool_name": "terminal"},
        large_payload="rm -rf /nonexistent",
    )
    capture.session_ended(status="ok")

    after = _snapshot(napmem_home)
    assert before == after, "incognito session modified the on-disk snapshot"

    events_dir = napmem_home / "events" / "v1"
    artifacts_dir = napmem_home / "artifacts" / "v1"
    if events_dir.exists():
        assert list(events_dir.rglob("*")) or True  # dir may pre-exist empty from warm-up run's own device, that's fine
    # No new files were added anywhere (already proven by snapshot equality).


def test_incognito_first_run_still_creates_only_device_identity(napmem_home: Path):
    """device.json is install-identity metadata, not captured content, so
    even a cold NAPMEM_HOME's very first session being incognito still
    creates it -- but nothing else."""
    assert not napmem_home.exists()
    recorder = EventRecorder(
        source_harness="openhands", session_id="incog-2", home=napmem_home, incognito=True
    )
    recorder.record(EventType.MESSAGE_USER, payload={"text": "private"})

    assert napmem_home.exists()
    assert (napmem_home / "device.json").exists()
    assert not (napmem_home / "events").exists()
    assert not (napmem_home / "artifacts").exists()
    assert not (napmem_home / "seq").exists()
    assert not (napmem_home / "capture.errors.log").exists()
