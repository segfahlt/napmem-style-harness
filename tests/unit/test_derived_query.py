from __future__ import annotations

from pathlib import Path

from napmem.derived.assembler import assemble_episode_from_session
from napmem.derived.query import latest_episode
from napmem.events.envelope import EventType
from napmem.recorder import EventRecorder


def _seed_and_assemble(napmem_home: Path, session_id: str) -> str:
    recorder = EventRecorder(source_harness="openhands", session_id=session_id, home=napmem_home)
    recorder.record(EventType.MESSAGE_USER, payload={"text": "hi"})
    return assemble_episode_from_session(napmem_home, session_id).derived_id


def test_latest_episode_none_when_empty(napmem_home: Path):
    assert latest_episode(napmem_home) is None


def test_latest_episode_single(napmem_home: Path):
    episode_id = _seed_and_assemble(napmem_home, "sess-1")
    latest = latest_episode(napmem_home)
    assert latest is not None
    assert latest.derived_id == episode_id


def test_latest_episode_picks_most_recently_produced(napmem_home: Path):
    _seed_and_assemble(napmem_home, "sess-1")
    second_id = _seed_and_assemble(napmem_home, "sess-2")

    latest = latest_episode(napmem_home)
    assert latest is not None
    assert latest.derived_id == second_id
