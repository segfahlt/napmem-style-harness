from __future__ import annotations

from pathlib import Path

import pytest

from napmem.derived.assembler import ASSEMBLER_VERSION, assemble_episode_from_session
from napmem.derived.record import DerivedKind
from napmem.events.envelope import DataClassification, EventType, TrainingEligibility
from napmem.recorder import EventRecorder


def _seed_session(napmem_home: Path, session_id: str, n: int = 3, classification=None) -> list[str]:
    recorder = EventRecorder(source_harness="openhands", session_id=session_id, home=napmem_home)
    ids = []
    for i in range(n):
        kwargs = {}
        if classification is not None and i == n - 1:
            kwargs["classification"] = classification
        env = recorder.record(EventType.MESSAGE_USER, payload={"text": f"msg {i}"}, **kwargs)
        assert env is not None
        ids.append(env.event_id)
    return ids


def test_assemble_from_session_references_every_event(napmem_home: Path):
    event_ids = _seed_session(napmem_home, "sess-1", n=3)
    episode = assemble_episode_from_session(napmem_home, "sess-1")

    assert episode.derived_type == DerivedKind.EPISODE
    assert sorted(episode.source_event_ids) == sorted(event_ids)
    assert episode.content["session_ids"] == ["sess-1"]
    assert episode.derivation_method == "heuristic"
    assert episode.derivation_version == ASSEMBLER_VERSION
    assert episode.schema_version == 1


def test_assemble_unknown_session_raises(napmem_home: Path):
    with pytest.raises(ValueError):
        assemble_episode_from_session(napmem_home, "does-not-exist")


def test_assemble_inherits_most_restrictive_classification(napmem_home: Path):
    _seed_session(napmem_home, "sess-2", n=3, classification=DataClassification.SENSITIVE)
    episode = assemble_episode_from_session(napmem_home, "sess-2")
    assert episode.classification == DataClassification.SENSITIVE
    assert episode.training_eligible == TrainingEligibility.UNKNOWN


def test_assemble_two_sessions_produce_independent_episodes(napmem_home: Path):
    _seed_session(napmem_home, "sess-a", n=2)
    _seed_session(napmem_home, "sess-b", n=2)
    ep_a = assemble_episode_from_session(napmem_home, "sess-a")
    ep_b = assemble_episode_from_session(napmem_home, "sess-b")
    assert ep_a.derived_id != ep_b.derived_id
    assert set(ep_a.source_event_ids).isdisjoint(ep_b.source_event_ids)


def test_supersedes_is_threaded_through(napmem_home: Path):
    _seed_session(napmem_home, "sess-3", n=1)
    first = assemble_episode_from_session(napmem_home, "sess-3")
    second = assemble_episode_from_session(napmem_home, "sess-3", supersedes=first.derived_id)
    assert second.supersedes == first.derived_id
    assert first.verify_integrity()  # untouched
