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


# -- per-session cursor: resumed sessions only process new events -----------


def test_assemble_new_events_first_run_covers_whole_session(napmem_home: Path):
    from napmem.derived.assembler import assemble_new_events

    ids = _seed_session(napmem_home, "sess-r", n=3)
    episode, n_new = assemble_new_events(napmem_home, "sess-r")
    assert episode is not None and n_new == 3
    assert sorted(episode.source_event_ids) == sorted(ids)


def test_assemble_new_events_skips_when_nothing_new(napmem_home: Path):
    from napmem.derived.assembler import assemble_new_events

    _seed_session(napmem_home, "sess-r", n=2)
    ep1, n1 = assemble_new_events(napmem_home, "sess-r")
    assert ep1 is not None and n1 == 2
    # Nothing added since: no rework.
    ep2, n2 = assemble_new_events(napmem_home, "sess-r")
    assert ep2 is None and n2 == 0


def test_assemble_new_events_only_processes_the_delta(napmem_home: Path):
    from napmem.derived.assembler import assemble_new_events
    from napmem.recorder import EventRecorder
    from napmem.events.envelope import EventType

    first = _seed_session(napmem_home, "sess-r", n=2)
    assemble_new_events(napmem_home, "sess-r")          # cursor after 2 events
    # Resume: append two more events to the SAME session.
    rec = EventRecorder(source_harness="openhands", session_id="sess-r", home=napmem_home)
    added = [rec.record(EventType.MESSAGE_USER, payload={"text": "more"}).event_id for _ in range(2)]

    episode, n_new = assemble_new_events(napmem_home, "sess-r")
    assert episode is not None and n_new == 2
    # The new segment references ONLY the newly added events, not the first two.
    assert sorted(episode.source_event_ids) == sorted(added)
    assert not (set(episode.source_event_ids) & set(first))


def test_cursor_records_episode_history(napmem_home: Path):
    from napmem.derived.assembler import assemble_new_events
    from napmem.derived import cursor

    _seed_session(napmem_home, "sess-h", n=1)
    ep1, _ = assemble_new_events(napmem_home, "sess-h")
    _seed_session(napmem_home, "sess-h", n=1)  # different recorder; appends
    ep2, _ = assemble_new_events(napmem_home, "sess-h")
    assert ep1 is not None and ep2 is not None and ep1.derived_id != ep2.derived_id
    cur = cursor.get_cursor("sess-h", napmem_home)
    assert ep1.derived_id in cur["episode_ids"] and ep2.derived_id in cur["episode_ids"]
    assert cur["last_seq"] >= 2


def test_reset_cursor_reprocesses_everything(napmem_home: Path):
    from napmem.derived.assembler import assemble_new_events
    from napmem.derived import cursor

    _seed_session(napmem_home, "sess-z", n=3)
    assemble_new_events(napmem_home, "sess-z")
    assert cursor.reset_cursor("sess-z", napmem_home) is True
    ep, n_new = assemble_new_events(napmem_home, "sess-z")
    assert ep is not None and n_new == 3          # full re-assembly after reset


# -- provenance: model/provider rolled up from events -----------------------


def _seed_with_models(napmem_home: Path, session_id: str, models: list[tuple[str, str]]) -> None:
    from napmem.events.envelope import EventType
    from napmem.recorder import EventRecorder
    rec = EventRecorder(source_harness="openhands", session_id=session_id, home=napmem_home)
    for model, provider in models:
        rec.record(EventType.MODEL_REQUEST_METADATA, payload={"model": model, "provider": provider})
        rec.record(EventType.MESSAGE_USER, payload={"text": "hi"})


def test_episode_records_distinct_models_and_providers(napmem_home: Path):
    _seed_with_models(napmem_home, "sess-p", [("deepseek/deepseek-chat", "deepseek"),
                                               ("subq/subq-savant-1.4", "subq"),
                                               ("deepseek/deepseek-chat", "deepseek")])  # dup
    ep = assemble_episode_from_session(napmem_home, "sess-p")
    assert ep.content["models"] == ["deepseek/deepseek-chat", "subq/subq-savant-1.4"]  # sorted, deduped
    assert ep.content["providers"] == ["deepseek", "subq"]


def test_episode_without_model_events_omits_provenance(napmem_home: Path):
    _seed_session(napmem_home, "sess-nomodel", n=2)   # only MESSAGE_USER events
    ep = assemble_episode_from_session(napmem_home, "sess-nomodel")
    assert "models" not in ep.content and "providers" not in ep.content


def test_segment_episode_records_provenance(napmem_home: Path):
    from napmem.derived.assembler import assemble_new_events
    _seed_with_models(napmem_home, "sess-seg", [("subq/subq-savant-1.4", "subq")])
    ep, n = assemble_new_events(napmem_home, "sess-seg")
    assert ep is not None and n >= 1
    assert ep.content["models"] == ["subq/subq-savant-1.4"]
    assert ep.content["providers"] == ["subq"]
