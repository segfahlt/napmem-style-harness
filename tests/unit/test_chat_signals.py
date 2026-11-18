from __future__ import annotations

import json
from pathlib import Path

import pytest

from napmem import chat_signals as C
from napmem.artifacts.store import ArtifactStore
from napmem.config import artifacts_root, events_root
from napmem.events.envelope import EventType
from napmem.query import iter_all_events
from napmem.recorder import EventRecorder
from napmem.store.segment_store import _finalize_segment


def session(home: Path, sid: str = "s1") -> EventRecorder:
    return EventRecorder(source_harness="openhands", session_id=sid, home=home)


def finish(rec: EventRecorder, text: str):
    return rec.record(EventType.TOOL_INVOKED, payload={"tool_name": "finish", "tool_call_id": "c"},
                      large_payload=json.dumps({"message": text, "kind": "FinishAction"}), large_payload_content_type="application/json")


def patch(rec: EventRecorder, path: str):
    return rec.record(EventType.PATCH_PROPOSED, payload={"tool_name": "file_editor", "command": "str_replace", "path": path},
                      large_payload=json.dumps({"path": path}), large_payload_content_type="application/json")


def annotations(home: Path, *types: EventType):
    return [e for e in iter_all_events(home) if e.event_type in types]


def test_rating_targets_the_last_answer_including_finish_calls(napmem_home: Path):
    rec = session(napmem_home)
    rec.record(EventType.MESSAGE_USER, payload={"text": "q"})
    first = finish(rec, "first answer")
    rec.record(EventType.TOOL_INVOKED, payload={"tool_name": "terminal"})          # a normal tool call is not an answer
    second = finish(rec, "second answer")
    out = C.rate_last(napmem_home, "s1", 5)
    assert out.ok and "5/5" in out.message
    (rating,) = annotations(napmem_home, EventType.USER_RATING)
    assert rating.references == [second.event_id] and rating.payload["score"] == 5 and first.event_id not in rating.references
    plain = rec.record(EventType.MESSAGE_ASSISTANT, payload={"source": "agent"}, large_payload="a plain message")
    C.rate_last(napmem_home, "s1", 1)
    assert [e.references for e in annotations(napmem_home, EventType.USER_RATING)][-1] == [plain.event_id]
    rec.close()


def test_rating_validation_duplicates_and_conflicts(napmem_home: Path):
    rec = session(napmem_home)
    assert "reply first" in C.rate_last(napmem_home, "s1", 5).message                # nothing to rate yet
    finish(rec, "an answer")
    for bad in (0, 6, -1, True, "5", 3.5):
        assert not C.rate_last(napmem_home, "s1", bad).ok
    assert C.rate_last(napmem_home, "s1", 4).ok
    again = C.rate_last(napmem_home, "s1", 4)
    assert again.ok and "nothing new recorded" in again.message
    conflict = C.rate_last(napmem_home, "s1", 1)
    assert conflict.ok and "conflicting ratings keep an answer out of training data" in conflict.message
    assert [e.payload["score"] for e in annotations(napmem_home, EventType.USER_RATING)] == [4, 1]
    rec.close()


def test_sessions_are_isolated(napmem_home: Path):
    a, b = session(napmem_home, "A"), session(napmem_home, "B")
    ans_a = finish(a, "answer in A")
    finish(b, "answer in B")                                                         # newer, but another session
    out = C.rate_last(napmem_home, "A", 5)
    assert out.ok and annotations(napmem_home, EventType.USER_RATING)[0].references == [ans_a.event_id]
    assert not C.rate_last(napmem_home, "NOPE", 5).ok
    a.close(); b.close()


def test_correction_records_the_text_as_an_artifact(napmem_home: Path):
    rec = session(napmem_home)
    target = finish(rec, "wrong answer")
    assert not C.correct_last(napmem_home, "s1", "   ").ok
    out = C.correct_last(napmem_home, "s1", "  the right answer  ", note="it was off by one")
    assert out.ok
    (corr,) = annotations(napmem_home, EventType.USER_CORRECTION)
    assert corr.references == [target.event_id] and corr.payload["note"] == "it was off by one"
    assert ArtifactStore(artifacts_root(napmem_home)).get(corr.artifact_ref.sha256).decode() == "the right answer"
    rec.close()


def test_patch_signals_target_the_last_patch_and_edit_needs_text(napmem_home: Path):
    rec = session(napmem_home)
    assert "no file change" in C.patch_signal(napmem_home, "s1", "accept").message
    patch(rec, "a.py")
    last = patch(rec, "b.py")
    acc = C.patch_signal(napmem_home, "s1", "accept")
    assert acc.ok and "b.py" in acc.message and acc.event.references == [last.event_id]
    assert C.patch_signal(napmem_home, "s1", "reject").ok
    assert not C.patch_signal(napmem_home, "s1", "edit").ok and not C.patch_signal(napmem_home, "s1", "edit", edited=" ").ok
    ed = C.patch_signal(napmem_home, "s1", "edit", edited="my version")
    assert ed.ok and ed.event.artifact_ref is not None
    with pytest.raises(ValueError):
        C.patch_signal(napmem_home, "s1", "explode")
    kinds = sorted(e.event_type.value for e in annotations(napmem_home, EventType.PATCH_ACCEPTED, EventType.PATCH_REJECTED, EventType.PATCH_EDITED))
    assert kinds == ["patch.accepted", "patch.edited", "patch.rejected"]
    rec.close()


def test_signals_work_after_the_segment_was_finalized(napmem_home: Path):
    rec = session(napmem_home)
    finish(rec, "an answer")
    rec.close()
    device_dir = next((events_root(napmem_home)).iterdir())
    for part in device_dir.glob("*/*/*/*.jsonl.part"):
        _finalize_segment(part)
    assert C.rate_last(napmem_home, "s1", 5).ok


def test_no_capture_means_nothing_to_rate(napmem_home: Path):
    assert not C.rate_last(napmem_home, "s1", 5).ok and not C.patch_signal(napmem_home, "s1", "accept").ok


def test_session_signal_counts(napmem_home: Path):
    rec = session(napmem_home)
    a1, a2 = finish(rec, "one"), finish(rec, "two")
    patch(rec, "x.py")
    C.rate_last(napmem_home, "s1", 5)
    C.correct_last(napmem_home, "s1", "better")
    C.patch_signal(napmem_home, "s1", "accept")
    other = session(napmem_home, "other")
    finish(other, "elsewhere")
    C.rate_last(napmem_home, "other", 1)
    counts = C.session_signals(napmem_home, "s1")
    assert counts == {"rated_good": 1, "rated_bad": 0, "rated_other": 0, "corrected": 1, "accepted": 1, "rejected": 0, "edited": 0, "reverted": 0}
    rec.close(); other.close()
