"""Crash-recovery scenario: a truncated trailing line plus a sequence
counter that was already advanced (fsync'd) past what made it into the
segment -- the documented "gap allowed, duplicate/regression never"
tradeoff from napmem.sequence -- must recover cleanly.
"""

from __future__ import annotations

import json
from pathlib import Path

from napmem.events.envelope import EventType
from napmem.recorder import EventRecorder


def test_crash_after_seq_advance_before_segment_write_recovers_gap_not_dup(napmem_home: Path):
    recorder = EventRecorder(source_harness="openhands", session_id="sess-crash", home=napmem_home)
    recorder.record(EventType.MESSAGE_USER, payload={"n": 1})
    recorder.record(EventType.MESSAGE_USER, payload={"n": 2})

    device_dir = next((napmem_home / "events" / "v1").iterdir())
    segment_path = next(device_dir.glob("*/*/*/*.jsonl.part"))
    lines_before = segment_path.read_text(encoding="utf-8").splitlines()
    assert len(lines_before) == 2

    # Simulate exactly the crash window the plan documents: the sequence
    # counter is durably advanced (as if seq.next() returned 3 and fsync'd
    # it) but the process dies before the corresponding line is appended,
    # AND a fourth event's line was mid-write (truncated) when it crashed.
    recorder._sequence.next()  # advances persisted seq to 3, "used" by nothing
    with open(segment_path, "ab") as f:
        f.write(b'{"seq": 4, "event_type": "message.user", "trun')  # truncated garbage

    corrupted = segment_path.read_text(encoding="utf-8").splitlines()
    assert len(corrupted) == 3  # 2 good + 1 truncated

    # A fresh recorder (simulating process restart) must fix the truncated
    # tail on open and continue cleanly -- no duplicate, no regression.
    recorder2 = EventRecorder(source_harness="openhands", session_id="sess-crash", home=napmem_home)
    lines_after_recovery = segment_path.read_text(encoding="utf-8").splitlines()
    assert len(lines_after_recovery) == 2
    parsed = [json.loads(line) for line in lines_after_recovery]
    assert [p["seq"] for p in parsed] == [1, 2]

    env = recorder2.record(EventType.MESSAGE_USER, payload={"n": 5})
    assert env is not None
    # seq 3 (already durably advanced pre-crash) was never used again -- a
    # gap, not a duplicate: the next successfully recorded event gets seq 4,
    # continuing from the persisted counter (which was already at 3).
    assert env.seq == 4

    final_lines = segment_path.read_text(encoding="utf-8").splitlines()
    final_seqs = [json.loads(line)["seq"] for line in final_lines]
    assert final_seqs == [1, 2, 4]
    assert len(final_seqs) == len(set(final_seqs)), "no duplicate seq numbers after recovery"
    assert final_seqs == sorted(final_seqs), "no regression after recovery"
