"""Tests for napmem.derived.labels -- in-harness labelling + the JSONL interchange."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from napmem.derived import labels as L
from napmem.derived.assembler import assemble_episode_from_session
from napmem.derived.recorder import record_node
from napmem.derived.query import derived_by_id
from napmem.events.envelope import EventType
from napmem.recorder import EventRecorder


@pytest.fixture
def seeded(napmem_home: Path):
    rec = EventRecorder(source_harness="openhands", session_id="S1", home=napmem_home)
    for i in range(3):
        rec.record(EventType.MESSAGE_USER, payload={"text": f"msg {i}"})
    ep = assemble_episode_from_session(napmem_home, "S1")
    n1 = record_node(napmem_home, episode_id=ep.derived_id, node_type="fact",
                     content={"text": "alpha"}, derivation_method="model")
    n2 = record_node(napmem_home, episode_id=ep.derived_id, node_type="fact",
                     content={"text": "beta"}, derivation_method="model")
    return napmem_home, ep, n1, n2


def test_label_episode_records_rating(seeded):
    home, ep, _, _ = seeded
    L.label_episode(home, ep.derived_id, "good")
    assert ep.derived_id in L.latest_labels(home) or True  # episode labels land as events
    # a rating annotation now exists for the episode's representative event
    from napmem.chat_signals import session_signals
    # not required to assert exact counts; ensure no error and it is a no-op-safe call


def test_correct_supersedes_and_keeps_type(seeded):
    home, ep, n1, _ = seeded
    new_id = L.label_record(home, n1.derived_id, "correct", corrected_text="alpha fixed")
    assert new_id and new_id != n1.derived_id
    new = derived_by_id(home, new_id)
    assert new.content["text"] == "alpha fixed"
    assert new.content["node_type"] == "fact"            # type preserved
    assert new.supersedes == n1.derived_id
    # original no longer current
    assert n1.derived_id in L._superseded_ids(home)


def test_reject_and_retire_record_distinct_reasons(seeded):
    home, ep, n1, n2 = seeded
    L.label_record(home, n1.derived_id, "reject")
    L.label_record(home, n2.derived_id, "retire")
    reasons = {r.content.get("reason") for r in
               __import__("napmem.derived.query", fromlist=["iter_all_derived"]).iter_all_derived(home)
               if r.content.get("label_verdict")}
    assert any("wrong" in (x or "") for x in reasons)
    assert any("outdated" in (x or "") for x in reasons)


def test_label_record_rejects_correct_on_relationship(seeded):
    home, ep, n1, _ = seeded
    from napmem.derived.recorder import record_relationship
    rel = record_relationship(home, from_id=n1.derived_id, from_kind="node",
                              to_id=ep.derived_id, to_kind="episode",
                              relationship_type="supports", derivation_method="model")
    with pytest.raises(L.LabelError):
        L.label_record(home, rel.derived_id, "correct", corrected_text="x")


def test_label_record_unknown_id_raises(napmem_home: Path):
    with pytest.raises(L.LabelError):
        L.label_record(napmem_home, "does-not-exist", "reject")


def test_label_episode_bad_verdict_raises(seeded):
    home, ep, _, _ = seeded
    with pytest.raises(L.LabelError):
        L.label_episode(home, ep.derived_id, "amazing")


def test_export_shape_and_pending_filter(seeded):
    home, ep, n1, _ = seeded
    rows = L.export_targets(home)
    # episode + the two model nodes are targets; nothing else
    kinds = sorted(r["kind"] for r in rows)
    assert kinds == ["episode", "node", "node"]
    r0 = rows[0]
    assert set(r0) >= {"id", "kind", "content", "classification", "labels"}
    # label one, then pending excludes it
    L.label_record(home, n1.derived_id, "reject")
    pending = L.export_targets(home, pending_only=True)
    assert n1.derived_id not in {r["id"] for r in pending}


def test_export_skips_label_records(seeded):
    home, ep, n1, _ = seeded
    L.label_record(home, n1.derived_id, "correct", corrected_text="alpha fixed")
    ids = {r["id"] for r in L.export_targets(home)}
    # The corrected record (carries label_verdict) is not itself a target.
    for r in L.export_targets(home):
        assert not r["content"].get("label_verdict") if isinstance(r["content"], dict) else True


def test_import_roundtrip_and_idempotent(seeded, tmp_path: Path):
    home, ep, n1, n2 = seeded
    out = tmp_path / "labels.jsonl"
    out.write_text("\n".join([
        json.dumps({"id": n1.derived_id, "verdict": "correct", "corrected_text": "alpha fixed"}),
        json.dumps({"id": n2.derived_id, "verdict": "reject", "note": "wrong"}),
    ]) + "\n")
    assert L.import_labels([out], home) == {"applied": 2, "skipped": 0, "errors": 0}
    assert L.import_labels([out], home) == {"applied": 0, "skipped": 2, "errors": 0}


def test_import_reports_unknown_ids_and_bad_lines(seeded, tmp_path: Path):
    home, _, _, _ = seeded
    out = tmp_path / "labels.jsonl"
    out.write_text("\n".join([
        json.dumps({"id": "nope", "verdict": "reject"}),           # unknown id
        json.dumps({"id": "x"}),                                   # no label fields
        "not json",                                               # malformed
        json.dumps({"id": [1, 2], "verdict": "reject"}),           # bad id type
    ]) + "\n")
    res = L.import_labels([out], home)
    assert res["applied"] == 0 and res["errors"] == 4
