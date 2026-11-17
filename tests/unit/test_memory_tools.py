from __future__ import annotations

import os
import json
import re
import sqlite3
from pathlib import Path

import pytest

from napmem.config import memory_index_file
from napmem.derived.assembler import assemble_episode_from_session
from napmem.derived.recorder import record_node, record_relationship
from napmem.events.envelope import DataClassification, EventType
from napmem.memory import tools
from napmem.memory.index import MemoryIndex
from napmem.recorder import EventRecorder
from napmem.store.segment_store import _finalize_segment


def _rec(home: Path, session="s1", **kw) -> EventRecorder:
    return EventRecorder(source_harness="openhands", session_id=session, home=home, **kw)


def _seed(home: Path):
    r = _rec(home)
    e1 = r.record(EventType.MESSAGE_USER, payload={"text": "please make the media converter idempotent"})
    e2 = r.record(
        EventType.TOOL_COMPLETED,
        payload={"tool_name": "terminal"},
        large_payload=json.dumps({"command": "pytest -q", "exit_code": 1, "output": "FAILED test_convert - AssertionError"}),
        large_payload_content_type="application/json",
    )
    e3 = r.record(EventType.USER_CORRECTION, payload={"note": "marker files are explicitly prohibited"})
    return e1, e2, e3


# ── search_evidence ─────────────────────────────────────────────────────────


def test_search_finds_message_text_and_json_tool_artifact_content(napmem_home):
    e1, e2, _ = _seed(napmem_home)
    msg = tools.search_evidence("converter idempotent", home=napmem_home)
    assert [h["event_id"] for h in msg["hits"]] == [e1.event_id]
    art = tools.search_evidence("AssertionError", home=napmem_home)
    assert [h["event_id"] for h in art["hits"]] == [e2.event_id]
    assert art["hits"][0]["has_artifact"] is True


def test_stemming_matches_word_forms(napmem_home):
    _seed(napmem_home)
    assert tools.search_evidence("prohibit", home=napmem_home)["count"] == 1  # "prohibited"


@pytest.mark.parametrize("q", ['foo" OR (bar', '"', "NEAR(", "a AND", "col:val", "", "   ", "-x"])
def test_hostile_or_empty_queries_never_crash(napmem_home, q):
    _seed(napmem_home)
    result = tools.search_evidence(q, home=napmem_home)
    assert result["count"] >= 0 and "hits" in result


def test_and_then_or_fallback(napmem_home):
    _seed(napmem_home)
    # "zebra" matches nothing, so the AND query is empty and the OR fallback finds "idempotent"
    result = tools.search_evidence("idempotent zebra", home=napmem_home)
    assert result["count"] == 1 and "idempotent" in result["hits"][0]["snippet"]


def test_filters_and_limit_bounds(napmem_home):
    r1, r2 = _rec(napmem_home, "sA"), _rec(napmem_home, "sB")
    r1.record(EventType.MESSAGE_USER, payload={"text": "alpha topic"})
    r2.record(EventType.MESSAGE_ASSISTANT, payload={"text": "alpha topic reply"})
    assert tools.search_evidence("alpha", session_id="sA", home=napmem_home)["count"] == 1
    assert tools.search_evidence("alpha", event_type="message.assistant", home=napmem_home)["count"] == 1
    assert tools.search_evidence("alpha", limit=0, home=napmem_home)["count"] == 1  # clamped to >= 1
    assert tools.search_evidence("alpha", limit=10_000, home=napmem_home)["count"] == 2


def test_sensitive_events_are_hidden_unless_explicitly_included(napmem_home):
    r = _rec(napmem_home)
    ev = r.record(EventType.MESSAGE_USER, payload={"text": "private medical note"}, classification=DataClassification.SENSITIVE)
    assert tools.search_evidence("medical", home=napmem_home)["count"] == 0
    assert "withheld" in tools.get_evidence(ev.event_id, home=napmem_home)["error"]
    assert tools.search_evidence("medical", include_sensitive=True, home=napmem_home)["count"] == 1
    assert "event" in tools.get_evidence(ev.event_id, include_sensitive=True, home=napmem_home)


def test_output_is_scrubbed_with_the_current_patterns(napmem_home, monkeypatch):
    import napmem.events.scrubber as scrubber

    r = _rec(napmem_home)
    ev = r.record(EventType.MESSAGE_USER, payload={"text": "internal codename ZEBRA-7 launch"})
    monkeypatch.setattr(scrubber, "_PATTERNS", [*scrubber._PATTERNS, ("codename", re.compile(r"ZEBRA-\d"))])
    hit = tools.search_evidence("launch", home=napmem_home)["hits"][0]
    assert "ZEBRA" not in hit["snippet"] and "[REDACTED:codename]" in hit["snippet"]
    assert "ZEBRA" not in json.dumps(tools.get_evidence(ev.event_id, home=napmem_home))


# ── get_evidence ────────────────────────────────────────────────────────────


def test_get_evidence_returns_event_artifact_and_citing_records(napmem_home):
    e1, e2, _ = _seed(napmem_home)
    episode = assemble_episode_from_session(napmem_home, "s1")
    node = record_node(napmem_home, episode.derived_id, "observation", {"text": "tests fail"}, source_event_ids=[e2.event_id])
    got = tools.get_evidence(e2.event_id, home=napmem_home)
    assert got["event"]["event_id"] == e2.event_id and "integrity_hash" not in got["event"]
    assert "AssertionError" in got["artifact_text"] and got["artifact_truncated"] is False
    assert node.derived_id in got["cited_by_records"]
    assert tools.get_evidence("nope", home=napmem_home)["error"]


def test_get_evidence_truncates_large_artifacts(napmem_home):
    r = _rec(napmem_home)
    ev = r.record(EventType.TOOL_COMPLETED, payload={}, large_payload="x" * 50_000, large_payload_content_type="text/plain")
    got = tools.get_evidence(ev.event_id, max_artifact_chars=100, home=napmem_home)
    assert len(got["artifact_text"]) == 100 and got["artifact_truncated"] is True
    huge = tools.get_evidence(ev.event_id, max_artifact_chars=10**9, home=napmem_home)
    assert len(huge["artifact_text"]) == tools.MAX_ARTIFACT_CHARS


# ── derived records ─────────────────────────────────────────────────────────


def _derived(home: Path):
    e1, e2, e3 = _seed(home)
    episode = assemble_episode_from_session(home, "s1")
    n1 = record_node(home, episode.derived_id, "constraint", {"text": "never use marker files"}, source_event_ids=[e3.event_id])
    n2 = record_node(home, episode.derived_id, "decision", {"text": "use content hashes instead"}, source_event_ids=[e1.event_id])
    rel = record_relationship(home, n2.derived_id, "derived", n1.derived_id, "derived", "constrained_by", episode_id=episode.derived_id, reason="user said so")
    return episode, n1, n2, rel, (e1, e2, e3)


def test_search_records_and_get_records_show_provenance(napmem_home):
    episode, n1, n2, rel, (e1, e2, e3) = _derived(napmem_home)
    hits = tools.search_records("marker files", home=napmem_home)["hits"]
    assert [h["derived_id"] for h in hits] == [n1.derived_id] and hits[0]["node_type"] == "constraint"
    assert tools.search_records("constrained", record_type="relationship", home=napmem_home)["count"] == 1
    got = tools.get_records([n1.derived_id, "missing"], home=napmem_home)["records"]
    assert got[0]["source_event_ids"] == [e3.event_id] and got[0]["content"]["text"] == "never use marker files"
    assert got[0]["edges"] and got[1]["error"] == "not found"


def test_model_records_are_marked_as_proposals(napmem_home):
    _seed(napmem_home)
    episode = assemble_episode_from_session(napmem_home, "s1")
    n = record_node(napmem_home, episode.derived_id, "objective", {"text": "x"}, derivation_method="model", derivation_tool="fake")
    rec = tools.get_records([n.derived_id], home=napmem_home)["records"][0]
    assert "proposal" in rec["verification"] and rec["derivation_tool"] == "fake"


def test_superseded_episode_is_hidden_and_linked(napmem_home):
    _seed(napmem_home)
    first = assemble_episode_from_session(napmem_home, "s1")
    second = assemble_episode_from_session(napmem_home, "s1", supersedes=first.derived_id)
    ids = [e["derived_id"] for e in tools.list_episodes(home=napmem_home)["episodes"]]
    assert ids == [second.derived_id]
    old = tools.get_records([first.derived_id], home=napmem_home)["records"][0]
    assert old["superseded_by"] == second.derived_id
    assert tools.search_records("episode", include_superseded=True, home=napmem_home)["count"] == 2


def test_list_and_read_episode(napmem_home):
    episode, n1, n2, rel, (e1, e2, e3) = _derived(napmem_home)
    listed = tools.list_episodes(home=napmem_home)["episodes"][0]
    assert listed["nodes"] == 2 and listed["relationships"] == 1 and listed["events"] == 3
    read = tools.read_episode(episode.derived_id, home=napmem_home)
    assert {n["derived_id"] for n in read["nodes"]} == {n1.derived_id, n2.derived_id}
    assert read["relationships"][0]["type"] == "constrained_by"
    assert set(read["event_ids"]) == {e1.event_id, e2.event_id, e3.event_id}
    assert tools.read_episode("nope", home=napmem_home)["error"]


def test_follow_relations_direction_and_depth(napmem_home):
    episode, n1, n2, rel, _ = _derived(napmem_home)
    n3 = record_node(napmem_home, episode.derived_id, "outcome", {"text": "works"})
    record_relationship(napmem_home, n3.derived_id, "derived", n2.derived_id, "derived", "verified_by", episode_id=episode.derived_id)
    out = tools.follow_relations(n2.derived_id, depth=1, direction="out", home=napmem_home)
    assert [e["type"] for e in out["edges"]] == ["constrained_by"] and out["reached"] == [n1.derived_id]
    both1 = tools.follow_relations(n2.derived_id, depth=1, direction="both", home=napmem_home)
    assert len(both1["edges"]) == 2
    deep = tools.follow_relations(n3.derived_id, depth=3, direction="out", home=napmem_home)
    assert {e["type"] for e in deep["edges"]} == {"verified_by", "constrained_by"}
    assert tools.follow_relations(n3.derived_id, direction="sideways", home=napmem_home)["error"]


def test_sensitive_derived_records_are_hidden(napmem_home):
    _seed(napmem_home)
    episode = assemble_episode_from_session(napmem_home, "s1")
    n = record_node(napmem_home, episode.derived_id, "observation", {"text": "secret plan"}, classification=DataClassification.SENSITIVE)
    assert tools.search_records("secret plan", home=napmem_home)["count"] == 0
    assert "withheld" in tools.get_records([n.derived_id], home=napmem_home)["records"][0]["error"]
    assert tools.search_records("secret plan", include_sensitive=True, home=napmem_home)["count"] == 1


# ── index behaviour ─────────────────────────────────────────────────────────


def test_refresh_is_incremental_and_skips_closed_segments(napmem_home):
    r = _rec(napmem_home)
    r.record(EventType.MESSAGE_USER, payload={"text": "first batch"})
    dev_dir = next((napmem_home / "events" / "v1").iterdir())
    for part in dev_dir.glob("*/*/*/*.part"):
        _finalize_segment(part)
    with MemoryIndex(napmem_home) as idx:
        assert idx.refresh().events_added == 1
        again = idx.refresh()
        assert again.segments_scanned == 0 and again.events_added == 0  # closed segment skipped
    r2 = _rec(napmem_home, "s2")
    r2.record(EventType.MESSAGE_USER, payload={"text": "second batch"})
    with MemoryIndex(napmem_home) as idx:
        assert idx.refresh().events_added == 1
    assert tools.search_evidence("batch", home=napmem_home)["count"] == 2


def test_index_is_disposable_and_rebuilds_identically(napmem_home):
    _derived(napmem_home)
    before = tools.search_evidence("marker", home=napmem_home)["hits"]
    memory_index_file(napmem_home).unlink()
    assert tools.search_evidence("marker", home=napmem_home)["hits"] == before
    stats = MemoryIndex.rebuild(napmem_home)
    assert stats.events_added == 3 and stats.records_added >= 4


def test_tampered_events_are_not_indexed(napmem_home):
    r = _rec(napmem_home)
    r.record(EventType.MESSAGE_USER, payload={"text": "honest words"})
    part = next((napmem_home / "events" / "v1").rglob("*.part"))
    part.write_bytes(part.read_bytes().replace(b"honest", b"forged"))
    with MemoryIndex(napmem_home) as idx:
        stats = idx.refresh()
    assert stats.events_skipped_corrupt == 1 and stats.events_added == 0
    assert tools.search_evidence("forged", home=napmem_home)["count"] == 0


def test_same_event_in_two_segments_is_one_row(napmem_home):
    r = _rec(napmem_home)
    r.record(EventType.MESSAGE_USER, payload={"text": "dup candidate"})
    part = next((napmem_home / "events" / "v1").rglob("*.part"))
    copy = part.with_name("01JZZZZZZZZZZZZZZZZZZZZZZZ.jsonl.part")  # same events, another segment file
    copy.write_bytes(part.read_bytes())
    assert tools.search_evidence("dup", home=napmem_home)["count"] == 1


def test_tools_never_write_to_raw_or_derived_stores(napmem_home):
    _derived(napmem_home)

    def snapshot():
        out = {}
        for sub in ("events", "derived", "artifacts"):
            for p in sorted((napmem_home / sub).rglob("*")):
                if p.is_file() and p.name != ".active":
                    out[str(p)] = p.read_bytes()
        return out

    before = snapshot()
    tools.search_evidence("marker", home=napmem_home)
    tools.search_records("marker", home=napmem_home)
    tools.list_episodes(home=napmem_home)
    tools.follow_relations("x", home=napmem_home)
    assert snapshot() == before


def test_data_dictionary_documents_every_table_and_column(napmem_home):
    _seed(napmem_home)
    with MemoryIndex(napmem_home) as idx:
        documented = {(r["object_name"], r["column_name"]) for r in idx.db.execute("SELECT * FROM data_dictionary")}
        tables = [r["name"] for r in idx.db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE '%\\_content' ESCAPE '\\' AND name NOT LIKE '%\\_data' ESCAPE '\\' AND name NOT LIKE '%\\_idx' ESCAPE '\\' AND name NOT LIKE '%\\_docsize' ESCAPE '\\' AND name NOT LIKE '%\\_config' ESCAPE '\\' AND name NOT LIKE 'sqlite_%'")]
        missing = []
        for table in tables:
            if (table, "") not in documented:
                missing.append((table, ""))
            for col in idx.db.execute(f"PRAGMA table_info({table})"):
                if (table, col["name"]) not in documented:
                    missing.append((table, col["name"]))
    assert missing == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits; Windows access is governed by ACLs")
def test_index_file_is_private(napmem_home):
    _seed(napmem_home)
    tools.search_evidence("x", home=napmem_home)
    assert oct(memory_index_file(napmem_home).stat().st_mode & 0o777) == "0o600"


def test_one_sensitive_event_withholds_its_whole_episode(napmem_home):
    """Episodes inherit classification from their events: conservative by design."""
    r = _rec(napmem_home)
    r.record(EventType.MESSAGE_USER, payload={"text": "fine"})
    r.record(EventType.MESSAGE_USER, payload={"text": "private"}, classification=DataClassification.SENSITIVE)
    episode = assemble_episode_from_session(napmem_home, "s1")
    assert tools.list_episodes(home=napmem_home)["count"] == 0
    assert "withheld" in tools.read_episode(episode.derived_id, home=napmem_home)["error"]
    assert tools.list_episodes(include_sensitive=True, home=napmem_home)["count"] == 1
