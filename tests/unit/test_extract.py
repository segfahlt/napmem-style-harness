"""napmem.derived.extract tests -- all against a stubbed ``llm_complete``,
never a real API call.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from napmem.derived.assembler import assemble_episode_from_session
from napmem.derived.extract import (
    ExtractionParseError,
    ExtractionResult,
    SensitiveEpisodeError,
    build_transcript,
    propose_extraction,
    run_extraction,
    write_extraction,
)
from napmem.derived.query import members_of_episode
from napmem.derived.record import DerivedKind
from napmem.events.envelope import DataClassification, EventType
from napmem.recorder import EventRecorder


def _seed_episode(napmem_home: Path, session_id: str = "sess-extract", classification=None):
    recorder = EventRecorder(source_harness="openhands", session_id=session_id, home=napmem_home)
    kwargs = {"classification": classification} if classification is not None else {}
    recorder.record(EventType.MESSAGE_USER, payload={"text": "convert media idempotently"}, **kwargs)
    recorder.record(EventType.PATCH_PROPOSED, payload={"path": "convert.py", "approach": "marker file"})
    recorder.record(EventType.USER_CORRECTION, payload={"note": "marker files are explicitly prohibited"})
    recorder.record(EventType.COMMAND_OUTCOME, payload={"category": "test", "is_error": False})
    return assemble_episode_from_session(napmem_home, session_id)


def _stub_llm(response_text: str):
    calls = []

    def _complete(system_prompt: str, transcript: str) -> str:
        calls.append((system_prompt, transcript))
        return response_text

    _complete.calls = calls
    return _complete


# ---------------------------------------------------------------------------
# build_transcript
# ---------------------------------------------------------------------------


def test_build_transcript_includes_every_source_event(napmem_home: Path):
    episode = _seed_episode(napmem_home)
    transcript = build_transcript(napmem_home, episode)

    for event_id in episode.source_event_ids:
        assert event_id in transcript
    assert "message.user" in transcript
    assert "marker files are explicitly prohibited" in transcript


def test_build_transcript_truncates_large_text_artifacts(napmem_home: Path):
    recorder = EventRecorder(source_harness="openhands", session_id="sess-big", home=napmem_home)
    huge = "x" * 10_000
    recorder.record(EventType.MESSAGE_ASSISTANT, payload={"source": "assistant"}, large_payload=huge)
    episode = assemble_episode_from_session(napmem_home, "sess-big")

    transcript = build_transcript(napmem_home, episode)
    assert "truncated" in transcript
    assert transcript.count("x") < 10_000


# ---------------------------------------------------------------------------
# propose_extraction: privacy gate + parsing
# ---------------------------------------------------------------------------


def test_propose_extraction_refuses_sensitive_episode_by_default(napmem_home: Path):
    episode = _seed_episode(napmem_home, classification=DataClassification.SENSITIVE)
    stub = _stub_llm('{"nodes": [], "relationships": []}')

    with pytest.raises(SensitiveEpisodeError):
        propose_extraction(napmem_home, episode.derived_id, llm_complete=stub)

    assert stub.calls == []  # never even called the "LLM"


def test_propose_extraction_allows_sensitive_episode_with_override(napmem_home: Path):
    episode = _seed_episode(napmem_home, classification=DataClassification.SENSITIVE)
    stub = _stub_llm('{"nodes": [], "relationships": []}')

    _, result = propose_extraction(
        napmem_home, episode.derived_id, llm_complete=stub, allow_sensitive=True
    )
    assert result == ExtractionResult(nodes=[], relationships=[])
    assert len(stub.calls) == 1


def test_propose_extraction_unknown_episode_raises(napmem_home: Path):
    stub = _stub_llm('{"nodes": [], "relationships": []}')
    with pytest.raises(ValueError):
        propose_extraction(napmem_home, "does-not-exist", llm_complete=stub)


def test_propose_extraction_parses_well_formed_response(napmem_home: Path):
    episode = _seed_episode(napmem_home)
    response = json.dumps(
        {
            "nodes": [
                {"local_id": "n0", "node_type": "constraint", "text": "no marker files",
                 "source_event_ids": [episode.source_event_ids[0]]},
            ],
            "relationships": [],
        }
    )
    stub = _stub_llm(response)
    _, result = propose_extraction(napmem_home, episode.derived_id, llm_complete=stub)

    assert len(result.nodes) == 1
    assert result.nodes[0].node_type == "constraint"


def test_propose_extraction_malformed_json_raises_extraction_parse_error(napmem_home: Path):
    episode = _seed_episode(napmem_home)
    stub = _stub_llm("not json at all")
    with pytest.raises(ExtractionParseError):
        propose_extraction(napmem_home, episode.derived_id, llm_complete=stub)


def test_propose_extraction_missing_required_field_raises(napmem_home: Path):
    episode = _seed_episode(napmem_home)
    # "nodes" entries missing required "node_type"
    stub = _stub_llm(json.dumps({"nodes": [{"local_id": "n0", "text": "oops"}], "relationships": []}))
    with pytest.raises(ExtractionParseError):
        propose_extraction(napmem_home, episode.derived_id, llm_complete=stub)


# ---------------------------------------------------------------------------
# write_extraction: local_id resolution, provenance, fail-loud
# ---------------------------------------------------------------------------


def test_write_extraction_resolves_local_ids_and_event_refs(napmem_home: Path):
    episode = _seed_episode(napmem_home)
    source_event = episode.source_event_ids[0]
    response = json.dumps(
        {
            "nodes": [
                {"local_id": "n0", "node_type": "constraint", "text": "no marker files",
                 "source_event_ids": [source_event]},
                {"local_id": "n1", "node_type": "decision", "text": "inspect output instead",
                 "source_event_ids": []},
            ],
            "relationships": [
                {"relationship_type": "satisfies", "from_ref": "n1", "to_ref": "n0", "reason": "no marker created"},
                {"relationship_type": "verified_by", "from_ref": "n1", "to_ref": source_event, "reason": None},
            ],
        }
    )
    stub = _stub_llm(response)
    _, result = run_extraction(napmem_home, episode.derived_id, llm_complete=stub, model="fake-model")

    assert len(result.written) == 4  # 2 nodes + 2 relationships
    assert result.skipped_relationships == []
    nodes = [r for r in result.written if r.derived_type == DerivedKind.NODE]
    rels = [r for r in result.written if r.derived_type == DerivedKind.RELATIONSHIP]
    assert len(nodes) == 2 and len(rels) == 2

    node_ids = {n.content["node_type"]: n.derived_id for n in nodes}
    satisfies_rel = next(r for r in rels if r.content["relationship_type"] == "satisfies")
    assert satisfies_rel.content["from_id"] == node_ids["decision"]
    assert satisfies_rel.content["to_id"] == node_ids["constraint"]
    assert satisfies_rel.content["from_kind"] == "derived"
    assert satisfies_rel.content["to_kind"] == "derived"

    verified_rel = next(r for r in rels if r.content["relationship_type"] == "verified_by")
    assert verified_rel.content["to_id"] == source_event
    assert verified_rel.content["to_kind"] == "event"

    for rec in result.written:
        assert rec.derivation_method == "model"
        assert rec.derivation_tool == "fake-model"
        assert rec.episode_id == episode.derived_id

    # And it's actually visible via the normal read path.
    members = members_of_episode(napmem_home, episode.derived_id)
    assert len(members) == 4


def test_write_extraction_skips_unresolvable_relationship_not_fatal(napmem_home: Path):
    """A dangling relationship endpoint is a bad proposal: it is skipped and
    reported, never allowed to abort the write of the valid nodes/edges."""
    episode = _seed_episode(napmem_home)
    response = json.dumps(
        {
            "nodes": [{"local_id": "n0", "node_type": "constraint", "text": "x", "source_event_ids": []}],
            "relationships": [
                {"relationship_type": "supports", "from_ref": "n0", "to_ref": "totally-unknown-id", "reason": None}
            ],
        }
    )
    stub = _stub_llm(response)
    _, result = run_extraction(napmem_home, episode.derived_id, llm_complete=stub, model="fake-model")

    assert len(result.written) == 1  # the node survives
    assert result.written[0].derived_type == DerivedKind.NODE
    assert len(result.skipped_relationships) == 1
    assert result.skipped_relationships[0].to_ref == "totally-unknown-id"

    members = members_of_episode(napmem_home, episode.derived_id)
    assert len(members) == 1


def test_write_extraction_keeps_resolvable_edges_next_to_skipped(napmem_home: Path):
    """A relationship whose one endpoint resolves and the other doesn't is
    dropped on its own, while a fully-resolvable edge lands -- extraction no
    longer throws the whole run away over a single bad edge."""
    episode = _seed_episode(napmem_home)
    source_event = episode.source_event_ids[0]
    response = json.dumps(
        {
            "nodes": [
                {"local_id": "n0", "node_type": "constraint", "text": "no marker files",
                 "source_event_ids": [source_event]},
                {"local_id": "n1", "node_type": "decision", "text": "inspect output instead",
                 "source_event_ids": []},
            ],
            "relationships": [
                {"relationship_type": "satisfies", "from_ref": "n1", "to_ref": "n0", "reason": None},
                {"relationship_type": "supports", "from_ref": "n0", "to_ref": "phantasm-id", "reason": None},
            ],
        }
    )
    stub = _stub_llm(response)
    _, result = run_extraction(napmem_home, episode.derived_id, llm_complete=stub, model="fake-model")

    assert len(result.written) == 3  # 2 nodes + 1 resolvable relationship
    rels = [r for r in result.written if r.derived_type == DerivedKind.RELATIONSHIP]
    assert len(rels) == 1
    assert rels[0].content["relationship_type"] == "satisfies"
    assert rels[0].content["to_kind"] == "derived"

    assert len(result.skipped_relationships) == 1
    assert result.skipped_relationships[0].relationship_type == "supports"


# ---------------------------------------------------------------------------
# run_extraction: dry-run vs real write
# ---------------------------------------------------------------------------


def test_dry_run_parses_but_writes_nothing(napmem_home: Path):
    episode = _seed_episode(napmem_home)
    response = json.dumps(
        {"nodes": [{"local_id": "n0", "node_type": "observation", "text": "x", "source_event_ids": []}],
         "relationships": []}
    )
    stub = _stub_llm(response)
    proposal, result = run_extraction(
        napmem_home, episode.derived_id, llm_complete=stub, model="fake-model", dry_run=True
    )

    assert len(proposal.nodes) == 1
    assert result.written == []
    assert result.skipped_relationships == []
    assert members_of_episode(napmem_home, episode.derived_id) == []


def test_non_dry_run_writes_records(napmem_home: Path):
    episode = _seed_episode(napmem_home)
    response = json.dumps(
        {"nodes": [{"local_id": "n0", "node_type": "observation", "text": "x", "source_event_ids": []}],
         "relationships": []}
    )
    stub = _stub_llm(response)
    _, result = run_extraction(
        napmem_home, episode.derived_id, llm_complete=stub, model="fake-model", dry_run=False
    )

    assert len(result.written) == 1
    assert result.skipped_relationships == []
    assert len(members_of_episode(napmem_home, episode.derived_id)) == 1


def test_ignores_unknown_extra_json_fields(napmem_home: Path):
    """The LLM adding extra commentary fields shouldn't be a hard failure --
    only missing/mistyped required fields should be."""
    episode = _seed_episode(napmem_home)
    response = json.dumps(
        {
            "nodes": [
                {"local_id": "n0", "node_type": "observation", "text": "x", "source_event_ids": [],
                 "confidence": 0.9},
            ],
            "relationships": [],
            "notes": "some extra commentary the model added",
        }
    )
    stub = _stub_llm(response)
    _, result = propose_extraction(napmem_home, episode.derived_id, llm_complete=stub)
    assert len(result.nodes) == 1
