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


# ---------------------------------------------------------------------------
# JSON tool evidence in the transcript
# ---------------------------------------------------------------------------


def test_build_transcript_renders_json_tool_artifacts(napmem_home: Path):
    """OpenHands stores tool actions/observations as application/json; the
    extraction model must see their content, not just sparse metadata."""
    recorder = EventRecorder(source_harness="openhands", session_id="sess-json", home=napmem_home)
    action = json.dumps({"command": "pytest -q tests/", "timeout": 30}, indent=2)
    obs = json.dumps({"command": "pytest -q tests/", "exit_code": 1, "output": "FAILED test_x - AssertionError"})
    recorder.record(
        EventType.TOOL_INVOKED,
        payload={"tool_name": "terminal"},
        large_payload=action,
        large_payload_content_type="application/json",
    )
    recorder.record(
        EventType.TOOL_COMPLETED,
        payload={"tool_name": "terminal"},
        large_payload=obs,
        large_payload_content_type="application/json",
    )
    episode = assemble_episode_from_session(napmem_home, "sess-json")

    transcript = build_transcript(napmem_home, episode)
    assert "pytest -q tests/" in transcript
    assert "FAILED test_x - AssertionError" in transcript
    assert '"exit_code":1' in transcript  # compact re-serialization
    for event_id in episode.source_event_ids:
        assert event_id in transcript


def test_build_transcript_tolerates_invalid_json_artifact(napmem_home: Path):
    recorder = EventRecorder(source_harness="openhands", session_id="sess-badjson", home=napmem_home)
    recorder.record(
        EventType.TOOL_COMPLETED,
        payload={"tool_name": "terminal"},
        large_payload="not { json at all",
        large_payload_content_type="application/json",
    )
    episode = assemble_episode_from_session(napmem_home, "sess-badjson")
    assert "not { json at all" in build_transcript(napmem_home, episode)


def test_build_transcript_skips_binary_artifact_types(napmem_home: Path):
    recorder = EventRecorder(source_harness="openhands", session_id="sess-bin", home=napmem_home)
    recorder.record(
        EventType.TOOL_COMPLETED,
        payload={"tool_name": "screenshot"},
        large_payload=b"\x89PNG\r\n BINARYMARKER",
        large_payload_content_type="image/png",
    )
    episode = assemble_episode_from_session(napmem_home, "sess-bin")
    assert "BINARYMARKER" not in build_transcript(napmem_home, episode)


def test_build_transcript_enforces_total_artifact_budget(napmem_home: Path, monkeypatch):
    import napmem.derived.extract as extract_mod

    monkeypatch.setattr(extract_mod, "_MAX_TRANSCRIPT_ARTIFACT_CHARS", 5000)
    recorder = EventRecorder(source_harness="openhands", session_id="sess-budget", home=napmem_home)
    for i in range(4):
        recorder.record(
            EventType.TOOL_COMPLETED,
            payload={"tool_name": f"t{i}"},
            large_payload=json.dumps({"output": chr(ord("a") + i) * 3000}),
            large_payload_content_type="application/json",
        )
    episode = assemble_episode_from_session(napmem_home, "sess-budget")

    transcript = build_transcript(napmem_home, episode)
    assert "artifact omitted" in transcript
    assert transcript.count("c") + transcript.count("d") < 3000  # later bodies not expanded
    for event_id in episode.source_event_ids:  # every event id stays citable
        assert event_id in transcript


def test_build_transcript_scrubs_unscrubbed_imported_content(napmem_home: Path):
    """Imported events keep their hashes, so they may carry secrets; the text
    sent to an external LLM must be scrubbed regardless."""
    from napmem.artifacts.store import ArtifactStore
    from napmem.config import artifacts_root

    recorder = EventRecorder(source_harness="openhands", session_id="sess-leak", home=napmem_home)
    recorder.record(EventType.TOOL_COMPLETED, payload={"tool_name": "terminal"}, large_payload="ok")
    episode = assemble_episode_from_session(napmem_home, "sess-leak")

    # Simulate unscrubbed content landing in the artifact store directly.
    secret = "gh" + "p_" + "abcdefghijklmnopqrstuvwxyz0123"
    ref = ArtifactStore(artifacts_root(napmem_home)).put(secret.encode(), "text/plain")
    from napmem.query import events_by_id
    import napmem.derived.extract as extract_mod

    original = events_by_id(napmem_home, set(episode.source_event_ids))
    patched = {k: v.model_copy(update={"artifact_ref": ref}) for k, v in original.items()}
    monkey = pytest.MonkeyPatch()
    monkey.setattr(extract_mod, "events_by_id", lambda *_a, **_k: patched)
    try:
        transcript = build_transcript(napmem_home, episode)
    finally:
        monkey.undo()
    assert secret not in transcript
    assert "[REDACTED:github_token]" in transcript


# ---------------------------------------------------------------------------
# provenance validation of model-proposed source_event_ids
# ---------------------------------------------------------------------------


def _write(napmem_home: Path, episode, nodes, relationships=()):
    proposal = ExtractionResult.model_validate({"nodes": nodes, "relationships": list(relationships)})
    return write_extraction(napmem_home, episode, proposal, derivation_tool="fake-model")


def test_write_extraction_strips_fabricated_source_ids_but_keeps_valid_ones(napmem_home: Path):
    episode = _seed_episode(napmem_home)
    real = episode.source_event_ids[0]
    result = _write(
        napmem_home,
        episode,
        [{"local_id": "n0", "node_type": "observation", "text": "x", "source_event_ids": [real, "FABRICATED"]}],
    )
    assert len(result.written) == 1
    assert result.written[0].source_event_ids == [real]
    assert result.invalid_source_event_ids == ["FABRICATED"]
    assert result.skipped_nodes == []


def test_write_extraction_skips_node_whose_only_sources_are_fabricated(napmem_home: Path):
    episode = _seed_episode(napmem_home)
    real = episode.source_event_ids[0]
    result = _write(
        napmem_home,
        episode,
        [
            {"local_id": "n0", "node_type": "observation", "text": "ghost", "source_event_ids": ["NOPE"]},
            {"local_id": "n1", "node_type": "observation", "text": "real", "source_event_ids": [real]},
        ],
        [{"relationship_type": "supports", "from_ref": "n1", "to_ref": real, "reason": None}],
    )
    assert [n.local_id for n in result.skipped_nodes] == ["n0"]
    assert result.invalid_source_event_ids == ["NOPE"]
    # the valid node and its valid edge survive alongside the invalid proposal
    kinds = sorted(r.derived_type.value for r in result.written)
    assert kinds == ["node", "relationship"]


def test_write_extraction_rejects_cross_episode_source_ids(napmem_home: Path):
    episode_a = _seed_episode(napmem_home, session_id="sess-a")
    episode_b = _seed_episode(napmem_home, session_id="sess-b")
    foreign = episode_b.source_event_ids[0]
    assert foreign not in episode_a.source_event_ids
    result = _write(
        napmem_home,
        episode_a,
        [{"local_id": "n0", "node_type": "observation", "text": "x", "source_event_ids": [foreign]}],
    )
    assert result.written == []
    assert result.invalid_source_event_ids == [foreign]
    assert len(result.skipped_nodes) == 1


def test_write_extraction_skips_duplicate_local_id(napmem_home: Path):
    episode = _seed_episode(napmem_home)
    real = episode.source_event_ids[0]
    result = _write(
        napmem_home,
        episode,
        [
            {"local_id": "n0", "node_type": "objective", "text": "first", "source_event_ids": [real]},
            {"local_id": "n0", "node_type": "decision", "text": "second", "source_event_ids": [real]},
        ],
        [{"relationship_type": "supports", "from_ref": "n0", "to_ref": real, "reason": None}],
    )
    assert len(result.skipped_nodes) == 1 and result.skipped_nodes[0].text == "second"
    nodes = [r for r in result.written if r.derived_type == DerivedKind.NODE]
    assert len(nodes) == 1 and nodes[0].content["text"] == "first"
    rels = [r for r in result.written if r.derived_type == DerivedKind.RELATIONSHIP]
    assert len(rels) == 1  # bound to the first node, not silently rebound


def test_write_extraction_keeps_sourceless_node_as_before(napmem_home: Path):
    """No sources cited is unchanged behaviour (not an invalid claim)."""
    episode = _seed_episode(napmem_home)
    result = _write(
        napmem_home,
        episode,
        [{"local_id": "n0", "node_type": "objective", "text": "x", "source_event_ids": []}],
    )
    assert len(result.written) == 1 and result.invalid_source_event_ids == []


def test_extraction_llm_uses_build_llm_routing_for_subq(monkeypatch):
    """Extraction must build its LLM through profiles.build_llm so custom
    providers (SubQ's base_url + openai/ prefix) are routed -- otherwise litellm
    errors with 'LLM Provider NOT provided' for 'subq/...'."""
    pytest.importorskip("openhands.sdk")
    from napmem.cli import profiles
    from napmem.derived import extract as ex

    captured = {}

    class _FakeLLM:
        def __init__(self):
            self.usage_id = "x"
        def completion(self, messages):
            class _Msg:
                content = [type("C", (), {"text": "{}"})]
            return type("R", (), {"message": _Msg()})

    def fake_build(resolved):
        captured["resolved"] = resolved
        return _FakeLLM()

    monkeypatch.setattr(profiles, "build_llm", fake_build)
    complete = ex._default_llm_complete("subq/subq-savant-1.4", "subq", "sk-x", None)
    complete("sys", "transcript")
    r = captured["resolved"]
    assert r.model == "subq/subq-savant-1.4"
    assert r.provider == "subq"
    assert r.base_url == "https://api.subq.ai/v1"      # routed, not bare
