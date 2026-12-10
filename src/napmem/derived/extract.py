"""Model-based node/relationship extraction from an assembled episode.

Turns an episode's raw events into proposed ``node``/``relationship``
derived records (see ``docs/episode-architecture.md``) via a single LLM
completion call, instead of requiring every element to be typed by hand via
``napmem nodes add``/``napmem relate``. Written records carry
``derivation_method="model"`` and ``derivation_tool=<model>`` provenance, so
they can be reviewed and corrected exactly like any other derived data --
this module never claims certainty, only proposes.

Split into two steps on purpose:

- :func:`propose_extraction` -- privacy gate, transcript building, the LLM
  call, and strict parsing. Never touches disk.
- :func:`write_extraction` -- turns an already-parsed :class:`ExtractionResult`
  into real ``DerivedRecord``s via ``napmem.derived.recorder``. Relationship
  endpoints must resolve to a proposed node or the episode's raw events; a
  relationship whose endpoints don't resolve is a bad *proposal*, so it is
  skipped (reported in :attr:`ExtractionWriteResult.skipped_relationships`)
  rather than allowed to abort the whole write and throw away the valid nodes
  and edges -- this layer only proposes, never claims certainty.

:func:`run_extraction` combines both, with the write step skipped when
``dry_run=True``. The LLM call itself is a pluggable ``llm_complete``
callable (``(system_prompt, transcript) -> raw response text``) so tests can
exercise this whole pipeline against a stub, never a real API call -- the
default implementation is the only thing that touches ``openhands.sdk``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from napmem.artifacts.render import is_textual, normalize_content_type, render_artifact_text
from napmem.artifacts.store import ArtifactStore
from napmem.config import artifacts_root, napmem_home
from napmem.derived.query import derived_by_id
from napmem.derived.record import DerivedKind, DerivedRecord
from napmem.derived.recorder import EndpointKind, record_node, record_relationship
from napmem.events.envelope import DataClassification
from napmem.events.scrubber import scrub_value
from napmem.query import events_by_id

LLMCompleteFn = Callable[[str, str], str]

_MAX_ARTIFACT_CHARS = 4000
# Total budget for artifact bodies in one transcript. Event header lines (ids +
# payload) are always kept; once the budget is spent, further artifact bodies
# are replaced by an explicit omission marker rather than silently dropped.
_MAX_TRANSCRIPT_ARTIFACT_CHARS = 100_000


_BLOCKED_CLASSIFICATIONS = {DataClassification.SENSITIVE, DataClassification.EXCLUDED}

_SYSTEM_PROMPT = """You are analyzing a transcript of a coding-agent session to extract \
structured experience data.

Read the transcript (raw events in order: messages, patch proposals, corrections, \
tool/command outcomes -- each line starts with the event's id in brackets) and propose:

1. "nodes": structured elements observed in the transcript. Each node has:
   - "local_id": a short id you invent (e.g. "n0", "n1"), unique within your response
   - "node_type": one of "objective", "constraint", "observation", "alternative", \
"decision", "outcome"
   - "text": a concise, grounded description (do not invent facts not present in the \
transcript)
   - "source_event_ids": the bracketed event ids this node is grounded in

2. "relationships": typed edges between nodes or events. Each relationship has:
   - "relationship_type": one of "supports", "contradicts", "causes", "depends_on", \
"constrained_by", "satisfies", "violates", "corrects", "supersedes", "derived_from", \
"alternative_to", "preferred_over", "resulted_in", "failed_because", "verified_by" \
(or another short snake_case verb if none fit)
   - "from_ref" / "to_ref": either a node's "local_id" from this response, or a raw \
event id from the transcript
   - "reason": brief justification, when observable in the transcript

Only propose what is directly observable or clearly implied by the transcript. Do not \
fabricate objectives, constraints, or alternatives that were never actually discussed. \
If nothing meaningful can be extracted, return empty lists.

Respond with ONLY a single JSON object of this exact shape, no prose, no markdown fences:
{"nodes": [...], "relationships": [...]}
"""


class SensitiveEpisodeError(RuntimeError):
    """Raised when extraction is attempted on a sensitive/excluded episode
    without an explicit override -- sending content to an external LLM
    provider is a materially different exposure than local storage."""


class ExtractionParseError(RuntimeError):
    """Raised when the LLM's response isn't the strict JSON shape expected.
    No best-effort salvage -- fail loud, matching the rest of the derived
    layer's write path."""


class ProposedNode(BaseModel):
    local_id: str
    node_type: str
    text: str
    source_event_ids: list[str] = Field(default_factory=list)


class ProposedRelationship(BaseModel):
    relationship_type: str
    from_ref: str
    to_ref: str
    reason: Optional[str] = None


class ExtractionResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    nodes: list[ProposedNode] = Field(default_factory=list)
    relationships: list[ProposedRelationship] = Field(default_factory=list)


class ExtractionWriteResult(BaseModel):
    """What :func:`write_extraction` persisted from a proposal.

    ``written`` holds every node and resolvable relationship that was actually
    recorded. ``skipped_relationships`` holds the proposals that had to be
    dropped because an endpoint referenced neither a proposed node's
    ``local_id`` nor one of the episode's raw ``source_event_ids`` -- kept
    visible so the caller can report them, never silently lost.

    A model-proposed ``source_event_ids`` entry is a claim, not verified
    evidence: only ids that belong to *this episode's* raw events are kept.
    ``invalid_source_event_ids`` lists every id that was stripped (unknown, or
    from another episode). ``skipped_nodes`` holds nodes that were dropped
    entirely: ones that cited sources but none were valid (an ungrounded
    claim), and ones reusing an already-used ``local_id``.
    """

    model_config = ConfigDict(extra="ignore")

    written: list[DerivedRecord] = Field(default_factory=list)
    skipped_relationships: list[ProposedRelationship] = Field(default_factory=list)
    skipped_nodes: list[ProposedNode] = Field(default_factory=list)
    invalid_source_event_ids: list[str] = Field(default_factory=list)


def build_transcript(home: Path, episode: DerivedRecord) -> str:
    """Render the episode's raw source events as a compact text transcript.

    Artifact bodies of ``text/*`` and ``application/json`` types are
    included, each truncated past ``_MAX_ARTIFACT_CHARS`` with an explicit
    note, and all together bounded by ``_MAX_TRANSCRIPT_ARTIFACT_CHARS`` --
    past that, bodies are replaced by an omission marker (event lines and
    their ids are always kept, so provenance ids stay citable).

    Everything is passed through the secret scrubber before being returned:
    this text leaves the machine for an LLM provider, and events imported
    from another runtime were never scrubbed locally (``napmem import``
    preserves their hashes), so capture-time scrubbing cannot be assumed.
    """
    events = events_by_id(home, set(episode.source_event_ids))
    ordered = sorted(events.values(), key=lambda e: e.seq)
    store = ArtifactStore(artifacts_root(home))

    lines: list[str] = []
    budget = _MAX_TRANSCRIPT_ARTIFACT_CHARS
    for e in ordered:
        payload = json.dumps(e.payload, sort_keys=True, default=str)
        lines.append(scrub_value(f"[{e.event_id}] {e.event_type.value} {payload}", e.event_id, home))
        ref = e.artifact_ref
        if ref is None:
            continue
        if not is_textual(ref.content_type):
            continue
        try:
            text = render_artifact_text(normalize_content_type(ref.content_type), store.get(ref.sha256))
        except Exception:
            text = ""
        if not text:
            continue
        if budget <= 0:
            lines.append(f"...[artifact omitted: transcript artifact budget of {_MAX_TRANSCRIPT_ARTIFACT_CHARS} chars reached]")
            continue
        total = len(text)
        text = text[: min(_MAX_ARTIFACT_CHARS, budget)]
        budget -= len(text)
        if len(text) < total:
            text += f"\n...[truncated, {total} chars total]"
        lines.append(scrub_value(text, e.event_id, home))
    return "\n".join(lines)


def _default_llm_complete(
    model: str,
    provider: str,
    api_key: Optional[str],
    ollama_base_url: Optional[str],
) -> LLMCompleteFn:
    """The production ``llm_complete``: a real ``openhands.sdk.llm.LLM``
    completion call. Lazily imports ``openhands.sdk`` -- same optional-extra
    gate as ``demo-openhands``/``chat`` -- so nothing outside this closure
    requires ``napmem[openhands]`` to be installed."""

    def _complete(system_prompt: str, transcript: str) -> str:
        try:
            from openhands.sdk.llm import Message, TextContent
        except ImportError as exc:
            raise RuntimeError(f"napmem[openhands] extra is required for extraction: {exc}") from exc

        # Build the extraction LLM through the same path chat uses, so provider
        # routing (e.g. SubQ's OpenAI-compatible base_url + openai/ prefix),
        # per-model params and API-key resolution all apply. Constructing LLM
        # directly here left custom/base-url providers un-routed ("LLM Provider
        # NOT provided" for subq/...).
        try:
            from napmem.cli import profiles as _profiles

            resolved = _profiles.ResolvedModel(
                model=model, provider=provider, api_key=api_key or None,
                ollama_base_url=ollama_base_url,
                base_url=_profiles._provider_base_url(provider),
            )
            llm = _profiles.build_llm(resolved)
            llm.usage_id = "extract"
        except Exception as exc:  # noqa: BLE001 - fall back to a bare LLM if profiles is unavailable
            from pydantic import SecretStr

            from openhands.sdk.llm import LLM

            resolved_api_key = api_key or os.environ.get(f"{provider.upper()}_API_KEY", "")
            llm_kwargs: dict = dict(usage_id="extract", model=model, api_key=SecretStr(resolved_api_key))
            if ollama_base_url:
                llm_kwargs["ollama_base_url"] = ollama_base_url
            llm = LLM(**llm_kwargs)

        messages = [
            Message(role="system", content=[TextContent(text=system_prompt)]),
            Message(role="user", content=[TextContent(text=transcript)]),
        ]
        response = llm.completion(messages)
        parts = [c.text for c in response.message.content if hasattr(c, "text") and c.text]
        return "\n".join(parts)

    return _complete


def _parse_response(raw: str) -> ExtractionResult:
    try:
        return ExtractionResult.model_validate_json(raw)
    except (ValidationError, ValueError) as exc:
        raise ExtractionParseError(f"LLM extraction response was not valid: {exc}\n---\n{raw}") from exc


def propose_extraction(
    home: Optional[Path],
    episode_id: str,
    llm_complete: Optional[LLMCompleteFn] = None,
    model: str = "",
    provider: str = "unknown",
    api_key: Optional[str] = None,
    ollama_base_url: Optional[str] = None,
    allow_sensitive: bool = False,
) -> tuple[DerivedRecord, ExtractionResult]:
    """Build the transcript, call the LLM, and parse its response.

    Never writes anything to disk. Returns the episode record (so callers
    don't need a second lookup) and the parsed proposal.
    """
    home = home or napmem_home()
    episode = derived_by_id(home, episode_id)
    if episode is None or episode.derived_type != DerivedKind.EPISODE:
        raise ValueError(f"no episode found for {episode_id!r}")

    if episode.classification in _BLOCKED_CLASSIFICATIONS and not allow_sensitive:
        raise SensitiveEpisodeError(
            f"episode {episode.derived_id} is classified {episode.classification.value}; "
            "extraction sends its content to an external LLM provider. Pass "
            "allow_sensitive=True (CLI: --allow-sensitive) to proceed anyway."
        )

    transcript = build_transcript(home, episode)
    complete = llm_complete or _default_llm_complete(model, provider, api_key, ollama_base_url)
    raw = complete(_SYSTEM_PROMPT, transcript)
    return episode, _parse_response(raw)


def write_extraction(
    home: Optional[Path],
    episode: DerivedRecord,
    proposal: ExtractionResult,
    derivation_tool: str,
) -> ExtractionWriteResult:
    """Write a parsed proposal as real ``node``/``relationship`` records.

    Relationship endpoints are resolved against the just-written nodes'
    ``local_id``s first, then against the episode's raw ``source_event_ids``.
    An endpoint matching neither means that relationship was a bad *proposal*,
    so it is skipped (reported in the returned
    :attr:`ExtractionWriteResult.skipped_relationships`) rather than allowed to
    abort the write of everything else -- every node and every resolvable edge
    still lands, because dropping a dangling edge beats losing the whole
    extraction. Nothing here silently disappears: the skipped proposals are
    returned to the caller to surface as a notice.
    """
    home = home or napmem_home()
    local_to_derived: dict[str, str] = {}
    written: list[DerivedRecord] = []
    skipped: list[ProposedRelationship] = []

    valid_event_ids = set(episode.source_event_ids)
    invalid_ids: list[str] = []
    skipped_nodes: list[ProposedNode] = []

    for node in proposal.nodes:
        if node.local_id in local_to_derived:
            # A reused local_id would silently rebind relationships to the wrong node.
            skipped_nodes.append(node)
            continue
        sources = list(dict.fromkeys(node.source_event_ids))  # de-dupe, keep order
        verified = [sid for sid in sources if sid in valid_event_ids]
        for sid in sources:
            if sid not in valid_event_ids and sid not in invalid_ids:
                invalid_ids.append(sid)
        if sources and not verified:
            # It claimed evidence and none of it exists in this episode.
            skipped_nodes.append(node)
            continue
        record = record_node(
            home,
            episode_id=episode.derived_id,
            node_type=node.node_type,
            content={"text": node.text},
            source_event_ids=verified,
            source_derived_ids=[episode.derived_id] if not verified else (),
            derivation_method="model",
            derivation_version="v1",
            derivation_tool=derivation_tool,
        )
        local_to_derived[node.local_id] = record.derived_id
        written.append(record)

    def _resolve(ref: str) -> Optional[tuple[str, EndpointKind]]:
        if ref in local_to_derived:
            return local_to_derived[ref], "derived"
        if ref in valid_event_ids:
            return ref, "event"
        return None

    for rel in proposal.relationships:
        from_resolved = _resolve(rel.from_ref)
        to_resolved = _resolve(rel.to_ref)
        if from_resolved is None or to_resolved is None:
            skipped.append(rel)
            continue
        from_id, from_kind = from_resolved
        to_id, to_kind = to_resolved
        record = record_relationship(
            home,
            from_id=from_id,
            from_kind=from_kind,
            to_id=to_id,
            to_kind=to_kind,
            relationship_type=rel.relationship_type,
            episode_id=episode.derived_id,
            reason=rel.reason,
            derivation_method="model",
            derivation_version="v1",
            derivation_tool=derivation_tool,
        )
        written.append(record)

    return ExtractionWriteResult(
        written=written,
        skipped_relationships=skipped,
        skipped_nodes=skipped_nodes,
        invalid_source_event_ids=invalid_ids,
    )


def run_extraction(
    home: Optional[Path],
    episode_id: str,
    llm_complete: Optional[LLMCompleteFn] = None,
    model: str = "",
    provider: str = "unknown",
    api_key: Optional[str] = None,
    ollama_base_url: Optional[str] = None,
    allow_sensitive: bool = False,
    dry_run: bool = False,
) -> tuple[ExtractionResult, ExtractionWriteResult]:
    """Propose, then (unless ``dry_run``) write.

    On a dry run the write result has empty ``written`` and no skips -- the
    caller prints the full proposal directly for a human to review, so there is
    nothing to skip report on.
    """
    home = home or napmem_home()
    episode, proposal = propose_extraction(
        home,
        episode_id,
        llm_complete=llm_complete,
        model=model,
        provider=provider,
        api_key=api_key,
        ollama_base_url=ollama_base_url,
        allow_sensitive=allow_sensitive,
    )
    if dry_run:
        return proposal, ExtractionWriteResult(written=[], skipped_relationships=[])
    result = write_extraction(home, episode, proposal, derivation_tool=model or "unknown")
    return proposal, result
