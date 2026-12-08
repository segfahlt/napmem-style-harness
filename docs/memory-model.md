# Memory model: how Agents.md maps onto the code

Agents.md specifies four tiers (raw evidence, atomic records, topic tracks, scoped
profiles), reconciliation rules, and read-only agent tools. All three are now
implemented on top of the immutable derived layer. This page maps them and says what is
and is not covered (checked 2026-11-18).

| Agents.md tier | Implemented as | Where |
|---|---|---|
| Raw evidence | `EventEnvelope` in `events/v1`, artifacts in `artifacts/v1` | built; immutable; synced |
| Atomic memory records (facts, events, instructions, preferences, decisions, goals, constraints) | `DerivedRecord` nodes with `node_type` in those seven values, a **scope**, a statement kind (`explicit` / `inferred`), optional `key`, `topic` and validity window, and provenance (`source_event_ids`, required and checked to exist) | `napmem.memory.records`; `napmem memory remember` |
| Topic tracks | A topic is a tag on records; a track is a versioned, source-linked **timeline** of everything tagged with it across sessions and scopes, superseded history included | `topic_content` / `update_topic_track`; `napmem memory topics`, `topic` |
| Scoped profiles | A versioned, deterministic compilation of a scope's current facts/preferences/instructions/constraints/goals/decisions, with evidence ids and unresolved contradictions. Scopes: `user`, `repo:<owner>/<repo>`, `project:<name>` | `profile_content` / `build_profile`; `napmem memory profile` |

Model-based extraction (`napmem episodes extract`) still proposes episode *nodes*
(objectives, constraints, observations...). Turning those into scoped memory records is a
deliberate step: call `propose_record` (or `napmem memory remember`) with the node's
source events, so reconciliation and provenance checks apply.

## Reconciliation (`propose_record`)

Nothing is edited or deleted. "Update", "merge", "supersede" and "retire" each write a new
record whose `supersedes` points at the old one; the **current** set is the records nothing
supersedes. Old records stay on disk, byte for byte (tested).

| Agents.md operation | Behaviour |
|---|---|
| Store | No similar current record in the same scope and type: a new record |
| Skip duplicate | Same words (case/punctuation-insensitive), no new evidence: nothing written |
| Update with additional evidence | Same words with new evidence, or a stronger statement kind: new record, evidence unioned, supersedes the old |
| Merge | A near-duplicate (token Jaccard >= 0.85, no `key`): one new record with the longer wording and unioned evidence supersedes the old |
| Supersede, preserving history | Same `key`, different statement, and the candidate is explicit-over-inferred or newer at the same standing: supersedes the old |
| Contradict without silently choosing a winner | Same `key`, different statement, neither wins (an inference against an explicit statement; or an older candidate): **both stay current** and a `contradicts` relationship is recorded. `napmem memory contradictions` lists them; a human resolves one with `napmem memory retire` |

"Do not automatically convert one event into a stable preference": an *inferred* preference
needs evidence from at least two distinct sessions; with less it is stored as an `event`
(observation) and the result says so. An explicit statement from the user is accepted as it is.

Temporal validity: `valid_from` / `valid_until`; expired records are hidden unless asked for
(`--include-expired`).

## Agent-facing tools (`napmem.memory.tools`, also MCP via `napmem memory serve`)

All read-only, bounded, scrubbed, and they hide `sensitive`/`excluded` data (records inherit
classification from their source events).

| Agents.md tool | Implemented as |
|---|---|
| `search_evidence` / `get_evidence` | same names |
| `search_records` / `get_records` | same names (derived records, including memory records) |
| `list_topics` / `read_topic` | same names (topic tracks, computed on demand; nothing written) |
| (profiles) | `get_profile(scope)` |
| (records by scope/type) | `list_memory_records` |
| (walking edges) | `follow_relations` |
| (episodes) | `list_episodes` / `read_episode` |
| `report_memory_problem` | `napmem memory problems report` (a reviewable queue). **Deliberately not in the MCP server**, which never writes; a report only queues an entry and never changes or retires a record |

## Gaps that remain

1. **Manually marked episode boundaries.** Episodes are either a whole session
   (`episodes assemble`) or the events since the last assembly (written when `chat`
   exits cleanly); you cannot
   mark a boundary yourself.
2. **Automatic reconciliation from extraction.** Records come from `remember` / `propose_record`,
   not yet automatically from `episodes extract`.
3. **Semantic matching.** Duplicate and near-duplicate detection is lexical (normalised words,
   Jaccard). Paraphrases are not detected; embeddings are deferred (ADR 0003) until
   `napmem eval memory` shows they are needed.
4. **Contradiction detection** needs a shared `key`; two records about the same thing with different
   wording and no key are not recognised as conflicting.
5. **Cross-device:** records are derived data and are not synced (each device derives locally from
   the synced raw evidence), so two devices can hold different memory records until a sync design for
   derived data exists.
