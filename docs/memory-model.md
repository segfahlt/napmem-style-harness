# Memory model: how AGENTS.md maps onto the code

AGENTS.md specifies four tiers (raw evidence, atomic records, topic tracks,
scoped profiles) and seven read-only agent tools. The code was built bottom-up
and uses different names. This is the mapping, with what exists and what doesn't
(checked 2026-11-16).

| AGENTS.md tier | In the code | Status |
|---|---|---|
| Raw evidence | `EventEnvelope` in `events/v1`, artifacts in `artifacts/v1` | Built, immutable, synced |
| Atomic memory records (facts, preferences, instructions, decisions, constraints) | `DerivedRecord` of kind `node` (`content.node_type` is open vocabulary: objective, constraint, observation, decision, outcome, ...) | Built; produced manually (`napmem nodes add`) or by model extraction (`napmem episodes extract`) |
| Topic tracks (long-running cross-session subjects) | Nothing. `episode` is per-session | **Not built** |
| Scoped profiles (user / repository / project) | Nothing | **Not built** |

## Reconciliation operations

| AGENTS.md operation | Today |
|---|---|
| Store | Yes: records are appended |
| Skip duplicate | No (no dedupe of equivalent records) |
| Update with additional evidence | No (records are frozen) |
| Merge | No |
| Supersede, preserving history | Yes: `supersedes` on a derived record; superseded records are hidden from search by default, never mutated |
| Contradict without picking a winner | Representable: a `contradicts` relationship record; nothing detects contradictions automatically |

Provenance is real: every node cites `source_event_ids`, and extraction now keeps
only ids that belong to the episode (`derived/extract.py`). Model output has
`derivation_method="model"` and is surfaced as a proposal to verify.

## Agent-facing tools (`napmem.memory.tools`, also MCP via `napmem memory serve`)

| AGENTS.md tool | Implemented as |
|---|---|
| `search_evidence` | `search_evidence` |
| `get_evidence` | `get_evidence` (also lists the records that cite the event) |
| `search_records` | `search_records` (derived records; nodes are the atomic records) |
| `get_records` | `get_records` (provenance, supersession, edges) |
| `list_topics` / `read_topic` | `list_episodes` / `read_episode` as the nearest equivalent until topic tracks exist |
| `report_memory_problem` | Not implemented (the tools are read-only; a report would be an annotation written through a separate, reviewable path) |
| (not in AGENTS.md) | `follow_relations`: walk `corrects` / `supersedes` / `contradicts` edges |

All tools are read-only, bounded, scrub their output, and hide `sensitive` /
`excluded` evidence and records (an episode containing any sensitive event is
withheld whole). Search is lexical; see ADR 0003 for why embeddings are deferred.

## Gaps this implies, in priority order

1. Topic tracks and scoped profiles (nothing to navigate beyond a session).
2. Manually marked episode boundaries (an episode is a whole session today).
3. Record reconciliation: dedupe, merge, update-with-evidence.
4. `report_memory_problem`, as a reviewable annotation.
