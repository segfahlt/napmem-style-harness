# Episode and derived-data architecture

This document is the durable design record for the derived-data layer added
on top of Phase 1's raw capture (see `docs/architecture.md` for that layer,
which this one leaves entirely unchanged). It implements
`NapMemCaptureRedesign.md`'s request to preserve **structured experience** --
episodes, objectives, constraints, decisions, corrections, preferences, and
typed relationships between them -- rather than flat prompt/response logs.

## Motivation (context, not a dependency)

sophontic.ai is a small research outfit betting that reasoning ability comes
from a model's *internal geometry* rather than raw scale: trainable domain
specialists evaluated via paired canonical/perturbed items ("flip-rate" --
a model that answers the canonical item right and the perturbed one wrong
matched surface pattern, not causal structure). If that kind of bet plays
out, the data with real value is grounded causal structure: constraint →
decision → correction → outcome chains, preferred vs. rejected alternatives,
before/after fixes -- exactly what naturally produces contrastive and
counterfactual training pairs.

This is recorded here as rationale only. Per `NapMemCaptureRedesign.md`'s
explicit constraints, napmem has **zero code or schema dependency** on
Sophontic or any other research project or proprietary methodology. Nothing
in this design assumes Sophontic's approach is correct, final, or even
still active -- it just explains why "preserve causal structure, not just
transcripts" was worth the added complexity.

## Why a parallel tree instead of changing the raw schema

Raw capture (`EventEnvelope`, `docs/event-schema.md`) needed **no changes**.
The redesign doc's own architecture ("Raw Events → Episode Assembly →
Structured Interpretation → \[SFT / preference / contrastive / ... / future
formats\]") puts episodes, objectives, constraints, decisions, and
relationships in the *derived* stage, not the raw one. So:

```
Raw Events (existing, unchanged)         Derived Data (new)
events/v1/{device}/...            ┌──▶  derived/v1/{device}/...
  EventEnvelope, frozen,          │       DerivedRecord, frozen,
  schema_version=1                │       schema_version=1
                                   │
  read by  ───────────────────────┘
  (assembler / CLI-driven annotation, off the live-capture critical path)
```

This is purely additive: no migration of `events/v1`, no raw schema version
bump, and the derived tree is fully regenerable -- delete `derived/v1` and
rebuild it from raw events plus the artifact store. This satisfies the
redesign doc's storage philosophy directly: the canonical asset is raw
experience data; everything else (including this derived layer) is a
rebuildable derived product.

**Why not a graph database or a SQLite index.** Relationships and episodes
are still personal-scale volume, and the redesign doc explicitly says a
graph database is not automatically required just because relationships are
graph-shaped. The existing architecture's answer to "how do we query without
an index" is a direct segment scan (`sessions list/show`, `export`); that
answer extends unchanged to the derived tree (`napmem.derived.query`).
Revisit only if scan performance actually becomes a problem -- exactly the
standing precedent already set for the raw-event index question in
`docs/architecture.md`.

**Why not real RDF/a triple store.** The `relationship` record shape below
(`from_id`, `relationship_type`, `to_id`, plus `reason`) is already
triple-shaped, so adopting an actual RDF store now would buy nothing beyond
what the JSONL records already give, at the cost of a new dependency and
exactly the kind of graph-database-shaped over-engineering the redesign doc
warns against. IDs are stable ULIDs and `relationship_type`/`node_type` are
open vocabulary, so an RDF/Turtle/JSON-LD export is a small future *derived
view* (one mapping function) if it's ever needed -- not something the
storage engine has to commit to today.

## Three derived record kinds, one open-vocabulary schema

Rather than one dedicated record shape per redesign-doc concept (objective,
constraint, alternative, decision, action, outcome, preference...), there
are three kinds, so future vocabulary never needs a schema migration:

1. **`episode`** -- identity + membership: which raw `event_id`s (and, via
   `source_derived_ids`, other derived records) this episode was assembled
   from.
2. **`node`** -- one structured element: an objective, constraint,
   observation, alternative, decision, action reference, or outcome. The
   *kind* lives in `content["node_type"]`, an open string, not an enum
   variant.
3. **`relationship`** -- a typed edge between any two IDs (raw event or
   derived node/episode): `supports`, `contradicts`, `causes`, `depends_on`,
   `constrained_by`, `satisfies`, `violates`, `corrects`, `supersedes`,
   `derived_from`, `alternative_to`, `preferred_over`, `resulted_in`,
   `failed_because`, `verified_by`, or any future string in
   `content["relationship_type"]`. **Preferences and corrections are just
   relationships** -- `preferred_over` and `corrects` respectively -- there
   is no separate preference/correction record shape, since the raw
   `user.correction` event type already captures the raw signal and a
   relationship record links it to what it corrected and what replaced it.

`DerivedKind` (the enum of these three) is deliberately the *only* closed
vocabulary in the schema.

## The `DerivedRecord` envelope

Source of truth: `src/napmem/derived/record.py`. Mirrors `EventEnvelope`'s
discipline (frozen, `extra="forbid"`, ULID id, hashed, versioned) plus the
fields `NapMemCaptureRedesign.md` requires of every derived artifact:

| Field | Notes |
|---|---|
| `derived_id` | ULID. For an `episode` record, this value *is* the episode's identity -- there is no separate `episode_id` on the episode record itself. |
| `schema_version` | Currently `1`, independent of the raw envelope's `schema_version`. |
| `derived_type` | `episode` \| `node` \| `relationship`. |
| `episode_id` | The owning episode's `derived_id`. `None` for episode records themselves. |
| `device_id`, `seq`, `produced_at`, `source_harness` | Same identity/ordering discipline as raw events, but in the derived tree's own namespace (see below). `source_harness` is `"napmem-cli"` for CLI-driven entries. |
| `source_event_ids` | Raw provenance: which `EventEnvelope.event_id`s this record is grounded in. |
| `source_derived_ids` | Derived provenance: which other `DerivedRecord`s this one cites (e.g. a `relationship` pointing at two `node`s). |
| `derivation_method` | `"manual"` \| `"heuristic"` \| `"model"`. Phase 1 of this layer only exercises `manual` (CLI-driven) and `heuristic` (the default assembler); `"model"` is reserved for a future automated-extraction step, not implemented yet. |
| `derivation_version`, `derivation_tool` | Which heuristic/model produced this, and what version -- so regenerating derived data is traceable. |
| `content` | Small structured payload. For `node`: `{"node_type": ..., ...}`. For `relationship`: `{"relationship_type": ..., "from_id": ..., "from_kind": ..., "to_id": ..., "to_kind": ..., "reason": ...}`. For `episode`: `{"session_ids": [...], "note": ...}`. |
| `artifact_ref` | Large content, same content-addressed store as raw events (rare for derived records). |
| `classification`, `training_eligible` | Same enums as `EventEnvelope`. Default to the **most restrictive** value among the record's `source_event_ids` (see below), never silently "clean." |
| `supersedes` | `derived_id` of a prior record this one replaces. Never mutate a derived record in place -- a corrected derivation is a new record. |
| `integrity_hash` | Identical recipe to `EventEnvelope` (`docs/event-schema.md`) -- one auditor, one implementation, for both raw and derived records. |

### Classification inheritance, not laundering

`napmem.derived.recorder._inherit_from_events` looks up a derived record's
`source_event_ids` and computes the most restrictive `classification` /
`training_eligible` among them (`EXCLUDED` > `SENSITIVE` > `UNCLASSIFIED`;
`INELIGIBLE` > `UNKNOWN` > `ELIGIBLE`), used as the default unless the caller
passes an explicit override. This prevents derivation from ever turning
sensitive raw content into an apparently "clean" derived record just because
nobody classified the derived record itself. An explicit override is still
respected (e.g. a human reviewing and downgrading a false positive).

## Storage layout

```
~/.napmem/
  derived/v1/{device_id}/{yyyy}/{mm}/{dd}/{segment_id}.jsonl.part   # active
  derived/v1/{device_id}/{yyyy}/{mm}/{dd}/{segment_id}.jsonl.zst    # closed
  derived/v1/{device_id}/.write.lock
  seq/derived/{device_id}.state
```

Reuses `napmem.store.segment_store.SegmentStore` unchanged -- it already
takes its root directory as a parameter, so the derived tree just points it
at `napmem.config.derived_root()` instead of `events_root()`. Same rotation,
crash recovery, and immutability guarantees as raw segments.

**Deliberately separate write lock and sequence namespace** from raw events
(`derived_seq_root()` → `seq/derived/{device_id}.state`, vs. raw's
`seq/{device_id}.state`). This means a derivation step -- today, an explicit
CLI command; potentially slow in the future, e.g. a model-based enrichment
pass -- can never contend for the lock a live agent session needs for raw
capture, directly satisfying the redesign doc's "capture raw event quickly,
persist, do expensive enrichment off the critical path."

## Write path: fail-loud, not fail-open

`napmem.recorder.EventRecorder` is fail-open because it runs inside a live,
synchronous harness callback -- a capture bug must never break the user's
session. Every derived-record write (`napmem.derived.recorder`) is instead
an explicit, interactive action (a CLI command, or a human/tool annotating a
node or relationship), the same category as `napmem.annotations.annotate`,
which already does not swallow exceptions. If a derived write fails, the
caller sees it.

## Episode assembly: one heuristic now, explicitly pluggable later

Per the redesign doc ("Do not assume one chat turn equals one episode..
favor the smallest architecture that preserves future optionality"),
`napmem.derived.assembler.assemble_episode_from_session` ships exactly one
default heuristic: **every raw event in a `session_id` becomes one
episode**. It is a plain function, not baked into the schema -- `episode`
records reference raw events by `event_id`, not by `session_id`, so a
smarter future assembler (splitting a long session into multiple episodes,
or merging several sessions into one) produces the identical record shape
through a different function, never a migration.

## What's implemented now vs. deferred

Implemented (this pass):

- The full `DerivedRecord` schema, storage, and provenance machinery.
- The default one-session-to-one-episode assembly heuristic.
- CLI commands (`episodes assemble/show`, `nodes add`, `relate`) to
  **explicitly** record a node or relationship -- a working write path today
  for a human, or later, an automated enrichment step.
- Classification/training-eligibility inheritance from source events.

Explicitly deferred, consistent with the redesign doc's own "more advanced
automated semantic extraction can be deferred if needed":

- **Automated model-based extraction** of objectives/constraints/alternatives
  from raw events. `derivation_method="model"` exists in the schema so this
  can be added later without another migration, but no extraction pipeline
  is implemented now.
- **Multi-machine sync** of the derived tree -- rides on Phase 2's existing
  sync plan for raw events (same key-layout philosophy), no new design
  needed.
- **A local index / SQLite / graph store** for faster relationship queries
  -- revisit only if direct scanning proves too slow in practice.
- **Counterfactual generation** itself -- the redesign doc is explicit that
  the capture system must not aggressively invent counterfactuals; this
  layer only preserves the structure (corrected assumptions, accepted vs.
  rejected alternatives, before/after fixes) that a later, separate
  dataset-generation process could use to construct them safely.
- **Any Sophontic-specific (or other vendor-specific) export format** --
  not implemented, and not planned as part of this layer; see "Motivation"
  above.

## CLI

```bash
napmem episodes assemble <session_id>          # default heuristic
napmem episodes show <episode_id>               # prints membership + nodes/relationships

napmem nodes add --episode <episode_id> --type constraint --content "..." \
  [--source-event <event_id> ...]

napmem relate <from_id> <to_id> --type constrained_by --reason "..." \
  [--from-kind derived|event] [--to-kind derived|event] [--episode <episode_id>]
```
