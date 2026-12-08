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
| `derivation_method` | `"manual"` \| `"heuristic"` \| `"model"`. `manual` = CLI-driven, `heuristic` = the assembler, `model` = `napmem episodes extract` (see "Model-based extraction" below). |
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

Implemented:

- The full `DerivedRecord` schema, storage, and provenance machinery.
- The default one-session-to-one-episode assembly heuristic, plus the
  incremental "events since the last assembly" episodes that `chat` writes
  on exit (below).
- Model-based extraction (`napmem episodes extract`, below).
- CLI commands (`episodes assemble/show`, `nodes add`, `relate`) to
  **explicitly** record a node or relationship -- a working write path today
  for a human, or later, an automated enrichment step.
- Classification/training-eligibility inheritance from source events.

Explicitly deferred, consistent with the redesign doc's own "more advanced
automated semantic extraction can be deferred if needed":

- **Multi-machine sync** of the derived tree -- deliberately not done:
  `napmem sync` moves only raw events and artifacts (ADR 0003). Episodes and
  extractions can be regenerated on another machine; human-written derived
  records (memory records, record labels, manual nodes/relations) cannot and
  stay on the machine where they were made.
- **A graph store / relationship index** for faster relationship queries --
  revisit only if direct scanning proves too slow. (The memory-search FTS
  index does cover derived records for keyword search; `docs/memory-model.md`.)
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

## Model-based extraction (`napmem episodes extract`)

Source: `src/napmem/derived/extract.py`. Populates the derived layer without
hand-typing every `nodes add`/`relate` call: one LLM completion call over an
assembled episode's raw events, proposing `node`s and `relationship`s, which
are then written with `derivation_method="model"` and
`derivation_tool=<model name>` provenance -- reviewable and correctable
exactly like anything else in this layer, never treated as ground truth.

Split into two steps on purpose (`propose_extraction` / `write_extraction`,
combined by `run_extraction`):

- **Propose** never touches disk: builds a compact transcript of the
  episode's raw events (large `text/plain` artifact content included up to
  a size cap, truncated with an explicit note past it -- never silently
  expanded), sends it to the model with a system prompt describing the
  exact JSON contract (`node_type`/`relationship_type` vocabulary, ids to
  cite), and strictly parses the response (`ExtractionResult`, pydantic).
  Malformed output raises `ExtractionParseError` — no best-effort salvage.
- **Write** resolves each relationship's endpoints against the just-written
  nodes' `local_id`s first, then against the episode's raw
  `source_event_ids`. A relationship whose endpoint matches neither is a bad
  *proposal* (real models routinely invent or garble ids), so it is skipped
  and reported via `ExtractionWriteResult.skipped_relationships` rather than
  allowed to abort the write — every node and every resolvable edge still
  lands, because dropping one dangling edge beats throwing away the whole
  extraction. Not transactional: what has been written before a skipped edge
  stays on disk (consistent with the rest of the derived layer's append-only,
  fail-loud design — nothing here is ever rolled back or mutated, and
  malformed *output* still raises `ExtractionParseError`, only unresolvable
  relationship endpoints fail soft).

**Privacy gate.** Extraction sends an episode's content to an external LLM
provider -- a materially different exposure than local storage, which
nothing before this command has ever done with captured content. If the
episode's `classification` is `SENSITIVE` or `EXCLUDED`, extraction refuses
by default; `--allow-sensitive` overrides it explicitly.

**`--dry-run`** parses and prints the proposal without writing anything --
lets a human review (or decide not to trust the extraction at all) before
spending a write, directly serving the redesign doc's "objectives may
initially be inferred and later corrected."

Reuses `openhands.sdk.llm.LLM.completion()` (lazily imported, same
`napmem[openhands]` extra and import pattern as `demo-openhands`/`chat`)
rather than adding a second, independent LLM client dependency -- see
`src/napmem/derived/extract.py`'s module docstring for the full trade-off.
The LLM call itself is a pluggable `llm_complete` callable, so every test
of this pipeline runs against a stub, never a real API call.
`derived/extract.py` itself has no dependency on the profile system below
-- `episodes extract` resolves a profile in the CLI layer first, then passes
plain `model`/`provider`/`api_key` strings down.

`episode_id` defaults to the most recently assembled episode on this
device (`napmem.derived.query.latest_episode`) if omitted:

```bash
napmem episodes extract [<episode_id>] --profile-name mine [--allow-sensitive] [--dry-run]
```

## Named model profiles (`napmem profile`)

Source: `src/napmem/cli/profiles.py`. Reuses
`openhands.sdk.llm.llm_profile_store.LLMProfileStore` for persistence
(model, API key) at `~/.openhands/profiles/{name}.json` -- OpenHands' own
model-agnostic profile mechanism, not a parallel napmem config format.
`LLMProfileStore.save()` doesn't restrict the saved file's permissions
itself, so `save_profile` chmods it `0600` afterward as defense in depth
(same convention as `device.json`); it's still plaintext at rest, the same
local-trust posture the rest of napmem already documents in
`docs/privacy.md`, not a new gap.

A tiny napmem-side sidecar (`profiles.json` under `NAPMEM_HOME`, written via
the same atomic tmp-then-rename + `0600` pattern as `device.json`) holds
the metadata `LLMProfileStore` has no slot for: a `provider` label per
profile (auto-derived from the model string's `provider/model` prefix when
not given explicitly) and which profile is the persisted default. No
secrets live in the sidecar.

```bash
napmem profile save mine --model deepseek/deepseek-chat   # provider auto-derived
napmem profile use mine                                    # persisted default
napmem profile list
napmem profile delete mine
```

Every command that needs a model (`chat`, `demo-openhands`,
`episodes extract`) resolves the same way, in order: `--profile-name` ->
`--model` -> the persisted default profile -> a clear error naming both
ways to fix it.

## The interactive daily-driver (`napmem chat`)

Source: `src/napmem/adapters/openhands.py` (`TerminalEchoCallback`,
`CapturedSession`, `captured_conversation`'s `extra_callbacks`) and
`src/napmem/cli/main.py` (`chat` command). `napmem demo-openhands` is
deliberately single-turn and verification-only; `chat` is the actual
daily-driver -- a loop of `send_message`/`run()` (confirmed
synchronous/blocking against the installed `openhands-sdk`), with a
`TerminalEchoCallback` printing assistant answers live (tool calls, output and
reasoning go to the per-session activity log, `NAPMEM_HOME/activity/`, unless
`--activity off`),
appended alongside the existing capture callback via a purely additive
`extra_callbacks` parameter (so `demo-openhands`, which passes none, is
unaffected). Terminal-printing bugs are swallowed (logged at debug level),
never allowed to abort a live agent turn -- the mirror image of why raw
capture itself is fail-open.

`captured_conversation` yields a `CapturedSession` (conversation + recorder
+ session_id), not the bare conversation, so `chat` can record its own
additional events and knows its own `session_id` without having to mint and
thread one through manually.

**In-session model switching (`/profile <name>`).** `Agent` is frozen
(pydantic `frozen=True`) -- `agent.llm = x` isn't possible -- but
`Conversation.agent` is a plain, reassignable attribute. `/profile` swaps it
via `conversation.agent = conversation.agent.model_copy(update={"llm":
new_llm})`, the identical pattern the SDK's own internal ACP
model-switching code uses (confirmed by reading `openhands-sdk` v1.41.0's
source) -- not a documented public method for this case, though, so this is
a soft dependency on current SDK internals worth re-checking after any
`openhands-sdk` version bump. The switch is recorded as a
`model.request_metadata` capture event, same type as the one already
recorded at session start, so the raw stream reflects it. `/profiles` lists
saved profiles; `/help` lists in-session commands.

**Automatic assemble + extract on exit.** Unless `--incognito`, `chat`
assembles an episode when it ends (free, local, no reason to gate it). It
covers only the events added since the last assembly (a per-session cursor
in `NAPMEM_HOME/derived_assembly.json`), so each run of a resumed session
gets its own episode, and a run that added nothing skips assembly and
extraction. `napmem episodes assemble <session_id>` still builds one episode
over the whole session. Unless `--no-extract`, it then immediately runs
extraction against the last-active model/provider (tracked across any
`/profile` switches), writing directly rather than dry-run. If the episode
turns out `SENSITIVE`/`EXCLUDED`, the `SensitiveEpisodeError` is caught and
printed as a skip notice rather than failing the exit -- this is now an
*implicit* background action, so it fails soft; the explicit
`episodes extract` CLI command stays fail-loud, as documented above.
