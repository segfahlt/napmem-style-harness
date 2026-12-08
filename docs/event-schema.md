# Event schema

This document describes the canonical capture event envelope, its field
semantics, versioning policy, and the integrity-hash recipe -- reproducible
independently of napmem's own code, by design. The Python source of truth
is `src/napmem/events/envelope.py`.

This schema covers **raw** events only. `docs/episode-architecture.md`
describes the separate, parallel `DerivedRecord` schema (episodes, nodes,
relationships) built on top of these events -- it reuses this same
integrity-hash recipe, but is otherwise a distinct envelope with its own
`schema_version` namespace.

## The envelope

Every event napmem writes, regardless of which harness adapter produced it,
is one JSON object with exactly these fields (`extra="forbid"` -- no
undeclared fields are ever accepted):

| Field | Type | Notes |
|---|---|---|
| `event_id` | string (ULID) | Globally unique. Generated via `python-ulid`. |
| `schema_version` | int | Currently `1`. See "Versioning" below. |
| `event_type` | string enum | See "Event types" below. |
| `device_id` | string (UUIDv4) | This installation's persistent identity. Not derived from hostname/MAC/username. |
| `session_id` | string (ULID) | Groups events into a session/conversation. |
| `seq` | int | Per-device monotonic counter. See `docs/storage-and-sync.md`. |
| `observed_at` | datetime, tz-aware | Local observed time. Never relied on alone for ordering -- see `seq`. |
| `source_harness` | string | e.g. `"openhands"`, `"napmem-cli"` (for annotation events). |
| `source_harness_version` | string \| null | Harness/SDK version, when known. |
| `parent_event_id` | string \| null | Harness-native causal link (e.g. an `ActionEvent`'s originating `MessageEvent`). |
| `references` | list[string] | Used by annotations: `[target_event_id]`. Empty for ordinary captured events. |
| `payload` | object | Small, structured data only. Large content goes through `artifact_ref` instead (see below). |
| `artifact_ref` | object \| null | `{sha256, size, content_type}` -- a reference into the content-addressed artifact store. |
| `classification` | string enum | `unclassified` (default) \| `sensitive` \| `excluded`. |
| `training_eligible` | string enum | `unknown` (default) \| `eligible` \| `ineligible`. |
| `integrity_hash` | string (hex sha256) | See "Integrity hash recipe" below. |

The envelope is **frozen** (immutable) once constructed. Corrections are
never in-place edits -- see "Corrections are new events" below.

### Why large content never lives in `payload`

Patch diffs, command stdout/stderr, system prompts, and raw tool results
always go through the content-addressed artifact store
(`docs/storage-and-sync.md`) via `artifact_ref`, even when small. This keeps
segments lean and greppable, and gets free deduplication -- e.g. an
identical system-prompt string across many sessions collapses to one
artifact on disk.

## Event types

The authoritative list is `EventType` in `src/napmem/events/envelope.py`.

```
session.started              tool.advertised          patch.rejected
session.ended                tool.invoked             patch.reverted
message.user                 tool.completed           command.outcome
message.assistant            tool.denied              user.correction
system_prompt.reference      tool.failed              user.rating
model.request_metadata       patch.proposed           mode.switch
                             patch.accepted
                             patch.edited
```

Plus the decision and memory events (`decision.made`, `decision.labeled`,
`memory.recalled`, `memory.retained`, below) and the data-governance events
(`data.invalidated`, `data.eligibility_set`, `data.revoked`, `eval.pinned`,
further below).

`mode.switch` is recorded when `/mode` changes the chat's stance
(`docs/modes.md`); payload `{"mode": <new>, "previous": <old>}`.

`command.outcome` carries `payload.category` in `{"command", "build",
"test", "lint"}`, assigned by a simple substring heuristic
(`napmem.adapters.base.classify_command_category`) shared across adapters.

Episodes, nodes, relationships and memory records live in the separate
`DerivedRecord` schema (`docs/episode-architecture.md`), not as `EventType`
values here. Dataset governance, by contrast, *is* recorded as raw annotation
events (the data-governance types below), so it syncs along with the raw
events (derived data is never synced; ADR 0003).

## Data-governance events

Four additive annotation types (`schema_version` stays 1) change what may be *done* with
captured data without touching the immutable raw events: `data.invalidated`,
`data.eligibility_set`, `data.revoked` and `eval.pinned`. Payloads, semantics (restrictive
wins, opt-in eligibility, revocation by id) and the CLI are in `docs/dataset-contract.md`.

## Decision and memory events

Four additive event types support the memory -> decision -> action -> outcome ->
evidence loop (a runtime asks a decision model what to do, optionally recalls
long-term memory, acts, and records all of it). They are *additive*:
`schema_version` stays `1` because no existing event changes meaning.

The envelope does not validate `payload` shape; the tables below are the
convention emitters follow and evaluators rely on. **No floats anywhere:**
confidence is basis points (`0..10000`), latency is milliseconds, cost is
micro-USD, so every value hashes identically in every language.

### `decision.made`

One per decision *per provider asked* (a shadow run records the shadowed
provider and the policy that was actually applied as separate events).

| Field | Type | Notes |
|---|---|---|
| `decision_id` | string (ULID) | Identity of this decision. |
| `turn_id` | string (ULID) | The turn it was made for; also on the turn's other events. |
| `decision_type` | string | e.g. `memory_gate`. |
| `decision_schema_version` | int | Version of the decision's output schema. |
| `provider`, `model` | string | e.g. `snap` / `subq-snap-preview`, `deterministic` / `baseline-v1`. |
| `mode` | `"shadow"` \| `"active"` \| `"baseline"` | Whether it controlled the turn. |
| `status` | `"ok"` \| `"timeout"` \| `"error"` \| `"low_confidence"` | |
| `decision` | object \| null | The structured answer, per `decision_type`. |
| `confidence_bp` | int \| null | `0..10000`. |
| `alternatives` | list | Other answers/options with their weight, if the provider gives them. |
| `latency_ms`, `input_tokens`, `cost_micro_usd` | int \| null | |
| `applied` | bool | True iff this decision actually drove behaviour. |
| `fallback_used` | string \| null | e.g. `deterministic` when a provider failed. |
| `input_context_ref` | sha256 \| null | Artifact holding the exact context the provider saw. |

### `decision.labeled`

A human's ground-truth label for a `decision.made`, written by
`napmem label` (or a UI). An annotation: `references = [decision event_id]`.

| Field | Type | Notes |
|---|---|---|
| `target_event_id` | string | The decision being labelled. |
| `expected_decision` | object | What the human would have decided, same shape as `decision`. |
| `label_source` | `"cli"` \| `"ui"` | |
| `note` | string (optional) | |

### `memory.recalled`

| Field | Type | Notes |
|---|---|---|
| `turn_id`, `bank_id`, `budget` | string | |
| `status` | `"ok"` \| `"timeout"` \| `"error"` | |
| `latency_ms`, `result_count` | int | |
| `result_ids` | list[string] | Provider memory ids returned. |
| `used` | bool | Whether the results were actually injected into the prompt. A speculative recall that the gate said to skip is recorded with `used: false`. |
| `query_ref`, `results_ref` | sha256 \| null | Artifacts for the query text / full results. |

### `memory.retained`

| Field | Type | Notes |
|---|---|---|
| `turn_id`, `bank_id`, `document_id` | string | `document_id` is the NapMem `session_id` (stable, so a growing conversation upserts). |
| `update_mode` | `"replace"` \| `"append"` | |
| `source_event_ids` | list[string] | The raw events whose content was retained -- the provenance link from a recalled memory back to evidence. |
| `status` | `"submitted"` \| `"error"` \| `"skipped"` | |
| `operation_id` | string \| null | Async operation handle, if any. |

## Integrity hash recipe

```python
import hashlib, json

def integrity_hash(fields_minus_hash: dict) -> str:
    canonical = json.dumps(
        fields_minus_hash,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
```

Where `fields_minus_hash` is the envelope's field dict in **JSON mode**
(i.e. what you get from parsing the raw JSON line straight off disk, or
equivalently pydantic's `model_dump(mode="json")`) with the
`integrity_hash` key itself removed. `default=str` is a defensive fallback
for any value JSON-mode dumping didn't already reduce to a native JSON
type (it should not normally be exercised, since `model_dump(mode="json")`
already turns enums into their string values and datetimes into ISO 8601
strings).

This is deliberately reproducible from the raw on-disk JSON alone, without
importing napmem -- any consumer (a dataset compiler, an external auditor,
a re-implementation in another language) can independently verify an
event's integrity. `EventEnvelope.verify_integrity()` in
`src/napmem/events/envelope.py` is the reference implementation, and
`tests/unit/test_envelope.py::test_integrity_hash_recipe_is_reproducible_externally`
proves the two produce identical results by round-tripping through plain
`json.loads` and reimplementing the recipe from scratch.

## Canonicalization rules for emitters in other languages

`napmem import` accepts events produced by non-Python runtimes (the first is
CFPairAgent's TypeScript Worker). The hash is computed over Python's
`json.dumps(..., sort_keys=True, separators=(",", ":"))` with its default
`ensure_ascii=True`, of the pydantic *JSON-mode* dump -- so an emitter must
reproduce all of the following byte-for-byte. Each rule exists because a
default in another language differs; each is pinned by a vector in
`tests/fixtures/contract/hash_vectors.json`.

1. **Timestamps** (`observed_at`): UTC with `Z`; `YYYY-MM-DDTHH:MM:SS.ffffffZ`
   with exactly six fractional digits, **or no fractional part at all when it
   is zero**. JavaScript's `toISOString()` (always `.mmmZ`) is therefore wrong
   in both cases.
2. **Strings:** every code point above U+007F is written as `\uXXXX` (lowercase
   hex); astral characters as a UTF-16 surrogate pair (`\ud83d\ude00`). ASCII
   control characters use the short escapes (`\n \t \r \b \f`), others
   `\u00XX`; `"`, `\` are escaped; DEL (U+007F) is `\u007f`; `/` is written raw. In short:
   anything outside U+0020..U+007E is escaped, except that `"` and `\` get their own escapes.
3. **Key order:** object keys sort by Unicode **code point**. This differs from
   JavaScript's default sort (UTF-16 code units), which puts astral characters
   before U+E000..U+FFFF.
4. **No floats.** Integers print without a fraction; Python prints `1.0` as
   `1.0` while most other languages print `1`. Emitters use integer units
   (basis points, milliseconds, micro-USD).
5. **Closed field set:** exactly the envelope fields (`extra="forbid"`), all
   present, absent optionals as `null`; only event types NapMem knows.
6. **Scrubbing** happens *before* hashing and must match the scrubber (see
   `tests/fixtures/contract/scrubber_vectors.json`, which also records the
   current over-redaction of 40-hex strings such as git SHAs).

`napmem.contract_vectors` generates the fixtures; a unit test fails if the
committed files drift from the code, so any change to canonicalization or the
scrubber is a visible contract change:

```
python -m napmem.contract_vectors tests/fixtures/contract
```

## Importing events from another runtime

`napmem import <bundle.jsonl>` verifies and stores events captured elsewhere.
The bundle is exactly the shape `napmem export --include-artifacts` writes: one
envelope per line, plus optional `artifact_content` (UTF-8 text) or
`artifact_content_base64`.

* **All-or-nothing.** Every line is verified before anything is written; any
  problem rejects the whole batch (exit code 1, nothing written).
* **Two independent hash checks.** The recipe recomputed from the raw JSON dict
  (reproducible without this package), *and* the validated envelope's canonical
  re-serialization -- the form `verify_integrity()` re-checks on every later
  read. An event that only passes the first is rejected as "not in canonical
  form" (typically a timestamp or number formatting divergence).
* **Closed schema.** Unknown event types, extra fields, and unsupported
  `schema_version` are rejected even when the hash is internally consistent.
* **Idempotent.** Events already present (same `event_id` and hash) are
  skipped. The same `event_id` with different content is a conflict and
  rejects the batch.
* **Own device refused.** Events carrying *this installation's* `device_id`
  that are not already in the local log are refused unless
  `--allow-own-device` (restore-from-backup); that would otherwise let a
  bundle inject history into our own sequence space.
* **Stored as immutable `.zst` segments** under the *source* `device_id`;
  never a `.part`, so an import cannot race a live recorder. Nothing is
  scrubbed or rewritten (that would change the hash). `device.json` is not
  created.
* **Artifacts** are checked against `artifact_ref.sha256` and `size` before
  being stored. A referenced artifact that is neither in the bundle nor local
  is a *warning*, not an error: sources may legitimately withhold content
  (e.g. GitHub file bytes).

## Corrections are new events, never in-place mutation

`accept`/`reject`/`edit`/`correct`/`rate` (see `src/napmem/annotations.py`)
never read, let alone rewrite, an existing event's bytes. Each call appends
a brand-new envelope whose `references` list is `[target_event_id]`, with
`event_type` one of `patch.accepted`, `patch.rejected`, `patch.edited`,
`user.correction`, `user.rating`, or (for decisions) `decision.labeled`. This is the direct implementation of
Agents.md's "corrections are new events referencing earlier events, never
in-place mutation."

Each annotation call mints its own fresh, one-shot `session_id` -- an
annotation isn't part of the original capture session, and there's no
requirement to track which original session an annotated event came from
(a deliberate simplification: `references` is enough to reconstruct that
relationship if ever needed).

## Versioning

`schema_version` is currently `1`. Backward-incompatible changes to the
envelope shape bump this field; nothing in napmem is permitted to silently
reinterpret an old-version event under a new schema's assumptions (per
Agents.md's "use migrations; never silently reinterpret old events").
Phase 1 has no migration tooling yet since there is only ever one schema
version so far -- this section will grow when that changes.
