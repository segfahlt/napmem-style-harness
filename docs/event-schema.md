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

## Event types (Phase 1 subset)

```
session.started              tool.advertised          patch.rejected
session.ended                tool.invoked             patch.reverted
message.user                 tool.completed           command.outcome
message.assistant             tool.denied              user.correction
system_prompt.reference       tool.failed              user.rating
model.request_metadata        patch.proposed
                               patch.accepted
                               patch.edited
```

`command.outcome` carries `payload.category` in `{"command", "build",
"test", "lint"}`, assigned by a simple substring heuristic
(`napmem.adapters.base.classify_command_category`) shared across adapters.

Later phases add dataset-inclusion/memory-record concepts, but as of
`docs/episode-architecture.md` these live in the separate `DerivedRecord`
schema, not as new `EventType` values here -- raw capture stays untouched.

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

## Corrections are new events, never in-place mutation

`accept`/`reject`/`edit`/`correct`/`rate` (see `src/napmem/annotations.py`)
never read, let alone rewrite, an existing event's bytes. Each call appends
a brand-new envelope whose `references` list is `[target_event_id]`, with
`event_type` one of `patch.accepted`, `patch.rejected`, `patch.edited`,
`user.correction`, or `user.rating`. This is the direct implementation of
AGENTS.md's "corrections are new events referencing earlier events, never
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
AGENTS.md's "use migrations; never silently reinterpret old events").
Phase 1 has no migration tooling yet since there is only ever one schema
version so far -- this section will grow when that changes.
