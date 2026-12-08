# Storage and sync

Everything napmem stores lives under one local root directory, laid out
exactly as the object-store key layout in `Agents.md`, so that sync (further
below) is "read these directories and upload them", not a translation.

## Root directory

`~/.napmem` by default; override with `NAPMEM_HOME` (see
`src/napmem/config.py`). Tests always use an isolated `NAPMEM_HOME` (see
`tests/conftest.py`) so nothing ever touches a real `~/.napmem`.

```
~/.napmem/
  device.json                                                       # 0600
  events/v1/{device_id}/{yyyy}/{mm}/{dd}/{segment_id}.jsonl.part    # active segment
  events/v1/{device_id}/{yyyy}/{mm}/{dd}/{segment_id}.jsonl.zst     # closed, immutable
  events/v1/{device_id}/.write.lock
  events/v1/{device_id}/.active, .active.lock                       # live-recorder marker + liveness lock
  seq/{device_id}.state
  artifacts/v1/{sha256[:2]}/{sha256}
  capture.errors.log

  # derived data (never synced). Episodes/extractions can be regenerated from raw
  # events, but memory records, record labels and manual nodes/relations exist ONLY
  # here: back this directory up, never treat it as disposable.
  derived/v1/...                    seq/derived/...      derived_assembly.json
  index/v1/memory.sqlite            # memory-search FTS index (napmem memory index)

  # chat / config sidecars
  profiles.json  settings.json  mcp.json  sessions.json
  activity/{session_id}.log         # agent tool calls / output / reasoning
  openhands_state/                  # OpenHands' own conversation persistence (resume)

  # sync, datasets, training
  sync_policy.json  sync_remotes.json  sync/{remote}.json
  dataset_policy.json  datasets/v1/...
  models/v1/...  training/v1/jobs/...  training/v1/PAUSE
```

Model profiles themselves (including API keys) are **not** here: they live in
OpenHands' store, `~/.openhands/profiles/<name>.json` (see `setup.md`).

## Device identity (`device.json`)

Created on first run: `0700` directory, `0600` file, atomic tmp-then-rename
write. `device_id` is a plain random `uuid4()` -- deliberately **not**
derived from hostname, username, MAC address, or any other
sensitive/mutable machine attribute, per Agents.md. No ordering guarantees
are needed from it; that's what `seq` is for.

## Per-device sequence (`seq/{device_id}.state`)

A single fixed-width 20-digit zero-padded ASCII counter. Fixed width means
every update is an in-place `seek(0)` + write of the same byte count -- the
file's length never changes, so a crash mid-write can never leave a
truncated, ambiguous value on disk.

**Durability protocol**: the incremented value is fsync'd *before*
`next()` returns it. A crash between "value durable on disk" and "value
used for an event" can therefore produce a **gap** (a sequence number that
was persisted but never attached to an event) but never a **duplicate** or
a **regression**. This is a deliberate, documented tradeoff -- see
`tests/integration/test_crash_recovery.py` for the scenario proven end to
end. A corrupted/non-numeric state file raises `SequenceCorruptionError`
loudly; it is never silently treated as zero (which would produce
duplicate sequence numbers for already-recorded events).

## Write locking (`events/v1/{device_id}/.write.lock`)

A single OS-level advisory lock per device (`fcntl.flock` on Linux,
`msvcrt.locking` on Windows; `src/napmem/locking.py`), held for exactly
"allocate the next sequence number and append the resulting line to the
active segment" as one critical section -- the same pattern OpenHands's
own `EventLog` uses (confirmed in the PoC this plan is based on).

## Event segments (`events/v1/{device_id}/{yyyy}/{mm}/{dd}/`)

- **Active**: `{segment_id}.jsonl.part`, one JSON-encoded `EventEnvelope`
  per line, `segment_id` a ULID (so the filename itself is
  chronologically sortable). Dated by the local day it was opened in.
- **Rotation** triggers (checked before every append): size (default
  16 MB), age (default 1 hour, measured from the ULID's embedded
  timestamp), or a local-midnight day-boundary crossing -- segments never
  straddle a date bucket.
- **Finalization**: compress the `.part` with zstandard into
  `{segment_id}.jsonl.zst.tmp`, fsync, atomically rename to
  `{segment_id}.jsonl.zst`, then remove the `.part`. Once a segment is
  `.zst`, it is never touched again -- immutable, matching Agents.md's "no
  overwrite of an object with different bytes."
- **Crash recovery on open**: if a resumed `.part` has a truncated
  trailing line (a partial write from an unclean shutdown), that line is
  dropped -- corrupted bytes are never reinterpreted as data
  (`_fix_truncated_tail` in `store/segment_store.py`, itself using
  tmp-then-rename so the fix can't itself leave a half-written file).
  `recover_orphaned_segments()` additionally sweeps a device's whole tree
  for stale `.part` files an unclean shutdown left behind (e.g. from a
  previous day) and finalizes them; this runs automatically at
  `EventRecorder` startup and explicitly via `napmem doctor`.

### Imported segments

`napmem import` (see `docs/event-schema.md`, "Importing events from another
runtime") writes events captured on *another* device or runtime straight to
finalized `.jsonl.zst` segments under that source's own `device_id`
directory, bucketed by the UTC date of the batch's first event. There is no
`.part`, no `.active` marker and no sequence involvement: imported events
keep their original `(device_id, seq)`, and the local sequence counter is
untouched. Because a foreign device directory only ever contains finalized
segments, `recover_orphaned_segments` has nothing to sweep and an import can
never race a live recorder. `napmem sync pull` stores segments pulled from
object storage the same way.

## Artifact store (`artifacts/v1/{sha256[:2]}/{sha256}`)

Content-addressed, sha256-sharded (2-char prefix directory, matching
Agents.md's Phase 2 layout). `put(data, content_type) -> ArtifactRef` is
idempotent: if the target path already exists, the write is a no-op (the
content is provably identical, by construction of the path); otherwise
it's written to a temp file and atomically renamed into place, so a reader
can never observe a partial artifact. `get(sha256, verify=True)`
recomputes the hash on read and raises `ArtifactCorruptionError` on
mismatch.

Patch diffs, command stdout/stderr, system prompts, and raw tool results
always go through here rather than being inlined in an event's `payload`,
even when small -- see `docs/event-schema.md` for why.

## Operational log (`capture.errors.log`)

A shared, best-effort, append-only JSON-lines log for two kinds of
non-fatal capture-subsystem activity:

- `{"type": "capture_failure", "event_type": ..., "exception_type": ..., "exception_message": ...}`
  -- a swallowed exception from `EventRecorder.record()`'s fail-open path.
  Never contains payload content.
- `{"type": "redaction", "pattern": ..., "event_id": ...}` -- an audit
  trail entry for the secret scrubber (`docs/privacy.md`). Never contains
  the matched text itself.

Appending to this log itself never raises -- a logging failure must not
compound a capture failure (`napmem.config.append_capture_log`).

## Phase 2 sync

`napmem.sync` moves immutable objects between this home and an object store
(`napmem sync ...`; ADR 0003 records the decisions).

### Quick start

```bash
# a directory (e.g. a mounted drive) or an S3-compatible bucket; no credentials are stored
napmem sync remote add home --local-path /mnt/nas/napmem
napmem sync remote add r2 --bucket my-napmem --endpoint-url https://<account>.r2.cloudflarestorage.com --region auto
# nothing may leave the machine until you opt in (sensitive/excluded can never be allowed)
napmem sync policy allow-unclassified
napmem sync push --dry-run        # runs every check and the policy; uploads nothing
napmem sync push                  # finalizes quiet segments, then uploads what the policy allows
napmem sync pull                  # on another machine: verified, deduplicated
napmem sync status
```

S3 credentials come from the standard AWS environment/credential chain
(`AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`); install with `pip install 'napmem[s3]'`.

### Upload policy (`napmem.sync.policy`)

Fails closed: with no `sync_policy.json` nothing is allowed. A segment is
blocked if any event is not in an allowed classification, if any payload or
locally stored artifact still matches the *current* secret-scrubber patterns
(this catches content captured before a pattern existed), or if an artifact is
binary (cannot be scanned) and binary is not allowed. Block reasons name
patterns and event ids, never the matched text.

- `napmem.sync.object_store.ObjectStore` -- the narrow interface: create-only
  `put` (identical bytes = no-op, different bytes = `ObjectConflictError`, never
  an overwrite), `get`, `head` (size + sha256 when known), `list(prefix)`. Keys
  are validated (`validate_key`) because remote listings are untrusted.
- `napmem.sync.local_store.LocalObjectStore` -- a directory as the remote
  (atomic create-only publish via `os.link`).
- `napmem.sync.s3_store.S3ObjectStore` -- AWS S3 / Cloudflare R2 / MinIO via
  boto3. Create-only `put` uses `If-None-Match: *` (create-only on S3, documented
  atomic on R2); both backends pass the same contract suite
  (`tests/unit/test_object_store.py`).
- `napmem.sync.engine.push(home, store, gate, remote)` -- uploads this device's
  closed `.zst` segments and the artifacts they reference (artifacts first). The
  `gate` argument is required and has no default: a segment is uploaded only if
  the gate returns `allow`; a gate that raises blocks the segment. A segment
  counts as pushed only after the remote copy is confirmed (size + sha256).
  Active `.part` segments are never uploaded.
- `napmem.sync.engine.pull(home, store, remote)` -- for every other device's
  segment: key must match the exact layout, every event must belong to the
  device in the key, then the events go through `napmem.imports.import_lines`
  (hash/schema/conflict verification, all-or-nothing per segment, dedup by
  `event_id`). Artifacts are fetched and hash/size-checked; a segment is marked
  ingested only once its artifacts are resolved (a missing remote artifact is
  reported as withheld, not an error). A rejected segment is reported and
  retried on the next pull.
- State: `~/.napmem/sync/<remote>.json` records what was pushed/pulled. It is a
  cache; deleting it only causes redundant, idempotent work.

Known gaps: no manifests (`manifests/capture/v1/...`) yet -- discovery is by
listing; `pull` scans local events once per new segment (fine at personal
scale); the S3 adapter is tested against moto and was verified against live
Cloudflare R2 on 2026-11-17 (not AWS S3; see "Live R2 tests" below); artifacts are uploaded in a single PUT (no multipart). The CLI
finalizes a quiet device's stale `.part` before each push (a segment a live
recorder owns is left alone).

## Original Phase 2 requirements (`Agents.md`)

Per `Agents.md`'s "Immutable synchronization" requirements: each device
periodically uploads its closed `.zst` segments and referenced artifacts to
an S3-compatible object store behind a narrow storage-abstraction
interface; idempotent upload; content hashes verified before events are
marked durable; safe retry after interruption; no overwrite of an object
with different bytes; local retention until remote durability is
confirmed; deterministic union/dedup by `event_id` and content hash;
observable sync state/errors; and the ability to rebuild indexes/datasets
from durable raw objects alone. The pieces above cover all of these; the live
bucket verification was done against Cloudflare R2 (not AWS S3).

### Live R2 tests (opt-in)

The contract suite and the two-device round trip each have a live variant that is
skipped unless you point it at a real bucket. Use a throwaway bucket and
short-lived credentials, and delete both afterwards:

```bash
export NAPMEM_LIVE_R2_ENDPOINT=https://<account_id>.r2.cloudflarestorage.com
export NAPMEM_LIVE_R2_BUCKET=<throwaway-bucket>
export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=...   # R2 S3 credentials; env vars win over any ~/.aws profile
uv run pytest tests/unit/test_object_store.py -k r2-live
uv run pytest tests/integration/test_sync_two_devices.py::test_two_device_round_trip_over_live_r2
```

R2 S3 credentials: the access key id is the API token's id and the secret is the
SHA-256 hex of the token's value. A token scoped with "Workers R2 Storage Bucket
Item Write" on a single bucket is enough.
