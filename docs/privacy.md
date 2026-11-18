# Privacy and secret handling

AGENTS.md treats capture as a security-sensitive subsystem: it observes
repositories, terminals, prompts, and possibly sensitive information. This
document covers what Phase 1 actually implements today, and is explicit
about what it does not yet do.

## Incognito mode

`EventRecorder(incognito=True)` (wired up via `napmem demo-openhands
--incognito`, and any future daily-driver wrapper) is a visible,
easy-to-invoke mode that performs **no durable capture at all**:

- `SegmentStore`, `DeviceSequence`, and `ArtifactStore` are never even
  constructed.
- `record()` short-circuits to `None` before any of `events/`,
  `artifacts/`, or `seq/` is touched.
- Verified directly: `tests/integration/test_incognito.py` snapshots the
  entire `NAPMEM_HOME` directory tree (path -> bytes) before and after an
  incognito session that calls `record()` several times with realistic
  payloads, and asserts the snapshots are byte-for-byte identical.

**One deliberate exception**: `device.json` (the persistent `device_id`)
*is* still written on a cold `NAPMEM_HOME` even in incognito mode. This is
install-identity metadata about the machine, not captured interaction
content -- it contains no session data, no prompts, no code, nothing
observed during use. Everything that actually reflects what happened
during a session (`events/`, `artifacts/`) stays untouched.

## Basic secret scrubbing (`src/napmem/events/scrubber.py`)

**Decided scope for Phase 1**: a lightweight, regex-based scrubber, applied
to every string field in an event's `payload` and to `large_payload` bytes
(decoded as UTF-8 where possible) **before either touches disk** -- segment
or artifact store. This is cheap, local insurance for local-first capture
that will eventually get synchronized off the device (Phase 2), not a
substitute for the real classification/redaction work that belongs to
Phase 3's dataset compiler.

Patterns currently recognized:

- AWS access key IDs (`AKIA`/`ASIA` + 16 chars) and a generic 40-char
  base64-alphabet run (AWS-style secret access keys).
- OpenAI-style secret keys (`sk-...`).
- GitHub tokens (`ghp_`/`gho_`/`ghu_`/`ghs_`/`ghr_...`).
- Bearer tokens (`Bearer <token>`, case-insensitive).
- PEM private-key blocks (`-----BEGIN ... PRIVATE KEY----- ... -----END
  ... PRIVATE KEY-----`).

A match is replaced with a fixed `[REDACTED:<pattern-name>]` marker.
**Binary `large_payload` bytes that don't decode as UTF-8 are passed
through unscrubbed** -- scanning arbitrary binary for text patterns risks
corrupting it, so Phase 1 only covers the common text case (patches,
command output, prompts, logs), not a general binary redactor.

### Known over-redaction: 40-character runs

The `aws_secret_access_key` pattern matches *any* standalone 40-character run
of `[A-Za-z0-9/+=]`. That includes 40-hex **git commit SHAs**, so
`commit 0123456789abcdef0123456789abcdef01234567` is captured as
`commit [REDACTED:aws_secret_access_key]`. This is the current, tested
behaviour (it is pinned in `tests/fixtures/contract/scrubber_vectors.json` as
`KNOWN-OVER-REDACTION-git-sha` so ports reproduce it exactly). The cost is
lost commit references in captured tool output; tightening the pattern is a
deliberate contract change (regenerate the fixtures, update every emitter).

### Imports are not re-scrubbed

`napmem import` stores events exactly as verified -- scrubbing on the way in
would change the content and so the hash. Redaction is the *emitter's*
responsibility and must happen before hashing (scrubber vectors define the
expected behaviour). An imported event is therefore only as clean as its
source made it.

### Redaction is itself audited

Every redaction appends a line to `capture.errors.log`:

```json
{"type": "redaction", "pattern": "aws_access_key_id", "event_id": "..."}
```

Only the pattern name and the `event_id` it occurred in -- **never the
matched text** -- so the audit trail can prove scrubbing happened (and how
often, and where) without itself becoming a secret-leak vector.

## Fail-open capture vs. fail-closed annotation

`EventRecorder.record()` (the live-session capture path) swallows any
internal exception and logs only the exception type/message plus the
event type -- never payload content -- to `capture.errors.log`. This is a
deliberate safety property: a bug in capture must never abort or corrupt
the user's actual work.

`annotations.annotate()` (accept/reject/edit/correct/rate) is the opposite
on purpose: it does **not** swallow exceptions. A human explicitly asked
for that annotation to be durable and is waiting on the CLI call; silently
dropping it would violate AGENTS.md's "Capture failures must fail closed
for remote upload and training eligibility" in spirit -- an annotation is
exactly the kind of signal that should never be silently lost.

## Classification and training eligibility

Every `EventEnvelope` carries `classification` (`unclassified` (default) |
`sensitive` | `excluded`) and `training_eligible` (`unknown` (default) |
`eligible` | `ineligible`). Phase 1 sets sensible defaults and threads the
fields through the schema, storage layer, and CLI/export path -- but does
**not** yet implement policy logic that automatically classifies events or
decides eligibility (e.g. based on provider terms of service, repository
sensitivity, or file-path exclusion rules). That enforcement work belongs
to Phase 3's dataset compiler, per AGENTS.md: "Never train on events
marked excluded, unknown-license, sensitive, or ineligible" -- note that
`training_eligible` defaults to `unknown`, and the compiler is required to
treat `unknown` the same as `excluded`, not as an implicit yes.

**Update:** the dataset compiler now exists (`docs/dataset-contract.md`) and enforces
this: unknown is excluded, eligibility is opt-in, restrictive signals always win,
configurable exclusions (paths, file types, repositories, tools, harnesses, sessions) are in
the dataset policy, model output needs an allowed provider, and deletion/invalidation are
honoured (`napmem data invalidate`). It is a *second* classification gate, applied again
before compilation, on top of the upload gate in `docs/storage-and-sync.md`.

## What Phase 1 does not implement yet

Being explicit about gaps, per AGENTS.md's "Requirements" list under
"Privacy and Secret Handling":

- **Configurable excluded paths/repositories/file types/tools/sessions** --
  not implemented. Today the only exclusion mechanism is incognito mode
  (all-or-nothing for a session) or the basic scrubber (pattern-based,
  not path-based).
- **No upload of repository contents by default** -- trivially true today
  since there is no upload of anything at all yet (Phase 2).
  `command.outcome`/`tool.completed` payloads/artifacts do capture tool
  arguments and results as observed, per AGENTS.md's capture-schema
  requirement ("Tool arguments and sanitized results") -- "sanitized" here
  currently means "passed through the basic scrubber," not full
  redaction.
- **Encryption in transit and at rest** -- not applicable yet (no
  transit); at-rest encryption of the local `~/.napmem` tree is not
  implemented (relies on filesystem/OS-level protections plus the `0600`/
  `0700` permission bits on `device.json` and its parent directory).
- **Deletion / cryptographic or physical invalidation workflows** -- not
  implemented. `annotations.annotate()` provides the append-only
  "supersede/correct" mechanism, but there is no delete-and-purge tooling
  yet.
- **Full data classification before synchronization/training** -- Phase
  3's job, as above.
