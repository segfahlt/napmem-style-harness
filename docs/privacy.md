# Privacy and secret handling

`Agents.md` treats capture as a security-sensitive subsystem: it observes
repositories, terminals, prompts, and possibly sensitive information. This
document covers what is implemented today, and is explicit about what is
not.

## Incognito mode

`EventRecorder(incognito=True)` (wired up via `napmem chat --incognito`,
`nsh --incognito` and `napmem demo-openhands --incognito`) is a visible,
easy-to-invoke mode that performs **no durable capture at all**:

- `SegmentStore`, `DeviceSequence`, and `ArtifactStore` are never even
  constructed.
- `record()` short-circuits to `None` before any of `events/`,
  `artifacts/`, or `seq/` is touched.
- Verified directly: `tests/integration/test_incognito.py` snapshots the
  entire `NAPMEM_HOME` directory tree (path -> bytes) before and after an
  incognito session that calls `record()` several times with realistic
  payloads, and asserts the snapshots are byte-for-byte identical.
- An incognito `chat` also writes no activity log and assembles/extracts
  no episode.
- **Caveat (not yet fixed):** an incognito `chat` still hands OpenHands its
  normal persistence directory (`NAPMEM_HOME/openhands_state`,
  `cli/main.py`) and still records a resume entry in `sessions.json`. So
  napmem's capture stores stay untouched, but OpenHands' own copy of the
  conversation can still be written to disk, and a later normal `chat` in
  the same workspace can offer to resume (or, with `/settings resume auto`,
  silently resume) the incognito conversation. Also, `/train on` grading does
  not check incognito, so grading in an incognito session that resumed a
  captured one writes a rating event. Treat incognito as "not captured for
  napmem", not as "nothing written".

**One deliberate exception**: `device.json` (the persistent `device_id`)
*is* still written on a cold `NAPMEM_HOME` even in incognito mode. This is
install-identity metadata about the machine, not captured interaction
content -- it contains no session data, no prompts, no code, nothing
observed during use. Everything that actually reflects what happened
during a session (`events/`, `artifacts/`) stays untouched.

## Basic secret scrubbing (`src/napmem/events/scrubber.py`)

**Scope**: a lightweight, regex-based scrubber, applied
to every string field in an event's `payload` and to `large_payload` bytes
(decoded as UTF-8 where possible) **before either touches disk** -- segment
or artifact store. This is cheap, local insurance for local-first capture
that can be synchronized off the device (`napmem sync`), not a substitute
for the classification gates in the sync upload policy and the dataset
compiler.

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
dropping it would violate `Agents.md`'s "Capture failures must fail closed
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
to Phase 3's dataset compiler, per `Agents.md`: "Never train on events
marked excluded, unknown-license, sensitive, or ineligible" -- note that
`training_eligible` defaults to `unknown`, and the compiler is required to
treat `unknown` the same as `excluded`, not as an implicit yes.

**Update:** the dataset compiler now exists (`docs/dataset-contract.md`) and enforces
this: unknown is excluded, eligibility is opt-in, restrictive signals always win,
configurable exclusions (paths, file types, repositories, tools, harnesses, sessions) are in
the dataset policy, model output needs an allowed provider, and deletion/invalidation are
honoured (`napmem data invalidate`). It is a *second* classification gate, applied again
before compilation, on top of the upload gate in `docs/storage-and-sync.md`.

## What is not implemented

- **Physical deletion / purge.** `napmem data invalidate` (and `revoke`,
  `eligibility`) record a governance event that keeps data out of uploads and
  datasets, but nothing is erased: raw events are append-only and stay on
  disk. There is no delete-and-purge tooling.
- **At-rest encryption** of the local `~/.napmem` tree. It relies on
  filesystem/OS protections: the `0600`/`0700` permission bits on Linux, and
  on Windows only the ACLs of your user profile (mode bits do nothing there;
  see `docs/platforms.md`). Model-profile API keys under `~/.openhands/profiles/`
  are plain text protected the same way.
- **Encryption in transit** is whatever the endpoints provide: the model
  provider's API, and for `napmem sync` the S3/R2 endpoint URL you configure
  (use an `https://` URL).
- **Automatic content classification.** Tool arguments and results are
  captured as observed ("sanitized" means "passed through the basic
  scrubber", not full redaction). What leaves the device or enters a dataset
  is governed by the fail-closed upload policy (`docs/storage-and-sync.md`)
  and dataset policy (`docs/dataset-contract.md`), not by inspecting content.
