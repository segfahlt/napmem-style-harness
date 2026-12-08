# ADR 0002: The decision/memory event contract and foreign emitters

- Status: **Accepted** (implemented on `phase1-decision-contract`, since merged into `trunk`)
- Date: 2026-11-16 (records work done 2026-10-12)

## Context

A runtime other than napmem's own Python harness -- first CFPairAgent's
TypeScript Cloudflare Worker -- asks a decision model what to do, optionally
recalls long-term memory, acts, and records all of it. napmem must be able to
ingest and *evaluate* that evidence without trusting the emitter, and without
requiring that emitter to run Python.

## Decision

1. **Four additive event types**: `decision.made`, `decision.labeled`,
   `memory.recalled`, `memory.retained` (`docs/event-schema.md`). `schema_version`
   stays 1 because no existing event changes meaning. Payload shapes are a
   documented convention, not enforced by the envelope.
2. **napmem is canonical.** Foreign runtimes only buffer and emit; napmem
   verifies. `napmem import` is all-or-nothing, recomputes every integrity hash
   two independent ways, and never rewrites or scrubs imported events (that would
   change their hashes). An intact hash proves integrity, not privacy or trust.
3. **The cross-language contract is a generated artefact**:
   `python -m napmem.contract_vectors` writes `tests/fixtures/contract/*.json`; an
   emitter copies them verbatim and must reproduce every vector. No floats
   anywhere (basis points, milliseconds, micro-USD).
4. **Evaluation is label-driven**: `napmem label` records ground truth;
   `napmem eval decisions` scores every provider on the same turns and compares
   against the always-recall baseline. The costly error is a false negative
   ("forgot to consult memory"), so promotion requires the baseline's coverage.

## Verified (2026-11-16)

CFPairAgent's TypeScript emitter (branch `phase2-capture`, `src/capture/`) passes
all 35 replayed checks of the vectors, and events built with its
`buildEnvelope` -- including non-ASCII, an emoji, DEL, zero-fraction and
microsecond timestamps -- import into napmem, re-import as a no-op, are rejected
when tampered with, and flow through `label` and `eval decisions`. Not verified:
the Durable-Object outbox path, the workerd run, or real session data.

## Consequences

- Known contract wart, pinned by fixture `KNOWN-OVER-REDACTION-git-sha`: the
  scrubber's 40-character AWS-secret pattern also redacts git SHAs. Changing it
  is a versioned contract change, not a quiet fix.
- Any new emitter (OpenClaw, DSH, ...) gets compliance by passing the vectors,
  not by sharing code.
