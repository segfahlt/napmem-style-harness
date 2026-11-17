# ADR 0003: Shared memory -- sync, upload policy, and the read-only access layer

- Status: **Accepted** (implemented; S3 adapter verified against moto and, on 2026-11-17, a live Cloudflare R2 bucket)
- Date: 2026-11-16

## Context

Memory should be usable from several harnesses and plugins and from more than
one machine. AGENTS.md already fixes the storage shape (local-first, immutable
segments, content-addressed artifacts, union by `event_id`). Open questions were
the object-store provider, what may leave the machine, how other harnesses read
memory, whether to use embeddings, and what to do about Hindsight.

## Decisions

1. **Sync moves raw immutable evidence only** (`napmem.sync`): closed `.zst`
   segments and artifacts, behind a narrow `ObjectStore` interface with
   create-only `put`. Backends: local directory and S3-compatible (AWS S3,
   Cloudflare R2, MinIO) using `If-None-Match: *` (documented by AWS as create-only
   and by Cloudflare as atomic with the commit; confirmed against live R2 on 2026-11-17, not run against AWS S3). **Derived data is not synced**: each device derives locally
   from the unioned raw evidence, so devices cannot diverge on derivations.
2. **Provider: Cloudflare R2** (user decision 2026-11-16: Cloudflare is the
   preferred provider for everything unless it cannot support a needed feature).
   R2 pricing per the Cloudflare docs on that date: $0.015 per GB-month Standard
   storage, no egress fees, and a monthly free allowance of 10 GB-months, 1M Class A
   and 10M Class B operations. The adapter stays provider-agnostic (any S3-compatible
   service works by changing the remote config). Credentials are never stored by
   napmem (AWS environment/credential chain).
3. **Upload is fail-closed** (`napmem.sync.policy`): nothing may leave until the
   user opts in (`napmem sync policy allow-unclassified`); `sensitive` and
   `excluded` can never be allowed; every payload and locally stored artifact is
   re-scanned with the *current* scrubber patterns at upload time; unscannable
   binary artifacts are blocked unless allowed; a crashing gate blocks. The
   policy decision is per immutable segment.
4. **Pull treats the remote as untrusted**: exact key layout, events must belong
   to the device named in the key, verification through `import_lines`,
   hash/size-checked artifacts, rejected segments reported and retried.
5. **Other harnesses read the local store through one read-only layer**
   (`napmem.memory.tools`), exposed over MCP (`napmem memory serve`) and the CLI.
   They never read the bucket. The MCP server cannot widen its own access
   (`include_sensitive` is not exposed). Whether OpenClaw and DSH can consume MCP
   was not checked; the Python tool API is harness-agnostic for anything else.
6. **Search is lexical first** (SQLite FTS5, BM25, stemming) over a derived,
   disposable index. **Embeddings are deferred** until a labelled evaluation shows
   keyword search missing things that matter; they would be one more rebuildable
   derived index and never part of the storage contract
   (NapMemCaptureRedesign.md).
7. **Harnesses in view** (user, 2026-11-17): OpenHands (Phase 1 daily driver,
   in-process adapter), OpenClaw (capture channel, ADR 0001 Phase 3), DSH (DeepSeek
   Harness, plugin based) and CFPairAgent (a Cloudflare Worker; a *producer* of
   events into napmem through the contract in ADR 0002, verified 2026-11-16).
   opencode, the Phase 2 vehicle in ADR 0001, is not in this list; whether to keep
   it as a possible later vehicle is undecided. A Worker cannot reach napmem's
   local MCP server, so how CFPairAgent *reads* shared memory (it is currently
   Hindsight-backed) is an open design question tied to the Hindsight removal.
8. **Hindsight is dropped** (user decision after operational testing: the hosted
   API is too expensive and its models too heavy to run locally). Nothing in napmem
   depended on it.

## Consequences

- A quiet device's last segment is finalized by `napmem sync push` before upload
  (a segment a live recorder owns is left alone).
- No manifests yet; discovery is by listing. `pull` scans local events once per
  new segment.
- Verified live (2026-11-17, throwaway R2 bucket, since deleted): the 19-test contract suite, an 8-way create-only race, a two-device round trip, and the CLI push path.
- Open: whether opencode keeps its
  Phase 2 "second vehicle" role from ADR 0001 (not reaffirmed -- OpenHands,
  OpenClaw and DSH are the harnesses currently in view); what to do with
  CFPairAgent's own Hindsight-backed memory.
