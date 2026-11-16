# pickup.md — resume notes (written 2026-11-16 from the Windows checkout)

## Why this file exists
Project review after a long gap. This Windows checkout has no `uv` and no `fcntl`
(code is POSIX-only), so the tests were NOT run here. Work continues in the WSL
repo (last touched ~Oct 13 -- it may be ahead of or diverged from what is pushed;
check `git status` / `git log --all` there first, and do not assume it is on
`phase1-decision-contract`).

## First steps in WSL
1. `git fetch --all && git status && git branch -a` -- see where the WSL repo is
   relative to `origin/phase1-decision-contract` and `origin/trunk`.
2. Reconcile any Oct 13 WSL-only work with this branch (nothing was merged to `trunk`).
3. `uv sync --extra openhands && uv run pytest -q` -- confirm the suite is green.
4. Merge `phase1-decision-contract` into `trunk` once green.

## State
- Phase 0 (ADR 0001: OpenHands -> opencode -> OpenClaw) done.
- Phase 1 (local capture daily driver, episodes + model extraction, resume, MCP,
  incognito, annotations, export) done.
- Oct 12 commits added the decision contract: `decision.*` / `memory.*` events,
  verified `napmem import`, `napmem label`, `napmem eval decisions`.
- Phases 2-5 not started: no sync, object-store interface, dataset compiler,
  training, or model registry.

## Verdict
Design is sufficient to start Phase 2 (sync) agentically. Phases 3-4 need the
design items below first.

## Open decisions (small; settle before/while starting Phase 2)
1. Object-store provider: compare R2 / S3 / self-hosted costs (AGENTS.md says do
   not pick before comparing). Build the interface + local backend + S3-compatible
   adapter first regardless.
2. Is opencode still the Phase 2 second vehicle, or does the CFPairAgent import
   path fill that role? Amend ADR 0001 either way.
3. Classify-before-upload gate: remote upload must fail closed; the current
   scrubber is basic regex and imports are not re-scrubbed (see docs/privacy.md).

## Design gaps before Phases 3-4
- Memory model mismatch: AGENTS.md specifies evidence / atomic records / topic
  tracks / scoped profiles + 7 read-only agent tools; the code has
  episodes / nodes / relationships. Write a note mapping one onto the other,
  including reconciliation (store, dedupe, update, merge, supersede, contradict).
- Decision contract / CFPairAgent work is not in AGENTS.md. Add an ADR and a
  line in AGENTS.md so plan and code agree.
- Windows: the 4070 workstation is the preferred training machine but capture
  uses `flock`. Decide WSL2 for training vs. a portable lock.
- Missing required docs: `docs/dataset-contract.md`, `docs/evaluation.md`
  (needed first -- the permanent eval suite gates training), `docs/training.md`.
- Phase 0 leftovers: provider training-terms review; written user
  workflows / must-have tools.

## Housekeeping
- `Agents.md` and `AGENTS.md` are both tracked and identical; this breaks on
  case-insensitive filesystems. Delete one (keep `AGENTS.md`).

## Suggested order
1. Green tests in WSL, reconcile branches, merge to `trunk`.
2. Short design session: provider, opencode, classify-before-upload -> ADRs.
3. Phase 2 agentic: `ObjectStore` interface, local backend, two-device
   simulation tests (idempotent upload, offline recovery, dedup, corruption
   detection, deterministic union), then the S3 adapter.
4. Memory-model note, `evaluation.md`, `dataset-contract.md`, then Phase 3.

---

## Additional branch-aware code and upstream research review (2026-11-16)

**Source baseline:** remote `phase1-decision-contract` at `c1eb5ccb` plus the newly committed pickup notes above. This review used the GitHub repository source and public primary references. It did **not** execute tests or inspect the WSL working tree. Treat the WSL branch as potentially ahead or different; reconcile before edits or merges.

### What the October decision-contract branch actually added

The branch is three commits ahead of the August `trunk` baseline. Its changes are substantial, not just planning:

- `src/napmem/events/envelope.py` adds `decision.made`, `decision.labeled`, `memory.recalled`, and `memory.retained` for the **memory -> decision -> action -> outcome -> evidence** loop.
- `docs/event-schema.md` defines payload conventions for model/provider, active/shadow/baseline decisions, fallback, scoped memory gating, timing, costs, and evidence references. Envelope validation is strict, but decision payload shape is documented as a **convention**, not automatically validated by the envelope.
- `src/napmem/contract_vectors.py` and `tests/fixtures/contract/` pin the cross-language hashing/scrubbing contract. TypeScript cannot assume `JSON.stringify` matches the Python canonical JSON recipe: timestamp precision, Unicode code-point key sorting, ASCII escape behavior, Python regex word-boundary behavior, no floats, and explicit null/field handling matter.
- `src/napmem/imports.py` verifies external JSONL before ingest; it validates integrity and schema, checks conflicts and artifact hashes, deduplicates by event ID, and writes immutable finalized segments.
- `napmem label` and `napmem eval decisions` support human ground truth and read-only evaluation of applied/shadow decision providers. The always-recall deterministic baseline deliberately has **zero false-negative memory omissions**, making memory-gate promotion conservative.

These are the correct foundations for CFPairAgent / router experimentation, not features to rebuild. The TypeScript CFPairAgent emitter is **not in this repository** and was not checked here. Find the source project before claiming end-to-end interoperability.

### Highest-value code gaps to fix, whether sync or memory comes next

**1. Model extraction misses JSON-backed tool evidence (priority: high).** In `src/napmem/derived/extract.py`, `build_transcript()` expands artifact bodies only for `text/plain`; however `src/napmem/adapters/openhands.py` stores tool action/observation bodies as `application/json`. Thus the **raw events are preserved**, but the extraction model often sees only sparse metadata rather than command failures, test results, file edits or tool observations. Render bounded JSON artifacts in the LLM-facing transcript, preserve IDs and links, set per-artifact and total budgets, enforce outbound-content safety, and test with real-shaped action/observation fixtures.

**2. Model-proposed provenance needs strict validation (priority: high).** `write_extraction()` skips invalid relationship endpoints, but directly forwards proposed node `source_event_ids` to `record_node()`. Trace validation downstream; if missing, refuse or report nonexistent/foreign-episode source IDs. Add tests for fabricated sources, duplicate `local_id` values, cross-episode references, and valid relationships surviving alongside invalid proposals. A model-generated source ID is not verified evidence.

**3. Cross-language portability and provenance loss (priority: high).** `docs/privacy.md` admits the scrubber's 40-character AWS-secret pattern also redacts full Git commit SHAs. This is pinned by fixture `KNOWN-OVER-REDACTION-git-sha`: do **not** quietly modify it, because doing so changes the emitter/import contract. Design a versioned change plus TypeScript fixture compatibility tests. Also, imports are **not re-scrubbed** (to preserve hashes); an intact hash proves integrity, not privacy, correctness or source trust. Add source trust, exclusions/classification and fail-closed upload gates before pushing new remote data.

**4. Episode granularity (priority: medium).** `src/napmem/derived/assembler.py` still maps an entire session to one episode. One engineering session can span several problems and a single problem can span sessions. Support manually marked task boundaries and reversible derived reassembly first, before speculative automatic segmentation.

**5. Agent-facing memory navigation is still absent (priority: medium-to-high).** `src/napmem/query.py` and `src/napmem/derived/query.py` do segment scans, ID lookup and episode membership. There are no tools for the agent to search across sessions, inspect exact records, drill down to evidence, follow correction/supersession relationships or navigate a topic track. The mission documents describe the tiers, but the current implementation is primarily **capture + derived graph**, not active memory navigation. Implement minimal read-only `search_memories`, `inspect_memory`, `inspect_episode`, and `follow_relations` with bounded, source-linked results; expose them via a harness-agnostic interface and OpenHands read-only tool. Keep raw/derived stores authoritative. Indexes may be rebuilt as optimization. Preserve scope and sensitivity checks.

**6. Model attribution on profile switch (priority: medium).** The chat loop swaps the LLM and records a profile-switch metadata event, but the OpenHands capture callback was initialized with the original model/provider. Test what later records actually attribute and fix metadata where necessary.

**7. Host shell inspection `!command` is intentionally uncaptured.** Preserve the current privacy/UX contract unless an explicit opt-in capture mode is designed. It should not silently become a source of durable training data.

### Web research: NapMem, as of November 16, 2026

**Original primary paper:** Yue Xu et al., *From Passive Retrieval to Active Memory Navigation: Learning to Use Memory as a Structured Action Space*, submitted **July 7, 2026**:
https://arxiv.org/abs/2607.05794

The paper proposes a **provenance-linked four-tier memory pyramid**:
1. raw conversations (primary evidence);
2. typed atomic memory records (fact, event, instruction, preference);
3. topic tracks (long-running cross-session subjects);
4. user profile (stable higher-level context).

Memory is exposed as a **structured action space** with search/get tools over conversations and records plus reading tracks/profile files. An agent learns when and where to inspect memory, drilling down from summary to supporting evidence and deciding when to stop. The paper explores **GRPO-based reinforcement learning** for navigation and reports evaluations including PersonaMem-v2, LongMemEval and LoCoMo. It is **not** just “vector search” or passive RAG.

**What was confirmed:** the original paper and third-party commentary/adaptations. **What was not confirmed:** a newer official release, an official maintained code repository, or a versioned package to integrate. Recheck the authors' official links before adopting anybody else's NapMem implementation. Prioritize a navigable tool interface plus evaluation before RL.

### Web research: Sophontic, as of November 16, 2026

Official: https://sophontic.ai/  
Model status: https://sophontic.ai/models/  
Eval methodology: https://sophontic.ai/evals/  
GitHub: https://github.com/SophonticAI

Sophontic's site describes a compact geometric-reasoning prototype and a **paired perturbation / flip-rate** evaluation idea: change the fact on which the answer depends and measure whether both answers change coherently. Its claim of outperforming models **60 times larger** is **company-reported**, not independently validated in this review. Its model page still said **“Releasing soon”** and promised a model card, evaluation report, methods and access details at release. Its public GitHub profile showed **zero public repositories**. No reproducible model or SDK was verified.

**Do not create a Sophontic dependency or assume access to proprietary geometry training.** The idea worth borrowing is *paired, causally grounded contrastive evaluation* of decisions, corrections and outcome sensitivity. Preserve the evidence so those tests can later be generated and audited.

### Suggested task ordering to reconcile with the existing Phase 2 sync plan

The existing pickup notes recommend **merge + Phase 2 object-storage sync**. That is reasonable once the WSL working tree and branch are reconciled. The following is a **recommended preflight and parallel priority**, not permission to rewrite the roadmap:

1. **Baseline:** verify actual WSL commits, worktree status, tests and known recovery caveat. Do not trust the stale Windows checkout or merge an untested branch. In particular, verify the existing note about two case-variant `Agents.md` files before deleting anything; the remote branch listing reviewed here exposed `Agents.md` but not a separate `AGENTS.md`.
2. **Contract smoke test:** export/import twice, label, evaluate baseline + shadow decisions, and prove foreign TS emitter matches all committed test vectors (once the emitter repo is located). A failed/missing provider should not silently disappear from evaluation.
3. **Fidelity fix:** bounded extraction of JSON tool results, verified provenance, no fabricated supporting IDs; add regression tests.
4. **Privacy gate before sync:** define trusted source identity, allowed artifact classes and explicit classify-before-upload policy. No raw remote syncing by default just because its hash is valid.
5. **Choose track deliberately:** (A) finish **Phase 2 sync** using an ObjectStore abstraction, local test backend, offline/two-device simulation and then S3/R2, **or** (B) implement **read-only memory navigation** and compare against always-recall/no-memory baselines before expanding provider integrations. These can be independent small PRs; neither requires a rewrite.
6. **Defer:** RL-trained policies, specialist training, a graph database, Sophontic implementation, and speculative model-routing integrations until real observed and labeled behavior warrants them.

### Agent's first concrete deliverable

Produce a short **baseline report** containing: current checked-out branch and commit in **WSL**; uncommitted/different work; `uv run pytest -q` results; the actual status of CFPairAgent/TypeScript emitter and contract vectors; and the proposed first PR with touched files, tests and privacy impact. Then implement the smallest tested preflight fix without replacing existing architecture. Do not claim test results or a working cross-runtime integration until actually executed.
