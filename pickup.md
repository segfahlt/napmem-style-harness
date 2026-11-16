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
