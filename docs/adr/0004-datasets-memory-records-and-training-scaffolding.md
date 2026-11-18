# ADR 0004: Dataset compiler, memory records and training scaffolding

- Status: **Accepted** (implemented)
- Date: 2026-11-18

## Context

The plan's Phase 3 (memory and dataset compiler) and Phases 4-5 (first personal model, broader
learning) were not built. The risk they carry is not code volume but quietly training on data that should
never be used, or promoting a model on weak evidence. Nothing can honestly be trained yet: there is no
eligible labelled data and no trainer.

## Decisions

1. **Fail closed, everywhere.** No dataset policy file means the restrictive defaults: nothing is eligible
   until opted in, and no model's output may be training data until its provider is on `allowed_providers`
   (the provider-terms review is the user's decision and is recorded in the policy, whose hash is in every
   manifest). Eligibility is **opt-in** and restrictions **always win**, order-independently, so two devices
   agree.
2. **Raw events stay immutable.** Deleting, invalidating, re-classifying, reserving for evaluation and
   revoking are annotation *events* (`data.invalidated`, `data.eligibility_set`, `data.revoked`, `eval.pinned`).
3. **No passive approval.** An example is built only from an explicit human signal (rating, correction, edit,
   accept/reject, decision label) or an objective one (test/build/lint). Silence and continuation never count.
4. **One central gate.** Builders emit candidates and enforce nothing; the compiler gates every candidate the
   same way, so a new builder cannot forget a rule.
5. **The evaluation split is permanent and tamper-evident**: assigned once per group by a fixed hash rule (or
   by a pin), recorded in a hash-chained, first-assignment-wins ledger; content duplicates of evaluation data are
   excluded from training.
6. **Datasets are immutable, content-addressed and auditable.** `verify` detects tampering and later taint;
   `audit` independently re-derives from the raw events and catches forged-but-consistent datasets. Layers
   deliberately overlap (direct rules plus the resolver) so one bug cannot silently pass everything.
7. **Memory records never edit history.** Update/merge/supersede/retire write new records; contradictions keep
   both and record the conflict until a human retires one; one event never becomes a stable preference.
   `report_memory_problem` is a reviewable queue and is not exposed through the read-only MCP server.
8. **Training scaffolding without a trainer.** Jobs read only audited `train/` data, honour resource limits,
   yield, resume, and record everything; they produce candidates, never active models. The registry is a
   hash-chained ledger; promotion re-checks every gate, refuses contaminated evaluations, requires beating every
   baseline, and requires a manual `--confirm`. The fake backend exists for tests and can never be registered.
   **No real trainer is implemented**, deliberately.

## Consequences

- The first useful release's remaining items are now buildable, but need *your* inputs: mark data eligible,
  allow a provider, rate/correct/test work, pin evaluation sessions before training, choose a base model, and
  implement or choose a trainer backend.
- Records and datasets are derived and local (not synced); the annotations and pins that govern them are events
  and sync.
- Known limits are listed in `docs/dataset-contract.md`, `docs/memory-model.md` and `docs/training.md`.
