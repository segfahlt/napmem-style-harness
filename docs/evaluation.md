# Evaluation

Agents.md makes an evaluation gate the thing that decides whether anything gets
promoted (a decision model, a retrieval method, later a trained model). This
page records what is measurable **today**. Everything here is read-only: it
scores recorded evidence and never writes to raw or derived stores.

## 1. Memory-gate decisions: `napmem eval decisions`

Scores each provider's recorded `decision.made` answers against your
`decision.labeled` ground truth (`napmem label`). Providers are compared on the
**same turns** (joined by `turn_id`), so a shadow provider is judged on exactly
the turns the deterministic always-recall baseline saw.

- Metrics: accuracy, false-negative rate (said "no memory needed" when it was --
  the costly error), false-positive rate, scope accuracy, latency p50/p95,
  unavailability, and a confidence-calibration table.
- Verdicts: `INSUFFICIENT_DATA` until a provider has `--min-labeled` answered
  labelled turns (default 50); then `PROMOTABLE` only if its false-negative rate
  is no worse than the baseline's and its p95 latency is within `--max-p95-ms`
  (default 1000); otherwise `NOT_PROMOTABLE` with the reasons listed.

## 2. Memory retrieval: `napmem eval memory`

Scores search against labelled queries. This is the **gate for adding embeddings**
(ADR 0003): keyword search stays unless this shows it missing things that matter.

```bash
# cases.jsonl -- one object per line
{"query": "why no marker files", "kind": "evidence", "expected_ids": ["<event_id>"], "note": "optional"}
{"query": "idempotency constraint", "kind": "records", "expected_ids": ["<derived_id>"]}

napmem eval memory cases.jsonl --k 5 [--min-recall 0.8] [--json]
```

Reports hit@k, recall@k, MRR, p95 latency and every miss. `--min-recall` makes it a
CI-style gate (exit 1 below the threshold). The scorer takes any
`(kind, query, limit) -> ranked ids` function (`napmem.memory.eval.SearchFn`), so
a semantic backend can be scored on the same case file and compared head to head
before it is allowed anywhere near the default path.

Writing the cases is the real work: take queries you actually made or wished you
could make, find the event/record that should answer them with `napmem memory
search` / `napmem memory get`, and record its id. Keep them out of the index's own
vocabulary where you can -- paraphrases are exactly where keyword search is weak
and embeddings would help, so they are what the gate must test.

## 3. Extraction quality (not yet measurable)

Model extraction (`napmem episodes extract`) now rejects fabricated provenance
(see `derived/extract.py`), but there is no labelled set scoring *what it
extracts*. Until there is, treat `derivation_method="model"` records as proposals
(the memory tools say so).

## 4. The permanent evaluation split

`napmem datasets` reserves a share of sessions (or repositories) as permanent
evaluation data, assigned once and recorded in a hash-chained ledger; evaluation
examples are written to `eval/` and are excluded from `train/`, including copies of
their content (`docs/dataset-contract.md`). `napmem datasets audit` proves no overlap.
This is the data side of the Agents.md "permanent and project-specific held-out
evaluations". The promotion registry and gates now exist (`docs/training.md`): they record
evaluations, refuse contaminated ones, and require beating every baseline plus regression/safety
checks and shadow runs; the evaluation *tasks* themselves still have to be written against `eval/`.

## Not built

Held-out task suites and regression/safety/cost suites (Agents.md Phases 4-5) do not exist as
runnable evaluations; the promotion registry that would consume their results does (`docs/training.md`).
The two evals above are the only ones that run today; nothing is trained yet.
