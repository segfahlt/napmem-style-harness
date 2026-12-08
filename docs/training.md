# Training

> **Status (2026-11-18): the training *pipeline around* a trainer exists; the trainer
> itself does not.** There is no QLoRA/PEFT code in this repository, nothing has been
> trained, and nothing here fakes a result. `napmem train run` with the default backend
> says so and exits. What is built and tested is everything Agents.md requires *around*
> training, so that when a real backend is added, nothing unsafe can happen.

Agents.md "Training Strategy": do not train until capture, synchronization, dataset
validation and a permanent evaluation suite work; start with small specialised models or
parameter-efficient adapters (memory navigation, context compilation, routing, personal
evaluation, style); prefer supervised fine-tuning and preference optimisation before RL;
design first for QLoRA on a 7B-8B open-weight model.

## What exists

| Requirement | Implemented as |
|---|---|
| Read only validated, eligible, redacted data | A job names a compiled dataset (`docs/dataset-contract.md`). **Preflight** refuses unless the dataset verifies (hashes intact), is not tainted by a later invalidation, and passes the independent audit; it hands the trainer `train/` files only (an assertion forbids any other path) |
| Run only when resource thresholds are met | `ResourceGuard.can_start`: free VRAM, current GPU utilisation, whether CPU-only is allowed (via `nvidia-smi`) |
| Yield or stop when interactive work needs the GPU | `ResourceGuard.should_yield`: a `PAUSE` file (`napmem train pause`) or other processes holding GPU memory. The job checkpoints and stops |
| Be resumable from checkpoints | `napmem train run SPEC --resume JOB`. Resume refuses a changed configuration and re-runs preflight (a dataset invalidated meanwhile blocks it) |
| Record code, configuration, base model, dataset manifest, seeds, metrics, hardware | `record.json` per job (code version and git commit, config hash and values, base model, dataset name/version/id/manifest hash, hash of the exact training files, seed, steps, resumes, metrics, hardware, artifact hash), content-hashed |
| Produce a candidate without replacing the active model | The runner never touches the registry. `napmem train register JOB` creates a **candidate**, which is not active |
| Never promote because training finished or loss went down | Promotion gates (below) |

### Job spec

```json
{"name": "nav-v1", "purpose": "memory_navigation", "dataset": "personal",
 "products": ["trajectory", "sft"], "base_model": "<an open-weight 7B-8B model id>",
 "method": "qlora", "hyperparams": {"epochs": 2, "lr": 0.0002, "rank": 16},
 "seed": 1234, "max_steps": 500, "checkpoint_every": 50,
 "resources": {"min_free_vram_mb": 8000, "max_gpu_util_pct": 30, "yield_if_other_gpu_mb": 1024, "allow_cpu": false}}
```

`purpose` is one of `memory_navigation`, `context_selection`, `routing`, `evaluator`, `style`.

```bash
napmem train preflight job.json      # data, hardware and resource checks; starts nothing
napmem train run job.json            # default backend: honestly says no trainer exists
napmem train run job.json --backend fake   # pipeline dry run: trains NOTHING (its artifact can never be registered)
napmem train pause / unpause         # ask jobs to checkpoint and stop / allow them again
napmem train jobs
napmem train register <job id>       # completed job -> candidate (never active)
```

## Promotion (the model registry, `napmem.models`)

An append-only, **hash-chained** ledger (`~/.napmem/models/v1/registry.jsonl`) of candidate
registrations, evaluations, shadow runs, rejections, promotions and rollbacks. A model becomes
active for a purpose only through `napmem models promote <id> --confirm`, which **re-checks every
gate** and then requires a human `--confirm`. There is no automatic promotion path.

| Gate (Agents.md "Promotion flow") | Rule |
|---|---|
| Held-out evaluation | Required suite kinds (`permanent` always; default also `regression`, `safety`) |
| No contamination | An evaluation records the example ids it ran on. They must all be in the `eval/` split of the named dataset, and none may be an example the candidate was trained on (in the dataset it was trained on). Contaminated, malformed or tainted-dataset evaluations are **refused at record time** |
| Beats baselines | On the primary metric, the candidate must beat **every** baseline (the untrained base model, and the active version when one exists) by `min_improvement` (default 0.02). A tie is not a win; lower-is-better metrics are handled |
| Enough data | At least `min_eval_examples` (default 30) evaluated examples |
| Regression and safety | Suites with named checks, all passing; a suite with no checks fails |
| Shadow / canary | At least `min_shadow_sessions` (default 20), at most `max_shadow_problems` (default 0) problems |
| Cost / latency | Optional `max_latency_p95_ms`, `max_cost_micro_usd` |
| Manual | `--confirm`; never automatic |
| Rollback | `napmem models rollback --purpose P --reason ...` restores the previous active version (the registry keeps the stack) |

```bash
napmem models policy init | show                 # the promotion policy (the permanent suite can never be dropped)
napmem models eval <id> report.json              # record a held-out evaluation
napmem models shadow <id> --sessions 30 --problems 0
napmem models check <id>                         # everything still blocking promotion
napmem models promote <id> --confirm
napmem models rollback --purpose memory_navigation --reason "..."
napmem models list | show <id> | reject <id> --reason ...
```

Evaluation report (JSON): `suite`, `kind`, `dataset` (`name@version`), `example_ids`, `metrics`,
`primary_metric`, `higher_is_better`, `baselines` (`{"untrained": {...}, "active": {...}}`), and for
`regression`/`safety` a list of `checks` (`{"name", "passed"}`); optional `latency_p95_ms`, `cost_micro_usd`.

## What is NOT built (and what it needs)

1. **A trainer backend.** QLoRA/PEFT needs `torch`, `transformers`, `peft`, `trl`, `bitsandbytes`.
   The slot is `napmem.training.runner.TrainerBackend`; the `qlora` backend deliberately raises. Writing it
   without a real dataset to run it on would produce code nobody has verified.
2. **Eligible, labelled data.** Until you mark data eligible, allow a provider, and rate/correct/test
   enough work, `napmem datasets build` produces nothing to train on.
3. **Evaluation runners.** The registry *records and gates* evaluations; it does not run a model on held-out
   tasks. Evaluation suites (memory retrieval, temporal changes, contradictions, injection resistance, ...) are
   to be written against the `eval/` split and reported in the format above. `napmem eval memory` and
   `napmem eval decisions` (`docs/evaluation.md`) are the first two.
4. **Choice of base model**, an open-weight 7B-8B model you are permitted to fine-tune (a license review is yours).
5. **Phase 5 items**: routing/personal-evaluator models, stronger coding-outcome capture, preference
   optimisation and narrowly scoped RL. They reuse this same dataset -> job -> candidate -> gates path.
6. **`/train-on` capture prompt** (**built**: `/train on|off`; see the spec below for what differs): an in-session toggle (`/train on` / `/train off`)
   that, when on, prompts for a grade (good / bad / rate / correct) after each turn so valuable feedback is not
   lost in the flow of work. It would reuse the existing feedback-signal events and storage -- only the *prompting*
   is new -- feeding item 2 above. Decisions: the prompt is **blocking** (you must grade or explicitly skip before
   the next turn -- impossible to blow past accidentally); toggle is per-session by default.
7. **Model/version provenance surfaced on episodes and datasets.** (*Partly built since this was written*:
   episodes now roll up `models`/`providers`, and the metadata event carries `sdk_version`; still missing are a
   provider-reported `model_version` and carrying provenance into dataset products. See the spec below.)
   Originally: the raw event stream records
   `model`, `provider` and `profile_name` (a `MODEL_REQUEST_METADATA` event at conversation start, and again on
   each `/profile` or `/model` switch with a `reason`), so *which model was active when* is recoverable -- but an
   assembled episode stores only `session_ids` in its content, so "what made this episode" requires walking its
   source events, and there is **no model version at all** (a provider can change the weights behind a name).
   Needed: (a) roll `model`/`provider`/`derivation_tool` up into the episode record's content from its source
   events; (b) record a version string (SDK version, and any provider-reported model version) in the metadata
   event; (c) carry it through to dataset products so a trained model can be tied to the models that generated
   its data. Matters for reproducibility, dataset attribution, and knowing which model produced a trajectory
   you train on.

## Hardware note (checked 2026-11-18)

The WSL install this was developed in can see an **NVIDIA RTX 4070** through `nvidia-smi`, with only
~0.5 GB of VRAM free at the time (something else was using it), so the default 8 GB threshold correctly
reported "not ready". Check `napmem train preflight` before planning a run; training from WSL2 looks feasible.

## Safety properties (and how they are tested)

`tests/unit/test_models_training.py` (58 tests): every gate in both directions; tamper detection of the registry
chain; contamination refusal including the realistic case of an identical conversation appearing in a later eval
split; the trainer only ever receiving `train/` files; pause/resume without repeating steps; resume refusing a
changed spec or a dataset that has since been invalidated; a forged-but-consistent dataset refused through the audit
layer; the fake backend's artifact refused by the registry. 22 mutants of the gates, registry and runner were each
confirmed to fail a test.

## Spec: `/train on|off` (capture prompt)

Goal: stop losing feedback when you're in the flow -- when on, the harness
prompts for a grade after each turn.

**Status: built**, in line mode and the TUI, with these differences from the
spec: there is no persisted `train_prompt` setting (the toggle is per-session
only), no `[n]ote` option after a failed turn, and the TUI grade menu has no
"correct" choice.

- Toggle: `/train on` / `/train off` in `nsh` (per-session by default;
  optionally persisted via `settings.json` key `train_prompt`).
- After each completed turn (and only after a real model turn, not a slash
  command), a **blocking** prompt appears: `grade [g]ood [b]ad [1-5] [c]orrect
  [s]kip` -- one keystroke. It blocks the next prompt until answered or skipped
  (deliberate: impossible to blow past by accident).
- The grade is recorded through the existing feedback path (the same events
  `/good` `/bad` `/rate` `/correct` produce), tied to the turn, so the dataset
  pipeline picks it up unchanged.
- TUI: render as a small modal or a status-line prompt; line mode: a normal
  `input()` line. Empty/`s` = skip. `Ctrl-C` cancels the prompt (not the session).
- Never prompts during another prompt; if the turn failed, offer `[n]ote` too.

## Spec: model/version provenance

Goal: make "what produced this episode/dataset" answerable at a glance, and
record a version.

- In the `MODEL_REQUEST_METADATA` event payload, add: `sdk_version`
  (`openhands-sdk` version) and `model_version` (provider-reported, if any;
  else empty). Keep `model`/`provider`/`profile_name` as-is.
- `record_episode` (assembler): roll up from source events -- set content
  `models: [distinct model strings]`, `providers: [distinct providers]`,
  `derivation_tool` (the extractor model, already passed). Deduplicate, sorted.
- Dataset products: carry the episode-level model/provider set into the product
  manifest so a trained model is tied to the models that generated its data.
  **Deferred** -- the product compiler keys candidates by event ids and the
  model set would have to thread through `Example`/product records; the
  episode-level provenance (above) is already recoverable from a product's
  source events, so this is a follow-up, not a blocker.
- Backward compat: older events lack the version fields -> empty, never error.
- Tests: an episode over events from two models lists both; a dataset product
  surfaces them; missing version degrades to empty.

## Spec: post-hoc labelling of captured episodes / records

**Superseded by what was built; see `docs/labelling.md` for the real commands.**
The CLI below was implemented as `napmem labels ...` (`export`, `import`,
`episode`, `record`, `serve`), not `napmem label ...` (`napmem label` is a
different command: the ground-truth label for a `decision.made` event). There is
no `labels.json` index; labels are rebuilt from the derived records (record labels)
and annotation events (episode verdicts). Record labels are derived data, so they are
not synced. The rest of this
section is the original design.

Goal: after capture, go back over what was derived and grade/correct it -- the
"eligible, labelled data" prerequisite (item 2 above). Two label targets:

1. **Episodes** (whole-trajectory): good / bad / rate 1-5 / note. Reuses the
   turn-level feedback events already captured (`user.rating`,
   `user.correction`) by annotating the episode's representative event or a new
   `episode.labeled` annotation carrying the episode id.
2. **Nodes / relationships** (per-record): confirm / correct / reject / retire.
   A node is a *proposal* (`derivation_method="model"`) -- labelling means
   accepting it as-is, correcting its content (supersede with a corrected
   record), or rejecting/retiring it. Mechanism exists: `record_node(...,
   supersedes=<old id>)` writes a corrected record that supersedes the old;
   `memory.records.retire_record` retires one; `annotate(kind=...)` records the
   verdict as an event.

### Where labels land
As events/records in the same provenance graph -- never by mutating the raw
events (immutable) or the original derived record (append-only; supersede).

### CLI (`napmem label ...`)
- `napmem label episodes [--session ID] [--unlabeled]` -- list episodes with a
  done/pending marker.
- `napmem label episode <id> --rate 4|--good|--bad [--note T]`
- `napmem label records [--episode ID] [--type node|relationship] [--pending]`
- `napmem label record <id> --confirm | --reject | --retire | --correct "<new text>"`
- Output: counts labelled / remaining, consistent with `napmem status`.

### TUI (`/label` or a chip)
- Opens a review screen: one episode (or record) at a time, showing its content
  and source snippet, with keys g/b/1-5/n (episodes) or c/x/r/e (records:
  confirm/reject/retire/edit), and `n`/`p` to navigate, `q` to quit.
- Progress indicator ("12 of 40 labelled"); resumes where you left off.
- Writes the same events/records as the CLI (one implementation, two front-ends).

### Data model
- `derived/labels.py`: `label_episode(home, episode_id, verdict, note=None,
  rating=None)`, `label_record(home, derived_id, verdict, corrected_text=None)`
  -- both thin wrappers over `annotations.annotate` + `recorder.record_node`
  (for corrections) + `memory.records.retire_record` (for retires).
- A small `NAPMEM_HOME/labels.json` index (optional) mapping target id -> latest
  verdict for fast "unlabeled" queries, rebuilt from events if absent.

### Tests
- Labelling an episode records the right event; a corrected node supersedes the
  original (old id no longer current, new one carries the text); retire marks it;
  "unlabeled" filter excludes already-labelled; TUI and CLI produce identical
  on-disk results.

### External labelling (bulk) -- decided

For doing labelling by oneself in bulk, an external tool (or a spreadsheet/editor)
beats an in-harness TUI. The core is a tool-agnostic **interchange**, so any tool
plugs in without re-architecting. Decisions (solo user, so privacy is not a
concern here):

- **Canonical format: JSONL** -- one record per line, self-describing,
  streamable, diff-friendly, `jq`-filterable. Field-labelling tools and
  spreadsheets can both produce/consume it.
- **No governance gate on export** for now (single trusted user). Each exported
  record still *includes its classification* so the human can see it, but nothing
  is blocked.
- **Tool-agnostic**: no Argilla / Label Studio-specific converter in v1; you label
  however you like and import the JSONL back.
- **Import is idempotent** and goes through the same `label_record` /
  `label_episode` wrappers as the TUI, so external and in-harness labels are
  indistinguishable on disk.

Commands:
- `napmem label export --out labels.jsonl [--session ID] [--type episode|node|relationship] [--pending]`
  -- writes one JSONL object per target: `{id, kind, content, episode, source_snippet,
  classification, existing_labels}`. `--pending` exports only unlabelled targets.
- `napmem label import labels.jsonl` -- reads `{id, verdict, corrected_text?, note?,
  rating?}` lines and applies each via the same wrappers; unknown ids are reported
  and skipped; already-applied verdicts are no-ops (idempotent).

The `labels.json` index (above) is the join key: export marks what's pending,
import updates it, so a round-trip is resumable and re-runnable.
