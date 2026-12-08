# Dataset contract

How raw capture becomes training or evaluation data, and what is guaranteed on the
way. Implemented in `napmem.datasets`; driven by `napmem datasets ...` and
`napmem data ...`. (Agents.md "Dataset Compilation".)

> **Raw capture is not training data.** Nothing is ever trained on until it is
> explicitly eligible, passes every gate below, and is compiled into an immutable,
> auditable dataset. The compiler only *reads* raw events and artifacts; it never
> modifies them.

## What the compiler guarantees (and how each is tested)

| Guarantee | Enforced by |
|---|---|
| Only validated events are used (schema + integrity hash); conflicting copies of one `event_id` are dropped | `loader.py` |
| Sessions are rebuilt from per-device `seq` and parent links, never timestamps alone; anomalies are reported | `sessions.py` |
| Eligibility is **opt-in**: `unknown` is treated as excluded | `governance.py` |
| Deletions, invalidations, re-classification are honoured, and are order-independent | `governance.py` |
| Model output is only a training target/input if its provider is explicitly allowed | `compiler.py` |
| Passive signals are never approval: no rating/correction/edit/accept/reject/label or objective check, no example | `products.py` |
| Secrets still matching the *current* scrubber patterns exclude (or are redacted in) the example | `compiler.py` |
| Evaluation data never reaches training: permanent, hash-chained split ledger; duplicate-of-holdout guard | `splits.py`, `compiler.py` |
| Datasets are immutable, versioned by content, reproducible | `store.py` |
| Anyone can see exactly what a dataset contains and why | `inspect`, `explain`, `excluded.jsonl` |
| An independent audit proves none of the above was violated | `audit.py` |

Evidence: unit tests for every rule; mutation tests (breaking each gate in turn and
confirming a test fails); a 60-seed adversarial fuzz that builds random corpora with random
classifications, eligibility, invalidations, revocations, pins, providers, secrets and
duplicate content, then checks the invariants with code that does not use the library's
own governance or audit (`tests/unit/test_dataset_leakage_fuzz.py`); and "forged"
datasets whose hashes were recomputed to be self-consistent but which contain an injected
violation (`tests/unit/test_dataset_store_audit.py`).

## Pipeline

1. **Load** every event from every device's segments (`events/v1`), including ones pulled
   by `napmem sync pull`. Parse + verify the integrity hash; quarantine anything invalid;
   de-duplicate by `event_id`; drop all copies of an `event_id` whose copies disagree.
2. **Reconstruct sessions** (`(device_id, seq)` order, parents before children).
3. **Resolve governance**: fold the annotation events (below), each event's own fields and
   the dataset policy into a per-event verdict with reasons.
4. **Build candidates** with the product builders (below). Builders enforce nothing.
5. **Gate every candidate** in one place: eligibility of *every* source event; provider
   terms for every model-generated piece; label strength; secrets; the permanent split;
   leak guards. Anything that fails is recorded in `excluded.jsonl` with its reasons.
6. **Write** an immutable, content-addressed dataset version with a manifest.

## Governance annotations (new event types)

Raw events are immutable, so changing what may be done with data is itself an event.
Additive types; `schema_version` stays 1.

| Event type | Payload | Effect |
|---|---|---|
| `data.invalidated` | `target_kind` = `event` \| `session` \| `artifact`, `target_id`, `reason` (`deleted`, `secret`, `license`, `incorrect`, `private`, `other`), `note` | The target is treated as deleted by every later dataset; `verify` reports earlier datasets it reaches |
| `data.eligibility_set` | `target_kind` = `event` \| `session`, `target_id`, `training_eligible` (`eligible` \| `ineligible`) and/or `classification` (`sensitive` \| `excluded` \| `unclassified`) | Opts data in, or restricts it |
| `data.revoked` | `revokes`: list of annotation event ids | Cancels those annotations (never a raw event's own capture-time fields) |
| `eval.pinned` | `target_kind` = `session`, `target_id` | Reserves the session's group for the permanent evaluation set |

Written with `napmem data invalidate | eligibility | revoke | pin-eval`.

**Rules (monotone and order-independent, so two devices holding the same events always agree):**

- **Restrictive wins.** Any restrictive signal anywhere (invalidated; `sensitive`/`excluded`
  at capture or by annotation; `ineligible`; a policy exclusion) makes an event unusable.
  `eligible` never overrides one.
- **Eligibility is opt-in.** Something must qualify the event positively: its own
  `training_eligible == "eligible"`, an eligibility annotation on it or its session, or
  `default_eligibility: "eligible"` in the policy. `unknown` is excluded.
- **Revocation is by id, not time.** To lift a mistaken restriction, revoke *that
  annotation*. A restriction recorded at capture time cannot be lifted.

## The dataset policy (`~/.napmem/dataset_policy.json`)

Absent file = the restrictive defaults below. Its canonical hash is stored in every
manifest. `napmem datasets policy init` writes the defaults to edit; `policy show` prints
the effective policy.

| Field | Default | Meaning |
|---|---|---|
| `default_eligibility` | `unknown` | `eligible` opts everything in (every other gate still applies) |
| `allowed_providers` | `[]` | Providers (or `provider/model`) whose output may be training data. **Empty = no model output may be used.** This is where the provider-terms review is recorded |
| `allow_unattributed_model_output` | `false` | Model output with no `model.request_metadata` before it |
| `exclude_harnesses` / `_event_types` / `_tools` / `_sessions` | `[]` | Exact names |
| `exclude_paths` | `[]` | Glob patterns against payload paths (`*/secrets/*`, `*.pem`); backslashes normalised |
| `exclude_repositories` | `[]` | Glob patterns against `owner/repo` (best effort: taken from event payloads) |
| `holdout_bp` | `1000` | Basis points of *groups* held out for evaluation (0..5000) |
| `holdout_group_by` | `session` | `session` or `repository` |
| `on_secret` | `exclude` | `exclude` the example, or `redact` it in the dataset copy only |
| `min_label_strength` | `verified` | Weakest allowed label: `explicit` > `verified` > `inferred` |
| `positive_rating_min` / `negative_rating_max` | `4` / `2` | `user.rating` score thresholds (the rating scale is whatever you use; these are the cut-offs) |
| `max_context_chars` | `24000` | Budget for conversation context in an example |

## Products

Each example carries labels with a **strength** and **provenance** (the event ids that
justify it). `explicit` = a human said so; `verified` = an objective test/build/lint result;
`inferred` = anything weaker (no builder emits it today).

| Product | Built from | Not built when |
|---|---|---|
| `sft` | An assistant message with a positive rating (target = the model's answer), or a `user.correction` (target = the user's corrected text) | No rating/correction (silence), a middling rating, or contradictory ratings |
| `preference` | A correction (chosen = corrected text, rejected = the original); a `patch.edited` (chosen = the edit, rejected = the proposal); a rejected patch later replaced by an accepted one for the same path | No-op edits |
| `verifiable` | `patch.proposed` followed by `command.outcome` of category `test`/`build`/`lint` with a boolean `is_error` (reward +1/-1; `patch.reverted` forces -1) | No such outcome |
| `decision` | A `decision.labeled` (your ground truth for a `decision.made`); input = **only your own message** | -- |
| `trajectory` | A turn's tool steps plus a verified outcome and/or an explicit rating (successes **and** failures) | Unlabeled (passive) turns; signals that disagree |

"No complaint is not approval. Continuing a conversation is not proof that the previous
answer was correct." (Agents.md) So an unrated answer never becomes an example.

## Provider terms

Agents.md: "Do not assume output from every commercial model may be used to train another
model." Every piece of model-generated content in an example (assistant text, tool
arguments, patches) is attributed to the provider/model of the most recent
`model.request_metadata` before it. It is allowed only if that provider (or
`provider/model`) is in `allowed_providers`. Your own words (messages, corrections, edits,
labels) need no provider. **Reviewing each provider's terms is your decision**; the
default is that none is allowed.

## Split and holdout

- A *group* is a session (or a repository). Examples inherit their group's split.
- On first sight a group is assigned by a fixed rule, `sha256("napmem-split-v1:" + group)
  % 10000 < holdout_bp` -> `holdout`, or to `holdout` if it was pinned (`eval.pinned`). The
  result is appended to `~/.napmem/datasets/v1/splits.jsonl`, an append-only, **hash-chained**
  ledger. `napmem datasets ledger` shows it.
- **First assignment wins, permanently.** Changing `holdout_bp` later only affects groups
  never seen before. A group that has been trained on can never become evaluation data
  and vice versa: pinning an already-trained group is reported as a conflict and ignored.
- Two guards against leakage by *copies*: a training example whose content is identical to
  **any** evaluation example (even one that is itself ineligible) is excluded, both before
  and after redaction; duplicates within a split are collapsed.
- The ledger is local and rebuildable only for groups assigned by the hash rule. Pins are
  events, so they sync. Devices with the same policy assign unseen groups identically.

## On-disk layout and versions

```
~/.napmem/datasets/v1/
  splits.jsonl
  <name>/
    0001-<id16>/
      manifest.json
      train/<product>.jsonl      # the only files training may read
      eval/<product>.jsonl       # permanent evaluation data: NEVER train on these
      excluded.jsonl             # reasons + provenance of what was left out (no content)
    tainted/<version>.json       # written by `verify --record-taint`
```

A version is written once (temp directory, then rename) and is read-only on POSIX. The
`<id16>` hashes the dataset's *content* (file hashes, policy hash, compiler version, split
rule), not timestamps or the corpus snapshot, so rebuilding from the same data and policy
returns the same version, and any change yields a new one. Example JSON is canonical
(sorted keys, ASCII), so byte-identical data produces byte-identical files across machines.

### Example

`example_id` is the SHA-256 of `{"product", "content"}` (so ids are verifiable).

```json
{"schema_version": 1, "example_id": "...", "product": "sft", "split": "train",
 "group_key": "session:01J...", "session_id": "01J...",
 "content": {"messages": [{"role": "user", "content": "..."}],
             "target": {"role": "assistant", "content": "...", "kind": "accepted"}},
 "labels": [{"name": "rating", "value": 5, "strength": "explicit", "provenance": ["<event id>"]}],
 "source_event_ids": ["..."],
 "model_outputs": [{"event_id": "...", "provider": "deepseek", "model": "deepseek-chat"}],
 "redactions": []}
```

### Manifest

`dataset`, `version`, `dataset_id`, `created_at`, `compiler_version`,
`example_schema_version`, `policy` (`hash` and the full values), `products`, `inputs`
(event/file/duplicate/conflict/quarantine counts, corpus `snapshot_hash`, split ledger
`ledger_tip`), `split` (rule), `files` (path, split, product, sha256, bytes, lines),
`excluded` (file, sha256, count), `counts`, `warnings`, `split_conflicts`, `usage`.

## Workflow

```bash
napmem datasets policy init                       # restrictive defaults; edit allowed_providers etc.
napmem data eligibility --session <id> --eligible # opt data in (or default_eligibility: eligible)
napmem data pin-eval --session <id>               # reserve a session for evaluation BEFORE training on anything
napmem datasets build --dry-run                   # what would happen, and why things are excluded
napmem datasets build --name personal
napmem datasets inspect personal                  # exactly what is inside
napmem datasets explain personal <example id>     # why this example, with every source event
napmem datasets audit personal                    # independent proof
napmem data invalidate --session <id> --reason private   # later: delete something
napmem datasets verify personal                   # reports datasets the deletion now reaches
```

If a build produces nothing, `build` says why (usually `eligibility:unknown`) and how to proceed.

## verify vs audit

- **verify**: files match the manifest; ids match content; the dataset is **tainted** if
  any source event is invalidated/restricted *now*. A dataset is immutable, so a later
  deletion cannot edit it: verify tells you to withdraw or rebuild (`--record-taint` leaves a
  marker that `list` shows). Exit code 1 on any problem.
- **audit**: does not trust the compiler or the manifest. Re-reads the raw events and checks
  every example in the data files: source events not sensitive/excluded/ineligible/invalidated
  (direct rules written separately from the governance code), not secret-bearing, provider
  allowed, label strength, on the right side of the ledger, no train/eval overlap, ids match
  content; plus the full governance resolver and the dataset's own recorded policy. It catches
  forged datasets whose hashes were recomputed to be self-consistent.

## Known limits

- Nothing is trained yet. The training scaffolding (job spec, preflight, runner, model
  registry, promotion gates) exists (`docs/training.md`), but no real trainer backend does.
  These datasets are the *inputs* to one.
- Repository exclusion and grouping are best effort: they use a `repository`/`repo` value found in
  event payloads, which not every harness emits.
- The rating scale is whatever you use; only the cut-offs in the policy matter.
- Context included in an example is limited to messages in the same session within
  `max_context_chars`; assistant messages in context are model output and are provider-gated too.
- Datasets are local (not synced); they are rebuildable from synced raw events. The governance
  annotations and pins are events and do sync.
- A model already trained on a dataset cannot be "un-trained" by a later deletion; `verify`
  tells you which datasets (hence which models) are affected.
- Redaction uses the same regex scrubber as capture (`docs/privacy.md`), so it shares its
  limits (e.g. it over-redacts 40-character strings such as git SHAs, and binary content is not scanned).
