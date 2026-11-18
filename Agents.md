# Personal Agent Harness

## Mission

Build a private, single-user agent harness that improves through normal daily use. The harness must capture high-quality interaction, tool-use, correction, and outcome data; maintain navigable personal and project memory; compile versioned training datasets; and eventually train and evaluate personal model adapters or small specialist models in the background.

This is a personal engineering advantage for Bill, not a multi-tenant commercial product. Favor usefulness, inspectability, portability, and control over generalized platform features.

The harness should become better at:

- Selecting and navigating relevant personal and project memory.
- Compiling compact, useful context for frontier models.
- Following Bill's engineering preferences and working style.
- Learning from accepted, edited, rejected, committed, reverted, and test-verified work.
- Routing tasks to appropriate local or hosted models.
- Evaluating proposed answers and patches before presenting or applying them.

Facts and changing project state belong in external memory. Model training should improve behavior, tool use, navigation, context selection, and evaluation—not freeze mutable facts into model weights.

## First Principle: Explore Before Committing to a Harness

Do not assume this project requires a new harness.

Begin by evaluating both approaches:

1. Extend or fork an existing open-source chat/coding harness.
2. Build a minimal harness from scratch.

The evaluation must consider:

- License and the right to modify and retain interaction data.
- Access to prompt assembly, messages, tool calls, tool results, patches, and execution outcomes.
- Support for multiple model providers and local models.
- Ability to add memory navigation and custom tools.
- Ability to capture user edits, accept/reject actions, test results, commits, and reversions.
- Ease of maintaining the fork as the upstream project changes.
- Security and permission controls for shell and filesystem operations.
- UI, CLI, IDE, and remote-use options.
- Complexity compared with a small purpose-built implementation.

Produce a short architecture decision record before selecting an approach. A proof-of-concept integration is preferable to a comparison based only on documentation.

Do not automate or scrape a proprietary chat UI when a supported API or open harness can provide reliable, observable integration.

## Operating Environment

The system will initially run on at least two machines:

- Main development workstation with an NVIDIA RTX 4070 and 12 GB VRAM. This is the preferred machine for local adapter training and heavier evaluation.
- Smaller Linux development machine with an 8 GB GPU. This machine must fully support capture, memory, synchronization, and normal agentic programming. Training capability is optional.

Every machine must run natively on **Windows, Linux, or WSL** (see `docs/platforms.md`), each with its own napmem home and device identity; data moves between them through object-storage sync.

Both machines must work offline temporarily. Each must spool data locally and synchronize it later without data loss, duplicate training examples, or file conflicts.

Do not assume that either machine is permanently available or authoritative. Object storage is the durable exchange layer; immutable dataset manifests determine what was included in a training run.

## Architectural Boundaries

Keep these concerns separable:

1. **Harness runtime** — sessions, model calls, tools, permissions, UI/CLI, and repository interaction.
2. **Event capture** — append-only records of observable interactions and outcomes.
3. **Memory system** — raw evidence, atomic records, topic tracks, and scoped profiles.
4. **Synchronization** — reliable upload and retrieval of immutable objects across machines.
5. **Dataset compiler** — validation, redaction, deduplication, labeling, splitting, and manifest generation.
6. **Training orchestrator** — background jobs, checkpoints, adapters, and resource controls.
7. **Evaluation gate** — held-out tasks, regressions, safety checks, cost, and latency comparisons.
8. **Model registry** — base models, adapters, candidates, active versions, and rollback metadata.

Use interfaces between these boundaries so that the harness, object-storage provider, model provider, and training framework can change independently.

## Multi-Machine Capture and Object Storage

### Local-first capture

Every machine writes events locally before any upload is attempted. A failed or unavailable network must never block ordinary harness use.

Each installation receives a persistent random `device_id`. Do not derive it from hostname, username, MAC address, or other sensitive or mutable machine attributes.

Each captured item must have:

- Globally unique `event_id`, preferably UUIDv7 or ULID.
- `device_id`.
- `session_id`.
- Per-device monotonic sequence number.
- Local observed timestamp with timezone.
- Schema version.
- Event type.
- Payload or content-addressed artifact reference.
- Integrity hash.
- Data classification and training-eligibility fields.

Do not rely exclusively on wall-clock order. Device clocks may differ. Preserve timestamps, but use event relationships and per-device sequence numbers when reconstructing sessions.

### Immutable synchronization

Do not synchronize a shared mutable SQLite database or append to one shared object from multiple machines.

Each device periodically closes local event segments and uploads immutable compressed objects. A representative key layout is:

```text
events/v1/{device_id}/{yyyy}/{mm}/{dd}/{segment_id}.jsonl.zst
artifacts/v1/{sha256-prefix}/{sha256}
manifests/capture/v1/{device_id}/{manifest_id}.json
datasets/{dataset_name}/{dataset_version}/manifest.json
training-runs/{run_id}/manifest.json
```

Required synchronization properties:

- Idempotent upload.
- Content hashes verified before local events are marked durable.
- Safe retry after interruption.
- No overwrite of an object with different bytes.
- Local retention until remote durability is confirmed.
- Deterministic union and deduplication by `event_id` and content hash.
- Observable synchronization state and errors.
- Ability to rebuild indexes and datasets from durable raw objects.

Corrections, labels, deletions, and invalidations are new events that reference earlier events. Do not mutate historical capture objects in place.

### Storage abstraction

Define a narrow object-store interface and implement a local-filesystem backend first for tests. Support an S3-compatible backend early, while keeping provider-specific code behind the interface. Candidate durable providers may include Cloudflare R2, Amazon S3, Google Cloud Storage through an adapter, or a self-hosted S3-compatible service. Do not select a provider until requirements and costs have been compared.

Use provider credential chains or environment-based secret injection. Never place credentials in event logs, repository files, dataset objects, or training manifests.

## Capture Schema

Capture observable behavior, not hidden chain-of-thought.

Event types should cover at least:

- Session started and ended.
- User message.
- Assistant response.
- System and developer prompt version references.
- Context and memory references supplied to a model.
- Model request metadata and provider.
- Tool advertised, invoked, completed, denied, or failed.
- Tool arguments and sanitized results.
- File patch proposed, accepted, edited, rejected, or reverted.
- Command, build, test, lint, security scan, and CI outcomes.
- User correction or explicit rating.
- Model response regenerated or abandoned.
- Commit created and later reverted.
- Memory record created, reconciled, superseded, contradicted, or deleted.
- Dataset inclusion, exclusion, and labeling decisions.

Large payloads such as patches, command output, documents, and tool results should be stored as content-addressed artifacts. Events reference their hashes and retain enough metadata to determine whether those artifacts may be synchronized or used for training.

Every model-derived event must record the provider, model identifier, request configuration, and applicable usage or training eligibility. Do not assume output from every commercial model may be used to train another model; provider terms must be reviewed before enabling such examples.

## Privacy and Secret Handling

This system will observe repositories, terminals, prompts, documents, and possibly sensitive client information. Treat capture as a security-sensitive subsystem.

Requirements:

- Redact recognized secrets before remote upload.
- Provide configurable excluded paths, repositories, file types, tools, and sessions.
- Support a visible private/incognito mode that performs no durable capture.
- Do not upload repository contents by default. Prefer hashes, paths, diffs, and explicitly selected artifacts.
- Classify data before synchronization and again before dataset compilation.
- Encrypt data in transit and at rest.
- Support deletion and cryptographic or physical invalidation workflows.
- Never train on events marked excluded, unknown-license, sensitive, or ineligible.
- Make it possible to inspect exactly what a dataset contains.

Capture failures must fail closed for remote upload and training eligibility, but they should not prevent the user from continuing a local session.

## Memory Model

Implement a linked, multi-granularity memory system:

1. **Raw evidence** — immutable messages, tool outcomes, documents, and events.
2. **Memory records** — atomic facts, events, preferences, instructions, decisions, goals, and project constraints.
3. **Topic tracks** — evolving, versioned narratives for recurring projects or subjects.
4. **Scoped profiles** — compact stable context for the user, a repository, a project, or another defined scope.

All derived memories must retain provenance links to supporting evidence. Derived memories are rebuildable materializations, not authoritative truth.

Record reconciliation must distinguish at least:

- Store.
- Skip duplicate.
- Update with additional evidence.
- Merge.
- Supersede while preserving history.
- Contradict without silently choosing a winner.

Do not automatically convert one event into a stable preference. Store temporal validity and distinguish explicit statements from model inference.

Initial agent-facing memory tools should remain small and read-only:

```text
list_topics
read_topic
search_records
get_records
search_evidence
get_evidence
report_memory_problem
```

Memory writes should be handled by a separate, reviewable construction pipeline.

## Dataset Compilation

Raw capture is not automatically training data.

The dataset compiler must:

- Read immutable capture objects from all known devices.
- Validate schemas and integrity hashes.
- Deduplicate by IDs and hashes.
- Reconstruct sessions without depending solely on timestamps.
- Apply deletion, invalidation, and correction events.
- Remove secrets and disallowed content.
- Enforce provider and content training-eligibility policies.
- Assign explicit or inferred labels with strength and provenance.
- Prevent evaluation examples from entering training datasets.
- Produce immutable, versioned datasets with reproducible manifests.

Useful dataset products include:

- Supervised examples from accepted or user-corrected outputs.
- Chosen/rejected preference pairs.
- Successful and unsuccessful tool-navigation trajectories.
- Context-selection examples.
- Patch-selection and repair examples.
- Verifiable tasks with test, build, lint, or execution rewards.

Treat passive signals conservatively. No complaint is not approval. Continuing a conversation is not proof that the previous answer was correct.

## Training Strategy

Do not begin model training until capture, synchronization, dataset validation, and a permanent evaluation suite are working.

Initial targets should be small, specialized models or parameter-efficient adapters for:

1. Memory navigation.
2. Context compilation.
3. Task and model routing.
4. Personal response or patch evaluation.
5. Personal style and engineering preferences, where sufficiently supported.

Prefer supervised fine-tuning and preference optimization before reinforcement learning. Use reinforcement learning only where rewards are objective or carefully validated, such as tests, executable outcomes, or a controlled memory-navigation benchmark.

Given the available hardware, design first for QLoRA or another parameter-efficient method on a 7B–8B open-weight model. Treat larger local models as an optimization experiment, not a prerequisite.

Training jobs must:

- Run only when configured resource thresholds are satisfied.
- Yield or stop when interactive work needs the GPU.
- Be resumable from checkpoints.
- Record code, configuration, base model, dataset manifest, seeds, metrics, and hardware.
- Produce a candidate artifact without automatically replacing the active model.

## Evaluation and Promotion

Never promote a model merely because training completed or training loss decreased.

Maintain permanent and project-specific held-out evaluations covering:

- Correct memory retrieval.
- Temporal changes and superseded facts.
- Contradictory evidence.
- Preference versus one-time event.
- Irrelevant-memory avoidance.
- Appropriate tool selection and stopping.
- Context quality and compression.
- Repository and project isolation.
- Deleted or invalidated information.
- Prompt-injection resistance.
- Coding correctness and regression tests.
- Cost, latency, and unnecessary tool calls.

Promotion flow:

1. Train candidate.
2. Run held-out evaluation.
3. Compare against the current active version and untrained baseline.
4. Run regression and safety tests.
5. Use shadow or opt-in canary sessions.
6. Promote manually until automated gates have a trustworthy history.
7. Preserve immediate rollback to prior versions.

## Initial Delivery Plan

### Phase 0: Discovery and decision

- Document user workflows and must-have tools.
- Evaluate candidate open-source harnesses against a build-from-scratch option.
- Review relevant licenses and model-provider training restrictions.
- Produce an architecture decision record and a small proof of concept.

### Phase 1: Capture-only daily driver

- Implement local append-only event capture.
- Record model, tool, patch, command, and test activity.
- Add explicit accept, reject, edit, and incognito controls.
- Provide human-readable session inspection and export.
- Do not perform training yet.

### Phase 2: Multi-machine durability

- Implement local-filesystem object-store tests.
- Implement the selected remote object-store adapter.
- Simulate two devices producing overlapping sessions and artifacts.
- Prove idempotent upload, offline recovery, deduplication, corruption detection, and deterministic union.

### Phase 3: Memory and dataset compiler

- Build records, topic tracks, scoped profiles, and provenance.
- Compile versioned supervised, preference, navigation, and evaluation datasets.
- Add eligibility, redaction, deletion, and permanent holdout enforcement.

### Phase 4: First personal model

- Train a small memory-navigation or context-selection adapter.
- Compare it with prompted and deterministic baselines.
- Integrate only after it passes evaluation.

### Phase 5: Broader daily-use learning

- Add personal evaluator and routing models.
- Add stronger coding outcome capture.
- Explore preference training and narrowly scoped reinforcement learning.
- Automate candidate training while keeping promotion gated.

## Engineering Practices

- Prefer Python for data pipelines, dataset compilation, evaluation, and training unless an adopted harness makes another language materially better.
- Keep event schemas versioned and backward compatible.
- Use migrations; never silently reinterpret old events.
- Keep storage and model providers behind interfaces.
- Favor deterministic, testable processing over agentic behavior in synchronization, integrity, redaction, and dataset assembly.
- Log decisions and failures without logging secrets.
- Add unit, integration, and recovery tests for every data-path component.
- Preserve user changes in dirty repositories and keep unrelated changes out of patches.
- Do not commit, push, publish, delete remote data, or promote a model without explicit authorization.

## Required Documentation

Keep these documents current as the project evolves:

- `README.md` — installation and normal daily use.
- `docs/architecture.md` — system boundaries and data flow.
- `docs/adr/` — important architecture decisions.
- `docs/event-schema.md` — event types, fields, and versioning.
- `docs/storage-and-sync.md` — object layout, durability, and recovery.
- `docs/privacy.md` — capture exclusions, redaction, deletion, and eligibility.
- `docs/dataset-contract.md` — dataset construction and manifests.
- `docs/evaluation.md` — permanent evaluations and promotion gates.
- `docs/training.md` — supported models, adapters, jobs, and rollback.

## Definition of the First Useful Release

The first useful release does not need to train a model. It must:

- Be usable for ordinary chat or agentic programming on both machines.
- Capture complete observable interaction and outcome events locally.
- Continue working while offline.
- Synchronize immutable segments and selected artifacts to durable object storage.
- Deterministically combine data from both machines.
- Expose captured sessions for inspection and correction.
- Produce a validated, redacted, versioned dataset manifest.
- Demonstrate that no ineligible, excluded, or evaluation data enters the dataset.

Once this foundation is trustworthy, training becomes an incremental capability rather than a gamble with an opaque pile of logs.

## Decisions made since this plan was written

Recorded as ADRs so plan and code agree: `docs/adr/0002-decision-contract.md`
(decision/memory events and foreign emitters), `docs/adr/0003-shared-memory-sync-and-access.md`
(object-store sync, the fail-closed upload policy, the read-only access layer, lexical-first
search, Hindsight dropped), and `docs/memory-model.md` (how the memory model above maps onto
the implemented episodes/nodes/relationships and what is not built yet). Phase 3 and the
training safety scaffolding are in `docs/adr/0004-datasets-memory-records-and-training-scaffolding.md`,
`docs/dataset-contract.md` and `docs/training.md` (no trainer exists yet).
