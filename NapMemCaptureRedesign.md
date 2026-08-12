# NapMem Experience Capture Redesign

You are working on the existing NapMem repository.

NapMem is currently an experimental personal AI harness whose purpose is to capture useful long-term training data while I perform real engineering and knowledge-work tasks with AI agents. The project is still early enough that its data-capture architecture can be redesigned.

Your task is to inspect the existing implementation and redesign the capture subsystem so that NapMem preserves **structured experience**, not merely prompt/response conversations.

## Why

Traditional fine-tuning can use simple records such as:

```text
context -> response
```

However, future representation-learning techniques may benefit from richer information about:

- objectives
- constraints
- observations
- decisions
- alternatives
- corrections
- contradictions
- causal dependencies
- tool use
- failures
- outcomes
- preference relationships
- counterfactual variations

There is emerging research around explicitly shaping internal model representations or latent geometry for reasoning. We do NOT know what future training algorithm or data format will ultimately be useful.

Therefore:

> NapMem must preserve enough raw and structured information that future training datasets can be derived from it without having to predict today's eventual training methodology.

Do not implement a speculative "geometric reasoning" algorithm.

Do not make NapMem dependent on Sophontic or any other research project.

Instead, design a durable experience-capture architecture from which SFT, preference learning, distillation, contrastive learning, counterfactual datasets, reasoning graphs, and future representation-learning datasets can be generated.

---

# Core Architectural Principle

Treat the fundamental unit of NapMem as an:

## Experience Episode

An episode represents one coherent unit of work.

Examples:

- implementing a feature
- debugging a failure
- choosing an architecture
- answering a technical question
- modifying a design
- evaluating alternatives
- fixing a test
- investigating an operational incident

An episode may span multiple prompts, model responses, tool calls, commands, edits, tests, errors, corrections, and decisions.

Do not assume one chat turn equals one episode.

---

# Preserve Raw Data

Raw observed events must be preserved as faithfully as practical.

The raw event stream should be append-only or otherwise immutable in normal operation.

Examples of raw events include:

- user messages
- assistant messages
- model/provider metadata
- tool calls
- tool results
- shell commands
- command results
- file modifications
- diffs
- compiler output
- test output
- errors
- user corrections
- explicit accept/reject actions
- agent actions
- timestamps
- repository/branch/commit context where available

Derived interpretations must NOT overwrite raw observations.

Use an architecture conceptually similar to:

```text
Raw Events
    |
    v
Episode Assembly
    |
    v
Structured Interpretation
    |
    +----> SFT Dataset
    |
    +----> Preference Dataset
    |
    +----> Contrastive Dataset
    |
    +----> Counterfactual Dataset
    |
    +----> Reasoning Graph
    |
    +----> Future Training Formats
```

The exact implementation should fit the existing NapMem architecture.

---

# Experience Episode Model

Design a versioned schema capable of representing at least the following concepts.

## Identity and Provenance

- episode_id
- schema_version
- machine/source identifier
- harness/provider/model
- project/repository
- branch/commit where applicable
- start/end timestamps
- parent episode or related episode IDs if applicable

## Objective

What was being attempted?

Examples:

- fix login failure
- implement idempotent conversion
- select database architecture
- diagnose USB errors

Objectives may initially be inferred and later corrected.

## Context

Relevant observable context available during the episode.

Do not blindly duplicate enormous context windows. Preserve references where appropriate.

## Constraints

Explicit or inferred constraints that affected the solution.

Examples:

```text
must be idempotent
cannot leave marker files
must run locally
8 GB GPU available
must preserve API compatibility
do not change database schema
```

Constraints should support provenance back to the event from which they were derived whenever possible.

## Observations / Evidence

Facts discovered while solving the problem.

Examples:

```text
test X failed with error Y
journal contained error -71
file already exists
dependency version is 4.2
```

## Candidate Decisions / Alternatives

Capture alternatives considered when they are observable.

Example:

```text
A: add marker files
B: inspect existing output
C: always regenerate
```

Do not fabricate alternatives merely to make the dataset look richer.

## Decisions

Capture choices actually made.

Where possible associate a decision with:

- supporting evidence
- applicable constraints
- rejected alternatives
- later outcome

## Actions

Observable actions such as:

- file edited
- command executed
- dependency installed
- test run
- API called
- configuration changed

## Results / Outcomes

Capture what happened after actions and decisions.

Examples:

```text
tests passed
application launched
user rejected result
build still failed
performance improved
solution abandoned
```

Distinguish between:

- immediate result
- eventual episode outcome

## Corrections

Corrections are especially valuable.

Represent:

```text
original assumption/decision
        |
        v
correction
        |
        v
reason/evidence
        |
        v
replacement assumption/decision
```

Examples include:

- user corrects agent
- tool output disproves assumption
- failing test disproves implementation
- agent revises its own earlier conclusion

## Preferences

Capture observable preference relationships when justified by the episode:

```text
preferred_solution > rejected_solution
```

Include the reason when observable.

Do not infer personal preferences from a single arbitrary choice unless evidence supports doing so.

---

# Relationships Are First-Class Data

The system should be capable of representing relationships between episode elements.

Useful relationship types may include:

```text
supports
contradicts
causes
depends_on
constrained_by
satisfies
violates
corrects
supersedes
derived_from
alternative_to
preferred_over
resulted_in
failed_because
verified_by
```

Do not hard-code the system so tightly to this initial vocabulary that future relationship types require major migrations.

A graph database is NOT automatically required.

A relational, document, event, or hybrid representation may be preferable.

Choose based on the existing architecture and justify the choice.

---

# Reasoning Data Without Hidden Chain-of-Thought

Do NOT attempt to capture or depend upon private model chain-of-thought.

NapMem should capture observable evidence of reasoning such as:

- proposed plans
- stated assumptions
- explicit rationale summaries
- decisions
- alternatives
- tool calls
- corrections
- results
- user feedback
- artifact changes

If a model exposes an explicit user-visible rationale or structured decision summary, it may be stored as ordinary output.

The architecture must not depend on access to hidden internal reasoning traces.

---

# Counterfactual and Contrastive Dataset Support

Design the architecture so a future offline process can generate paired examples such as:

```text
Original constraint:
Must support only one local user.

Decision:
SQLite is acceptable.
```

versus:

```text
Counterfactual constraint:
Must support 100 concurrent distributed workers.

Decision:
SQLite is acceptable?
```

The capture system itself should NOT aggressively invent counterfactuals during normal operation.

Instead, preserve enough structure that a later dataset-generation process can safely create and validate them.

Particularly valuable source material includes:

- corrected assumptions
- accepted vs rejected solutions
- failed vs successful implementations
- changed requirements
- changed constraints
- before/after fixes
- contradictory evidence
- decisions reversed by new evidence

These create naturally grounded contrastive pairs.

---

# Raw vs Derived Data

Explicitly separate:

## Raw

Observed events that actually occurred.

## Derived

Machine- or model-generated interpretation of those events.

Examples of derived fields:

- inferred objective
- extracted constraints
- reasoning graph
- summarized outcome
- preference pair
- importance score
- semantic tags
- counterfactual candidates

Every derived artifact should contain provenance including:

- source episode
- source event(s)
- derivation version
- model/tool used if applicable
- timestamp

Derived data must be regenerable.

This separation is a hard requirement.

---

# Schema Evolution

Assume NapMem may run for years.

Design for schema evolution from day one.

Requirements:

- explicit schema versions
- migration strategy
- backwards-readable historical records where practical
- avoid destructive migrations of raw data
- derived datasets can be rebuilt
- new event and relationship types can be introduced later

We are intentionally collecting data today for training methods that may not yet exist.

Durability is more important than optimizing exclusively for the current POC.

---

# Multi-Machine Collection

NapMem will operate on more than one development machine.

The data architecture must support eventual merging or synchronization into common long-term object storage.

Avoid designs that require globally coordinated sequential IDs.

Prefer collision-resistant identifiers such as UUIDv7, ULID, or another justified approach.

Records should preserve their source machine/session identity.

Design synchronization so independent machines can capture experiences offline and merge them later without corrupting historical data.

Do not build unnecessary distributed-system complexity for the initial POC.

---

# Privacy and Secrets

Training capture must not casually turn secret material into permanent training data.

Design extension points or initial safeguards for identifying/excluding items such as:

- passwords
- API keys
- tokens
- private keys
- credentials
- environment secrets
- other explicitly configured sensitive material

Do not silently remove arbitrary technical content.

Where sanitization occurs, preserve metadata indicating that content was redacted and why.

---

# Storage Philosophy

The canonical long-term asset should be:

> high-fidelity experience data

NOT:

> today's embeddings

Embeddings, vector indexes, graph projections, SFT JSONL, DPO pairs, etc. are derived products.

They must be rebuildable from canonical data.

Do not make a particular embedding model part of the permanent storage contract.

---

# Performance

Capture should interfere as little as possible with interactive agent work.

Prefer:

```text
capture raw event quickly
        |
        v
persist
        |
        v
perform expensive enrichment asynchronously/off critical path
```

If the current architecture cannot support that cleanly yet, establish interfaces allowing it later.

Do not introduce unnecessary infrastructure simply to satisfy an imagined production-scale requirement.

NapMem is currently a personal experimental harness.

---

# What I Want You To Do

## Phase 1 - Audit

Inspect the existing NapMem repository.

Identify:

1. current capture flow
2. current persistence model
3. session/conversation abstractions
4. model/provider abstractions
5. tool-call capture
6. file/command capture if present
7. places where information is currently discarded
8. coupling that would prevent richer episode capture

Do not immediately rewrite the project.

## Phase 2 - Design

Create a concise technical design describing the proposed evolution.

Include:

- architecture
- raw event model
- episode model
- derived artifact model
- relationship representation
- provenance strategy
- versioning
- multi-machine identity/sync considerations
- migration from current storage
- what should be implemented now
- what should explicitly be deferred

Favor the smallest architecture that preserves future optionality.

## Phase 3 - Implementation Plan

Produce a file-by-file implementation plan.

For each change specify:

```text
file
purpose
change
dependencies
migration impact
```

Reuse existing abstractions when they are adequate.

Do not perform a gratuitous rewrite.

## Phase 4 - Implement

After the design is coherent, implement the minimum practical version.

The initial implementation should prioritize:

1. immutable/high-fidelity raw event capture
2. versioned schemas
3. episode identity
4. event-to-episode association
5. explicit corrections/feedback where observable
6. provenance
7. clean separation between canonical and derived data

More advanced automated semantic extraction can be deferred if needed.

## Phase 5 - Validate

Create tests demonstrating at minimum:

- a simple successful episode
- an episode containing a failed action followed by a correction
- an episode containing a user rejection and replacement solution
- records from two machines can coexist without ID collision
- schema version is persisted
- derived data points back to its source data
- raw records remain unchanged when derived interpretation changes
- sensitive-field handling works as designed

---

# Important Constraints

Do not:

- claim compatibility with Sophontic
- invent Sophontic's proprietary methodology
- train a model as part of this task
- introduce a graph database merely because relationships are graph-shaped
- require embeddings to read canonical historical data
- depend on hidden chain-of-thought
- throw away existing NapMem data
- unnecessarily rewrite working harness code
- overengineer for SaaS or multi-user scale

Do:

- preserve information
- preserve provenance
- make derived representations replaceable
- make the schema evolvable
- favor simple composable abstractions
- maintain backwards compatibility where reasonably possible
- document architectural decisions and tradeoffs

---

# Success Criterion

When finished, NapMem should be capable of recording an episode like:

```text
Objective:
Create an idempotent media conversion process.

Constraint:
Do not use marker files.

Proposal A:
Write a .done marker after conversion.

User correction:
Marker files are explicitly prohibited.

Proposal B:
Inspect target output and determine whether work is already complete.

Action:
Implementation changed.

Outcome:
Accepted and working.
```

and retain enough machine-readable structure to later derive:

```text
Constraint -> invalidates -> Proposal A
Proposal A -> corrected_by -> User correction
Proposal B -> satisfies -> Constraint
Proposal B -> preferred_over -> Proposal A
Action -> implements -> Proposal B
Outcome -> validates -> Proposal B
```

without losing the original raw conversation, commands, results, or provenance.

The important deliverable is not this exact graph.

The important deliverable is an architecture that preserves enough grounded experience that this graph, a preference pair, an SFT example, a contrastive example, or an as-yet-unknown future representation-learning dataset can all be generated later.