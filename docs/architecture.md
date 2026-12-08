# Architecture

This document covers how capture works today: the daily-driver chat, the
capture pipeline and the local store. Sync, memory search, datasets and the
training scaffolding are built on top of it and have their own pages (see the
README's Documentation list). See `Agents.md` for the full multi-phase mission
and `docs/adr/0001-harness-selection.md` for why OpenHands is the first
delivery vehicle. A second, parallel layer sits on top of this one:
`docs/episode-architecture.md` covers episode assembly and the derived-data
tree (episodes/nodes/relationships) built from these raw events without
changing anything described below.

## The one seam that matters: harness-agnostic capture

ADR 0001's framing: the coding-agent harness (OpenHands today; OpenClaw as an additional capture channel in Phase 3;
CFPairAgent and DSH as further producers -- opencode was retired from the plan,
see ADR 0001's amendment) is a
*delivery vehicle* for the capture/memory/dataset system, not the product
itself. Concretely, that means napmem is built around one seam:

```
 harness-native events                napmem-native events
┌─────────────────────┐   thin per-  ┌──────────────────────┐
│ OpenHands: Conversation│  harness   │  EventEnvelope        │
│  callbacks=[...]      │─ adapter ─▶│  (one canonical schema)│
│ (other harnesses: their │            │                        │
│  adapter or emitter)    │            └──────────┬─────────────┘
└─────────────────────┘                          │
                                                   ▼
                                    EventRecorder.record(...)
                                    (fail-open, single write path)
                                                   │
                                    ┌──────────────┴──────────────┐
                                    ▼                              ▼
                          SegmentStore                    ArtifactStore
                    (append-only JSONL,              (content-addressed,
                     rotate + compress)                sha256-sharded)
```

Everything left of the adapter boundary is harness-specific: the *capture*
mapping lives only in `src/napmem/adapters/openhands.py`. Everything right of
it is harness-agnostic and does not change when another harness is added.
(The daily-driver front end does use the OpenHands SDK in more places --
`cli/main.py`, `cli/profiles.py`, `cli/tui/`, `mcp.py` and
`derived/extract.py` -- but none of those change what is captured or how it
is stored.)

## Module map

```
src/napmem/
  config.py        napmem_home() resolution (NAPMEM_HOME override), shared paths
  device.py         persistent device_id (plain uuid4, not machine-derived)
  sequence.py       per-device monotonic seq counter (fixed-width, fsync'd)
  locking.py        portable (flock / msvcrt) device_lock() + liveness locks; osutil.py = other OS differences
  events/
    envelope.py      EventEnvelope, EventType, classification/eligibility enums
    hashing.py        the integrity-hash recipe (see docs/event-schema.md)
    scrubber.py        basic regex secret scrubber, applied before anything hits disk
  artifacts/store.py  content-addressed artifact store (sha256-sharded)
  store/segment_store.py  append-only JSONL segments: rotation, crash recovery
  recorder.py           EventRecorder -- the single fail-open write path
  annotations.py        accept/reject/edit/correct/rate/label -- new events, never mutation
  imports.py            verify + store events captured by another runtime (all-or-nothing)
  contract_vectors.py   generates the cross-language hash/scrubber fixtures
  evaluation.py         scores decision.made against decision.labeled (read-only)
  adapters/
    base.py              shared, harness-agnostic adapter helpers
    openhands.py          the only OpenHands-specific file
  query.py               read-side raw-event scanning helpers (no index; see below)
  mcp.py                 persistent MCP-server config (NAPMEM_HOME/mcp.json)
  session_registry.py    resume metadata: napmem session_id -> OpenHands conversation identity
  derived/                episode/node/relationship layer -- see docs/episode-architecture.md
    record.py              DerivedRecord: the derived-layer's frozen, hashed envelope
    recorder.py             fail-loud writer (record_episode/record_node/record_relationship)
    assembler.py             episode assembly: whole session, or only the events since the last run (cursor.py)
    labels.py                human labels on episodes/nodes/records (docs/labelling.md)
    store.py, query.py       storage/read-side helpers, mirroring events/ and query.py
    extract.py               model-based node/relationship proposals -- see docs/episode-architecture.md
  sync/                    object-store sync (docs/storage-and-sync.md): ObjectStore, local + S3/R2, push/pull, policy gate
  memory/                  read-only search index, agent tools, MCP server (docs/memory-model.md)
  datasets/                dataset compiler (docs/dataset-contract.md)
    policy.py               fail-closed dataset policy (hashed into every manifest)
    loader.py, sessions.py   validated/deduplicated corpus; sessions rebuilt without trusting timestamps
    governance.py            order-independent, restrictive-wins eligibility/invalidation resolver
    products.py              candidate builders (sft, preference, verifiable, decision, trajectory)
    compiler.py              the one central gate; splits.py = permanent hash-chained train/eval ledger
    store.py, audit.py       immutable versioned datasets; verify + independent audit
  models/                  model registry (hash-chained) + promotion gates (docs/training.md)
  training/                job spec + preflight, resource guard, resumable runner (no real trainer yet)
  web/label_server.py      local labelling web page (`napmem labels serve`)
  activity.py, recap.py, status.py, settings.py, modes.py, chat_signals.py, responses.py,
  model_params.py, versions.py   chat-side helpers (activity log, resume recap, `napmem status`,
                                 saved settings, /mode, feedback signals, SDK version check)
  cli/
    main.py                 `napmem` Typer CLI (chat, sessions, episodes, annotations, ...)
    nsh.py                  the `nsh` entry point (= `napmem chat --tui` by default)
    profiles.py, onboarding.py   named model/provider profiles (LLMProfileStore-backed) and first-run setup
    chat_input.py, chat_signals_cmd.py   in-chat slash commands, completion menu, feedback commands
    sync.py, memory.py, datasets.py, models.py   the `sync`, `memory`, `data`/`datasets`, `train`/`models` sub-commands
    tui/                    the full-screen Textual front end used by `nsh` / `--tui`
```

`napmem demo-openhands` stays a single-turn, verification-only demo of the
capture plumbing. `napmem chat` is the actual interactive daily-driver --
same underlying `captured_conversation`, looped, with a
`TerminalEchoCallback` (also in `adapters/openhands.py`) printing the
conversation live via an additive `extra_callbacks` seam that
`demo-openhands` doesn't use. `chat` also auto-assembles (and, unless
`--no-extract`, auto-extracts) an episode when the session ends, and
supports switching models mid-session via `/profile <name>` -- see
`docs/episode-architecture.md` for both.

The chat window shows the *conversation*, not the agent's internals: the
assistant's answers and the user's turns are kept, while tool calls,
observations and private reasoning are routed by `napmem.activity.ActivityLog`
to a per-session file (`NAPMEM_HOME/activity/<session_id>.log`, flushed per
line, ANSI-stripped). Both the line-mode `TerminalEchoCallback` (given an
activity log, tool lines go to it and only answers stay on stdout) and the
opt-in `--tui`/`nsh` Textual front-end (`cli/tui/`: a visualizer that mounts
colorized turns + Markdown and streams tool detail to the same log, with a
`Ctrl-A` panel that tails it) share that one sink. `--activity off` or
`--incognito` writes nothing; `/activity` prints the path for a separate
`tail -f`.

Two napmem-side storefronts extend that driver:

- **MCP servers** (`napmem.mcp`): registered once via `napmem mcp add`,
  persisted at `NAPMEM_HOME/mcp.json` (`0600`), and attached to every
  `Agent` as `mcp_config`. OpenHands turns each enabled server into agent
  tools at run time, and re-connects the same servers when a conversation is
  resumed. Because the SDK connects lazily on the *first* turn, `chat` calls
  `mcp.prewarm` during startup (before the prompt) so the first-time `uvx`
  resolve and server start happen then, not mid-conversation; the stdio
  servers' startup banner (written to stderr) is diverted -- discarded during
  prewarm, and sent to the activity log for the real first-turn connect -- so
  it never prints into the chat window.
- **Session resume** (`napmem.session_registry`): every `chat` run writes a
  small `sessions.json` sidecar mapping its napmem `session_id` to the
  OpenHands conversation identity (conversation UUID + persistence dir +
  workspace). `napmem chat --resume <session_id>` reopens that conversation
  in place -- OpenHands reloads its persisted event tree and the same working
  directory, while capture keeps appending to the *same* napmem session. On
  exit each run assembles an episode of only the events added since the last
  assembly (a cursor in `derived_assembly.json`, advanced only on a clean
  exit), so a resumed session yields one episode per cleanly exited run; `napmem episodes assemble <session_id>` builds a single
  episode over the whole session. Each entry also carries an
  `archived` bit; `napmem chat` (no `--resume`/`--new`) offers to continue the
  most recent non-archived session for the workspace (`latest_active_session`),
  giving "walk back in and keep going" without a manual id lookup, and
  `/archive` / `napmem sessions archive <id>` parks a thread so that heuristic
  skips it -- pure metadata, reversible via `--unarchive`.

## Data flow: a captured OpenHands session

1. `napmem demo-openhands` (single-turn) or `napmem chat` (interactive,
   looped) builds an OpenHands `Agent`/`LLM` and calls
   `napmem.adapters.openhands.captured_conversation(...)`.
2. That context manager constructs an `EventRecorder` for the session (or,
   if `incognito=True`, one whose `record()` is an unconditional no-op),
   wraps it in `OpenHandsCaptureCallback`, and passes the callback into a
   real `Conversation(callbacks=[callback])`.
3. OpenHands invokes the callback **synchronously**, once per native event,
   inside its own agent loop (confirmed in the PoC this plan is based on:
   `Conversation(callbacks=[...])` accepts `Callable[[Event], None]`).
4. The callback's dispatch table (keyed on `type(event).__name__`) maps
   each native event onto zero, one, or two `EventType`s (e.g. an
   `ActionEvent` on the file-editor tool produces both `tool.invoked` and
   `patch.proposed`) and calls `recorder.record(...)` for each.
5. `EventRecorder.record()`:
   - scrubs known secret patterns out of the payload and any large content
     (`events/scrubber.py`),
   - stores large content (diffs, command output, system prompts) in the
     artifact store, keeping `payload` small,
   - under a single `device_lock()` critical section: allocates the next
     per-device `seq`, builds the frozen, hashed `EventEnvelope`, and
     appends it as one JSON line to the active segment,
   - and swallows **any** exception along the way, logging it (never
     payload content) to `capture.errors.log` -- a capture bug must never
     abort the user's live session (see `recorder.py`'s module docstring).
6. OpenHands emits no native session-end signal, so `session.started` /
   `session.ended` are driven explicitly by `captured_conversation`'s
   `with` block, including on the exception path (`session.ended` with
   `status="error:<ExceptionType>"` before the exception re-raises).

## Local-first, fail-open, incognito-capable

Three properties run through the whole design, per `Agents.md`:

- **Local-first**: every event is written to `~/.napmem` before anything
  else happens. Capture itself never needs the network. What does: the model
  provider the agent talks to; extraction, which `chat` runs on exit unless
  `--no-extract`; `doctor`'s PyPI version check unless `--offline`; and
  `napmem sync` to S3/R2, only when you run it.
- **Fail-open for capture**: a broken disk, a corrupted sequence file, or
  any other internal capture failure must never abort or corrupt the
  user's live session -- see `recorder.py`. This is explicitly *not* the
  behavior of `annotations.annotate()`, which is a direct, interactive CLI
  action the user is waiting on and should see failures for (also, per
  `Agents.md`: "Capture failures must fail closed for remote upload and
  training eligibility" -- silently swallowing an annotation write would
  violate that for a signal a human explicitly asked to be durable).
- **Incognito**: `EventRecorder(incognito=True)` never constructs a
  `SegmentStore`, `DeviceSequence`, or `ArtifactStore`, and `record()`
  short-circuits to `None` before touching any of them. Zero bytes are
  written under `events/` or `artifacts/` -- verified in
  `tests/integration/test_incognito.py` via before/after directory
  snapshot diffing. `device.json` is the one exception (see
  `docs/privacy.md`).

## Indexes

`napmem sessions list/show`, `napmem export` and `napmem.derived.query` scan
the `.part`/`.zst` segment files and `derived/v1` directly; there is no index
behind them (a deliberate simplification at personal-scale volume). The one
index is the memory-search index, a disposable SQLite FTS5 database at
`NAPMEM_HOME/index/v1/memory.sqlite` (`napmem memory index` rebuilds it; see
`docs/memory-model.md`).

## Wishlist / TODO (ideas, not built)

- **`git` and `gh` (GitHub CLI)** — use via the native `terminal` tool (the model
  runs `git …` / `gh …` directly); no dedicated tool. A wrapped tool would add
  schema cost every call for capability `terminal` already provides, and would
  only cover what we coded. Revisit *only* if a concrete gap appears (e.g.
  fumbling multi-line commit messages, or wanting a guarded read-only variant) —
  then build a narrow tool for that one case. `gh` needs the binary installed and
  authenticated on the box.
- **Model/version provenance** carried into datasets (episodes already roll up
  models/providers; see `docs/training.md`).
