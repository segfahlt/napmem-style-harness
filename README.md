# napmem

Local-first, append-only capture of coding-agent interaction, tool-use, and
outcome data. Phase 1 of the napmem-style-harness project: a **capture-only
daily driver** -- no training, no sync, no dataset compilation yet (those
are later phases; see `Agents.md` and `docs/adr/0001-harness-selection.md`).

napmem itself is harness-agnostic: a thin per-harness *adapter* maps native
events onto one canonical event schema (`docs/event-schema.md`). Phase 1
ships the OpenHands adapter only; opencode (Phase 2) and OpenClaw (Phase 3)
plug into the same recorder/store/CLI without rewriting it.

## Install

Requires Python >= 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Core napmem (config, recorder, segment store, artifact store, CLI) has no
dependency on any coding-agent harness. To actually run a captured OpenHands
conversation, install the optional extra:

```bash
uv sync --extra openhands
```

## Quickstart

All runtime data (device identity, event segments, artifacts, error log)
lives under `~/.napmem` by default. Override with `NAPMEM_HOME` -- useful
for isolated tests/demos:

```bash
export NAPMEM_HOME=$(mktemp -d)
```

Run a single-turn, fully-captured OpenHands conversation (requires the
`openhands` extra and a model API key -- see `--help` for provider/API-key
options):

```bash
uv run napmem demo-openhands --model deepseek/deepseek-chat --provider deepseek "Say hello"
```

Inspect what got captured:

```bash
uv run napmem sessions list
uv run napmem sessions show <session_id>
```

Explicitly annotate a captured event (accept/reject/edit/correct/rate --
these are always new events referencing the original, never in-place
edits):

```bash
uv run napmem accept <event_id> --note "used as-is"
uv run napmem rate <event_id> --score 5
```

Assemble a session's raw events into an episode, then record structured
nodes and typed relationships on top of it (see
`docs/episode-architecture.md` -- these are a separate, regenerable derived
layer; raw capture above is never touched by any of this):

```bash
uv run napmem episodes assemble <session_id>
uv run napmem nodes add --episode <episode_id> --type constraint --content "must be idempotent"
uv run napmem nodes add --episode <episode_id> --type decision --content "inspect output instead of a marker file"
uv run napmem relate <decision_node_id> <constraint_node_id> --type satisfies --reason "no marker file created"
uv run napmem episodes show <episode_id>
```

Export a session as a portable, self-contained JSONL bundle:

```bash
uv run napmem export <session_id> --out session.jsonl --include-artifacts
```

Run a private session with **zero durable capture** (device identity is
still written -- see `docs/privacy.md` for why -- but nothing under
`events/` or `artifacts/` is touched):

```bash
uv run napmem demo-openhands --model deepseek/deepseek-chat --incognito "..."
```

Check the health of local capture state (recovers any segments left behind
by an unclean shutdown):

```bash
uv run napmem doctor
```

## Documentation

- `docs/architecture.md` -- system boundaries and data flow.
- `docs/event-schema.md` -- event types, fields, versioning, and the
  integrity-hash recipe.
- `docs/episode-architecture.md` -- the derived-data layer: episodes,
  nodes, typed relationships, and how they stay separate from and
  regenerable out of raw capture.
- `docs/storage-and-sync.md` -- on-disk object layout, durability,
  recovery.
- `docs/privacy.md` -- capture exclusions, redaction, incognito mode, and
  training eligibility.
- `docs/adr/0001-harness-selection.md` -- why OpenHands, and the phased
  multi-harness plan.

## Development

```bash
uv sync --extra openhands
uv run pytest
```
