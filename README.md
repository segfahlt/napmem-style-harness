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

Every command below is shown as `uv run napmem ...`, which activates the
project's virtualenv for that one command. If you'd rather not type `uv run`
every time, activate it once per shell instead and drop the prefix:

```bash
source .venv/bin/activate
napmem sessions list   # etc.
```

## Quickstart

All runtime data (device identity, event segments, artifacts, error log)
lives under `~/.napmem` by default. Override with `NAPMEM_HOME` -- useful
for isolated tests/demos (only lasts for that one shell session):

```bash
export NAPMEM_HOME=$(mktemp -d)
```

**One-time setup** -- save a named model profile so you never have to type
`--model`/`--provider` again:

```bash
uv run napmem profile save mine --model deepseek/deepseek-chat
uv run napmem profile use mine
```

**Then just chat.** `chat` is the actual daily-driver: a real, multi-turn
interactive session, fully captured, that automatically turns itself into
an episode (and runs model-based extraction against it) the moment you end
it -- nothing further to run by hand. Type `exit`/`quit` or press Ctrl-D to
end the session; `/profile <name>` switches models mid-conversation,
`/profiles` lists saved ones, `/help` lists in-session commands:

```bash
uv run napmem chat
```

```
workspace=/tmp/napmem-chat-xxxx  model=deepseek/deepseek-chat  (type 'exit'/Ctrl-D to end, '/help' for in-session commands)
> ...have your conversation...
> exit
done. workspace=/tmp/napmem-chat-xxxx
assembled episode 01H... from 8 event(s)
extracted 3 node(s), 2 relationship(s)
```

In-session commands let you inspect things without leaving the session:

- `/profile <name>` / `/profiles` -- switch or list model profiles
- `/mcp` -- list registered MCP servers without leaving chat
- `!<command>` -- run a shell command in the session's workspace on the host
  (e.g. `!ls`, `!git status`, `!grep ...`); handy for peeking at the same
  files the agent sees. Output goes straight to your terminal and is *not*
  captured as napmem events (it's you inspecting your own machine, not an
  agent action).
- `/help` -- full list

```bash
uv run napmem episodes show   # defaults to the episode chat just produced
```

Pass `--no-extract` to still auto-assemble but skip the extraction step
(no API call spent); `--incognito` skips both entirely (nothing was
captured to act on).

### Resuming a dropped session

Every `chat` session records its OpenHands conversation identity (OpenHands
persists its own event tree under `NAPMEM_HOME/openhands_state`, separately
from napmem's raw capture). That means if you get dropped mid-session, you
can pick the thread right back up -- same working directory, same file
state, same conversation history for the model -- and capture keeps
appending to the *same* napmem session, so final assembly is one episode:

```bash
uv run napmem sessions list                      # find the [resume] session_id
uv run napmem chat --resume <session_id>
```

Model/provider on the resume line can differ from the original run (only
the tool set must match OpenHands' persisted tree); omit them to continue
with whatever the original profile resolved to.

### Attaching MCP servers

Register MCP servers once -- OpenHands turns each enabled one into agent
tools on every `chat`/`demo-openhands` run, and reconnects the same servers
on a resumed session:

```bash
# stdio server
uv run napmem mcp add time --command npx --arg @modelcontextprotocol/server-time

# remote (streamable-http) server
uv run napmem mcp add search --url https://mcp.example.com/mcp --transport http

uv run napmem mcp list       # see what's registered
uv run napmem mcp remove time
```

Server config (including any `--env`/`--header` credentials) lives at
`NAPMEM_HOME/mcp.json`, written `0600`. Use `--disabled` to keep a server
configured without connecting it.

### Under the hood / more control

Everything `chat` does automatically is also available as separate,
explicit commands, if you want to drive a specific step yourself:

```bash
uv run napmem sessions list
uv run napmem sessions show <session_id>

uv run napmem episodes assemble <session_id>
uv run napmem episodes extract [<episode_id>] --dry-run   # preview, nothing written
uv run napmem episodes extract [<episode_id>]              # both default to the latest

uv run napmem nodes add --episode <episode_id> --type constraint --content "must be idempotent"
uv run napmem relate <from_id> <to_id> --type satisfies --reason "..."
uv run napmem episodes show [<episode_id>]
```

Explicitly annotate a captured event (accept/reject/edit/correct/rate --
these are always new events referencing the original, never in-place
edits):

```bash
uv run napmem accept <event_id> --note "used as-is"
uv run napmem rate <event_id> --score 5
```

Export a session as a portable, self-contained JSONL bundle:

```bash
uv run napmem export <session_id> --out session.jsonl --include-artifacts
```

Run a private session with **zero durable capture** (device identity is
still written -- see `docs/privacy.md` for why -- but nothing under
`events/` or `artifacts/` is touched):

```bash
uv run napmem chat --incognito
```

`demo-openhands` is a thin, single-turn, verification-only demo of the
capture plumbing (not something you'd actually use day to day -- that's
`chat`):

```bash
uv run napmem demo-openhands --profile-name mine "Say hello"
```

Check the health of local capture state (recovers any segments left behind
by an unclean shutdown, for both the raw and derived trees):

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
