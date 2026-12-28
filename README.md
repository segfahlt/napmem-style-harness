# napmem

Local-first, append-only capture of coding-agent interaction, tool-use, and
outcome data. You work with a coding agent (OpenHands) in your terminal; napmem
records the session, turns it into episodes, lets you rate and correct the
agent's work, and compiles that into training datasets you can audit. It also
provides memory search (CLI and MCP) and sync between machines through S3/R2.
**Nothing is trained yet**: the training and model-promotion scaffolding exists,
but no real trainer does (`docs/training.md`). The full plan is in `Agents.md`
and `docs/adr/0001-harness-selection.md`.

napmem itself is harness-agnostic: a thin per-harness *adapter* maps native
events onto one canonical event schema (`docs/event-schema.md`). Today
napmem ships the OpenHands adapter, plus `napmem import` for events captured
by other runtimes (e.g. CFPairAgent); further harnesses plug into the same
recorder/store/CLI without rewriting it.

## Install

**New here? Follow `setup.md`**: prerequisites, install, API key and first chat, with
commands for Windows (PowerShell) and Linux/WSL. In short, with Python >= 3.12 and
[uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/segfahlt/napmem-style-harness.git   # private repo: you need access
cd napmem-style-harness
uv sync --extra openhands --extra tui
uv run napmem chat
```

Runs on **native Windows, native Linux and WSL** (`docs/platforms.md`). Core napmem
(recorder, stores, CLI) has no dependency on any coding-agent harness; the `openhands`
extra is what lets you chat, and `tui` adds the full-screen interface.

Every command below is shown as `uv run napmem ...`, which runs it in the project's
virtualenv. To drop the prefix, activate the environment once per shell
(`.venv\Scripts\Activate.ps1` in PowerShell, `source .venv/bin/activate` in bash), or
install the `napmem`/`nsh` commands globally (`setup.md`, step 6).

## Quickstart

napmem's runtime data (device identity, captured events, artifacts, episodes,
settings) lives under `~/.napmem` (`C:\Users\<you>\.napmem` on Windows). Saved model
profiles, **including API keys**, live in OpenHands' store, `~/.openhands/profiles/`.
`NAPMEM_HOME` and `OH_PERSISTENCE_DIR` move them, e.g. for a throwaway test (see
`setup.md`, "Where things live").

**One-time setup** happens inside the console: the first time you run `napmem chat`
with no model configured, it asks which provider you use (providers whose API key is
already in your environment, e.g. `DEEPSEEK_API_KEY`, are offered first), asks for the key
if it doesn't have one (shown as `*` so you can see a paste landed), then **lists the models your key can use** to
choose from (type a number, a name, or part of a name to narrow a long list). The choice
is saved as your default profile, so the next start asks nothing. A configured model with
no key gets the same treatment: it asks for the key and offers to keep it.
Non-interactive runs (scripts, pipes) keep the plain error. Everything it does is also
available as commands for scripting:

```bash
uv run napmem profile save mine --model deepseek/deepseek-flash
uv run napmem profile use mine
```

### API keys come from the environment

napmem reads a provider's key from `<PROVIDER>_API_KEY` (e.g. `DEEPSEEK_API_KEY`), from a
key you saved into a profile, or from `--api-key` on the command line. Set the env var in
the shell you launch from:

```bash
# Linux / WSL (bash/zsh) -- put this in ~/.bashrc to persist
export DEEPSEEK_API_KEY=sk-...

# Windows PowerShell (this terminal only)
$env:DEEPSEEK_API_KEY = "sk-..."
# Windows PowerShell (permanently for your user; open a new terminal afterwards)
[Environment]::SetEnvironmentVariable("DEEPSEEK_API_KEY", "sk-...", "User")

# Windows cmd.exe
set DEEPSEEK_API_KEY=sk-...
```

Windows and WSL do **not** share environment variables by default: if you run napmem
inside WSL, set the key in WSL (e.g. `~/.bashrc`); setting it in PowerShell won't reach
a WSL shell unless you forward it via `WSLENV`. If a key is missing, `napmem` prints these
exact instructions instead of failing opaquely.

**OpenAI-compatible providers** (SubQ, Abliteration) are routed through litellm's
`openai/` client with their own base URL, so you address them with napmem's canonical
name (`subq/subq-savant-1.4`, `abliteration/abliterated-model-large-flash-v2`) and key
(`SUBQ_API_KEY`, `ABLITERATION_API_KEY`). For example, to use abliteration.ai:

```bash
export ABLITERATION_API_KEY=...                     # from ~/.agent.vars or your shell
uv run napmem profile save abliteration \
  --model abliteration/abliterated-model-large-flash-v2
uv run napmem profile use abliteration
```

Or pick **Abliteration** in `/model` / first-run setup and it lists the models the
endpoint serves.

### The short daily command: `nsh`

`nsh` is `napmem chat` with the full-screen TUI on by default, so day-to-day use is one
short command (install it once with `uv tool install --force --editable ".[openhands,tui]"`,
see `setup.md`):

```bash
nsh
```

**The TUI does not take the feedback commands** (`/good`, `/bad`, `/rate`, `/correct`,
`/accept`, `/reject`, `/edit`, `/signals`) or `/model`: those work only in
line mode (`napmem chat --no-tui`, `nsh --no-tui`, or `/settings tui off`; plain
`napmem chat` is line mode unless you saved `/settings tui on`). `!command` shell commands
work in both interfaces (in the TUI the output is captured and shown in the transcript;
Ctrl-C kills a long-running command). The TUI switches
models through the provider/model chips under the prompt. Full comparison: `setup.md`,
"TUI or line mode?".

Interface and other defaults are remembered in `NAPMEM_HOME/settings.json` and editable
from inside a session (they apply to the *next* start):

```text
/settings                 # show current settings
/settings tui off         # use the plain line interface by default
/settings resume auto     # auto-continue the last session in this workspace
/settings resume never    # always start fresh
/settings workspace ~/proj
```

**A pinned "what we're doing" bar.** In the TUI, a short dim block sits just
under the input box (above the info bar) -- a timestamp, the work done so far
(tool calls, files touched), and a 2-3 sentence *summary of what the session is
about*, written by the active model from the last ~15 exchanges (falling back to
quoting the last couple of exchanges before the first summary lands or if the
model call fails). It wraps to the bar's width and is capped in height, and is
refreshed every few minutes and kept visible however far the transcript has
scrolled, so a long session stays legible at a glance. Tune the interval
(minutes; `0` turns it off):

```text
/settings summary_minutes 5   # default: every 5 minutes
/settings summary_minutes 0   # off
```

`--tui`/`--no-tui` and `--new`/`--resume` on the command line override the saved values
for that run.

**A quiet chat window.** The transcript shows the *conversation* -- your turns in
gold, the agent's answers in blue with Markdown (headings, bullets, code) tinted so
structure is visible. The agent's "working" traffic -- every tool call, its output,
and its private reasoning -- does **not** clutter that window. It is written to a
per-session file instead:

```text
/settings activity auto   # default: NAPMEM_HOME/activity/<session>.log
/settings activity off    # never write one
/settings activity ~/logs/agent.log   # or pick the file
/settings color off       # plain monochrome transcript
```

In the TUI, `Ctrl-A` toggles a panel that tails that file; in either interface,
`/activity` prints its exact path so you can `tail -f` it in a second terminal.
In line mode the tool lines go to the file and only the assistant's answers appear
on screen. `--activity FILE` (or `--activity off`) overrides the saved setting for a
single run; an `--incognito` session never writes one.

MCP servers are warmed up **during startup, before your prompt**, not on your first
turn -- so the first-time `uvx` package download and the server's `DuckDuckGo MCP
Server initialized: ...` banner no longer pop into the chat window when you send your
first message. The first-turn connection's banner is routed to the activity log too.

In the TUI, a one-line **info bar under the prompt** always shows what you're talking
to, how full its context is and what the session has cost so far -- e.g. `provider
deepseek · model deepseek-chat · profile work · ctx 12k/131k (9%) · cost ...` --
refreshed after every turn and on `/profile`
switches (the context ceiling comes from litellm; the live fill from the SDK's own
token metrics). In line mode the `date >` prompt is highlighted (gold) so it stands out;
`/settings color off` disables all of this colouring.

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
workspace=/home/you/napmem  model=deepseek/deepseek-chat  (type 'exit'/Ctrl-D to end, '/help' for in-session commands)
2026-11-18 14:52:03 > ...have your conversation...
2026-11-18 14:53:10 > exit
done. workspace=/home/you/napmem
assembled episode 01H... from 8 event(s)
extracted 3 node(s), 2 relationship(s)
```

The prompt starts with the local date and time (`yyyy-mm-dd hh:mm:ss`); in a terminal it
ticks every second, so the line left in your scrollback shows when you pressed Enter.

In-session commands let you inspect things without leaving the session:

- `/model` -- switch provider or model without leaving chat: shows the providers
  with their status (key found in your environment / saved in a profile / needs a
  key), asks for a key only if one is missing, and lists the models that key can
  use. The switch applies to the live conversation (recorded in your captured data)
  and asks whether to make it your default for new chats. `/model <provider>` (or a
  unique prefix; typing `/model ` completes provider names) skips the menu.
  A model you have already saved is reused, not duplicated.
- `/profile <name>` / `/profiles` -- switch to, or list, saved model profiles
- `/mcp` -- list registered MCP servers without leaving chat
- `!<command>` -- run a shell command in the session's workspace on the host
  (e.g. `!ls`, `!git status`, `!grep ...`); handy for peeking at the same
  files the agent sees. Output streams straight to your terminal and is *not*
  captured as napmem events (it's you inspecting your own machine, not an
  agent action).
- `/archive` -- park this session so auto-resume stops offering it (undo:
  `napmem sessions archive <id> --unarchive`)
- `/rename <title>` -- set the terminal tab/window title (OSC 0). Works in line
  mode and the TUI wherever the terminal supports it; reports when it does not
  (non-TTY, `TERM=dumb`)
- `/mode [default|plan|code|learn|chat]` -- switch the agent's stance (`docs/modes.md`);
  `/system-prompt` shows the effective instructions
- `/train on|off` -- when on, asks you to grade each answer right after it
- `/workspaces`, `/activity`, `/settings` -- workspaces used so far, the activity-log
  path, saved defaults
- `/label-web` -- open the local labelling page (`docs/labelling.md`); the TUI also
  has `/label`, a review screen
- `/help` -- full list

**Stop a turn you regret starting.** A turn is one blocking model call, so a typo used
to mean waiting it out (or quitting the session). Now in the TUI (`nsh`) **Ctrl-C while
the model is running cancels that turn** instead of quitting -- you stay at the prompt,
and the conversation is left *paused* so your next message continues from there. Typing
a message while a turn is running **queues it**: it is sent the moment the turn finishes
(or straight after a cancel), so a correction reaches the model without waiting for the
answer you already know is wrong. `/cancel` does the same as Ctrl-C while a turn runs.
Ctrl-C at an idle prompt still quits. In line mode Ctrl-C during a turn cancels it the
same way.

Cancellation is cooperative: the model is asked to stop and the run stops at the next
step boundary, so it can still take up to the rest of the current model call (a
synchronous, non-streaming call is one HTTP request with no in-process interruption
point). What it guarantees is that the run stops instead of continuing through its
remaining steps, and the conversation is resumable.

In line mode, typing `/` in an interactive terminal opens a menu of these commands (arguments
such as profile names complete too). It needs `prompt-toolkit` (installed with the
`openhands` extra); anywhere it cannot run (piped input, odd terminals) chat falls
back to a plain prompt. The menu's history is kept in memory only, never on disk.

**Give feedback as you work** (line mode). This is the training signal; unrated answers
become no training data (see "Datasets" below). Each acts on the *last* answer or the
*last proposed file change* of this session and is recorded as an annotation event:

- `/good` / `/bad` / `/rate <1-5> [note]` -- rate the last answer (4-5 good, 1-2 bad)
- `/correct [text]` -- supply the right answer (multi-line if no text: end with a line
  containing only `.`); becomes a supervised example and a preference pair
- `/accept` / `/reject` / `/edit [text]` -- for the last proposed file change
- `/signals` -- what you have given so far in this session

Incognito sessions record nothing, so these are refused there. Rating one answer
twice with different scores is flagged: conflicting ratings keep it out of datasets.

### Are we getting anywhere? `napmem status`

```bash
uv run napmem status            # or --json
```

A read-only report: what has been captured, the feedback you have given, what a
dataset build *would* produce under the current policy (a dry run: nothing is
written, the split ledger is untouched), progress against the thresholds the rest of
the system uses, and the concrete next step (opt data in, allow a provider, label
decisions, ...). Nothing is trained yet; this reports on the data.

```bash
uv run napmem episodes show   # defaults to the episode chat just produced
```

Pass `--no-extract` to still auto-assemble but skip the extraction step
(no API call spent); `--incognito` skips both entirely (nothing was
captured to act on).

### Resuming (or parking) a session

Every `chat` session records its OpenHands conversation identity (OpenHands
persists its own event tree under `NAPMEM_HOME/openhands_state`, separately
from napmem's raw capture). That means a dropped mid-session thread can be
picked right back up -- same working directory, same file state, same
conversation history for the model -- and capture keeps appending to the
*same* napmem session. On a clean exit each run assembles an episode of the
events added since the last assembly (a run that crashed is folded into the
next one's); `napmem episodes assemble <session_id>` builds one episode
over the whole session.

**Auto-resume.** Running `napmem chat` (no `--resume`) in a workspace that
already has a most-recent, non-archived session *offers* to continue it:

```
workspace=/home/you/napmem ...
Resume session 01H... (workspace '/home/you/napmem', last 2025-...)? [Y/n]
```

Press Enter to continue the last thread, or answer `n` (or pass `--new`) to
start a fresh session instead. Resume is never silent -- you always see the
prompt -- and workspace is only a *hint* for which thread to offer, never the
session's identity.

**Explicit resume** (any archived or older thread by id):

```bash
uv run napmem sessions list                      # find the session_id
uv run napmem chat --resume <session_id>
```

Model/provider on the resume line can differ from the original run (only
the tool set must match OpenHands' persisted tree); omit them to continue
with whatever the original profile resolved to.

**Parking a thread.** `/archive` inside a `chat` marks the current session so
auto-resume stops offering it (next `napmem chat` in that workspace starts
fresh), and `uv run napmem sessions archive <session_id>` does the same from
outside. It's a pure, reversible metadata bit -- the raw events, OpenHands
persistence, and any episode all stay on disk:
`uv run napmem sessions archive <session_id> --unarchive` restores it.

### Web search (the `WebSearch` tool)

The agent always gets a built-in **`WebSearch`** tool (`query`, plus optional
`allowed_domains` / `blocked_domains`) that works with **any** model, not just
Claude. Its executor prefers the endpoint's own server-side search when the
provider serves Anthropic's messages API (the `anthropic` provider -- Anthropic
itself, or a gateway base URL on an anthropic profile), and otherwise runs a
keyless DuckDuckGo lookup -- so it works out of the box with no API key.
Toggle it with the setting:

```text
/settings web_search auto   # default: add the tool on a best-effort basis
/settings web_search on     # add it, and warn if it cannot be registered
/settings web_search off    # don't offer the tool
```

This mirrors what Claude Code does: a client-side tool the model calls, backed
by the provider's native web search when it has one.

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

Record the ground-truth label for a captured `decision.made` event (what you
would have decided -- the evaluation signal for a decision model):

```bash
uv run napmem label <decision_event_id> --expected '{"needs_memory": false, "scope": "none"}' --note "trivial rename"
```

Evaluate recorded decisions against your labels (accuracy, false-negative rate -- the costly
"forgot to consult memory" error -- latency, calibration, and a promotion verdict against the
always-recall baseline). Read-only:

```bash
uv run napmem eval decisions [--min-labeled 50] [--max-p95-ms 1000] [--json]
```

Import events captured by another runtime (for example CFPairAgent's Worker),
in the same JSONL shape `export` writes. The whole bundle is verified first;
any problem rejects it and nothing is written. Re-importing is a no-op:

```bash
uv run napmem import bundle.jsonl
```

Run a private session with **no napmem capture**: nothing under `events/` or
`artifacts/` is touched, and no activity log or episode is written (device
identity is still written). Caveat: OpenHands' own conversation state and the
resume entry are still saved; see `docs/privacy.md`:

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

- `setup.md` -- **start here**: install on Windows or Linux/WSL, API key, first
  chat, TUI vs. line mode, where files live, development and troubleshooting.
- `docs/architecture.md` -- system boundaries and data flow.
- `docs/event-schema.md` -- event types, fields, versioning, and the
  integrity-hash recipe.
- `docs/episode-architecture.md` -- the derived-data layer: episodes,
  nodes, typed relationships, and how they stay separate from and
  regenerable out of raw capture.
- `docs/storage-and-sync.md` -- on-disk object layout, durability,
  recovery.
- `docs/dataset-contract.md`, `docs/training.md`, `docs/memory-model.md`,
  `docs/evaluation.md`, `docs/platforms.md` -- datasets, training scaffolding,
  memory, evaluation, and what was verified on which OS.
- `docs/privacy.md` -- capture exclusions, redaction, incognito mode, and
  training eligibility.
- `docs/labelling.md` -- labelling episodes and records (web page, TUI, CLI, JSONL).
- `docs/modes.md` -- `/mode` and `/system-prompt`.
- `docs/adr/` -- decision records: 0001 harness selection (why OpenHands), 0002 the
  decision/memory event contract, 0003 shared-memory sync and access, 0004 datasets,
  memory records and training scaffolding.
- `NAPMEM_MEMORY.md` -- working notes for coding agents in this repo;
  `NapMemCaptureRedesign.md` -- the design brief behind the episode layer.

## Development

```bash
uv sync --extra openhands --extra mcp --extra s3 --extra tui   # what CI installs
uv run pytest -q
```

See `setup.md`, "Development", for running `napmem` by hand without touching your
real home.

## Datasets (training data you can trust)

Raw capture is not training data. `napmem datasets` compiles validated, redacted,
versioned datasets with a permanent evaluation split, and can prove what is in them:

```bash
uv run napmem datasets policy init            # restrictive defaults (nothing is eligible, no provider allowed)
uv run napmem datasets build --dry-run        # what would be built, and why things are excluded
uv run napmem datasets audit personal         # independent proof: nothing ineligible/secret/eval in train
```

Full contract: `docs/dataset-contract.md`. Training scaffolding (jobs, the model registry, promotion gates;
**no real trainer yet**) is in `docs/training.md`.

## Shared memory: search, MCP, and sync

Search captured history (read-only; keyword search over a rebuildable index):

```bash
uv run napmem memory search "idempotent converter"            # raw events
uv run napmem memory search "marker files" --kind records     # derived records
uv run napmem memory get <event_or_record_id>
uv run napmem memory episodes
uv run napmem eval memory cases.jsonl --k 5     # score search against labelled queries (docs/evaluation.md)
```

Let another harness or plugin read it over MCP (stdio; read-only; sensitive data
stays hidden). Needs the `mcp` extra (`uv sync --extra openhands --extra tui --extra mcp`):

```bash
uv run napmem memory serve
```

Sync between machines through a folder or an S3/R2 bucket, with a fail-closed
upload policy (nothing leaves until you opt in): see `docs/storage-and-sync.md`.
Design decisions: `docs/adr/0003-shared-memory-sync-and-access.md`; how the
memory model maps onto the code: `docs/memory-model.md`.
