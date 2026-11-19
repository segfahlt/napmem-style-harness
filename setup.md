# setup.md

How to stand up napmem from scratch on a machine, and how to keep the two napmem
machines (the Linux box and the laptop) in a workable state. The short version:
**the repo travels; the runtime state does not.**

## Mental model: what travels vs. what stays local

Everything napmem writes while running is *machine-local by design* and must
**never** be committed to the repo or blindly bulk-copied between machines.
The repo carries only code and docs.

**Portable (in git):**
- the repository itself (`git@github.com:segfahlt/napmem-style-harness`)

**Machine-local (never in git, created per-machine on first run):**
- `~/.napmem/` (napmem runtime root, `NAPMEM_HOME`) — `device.json`,
  `events/`, `artifacts/`, `derived/`, `seq/`, `profiles.json`, `sessions.json`,
  `openhands_state/`
- `~/.openhands/profiles/<name>.json` — the **model profiles, including API
  keys** (`0600`-permissioned plaintext)
- `~/.openhands/mcp.json` — registered MCP servers

You generally do **not** copy `~/.napmem` between machines; that's that
machine's own capture + resume history. The two things you might want to share
are **which model profile(s) to use** and **which MCP servers** — and since the
profiles hold secrets, those copy steps are opt-in and done deliberately (below),
never via the repo.

---

## Prerequisites

- **Python >= 3.12**
- **[uv](https://docs.astral.sh/uv/)** (project manager; `uv sync` builds the env)
- Git + the ability to reach the GitHub repo (SSH key, or `gh auth`)

Install uv on Linux / WSL:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On macOS (Homebrew):

```bash
brew install uv
```

On Windows, install uv per
https://docs.astral.sh/uv/getting-started/installation/, or skip uv and use the
plain `py -m venv` + `pip install -e ".[openhands,mcp,s3]"` route that was
verified on native Windows. napmem runs on native Windows, native Linux and WSL:
see **`docs/platforms.md`** (what was verified, how the OS differences are
handled, and the one rule: use a separate `NAPMEM_HOME` in each environment).

---

## 1. Clone and install

```bash
git clone git@github.com:segfahlt/napmem-style-harness.git
cd napmem-style-harness

uv sync --extra openhands   # core + the OpenHands harness extra
```

`uv sync --extra openhands` installs the `napmem` console script into
`.venv/bin/napmem`. Everything below uses `uv run napmem ...` (or activate the
env once: `source .venv/bin/activate` and drop the `uv run` prefix).

> On the Linux box this already lives at `~/development/napmem-style-harness`;
> there is no need to re-create it there.

---

## 2. First-run sanity check

napmem creates its runtime root on demand and tolerates a missing profile, but
the fastest smoke test is the health check:

```bash
uv run napmem doctor
```

This recovers any segments left by an unclean shutdown and confirms the device
identity was written. You should see a new `~/.napmem/` on a fresh machine
(e.g. `~/.napmem/device.json`).

---

## 3. Model profile + API key

napmem reuses OpenHands' own profile store for the model config and API key and
adds a tiny napmem sidecar (`~/.napmem/profiles.json`) for the `provider` label
and which profile is the default.

**Option A — configure from scratch (per machine).** Easiest: just run
`napmem chat`. With no model set up it asks for a provider, a key (shown as `*`) and lets you
pick from the provider's own model list, then saves it as the default. The commands below
do the same thing non-interactively:

```bash
# model string is litellm-style "<provider>/<model>"; the API key is typically
# taken from ${PROVIDER}_API_KEY in the environment if you don't pass --api-key.
uv run napmem profile save mine --model deepseek/deepseek-chat
uv run napmem profile use mine
```

If your provider reads its key from an env var (the default fallback), set it
before chatting, e.g.:

```bash
# bash
export DEEPSEEK_API_KEY="..."
# fish
set -gx DEEPSEEK_API_KEY "..."
```

**Option B — copy an existing profile from the box that already has it.** This
is the fast path for the second machine, but it copies a *secret*, so it is a
deliberate, manual step (never via git):

```bash
# on the machine that already has the profile:
scp ~/.openhands/profiles/mine.json  user@newhost:.openhands/profiles/mine.json
scp ~/.napmem/profiles.json          user@newhost:.napmem/profiles.json   # non-secret metadata (default/provider labels)
```

Then on the new host, make the copied profile the default:

```bash
uv run napmem profile list
uv run napmem profile use mine
```

> `~/.openhands/profiles/<name>.json` holds your API key in plaintext at
> `0600`. It is the only secret in the whole setup; treat every copy of it as
> a key copy.

To confirm resolution works end to end without spending any credits, resolve
and print what a chat would use:

```bash
uv run napmem profile list    # shows models + providers + which is default
```

---

## 4. (Optional) MCP servers

If you use MCP servers, register them per machine (config, including any
`--env`/`--header` credentials, lives in `~/.openhands/mcp.json`):

```bash
uv run napmem mcp add time --command npx --arg @modelcontextprotocol/server-time
uv run napmem mcp list
```

MCP config is machine-local for the same reason as profiles. If you want the
same servers on both machines, either re-run the `mcp add` lines or copy
`~/.openhands/mcp.json` explicitly (it may hold credentials).

---

## 5. Chat

```bash
uv run napmem chat
```

Session/workflow details (auto-resume, `/archive`, `!` host commands,
`--incognito`) are in `README.md`. Two machine-agnostic reminders:

- The default workspace is `~/napmem`; pass `--workspace <dir>` to place a
  session's working files somewhere else. The workspace is the *agent's*
  sandbox — it is not the runtime root and doesn't need to be on the same disk
  as `~/.napmem`.
- `napmem chat` auto-assembles an **episode** and runs model-based extraction on
  exit (unless `--no-extract`); both are local to that machine's `~/.napmem`.

To switch provider or model later, type `/model` in chat (it lists the models your key
can use); no shell commands needed.

### The short command: `nsh` (optional, recommended)

For daily use, install napmem as a tool so you get a short `nsh` command that starts the
full-screen TUI by default — no `uv run`, no `--extra` flags:

```bash
uv tool install --force --editable . \
  --with textual --with openhands-sdk --with openhands-tools --with prompt-toolkit \
  --with typer --with pydantic --with python-ulid --with zstandard
```

`--editable` means `nsh` runs the repo's `src/` live (code changes apply on the next
start, no reinstall). Then just:

```bash
nsh
```

Persisted defaults live in `~/.napmem/settings.json` and are set in-session with
`/settings` (e.g. `/settings tui off`, `/settings resume auto`, `/settings workspace ~/proj`);
`--tui`/`--no-tui`, `--new`, `--resume` override them for one run. The TUI needs the
`napmem[tui]` extra (`textual`), which the install above includes.

A quiet chat window is the default: your turns and the agent's answers are colorized
(user gold, assistant blue, Markdown markup tinted) while the agent's tool calls,
output and reasoning go to a per-session file instead of the transcript. `Ctrl-A`
tails it in-panel; `/activity` prints its path for `tail -f` in another terminal.
Change it with `/settings activity auto|off|<file>` (or `--activity` for one run) and
`/settings color on|off`. The TUI also shows a one-line info bar under the prompt
(`provider · model · profile · ctx used/window`), refreshed each turn.

### Daily use: work, give feedback, check progress

1. Work in `napmem chat` as you normally would with a coding agent.
2. After an answer or a proposed file change, react: `/good`, `/bad`, `/correct`,
   `/accept`, `/reject`, `/edit` (type `/` for the menu). Only explicit reactions
   become training data; skipping them costs you data, not correctness.
3. Now and then run `uv run napmem status`. It reports what has been captured and
   rated, what a dataset build would produce today, and the next step.
4. Data is **opt-in** for training: `status` tells you when to run
   `napmem datasets policy init` and which setting to change. Nothing is trained
   yet; this phase is about accumulating data you can trust.

Each machine has its own `~/.napmem`; run `napmem status` on the machine where you did the work.

---

## 6. Syncing config changes back (don't commit runtime state)

When you improve the code or docs on one machine, commit and push from there;
pull on the other:

```bash
git add -A
git commit -m "describe the change"
git push origin           # branch here is `trunk`
# on the other machine:
git pull origin trunk
uv sync --extra openhands # re-sync if dependencies changed
```

The repo's `.gitignore` already excludes the runtime roots (`~/.napmem`, the
`.venv`, etc.), so a plain `git add -A` will not pull runtime data into the
repo as long as you run it from inside the clone and haven't pointed
`NAPMEM_HOME` into the tree.

---

## 7. Tearing down / resetting a machine's local state (not the repo)

To wipe a machine's runtime history but keep the code:

```bash
rm -rf ~/.napmem          # remove capture + sessions + profiles metadata
rm -rf ~/.openhands       # remove profiles (API keys!) + MCP config
```

Do this only if you truly want to start that machine over; you'll redo
steps 3 (profile) before you can chat again. It never touches the repo.

---

## Verification checklist (both machines)

1. `uv sync --extra openhands` completes.
2. `uv run napmem doctor` prints clean output under a `~/.napmem`.
3. `uv run napmem profile list` shows your default profile + provider.
4. `uv run napmem chat` reaches the `workspace=...  model=...` line and the
   `> ` prompt (a quick exchange then `exit` confirms capture → episode →
   extraction all fire on exit). Typing `/` shows the command menu; `/good` then
   `uv run napmem status` shows the rating counted.
