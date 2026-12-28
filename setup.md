# Setup

How to get napmem running from a fresh clone, on **Windows** (native, PowerShell) or
**Linux / WSL** (bash). Every command is given for both. If you only read one section,
read **Quick start**.

napmem runs a coding agent (OpenHands) in your terminal and captures what happens into a
local store. Background: `README.md`. Platform details: `docs/platforms.md`.

---

## Quick start

### 1. Prerequisites

| Need | Windows | Linux / WSL |
|---|---|---|
| Git, and access to the repo (it is **private**) | [Git for Windows](https://git-scm.com/download/win); sign in through Git Credential Manager when cloning, or use an SSH key | your package manager, plus an SSH key on your GitHub account or `gh auth login` |
| Python **3.12 or newer** | [python.org](https://www.python.org/downloads/) (tick "Add to PATH"), or let uv install one | your package manager, or let uv install one |
| [uv](https://docs.astral.sh/uv/) | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` or `winget install --id=astral-sh.uv -e` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| An API key for a model provider | see step 4 | see step 4 |
| Node.js (optional) | only for MCP servers started with `npx` | same |

After installing uv, **open a new terminal** so it is on your `PATH`, and check with
`uv --version`. uv also provides `uvx`, which some MCP servers use.

### 2. Clone and install

```powershell
# Windows (PowerShell) -- the same commands work in bash
git clone https://github.com/segfahlt/napmem-style-harness.git   # or: git clone git@github.com:segfahlt/napmem-style-harness.git
cd napmem-style-harness
uv sync --extra openhands --extra tui
```

`uv sync` creates `.venv` from the committed lock file (`uv.lock`), so you get exactly the
dependency versions CI tests on Windows and Linux. Add `--extra mcp` (for `napmem memory
serve`) and/or `--extra s3` (for syncing to S3/R2) if you need them. The first install
downloads a lot (the OpenHands SDK); allow a few minutes.

### 3. Check it

```powershell
uv run napmem doctor
```

Expect `locking: ok` and `search index (SQLite FTS5): ok`. It also creates your napmem
home (see "Where things live" below). The OpenHands SDK may print a banner box; set
`OPENHANDS_SUPPRESS_BANNER=1` to hide it.

### 4. Your API key

napmem supports DeepSeek, OpenAI, Anthropic, OpenRouter, Groq, Mistral, SubQ,
Abliteration, and local Ollama (no key). The key is read from `<PROVIDER>_API_KEY`
(e.g. `DEEPSEEK_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
`ABLITERATION_API_KEY`), or from a profile you save during first-run setup.

**You can skip this step**: the first `chat` asks for a key and offers to save it. To set
it in the environment instead:

```powershell
# Windows, this terminal only
$env:DEEPSEEK_API_KEY = "sk-..."
# Windows, permanently for your user (open a new terminal afterwards)
[Environment]::SetEnvironmentVariable("DEEPSEEK_API_KEY", "sk-...", "User")
```

```bash
# Linux / WSL (add the line to ~/.bashrc to keep it)
export DEEPSEEK_API_KEY=sk-...
```

Windows and WSL do **not** share environment variables: set the key in the environment
you run napmem in.

### 5. Chat

```powershell
uv run napmem chat
```

The first run walks you through it: pick a provider, paste a key if none was found
(shown as `*`), and pick a model from the list your key can use. The choice is saved as
your default, so later runs start straight away. Type `/help` for in-session commands
and `exit` to end. On exit napmem
assembles an episode from the session and runs model-based extraction on it (one more
model call; `--no-extract` skips it).

The agent works in a **workspace** directory, by default `~/napmem`
(`C:\Users\<you>\napmem` on Windows). Point it at a project with
`--workspace <dir>`, or save a default with `/settings workspace <dir>`.

### 6. Optional: the short `nsh` command

To get `napmem` and `nsh` on your `PATH` (no `uv run`, any directory):

```powershell
uv tool install --force --editable ".[openhands,tui]"
uv tool update-shell     # once, if uv says its tool directory is not on PATH; then open a new terminal
```

`--editable` runs the repo's `src/` live, so code changes apply on the next start. Note that
`uv tool install` resolves dependencies fresh rather than from `uv.lock`, so its versions
can be newer than the ones CI tested; `uv run napmem ...` from the clone always uses the
lock.

`nsh` is `napmem chat` with the **full-screen interface (TUI)** turned on by default.

### TUI or line mode?

| | `nsh` (TUI, default) | line mode: `napmem chat`* / `nsh --no-tui` |
|---|---|---|
| Chat, `/profile`, `/mode`, `/settings`, `/archive`, ... | yes | yes |
| Switch model | the provider/model chips under the prompt (providers whose key is already set) | `/model` (can also ask for a new key) |
| Feedback: `/good /bad /rate /correct /accept /reject /edit /signals` | **no** (line mode only) | yes |
| `!command` (run a shell command) | yes (output shown in the transcript; Ctrl-C kills it) | yes (`cmd.exe` on Windows) |
| Label review screen `/label` | yes | no (use `/label-web`) |
| Grade-after-each-answer `/train on` | yes | yes |

\* `napmem chat` follows your saved `/settings tui` value (off unless you turned it on);
`--no-tui` always forces line mode.

Feedback is the training signal (see README, "Give feedback as you work"), so if you plan
to rate answers as you go, use line mode, or turn the TUI off by default with
`/settings tui off`.

---

## Where things live

| What | Linux / WSL | Windows |
|---|---|---|
| napmem home (`NAPMEM_HOME`): captured events, artifacts, episodes, `settings.json`, `profiles.json` (non-secret), `mcp.json`, `sessions.json`, activity logs, OpenHands conversation state | `~/.napmem` | `C:\Users\<you>\.napmem` |
| Model profiles, **including saved API keys in plain text** | `~/.openhands/profiles/` | `C:\Users\<you>\.openhands\profiles\` |
| Default agent workspace | `~/napmem` | `C:\Users\<you>\napmem` |

- `NAPMEM_HOME` moves the napmem home; `OH_PERSISTENCE_DIR` moves the `~/.openhands` part.
  Setting only `NAPMEM_HOME` (e.g. for a throwaway test) still reads and writes profiles in
  your real `~/.openhands`.
- On Windows the files are protected only by your user profile's permissions; the
  `0600`-style modes napmem sets do nothing there (`docs/platforms.md`).
- **Windows and WSL are separate installs.** Do not point one at the other's home
  (`/mnt/c/...` from WSL, or `\\wsl$\...` from Windows): their file locks don't see each
  other. `napmem doctor` warns if you do. Move data between them with `napmem sync`.

Nothing in these locations belongs in git; the repo holds only code and docs.

---

## Optional: MCP servers

Register MCP servers once; every `chat` attaches them as agent tools:

```powershell
uv run napmem mcp add time --command npx --arg @modelcontextprotocol/server-time
uv run napmem mcp list
```

Config (including any `--env`/`--header` credentials) is saved in `NAPMEM_HOME/mcp.json`.

---

## Daily use: work, give feedback, check progress

1. Work in `napmem chat` as you would with any coding agent.
2. After an answer or a proposed file change, react: `/good`, `/bad`, `/correct`,
   `/accept`, `/reject`, `/edit` (line mode; type `/` for the menu). Only explicit
   reactions become training data.
3. Now and then run `uv run napmem status`: what has been captured and rated, what a
   dataset build would produce, and the next step.
4. Data is **opt-in** for training: `status` tells you when to run
   `napmem datasets policy init` and which setting to change. Nothing is trained yet.

---

## Development

```powershell
uv sync --extra openhands --extra mcp --extra s3 --extra tui   # what CI installs
uv run pytest -q
```

pytest and moto come from the `dev` dependency group, which `uv sync` installs by
default. Tests use an isolated `NAPMEM_HOME` per test. When you run `napmem` by hand
while developing, set `NAPMEM_HOME` (and `OH_PERSISTENCE_DIR`) to a scratch directory so
you don't write into your real home:

```powershell
$env:NAPMEM_HOME = "$env:TEMP\napmem-dev"; $env:OH_PERSISTENCE_DIR = "$env:TEMP\oh-dev"
```

```bash
export NAPMEM_HOME=$(mktemp -d) OH_PERSISTENCE_DIR=$(mktemp -d)
```

CI (`.github/workflows/ci.yml`) runs the suite on `windows-latest` and `ubuntu-latest`
with Python 3.12 and 3.14. Rules for keeping the code portable (file locking, binary
I/O, UTF-8, line endings) are in `docs/platforms.md`. Agent-facing working notes are in
`NAPMEM_MEMORY.md`.

### Without uv (pip)

This also works on Windows (verified 2026-12-08 with `.[openhands,mcp,s3]`: install,
`doctor`, full test suite; `tui` was added to the line below afterwards and its pip
install was not separately run). It resolves dependencies fresh instead of using
`uv.lock`, so you may get newer, untested versions:

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -e ".[openhands,tui,mcp,s3]"
.venv\Scripts\napmem doctor
```

On Linux / WSL use `python3 -m venv .venv` and `.venv/bin/...`. Include `tui`, or `nsh`
will stop with "--tui needs the 'napmem[tui]' extra" after first-run setup.

---

## Troubleshooting

- **`uv` not found** right after installing it: open a new terminal.
- **`No <provider> API key found`**: set the environment variable in *this* shell (or
  permanently, step 4), or run `napmem chat` in an interactive terminal and paste it when
  asked.
- **`--tui needs the 'napmem[tui]' extra`**: install with `--extra tui` (uv) or
  `.[...,tui]` (pip), or run line mode (`napmem chat --no-tui`).
- **Feedback command says "line-mode only"**: you are in the TUI; see "TUI or line mode?".
- **Starting over** (keeps the repo): delete the napmem home (captured data, sessions,
  settings, MCP config) and/or the `.openhands` folder (saved profiles and keys). This
  cannot be undone.

---

## Using more than one machine

Each machine or environment (Windows, WSL, another Linux box) has its **own** napmem home
and device identity. Don't copy the live home between machines; captured events move
through `napmem sync` (`docs/storage-and-sync.md`). Configuration is per machine:

- **Model profiles** hold API keys, so either re-run the first-time setup on each machine or
  copy `~/.openhands/profiles/<name>.json` plus `~/.napmem/profiles.json` deliberately
  (never through git), then `napmem profile use <name>`.
- **MCP servers**: re-run the `mcp add` lines, or copy `NAPMEM_HOME/mcp.json` (it may hold
  credentials).
- **Code**: commit and push on one machine, `git pull` and `uv sync --extra openhands
  --extra tui` on the other.
