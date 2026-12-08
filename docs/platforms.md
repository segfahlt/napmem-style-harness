# Platforms: Windows, Linux and WSL

napmem runs on **native Windows**, **native Linux** and **WSL**. This page says what
was actually verified, how the OS differences are handled, and the one rule you must
follow when you use more than one environment on the same machine.

## What was verified (2026-11-17)

| Environment | Python | Result |
|---|---|---|
| WSL2 (Ubuntu, Linux kernel) | 3.14 | full suite: 470 passed, 20 skipped (the opt-in live-R2 tests) |
| WSL2, Python 3.12 (the minimum) | 3.12 | full suite: 470 passed, 20 skipped |
| WSL2 with the data on a Windows drive (`/mnt/c`, 9p) | 3.14 | locking, hard links, crash recovery and two-device sync suites pass |
| **Native Windows** (no WSL involved) | 3.14.7 | full suite with the OpenHands, MCP and S3 extras: 468 passed, 22 skipped (the 20 live-R2 tests + 2 POSIX-permission tests); 8 consecutive runs, 0 failures |
| **GitHub Actions**, `windows-latest` (native Windows) | 3.12 and 3.14 | 468 passed, 22 skipped on both; `napmem doctor` reports `locking: ok` and FTS5 available |
| **GitHub Actions**, `ubuntu-latest` | 3.12 and 3.14 | 470 passed, 20 skipped on both |
| Native Windows, the installed `napmem.exe` itself | 3.14.7 | `doctor`, `memory search` (text and `--json`), and a full two-home `sync` push/pull under a path with spaces and accents all exit 0 |
| **Native Windows, fresh clone, 2026-12-08** (commit 48b1155) | 3.14.7 | uv route: `uv sync --extra openhands --extra tui` from the lock, `uv run napmem doctor` exit 0, TUI imports; `uv tool install --editable ".[openhands,tui]"` gives working `napmem.exe`/`nsh.exe`. pip route: `pip install -e ".[openhands,mcp,s3]"` + `doctor` exit 0, full suite **854 passed, 25 skipped** |

"Native Linux" (not under WSL) is the same code path as WSL: both are Linux kernels
using the POSIX branch. The CI workflow (`.github/workflows/ci.yml`) runs Linux and
Windows on GitHub for every push (first fully green run: 2026-11-17). macOS is not
tested; it uses the POSIX branch and is expected to work.

**Not verified by automated runs:** a live agent session (a real LLM driving OpenHands
tools) on native Windows. The OpenHands SDK installs and imports there, and the capture
adapter is covered by the tests; the owner has run real sessions on Windows by hand.

## How the OS differences are handled

All of it lives in `napmem/osutil.py` and `napmem/locking.py`; the rest of the code is
platform-neutral.

| Difference | Handling |
|---|---|
| File locking (`fcntl.flock` does not exist on Windows) | `fcntl.flock` on POSIX, `msvcrt.locking` on Windows, behind one API. Released by the OS if the holder dies. |
| "Is another capture process alive?" | A live recorder holds a lock on `.active.lock`; liveness is "can't take that lock". The old PID probe `os.kill(pid, 0)` **terminates the process on Windows**, so it is gone (and a test forbids it). |
| Binary files | `os.open` on Windows defaults to text mode and would rewrite `\n` as `\r\n`, changing stored bytes. Every open passes `O_BINARY`. |
| Create-only publish (never overwrite) | `os.link` on POSIX; `os.rename` on Windows, which refuses to overwrite there. Transient `PermissionError` from virus scanners is retried. |
| Atomic replace | `os.replace` with a short retry on Windows. |
| Reading files other processes rewrite | On Windows, opening a file at the instant another process renames it into place (or a scanner holds it) raises a transient `PermissionError`; state-file reads retry briefly (`read_text_shared`). Seen once in repeated multi-process runs, mechanism confirmed from the traceback. |
| Text encoding | All JSON/text I/O is explicit UTF-8 with `\n` newlines (Windows' default is cp1252). |
| Console output | Redirected Windows output is switched to UTF-8 and every stream uses `errors="replace"`, so printing can never crash a command. |
| File permissions (`0600`/`0700`) | Mode bits do nothing on Windows; access is governed by the ACLs of your user profile, where `~/.napmem` lives. `napmem` never relies on the mode for correctness. **Secrets such as model-profile API keys are plain text files protected only by that ACL on Windows.** |
| `!command` inside `napmem chat` | Uses `$SHELL` or `/bin/sh` on POSIX and `cmd.exe` on Windows. |

## The one rule: one `NAPMEM_HOME` per environment

A lock held by a native-Windows process is **invisible** to a WSL process (and the other
way round), even on the same file. Measured on 2026-11-17: a Windows process held a
lock on a file under `C:\`; a WSL process saw it as free and could take it too. So if a
Windows `napmem` and a WSL `napmem` shared one home, they would not exclude each other
and could interleave writes.

- Use a separate home in each environment. In WSL keep the default `~/.napmem` on the
  Linux filesystem; on Windows the default is under `C:\Users\<you>\.napmem`.
- Do **not** point WSL's `NAPMEM_HOME` at `/mnt/c/...`, and do not point Windows at
  `\\wsl$\...`. `napmem doctor` warns when it sees either.
- Each environment is its own device (its own `device_id`). Move data between them with
  `napmem sync` through the object store, which is what it is for. Never copy the live
  directory.

## Install

Full walkthrough: `setup.md`. The short version is the same on every OS:

```powershell
uv sync --extra openhands --extra tui     # add --extra mcp / --extra s3 as needed
uv run napmem doctor
```

This installs from `uv.lock`, the dependency set CI tests on Windows and Linux. Both uv
and plain `pip` (`py -m venv .venv` then `.venv\Scripts\python -m pip install -e
".[openhands,tui,mcp,s3]"`) work on native Windows (verified 2026-12-08; the pip run
used `.[openhands,mcp,s3]`, see the table above); pip resolves
fresh rather than from the lock, so it can pick up newer, untested versions. Install the
extras in one command rather than one at a time, so the resolver sees them together.

## Running the tests on Windows

```powershell
uv sync --extra openhands --extra mcp --extra s3 --extra tui
uv run pytest -q
```

(With the pip route: `.venv\Scripts\python -m pip install pytest moto`, then
`.venv\Scripts\python -m pytest -q`.)

Tests that assert POSIX mode bits skip themselves on Windows. The cross-platform
guarantees (locks surviving a hard-killed process, live-versus-dead recorder detection,
byte-exact storage, concurrent writers from several processes, non-ASCII paths,
redirected-output encodings) are in `tests/unit/test_portability.py` and run everywhere.

## `napmem doctor`

Reports the platform, the home location (with the cross-boundary warning above), a
locking self-test on the filesystem the home is on, and whether SQLite's FTS5 (used by
the memory search index) is available.

## Bugs this work found

Beyond making the code portable, running real processes on Windows found two defects
that also affected Linux, now fixed and covered by tests (a third, line-ending
conversion on Windows checkouts, is described below):

- **Split device identity:** several processes starting at once on a fresh home each
  minted their own `device_id` and the last write won, splitting one installation's
  events across devices. First-run identity creation is now create-only.
- **Unpinned `mcp` extra:** a fresh install pulled `mcp` 2.x, which renamed `FastMCP`,
  breaking `napmem memory serve`. The extra was pinned to `mcp<2` at the time; on
  2026-11-19 the code moved to `mcp>=2` (the server now imports `fastmcp` first and
  falls back to `mcp`).

## WSL terminal clipboard (environment, not napmem)

Not a napmem defect, but it bites daily use: in WSL the terminal does not honor
Windows Terminal's / PowerShell's right-click-to-copy highlight, so copying text
out of (or pasting into) the terminal while inside WSL is awkward.

Workarounds:

- **Select-to-copy:** in Windows Terminal, dragging a selection already copies it
  to the clipboard on Windows (no right-click needed) -- paste with right-click or
  `Ctrl+Shift+V`. Right-click-copies only works when the terminal's "Use
  Ctrl+Shift+C/V as Copy/Paste" / right-click settings are set that way.
- **`clip.exe`:** pipe to it from WSL -- `cat file | clip.exe`, or after a command
  `... | clip.exe` -- to put output on the Windows clipboard.
- **`wl-copy` / `xclip`** can't reach the Windows clipboard from plain WSL; bridge
  through `clip.exe` (copy) and `powershell.exe Get-Clipboard` (paste) instead:
  `powershell.exe -Command Get-Clipboard` pastes Windows clipboard text into WSL.
- **tmux/screen users:** enable mouse selection, or use the terminal's own
  selection rather than the multiplexer's.

napmem's own multi-line paste handling (`ChatInput`) is unaffected -- that is
about pasting text *into* the prompt once it reaches the app; this is about the
WSL terminal layer before it.

## Line endings: the contract fixtures must stay LF

GitHub's Windows runner checks files out with `core.autocrlf=true`, which turned
`tests/fixtures/contract/*.json` into CRLF and failed the fixture tests (509 CR lines
in `hash_vectors.json`). Those files are a byte-exact contract that other repos copy
verbatim, so `.gitattributes` now forces `eol=lf` for them. If you copy them into another
repository (e.g. CFPairAgent's `contract/`), give that repository the same rule, or a
Windows checkout there will silently turn them into CRLF too.
