# napmem-style-harness — working notes

Repo root (dev machine): `/home/segfahlt/development/napmem-style-harness`

## Stack
- Python, `uv`-managed; runtime lives in `.venv` (use `.venv/bin/python`, not bare `python`).
- Optional extra: `napmem[openhands]` (installed here). Tests that import the OpenHands
  SDK guard with `pytest.importorskip("openhands.sdk")`.
- CLI is Typer: entry `napmem` (module `src/napmem/cli/main.py`).
- Tests: `tests/unit/*` and `tests/integration/*`; `NAPMEM_HOME` is isolated per-test
  via the `napmem_home` fixture in `tests/conftest.py`.

## Agent wiring (OpenHands)
- `_build_openhands_agent` (cli/main.py) builds the `Agent` with terminal + file-editor
  tools, a resolved LLM, optional system_prompt, and `mcp_config` from `napmem.mcp`.
- `captured_conversation` (adapters/openhands.py) wraps a real `Conversation` with
  napmem capture. It accepts an optional `conversation_id` (resume) + reuses
  `session_id` so a resumed run keeps appending to the same napmem session. It also
  accepts `extra_callbacks` (chat passes a `TerminalEchoCallback`) and returns a
  `CapturedSession` dataclass (conversation + recorder + session_id).
- OpenHands resume: `Conversation(conversation_id=<uuid.UUID>, persistence_dir=<dir>,
  workspace=<ws>)` reloads the persisted event tree (no network). `conversation_id`
  must be a `uuid.UUID` (adapter converts the stored string). Model/provider may change
  on resume; tool set must match.

## Config sidecars (all under `NAPMEM_HOME`, atomic-write, 0600)
- `profiles.json` — model/provider/system-prompt sidecar (`napmem.cli.profiles`); actual
  LLM configs stored by OpenHands `LLMProfileStore` under `~/.openhands/profiles/`.
- `mcp.json` — MCP server config (`napmem.mcp`): `napmem mcp add/list/remove`.
  Attached to every agent as `mcp_config`; reconnected on resume.
- `sessions.json` — resume registry (`napmem.session_registry`): napmem session_id ->
  {openhands_conversation_id, workspace, persistence_dir}. Written by `chat` on session
  open; `chat --resume <session_id>` reopens it (`sessions list` marks resumable ones).

## MCP server shape (OpenHands MCPServer)
- stdio: `transport="stdio"`, `command`, `args`, `env`, `cwd`.
- remote: `transport` in {http, streamable-http, sse}, `url`.
- `enabled=False` keeps config but doesn't connect (`--disabled`).
- Test seam: `pytest.importorskip("openhands.sdk")`, then
  `from openhands.sdk.mcp.config import MCPServer`.

## chat in-session commands (src/napmem/cli/main.py chat loop)
- `/profile <name>` / `/profiles` / `/mcp` / `/help` — napmem-handled, never sent to
  the agent.
- `!<command>` — host-shell escape (run in `workdir`), uses the user's `$SHELL` via
  `subprocess.run(shell=True)`. Deliberately NOT captured as napmem events.
- Anything else (non-`/`, non-`!`) is sent to the agent via `conversation.send_message`.

## Test run
`uv run pytest -q` (or `.venv/bin/python -m pytest -q`). Full suite green.
