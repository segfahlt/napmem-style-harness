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
- `settings.json` — saved `/settings` defaults (`napmem.settings`: tui, workspace, resume,
  activity, color, summary_minutes, web_search).
- `sessions.json` — resume registry (`napmem.session_registry`): napmem session_id ->
  {openhands_conversation_id, workspace, persistence_dir}. Written by `chat` on session
  open; `chat --resume <session_id>` reopens it (`sessions list` marks resumable ones).

## MCP server shape (OpenHands MCPServer)
- stdio: `transport="stdio"`, `command`, `args`, `env`, `cwd`.
- remote: `transport` in {http, streamable-http, sse}, `url`.
- `enabled=False` keeps config but doesn't connect (`--disabled`).
- Test seam: `pytest.importorskip("openhands.sdk")`, then
  `from openhands.sdk.mcp.config import MCPServer`.

## chat in-session commands
- The full list (names + help text + completion menu) is `CHAT_COMMANDS` in
  `src/napmem/cli/chat_input.py`. Line mode handles them in the `chat` loop in
  `src/napmem/cli/main.py`; the TUI (`nsh` / `--tui`) has its own handler,
  `_handle_line` in `src/napmem/cli/tui/session.py`, which refuses the feedback
  commands, `/model` and `!` (line-mode only) and adds TUI-only `/label`.
- `/rename <title>` sets the terminal tab/window title via OSC 0
  (`napmem.cli.termtitle.set_terminal_title`), handled in both line mode and the
  TUI. In the TUI it routes the OSC through `ChatTUI.write_terminal_sequence`,
  which marshals the driver write onto the UI thread (`call_from_thread`; the
  TUI handler runs on the turn worker thread) so it is ordered with the rendered
  frames; line mode writes to `sys.__stdout__` (Textual swaps `sys.stdout`).
  Only writes when the stream is a TTY and `TERM != dumb`; C0/C1 control chars
  are stripped so the title can't inject escapes. `/rename` with no arg prints usage.
- All are napmem-handled and never sent to the agent.
- TUI `/` completion is an **inline, non-focusable** list (`CommandSuggest`, an
  `OptionList` with `can_focus=False`, id `#commands-suggest`) shown above the
  prompt — NOT a modal. Typing `/` keeps focus in the input; the list filters on
  the typed prefix (`on_input_changed`); Up/Down highlight, Tab completes,
  Esc hides (`on_key`), Enter still submits. The old behaviour (modal
  `MenuScreen` swallowing focus on a bare `/`) was a UX bug. The explicit
  Ctrl+P palette and the ☰ commands chip still open `MenuScreen`.
- **Creating a profile mid-session**: TUI `/profile new` (also a `＋ new profile…`
  row in the profile menu) runs the *unchanged* onboarding wizard
  (`onboarding.select_model`) on the turn worker thread, bridged to the UI by
  `session._OnboardingIO` + `ChatTUI.ask_modal`: `say`->`write_line`, and each
  blocking `ask`/`secret` pushes a `profile_screen.PromptScreen` on the UI thread
  and waits on a `threading.Event` while the worker is suspended. So provider/key/
  model entry (incl. the list-retry branches) is identical to line mode, and the
  new profile is saved + switched to (`_switch_profile`). Cancelling a prompt (Esc
  -> modal dismisses `None`) raises `EOFError` -> clean "cancelled", no switch.
  `ask_modal` MUST run off the UI thread (it blocks) — that's why the menu path
  spawns `_new_profile` via `run_worker(thread=True)`, not inline. Line-mode
  `/profile new` is not the wizard (line mode has `/model`, which saves a profile
  for the picked model); it prints a pointer to `/model` instead of failing.
- `!<command>` — host-shell escape (run in `workdir`), uses the user's `$SHELL` (POSIX)
  or `cmd.exe` (Windows) via
  `subprocess.Popen(shell=True)`. Output is streamed line-by-line back into the session
  (two reader threads drain stdout/stderr concurrently, so a mixed stdio burst can't
  deadlock the chat loop) rather than buffered until exit — keeps `!tail -f`/`!watch`
  live. Deliberately NOT captured as napmem events.
- `_run_host_command` prints `(ok, no output)` when a command exits 0 with zero lines
  echoed, so a successful-but-silent command (e.g. `!ls` on an empty dir) isn't mistaken
  for a broken command.
- **Default workspace is `~/napmem`**, not a throwaway `mkdtemp` (`chat` line:
  `workdir = workspace or (Path.home() / "napmem")`). Changing this was the real fix for
  `!ls` showing nothing — the old behavior dropped every session into a fresh empty temp
  dir. `demo-openhands` keeps its `mkdtemp` sandbox (it's a verification demo).
- `napmem workspaces list` (CLI) **and** the in-chat `/workspaces` both aggregate **unique**
  workspaces from the resume sidecar `sessions.json` (`session_registry.list_workspaces`):
  one row per directory with `session_count` + `last_used`, sorted newest-first. Each chat
  records its workspace on open, so `/workspaces` at minimum always shows the current
  session's dir (`~/napmem` by default) — the "no workspaces yet" branch is effectively
  unreachable mid-session.
- Anything else (non-`/`, non-`!`) is sent to the agent via `conversation.send_message`.

## TUI periodic session summary
- ``src/napmem/cli/tui/summary.py``: ``SessionSummary`` (a running tally: user
  turns, tool-call counts, distinct files touched, last 2 exchanges) and two
  renderers: ``render_summary_bar`` (one line for the pinned bar: ``⏱ HH:MM ·
  N tool calls, M files │ agent ▸ <last exchange>``) and ``render_summary``
  (multi-line ``── HH:MM · … ──`` + two quoted exchanges, for posting into a
  transcript if wanted). Fed live by the visualizer
  (``NapmemVisualizer(summary=...)``): ``_render_message`` -> ``observe``,
  ``_render_action`` -> ``observe_action`` (path read by ``_action_path``, which
  reads the ``path`` attr first and only dumps the action as a fallback).
  **Thread-safety:** ``observe``/``observe_action`` run on the turn worker
  thread while the TUI timer renders on the UI thread, so ``SessionSummary``
  guards its state with an ``RLock`` and renderers take a consistent
  ``session_summary.snapshot()`` (``SummarySnapshot``, immutable); the renderers
  accept either a ``SessionSummary`` (snapshotted internally) or a snapshot.
- ``ChatTUI`` has a **pinned bar**: ``Static(id="summary", classes="-hidden")``
  in ``#bottom`` between ``#prompt`` and ``#infobar`` (CSS ``height: 1``;
  ``-hidden`` -> ``display: none`` so it takes no space until there's something
  to say). A ``set_interval`` timer (``summary_window`` seconds, default 300)
  started in ``on_mount`` calls ``_post_summary``, which **updates the bar in
  place** via ``render_summary_bar`` -- it does NOT scroll away with ``#log``
  (earlier version mounted into the transcript; changed 2026-12-14). 0/None
  disables it. Interval comes from the ``summary_minutes`` setting (default 5,
  ``0`` = off) via ``main._summary_window_seconds(saved)`` ->
  ``run_tui_session(summary_window=)`` -> ``ChatTUI(summary_window=)``. Built
  from what the UI saw, no disk I/O.
- Tests: ``tests/unit/test_tui.py`` (``*summary*``) -- tally, render (plain +
  styled), ``render_summary_bar`` one-liner, visualizer-feeds-summary, timer
  fills the pinned bar (and not the log), bar starts hidden, zero window
  disables, settings coercion, ``_summary_window_seconds``.

## Web search (``napmem.websearch``) — "both" approaches
- How Claude Code does it (traced 2026-12-14): a **client-side** ``WebSearch`` tool
  the model calls, whose executor fires a *side query* — a plain ``/v1/messages``
  POST to the same ANTHROPIC_BASE_URL with ONLY the Anthropic-native server tool
  ``{"type":"web_search_20250305","name":"web_search","max_uses":N}`` and a
  "run a web search for another Claude model…" system prompt — then reads
  ``web_search_tool_result`` blocks back. Works against a 3rd-party endpoint
  (abliteration.ai) only because that endpoint serves the server-side tool
  (returns ``server_tool_use``/``web_search_tool_result`` + ``usage.server_tool_use``).
- ``src/napmem/websearch.py`` implements **both**:
  - **client-side** ``WebSearchTool`` (OpenHands ``ToolDefinition``, registered as
    ``web_search``): action ``query``/``allowed_domains``/``blocked_domains``;
    executor prefers ``server_side`` then falls back to a keyless local backend.
    **The Action/Observation/Tool classes are module-level (guarded SDK import),
    NOT local classes inside a factory** — the SDK persists ``kind: <ClassName>``
    and a ``<locals>`` class can't be deserialized on resume, so the event file
    becomes an unreadable ``ConversationErrorEvent`` stand-in (and a lost
    ``SystemPromptEvent`` makes ``init_state`` fail every turn: "Unexpected state:
    user message exists before SystemPromptEvent"). Per-process backends live in
    ``_WEBSEARCH_BACKEND`` for ``WebSearchTool.create()`` to pick up.
  - **server-side** ``server_side_search()`` / ``server_side_search_fn()``: the
    side-query above (urllib POST to ``<base_url>/v1/messages``; parses
    ``web_search_tool_result`` title/url, trailing text as snippet).
  - **local backend** ``duckduckgo_search()``: ``lite.duckduckgo.com/lite/`` HTML
    (no key, no TLS impersonation), parsed by ``_parse_ddg_lite`` (``result-link``
    anchors → ``uddg=`` decode; ``result-snippet`` sibling). Injected via
    ``build_websearch_tool(search=…)`` for tests.
  - Executor applies domain filters + ``max_results`` to server-side results too;
    a failed search → ``is_error`` observation (never raises out of the tool).
- Wiring: ``main._maybe_web_search_tool(resolved)`` (gated by the ``web_search``
  setting, default ``auto``) is called in ``_build_openhands_agent`` and appends
  ``Tool(name="web_search")``. ``off`` = never; ``auto`` = best-effort (skip
  silently if the SDK/registration fails); ``on`` = add it and warn on stderr if
  it can't be registered. Server-side base comes from
  ``main._server_side_web_search_base(resolved)`` = ``resolved.base_url`` or
  ``https://api.anthropic.com`` **only when the provider is `anthropic`**; every
  other provider (SubQ's OpenAI-compatible base_url included) is deliberately
  ignored and falls back to DuckDuckGo (a non-Anthropic endpoint just 404s the
  side query). The tool registers once at module import; ``build_websearch_tool``
  only configures the per-process backends (``_WEBSEARCH_BACKEND``).
- Note: OpenHands' ``LLM`` uses litellm's OpenAI-shaped chat route for everything,
  and mixing a native ``web_search_20250305`` tool with function tools through
  litellm's ``anthropic/`` chat path fails (``_map_tools`` KeyError). litellm's
  ``integrations/websearch_interception`` is proxy/router-oriented. So napmem
  does the client tool + a hand-rolled side query rather than injecting the native
  tool into the main request.
- **Resume pitfall (general, 2026-12-14):** any OpenHands ``Action``/``Observation``/
  ``ToolDefinition`` subclass napmem adds must be a *module-level* class in a module
  imported before a conversation's events are loaded. Local classes inside a factory
  (``<locals>``) persist fine but cannot be deserialized on resume: their event file
  becomes an unreadable ``ConversationErrorEvent`` stand-in, and when the
  ``SystemPromptEvent`` (which embeds the tool defs) is affected ``agent.init_state``
  raises "Unexpected state: user message exists before SystemPromptEvent" on every
  turn — `nsh` "resume" then errors on any prompt. This was the `WebSearch` bug.
- Tests: ``tests/unit/test_websearch.py`` (DDG parse/filters, side-query parse,
  tool builder+executor with injected backends, server-side→local fallback,
  error observation, ``web_search`` setting coercion). Live e2e verified with
  DeepSeek (local DDG) and abliteration.ai (server-side side query).

## Segment sweep safety (DATA-LOSS BUG, fixed)
- `napmem doctor` calls bare `recover_orphaned_segments(events_root, device)` which, before
  the fix, finalized **every** `.part` for the device with no `exclude`/marker. Running it
  while a `napmem chat` is live races the recorder's active segment and **drops events** —
  this actually happened (lost target session's 123 raw events). Never run `doctor`/recovery
  while a chat is running, and prefer a freshly-restarted recorder.
- Fix: `SegmentStore` writes a `{device_dir}/.active` pidfile naming its current active
  `.part` (on open/resume/rotate; dropped on `close()`/`__del__`). `recover_orphaned_segments`
  honors it: if the recorded pid is alive the live segment is skipped, so a separate process's
  sweep can't stomp it; once the pid dies it's swept normally. Regression tests:
  `test_recover_does_not_finalize_segment_of_live_recorder`,
  `test_recover_finalizes_after_recorder_stops`.

## Model extraction: relationship endpoint resolution (FIXED noisiness)
- Source `src/napmem/derived/extract.py`. `write_extraction` used to be
  **fail-loud on a single unresolved relationship endpoint** (`from_ref`/`to_ref`
  that matched neither a proposed node's `local_id` nor one of the episode's raw
  `source_event_ids`) — one dangling edge aborted the entire write, so the
  chat-on-exit extraction kept printing "extraction failed" and threw away every
  valid node + edge whenever the model (esp. local Ollama) invented/garbled an id.
- Fix: unresolvable relationship endpoints are now a **skip, not a fatal**. The
  relationship is dropped and surfaced via `ExtractionWriteResult.skipped_relationships`
  (new result object returned by both `write_extraction` and `run_extraction`,
  replacing the old bare `list[DerivedRecord]`); every node and every resolvable
  relationship still lands. Both CLI paths (`episodes extract` and chat-on-exit)
  print a `(skipped N relationship(s) with unresolvable endpoints)` note instead of
  failing. Malformed LLM *output* still raises `ExtractionParseError` — only
  unresolved *endpoints* fail soft. Tests: `tests/unit/test_extract.py`.

## Auto-resume + archiving sessions (chat ergonomics)
- `chat` (no `--resume`/`--new`) offers to continue the **most recent
  non-archived** session for the workspace (`session_registry.latest_active_session`)
  via an `input()` prompt `Resume session <id> ...? [Y/n]`. Enter resumes, `n`/
  `--new` starts fresh. Workspace is only a *hint* for which thread to offer,
  never the session's identity; resume is never silent (always prompted).
- `session_registry.SessionResume` gained an `archived` flag (+ `mark_archived`,
  `latest_active_session`). `/archive` in-chat and `napmem sessions archive <id>`
  (with `--unarchive`) park a thread so auto-resume skips it. Pure metadata:
  raw events / OpenHands persistence / episode stay on disk; the session remains
  explicitly resumable by id. Re-recording a session clears archived unless
  passed again.
- `--resume` and `--new` are mutually exclusive (CLI errors on both).

## Test run
`uv run pytest -q` (or `.venv/bin/python -m pytest -q`). Full suite green.
