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

## OpenAI-compatible providers: SubQ + Abliteration
- Custom endpoints that litellm doesn't know are registered in `PROVIDERS`
  (`src/napmem/cli/onboarding.py`) as `Provider(..., api_prefix="openai",
  base_url=..., models_url=...)`. `_litellm_model()` (profiles.py) turns the canonical
  `provider/id` into `openai/id`; `build_llm` passes `base_url` so litellm's `openai/`
  client hits it. The napmem `provider` label stays the custom name (identity, sidecars,
  model_params keys, cost grouping via `usage_id_for`).
- **Abliteration** (`abliteration.ai`): `Provider("abliteration", ..., env_var=
  "ABLITERATION_API_KEY", models_url="https://api.abliteration.ai/v1/models",
  api_prefix="openai", base_url="https://api.abliteration.ai/v1")`. Endpoint is
  OpenAI-compatible chat completions; `GET /v1/models` (needs the key) returns 6 models
  (`abliterated-model-large-flash-v2`, `-large-v2`, `-large`, `-flash`, `abliterated-model`,
  `arlen-1`) with context/output caps, sampling params, features (tools/json_mode/
  structured_outputs/web_search/reasoning) and pricing. Model `abliterated-model-
  large-flash-v2`: ctx 1,048,576, max output 393,216; $1/M in, $0.10/M cached, $2/M out.
  Curated `ModelKnowledge` for all 6 in `model_params.KNOWN_MODELS` via
  `_abliteration_knowledge()` → sets max_input_tokens + cost-per-token so litellm's
  "isn't mapped yet" cost warning doesn't fire and the info bar shows a real context.
- **Key gotcha (found 2026-12-28):** an `ABLITERATION_API_KEY` set in the environment
  was stale and the API **401s** on it; the working key lives in `~/.agent.vars` — use
  that one (keys themselves are not recorded here). `~/.napmem/profiles.json` +
  `~/.openhands/profiles/abliteration.json` now hold a saved `abliteration` profile (key
  stored in the profile, not env).
- Adding a provider shifts the positional provider menu (`_pick_provider` numbers
  providers with a key first, then `PROVIDERS` order). Onboarding tests that hardcoded
  numbers (ollama 8→9, "something else" 9→10) now look the index up by name
  (`_menu_index`/`_something_else_index` in tests/unit/test_onboarding.py).
- Tests: `tests/unit/test_cli_profiles.py` (`*abliteration*` — provider registered,
  build_llm routes `openai/`+base_url, curated context/cost). Verified live: real
  `llm.completion()` returned PONG; `napmem chat --profile-name abliteration` answered
  HELLO and assembled an episode.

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
  commands and `/model` (line-mode only), supports `!cmd` (captured into the
  transcript; Ctrl-C kills the child via `_kill_shell`) and adds TUI-only `/label`.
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

## Cancelling a running turn + queueing a correction (chat/nsh)
- Motivation: a turn is one blocking `conversation.run()`; there was no way to stop it
  (Ctrl-C quit the whole app, typing while busy was refused). A typo meant waiting out
  the model or losing the session.
- `src/napmem/cli/cancel.py`: `request_cancel(conversation)` -> `conversation.interrupt()`
  (best-effort, returns bool), plus `execution_status`/`is_running` helpers. The OpenHands
  SDK `interrupt()` sets the run's `CancellationToken` and cancels an in-flight `arun()`;
  on the **sync** `run()` used here it falls back to `pause()`, which sets the token and
  breaks the run loop at the **next step boundary**. So cancellation is cooperative: a
  blocking non-streaming model call (default `stream=False`) can't be interrupted
  mid-request, so a cancel may take up to the rest of that call (bounded by the SDK's
  request `timeout`, 300s). What it guarantees: the run stops instead of finishing its
  remaining steps, the conversation is left **PAUSED**, and `send_message()` + a later
  `run()` resumes cleanly (verified against the SDK: PAUSED -> new message -> FINISHED).
- **TUI (`nsh`)**: `ChatTUI` bound `ctrl+c` -> `action_cancel_or_quit` (was `quit_session`):
  while `_busy` it calls `request_cancel()` and stays; when idle it quits. `cancel_turn`
  (a `() -> bool|"shell"`) is passed into `ChatTUI` from `run_tui_session`; `"shell"`
  means a `!cmd` child was killed (the conversation wasn't touched). A message typed
  while `_busy` is **queued** (`_queued_line`) and sent by `_drain_queue()` from
  `_finish_turn`/`_fail_turn` (both run on the UI thread *after* the turn worker has
  returned, so the next worker is safe to spawn). `_finish_turn` drains only when `/train`
  is off; with `/train on` the grade modal goes up first and its dismiss callback drains
  the queue (a queued message must not start a turn *under* the modal). `_cancel_wanted`
  is consumed by `_note_cancel()`, called from **both** finish *and* fail paths: a
  cancelled turn can end by raising (the SDK raises on an interrupted call), and leaking
  the flag would make the next normal turn print "turn cancelled — the conversation is
  paused". A `/` command other than `/cancel` typed while busy can't be queued (it acts on
  the session) — the status says "'<cmd>' was not run" instead of dropping it silently.
  `/cancel` typed while busy routes to the same cancel; typed idle it says
  "nothing to cancel". `/cancel` is in `CHAT_COMMANDS` (completion + help).
- **Line mode** (`main.chat` loop): `KeyboardInterrupt` during `_run_conversation()` is
  caught, calls `request_cancel(conversation)` and echoes "turn cancelled — conversation
  paused". A raw KeyboardInterrupt otherwise leaves the SDK state stuck `RUNNING`; the
  `interrupt()`/`pause()` settles it to PAUSED so the next message resumes. `/cancel` at
  the line prompt just says nothing is running (the loop blocks during a turn; Ctrl-C is
  the mechanism).
- Tests: `tests/unit/test_cancel.py` (request_cancel/status helpers);
  `tests/unit/test_tui.py` (`*ctrl_c*`, `*queued*`, `*slash_cancel*`) -- Ctrl-C cancels
  and stays, idle Ctrl-C quits, a message typed while busy is queued and sent next,
  `/cancel` cancels vs. "nothing to cancel".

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
  in ``#bottom`` between ``#prompt`` and ``#infobar`` (CSS ``height: auto;
  max-height: 7`` so an LLM-written summary can wrap to a few lines;
  ``-hidden`` -> ``display: none`` so it takes no space until there's something
  to say). A ``set_interval`` timer (``summary_window`` seconds, default 300)
  started in ``on_mount`` calls ``_post_summary``, which **updates the bar in
  place** via ``render_summary_bar`` -- it does NOT scroll away with ``#log``
  (earlier version mounted into the transcript; changed 2026-12-14). 0/None
  disables it. Interval comes from the ``summary_minutes`` setting (default 5,
  ``0`` = off) via ``main._summary_window_seconds(saved)`` ->
  ``run_tui_session(summary_window=)`` -> ``ChatTUI(summary_window=)``. Built
  from what the UI saw, no disk I/O.
- **LLM summary**: with a ``summarize`` callable (``main.chat`` passes
  ``make_summarizer(lambda: _active_holder["resolved"])`` -- looked up per call so
  a mid-session /profile switch is picked up), ``_post_summary`` spawns a worker
  when ``needs_llm_summary()`` is true (>=2 messages and new history since the
  last summary). ``set_llm_summary(text, covered=n)`` stamps ``_llm_summary_at =
  covered`` -- the history length the summary was **written from**, captured on
  the UI thread before the worker starts, *not* the length at store time (else
  exchanges that arrived during the model call are wrongly treated as covered and
  the bar never refreshes). The summary LLM is a separate client (usage_id
  "summary") so its spend is not in the conversation's cost total. There is a
  ``_summary_in_flight`` guard so one summary runs at a time.
- ``_flatten`` snippet: strips Markdown (headings/bullets/fences/emphasis) but
  keeps ``snake_case`` and ``__dunder__`` identifiers (a ``_`` run flanked by word
  chars is code, not emphasis; ``__x__`` is protected from stripping). Skips a
  filler lead-in ("Sure.", "Let me check.") to open with the first real sentence;
  a sentence that merely *starts* with a filler opener + content is kept.
- Tests: ``tests/unit/test_tui.py`` (``*summary*``) -- tally, render (plain +
  styled), ``render_summary_bar`` one-liner, visualizer-feeds-summary, timer
  fills the pinned bar (and not the log), bar starts hidden, zero window
  disables, settings coercion, ``_summary_window_seconds``, plus LLM-summary /
  ``needs_llm_summary`` / covered-stamp / ``_flatten`` identifier+filler cases.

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
