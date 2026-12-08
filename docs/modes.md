# Modes

A *mode* is a named stance the harness adopts for a stretch of a session -- what
kind of work you're doing -- so the prompt, tools, permissions, and possibly the
model change together.

**Status:** spec v1 below is built (`src/napmem/modes.py`, `/mode` and
`/system-prompt` in chat, the `mode.switch` event, the TUI mode chip), except
the two items marked *not built*: restoring the mode on resume, and
`/system-prompt --raw`. The earlier sections are the design notes it came from.

## What a mode is (the levers)

A mode is a bundle of overrides applied at the agent/harness layer, not just a
prompt tweak:

- **System prompt delta** -- the main, cheap lever ("plan first, don't change
  anything", "explain thoroughly", "associate freely").
- **Tool set** -- which tools are even *offered*. The enforced lever: a tool the
  model can't see in the schema, it can't call. Plan modes withhold mutating
  tools; chat modes offer none.
- **Permission / approval policy** -- auto-run vs. ask before risky ops.
- **Model / params** -- a fast cheap model for chat/curiosity, a strong
  deliberate one for learning/architecture.
- **Loop behavior / output shaping** -- iteration caps, how results render.

Prompt is advisory; tool gating is structural. Good modes do both -- state the
intent *and* remove the ability to violate it.

## The user's modes (cognitive stances)

- **Deep learning / absorption** -- info-intake; read-only; thorough explanation;
  strong reasoning model.
- **Curiosity** -- free association, follow tangents, don't structure yet; fast,
  cheap.
- **Code** -- full tools (terminal, file editor); precise; coding-strong model.
- **Design / plan** -- propose, surface tradeoffs, ask; read-only; strong model.
- **Architecture** -- zoom out: structure, boundaries, invariants; read-only.
- **Drinking** -- just chat, let prompt drift lead; no tools; fast, cheap.

Observation: several differ only by prompt stance (learning vs. architecture vs.
design are all read-only + reasoning), so they could share a tool set and swap
only the prompt delta. Tool gating really only splits code (full) from the rest.
Some may be the same mode under two names -- merge rather than maintain a no-op.

## Switching: explicit, not auto-detected

Decision: **explicit switching** (`/mode <name>` + a clickable chip), sticky
until changed. Auto-detection is ambiguous (the same sentence is a learning or a
code question depending on intent), a wrong guess is disruptive, and *declaring*
a mode is itself a focusing act. At most, detection may *suggest* softly
("looks like code -- /code?") but never switch silently.

## Mode switches are semantic events

Because the model is stateless and the whole history is re-sent each turn, a mode
switch changes the system prompt around the *same* history -- the model re-reads
the entire conversation under new instructions, which materially changes the
forward pass (every token's representation depends on the prompt via attention).
Consequences:

- Mode deltas should be **additive and careful**, not a wholesale prompt
  replacement (which can make the model feel it "woke up in a different body"
  and mishandle the history).
- A switch should **inject a short transition line into the conversation**
  ("switching to code mode -- treat the above as background, not requirements")
  rather than relying on the system prompt alone to recontextualize. A visible
  bridge beats a silent recolor.
- Switching should be **visible** (the info bar shows the current mode), since
  it recolors everything that follows.

## Related: /system-prompt

The user wants nsh to be able to answer "what's your system prompt?" on demand
-- `/system-prompt` should show the *effective instruction block* (OpenHands base
template + user override + mode delta + tool descriptions), not the full request
with history. Note the system prompt is sent on **every** call (the model is
stateless) and is not duplicated in history; only the history grows. Tool
descriptions are part of it, so it shifts slightly when tools materialize or a
mode changes -- the display should reflect the current mode/tools truthfully.

## Spec v1 (built)

Scope: a working mode switch in the TUI + line mode, prompt-delta only (tool
gating deferred -- see below). Goal is the mechanism, then tune prompts.

### Data
`napmem/modes.py`:
- `@dataclass(frozen=True) Mode: name, label, prompt_delta, tool_policy (reserved), model_hint (reserved)`
- `MODES: dict[str, Mode]` with an initial set: `default`, `plan`, `code`,
  `learn`, `chat`. Each `prompt_delta` is a short additive paragraph (never a
  wholesale replacement -- see "semantic events" above).
- `get_mode(name) -> Mode` (falls back to `default`), `list_modes()`.

### State
- Current mode is per-session, held alongside the active model (a
  `_active_holder`-style dict in `chat`, updated on switch). Defaults to
  `default`.
- *Not built:* persisting the mode in the session registry so resume restores
  it. Today every `chat` start (including a resume) begins in `default`.

### Switching
- `/mode` (no arg) lists modes; `/mode <name>` switches.
- On switch: rebuild the agent's system prompt from base + mode delta (reuse the
  existing `_swap_model`-style agent swap; only `system_prompt` changes), record
  a `MODE_SWITCH` event (mode, previous), and **inject a one-line transition
  message into the conversation** ("switched to <mode> mode") so the re-read is
  visible, not silent.
- TUI: a clickable `mode` chip in the info bar (reuses `MenuLaunch`/`MenuScreen`).

### /system-prompt
- `/system-prompt` prints the effective instruction block: the agent's current
  `system_prompt` (base + override + mode delta), with a header line naming the
  mode and tool count. (*Not built:* a `--raw` option.) Read-only, works in
  both interfaces. (Tool descriptions are part of it; note that it reflects the
  *current* mode/tools.)

### Explicitly deferred (documented, not built)
- Tool gating per mode (enforced levers) -- needs the tool-set plumbing.
- Model-per-mode -- needs the model override to compose with the explicit chip.
- Auto-detection -- deliberately not doing it (see "Switching" above).
- Restoring the mode on resume, and `/system-prompt --raw` (see above).

### Tests
- `get_mode`/`list_modes`; unknown mode falls back.
- Switching updates the active prompt + records the event + injects the
  transition line; `/system-prompt` reflects it.
- TUI: mode chip opens the menu; choosing a mode applies it.
