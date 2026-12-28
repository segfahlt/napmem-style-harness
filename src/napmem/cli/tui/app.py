"""The ``napmem chat --tui`` Textual application.

A thin shell around the existing napmem chat loop: a scrolling transcript on
top, an input box at the bottom. Everything with policy (``/profile``, ``!cmd``,
``/good``/``/bad``, incognito, model switching) stays in the caller; this app
only:

- collects a line of user input,
- hands it to a ``runner`` callable **in a worker thread** (so the UI stays
  responsive while the conversation runs),
- lets the runner's visualizer stream widgets into the transcript,
- shows a busy/status indicator while a turn is in flight,
- optionally **tails the activity log** into a side panel (``Ctrl-A``) so the
  agent's "working" traffic -- tool calls, observations, reasoning -- is one
  keystroke away instead of cluttering the transcript.

The runner is expected to fully process one input line and return when the turn
is done. It owns capture, model switching, and slash-command handling; this
widget knows none of that.

Importing this module requires the ``napmem[tui]`` extra (``textual``).
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Optional

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual import events
from textual.widgets import Footer, Input, OptionList, RichLog, Static
from textual.widgets.option_list import Option

from napmem.cli.tui.widgets import Collapsible, CollapsibleNavigationMixin

# Commands whose next token is an argument, so completing them should leave a
# space ready for it (kept in sync with ``_insert_command``'s palette behaviour).
_COMMANDS_WITH_ARG = {"/profile", "/settings", "/correct", "/rate", "/model", "/rename"}


class ChatInput(Input):
    """A single-line prompt that accepts multi-line pastes whole.

    Textual's stock ``Input`` keeps only the first line of a paste
    (``event.text.splitlines()[0]``), so copying several lines dropped
    everything after the first. We insert the whole paste, flattening embedded
    newlines to spaces -- the message is sent as one line anyway, and this way
    nothing is silently lost.

    ``prevent_default()`` is required: Textual dispatches a message to the
    handler in *every* class of the MRO, so without it the base
    ``Input._on_paste`` would run too and insert the first line again (paste
    would appear duplicated/garbled). ``stop()`` only stops bubbling to parent
    widgets, not base-class handlers.
    """

    def _on_paste(self, event: events.Paste) -> None:
        if event.text:
            text = " ".join(part.rstrip() for part in event.text.splitlines())
            selection = self.selection
            if selection.is_empty:
                self.insert_text_at_cursor(text)
            else:
                self.replace(text, *selection)
        event.prevent_default()
        event.stop()


class CommandSuggest(OptionList):
    """An inline ``/``-command autocomplete list shown under the prompt.

    Dropping this list over the input as a *modal* stole focus (so you couldn't
    keep typing to narrow the list). Instead it's a non-focusable strip: the
    :class:`~textual.widgets.Input` keeps focus and the app drives the
    highlight from the prompt's own key presses, filtering as you type. It's
    hidden (:attr:`display`) until the prompt holds a ``/``-prefix.
    """

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self.can_focus = False

    def show_matches(self, options: list[Option]) -> None:
        """Replace the rows and highlight the first (``OptionList.set_options``
        leaves the highlight unset, which would make Tab a no-op)."""
        self.set_options(options)
        if options:
            self.highlighted = 0

    def move(self, delta: int) -> None:
        count = self.option_count
        if count == 0:
            return
        current = self.highlighted if self.highlighted is not None else 0
        self.highlighted = (current + delta) % count


class MenuLaunch(Static):
    """A clickable chip in the info bar that opens a menu.

    ``kind`` names which menu (``commands`` / ``provider`` / ``model`` /
    ``profile``); clicking posts :class:`MenuLaunch.Clicked` for the app to
    handle. Rendered as a subtle ``[label]`` chip so it reads as a button.
    """

    class Clicked(Message):
        def __init__(self, kind: str) -> None:
            super().__init__()
            self.kind = kind

    def __init__(self, kind: str, text: Any, *, id: str | None = None) -> None:
        super().__init__(text, markup=False, id=id)
        self.kind = kind

    def on_click(self, event) -> None:  # noqa: ANN001 - textual event
        event.stop()
        self.post_message(self.Clicked(self.kind))


class ChatTUI(CollapsibleNavigationMixin, App):
    """The full-screen chat app.

    ``run_turn(line) -> None`` processes one input line to completion (may push
    assistant/tool widgets through the visualizer). It is invoked on a worker
    thread. ``should_exit(line) -> bool`` decides whether a line ends the
    session (``exit``/``quit``/EOF).

    ``activity_path``, when set, is the file the agent's tool/reasoning traffic
    is written to; ``Ctrl-A`` toggles a panel that tails it.
    """

    CSS = """
    Screen { layout: vertical; }
    #log { height: 1fr; padding: 0 1; }
    .recap { background: $boost; border-left: thick $accent; padding: 0 1; margin: 0 0 1 0; }
    .summary { color: $text-muted; padding: 0 1; margin: 0 0 1 0; }
    #summary { height: auto; max-height: 7; padding: 0 0; color: $text-muted; }
    #summary.-hidden { display: none; }
    #activity {
        height: 40%;
        padding: 0 1;
        border-top: solid $accent;
        background: $surface;
        display: none;
    }
    #activity.-visible { display: block; }
    #status { height: 1; padding: 0 1; color: $text-muted; }
    #bottom { height: auto; width: 100%; }
    #prompt { height: 3; }
    #commands-suggest {
        height: auto;
        max-height: 12;
        border: thick $accent;
        background: $surface;
        display: none;
    }
    #commands-suggest.-visible { display: block; }
    #infobar { height: 1; background: $panel; width: 100%; padding: 0 0; }
    MenuLaunch { width: auto; padding: 0 1; margin: 0 1 0 0; color: $text; }
    MenuLaunch:hover { background: $accent; color: $text; }
    MenuLaunch.-hidden { display: none; }
    #info-ctx { width: auto; padding: 0 1; color: $text-muted; }
    #infobar .spacer { width: 1fr; }
    Footer { dock: bottom; }
    """

    BINDINGS = [
        ("ctrl+o", "toggle_all", "Expand/collapse all"),
        ("ctrl+a", "toggle_activity", "Activity log"),
        ("ctrl+p", "command_palette", "Commands"),
        ("ctrl+t", "tune_model", "Tune model"),
        ("ctrl+c", "cancel_or_quit", "Cancel turn / quit"),
    ]

    def __init__(
        self,
        run_turn: Callable[[str], None],
        should_exit: Callable[[str], bool],
        *,
        banner: str = "",
        on_quit: Callable[[], None] | None = None,
        visualizer: Any | None = None,
        activity_path: Optional[Path] = None,
        info_text: Any | None = None,
        api: Any | None = None,
        recap: Any | None = None,
        summary_window: float = 300.0,
        summarize: Any | None = None,
        cancel_turn: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__()
        self._run_turn = run_turn
        self._cancel_turn = cancel_turn
        self._should_exit = should_exit
        self._banner = banner
        self._on_quit = on_quit
        self._visualizer = visualizer
        self._activity_path = activity_path
        self._info_text = info_text
        self._api = api
        self._recap = recap
        self._activity_visible = False
        self._activity_pos = 0          # bytes of the file already shown
        self._activity_timer = None
        self._summary_window = summary_window
        self._summary_timer = None
        self._summary_state = None
        # Optional ``summarize(summary_snapshot) -> str``: asks an LLM (usually
        # the active chat model) for a 2-3 sentence session summary. Runs off the
        # UI thread when the timer fires; without it the bar just quotes the last
        # couple of exchanges.
        self._summarize = summarize
        self._summary_in_flight = False
        self._busy = False
        # A message typed while a turn is in flight: held here and sent as soon
        # as the turn unwinds, so you can correct yourself (or move on) without
        # waiting the model out. ``_cancel_wanted`` remembers that the in-flight
        # turn was cancelled, so its finish reads as "cancelled" not "thinking".
        self._queued_line: str | None = None
        self._cancel_wanted = False
        self._ui_thread_id: int | None = None
        self._suppress_suggest: str | None = None
        self._right_click_selection: str | None = None

    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="log")
        yield RichLog(id="activity", highlight=False, markup=False, wrap=True, auto_scroll=True)
        yield Static("", id="status")
        yield Footer()
        with Vertical(id="bottom"):
            yield CommandSuggest(id="commands-suggest")
            yield ChatInput(placeholder="message, /command, or 'exit'", id="prompt")
            yield Static("", id="summary", markup=False, classes="-hidden")
            with Horizontal(id="infobar"):
                yield MenuLaunch("provider", "", id="chip-provider")
                yield MenuLaunch("model", "", id="chip-model")
                yield MenuLaunch("profile", "", id="chip-profile")
                yield MenuLaunch("mode", "", id="chip-mode")
                yield Static("", id="info-ctx", markup=False)
                yield MenuLaunch("cost", "", id="chip-cost")
                yield Static("", classes="spacer")
                yield MenuLaunch("model-settings", "⚙ tune", id="chip-tune")
                yield MenuLaunch("commands", "☰ commands", id="chip-commands")

    def on_mount(self) -> None:
        self._ui_thread_id = threading.get_ident()
        log = self.query_one("#log", VerticalScroll)
        if self._recap is not None:
            # Its own widget so it wraps to the log width and keeps its styles,
            # rather than being flattened into the plain banner string.
            log.mount(Static(self._recap, markup=False, classes="recap"))
        if self._banner:
            log.mount(Static(self._banner, markup=False))
        if self._visualizer is not None:
            self._visualizer.attach(log, self)
        self._summary_state = getattr(self._visualizer, "_summary", None)
        if self._summary_window and self._summary_window > 0 and self._summary_state is not None:
            # A periodic "what we're doing" blurb so a long session stays legible.
            self._summary_timer = self.set_interval(
                self._summary_window, self._post_summary, name="session summary"
            )
        self.refresh_info()
        self.query_one("#prompt", Input).focus()

    def _post_summary(self) -> None:
        """Refresh the pinned "what we're doing" bar under the input box.

        If a summariser was supplied and the conversation has moved on since the
        last LLM summary, kick one off on a worker thread (so the UI never
        blocks on the model call) and refresh again when it lands.
        """
        if self._summary_state is None:
            return
        self._refresh_summary_bar()
        if (
            self._summarize is not None
            and not self._summary_in_flight
            and getattr(self._summary_state, "needs_llm_summary", lambda: False)()
        ):
            self._spawn_summary()

    def _spawn_summary(self) -> None:
        """Run the (blocking) LLM summary off the UI thread."""
        self._summary_in_flight = True
        # Snapshot now, on the UI thread: the history length this summary is
        # written from (exchanges that arrive while the model call is in flight
        # must not be marked as covered -- see SessionSummary.set_llm_summary).
        covered = len(self._summary_state.snapshot().history)

        def _work() -> None:
            try:
                text = self._summarize(self._summary_state)
                if text:
                    self._summary_state.set_llm_summary(text, covered=covered)
            except Exception:  # noqa: BLE001 - a summary is a nicety, never fatal
                pass
            finally:
                self._summary_in_flight = False
                try:
                    self.call_from_thread(self._refresh_summary_bar)
                except Exception:  # noqa: BLE001 - app shutting down
                    pass

        self.run_worker(_work, thread=True, name="session-summary")

    def _refresh_summary_bar(self) -> None:
        """Re-render the summary bar from the current summary state."""
        if self._summary_state is None:
            return
        from napmem.cli.tui.summary import render_summary_bar

        try:
            bar = self.query_one("#summary", Static)
        except Exception:  # noqa: BLE001
            return
        # Wrap to the bar's own width so a long answer reads across a couple of
        # lines instead of being clipped mid-word by a fixed column.
        width = max(40, bar.size.width or self.size.width)
        try:
            rendered = render_summary_bar(
                self._summary_state,
                color=getattr(self._visualizer, "_color", True),
                width=width,
            )
        except Exception:  # noqa: BLE001 - a summary is a nicety, never fatal
            return
        if rendered is None:
            bar.set_class(True, "-hidden")
            return
        bar.update(rendered)
        bar.set_class(False, "-hidden")

    def write_line(self, text: str) -> None:
        """Append a plain informational line to the transcript (thread-safe)."""
        widget = Static(text, markup=False)
        if threading.get_ident() == self._ui_thread_id:
            self.query_one("#log", VerticalScroll).mount(widget)
        else:
            self.call_from_thread(self.query_one("#log", VerticalScroll).mount, widget)

    def write_terminal_sequence(self, text: str) -> bool:
        """Write a raw escape sequence (e.g. an OSC title) to the terminal.

        Runs on the UI thread (marshalled with ``call_from_thread`` when the
        caller is a worker thread), so the bytes go out in the same thread that
        feeds the driver's frame writes rather than racing a render. Returns
        ``True`` if the write was accepted, ``False`` on failure / no driver.
        """
        def _write() -> bool:
            driver = getattr(self, "_driver", None)
            if driver is None:
                return False
            try:
                driver.write(text)
            except Exception:  # noqa: BLE001 - a title is cosmetic
                return False
            return True

        if threading.get_ident() == self._ui_thread_id:
            return _write()
        try:
            return self.call_from_thread(_write)
        except Exception:  # noqa: BLE001 - app shutting down / not running
            return False

    def refresh_info(self) -> None:
        """Rebuild the clickable info bar from ``api.info()`` (thread-safe)."""
        if self._api is None:
            return
        if threading.get_ident() != self._ui_thread_id:
            self.call_from_thread(self.refresh_info)
            return
        try:
            fields = self._api.info()
        except Exception:  # noqa: BLE001 - a cosmetic bar must never break the UI
            return
        try:
            self.query_one("#chip-provider", MenuLaunch).update(f"provider: {fields.provider or '—'}")
            self.query_one("#chip-model", MenuLaunch).update(f"model: {fields.model or '—'}")
            self.query_one("#chip-profile", MenuLaunch).update(
                f"profile: {fields.profile}" if fields.profile else "profile: —"
            )
            try:
                mode_name = self._api.mode_name()
            except Exception:  # noqa: BLE001
                mode_name = "default"
            self.query_one("#chip-mode", MenuLaunch).update(f"mode: {mode_name}")
            ctx = fields.context or ""
            self.query_one("#info-ctx", Static).update(f"ctx {ctx}".rstrip() if ctx else "")
            # Cost is its own clickable chip (opens the per-model breakdown).
            # Hidden until there's something to show.
            cost_chip = self.query_one("#chip-cost", MenuLaunch)
            cost_chip.update(fields.cost if fields.cost else "")
            cost_chip.set_class(not fields.cost, "-hidden")
        except Exception:  # noqa: BLE001
            pass

    # Back-compat: the session used to push a pre-rendered Text here.
    def set_info(self, text: Any) -> None:  # noqa: ARG002
        self.refresh_info()

    # -- menus (command palette + clickable info bar) -----------------------

    def on_menu_launch_clicked(self, message: "MenuLaunch.Clicked") -> None:
        message.stop()
        if message.kind == "model-settings":
            self.open_model_settings()
            return
        self.open_menu(message.kind)

    def action_command_palette(self) -> None:
        self.open_menu("commands")

    def action_tune_model(self) -> None:
        self.open_model_settings()

    def _open_label_review(self) -> None:
        """Open the labelling review modal over pending targets."""
        if self._api is None:
            return
        try:
            items = self._api.label_items()
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"could not load label targets: {type(exc).__name__}: {exc}")
            return
        if not items:
            self._set_status("nothing to label")
            return
        from napmem.cli.tui.menu import LabelReviewScreen

        self.push_screen(LabelReviewScreen(items, self._api.apply_label))

    def open_model_settings(self) -> None:
        """Open the per-model settings screen for the current model."""
        if self._busy:
            self._set_status("wait for the current turn to finish before tuning model settings")
            return
        if self._api is None or not hasattr(self._api, "model_settings"):
            self._set_status("model settings unavailable in this session")
            return
        try:
            spec, current = self._api.model_settings()
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"could not load model settings: {type(exc).__name__}: {exc}")
            return
        from napmem.cli.tui.settings_screen import ModelSettingsScreen

        def _saved(values) -> None:
            try:
                self._api.save_model_settings(values)
            except Exception as exc:  # noqa: BLE001
                self._set_status(f"save failed: {type(exc).__name__}: {exc}")
                return
            self.refresh_info()

        self.push_screen(ModelSettingsScreen(spec, current, _saved))

    def open_menu(self, kind: str, *, provider: str | None = None) -> None:
        """Open a menu of ``kind`` (commands/provider/model/profile) as a modal."""
        if self._busy:
            self._set_status("wait for the current turn to finish before opening menus")
            return
        if self._api is None:
            self._set_status("menus unavailable in this session")
            return
        try:
            title, items, hint = self._api.menu(kind, provider=provider)
        except Exception as exc:  # noqa: BLE001 - a broken menu must not kill the app
            self._set_status(f"menu failed: {type(exc).__name__}: {exc}")
            return
        from napmem.cli.tui.menu import MenuScreen

        screen = MenuScreen(title, items, hint=hint)
        self.push_screen(screen, lambda value: self._apply_menu_choice(kind, provider, value))

    def _apply_menu_choice(self, kind: str, provider: str | None, value: str | None) -> None:
        if value is None or self._api is None:
            return
        if kind == "commands":
            self._insert_command(value)
        elif kind == "provider":
            # Picking a provider lists that provider's models next. The option
            # value here is the bare provider name.
            self.open_menu("models", provider=value)
        elif kind == "mode":
            # value is "mode:<name>"
            self._api.choose_mode(value.split(":", 1)[1])
            self.refresh_info()
        else:
            # model / models: the option value is already a "model:prov:id" key.
            self._run_choice(value)

    def _insert_command(self, command: str) -> None:
        prompt = self.query_one("#prompt", Input)
        prompt.focus()
        if command in _COMMANDS_WITH_ARG:
            prompt.value = command + " "
        else:
            prompt.value = command
        prompt.cursor_position = len(prompt.value)

    def _run_choice(self, value: str) -> None:
        if self._api is None:
            return
        try:
            self._api.on_menu_choice(value)
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"switch failed: {type(exc).__name__}: {exc}")
            return
        self.refresh_info()

    # -- activity panel -----------------------------------------------------

    def action_toggle_activity(self) -> None:
        """Show/hide the tray that tails the agent's working traffic."""
        activity = self.query_one("#activity", RichLog)
        if self._activity_path is None:
            self._set_status("no activity log for this session")
            return
        self._activity_visible = not self._activity_visible
        activity.set_class(self._activity_visible, "-visible")
        if self._activity_visible:
            self._seed_activity()
            if self._activity_timer is None:
                self._activity_timer = self.set_interval(0.5, self._poll_activity)
            self._set_status(f"activity: {self._activity_path}  (Ctrl-A to hide)")
        else:
            if self._activity_timer is not None:
                self._activity_timer.stop()
                self._activity_timer = None
            self._set_status("")

    def _seed_activity(self) -> None:
        """Show everything written so far the first time the panel is opened."""
        if self._activity_path is None:
            return
        activity = self.query_one("#activity", RichLog)
        activity.clear()
        self._activity_pos = 0
        self._poll_activity()

    def _poll_activity(self) -> None:
        """Append any bytes added to the activity file since the last poll."""
        if self._activity_path is None:
            return
        try:
            size = self._activity_path.stat().st_size
        except OSError:
            return
        if size <= self._activity_pos:
            return
        try:
            with self._activity_path.open("r", encoding="utf-8", errors="replace") as fh:
                fh.seek(self._activity_pos)
                chunk = fh.read()
                self._activity_pos = fh.tell()
        except OSError:
            return
        activity = self.query_one("#activity", RichLog)
        for line in chunk.splitlines():
            activity.write(line)

    # -- input handling -----------------------------------------------------

    def _command_options(self) -> list[Option]:
        """All ``/``-commands as list rows (one-off, from the chat table)."""
        from napmem.cli.chat_input import CHAT_COMMANDS

        return [
            Option(f"{c.name}  [dim]{c.help}[/dim]", id=c.name)
            for c in CHAT_COMMANDS
        ]

    def on_input_changed(self, event: Input.Changed) -> None:
        # Typing "/" starts an inline command menu that *filters as you type*
        # (``/mo`` -> /model, /mode). It's a non-focusable strip under the
        # prompt so focus never leaves the input -- unlike the old modal
        # palette, which grabbed focus and swallowed further typing.
        suggest = self.query_one("#commands-suggest", CommandSuggest)
        text = event.value
        if self._suppress_suggest is not None and text == self._suppress_suggest:
            # This change came from completing a command, not typing: keep the
            # menu the completion just dismissed from springing back open.
            self._suppress_suggest = None
            suggest.remove_class("-visible")
            return
        # Only the command *name* narrows the list; once a space is typed the
        # prompt is free text (e.g. "/model gpt") and the menu goes away.
        if text.startswith("/") and " " not in text:
            prefix = text
            options = [o for o in self._command_options()
                       if o.id.startswith(prefix)]
            if options:
                suggest.show_matches(options)
                suggest.add_class("-visible")
                return
        suggest.remove_class("-visible")

    def _complete_command(self) -> None:
        """Fill the highlighted command into the prompt (cursor after it)."""
        suggest = self.query_one("#commands-suggest", CommandSuggest)
        option = suggest.highlighted_option
        if option is None or option.id is None:
            return
        prompt = self.query_one("#prompt", Input)
        command = option.id
        # Commands that take an argument get a trailing space to start typing it.
        new_value = command + " " if command in _COMMANDS_WITH_ARG else command
        self._suppress_suggest = new_value
        prompt.value = new_value
        prompt.cursor_position = len(prompt.value)
        suggest.remove_class("-visible")
        prompt.focus()

    def on_mouse_down(self, event: events.MouseDown) -> None:
        """Right-button press: snapshot the selection while it still exists.

        Windows Terminal copies the selected text on right-click. Textual's
        mouse parser numbers the right button 3, and Textual clears a selection
        on the *mouse-up* that ends a click -- before that click's own event is
        posted. So the text has to be read here, at the press.
        """
        if event.button == 3:
            self._right_click_selection = self.screen.get_selected_text()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        """Right-button release: copy the selection snapshotted on press.

        Handled on the mouse events rather than ``Click`` because a transcript
        cell (the ``Collapsible`` title) swallows clicks via ``stop()``, while
        the verbose mouse-down/up events still bubble to the App -- so
        right-click copies over the whole transcript, not just plain text.
        """
        if event.button != 3:
            return
        text = self._right_click_selection
        self._right_click_selection = None
        if text:
            self.copy_to_clipboard(text)

    def on_key(self, event: events.Key) -> None:
        # Drive the inline command menu from the prompt's own key presses so the
        # input keeps focus. Up/Down highlight, Tab/Enter accept, Esc hides.
        suggest = self.query_one("#commands-suggest", CommandSuggest)
        if not suggest.has_class("-visible"):
            return
        if self.query_one("#prompt", Input) is not self.focused:
            return
        if event.key == "down":
            suggest.move(1)
            event.stop()
        elif event.key == "up":
            suggest.move(-1)
            event.stop()
        elif event.key == "tab":
            self._complete_command()
            event.stop()
        elif event.key == "escape":
            suggest.remove_class("-visible")
            event.stop()
        # Enter is left to on_input_submitted so a fully-typed command can be
        # submitted directly; Tab is the explicit "complete this" gesture.

    def on_input_submitted(self, event: Input.Submitted) -> None:
        line = event.value
        self._suppress_suggest = None
        self.query_one("#commands-suggest", CommandSuggest).remove_class("-visible")
        prompt = self.query_one("#prompt", Input)
        prompt.value = ""
        if self._busy:
            # A turn is in flight. `/cancel` stops it; any other message is
            # queued and sent the moment the turn unwinds (so a correction
            # reaches the model instead of waiting for the answer you already
            # know is wrong). A *command* (other than /cancel) can't be queued
            # -- it acts on the session, not the conversation -- so say plainly
            # that it was dropped rather than clearing the prompt in silence.
            stripped = line.strip()
            if stripped == "/cancel":
                self.action_cancel_or_quit()
                return
            if stripped and not stripped.startswith("/"):
                self._queued_line = line
                self._set_status("queued — sent when this turn finishes (Ctrl-C cancels it)")
            elif stripped.startswith("/"):
                self._set_status(
                    f"busy — '{stripped.split(' ', 1)[0]}' was not run; "
                    "wait for the turn to finish, or Ctrl-C to cancel it"
                )
            else:
                self._set_status("busy — wait for the current turn to finish, or Ctrl-C to cancel")
            return
        if self._should_exit(line):
            self.exit()
            return
        if not line.strip():
            return
        if line.strip() == "/cancel":
            self._set_status("nothing to cancel")
            return
        if line.strip() == "/label" and self._api is not None and hasattr(self._api, "label_items"):
            # Opens a modal (UI thread) -- don't route to the turn worker.
            self._open_label_review()
            return
        self._set_status("thinking…")
        self._busy = True
        self._spawn_turn(line)

    def _spawn_turn(self, line: str) -> None:
        # run_turn touches the conversation synchronously; run it off the UI
        # thread so the app stays responsive. Widget mounts from the visualizer
        # are marshalled back via call_from_thread.
        self.run_worker(
            lambda: self._run_and_finish(line),
            thread=True,
            exclusive=True,
            name=f"turn:{line[:20]}",
        )

    def _run_and_finish(self, line: str) -> None:
        try:
            self._run_turn(line)
            self.call_from_thread(self._finish_turn)
        except Exception as exc:  # noqa: BLE001 - a bad turn must not kill the app
            # A failed turn must be visible, not a flashed-then-cleared status:
            # write the error into the transcript and leave it on the status line
            # (the turn is over, so nothing will overwrite it until the next one).
            detail = f"turn failed: {type(exc).__name__}: {exc}"
            self.call_from_thread(self._fail_turn, detail)

    def _fail_turn(self, detail: str) -> None:
        self._busy = False
        self._note_cancel()
        self.write_line(f"✗ {detail}")
        self._set_status(detail)
        self._drain_queue()

    def _note_cancel(self) -> None:
        """Consume a pending cancel request: say so, and clear the flag.

        Both turn-exit paths run this. A cancelled turn can end by *raising*
        (the SDK raises on an interrupted call) as well as by returning, so the
        flag must be cleared on the failure path too -- otherwise the next,
        perfectly normal, turn would claim it was cancelled.
        """
        if not self._cancel_wanted:
            return
        if self._cancel_wanted == "turn":
            # A killed `!command` is reported by the shell runner itself (and
            # the conversation wasn't touched); an interrupted conversation
            # turn is noted here.
            self.write_line("✗ turn cancelled — the conversation is paused; your next message continues from here")
        self._cancel_wanted = False

    def _finish_turn(self) -> None:
        self._busy = False
        self._note_cancel()
        self._set_status("")
        if self._activity_visible:
            self._poll_activity()
        # /train on: after each turn, ask for a grade (a modal over the prompt --
        # "blocking" in that you must grade or skip before your next message).
        # Ask *before* draining the queue: a queued message must not start a new
        # turn while the grade modal for the previous answer is still up.
        if self._api is not None and getattr(self._api, "train_on", lambda: False)():
            self._open_grade_menu()
        else:
            self._drain_queue()

    def _drain_queue(self) -> None:
        """Send a message the user typed while the last turn was still running."""
        line = self._queued_line
        if not line:
            return
        self._queued_line = None
        self._set_status("thinking…")
        self._busy = True
        self._spawn_turn(line)

    def action_cancel_or_quit(self) -> None:
        """Ctrl-C: stop the running turn if there is one, else quit the session.

        A turn is a blocking model call; quitting the app over a typo (the
        reason this exists) loses the whole session. So while busy this cancels
        the turn and leaves you at the prompt, ready to send the correction.
        """
        if self._busy:
            self.request_cancel()
            return
        self.action_quit_session()

    def request_cancel(self) -> None:
        """Ask the session to stop the in-flight turn (and say so in the UI)."""
        if not self._busy:
            return
        if self._cancel_turn is None:
            self._set_status("this session can't cancel a running turn")
            return
        try:
            asked = self._cancel_turn()
        except Exception:  # noqa: BLE001 - a cancel is best-effort
            asked = False
        if asked:
            # ``cancel_turn`` returns False when nothing could be cancelled,
            # "shell" when a `!command` child was killed (the shell runner
            # reports that itself; the conversation wasn't touched), or True
            # when a conversation turn was interrupted (the transcript gets
            # "turn cancelled" when the worker unwinds).
            if asked == "shell":
                self._cancel_wanted = "shell"
            else:
                self._cancel_wanted = "turn"
            self._set_status("cancelling…")
        else:
            self._set_status("nothing to cancel")

    def _open_grade_menu(self) -> None:
        from napmem.cli.tui.menu import MenuItem, MenuScreen

        items = [
            MenuItem("good", value="good", note="5/5"),
            MenuItem("bad", value="bad", note="1/5"),
            MenuItem("1", value="1"), MenuItem("2", value="2"), MenuItem("3", value="3"),
            MenuItem("4", value="4"), MenuItem("5", value="5"),
            MenuItem("skip", value="skip"),
        ]

        def _graded(value: Optional[str]) -> None:
            if value and value != "skip":
                self._api.grade(value)
            # The modal is up for as long as the user takes to grade; a message
            # queued during the last turn goes out now, not under the modal.
            self._drain_queue()

        self.push_screen(
            MenuScreen("Grade the last answer", items, hint="training-capture is on (/train off to stop)"),
            _graded,
        )

    def _set_status(self, text: str) -> None:
        self.query_one("#status", Static).update(text)

    # -- blocking prompts for worker-thread flows ---------------------------

    def ask_modal(self, title: str, *, hint: str = "", secret: bool = False,
                  initial: str = "", password: bool | None = None) -> Optional[str]:
        """Push a one-field :class:`PromptScreen` and block until it's answered.

        For flows that run on a worker thread (the profile wizard) but need to
        stop and ask the user something. The screen is pushed on the UI thread
        and this call waits on an :class:`threading.Event`; the UI stays live
        (the modal is focused and animated) while the worker is suspended.
        Returns the typed text, or ``None`` if the user cancelled.

        Must be called from a non-UI thread; calling it on the UI thread would
        deadlock (the event never fires because the UI can't pump the modal).
        """
        from napmem.cli.tui.profile_screen import PromptScreen

        secret = secret if password is None else password
        done = threading.Event()
        box: list[Optional[str]] = [None]

        def _collect(value: Optional[str]) -> None:
            box[0] = value
            done.set()

        self.call_from_thread(
            self.push_screen,
            PromptScreen(title, hint=hint, secret=secret, initial=initial),
            _collect,
        )
        done.wait()
        return box[0]

    # -- actions ------------------------------------------------------------

    def action_toggle_all(self) -> None:
        """Expand every collapsible if any is collapsed, else collapse all."""
        colls = list(self.query_one("#log").query(Collapsible))
        if not colls:
            return
        target = any(c.collapsed for c in colls)  # if any collapsed -> expand all
        for c in colls:
            c.collapsed = not target

    def action_quit_session(self) -> None:
        self.exit()

    def on_unmount(self) -> None:
        if self._summary_timer is not None:
            self._summary_timer.stop()
            self._summary_timer = None
        if self._on_quit is not None:
            self._on_quit()
