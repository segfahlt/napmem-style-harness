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
from textual.containers import Vertical, VerticalScroll
from textual.widgets import Footer, Input, RichLog, Static

from napmem.cli.tui.widgets import Collapsible, CollapsibleNavigationMixin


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
    #infobar { height: 1; padding: 0 1; background: $panel; }
    Footer { dock: bottom; }
    """

    BINDINGS = [
        ("ctrl+o", "toggle_all", "Expand/collapse all"),
        ("ctrl+a", "toggle_activity", "Activity log"),
        ("ctrl+c", "quit_session", "Quit"),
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
    ) -> None:
        super().__init__()
        self._run_turn = run_turn
        self._should_exit = should_exit
        self._banner = banner
        self._on_quit = on_quit
        self._visualizer = visualizer
        self._activity_path = activity_path
        self._info_text = info_text
        self._activity_visible = False
        self._activity_pos = 0          # bytes of the file already shown
        self._activity_timer = None
        self._busy = False
        self._ui_thread_id: int | None = None

    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="log")
        yield RichLog(id="activity", highlight=False, markup=False, wrap=True, auto_scroll=True)
        yield Static("", id="status")
        yield Footer()
        with Vertical(id="bottom"):
            yield Input(placeholder="message, /command, or 'exit'", id="prompt")
            yield Static("", id="infobar", markup=False)

    def on_mount(self) -> None:
        self._ui_thread_id = threading.get_ident()
        log = self.query_one("#log", VerticalScroll)
        if self._banner:
            log.mount(Static(self._banner, markup=False))
        if self._visualizer is not None:
            self._visualizer.attach(log, self)
        if self._info_text is not None:
            self.query_one("#infobar", Static).update(self._info_text)
        self.query_one("#prompt", Input).focus()

    def write_line(self, text: str) -> None:
        """Append a plain informational line to the transcript (thread-safe)."""
        widget = Static(text, markup=False)
        if threading.get_ident() == self._ui_thread_id:
            self.query_one("#log", VerticalScroll).mount(widget)
        else:
            self.call_from_thread(self.query_one("#log", VerticalScroll).mount, widget)

    def set_info(self, text: Any) -> None:
        """Set the persistent info bar under the prompt (thread-safe).

        ``text`` is a Rich renderable (or str); the caller builds it from
        :mod:`napmem.cli.tui.infobar` + :func:`napmem.cli.tui.colors.info_bar`.
        """
        bar = self.query_one("#infobar", Static)
        if threading.get_ident() == self._ui_thread_id:
            bar.update(text)
        else:
            self.call_from_thread(bar.update, text)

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

    def on_input_submitted(self, event: Input.Submitted) -> None:
        line = event.value
        prompt = self.query_one("#prompt", Input)
        prompt.value = ""
        if self._busy:
            self._set_status("busy — wait for the current turn to finish")
            return
        if self._should_exit(line):
            self.exit()
            return
        if not line.strip():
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
        except Exception as exc:  # noqa: BLE001 - a bad turn must not kill the app
            self.call_from_thread(self._set_status, f"turn failed: {type(exc).__name__}: {exc}")
        finally:
            self.call_from_thread(self._finish_turn)

    def _finish_turn(self) -> None:
        self._busy = False
        self._set_status("")
        if self._activity_visible:
            self._poll_activity()

    def _set_status(self, text: str) -> None:
        self.query_one("#status", Static).update(text)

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
        if self._on_quit is not None:
            self._on_quit()
