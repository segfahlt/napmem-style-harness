"""A minimal one-field prompt modal for the ``napmem chat --tui`` profile wizard.

The profile-creation flow reuses :mod:`napmem.cli.onboarding` unchanged (provider
picker -> API key -> model list -> model pick), which is a synchronous,
``input()``-driven conversation against an :class:`onboarding.IO`. To run that in
the full-screen TUI, the wizard runs on the turn worker thread while its ``IO``
bridge (*see* ``session._OnboardingIO``) marshals each ``ask``/``secret`` call to
the UI thread as one of these screens and blocks the worker until it's answered.

This screen is therefore deliberately tiny: a title, an optional hint, and one
:class:`~textual.widgets.Input`. It dismisses with the entered text (a
password-masked entry when ``secret=True``) or ``None`` on Escape. It does *not*
decide anything -- the branching lives in onboarding, exactly as in line mode.
"""

from __future__ import annotations

from typing import Optional

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Label, Static


class PromptScreen(ModalScreen[Optional[str]]):
    """Ask for a single line of text; dismiss with it (or ``None`` on cancel)."""

    BINDINGS: BindingType = [  # type: ignore[assignment]
        Binding("escape", "cancel", "Cancel", show=False),
    ]

    DEFAULT_CSS = """
    PromptScreen { align: center middle; }
    PromptScreen > Vertical {
        width: 80%;
        max-width: 90;
        height: auto;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    PromptScreen #ps-title { text-style: bold; padding: 0 0 1 0; }
    PromptScreen #ps-hint { color: $text-muted; padding: 0 0 1 0; }
    PromptScreen #ps-input { height: 3; }
    """

    def __init__(self, title: str, *, hint: str = "", secret: bool = False,
                 initial: str = "") -> None:
        super().__init__()
        self._title = title
        self._hint = hint
        self._secret = secret
        self._initial = initial

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(self._title, id="ps-title", markup=False)
            if self._hint:
                yield Static(self._hint, id="ps-hint", markup=False)
            yield Input(value=self._initial, password=self._secret, id="ps-input")

    def on_mount(self) -> None:
        field = self.query_one("#ps-input", Input)
        field.focus()
        field.cursor_position = len(self._initial)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.dismiss(event.value)

    def action_cancel(self) -> None:
        self.dismiss(None)
