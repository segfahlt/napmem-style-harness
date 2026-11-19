"""A small modal chooser for the ``napmem chat --tui`` interface.

One reusable :class:`MenuScreen` powers every clickable menu: the command
palette, and the provider / model / profile pickers in the prompt info bar. It
shows a titled, scrollable :class:`~textual.widgets.OptionList`; clicking an
item (or focusing it and pressing Enter) dismisses the modal with that item's
value; Escape cancels (dismisses with ``None``).

Callers get the verdict via ``push_screen(screen, callback)``: Textual invokes
``callback(value_or_None)`` when the screen is dismissed, so the app can act on
the choice without any blocking loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Label, OptionList
from textual.widgets.option_list import Option


@dataclass(frozen=True)
class MenuItem:
    """One row in a :class:`MenuScreen`.

    ``value`` is what is returned when the row is chosen (``None`` means the row
    is a non-selectable header/note rendered dimmed). ``label`` is the visible
    text; ``note`` is an optional secondary detail shown after it.
    """

    label: str
    value: Optional[str]
    note: str = ""

    def option(self) -> Option:
        if self.value is None:
            text = f"[dim]{self.label}[/dim]"
            if self.note:
                text += f"  [dim italic]{self.note}[/dim italic]"
            return Option(text, disabled=True)
        text = self.label
        if self.note:
            text += f"  [dim]{self.note}[/dim]"
        return Option(text, id=self.value)


class MenuScreen(ModalScreen[Optional[str]]):
    """A titled modal list; dismisses with the chosen value (or ``None`` on Esc)."""

    BINDINGS: BindingType = [  # type: ignore[assignment]
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("q", "cancel", "Cancel", show=False),
    ]

    DEFAULT_CSS = """
    MenuScreen { align: center middle; }
    MenuScreen > Vertical {
        width: 70%;
        max-width: 90;
        height: auto;
        max-height: 80%;
        border: thick $accent;
        background: $surface;
        padding: 0 1;
    }
    MenuScreen #menu-title {
        padding: 1 1 0 1;
        text-style: bold;
        color: $text;
    }
    MenuScreen #menu-hint {
        padding: 0 1 1 1;
        color: $text-muted;
    }
    MenuScreen #menu-list { height: auto; max-height: 24; background: $surface; }
    MenuScreen #menu-list > .option-list--option-highlighted {
        background: $accent;
        color: $text;
    }
    """

    def __init__(self, title: str, items: list[MenuItem], *, hint: str = "") -> None:
        super().__init__()
        self._title = title
        self._items = items
        self._hint = hint

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(self._title, id="menu-title")
            if self._hint:
                yield Label(self._hint, id="menu-hint")
            options = OptionList(*[it.option() for it in self._items], id="menu-list")
            yield options

    def on_mount(self) -> None:
        options = self.query_one("#menu-list", OptionList)
        # Focus the first *selectable* row so Enter works immediately.
        for index, item in enumerate(self._items):
            if item.value is not None:
                options.highlighted = index
                break
        options.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(event.option.id)

    def action_cancel(self) -> None:
        self.dismiss(None)
