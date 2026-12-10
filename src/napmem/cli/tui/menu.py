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


@dataclass
class ReviewItem:
    """One labellable target shown in the review screen."""

    id: str
    kind: str            # episode | node | relationship
    title: str
    body: str = ""


class LabelReviewScreen(ModalScreen[None]):
    """Step through targets and label each: g/b/1-5 for episodes, c/x/r(+e).

    Applies a verdict per item through ``apply(item, verdict, text)`` (the
    caller's wrapper over napmem.derived.labels), then advances. Keys:
      n / p      next / previous
      g / b      good / bad (episodes)
      1-5        rate (episodes)
      c          confirm (records)
      x          reject  (records, "wrong")
      r          retire  (records, "outdated")
      e          edit -> prompt for replacement text (records: correct)
      q          quit
    """

    BINDINGS: BindingType = [  # type: ignore[assignment]
        Binding("q", "quit", "Quit", show=False),
        Binding("n", "next", "Next", show=False),
        Binding("p", "prev", "Prev", show=False),
        Binding("g", "verdict('good')", "Good", show=False),
        Binding("b", "verdict('bad')", "Bad", show=False),
        Binding("c", "verdict('confirm')", "Confirm", show=False),
        Binding("x", "verdict('reject')", "Reject", show=False),
        Binding("r", "verdict('retire')", "Retire", show=False),
        Binding("e", "edit", "Edit", show=False),
        Binding("1", "verdict('1')"), Binding("2", "verdict('2')"), Binding("3", "verdict('3')"),
        Binding("4", "verdict('4')"), Binding("5", "verdict('5')"),
    ]

    DEFAULT_CSS = """
    LabelReviewScreen { align: center middle; }
    LabelReviewScreen > Vertical {
        width: 85%; max-width: 110; height: auto; max-height: 85%;
        border: thick $accent; background: $surface; padding: 1 2;
    }
    LabelReviewScreen #lr-progress { color: $text-muted; }
    LabelReviewScreen #lr-title { text-style: bold; padding: 1 0 0 0; }
    LabelReviewScreen #lr-body { padding: 1 0; height: auto; max-height: 18; }
    LabelReviewScreen #lr-keys { color: $text-muted; padding: 1 0 0 0; }
    """

    def __init__(self, items: list[ReviewItem], apply) -> None:
        super().__init__()
        self._items = items
        self._apply = apply
        self._i = 0
        self._done = 0

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label("", id="lr-progress", markup=False)
            yield Label("", id="lr-title", markup=False)
            yield Label("", id="lr-body", markup=False)
            yield Label("keys: n/p move · g/b/1-5 (episode) · c/x/r (record) · q quit",
                        id="lr-keys", markup=False)

    def on_mount(self) -> None:
        self._render()

    def _cur(self) -> Optional[ReviewItem]:
        return self._items[self._i] if 0 <= self._i < len(self._items) else None

    def _render(self) -> None:
        it = self._cur()
        self.query_one("#lr-progress", Label).update(
            f"{self._i + 1} of {len(self._items)}   ·   {self._done} labelled")
        if it is None:
            self.query_one("#lr-title", Label).update("nothing left to label")
            self.query_one("#lr-body", Label).update("")
            return
        self.query_one("#lr-title", Label).update(f"[{it.kind}] {it.title}")
        body = it.body if len(it.body) <= 1200 else it.body[:1200] + "…"
        self.query_one("#lr-body", Label).update(body)

    def _advance(self) -> None:
        self._done += 1
        self._i += 1
        if self._i >= len(self._items):
            self.dismiss(None)
        else:
            self._render()

    def action_next(self) -> None:
        self._i = min(self._i + 1, len(self._items) - 1)
        self._render()

    def action_prev(self) -> None:
        self._i = max(self._i - 1, 0)
        self._render()

    def action_quit(self) -> None:
        self.dismiss(None)

    def action_edit(self) -> None:
        # Inline text editing is available in the web UI (`/label-web`); keep
        # the binding safe so pressing `e` never raises an unhandled error.
        self.query_one("#lr-keys", Label).update(
            "use /label-web for inline text edits · n/p move · c/x/r · q quit"
        )

    def action_verdict(self, verdict: str) -> None:
        it = self._cur()
        if it is None:
            return
        try:
            if verdict.isdigit():
                self._apply(it, "confirm", None, rating=int(verdict))
            else:
                self._apply(it, verdict, None)
        except Exception as exc:  # noqa: BLE001 - report error, do not count as labelled
            self.query_one("#lr-keys", Label).update(f"error: {exc} · n to skip · q quit")
            return
        self._advance()
