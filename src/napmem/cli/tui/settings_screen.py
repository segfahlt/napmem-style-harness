"""The per-model settings screen for ``napmem chat --tui``.

Opened from the clickable **model** chip (or ``/settings-model``), it asks
:func:`napmem.model_params.describe` which parameters the *current* model
actually accepts, then renders each as the right widget -- a dropdown for
enums like reasoning effort, a numeric field for temperature/top-p/seed, a
switch for booleans. Values come from the per-model sidecar (what you've tuned
before) or the parameter's own default.

Saving writes to that sidecar (keyed by ``provider/model``, so it applies to
every profile using the model) and invokes the supplied ``on_save`` callback so
the app can apply the change to the live conversation immediately.

Everything here imports ``textual`` at module import, so it is only imported
from the already-guarded TUI code path.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Select, Static, Switch

from napmem.model_params import ModelSpec, ParamSpec


class ModelSettingsScreen(ModalScreen[Optional[dict]]):
    """Edit the tunables for one ``provider/model``.

    Dismisses with ``{key: value}`` on Save (values may be ``None`` to reset a
    param to its default) or ``None`` on Cancel/Esc.
    """

    BINDINGS: BindingType = [  # type: ignore[assignment]
        Binding("escape", "cancel", "Cancel", show=False),
    ]

    DEFAULT_CSS = """
    ModelSettingsScreen { align: center middle; }
    ModelSettingsScreen > Vertical {
        width: 80%;
        max-width: 100;
        height: 80%;
        border: thick $accent;
        background: $surface;
        padding: 0 1;
    }
    ModelSettingsScreen #ms-title { padding: 1 1 0 1; text-style: bold; }
    ModelSettingsScreen #ms-sub { padding: 0 1; color: $text-muted; }
    ModelSettingsScreen #ms-form { height: 1fr; }
    ModelSettingsScreen .row { height: auto; padding: 1 1 0 1; }
    ModelSettingsScreen .row Label { width: 24; }
    ModelSettingsScreen .row .help { color: $text-muted; padding: 0 1; width: 1fr; }
    ModelSettingsScreen .row-control { width: 24; }
    ModelSettingsScreen .row Input { width: 16; }
    ModelSettingsScreen #ms-buttons { height: auto; padding: 1; align-horizontal: right; }
    ModelSettingsScreen #ms-buttons Button { margin: 0 0 0 2; }
    """

    def __init__(self, spec: ModelSpec, current: dict[str, Any],
                 on_save: Callable[[dict[str, Any]], None], *,
                 capabilities: Optional[dict] = None) -> None:
        super().__init__()
        self._spec = spec
        self._current = dict(current or {})
        self._on_save = on_save
        self._controls: dict[str, Any] = {}

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(f"Model settings · {self._spec.model}", id="ms-title")
            yield Static(self._summary(), id="ms-sub", markup=False)
            with VerticalScroll(id="ms-form"):
                if self._spec.note:
                    yield Static(self._spec.note, classes="help")
            with Horizontal(id="ms-buttons"):
                yield Button("Reset all", id="ms-reset")
                yield Button("Cancel", id="ms-cancel")
                yield Button("Save", id="ms-save", variant="primary")

    def _summary(self) -> str:
        caps = self._spec.capabilities or {}
        bits = []
        if caps.get("reasoning"):
            bits.append("reasoning")
        if caps.get("vision"):
            bits.append("vision")
        if caps.get("max_input_tokens"):
            bits.append(f"ctx {caps['max_input_tokens']}")
        if caps.get("max_output_tokens"):
            bits.append(f"max-out {caps['max_output_tokens']}")
        bitstr = "  ·  ".join(bits)
        return ("capabilities: " + bitstr) if bitstr else "tune what this model accepts; blank = default"

    def on_mount(self) -> None:
        # Build one labelled row per parameter, each with its control.
        form = self.query_one("#ms-form", VerticalScroll)
        for spec in self._spec.parameters:
            control = self._build_control(spec)
            children = [Label(spec.label, classes="row-label"), control]
            if spec.help:
                children.append(Static(spec.help, classes="help"))
            form.mount(Horizontal(*children, classes="row"))

    def _build_control(self, spec: ParamSpec):
        current = self._current.get(spec.key)
        if spec.kind == "enum":
            opts = [("(default)", "__default__")] + [(c, c) for c in spec.choices]
            value = current if current in (spec.choices or ()) else "__default__"
            control: Any = Select(opts, value=value, allow_blank=False, id=f"ctl-{spec.key}")
        elif spec.kind == "bool":
            default = bool(spec.default)
            control = Switch(value=bool(current) if current is not None else default,
                             id=f"ctl-{spec.key}")
        else:
            display = "" if current is None else str(current)
            control = Input(value=display, placeholder="(default)", id=f"ctl-{spec.key}")
        self._controls[spec.key] = (spec, control)
        return control

    # -- collect + save -----------------------------------------------------

    def _collect(self) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for key, (spec, control) in self._controls.items():
            try:
                if spec.kind == "enum":
                    v = control.value
                    values[key] = None if v in (Select.BLANK, "__default__") else v
                elif spec.kind == "bool":
                    values[key] = bool(control.value)
                else:
                    raw = (control.value or "").strip()
                    if raw == "":
                        values[key] = None
                    elif spec.kind == "int":
                        values[key] = int(float(raw))
                    else:
                        values[key] = float(raw)
            except (ValueError, TypeError):
                # A bad entry is treated as "leave unchanged" (None) rather than
                # aborting the whole save; the field keeps its text on screen.
                values[key] = None
        return values

    def _save(self) -> None:
        values = self._collect()
        self._on_save(values)
        self.dismiss(values)

    def _reset(self) -> None:
        for key, (spec, control) in self._controls.items():
            if spec.kind == "enum":
                control.value = "__default__"
            elif spec.kind == "bool":
                control.value = bool(spec.default)
            else:
                control.value = ""

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id == "ms-save":
            self._save()
        elif event.button.id == "ms-reset":
            self._reset()
        else:
            self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)
