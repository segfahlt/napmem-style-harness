"""``nsh`` -- the short daily-driver command.

``nsh`` is ``napmem chat`` with the interface defaulted to the full-screen TUI,
so day-to-day use is one short command. An explicit ``--tui``/``--no-tui`` wins;
otherwise a saved ``/settings tui off`` is honored; otherwise the TUI turns on.

Everything else (workspace, model, resume behaviour) is normal ``napmem chat``
behaviour, including the persisted ``~/.napmem/settings.json`` defaults.
"""

from __future__ import annotations

import sys

from napmem import settings
from napmem.cli.main import app


def _has_explicit_tui(argv: list[str]) -> bool:
    return any(a in {"--tui", "--no-tui"} or a.startswith("--tui=") for a in argv)


def main() -> None:
    """Entry point: run ``napmem chat`` with the TUI on by default.

    An explicit ``--tui``/``--no-tui`` wins; otherwise a saved
    ``/settings tui off`` is honored; otherwise the TUI is turned on.
    """
    args = sys.argv[1:]
    if not _has_explicit_tui(args):
        # TUI *on* by default. `settings.load()` always returns a `tui` key
        # (its DEFAULT is False, for `napmem chat`), so we must ask whether the
        # user explicitly saved a value: if they didn't, nsh turns the TUI on;
        # if they saved `tui off`, honor it.
        saved = settings.load()
        tui_on = saved["tui"] if settings.is_set("tui") else True
        if tui_on:
            args = ["--tui", *args]
    sys.argv = ["napmem", "chat", *args]
    app()


if __name__ == "__main__":
    main()
