"""Persisted chat defaults (``~/.napmem/settings.json``).

Lets the caller remember the handful of choices that would otherwise be
re-passed as flags on every launch -- interface (line vs TUI), default
workspace, and what to do about the "resume the last session?" prompt -- so a
short command like ``nsh`` can start with sane defaults and the user can adjust
them in-session with ``/settings``.

Deliberately tiny and non-secret: it stores *preferences*, never API keys or
captured content. Unknown keys are preserved so a future version can add
settings without clobbering this one's file, and a corrupt/absent file falls
back to defaults rather than failing a launch.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

from napmem.config import atomic_write_json, napmem_home
from napmem.osutil import read_text_shared

# Documented, supported keys and their defaults.
# NOTE: ``tui`` defaults to False here so ``napmem chat`` stays line-mode and
# works everywhere (pipes, tests, non-TTY). The ``nsh`` command flips the
# effective default to TUI-on while still honoring an explicit --no-tui and a
# saved ``/settings tui off``.
DEFAULTS: dict[str, Any] = {
    "tui": False,            # whether nsh starts the full-screen TUI
    "workspace": None,       # default working directory; None -> ~/napmem
    "resume": "ask",         # "ask" | "auto" | "never"
    "activity": "auto",      # "auto" (NAPMEM_HOME/activity/<session>.log) | "off" | an explicit path
    "color": True,           # colorize the transcript (user vs assistant vs markdown)
    "summary_minutes": 5,    # TUI: refresh the "what we're doing" summary every N minutes (0 = off)
    "web_search": "auto",    # WebSearch tool: "auto" (best-effort) | "on" (warn if it can't register) | "off"
}

# Allowed values for the enum-ish settings (for validation in /settings).
_CHOICES = {
    "tui": {True, False},
    "resume": {"ask", "auto", "never"},
    "color": {True, False},
    "web_search": {"auto", "on", "off"},
}


def settings_file(home: Optional[Path] = None) -> Path:
    return (home or napmem_home()) / "settings.json"


def _raw(home: Optional[Path] = None) -> dict[str, Any]:
    """The on-disk settings dict (no defaults merged); {} if missing/corrupt."""
    try:
        raw = json.loads(read_text_shared(settings_file(home)))
    except (FileNotFoundError, ValueError, OSError):
        return {}
    return raw if isinstance(raw, dict) else {}


def is_set(key: str, home: Optional[Path] = None) -> bool:
    """True when ``key`` was explicitly written to the settings file.

    Lets a caller distinguish "the user never chose" (fall back to that
    command's own default) from "the user saved the default value" -- e.g.
    ``nsh`` turns the TUI on unless the user *explicitly* saved ``tui off``.
    """
    return key in _raw(home)


def load(home: Optional[Path] = None) -> dict[str, Any]:
    """Return persisted settings merged over :data:`DEFAULTS`.

    Never raises: a missing or malformed file yields the defaults.
    """
    path = settings_file(home)
    data: dict[str, Any] = dict(DEFAULTS)
    try:
        raw = json.loads(read_text_shared(path))
    except (FileNotFoundError, ValueError, OSError):
        return data
    if isinstance(raw, dict):
        data.update(raw)
    # Coerce booleans stored as strings.
    for key in ("tui", "color"):
        if isinstance(data.get(key), str):
            data[key] = data[key].strip().lower() in {"1", "true", "yes", "on"}
    return data


def _coerce_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _coerce(key: str, value: str) -> Any:
    if key in {"tui", "color"}:
        return _coerce_bool(value)
    if key == "resume":
        v = value.strip().lower()
        if v not in _CHOICES["resume"]:
            raise ValueError(f"resume must be one of ask|auto|never, got {value!r}")
        return v
    if key == "web_search":
        v = value.strip().lower()
        if v not in _CHOICES["web_search"]:
            raise ValueError(f"web_search must be one of auto|on|off, got {value!r}")
        return v
    if key == "activity":
        v = value.strip()
        if not v:
            return "auto"
        if v in {"auto", "off"}:
            return v
        return str(Path(v).expanduser())
    if key == "workspace":
        return str(Path(value).expanduser()) if value.strip() else None
    if key == "summary_minutes":
        try:
            minutes = float(value)
        except ValueError:
            raise ValueError(f"summary_minutes must be a number of minutes, got {value!r}") from None
        # ``inf``/``nan`` parse as floats but are not a usable interval (and
        # ``int(inf)`` raises OverflowError), so reject them as bad input.
        if not math.isfinite(minutes):
            raise ValueError(f"summary_minutes must be a finite number of minutes, got {value!r}")
        if minutes < 0:
            raise ValueError("summary_minutes must be >= 0 (0 turns the blurb off)")
        # Keep whole minutes as ints so the settings file stays tidy.
        return int(minutes) if minutes == int(minutes) else minutes
    return value


def set_value(key: str, value: str, home: Optional[Path] = None) -> Any:
    """Persist one setting (string value from the CLI). Returns the stored value.

    Raises ``ValueError`` for an unknown key or an invalid value. Unknown-key
    preservation means we only reject keys we don't recognise.
    """
    if key not in DEFAULTS:
        raise ValueError(
            f"unknown setting {key!r}; known: {', '.join(sorted(DEFAULTS))}"
        )
    # Persist *sparsely*: only keys the user has actually set (plus any unknown
    # keys already in the file, preserved). This keeps `is_set` meaningful and
    # stops saving one setting from pinning the others to their defaults (which
    # would, e.g., turn nsh's TUI off the first time any setting was saved).
    current = _raw(home)
    coerced = _coerce(key, value)
    current[key] = coerced
    atomic_write_json(settings_file(home), current, 0o600)
    return coerced


def handle_command(arg: str, home: Optional[Path], say) -> None:
    """Run ``/settings [key [value]]`` -- shared by line mode and the TUI.

    ``say(text)`` is the front-end's output sink (``typer.echo`` in line mode,
    the transcript writer in the TUI). With no args, lists current settings; with
    one arg, shows that key; with two, sets it. Never raises for bad input --
    reports the problem through ``say``.
    """
    parts = arg.split(maxsplit=1)
    if not parts:
        cur = load(home)
        say("settings (saved in ~/.napmem/settings.json):")
        for k in DEFAULTS:
            say(f"  {k} = {cur.get(k)!r}")
        say("change with: /settings <key> <value>   "
            "(tui: on|off, resume: ask|auto|never, workspace: <path>, "
            "activity: auto|off|<file>, color: on|off, summary_minutes: <n>, "
            "web_search: auto|on|off)")
        return
    key = parts[0]
    if len(parts) == 1:
        cur = load(home)
        if key not in DEFAULTS:
            say(f"unknown setting {key!r}; known: {', '.join(sorted(DEFAULTS))}")
            return
        say(f"{key} = {cur.get(key)!r}")
        return
    try:
        stored = set_value(key, parts[1], home)
    except ValueError as exc:
        say(str(exc))
        return
    say(f"{key} set to {stored!r} (applies to new sessions)")
