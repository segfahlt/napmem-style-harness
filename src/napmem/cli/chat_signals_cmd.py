"""Handlers for the in-chat feedback commands (``/rate``, ``/correct``, ``/accept``, ...)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import typer

from napmem import chat_signals as C

_END = "."


def _read_block(reader: Callable[..., str], what: str) -> str:
    typer.echo(f"enter {what}; finish with a line containing only '{_END}' (Ctrl-D also finishes, an empty block cancels)")
    lines: list[str] = []
    while True:
        try:
            line = reader("... ", complete=False)
        except (EOFError, KeyboardInterrupt):
            break
        if line.strip() == _END:
            break
        lines.append(line)
    return "\n".join(lines).strip()


def handle(stripped: str, home: Path, session_id: str, incognito: bool, reader: Callable[..., str]) -> None:
    """Run one signal command. Prints the outcome; never raises for bad input."""
    command, _, rest = stripped.partition(" ")
    rest = rest.strip()
    if incognito:
        typer.echo("this is an incognito session: nothing is recorded, so there is nothing to give feedback on")
        return

    if command == "/signals":
        c = C.session_signals(home, session_id)
        typer.echo(
            f"this session: rated good {c['rated_good']}, bad {c['rated_bad']}, other {c['rated_other']}; "
            f"corrected {c['corrected']}; changes accepted {c['accepted']}, rejected {c['rejected']}, edited {c['edited']}"
        )
        if not any(c.values()):
            typer.echo("nothing yet: /good, /bad, /rate N, /correct, /accept, /reject, /edit turn your reactions into training signal")
        return

    if command in ("/rate", "/good", "/bad"):
        if command == "/rate":
            first, _, note = rest.partition(" ")
            try:
                score = int(first)
            except ValueError:
                typer.echo("usage: /rate <1-5> [note]", err=True)
                return
        else:
            score, note = (5 if command == "/good" else 1), rest
        out = C.rate_last(home, session_id, score, note.strip() or None)
    elif command == "/correct":
        text = rest or _read_block(reader, "the corrected answer")
        out = C.correct_last(home, session_id, text) if text else C.Outcome(False, "cancelled: no text given")
    elif command in ("/accept", "/reject"):
        out = C.patch_signal(home, session_id, command[1:], note=rest or None)
    elif command == "/edit":
        text = rest or _read_block(reader, "your version of the change")
        out = C.patch_signal(home, session_id, "edit", edited=text) if text else C.Outcome(False, "cancelled: no text given")
    else:  # pragma: no cover - guarded by SIGNAL_COMMANDS
        return
    typer.echo(out.message, err=not out.ok)


def prompt_grade(home: Path, session_id: str, reader: Callable[..., str]) -> None:
    """After a turn, ask for a grade and record it (the /train-on capture prompt).

    Blocking by design: one keystroke, and you can't blow past it by accident --
    which is the whole point (feedback is easy to forget in the flow). ``s``/empty
    skips, ``g``/``b`` are 5/1, ``1``-``5`` a rating, ``c`` opens a corrected-answer
    block. Ctrl-C / Ctrl-D cancel the prompt (never the session).
    """
    try:
        ans = reader("grade [g]ood [b]ad [1-5] [c]orrect [s]kip > ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        typer.echo("")
        return
    if ans in ("", "s", "skip"):
        return
    if ans in ("g", "good"):
        out = C.rate_last(home, session_id, 5)
    elif ans in ("b", "bad"):
        out = C.rate_last(home, session_id, 1)
    elif ans.isdigit() and 1 <= int(ans) <= 5:
        out = C.rate_last(home, session_id, int(ans))
    elif ans in ("c", "correct"):
        text = _read_block(reader, "the corrected answer")
        out = C.correct_last(home, session_id, text) if text else C.Outcome(False, "cancelled: no text given")
    else:
        typer.echo("not a grade; skipping")
        return
    typer.echo(out.message, err=not out.ok)
