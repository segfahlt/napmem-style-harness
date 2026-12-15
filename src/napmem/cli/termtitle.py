"""Set the terminal window/tab title via an OSC escape sequence.

Used by the ``/rename`` in-session command in both the line-mode chat loop and
the TUI. Terminals that support it (most modern ones: Windows Terminal, GNOME
Terminal, iTerm2, kitty, tmux, ...) show the title in the tab or window
chrome; terminals that ignore OSC 0/2 simply drop it.

The sequence is written only when the target stream is a TTY (so piped output
and tests never get stray escapes) and ``TERM`` is not ``dumb`` -- except in the
TUI, where it is routed through the app's own driver instead.
"""

from __future__ import annotations

import os
import sys
from typing import Optional


def _clean(title: str) -> str:
    """Strip control characters (incl. the BEL/ESC that terminate the OSC).

    The title is interpolated into an escape sequence, so a stray ~0x07 or
    ~0x1b in user input would let them inject further escapes. C1 controls
    (U+0080-U+009F, e.g. U+009C STRING TERMINATOR) are dropped too.
    """
    def _printable(ch: str) -> bool:
        code = ord(ch)
        if code < 0x20 or code == 0x7F:          # C0 controls + DEL
            return False
        if 0x80 <= code <= 0x9F:                 # C1 controls (incl. ST)
            return False
        return True

    return "".join(ch for ch in title if _printable(ch)).strip()


def title_sequence(title: str) -> str:
    """The OSC 0 sequence that sets the window/tab title, or ``""`` for an
    all-control/whitespace title. Pure, so callers (and tests) can see exactly
    the bytes that would be written."""
    clean = _clean(title)
    if not clean:
        return ""
    # OSC 0 sets both the icon name and the window title (OSC 2 is title only).
    return f"\x1b]0;{clean}\x07"


def set_terminal_title(title: str, stream: Optional[object] = None,
                       writer: Optional[object] = None) -> bool:
    """Set the terminal title to ``title``. Returns True when the sequence was written.

    ``writer`` (if given) wins over ``stream``: it is a ``write(text)`` callable,
    e.g. a TUI app's driver, so the sequence is queued behind the current frame
    instead of interleaving with it, and it is trusted (a live TUI is already
    attached to a real terminal). Otherwise the sequence is written to
    ``stream`` (``sys.__stdout__`` by default -- in the TUI ``sys.stdout`` is
    swapped out by Textual, so the real terminal fd is the reliable target),
    and only when that stream is a TTY and ``TERM`` is not ``dumb``.
    """
    seq = title_sequence(title)
    if not seq:
        return False
    if writer is not None:
        try:
            writer(seq)  # type: ignore[operator]
            return True
        except Exception:
            return False
    out = stream if stream is not None else getattr(sys, "__stdout__", None) or sys.stdout
    try:
        if not out.isatty():  # type: ignore[union-attr]
            return False
    except Exception:
        return False
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    try:
        out.write(seq)  # type: ignore[union-attr]
        out.flush()  # type: ignore[union-attr]
    except Exception:
        return False
    return True
