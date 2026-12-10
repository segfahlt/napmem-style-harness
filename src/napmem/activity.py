"""The "working" traffic stream -- tool calls, observations and reasoning that a
daily-driver session would otherwise dump into the chat window.

The chat window should show the *conversation* (your turns and the assistant's
answers). Everything else the agent does -- terminal commands, file edits, raw
tool output, its private reasoning -- is noise while you are reading, and you
only want it *on demand*. This module is that side channel:

- :class:`ActivityLog` appends plain-text lines to one file, flushing per line
  (thread-safe, so a worker thread can write while the UI reads). The file is the
  thing you ``tail -f`` in a second terminal, or the TUI tails into a panel you
  toggle with a keystroke.
- :func:`strip_ansi` keeps the file plain text (honest in ``less``/``grep``).

It is deliberately dumb (a file + a lock) so both front-ends -- the Textual TUI
and line mode -- share it, and so a crashed session still leaves the trace on
disk. ``incognito`` writes nothing: a session that leaves no capture should not
leave a stray log either.

:func:`default_path` picks ``$NAPMEM_HOME/activity/<session_id>.log`` so a
session's working traffic sits next to its other state and is trivially found
again (``/activity`` prints the exact path). A caller may pass an explicit path
(``nsh --activity FILE``) to override it.
"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Optional

from napmem.config import napmem_home
from napmem.events.scrubber import redact_pure
from napmem.osutil import O_BINARY, chmod_private, validate_safe_id

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")

# Process-wide locks keyed by resolved path, so two ActivityLog objects opened on
# the same file (a session opening a second one, or a late attach) can't
# interleave half-lines.
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def default_path(session_id: Optional[str] = None, home: Optional[Path] = None) -> Path:
    """``$NAPMEM_HOME/activity/<session_id or 'session'>.log`` (not created here)."""
    if session_id:
        validate_safe_id(session_id, "session_id")
    name = f"{session_id}.log" if session_id else "session.log"
    return (home or napmem_home()) / "activity" / name


def _lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _locks_guard:
        lock = _locks.get(key)
        if lock is None:
            lock = _locks[key] = threading.Lock()
        return lock


class ActivityLog:
    """Append-only, line-flushed, thread-safe plain-text log.

    ``enabled=False`` (incognito) or an unset ``path`` turns every :meth:`write`
    into a no-op, so callers never branch on those cases themselves.
    """

    def __init__(self, path: Optional[Path] = None, *, enabled: bool = True) -> None:
        self.path = Path(path) if path is not None else None
        self.enabled = bool(enabled and self.path is not None)
        self._lock = _lock_for(self.path) if self.path is not None else threading.Lock()
        if self.enabled:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)  # type: ignore[union-attr]
                chmod_private(self.path.parent, 0o700)  # type: ignore[union-attr]
            except OSError:
                # An unwritable location must not break the session; degrade to
                # in-memory-only (writes become no-ops) rather than raising here.
                self.enabled = False

    def write(self, text: str) -> None:
        """Append ``text`` as one (possibly multi-line) plain-text entry, flushed."""
        if not self.enabled or self.path is None:
            return
        body = strip_ansi(text).rstrip("\n")
        if not body:
            return
        body, _ = redact_pure(body)
        with self._lock:
            try:
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | O_BINARY, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8", newline="\n") as fh:
                    fh.write(body)
                    fh.write("\n")
                    fh.flush()
            except OSError:
                # Disk full / permission revoked mid-session: keep the session alive.
                pass

    def banner(self, text: str) -> None:
        """A visually separated section header (``── text ──``)."""
        self.write(f"\n── {strip_ansi(text)} ──\n")
