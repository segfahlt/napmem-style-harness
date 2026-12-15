"""Periodic "what we're doing" blurb for a live TUI session.

The TUI's transcript shows the conversation one exchange at a time; on a long
session you can lose the thread of what the *session* has actually been about.
This module builds a short, low-noise blurb -- the time, a count of work done
(tool calls, files touched), and the last exchange -- that the app keeps in a
**pinned one-line bar under the input box** (``ChatTUI``'s summary timer), so
it stays visible no matter how far the transcript has scrolled.

It is deliberately *derived from what the app already saw*, not from the raw
event store, so it needs no disk I/O and works even when activity logging is
off: the visualizer taps each event into a :class:`SessionSummary`.

:func:`render_summary_bar` is the pinned one-line form; :func:`render_summary`
is a multi-line form (kept for callers that want to post a fuller blurb into
the transcript).
"""

from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

# How many recent exchanges the blurb quotes (oldest first). Two is enough to
# jog the memory without turning a periodic marker into a second transcript.
_RECENT = 2
# Snippet length for a quoted exchange line.
_SNIPPET = 68


def _flatten(text: Any) -> str:
    """Collapse whitespace and truncate to a one-line snippet."""
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= _SNIPPET else flat[: _SNIPPET - 1] + "…"


@dataclass(frozen=True)
class SummarySnapshot:
    """A consistent, immutable copy of a :class:`SessionSummary`.

    Observing happens on the turn worker thread while the renderer runs on the
    TUI's UI thread (the timer); reading the live object across threads could
    iterate a list the worker is mutating. A snapshot is taken under the lock
    and is safe to read anywhere.
    """

    requests: int
    actions: dict
    files: frozenset
    recent: tuple

    @property
    def is_empty(self) -> bool:
        return not (self.requests or self.actions or self.recent)

    def work_phrase(self) -> str:
        bits = []
        total_actions = sum(self.actions.values())
        if total_actions:
            bits.append(f"{total_actions} tool call{'s' if total_actions != 1 else ''}")
        if self.files:
            n = len(self.files)
            bits.append(f"{n} file{'s' if n != 1 else ''}")
        return ", ".join(bits)


@dataclass
class SessionSummary:
    """A running tally of what a session has done, fed by the visualizer.

    ``observe`` is tolerant: it only counts the shapes it recognises and never
    raises (a summary is a nicety, never worth breaking a render over).

    Thread-safe: ``observe``/``observe_action`` are called from the turn worker
    thread, while the TUI timer renders from the UI thread. Mutations and reads
    go through ``self._lock``; renderers should take :meth:`snapshot`.
    """

    requests: int = 0                      # user turns seen
    actions: Counter = field(default_factory=Counter)  # tool name -> count
    files: set = field(default_factory=set)            # paths edited/written
    recent: list = field(default_factory=list)         # [(role, snippet)], newest last
    _lock: Any = field(default_factory=threading.RLock, repr=False, compare=False)

    def observe(self, role: str, text: str = "") -> None:
        """Record one exchange (``role`` is ``"you"``/``"assistant"``)."""
        snippet = _flatten(text)
        with self._lock:
            if role == "you":
                self.requests += 1
            if snippet:
                self.recent.append((role, snippet))
                del self.recent[:-_RECENT]

    def observe_action(self, tool_name: str, path: Optional[str] = None) -> None:
        """Count a tool call, and remember a touched file path if it has one."""
        with self._lock:
            if tool_name:
                self.actions[tool_name] += 1
            if path:
                self.files.add(str(path))

    def snapshot(self) -> SummarySnapshot:
        """An immutable, consistent copy for rendering off this thread's lock."""
        with self._lock:
            return SummarySnapshot(
                requests=self.requests,
                actions=dict(self.actions),
                files=frozenset(self.files),
                recent=tuple(self.recent),
            )

    @property
    def is_empty(self) -> bool:
        with self._lock:
            return not (self.requests or self.actions or self.recent)

    def work_phrase(self) -> str:
        """A short human phrase for the work done, e.g. ``3 tool calls, 2 files``."""
        return self.snapshot().work_phrase()


def _as_summary(summary: Any) -> Any:
    """Accept a ``SessionSummary`` or a ``SummarySnapshot``; snapshot the former."""
    return summary.snapshot() if isinstance(summary, SessionSummary) else summary


def render_summary_bar(summary: "SessionSummary | SummarySnapshot", *, now: Optional[datetime] = None,
                       color: bool = True):
    """A single-line blurb for the pinned bar under the input box.

    Unlike :func:`render_summary` (which is posted into the scrolling
    transcript), this must stay to one line so the bar's height is fixed and
    the layout below the input never jumps. Returns ``None`` when empty.
    """
    summary = _as_summary(summary)
    if summary.is_empty:
        return None
    from rich.text import Text

    stamp = (now or datetime.now()).strftime("%H:%M")
    phrase = summary.work_phrase()
    head = f"⏱ {stamp}" + (f" · {phrase}" if phrase else "")
    last = ""
    for role, snippet in reversed(summary.recent):
        if snippet:
            last = f"{'you' if role == 'you' else 'agent'} ▸ {snippet}"
            break

    t = Text()
    if color:
        t.append(f" {head} ", style="dim #727987")
        if last:
            t.append("│ ", style="#727987")
            t.append(last, style="#c9d1d9")
    else:
        t.append(f" {head} ")
        if last:
            t.append("│ ")
            t.append(last)
    return t


def render_summary(summary: "SessionSummary | SummarySnapshot", *, now: Optional[datetime] = None,
                   color: bool = True, width: int = 80):
    """The blurb as a styled ``rich.text.Text`` (or ``None`` when empty).

    Layout::

         ── 14:52 · 3 tool calls, 2 files ─────────────────────────
         you   ▸ fix the flaky retry in sync.py
         agent ▸ added a backoff, tests pass
    """
    summary = _as_summary(summary)
    if summary.is_empty:
        return None
    from rich.text import Text

    stamp = (now or datetime.now()).strftime("%H:%M")
    head_body = f" {stamp} · {summary.work_phrase() or 'session check-in'} "
    head_line = head_body.ljust(max(len(head_body) + 1, width - 1), "─")

    t = Text()
    if not color:
        t.append(f"── {stamp} · {summary.work_phrase() or 'session check-in'} ──\n")
        for role, snippet in summary.recent:
            label = "you" if role == "you" else "agent"
            t.append(f" {label} ▸ {snippet}\n")
        return t

    t.append(head_line, style="dim #727987")
    t.append("\n")
    for role, snippet in summary.recent:
        if role == "you":
            t.append(" you ", style="bold #ffe165")
        else:
            t.append(" agent ", style="bold #5cc8ff")
        t.append("▸ ", style="#727987")
        t.append(snippet, style="#c9d1d9")
        t.append("\n")
    return t
