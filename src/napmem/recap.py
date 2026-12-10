"""A short recap of a session's last exchanges, shown when you resume it.

Resuming drops you back into a conversation you may not remember the shape of.
This reconstructs the last few user/assistant snippets from the session's own
captured events -- so you get visual context ("here's where we were") without
replaying the whole history.

Message text is stored as an artifact (not inline), so this reads the artifact
store the same way extraction does. Everything is best-effort: a missing
artifact or an unreadable event is skipped, never fatal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from napmem.artifacts.render import normalize_content_type, render_artifact_text
from napmem.artifacts.store import ArtifactStore
from napmem.config import artifacts_root, napmem_home
from napmem.events.envelope import EventType
from napmem.query import iter_segment_files, read_events_from_file
from napmem.responses import finish_message, is_assistant_response, is_finish_response

_SNIPPET_CHARS = 160


def _message_text(event, store: ArtifactStore) -> str:
    """The text of a message event: inline payload if present, else its artifact."""
    payload = getattr(event, "payload", None) or {}
    inline = payload.get("text") if isinstance(payload, dict) else None
    if isinstance(inline, str) and inline.strip():
        return inline.strip()
    ref = getattr(event, "artifact_ref", None)
    if ref is None:
        return ""
    try:
        body = store.get(ref.sha256)
        text = render_artifact_text(normalize_content_type(ref.content_type), body)
        if is_finish_response(event):
            return (finish_message(text) or "").strip()
        return (text or "").strip()
    except Exception:  # noqa: BLE001 - a missing artifact just means no snippet
        return ""


def _snippet(text: str, limit: int = _SNIPPET_CHARS) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def last_exchanges(session_id: str, home: Optional[Path] = None,
                   limit: int = 4) -> list[tuple[str, str]]:
    """``[(role, snippet), ...]`` for the last ``limit`` messages of a session.

    ``role`` is ``"you"`` or ``"assistant"``. Oldest first, so it reads in order.
    """
    home = home or napmem_home()
    store = ArtifactStore(artifacts_root(home))
    candidates: list[tuple[str, object]] = []
    for path in iter_segment_files(home):
        try:
            for e in read_events_from_file(path):
                if getattr(e, "session_id", None) != session_id:
                    continue
                if e.event_type == EventType.MESSAGE_USER:
                    candidates.append(("you", e))
                elif is_assistant_response(e):
                    candidates.append(("assistant", e))
        except Exception:  # noqa: BLE001 - best-effort: skip unreadable segment
            continue
    msgs: list[tuple[str, str]] = []
    for role, e in reversed(candidates):
        text = _message_text(e, store)
        if text:
            msgs.append((role, _snippet(text)))
            if len(msgs) >= limit:
                break
    msgs.reverse()
    return msgs


def render_recap(session_id: str, home: Optional[Path] = None,
                 limit: int = 4, model: str = "") -> Optional[str]:
    """A small multi-line recap banner, or ``None`` if there's nothing to show."""
    exchanges = last_exchanges(session_id, home=home, limit=limit)
    if not exchanges:
        return None
    head = f"── resuming session {session_id[:8]}"
    if model:
        head += f"  ·  {model}"
    head += " ──"
    lines = [head]
    for role, snippet in exchanges:
        label = "you     " if role == "you" else "agent   "
        lines.append(f"  {label}│ {snippet}")
    lines.append("  (full history is intact — this is just the last few turns)")
    return "\n".join(lines)


def render_recap_text(session_id: str, home: Optional[Path] = None,
                      limit: int = 4, model: str = "", width: int = 80):
    """The recap as a styled ``rich.text.Text`` for the TUI (colored, wrapped).

    Role labels are colored (you = gold, agent = blue, matching the transcript)
    and each snippet is wrapped to ``width`` with a hanging indent so a long
    line stays readable instead of running off. Returns ``None`` when empty.
    """
    from rich.text import Text

    exchanges = last_exchanges(session_id, home=home, limit=limit)
    if not exchanges:
        return None

    t = Text()
    head = f" resuming session {session_id[:8]}"
    if model:
        head += f"  ·  {model} "
    head_line = head.ljust(max(len(head), width - 1), "─")
    t.append(head_line[: max(len(head), width - 1)], style="bold #5f87af")
    t.append("\n")
    for role, snippet in exchanges:
        label = "you  " if role == "you" else "agent"
        color = "#ffe165" if role == "you" else "#5cc8ff"
        t.append(f" {label} ", style=f"bold {color}")
        t.append("│ ", style="#727987")
        # wrap the snippet with a hanging indent aligned under the text column
        indent = " " * 8
        remaining = snippet
        avail = max(20, width - 8)
        first = True
        while remaining:
            chunk, remaining = remaining[:avail], remaining[avail:]
            if not first:
                t.append(indent)
            t.append(chunk, style="#c9d1d9")
            t.append("\n")
            first = False
    t.append(" (history is intact; this is the last few turns)\n", style="#727987")
    return t
