"""Periodic "what we're doing" summary for a live TUI session.

The TUI's transcript shows the conversation one exchange at a time; on a long
session you can lose the thread of what the *session* has actually been about.
This module keeps a short, low-noise blurb in a **pinned bar under the input
box** (``ChatTUI``'s summary timer), so it stays visible no matter how far the
transcript has scrolled.

The blurb is, in preference order:

* an **LLM-written 2-3 sentence summary** of the last ~15 exchanges
  (:func:`summarize_history` + :func:`make_summarizer`, using the active chat
  model), which is what the bar shows once one has been produced; or
* a fallback that quotes the last couple of exchanged snippets (until the first
  model reply lands, when no summariser is configured, or if the call fails).

It is deliberately *derived from what the app already saw*, not from the raw
event store, so it needs no disk I/O: the visualizer taps each event into a
:class:`SessionSummary`.

:func:`render_summary_bar` is the compact pinned form; :func:`render_summary`
is a fuller multi-line form (kept for callers that want to post a blurb into
the transcript).
"""

from __future__ import annotations

import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional

# How many recent exchanges the fallback blurb quotes (oldest first). Two is
# enough to jog the memory without turning a periodic marker into a second
# transcript.
_RECENT = 2
# How many exchanges the LLM is asked to summarise ("the last 15 exchanges").
# Bounded so a long session's prompt stays a predictable size.
_HISTORY = 15
# Max characters kept per retained history message (sent to the summariser).
_HISTORY_MSG_CHARS = 1200
# How much of each exchange the fallback blurb keeps. Generous, because the bar
# wraps within its own width rather than hard-cutting at a fixed column: the
# renderer decides how much actually fits, so we must not throw away the words
# it could have shown.
_SNIPPET = 240


def _flatten(text: Any, limit: int = _SNIPPET) -> str:
    """Collapse an exchange into a readable, markup-free snippet.

    Answers arrive as Markdown: headings, bullets, bold and code fences read as
    punctuation once flattened, and a lead like "Sure!" or "I see what you
    mean." says nothing about the turn. So strip the markup, open with the first
    line that carries real content (a heading or a full sentence), and only
    then fall back to a plain truncation.
    """
    by_line = [ln.strip() for ln in str(text or "").splitlines()]
    by_line = [_strip_md(ln) for ln in by_line if ln.strip()]
    # Drop lines that are purely markup leftovers (rules, fences, empty bullets).
    by_line = [ln for ln in by_line if ln and not set(ln) <= set("-—*_=|#> `")]
    if not by_line:
        return ""
    flat = " ".join(" ".join(by_line).split())
    flat = _first_meaningful(flat, fallback=by_line[0])
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


# Openers that carry no information about the turn; skip past them when picking
# the sentence that *does* say what happened.
_FILLER_OPENERS = (
    "sure", "certainly", "got it", "of course", "okay", "ok", "alright",
    "happy to help", "i see what you mean", "i understand", "thanks",
    "great", "absolutely", "no problem", "here's what i found",
    "here is what i found", "wow", "yes", "yep", "yup", "well",
    "let me check", "let me look", "let me see", "i'll check", "i will check",
    "working on it", "on it", "one moment", "give me a moment",
)

_MD_PREFIX = re.compile(r"^\s*(?:[#>\-*+]+\s*|\d+[.)]\s*|\[[ xX]\]\s*)+")
_MD_ASTERISK = re.compile(r"\*{1,3}")
_MD_CODE = re.compile(r"`+|~~")
_MD_FENCE = re.compile(r"^\s*(?:```|~~~)\s*\w*\s*$")
# A dunder name (`__init__`) is code, not emphasis, so protect it from the
# underscore stripping below (which would otherwise eat the surrounding runs).
# Trade-off: this also keeps underscore-delimited bold (`__bold__`) intact --
# in a coding transcript dunders are far more common than `__bold__`, and models
# overwhelmingly write bold with asterisks (`**bold**`), which is still stripped.
_MD_DUNDER = re.compile(r"__[A-Za-z0-9_]*__")
# Inline emphasis: an underscore run that is a *delimiter* (non-word/absent on
# at least one side) is Markdown; one flanked by word chars on both sides is
# part of an identifier (`snake_case`, `x__y`) and must survive.
_MD_UNDERSCORE = re.compile(r"(?<!\w)_{1,3}(?!\w)|(?<!\w)_{1,3}|_{1,3}(?!\w)")


def _strip_md(line: str) -> str:
    """Remove the most common Markdown markers from one line."""
    if _MD_FENCE.match(line):
        return ""
    line = _MD_PREFIX.sub("", line)
    saved: list[str] = []

    def _hold(match: "re.Match[str]") -> str:
        saved.append(match.group(0))
        return f"\x00{len(saved) - 1}\x00"

    line = _MD_DUNDER.sub(_hold, line)
    line = _MD_UNDERSCORE.sub("", line)
    line = _MD_ASTERISK.sub("", line)
    line = _MD_CODE.sub("", line)
    for i, kept in enumerate(saved):
        line = line.replace(f"\x00{i}\x00", kept)
    return line.strip()


def _is_filler(sentence: str) -> bool:
    """Does this sentence only say "yeah, I hear you" / "here you go" / "let me check"?

    A lead-in is recognised by its words *only*: strip punctuation, drop any
    leading interjection ("Wow," / "Sure —"), then see whether what's left is
    an opener. That catches "Wow, I see what you mean!" as well as a bare
    "Sure.". The match is *exact*: a sentence that merely opens with an opener
    but goes on to say something ("Here's what I found: the bug is in
    sync.py.") is content and must be kept.
    """
    words = re.sub(r"[^\w\s']", " ", sentence.lower()).split()
    while words and words[0] in {"wow", "oh", "ah", "yes", "yeah", "nah",
                                 "sure", "well", "so", "ok", "okay"}:
        words.pop(0)
    if not words:
        return True
    return " ".join(words) in _FILLER_OPENERS


def _first_meaningful(text: str, fallback: str = "") -> str:
    """The first sentence that says something, skipping filler openers.

    Splits on sentence ends and skips greetings / lead-ins. A very short
    "meaningful-looking" sentence (e.g. "Let me check.") is treated as filler
    too, so a lead-in followed by the real answer keeps the answer -- rather
    than the bar showing only the lead-in. Returns the whole text when nothing
    better is found, so no content is lost for a terse one-line answer.
    """
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text, maxsplit=4)]
    for part in parts:
        if len(part) < 3:
            continue
        if _is_filler(part):
            continue
        # A sentence that is only a couple of words is a lead-in ("Let me check.",
        # "Done."), not the answer -- keep looking if a fuller one follows.
        if len(part.split()) <= 3 and len(parts) > 1:
            continue
        return part
    return fallback or text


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
    history: tuple = ()                    # [(role, text)], for the LLM summariser
    llm_summary: str = ""                  # last LLM-written summary (may be "")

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
    # A rolling window of the last _HISTORY exchanges (oldest first), kept in
    # fuller form than ``recent`` so the LLM summariser has something to read.
    history: list = field(default_factory=list)        # [(role, text)], newest last
    llm_summary: str = ""                              # LLM-written blurb, if any
    _llm_summary_at: int = 0                           # history count when written
    _lock: Any = field(default_factory=threading.RLock, repr=False, compare=False)

    def observe(self, role: str, text: str = "") -> None:
        """Record one exchange (``role`` is ``"you"``/``"assistant"``)."""
        snippet = _flatten(text)
        flat_raw = " ".join(str(text or "").split())
        with self._lock:
            if role == "you":
                self.requests += 1
            if snippet:
                self.recent.append((role, snippet))
                del self.recent[:-_RECENT]
            if flat_raw:
                if len(flat_raw) > _HISTORY_MSG_CHARS:
                    flat_raw = flat_raw[: _HISTORY_MSG_CHARS - 1] + "…"
                self.history.append((role, flat_raw))
                del self.history[:-_HISTORY]

    def observe_action(self, tool_name: str, path: Optional[str] = None) -> None:
        """Count a tool call, and remember a touched file path if it has one."""
        with self._lock:
            if tool_name:
                self.actions[tool_name] += 1
            if path:
                self.files.add(str(path))

    def set_llm_summary(self, text: str, covered: Optional[int] = None) -> None:
        """Remember the LLM-written summary and how much history it covered.

        ``covered`` is the history length the summary was *written from*. The
        summariser runs on a worker thread while the conversation keeps moving,
        so stamping ``len(self.history)`` here would mark the exchanges that
        arrived during the model call as covered by a summary that never saw
        them (and ``needs_llm_summary`` would then never ask again). Callers
        that summarised a snapshot must pass its history length; omitting it
        keeps the "everything so far" behaviour for direct callers/tests.
        """
        with self._lock:
            self.llm_summary = (text or "").strip()
            self._llm_summary_at = len(self.history) if covered is None else covered

    def needs_llm_summary(self) -> bool:
        """Is there enough new history for a fresh LLM summary to be worth it?

        Covers both "never written yet" and "the conversation moved on since".
        Requires at least two messages (a one-sided exchange isn't summarisable).
        """
        with self._lock:
            return len(self.history) >= 2 and len(self.history) > self._llm_summary_at

    def snapshot(self) -> SummarySnapshot:
        """An immutable, consistent copy for rendering off this thread's lock."""
        with self._lock:
            return SummarySnapshot(
                requests=self.requests,
                actions=dict(self.actions),
                files=frozenset(self.files),
                recent=tuple(self.recent),
                history=tuple(self.history),
                llm_summary=self.llm_summary,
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


# The prompt the summariser LLM is given. The user message is the transcript,
# so the instructions must make clear *what* to summarise and how long it may be.
_SUMMARY_SYSTEM_PROMPT = (
    "You are summarising the middle of an ongoing pair-programming session "
    "between a user and an AI agent. Read the transcript of recent exchanges "
    "below and write a 2-3 sentence summary of what this session is currently "
    "about: the user's goal, what has been done/decided so far, and the state "
    "it is in now. Write it for the user (second person), in plain prose, no "
    "headings, no bullet points, no preamble like 'In this session'. Do not "
    "invent things not in the transcript. Output only the summary text."
)


def build_history_transcript(history: Any) -> str:
    """Render ``[(role, text), ...]`` as a plain transcript for the summariser."""
    lines = []
    for role, text in history:
        label = "User" if role == "you" else "Agent"
        lines.append(f"{label}: {' '.join(str(text).split())}")
    return "\n".join(lines)


def summarize_history(summary: "SessionSummary | SummarySnapshot",
                      llm_complete) -> str:
    """Ask an LLM to summarise the session's recent exchanges into 2-3 sentences.

    ``llm_complete(system_prompt, transcript) -> str`` is injected so this stays
    testable without a provider (and so the caller decides which model/key to
    use -- normally the active chat model). Returns the summary, or ``""`` on
    any failure -- a summary is a nicety, never worth breaking the UI over.
    """
    summary = _as_summary(summary)
    transcript = build_history_transcript(summary.history)
    if not transcript.strip():
        return ""
    try:
        raw = llm_complete(_SUMMARY_SYSTEM_PROMPT, transcript)
    except Exception:  # noqa: BLE001 - best-effort: caller keeps the fallback bar
        return ""
    return _clean_summary(raw)


def _clean_summary(raw: Any) -> str:
    """Trim a model's summary response to a compact, single-paragraph blurb."""
    text = " ".join(str(raw or "").split())
    # Models sometimes wrap the answer in quotes or prefix it with "Summary:".
    text = text.strip().strip('"').strip("'")
    for prefix in ("Summary:", "summary:", "Session summary:", "In summary,"):
        if text.startswith(prefix):
            text = text[len(prefix):].lstrip(" :-")
    return text


def make_llm_complete(resolved: Any) -> Callable[[str, str], str]:
    """Build an ``llm_complete(system_prompt, transcript) -> str`` from a model.

    Mirrors the chat path (``napmem.cli.profiles.build_llm``) so provider
    routing, base URLs, per-model params and API keys all apply. ``openhands``
    is imported lazily: this is only used by the TUI, which already requires
    the extra, but the module stays importable without it for tests.
    """

    def _complete(system_prompt: str, transcript: str) -> str:
        from openhands.sdk.llm import Message, TextContent

        llm = _build_summary_llm(resolved)
        messages = [
            Message(role="system", content=[TextContent(text=system_prompt)]),
            Message(role="user", content=[TextContent(text=transcript)]),
        ]
        response = llm.completion(messages)
        parts = [c.text for c in response.message.content if getattr(c, "text", None)]
        return "\n".join(parts)

    return _complete


def _build_summary_llm(resolved: Any) -> Any:
    """Construct the LLM used for summarising (via the profiles path if there).

    The summary LLM is a *separate* client from the conversation's, so its
    usage is not attached to ``conversation.state.stats`` and does not appear in
    the session's cost total (``/cost``, the info bar) -- it is a few short
    calls per session, but with a paid provider that spend is real and
    currently unaccounted. ``usage_id="summary"`` is set for identification.
    """
    try:
        from napmem.cli import profiles as _profiles

        llm = _profiles.build_llm(resolved)
        llm.usage_id = "summary"
        return llm
    except Exception:  # noqa: BLE001 - fall through to a bare LLM
        from pydantic import SecretStr

        from openhands.sdk.llm import LLM

        import os

        provider = getattr(resolved, "provider", "") or "unknown"
        api_key = getattr(resolved, "api_key", None) or os.environ.get(
            f"{provider.upper()}_API_KEY", ""
        )
        kwargs: dict = dict(
            usage_id="summary",
            model=getattr(resolved, "model", ""),
            api_key=SecretStr(api_key),
        )
        if getattr(resolved, "ollama_base_url", None):
            kwargs["ollama_base_url"] = resolved.ollama_base_url
        return LLM(**kwargs)


def make_summarizer(get_resolved: Callable[[], Any]) -> Callable[[Any], str]:
    """A ``summarize(summary_snapshot) -> str`` callable for the TUI app.

    ``get_resolved()`` returns the *current* :class:`ResolvedModel` (the TUI can
    switch profiles mid-session, so the model is looked up per call). Runs the
    LLM completion and returns the cleaned summary -- ``""`` on any failure.
    """
    complete_cache: dict = {"resolved": None, "fn": None}

    def _complete_for(resolved: Any) -> Callable[[str, str], str]:
        # Reuse the bound llm_complete across calls for the same model (avoids
        # rebuilding the SDK client every timer tick).
        if complete_cache["resolved"] is resolved and complete_cache["fn"] is not None:
            return complete_cache["fn"]
        fn = make_llm_complete(resolved)
        complete_cache.update(resolved=resolved, fn=fn)
        return fn

    def _summarize(snapshot_or_summary: Any) -> str:
        try:
            resolved = get_resolved()
        except Exception:  # noqa: BLE001 - no model: fall back to the snippet bar
            return ""
        if resolved is None:
            return ""
        return summarize_history(snapshot_or_summary, _complete_for(resolved))

    return _summarize


def render_summary_bar(summary: "SessionSummary | SummarySnapshot", *, now: Optional[datetime] = None,
                       color: bool = True, width: int = 100, max_lines: int = 7):
    """A compact pinned blurb for the bar under the input box.

    With an LLM-written summary available it shows that (2-3 sentences, wrapped);
    otherwise it falls back to quoting the last couple of exchanged snippets::

         ⏱ 14:52 · 3 tool calls, 2 files
         you   │ fix the flaky retry in sync.py
         agent │ added a backoff; tests pass now

    Everything wraps to ``width`` and is height-capped at ``max_lines`` (the
    header line excluded), so the transcript never gets squeezed by a wordy
    answer. Returns ``None`` when there is nothing to say.
    """
    summary = _as_summary(summary)
    if summary.is_empty:
        return None
    from rich.text import Text

    stamp = (now or datetime.now()).strftime("%H:%M")
    phrase = summary.work_phrase()
    head = f"⏱ {stamp}" + (f" · {phrase}" if phrase else "")

    t = Text()
    t.append(f" {head} ", style="dim #727987" if color else "")

    # Preferred: the LLM-written summary ("what this session is about").
    if getattr(summary, "llm_summary", ""):
        indent = " " * 1
        avail = max(24, width - len(indent) - 1)
        body = _wrap(summary.llm_summary, avail, indent)
        t.append("\n")
        if color:
            t.append(" ", style="")
            t.append(body, style="#c9d1d9")
        else:
            t.append(" ")
            t.append(body)
        return t

    # Fallback: quote the last couple of exchanged snippets.
    exchanges = [(role, snippet) for role, snippet in summary.recent if snippet]
    if not exchanges:
        return t

    # Body column: everything after the coloured role label, so wrapped lines
    # hang under the text rather than under the label.
    label_width = 6
    indent = " " * (1 + label_width + 2)
    avail = max(24, width - len(indent))
    per_exchange = max(1, (max_lines - 1) // max(1, len(exchanges)))
    budget = per_exchange * avail
    for role, snippet in exchanges:
        t.append("\n")
        label = "you" if role == "you" else "agent"
        text = snippet if len(snippet) <= budget else snippet[: budget - 1].rstrip() + "…"
        body = _wrap(text, avail, indent)
        if color:
            t.append(f" {label:<{label_width}} ", style=f"bold {'#ffe165' if role == 'you' else '#5cc8ff'}")
            t.append("│ ", style="#727987")
            t.append(body, style="#c9d1d9")
        else:
            t.append(f" {label:<{label_width}} │ ")
            t.append(body)
    return t


def _wrap(text: str, avail: int, indent: str) -> str:
    """Word-wrap ``text`` at ``avail`` columns, ``indent``-ing every later line.

    A single word longer than ``avail`` is hard-split so nothing is dropped.
    """
    if avail <= 0 or len(text) <= avail:
        return text
    lines: list[str] = []
    current = ""
    for word in text.split():
        while len(word) > avail:
            if current:
                lines.append(current)
                current = ""
            lines.append(word[:avail])
            word = word[avail:]
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= avail:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return ("\n" + indent).join(lines)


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
