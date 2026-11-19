"""Colored renderables for the ``napmem chat --tui`` transcript.

The complaint this addresses: a chat window where *your* text and the agent's
text look the same, and Markdown markup (``#``, ``-``, ``*``, backticks) reads as
literal punctuation rather than structure. Here each role gets an unmistakable
color, and Markdown is rendered with a theme whose headings/bullets/code are each
tinted so the structure is visible at a glance.

Only depends on ``rich`` (already a Textual dependency), so it stays importable
without the ``napmem[tui]`` extra for the plain-text path in tests.
"""

from __future__ import annotations

import io

from rich.console import Console
from rich.markdown import Markdown
from rich.style import Style
from rich.text import Text
from rich.theme import Theme

# One color per role, deliberately far apart on the wheel so the transcript is
# scannable: your turns gold, the agent's answers blue, errors red, and the
# one-line "the agent is working" markers a dim grey that recedes.
COLORS = {
    "user": "#ffe165",       # gold
    "assistant": "#5cc8ff",  # sky blue (answers)
    "reasoning": "#727987",  # grey
    "tool": "#888888",       # dim grey (activity markers)
    "error": "#ff6b6b",      # red
    "system": "#5f87af",     # muted blue
    "infobar": "#8a94a6",    # info bar body
    "infobar_key": "#b7c0d0",  # info bar labels (Provider, Model, ...)
    "prompt_prefix": "#28223f on #ffe165",  # the "date >" prompt: gold block, dark text
}

# Markdown element -> style. Rich's Markdown renderer looks these up by name, so
# headings, list bullets, code, quotes and links each get their own tint. This is
# what makes "#" / "-" / "`" *read* as structure instead of noise.
MARKDOWN_THEME = Theme(
    {
        "markdown.h1": "bold underline #ffd75f",
        "markdown.h2": "bold #ffd75f",
        "markdown.h3": "bold #ffb84d",
        "markdown.h4": "bold #ff9e3d",
        "markdown.h5": "italic #ff9e3d",
        "markdown.h6": "italic #c98a3d",
        "markdown.item.bullet": "bold #5cc8ff",
        "markdown.item.number": "bold #5cc8ff",
        "markdown.code": "bold #7ee787 on #1c2333",
        "markdown.code_block": "#c9d1d9 on #161b22",
        "markdown.block_quote": "italic #9db4c0",
        "markdown.link": "underline #79c0ff",
        "markdown.link_url": "dim #79c0ff",
        "markdown.hr": "dim",
        "markdown.emph": "italic",
        "markdown.strong": "bold",
    }
)


def user_line(text: str, label: str = "you", color: bool = True) -> Text:
    """A user turn as one colored line (the user knows what they typed)."""
    line = Text()
    if color:
        line.append(f"{label} ▸ ", style=f"bold {COLORS['user']}")
        line.append(text, style=COLORS["user"])
    else:
        line.append(f"{label} ▸ {text}")
    return line


def md_to_text(markdown_text: str, width: int = 100, color: bool = True) -> Text:
    """Render Markdown to a styled ``Text`` with :data:`MARKDOWN_THEME` baked in.

    Textual's own ``Markdown`` widget renders with the app console, which does
    not carry our theme, so headings/bullets/code would all look plain. Rendering
    here through a private console (then round-tripping the truecolor ANSI into a
    ``Text``) bakes the per-element colors in, so the caller can mount it in a
    plain ``Static`` and get the highlighting regardless of app theme. Body text
    takes the assistant color; markup, headings and code take their own.

    ``color=False`` renders the plain text with no styling (``/settings color off``).
    """
    buf = io.StringIO()
    console = Console(
        file=buf, theme=MARKDOWN_THEME, width=width,
        force_terminal=color, color_system="truecolor" if color else None, legacy_windows=False,
    )
    style = Style(color=COLORS["assistant"]) if color else Style()
    console.print(Markdown(markdown_text, style=style), end="")
    rendered = buf.getvalue()
    return Text.from_ansi(rendered) if color else Text(rendered)


def assistant_answer(markdown_text: str, width: int = 100, color: bool = True) -> Text:
    """The agent's answer: real Markdown, colorized via :data:`MARKDOWN_THEME`."""
    return md_to_text(markdown_text, width=width, color=color)


def activity_marker(text: str, color: bool = True) -> Text:
    """A single dim line indicating work is being punted to the activity log."""
    return Text(text, style=f"italic {COLORS['tool']}" if color else "")


def error_line(text: str, color: bool = True) -> Text:
    return Text(text, style=COLORS["error"] if color else "")


def info_bar(fields, color: bool = True) -> Text:
    """The persistent prompt info bar: ``Provider · model · profile · ctx · cost``.

    ``fields`` is a :class:`napmem.cli.tui.infobar.InfoFields`. Labels are a
    slightly brighter grey than the values so the line scans quickly; unknown
    fields are simply absent (never a dangling label).
    """
    text = Text()
    if not color:
        parts = [fields.provider, fields.model]
        if fields.profile:
            parts[1] = f"{fields.model} [{fields.profile}]"
        for extra in (fields.context, fields.cost):
            if extra:
                parts.append(extra)
        text.append("  ·  ".join(p for p in parts if p))
        return text

    def _sep() -> None:
        text.append("  ·  ", style=f"dim {COLORS['infobar_key']}")

    wrote = False
    if fields.provider:
        text.append("provider ", style=COLORS["infobar_key"])
        text.append(fields.provider, style=COLORS["system"])
        wrote = True
    if fields.model:
        if wrote:
            _sep()
        text.append("model ", style=COLORS["infobar_key"])
        text.append(fields.model, style=f"bold {COLORS['assistant']}")
        wrote = True
    if fields.profile:
        if wrote:
            _sep()
        text.append("profile ", style=COLORS["infobar_key"])
        text.append(fields.profile, style=COLORS["user"])
        wrote = True
    if fields.context:
        if wrote:
            _sep()
        text.append("ctx ", style=COLORS["infobar_key"])
        text.append(fields.context, style=COLORS["infobar"])
        wrote = True
    if fields.cost:
        if wrote:
            _sep()
        text.append(fields.cost, style=COLORS["infobar"])
        wrote = True
    if not wrote:
        text.append("", style=COLORS["infobar"])
    return text


def prompt_prefix(text: str) -> Text:
    """The ``2026-11-18 14:52:03 >`` prompt, highlighted so it stands out."""
    return Text(text, style=COLORS["prompt_prefix"])
