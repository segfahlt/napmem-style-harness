"""The `napmem chat` command table and the prompt reader (with a completion menu).

One table, :data:`CHAT_COMMANDS`, drives the ``/help`` text, the completion menu and (by
name) the handlers in ``napmem.cli.main`` / ``napmem.cli.chat_signals_cmd``, so the three cannot drift apart.

The reader is a real line editor (arrow keys, in-session history, and a menu of ``/`` commands
as you type) **only in an interactive terminal** and only if ``prompt_toolkit`` is importable. In
every other case (piped input, tests, a terminal prompt_toolkit cannot drive, e.g. some Windows
terminal emulators) it silently falls back to plain ``input()``. History is in memory only: nothing
you type is written to disk by the editor, so an incognito session leaves no trace.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Optional, Union


@dataclass(frozen=True)
class ChatCommand:
    name: str          # includes the leading slash
    arg: str           # usage hint for the argument, "" if none
    help: str


CHAT_COMMANDS: tuple[ChatCommand, ...] = (
    ChatCommand("/rate", "<1-5>", "rate the last answer (>= 4 good, <= 2 bad); a note may follow"),
    ChatCommand("/good", "", "shortcut for /rate 5"),
    ChatCommand("/bad", "", "shortcut for /rate 1"),
    ChatCommand("/correct", "[text]", "give the right answer to replace the last one (multi-line if no text)"),
    ChatCommand("/accept", "", "you are happy with the last proposed file change"),
    ChatCommand("/reject", "", "the last proposed file change was wrong"),
    ChatCommand("/edit", "[text]", "you changed the last proposed change to this (multi-line if no text)"),
    ChatCommand("/signals", "", "what feedback you have given in this session so far"),
    ChatCommand("/model", "[provider]", "switch provider/model: pick from the provider's own model list"),
    ChatCommand("/profile", "<name|new>", "switch to a saved profile mid-session; 'new' adds one (TUI)"),
    ChatCommand("/profiles", "", "list saved profiles"),
    ChatCommand("/mcp", "", "list registered MCP servers (and whether each is enabled)"),
    ChatCommand("/workspaces", "", "list every workspace chat sessions have run in"),
    ChatCommand("/activity", "", "show the file the agent's tool calls / output / reasoning are logged to"),
    ChatCommand("/system-prompt", "", "show the effective system prompt (instructions, guardrails, tools)"),
    ChatCommand("/mode", "[name]", "switch stance (plan/code/learn/chat); changes the agent's instructions"),
    ChatCommand("/train", "on|off", "when on, grade each answer after it (captures feedback you'd otherwise forget)"),
    ChatCommand("/label-web", "", "open the local labelling web page in your browser"),
    ChatCommand("/archive", "", "park this session so auto-resume stops offering it (undo: napmem sessions archive <id> --unarchive)"),
    ChatCommand("/rename", "<title>", "set your terminal tab/window title"),
    ChatCommand("/cancel", "", "stop the turn the model is running now (also Ctrl-C)"),
    ChatCommand("/settings", "[key] [value]", "view/change saved defaults (tui on|off, resume ask|auto|never, workspace <path>)"),
    ChatCommand("/help", "", "show this text"),
)

SIGNAL_COMMANDS = {"/rate", "/good", "/bad", "/correct", "/accept", "/reject", "/edit", "/signals"}


def help_text() -> str:
    width = max(len(f"{c.name} {c.arg}".rstrip()) for c in CHAT_COMMANDS) + 2
    lines = [f"{f'{c.name} {c.arg}'.rstrip():<{width}}{c.help}" for c in CHAT_COMMANDS]
    lines.append(f"{'!<command>':<{width}}run <command> in the session workspace on the host (e.g. !ls)")
    lines.append(f"{'exit | quit':<{width}}end the session (Ctrl-D/Ctrl-C also work)")
    return "\n".join(lines)


@dataclass(frozen=True)
class Completion3:
    text: str            # what to insert
    meta: str            # description shown beside it
    start_position: int  # negative: how many typed characters it replaces


def completions(text: str, profile_names: Callable[[], list[str]] = lambda: [],
                providers: Callable[[], list[tuple[str, str]]] = lambda: []) -> list[Completion3]:
    """Completions for the text before the cursor. Pure (no prompt_toolkit), so it is unit-testable."""
    if not text.startswith("/"):
        return []
    if " " not in text:
        return [Completion3(c.name, f"{c.arg}  {c.help}".strip(), -len(text)) for c in CHAT_COMMANDS if c.name.startswith(text)]
    command, _, rest = text.partition(" ")
    if " " in rest:
        return []
    if command == "/model":
        return [Completion3(n, note, -len(rest)) for n, note in providers() if n.startswith(rest)]
    if command == "/profile":
        return [Completion3(n, "saved profile", -len(rest)) for n in profile_names() if n.startswith(rest)]
    if command == "/rate":
        labels = {"1": "bad", "2": "poor", "3": "okay", "4": "good", "5": "great"}
        return [Completion3(k, v, -len(rest)) for k, v in labels.items() if k.startswith(rest)]
    return []


Reader = Callable[..., str]
Prompt = Union[str, Callable[[], str]]

TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"

# The "date >" prompt is highlighted (gold block, dark text) so it stands out
# from the agent's output -- the same accent as the TUI info bar / user color.
_PROMPT_ANSI = "\x1b[48;2;255;225;101m\x1b[38;2;40;34;63m\x1b[1m"
_PROMPT_ANSI_RESET = "\x1b[0m"


def _supports_color(stream=None) -> bool:
    """True when the stream is a TTY and NO_COLOR / TERM=dumb aren't set."""
    import os

    stream = stream or sys.stdout
    try:
        if not stream.isatty():
            return False
    except Exception:
        return False
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    return True


def stamped_prompt(now: Callable[[], datetime] = datetime.now, suffix: str = "> ",
                   color: Optional[bool] = None) -> Callable[[], str]:
    """A prompt that begins with the local date and time: ``2026-11-18 14:52:03 > ``.

    It is a callable so a real terminal can redraw it every second (the line left in the scrollback then
    shows when you pressed Enter); plain ``input()`` shows the time the prompt appeared.

    ``color`` highlights the whole stamp (date + ``>``) so it stands out from the
    conversation; ``None`` auto-detects (only when stdout is a colour TTY and
    ``NO_COLOR``/``TERM=dumb`` are unset). The suffix is *not* coloured so your
    typed text starts on a normal background.
    """
    use_color = _supports_color() if color is None else color

    def _prompt() -> str:
        stamp = f"{now():{TIMESTAMP_FORMAT}} {suffix}"
        if not use_color:
            return stamp
        # Colour the timestamp block, leave the trailing "> " unhighlighted so
        # the cursor and typed text sit on the normal background.
        hlen = len(suffix)
        body = stamp[: -hlen] if hlen and stamp.endswith(suffix) else stamp
        tail = stamp[len(body):]
        return f"{_PROMPT_ANSI}{body}{_PROMPT_ANSI_RESET}{tail}"

    # Signal to make_reader that this callable emits ANSI (so prompt_toolkit must
    # wrap it as formatted text); uncoloured prompts pass through untouched.
    _prompt._ansi = use_color  # type: ignore[attr-defined]
    return _prompt


def _text(prompt: Prompt) -> str:
    return prompt() if callable(prompt) else prompt


def make_reader(profile_names: Callable[[], list[str]] = lambda: [],
                providers: Callable[[], list[tuple[str, str]]] = lambda: []) -> Reader:
    """Return ``read(prompt, complete=True) -> str`` (raises EOFError / KeyboardInterrupt like ``input``)."""

    def plain(prompt: Prompt = "", complete: bool = True) -> str:
        return input(_text(prompt))

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return plain
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import Completer, Completion
        from prompt_toolkit.history import InMemoryHistory
    except ImportError:
        return plain

    class _SlashCompleter(Completer):
        def get_completions(self, document, complete_event):
            for c in completions(document.text_before_cursor, profile_names, providers):
                yield Completion(c.text, start_position=c.start_position, display_meta=c.meta)

    state: dict[str, Optional[object]] = {"session": None, "broken": False}

    def read(prompt: Prompt = "", complete: bool = True) -> str:
        if not complete or state["broken"]:
            return input(_text(prompt))
        try:
            from prompt_toolkit.formatted_text import ANSI

            if state["session"] is None:
                state["session"] = PromptSession(completer=_SlashCompleter(), complete_while_typing=True, history=InMemoryHistory())
            live = callable(prompt)                  # a callable prompt (the clock) is redrawn every second
            # prompt_toolkit does not interpret raw ANSI in a plain string; wrap
            # only prompts that actually emit colour (stamped_prompt marks these
            # with _ansi) so a plain callable passes through unchanged.
            if live and getattr(prompt, "_ansi", False):
                pt_prompt = (lambda: ANSI(prompt()))  # type: ignore[operator]
            elif isinstance(prompt, str) and "\x1b[" in prompt:
                pt_prompt = ANSI(prompt)
            else:
                pt_prompt = prompt
            return state["session"].prompt(pt_prompt, refresh_interval=1.0 if live else None)  # type: ignore[union-attr]
        except (EOFError, KeyboardInterrupt):
            raise
        except Exception:
            # e.g. a Windows terminal emulator prompt_toolkit cannot drive: degrade to plain input for good
            state["broken"] = True
            return input(_text(prompt))

    return read
