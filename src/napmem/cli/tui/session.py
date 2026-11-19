"""``napmem chat --tui`` session runner.

Builds the conversation with a :class:`~napmem.cli.tui.visualizer.NapmemVisualizer`
(so events render as collapsibles / Markdown in the transcript) *and* keeps the
normal napmem capture callback attached, then runs the
:class:`~napmem.cli.tui.app.ChatTUI` app and processes input lines.

The agent's "working" traffic (tool calls, observations, reasoning) is written to
an :class:`~napmem.activity.ActivityLog` file rather than the transcript; the
app tails it into a panel toggled with ``Ctrl-A``, and ``/activity`` prints the
file's path so you can ``tail -f`` it in another terminal.

Scope (v1): conversation turns plus the **read-only** slash commands
(``/help``, ``/profiles``, ``/mcp``, ``/workspaces``, ``/archive``,
``/profile <name>``, ``/activity``). Interactive sub-flows that need a second
prompt (``/model`` provider picker, ``/correct`` multi-line entry) and host
``!cmd`` are line-mode features; here they print a short "use line mode" note.
This keeps the TUI's input model simple while preserving the important daily
behaviour (chat + capture + read-only introspection).

Everything here assumes the ``napmem[tui]`` extra is installed; importing this
module pulls in ``textual``.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Optional

from napmem.cli.tui.app import ChatTUI
from napmem.cli.tui.visualizer import NapmemVisualizer

if TYPE_CHECKING:
    from napmem.activity import ActivityLog
    from napmem.cli import profiles as profiles_mod


@contextlib.contextmanager
def _redirect_stray_output(path: Optional[Path]) -> Iterator[None]:
    """Route ``print()``/``sys.stderr`` writes from the SDK, tools and MCP servers
    away from the full-screen TUI, into ``path``.

    Wrap the *turn* with this (the function that runs the SDK/tools), not
    ``app.run()``: Textual manages ``sys.stdout`` for the whole app, so a
    redirect around ``run`` is clobbered, but swapping it for the duration of a
    turn -- where the stray writes actually happen -- keeps tool output,
    SDK logging and subprocess chatter from scrolling through the screen.
    Whatever escapes to Textual's own stream is swallowed by Textual anyway, so
    either way it no longer bleeds through the UI; what we do catch lands in
    ``path`` (the activity log, or a sibling ``tui.log``) for later inspection.
    A ``None`` path is a no-op.
    """
    if path is None:
        yield
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(path, "a", encoding="utf-8", errors="replace")
    except OSError:
        yield
        return
    try:
        with contextlib.redirect_stdout(handle), contextlib.redirect_stderr(handle):
            yield
    finally:
        try:
            handle.close()
        except Exception:
            pass


_HELP_TUI = (
    "in-session commands (TUI):\n"
    "  /help            this help\n"
    "  /profiles        list saved model profiles\n"
    "  /profile <name>  switch model\n"
    "  /mcp             list registered MCP servers\n"
    "  /workspaces      list known workspaces\n"
    "  /activity        show where the agent's working traffic is logged\n"
    "  /archive         park this session (auto-resume skips it)\n"
    "  /settings        view/change saved defaults (tui, resume, workspace)\n"
    "  exit / quit / Ctrl-C   end the session\n"
    "  Ctrl-A           show/hide the activity panel (tool calls, output, reasoning)\n"
    "  Ctrl-O           expand/collapse all\n"
    "  (feedback /model /correct / !cmd are line-mode only: run without --tui)"
)


class _Session:
    """Mutable bits shared between the UI callbacks and the turn worker."""

    def __init__(self, conversation, home: Path, workdir: Path,
                 profiles_mod, mcp_mod, list_known_workspaces, mark_session_archived,
                 activity: Optional["ActivityLog"] = None,
                 run_conversation: Optional[Any] = None,
                 info: Optional[Any] = None,
                 on_model_change: Optional[Any] = None):
        self.conversation = conversation
        self.home = home
        self.workdir = workdir
        self.profiles_mod = profiles_mod
        self.mcp_mod = mcp_mod
        self.list_known_workspaces = list_known_workspaces
        self.mark_session_archived = mark_session_archived
        self.activity = activity
        # Runs one conversation turn (the caller wraps the first with the MCP
        # stderr diversion so a server's startup banner stays out of the UI).
        self.run_conversation = run_conversation or conversation.run
        # Zero-arg callable returning an InfoFields for the prompt info bar; the
        # caller owns model knowledge and does the (cached) context lookup.
        self.info = info
        # Called with the new ResolvedModel after an in-session /profile switch so
        # the caller's notion of the active model (and its info bar) stays in sync.
        self.on_model_change = on_model_change
        self.app: ChatTUI | None = None


def _refresh_info(session: _Session) -> None:
    """Recompute and push the prompt info bar (thread-safe via app.set_info)."""
    if session.app is None or session.info is None:
        return
    try:
        from napmem.cli.tui.colors import info_bar

        session.app.set_info(info_bar(session.info()))
    except Exception:  # noqa: BLE001 - a cosmetic bar must never break a turn
        pass


def _write(session: _Session, text: str) -> None:
    """Send an informational line to the transcript (thread-safe)."""
    if session.app is not None:
        session.app.write_line(text)


def _handle_line(session: _Session, line: str) -> None:
    """Process one input line: a conversation turn, or a read-only command."""
    stripped = line.strip()
    if not stripped:
        return

    if stripped == "/help":
        _write(session, _HELP_TUI)
        return
    if stripped == "/settings" or stripped.startswith("/settings "):
        from napmem import settings as settings_mod
        settings_mod.handle_command(stripped[len("/settings"):].strip(), session.home,
                                     lambda text: _write(session, text))
        return
    if stripped == "/profiles":
        rows = session.profiles_mod.list_profiles(session.home)
        if not rows:
            _write(session, "no saved profiles -- `napmem profile save <name> --model ...`")
            return
        for row in rows:
            marker = " (default)" if row["is_default"] else ""
            _write(session, f"  {row['name']}  {row['model']}  provider={row['provider']}{marker}")
        return
    if stripped == "/mcp":
        rows = session.mcp_mod.list_servers(session.home)
        if not rows:
            _write(session, "no MCP servers registered -- `napmem mcp add <name> --command ...`")
            return
        for row in rows:
            tag = "(disabled)" if not row["enabled"] else ""
            _write(session, f"  {row['name']}  {row['label']}  {tag}".rstrip())
        return
    if stripped == "/workspaces":
        rows = session.list_known_workspaces()
        if not rows:
            _write(session, "no workspaces yet")
            return
        for row in rows:
            _write(session, f"  {row['workspace']}  sessions={row['session_count']}  last={row['last_used'] or 'n/a'}")
        return
    if stripped == "/activity":
        path = getattr(session.activity, "path", None)
        if path is None or not getattr(session.activity, "enabled", False):
            _write(session, "activity logging is off for this session (incognito, or no path)")
        else:
            _write(session, f"activity log: {path}\n  tail -f {path}\n  Ctrl-A toggles the in-app panel")
        return
    if stripped == "/archive":
        session.mark_session_archived(session.conversation_session_id, home=session.home)
        _write(session, "session archived -- auto-resume will start fresh next time "
                        "(undo: `napmem sessions archive <id> --unarchive`)")
        return
    if stripped.startswith("/profile "):
        name = stripped[len("/profile "):].strip()
        try:
            new_resolved = session.profiles_mod.resolve_llm(session.home, profile_name=name)
        except Exception as exc:  # noqa: BLE001 - show the error in the log, keep the session
            _write(session, f"could not switch: {exc}")
            return
        new_llm = session.profiles_mod.build_llm(new_resolved)
        session.conversation.agent = session.conversation.agent.model_copy(
            update={"llm": new_llm, "system_prompt": new_resolved.system_prompt}
        )
        if session.on_model_change is not None:
            session.on_model_change(new_resolved)
        _write(session, f"switched to '{new_resolved.profile_name}' ({new_resolved.model})")
        _refresh_info(session)
        return
    if stripped in {"/model"} or stripped.startswith("/model "):
        _write(session, "/model is available in line mode only (run `napmem chat` without --tui)")
        return
    if stripped.split(" ", 1)[0] in {"/good", "/bad", "/rate", "/correct", "/accept", "/reject", "/edit", "/signals"}:
        _write(session, "feedback commands are line-mode only (run `napmem chat` without --tui)")
        return
    if stripped.startswith("!"):
        _write(session, "! shell commands are line-mode only (run `napmem chat` without --tui)")
        return

    # Default: a real conversation turn.
    session.conversation.send_message(line)
    session.run_conversation()
    _refresh_info(session)


def run_tui_session(
    *,
    conversation,
    visualizer: NapmemVisualizer,
    session_id: str,
    home: Path,
    workdir: Path,
    banner: str,
    profiles_mod,
    mcp_mod,
    list_known_workspaces,
    mark_session_archived,
    activity: Optional["ActivityLog"] = None,
    run_conversation: Optional[Any] = None,
    info: Optional[Any] = None,
    on_model_change: Optional[Any] = None,
) -> None:
    """Drive an interactive TUI session until the user exits.

    ``conversation`` must already be built (via ``captured_conversation``) with
    ``visualizer`` attached as its ``visualizer=``; capture is the normal
    callback and is unaffected. ``visualizer`` is passed here too so the app can
    late-bind its container on mount. ``activity`` (if given) is the log the
    visualizer writes working traffic to and the app tails in its panel; its
    ``path`` is handed to the app so ``Ctrl-A`` can find it. ``run_conversation``
    runs one turn (the caller passes a wrapper that diverts the first turn's MCP
    stderr); it defaults to ``conversation.run``.
    """
    session = _Session(
        conversation=conversation, home=home, workdir=workdir,
        profiles_mod=profiles_mod, mcp_mod=mcp_mod,
        list_known_workspaces=list_known_workspaces,
        mark_session_archived=mark_session_archived,
        activity=activity,
        run_conversation=run_conversation,
        info=info,
        on_model_change=on_model_change,
    )
    session.conversation_session_id = session_id

    def should_exit(line: str) -> bool:
        return line.strip() in {"exit", "quit"}

    if activity is not None:
        visualizer.set_activity(activity)

    # Build the initial info bar once up front (context window from litellm,
    # before any usage exists); it is refreshed after every turn.
    initial_info = None
    if info is not None:
        try:
            from napmem.cli.tui.colors import info_bar

            initial_info = info_bar(info())
        except Exception:  # noqa: BLE001
            initial_info = None

    # Keep stray stdout/stderr (SDK logging, tool output, subprocess chatter)
    # out of the full-screen TUI. This wraps the *turn* (which runs the SDK and
    # tools on a worker thread), not app.run(): Textual manages sys.stdout the
    # app-wide, so a redirect around run() is pointless, but wrapping the turn
    # catches (or lets Textual swallow) the prints where they actually happen --
    # either way they no longer scroll past the prompt. Our own sink is the
    # activity log (or a sibling tui.log when activity is off) so they can be
    # inspected after the fact.
    if activity is not None and getattr(activity, "enabled", False) and getattr(activity, "path", None):
        stray_path: Optional[Path] = activity.path
    else:
        try:
            from napmem.activity import default_path

            stray_path = default_path(session_id, home).with_name(f"{session_id}.tui.log")
        except Exception:  # noqa: BLE001
            stray_path = None

    turn = lambda line: _handle_line(session, line)

    def run_turn_quiet(line: str) -> None:
        with _redirect_stray_output(stray_path):
            turn(line)

    app = ChatTUI(
        run_turn=run_turn_quiet,
        should_exit=should_exit,
        banner=banner,
        visualizer=visualizer,
        activity_path=getattr(activity, "path", None) if activity is not None and activity.enabled else None,
        info_text=initial_info,
    )
    session.app = app
    app.run()
