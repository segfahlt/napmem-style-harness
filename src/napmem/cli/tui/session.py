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
(``/help``, ``/profiles``, ``/mcp``, ``/workspaces``, ``/archive``, ``/rename``,
``/profile <name>``, ``/activity``) and host ``!cmd`` shell commands (run in the
session workspace, output shown in the transcript). Interactive sub-flows that
need a second prompt (``/model`` provider picker, ``/correct`` multi-line entry)
are line-mode features; here they print a short "use line mode" note.
This keeps the TUI's input model simple while preserving the important daily
behaviour (chat + capture + read-only introspection).

Everything here assumes the ``napmem[tui]`` extra is installed; importing this
module pulls in ``textual``.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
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
    "  /profile new     add a new profile now (pick provider/key/model), then switch to it\n"
    "  /mcp             list registered MCP servers\n"
    "  /workspaces      list known workspaces\n"
    "  /activity        show where the agent's working traffic is logged\n"
    "  /system-prompt   show the effective system prompt (instructions, tools)\n"
    "  /mode [name]     switch stance (plan/code/learn/chat)\n"
    "  /train on|off    grade each answer after it (captures feedback you'd forget)\n"
    "  /label-web       open the labelling page in your browser\n"
    "  /archive         park this session (auto-resume skips it)\n"
    "  /rename <title>  set your terminal tab/window title\n"
    "  /settings        view/change saved defaults (tui, resume, workspace)\n"
    "  !<command>       run a shell command here in the workspace (output is shown\n"
    "                   below; Ctrl-C cancels a long-running command)\n"
    "  exit / quit / Ctrl-C   end the session (Ctrl-C cancels a running turn first)\n"
    "  Ctrl-C           cancel the turn the model is running now (press again to quit)\n"
    "  /cancel          same as Ctrl-C while a turn is running\n"
    "  typing while a turn runs queues the message -- sent as soon as it finishes\n"
    "  Ctrl-A           show/hide the activity panel (tool calls, output, reasoning)\n"
    "  Ctrl-O           expand/collapse all\n"
    "  (a pinned bar under the prompt shows a short summary of the session, refreshed\n"
    "   every few minutes; tune with /settings summary_minutes <n>, 0 turns it off)\n"
    "  (feedback /model /correct are line-mode only: run without --tui)"
)


class _Session:
    """Mutable bits shared between the UI callbacks and the turn worker."""

    def __init__(self, conversation, home: Path, workdir: Path,
                 profiles_mod, mcp_mod, list_known_workspaces, mark_session_archived,
                 activity: Optional["ActivityLog"] = None,
                 run_conversation: Optional[Any] = None,
                 info: Optional[Any] = None,
                 on_model_change: Optional[Any] = None,
                 apply_mode: Optional[Any] = None,
                 current_mode: Optional[Any] = None):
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
        # Mode switching lives in the caller (it owns the agent prompt); the TUI
        # only asks it to apply a mode and to report the current one.
        self.apply_mode = apply_mode
        self.current_mode = current_mode or (lambda: "default")
        # The child process of a `!command` in flight (if any), so Ctrl-C /
        # /cancel can kill it without touching the conversation.
        self.shell_proc: Optional[subprocess.Popen] = None
        # /train on|off capture prompt (per-session): when on, the app asks for a
        # grade after each turn. Kept here so both /train and the post-turn prompt
        # read the same flag.
        self.train_on: dict = {"on": False}
        self.app: ChatTUI | None = None


def _refresh_info(session: _Session) -> None:
    """Recompute and push the prompt info bar (thread-safe via app.refresh_info)."""
    if session.app is None or session.info is None:
        return
    try:
        session.app.refresh_info()
    except Exception:  # noqa: BLE001 - a cosmetic bar must never break a turn
        pass


def _write(session: _Session, text: str) -> None:
    """Send an informational line to the transcript (thread-safe)."""
    if session.app is not None:
        session.app.write_line(text)


def _switch_profile(session: _Session, name: str) -> bool:
    """Switch the live conversation to a saved profile. Returns True on success."""
    try:
        new_resolved = session.profiles_mod.resolve_llm(session.home, profile_name=name)
        new_llm = session.profiles_mod.build_llm(new_resolved)
    except Exception as exc:  # noqa: BLE001 - show the error, keep the session
        _write(session, f"could not switch: {exc}")
        return False
    session.conversation.agent = session.conversation.agent.model_copy(
        update={"llm": new_llm, "system_prompt": new_resolved.system_prompt}
    )
    if session.on_model_change is not None:
        session.on_model_change(new_resolved)
    _write(session, f"switched to '{new_resolved.profile_name}' ({new_resolved.model})")
    _refresh_info(session)
    return True


class _OnboardingIO:
    """An :class:`napmem.cli.onboarding.IO` whose prompts are TUI modals.

    The onboarding flow is a synchronous conversation (``say``/``ask``/``secret``)
    written for a terminal. Running it unchanged inside the TUI means executing it
    on the turn **worker** thread and bridging the blocking prompts to the UI:
    ``say`` writes to the transcript (thread-safe), ``ask``/``secret`` push a
    one-field modal on the UI thread (via ``app.ask_modal``) and block this worker
    until it's answered. That reuses every branch of the flow -- key entry, the
    model-list retry, "type a model yourself" -- without re-implementing them.
    """

    def __init__(self, app: Any) -> None:
        self._app = app

    def say(self, text: str) -> None:
        self._app.write_line(text)

    def ask(self, prompt: str) -> str:
        value = self._app.ask_modal(prompt.strip())
        if value is None:                       # a cancelled modal == Ctrl-C/EOF
            raise EOFError
        return value

    def secret(self, prompt: str) -> str:
        value = self._app.ask_modal(prompt.strip().rstrip(": "), secret=True)
        if value is None:
            raise EOFError
        return value


def _new_profile(session: _Session) -> None:
    """Create a new profile mid-session via the onboarding wizard, then switch to it.

    Runs on the turn worker thread (``_handle_line`` context). Uses the same
    provider/key/model flow as first-run setup and ``/model`` in line mode, so the
    resulting profile is a first-class saved profile -- just named and reachable
    without leaving the TUI.
    """
    from napmem.cli import onboarding

    if session.app is None:                     # no UI to bridge prompts to
        _write(session, "cannot create a profile without an interactive session")
        return
    io = _OnboardingIO(session.app)
    try:
        name = onboarding.select_model(session.home, io, header=onboarding.SWITCH_HEADER)
    except onboarding.SetupCancelled:
        _write(session, "profile creation cancelled")
        return
    except (EOFError, KeyboardInterrupt):
        _write(session, "profile creation cancelled")
        return
    except Exception as exc:  # noqa: BLE001 - never let a wizard bug kill the session
        _write(session, f"could not create profile: {type(exc).__name__}: {exc}")
        return
    _write(session, f"saved new profile '{name}'")
    _switch_profile(session, name)


def _save_and_switch_model(session: _Session, provider_name: str, litellm_model: str) -> None:
    """Save (or reuse) a profile for ``litellm_model`` on ``provider_name`` and switch to it.

    Used by the clickable provider/model menus, which pick an already-reachable
    model (a key is present) rather than walking the interactive key-entry flow.
    """
    from napmem.cli import profiles as _profiles

    rows = session.profiles_mod.list_profiles(session.home)
    existing = next((r for r in rows if r["model"] == litellm_model), None)
    if existing is not None:
        _switch_profile(session, existing["name"])
        return
    # Pick a non-colliding profile name from the provider label.
    taken = {r["name"] for r in rows}
    name, i = provider_name, 2
    while name in taken:
        name, i = f"{provider_name}-{i}", i + 1
    try:
        _profiles.save_profile(name, litellm_model, provider=provider_name, home=session.home)
    except Exception as exc:  # noqa: BLE001
        _write(session, f"could not save profile: {exc}")
        return
    _switch_profile(session, name)


# -- menu data for the clickable UI ------------------------------------------
# These gather the choices the app shows in a MenuScreen. They return
# (title, items, hint); the app renders the menu and calls _run_menu_choice with
# whatever value was picked. Keeping the data-gathering here (not in the widget)
# keeps all session/model knowledge in one place.

def command_menu_items() -> list:
    from napmem.cli.chat_input import CHAT_COMMANDS
    from napmem.cli.tui.menu import MenuItem

    items = [
        MenuItem(f"{c.name} {c.arg}".rstrip(), value=c.name, note=c.help)
        for c in CHAT_COMMANDS
    ]
    items.append(MenuItem("!<command>", value="!", note="run a shell command in the workspace"))
    items.append(MenuItem("exit / quit", value="exit", note="end the session"))
    return items


def profile_menu_items(session: _Session) -> list:
    from napmem.cli.tui.menu import MenuItem

    rows = session.profiles_mod.list_profiles(session.home)
    current = _current_profile(session)
    items = []
    for row in rows:
        mark = " ●" if row["name"] == current else ""
        note = f"{row['model']}  ({row['provider']})" + ("  default" if row["is_default"] else "")
        items.append(MenuItem(row["name"] + mark, value=f"profile:{row['name']}", note=note))
    if not rows:
        items.append(MenuItem("(no saved profiles yet)", None))
    items.append(MenuItem("＋ new profile…", value="profile:new",
                          note="pick a provider/model and add it now"))
    return items


def _current_profile(session: _Session) -> Optional[str]:
    try:
        fields = session.info() if session.info is not None else None
        return getattr(fields, "profile", None) if fields is not None else None
    except Exception:  # noqa: BLE001
        return None


def _current_model(session: _Session) -> Optional[str]:
    try:
        fields = session.info() if session.info is not None else None
        return getattr(fields, "model", None) if fields is not None else None
    except Exception:  # noqa: BLE001
        return None


def provider_menu_items(session: _Session) -> list:
    from napmem.cli.onboarding import provider_statuses
    from napmem.cli.tui.menu import MenuItem

    try:
        statuses = provider_statuses(session.home, __import__("os").environ)
    except Exception:  # noqa: BLE001
        statuses = []
    items = []
    for st in statuses:
        selectable = st.provider.name == "ollama" or bool(st.key)
        value = st.provider.name if selectable else None
        label = st.provider.label
        items.append(MenuItem(label, value=value, note=st.note))
    if not items:
        items = [MenuItem("no providers available", None)]
    return items


def model_menu_items(session: _Session, provider_name: Optional[str] = None) -> list:
    """Models for ``provider_name`` (default: the current provider's), best-effort."""
    from napmem.cli.onboarding import PROVIDERS, list_models
    from napmem.cli.tui.menu import MenuItem

    model = _current_model(session)
    if provider_name is None and model and "/" in model:
        provider_name = model.split("/", 1)[0]
    provider = next((p for p in PROVIDERS if p.name == provider_name), None)
    if provider is None:
        return [MenuItem("unknown provider for the current model", None, note=str(model))]

    key = None
    try:
        from napmem.cli.onboarding import provider_statuses

        st = next((s for s in provider_statuses(session.home, __import__("os").environ)
                   if s.provider.name == provider.name), None)
        key = st.key if st is not None else None
    except Exception:  # noqa: BLE001
        key = None
    try:
        ids = list_models(provider, key, None)
        note = ""
    except Exception as exc:  # noqa: BLE001 - fall back to known ids on any failure
        if not provider.fallback_models:
            reason = "set its API key" if not key else str(exc)
            return [MenuItem("could not list models", None, note=reason)]
        ids = list(provider.fallback_models)
        note = f"live list failed ({type(exc).__name__}); showing known models"
    items = []
    current_id = model.split("/", 1)[1] if model and "/" in model else None
    for mid in ids:
        mark = " ●" if mid == current_id else ""
        items.append(MenuItem(mid + mark, value=f"model:{provider.name}:{mid}",
                              note=note if mid == ids[0] else ""))
    return items or [MenuItem("provider returned no models", None)]


def run_menu_choice(session: _Session, value: str) -> None:
    """Act on a picked menu value (``profile:NAME`` / ``model:PROVIDER:ID``)."""
    kind, _, rest = value.partition(":")
    if kind == "profile":
        if rest == "new":
            # The wizard blocks on modal prompts, which is only safe off the UI
            # thread -- run it on a worker (the same path /profile new uses).
            if session.app is not None:
                session.app.run_worker(lambda: _new_profile(session), thread=True,
                                       exclusive=True, name="new-profile")
            return
        _switch_profile(session, rest)
    elif kind == "model":
        provider_name, _, model_id = rest.partition(":")
        _save_and_switch_model(session, provider_name, f"{provider_name}/{model_id}")


_SHELL_OUTPUT_LINE_LIMIT = 500
_SHELL_OUTPUT_CHAR_LIMIT = 20000


def _shell_kwargs() -> dict:
    # POSIX: the user's $SHELL (or /bin/sh). Windows has neither -- shell=True
    # with no executable uses %COMSPEC% (cmd.exe) so `!dir` works; POSIX-isms
    # like `!ls | grep x` are the user's to adapt.
    return {} if os.name == "nt" else {"executable": os.environ.get("SHELL") or "/bin/sh"}


def _kill_shell(session: _Session) -> bool:
    """Kill a `!command` child in flight. Returns True if one was running.

    Called from the UI thread (Ctrl-C / /cancel). The turn worker is blocked in
    ``proc.wait()`` and unblocks when the child dies, so it can't be killed from
    its own thread; killing the process from here is what stops it promptly.
    The child runs in its own process group (see ``_run_shell_command``), so
    signal the group -- that also takes out pipeline/orphan grandchildren.
    """
    proc = session.shell_proc
    if proc is None or proc.poll() is not None:
        return False
    try:
        if os.name == "nt":
            proc.terminate()
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:  # noqa: BLE001 - best-effort kill
        with contextlib.suppress(Exception):
            proc.terminate()
    return True


def _run_shell_command(session: _Session, command: str) -> None:
    """Run ``!command`` from the TUI in the session workspace (worker thread).

    Line mode lets the child write straight to the terminal, which would corrupt
    the full-screen TUI's rendered frames. Here stdout and stderr are merged
    and captured on the worker thread, then mounted into the transcript as one
    plain block when the command finishes. While it runs, Ctrl-C (or ``/cancel``)
    kills the child process via ``_kill_shell``; the conversation is untouched.
    """
    command = command.strip()
    if not command:
        _write(session, "(empty command)")
        return
    _write(session, f"$ {command}")
    try:
        proc = subprocess.Popen(
            command,
            shell=True,
            cwd=session.workdir,
            # POSIX: own process group so Ctrl-C can kill the whole pipeline
            # (`!sleep 60 | cat` leaves readline blocked on the grandchild pipe
            # if only the shell wrapper gets SIGTERM). Windows: a new process
            # group so terminate takes the child down too.
            start_new_session=(os.name != "nt"),
            creationflags=(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                           if os.name == "nt" else 0),
            **_shell_kwargs(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        _write(session, f"(!) could not run command: {exc}")
        return

    session.shell_proc = proc
    collected: list[str] = []
    truncated = [False]

    def _reader() -> None:
        total = 0
        try:
            for raw in iter(proc.stdout.readline, ""):
                if truncated[0]:
                    continue          # over the cap: keep draining so the child never blocks on a full pipe
                line = raw.rstrip("\r\n")
                if len(collected) >= _SHELL_OUTPUT_LINE_LIMIT or total >= _SHELL_OUTPUT_CHAR_LIMIT:
                    truncated[0] = True
                    continue
                collected.append(line)
                total += len(line) + 1
        except Exception:  # noqa: BLE001 - a read error just stops capturing
            pass
        finally:
            with contextlib.suppress(Exception):
                proc.stdout.close()

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()
    try:
        proc.wait()
    finally:
        # Once the child has exited the pipe hits EOF, so the reader finishes on
        # its own; only a stuck read (a grandchild holding the pipe) is timed out.
        reader.join(timeout=2.0)
        if session.shell_proc is proc:
            session.shell_proc = None

    # Copy under the reader's lock-free state: on a join timeout the reader may
    # still be appending, so snapshot the list before rendering it.
    output = list(collected)
    over_cap = truncated[0]
    if output:
        _write(session, "\n".join(output))
    if over_cap:
        _write(session, f"(!) output truncated at {len(output)} lines (use line mode for full output)")
    if proc.returncode is not None and proc.returncode < 0:
        _write(session, "(!) cancelled")
    elif proc.returncode:
        _write(session, f"(!) exit status {proc.returncode}")


def _handle_line(session: _Session, line: str) -> None:
    """Process one input line: a conversation turn, or a read-only command."""
    stripped = line.strip()
    if not stripped:
        return

    if stripped == "/help":
        _write(session, _HELP_TUI)
        return
    if stripped == "/system-prompt" or stripped.startswith("/system-prompt "):
        from napmem.adapters.openhands import system_prompt_report
        agent = session.conversation.agent
        tools = getattr(agent, "tools", None)
        _write(session, system_prompt_report(agent, mode=session.current_mode(),
                                             tool_count=len(tools) if tools else None))
        return
    if stripped == "/mode" or stripped.startswith("/mode "):
        from napmem import modes as _modes
        arg = stripped[len("/mode"):].strip()
        if not arg:
            cur = session.current_mode()
            for m in _modes.list_modes():
                mark = " (current)" if m.name == cur else ""
                _write(session, f"  {m.name:<10} {m.label}{mark}")
        elif session.apply_mode is not None:
            session.apply_mode(arg)
        return
    if stripped == "/train" or stripped.startswith("/train "):
        arg = stripped[len("/train"):].strip().lower()
        if arg in ("on", "off"):
            session.train_on["on"] = arg == "on"
            _write(session, "training-capture " + ("on -- I'll ask you to grade each answer"
                                                   if arg == "on" else "off"))
        else:
            _write(session, f"training-capture is {'on' if session.train_on['on'] else 'off'} (use /train on|off)")
        return
    if stripped == "/label-web":
        from napmem.web.label_server import open_label_web
        open_label_web(session.home, say=lambda t: _write(session, t))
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
    if stripped == "/rename" or stripped.startswith("/rename "):
        title = stripped[len("/rename"):].strip()
        if not title:
            _write(session, "usage: /rename <title>")
        else:
            from napmem.cli.termtitle import set_terminal_title
            # In the TUI, write the OSC through the app's own driver so the
            # sequence is emitted in order with the rendered frames (the app
            # marshals it to the UI thread; `_handle_line` runs on a worker
            # thread). The plain `set_terminal_title(title)` path is used when
            # there is no app (line mode) or the app has no writer.
            app = session.app
            write_seq = getattr(app, "write_terminal_sequence", None)
            if write_seq is not None:
                ok = set_terminal_title(title, writer=write_seq)
            else:
                driver = getattr(app, "_driver", None) if app is not None else None
                writer = driver.write if driver is not None else None
                ok = (set_terminal_title(title, writer=writer) if writer is not None
                      else set_terminal_title(title))
            if ok:
                _write(session, f"terminal title set to: {title}")
            else:
                _write(session, "terminal title not supported here (not a TTY or TERM=dumb)")
        return
    if stripped == "/profile new":
        _new_profile(session)
        return
    if stripped.startswith("/profile "):
        _switch_profile(session, stripped[len("/profile "):].strip())
        return
    if stripped in {"/model"} or stripped.startswith("/model "):
        _write(session, "/model is available in line mode only (run `napmem chat` without --tui)")
        return
    if stripped.split(" ", 1)[0] in {"/good", "/bad", "/rate", "/correct", "/accept", "/reject", "/edit", "/signals"}:
        _write(session, "feedback commands are line-mode only (run `napmem chat` without --tui)")
        return
    if stripped.startswith("!"):
        _run_shell_command(session, stripped[1:].lstrip())
        return

    # Default: a real conversation turn.
    session.conversation.send_message(line)
    session.run_conversation()
    _refresh_info(session)


_MENU_TITLES = {
    "commands": ("Commands", "choose one to put it in the prompt (Ctrl-P reopens this)"),
    "provider": ("Provider", "pick a provider, then a model"),
    "model": ("Model", "pick a model (● = current)"),
    "models": ("Model", "pick a model (● = current)"),
    "profile": ("Profile", "switch to a saved profile (● = current)"),
    "cost": ("Session cost", "cost per model this session, then the total"),
    "mode": ("Mode", "pick a stance -- switches the agent's instructions (● = current)"),
}


class _MenuAPI:
    """The bridge the TUI widget uses for the info bar and menus.

    Keeps all profile/model knowledge in the session: the widget asks for
    ``info()`` (to draw the clickable bar) and ``menu(kind)`` (to populate a
    chooser), then calls back ``on_menu_choice(value)`` to perform a switch.
    """

    def __init__(self, session: "_Session", info: Optional[Any]) -> None:
        self._session = session
        self._info = info

    def info(self):
        if self._info is None:
            from napmem.cli.tui.infobar import InfoFields

            return InfoFields()
        return self._info()

    def mode_name(self) -> str:
        """The current mode's name (for the info bar chip)."""
        try:
            return self._session.current_mode()
        except Exception:  # noqa: BLE001
            return "default"

    def menu(self, kind: str, *, provider: Optional[str] = None):
        title, hint = _MENU_TITLES.get(kind, (kind.title(), ""))
        s = self._session
        if kind == "commands":
            return title, command_menu_items(), hint
        if kind == "profile":
            return title, profile_menu_items(s), hint
        if kind == "provider":
            return title, provider_menu_items(s), hint
        if kind in {"model", "models"}:
            from napmem.cli.onboarding import PROVIDERS

            label = next((p.label for p in PROVIDERS if p.name == provider), provider)
            return f"Model · {label or 'current'}", model_menu_items(s, provider), hint
        if kind == "cost":
            return self._cost_menu()
        if kind == "mode":
            return self._mode_menu()
        return title, [], hint

    def _mode_menu(self):
        from napmem import modes as _modes
        from napmem.cli.tui.menu import MenuItem

        cur = self.mode_name()
        items = []
        for m in _modes.list_modes():
            mark = " ●" if m.name == cur else ""
            note = (m.prompt_delta.split(".")[0] + ".") if m.prompt_delta else "base instructions"
            items.append(MenuItem(m.name + mark, value=f"mode:{m.name}", note=note[:80]))
        return "Mode", items, "pick a stance -- switches the agent's instructions"

    def choose_mode(self, name: str) -> None:
        """Apply a mode from the UI (the caller owns the actual switch)."""
        if self._session.apply_mode is not None:
            self._session.apply_mode(name)

    def train_on(self) -> bool:
        return bool(getattr(self._session, "train_on", {}).get("on"))

    def label_items(self) -> list:
        """Pending targets (episode/node/relationship) as ReviewItems for /label."""
        from napmem.derived import labels as _labels
        from napmem.cli.tui.menu import ReviewItem

        s = self._session
        items = []
        for row in _labels.export_targets(s.home, pending_only=True):
            content = row["content"]
            if isinstance(content, dict):
                body = content.get("text") or json.dumps(content, default=str)
            else:
                body = str(content)
            title = row["source_snippet"] or body[:80]
            items.append(ReviewItem(id=row["id"], kind=row["kind"], title=title, body=body))
        return items

    def apply_label(self, item, verdict: str, text=None, rating=None) -> None:
        """Apply one verdict from the review screen via the labels module."""
        from napmem.derived import labels as _labels

        h = self._session.home
        if item.kind == "episode":
            _labels.label_episode(h, item.id, verdict if verdict in _labels.EPISODE_VERDICTS else "confirm",
                                  rating=rating)
        else:
            _labels.label_record(h, item.id, verdict if verdict in _labels.RECORD_VERDICTS else "confirm",
                                 corrected_text=text)

    def grade(self, choice: str) -> None:
        """Record a grade for the last answer (from the post-turn prompt)."""
        from napmem import chat_signals as C

        s = self._session
        sid = getattr(s, "conversation_session_id", "")
        if choice in ("good", "g"):
            out = C.rate_last(s.home, sid, 5)
        elif choice in ("bad", "b"):
            out = C.rate_last(s.home, sid, 1)
        elif choice.isdigit() and 1 <= int(choice) <= 5:
            out = C.rate_last(s.home, sid, int(choice))
        else:
            return
        _write(s, out.message)

    def _cost_menu(self):
        from napmem.cli.tui.infobar import cost_breakdown_rows, session_costs
        from napmem.cli.tui.menu import MenuItem

        try:
            state = self._session.conversation.state
            scost = session_costs(state)
        except Exception:  # noqa: BLE001
            return "Session cost", [MenuItem("no usage recorded yet", None)], ""
        rows = cost_breakdown_rows(scost)
        if not rows:
            return "Session cost", [MenuItem("no usage recorded yet", None)], ""
        items = [MenuItem(label, None, note=detail) for label, detail in rows]
        hint = "cost per model this session, then the total (Esc to close)"
        if not scost.multi_model:
            hint = "this session's cost (Esc to close)"
        return "Session cost", items, hint

    def on_menu_choice(self, value: str) -> None:
        run_menu_choice(self._session, value)

    # -- per-model settings -------------------------------------------------

    def model_settings(self):
        """(ModelSpec, current_values) for the conversation's current model."""
        from napmem import model_params

        fields = self.info()
        provider = getattr(fields, "provider", "") or ""
        model = getattr(fields, "model", "") or ""
        spec = model_params.describe(provider, model)
        return spec, model_params.get_params(provider, model, home=self._session.home)

    def save_model_settings(self, values: dict) -> None:
        """Persist and apply the tuned values to the live conversation."""
        from napmem import model_params

        s = self._session
        provider, model = self._current_provider_model()
        model_params.save_params(provider, model, values, home=s.home)
        _reapply_current_model(s)

    def _current_provider_model(self) -> tuple[str, str]:
        spec, _ = self.model_settings()
        provider = spec.provider
        model = spec.model
        # spec.model is "provider/id"; strip the prefix for the key helper.
        if "/" in model:
            provider, model = model.split("/", 1)
        return provider, model


def _reapply_current_model(session: _Session) -> None:
    """Rebuild the live LLM from the active profile so new settings take effect."""
    try:
        fields = session.info() if session.info is not None else None
        profile = getattr(fields, "profile", None) if fields is not None else None
    except Exception:  # noqa: BLE001
        profile = None
    if not profile:
        _write(session, "settings saved; they apply the next time a profile is loaded")
        return
    _switch_profile(session, profile)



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
    apply_mode: Optional[Any] = None,
    current_mode: Optional[Any] = None,
    recap: Optional[Any] = None,
    summary_window: float = 300.0,
    summarize: Optional[Any] = None,
) -> None:
    """Drive an interactive TUI session until the user exits.

    ``conversation`` must already be built (via ``captured_conversation``) with
    ``visualizer`` attached as its ``visualizer=``; capture is the normal
    callback and is unaffected. ``visualizer`` is passed here too so the app can
    late-bind its container on mount. ``activity`` (if given) is the log the
    visualizer writes working traffic to and the app tails in its panel; its
    ``path`` is handed to the app so ``Ctrl-A`` can find it. ``run_conversation``
    runs one turn (the caller passes a wrapper that diverts the first turn's MCP
    stderr); it defaults to ``conversation.run``. ``summarize`` (if given) is a
    ``summary -> str`` callable the app runs off the UI thread to write the
    pinned bar's LLM summary; without it the bar quotes the last exchanges.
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
        apply_mode=apply_mode,
        current_mode=current_mode,
    )
    session.conversation_session_id = session_id

    def should_exit(line: str) -> bool:
        return line.strip() in {"exit", "quit"}

    if activity is not None:
        visualizer.set_activity(activity)

    # The clickable info bar / command palette talk to the session through this
    # small adapter, so the widget needs no knowledge of profiles/models.
    api = _MenuAPI(session, info)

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
        # When activity is disabled (e.g. --incognito or --activity off), never
        # create a .tui.log file on disk; route stray output to os.devnull.
        stray_path = None

    turn = lambda line: _handle_line(session, line)

    def run_turn_quiet(line: str) -> None:
        with _redirect_stray_output(stray_path):
            turn(line)

    def cancel_turn() -> Any:
        """Stop the running turn from the UI thread (Ctrl-C / /cancel).

        A `!command` in flight is a child process: kill it and return "shell"
        (the conversation is not involved). Otherwise ask the SDK to interrupt
        the conversation turn.
        """
        from napmem.cli.cancel import request_cancel
        if _kill_shell(session):
            return "shell"
        return request_cancel(session.conversation)

    app = ChatTUI(
        run_turn=run_turn_quiet,
        should_exit=should_exit,
        banner=banner,
        visualizer=visualizer,
        activity_path=getattr(activity, "path", None) if activity is not None and activity.enabled else None,
        api=api,
        recap=recap,
        summary_window=summary_window,
        summarize=summarize,
        cancel_turn=cancel_turn,
    )
    session.app = app
    app.run()
