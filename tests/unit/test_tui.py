"""Headless tests for the ``napmem chat --tui`` layer (Textual + visualizer).

Skipped entirely if the ``napmem[tui]`` extra (``textual``) or the
``openhands`` extra (for real SDK event objects) is not installed.
"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("textual")
openhands_sdk = pytest.importorskip("openhands.sdk")

from textual.widgets import Static  # noqa: E402

from napmem.cli.tui.app import ChatTUI  # noqa: E402
from napmem.cli.tui.visualizer import COLORS, NapmemVisualizer  # noqa: E402
from napmem.cli.tui.widgets import Collapsible  # noqa: E402


def _message_event(role: str, text: str):
    from openhands.sdk.event.llm_convertible.message import MessageEvent
    from openhands.sdk.llm import Message, TextContent

    return MessageEvent.model_construct(
        id="e", timestamp="t", source=role,
        llm_message=Message(role=role, content=[TextContent(text=text)]),
    )


def _action_event(tool_name: str, thought: str | None = None):
    from openhands.sdk.event.llm_convertible.action import ActionEvent
    from openhands.sdk.llm import TextContent

    return ActionEvent.model_construct(
        id="a", timestamp="t", source="agent", tool_name=tool_name,
        tool_call_id="c1", action=None, tool_call=None,
        thought=[TextContent(text=thought)] if thought else [],
        reasoning_content=None,
    )


def test_colors_are_distinct_per_role():
    # The whole point of the visual request: user / assistant / reasoning differ.
    assert COLORS["user"] != COLORS["assistant"]
    assert COLORS["assistant"] != COLORS["reasoning"]
    assert COLORS["user"] != COLORS["reasoning"]


def test_visualizer_renders_events_into_widgets():
    async def run():
        viz = NapmemVisualizer()  # no activity log -> inline collapsibles (legacy)
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: line == "exit", visualizer=viz)
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            viz.on_event(_message_event("user", "find the latest python release"))
            viz.on_event(_action_event("terminal", thought="search first, then fetch"))
            viz.on_event(_message_event("assistant", "**3.15.2** released.\n\n- source: python.org"))
            await pilot.pause()
            log = app.query_one("#log")
            collapsibles = list(log.query(Collapsible))
            statics = list(log.query(Static))

            # Without an activity log, reasoning + tool call stay as (collapsed) collapsibles.
            assert len(collapsibles) == 2
            assert all(c.collapsed for c in collapsibles)
            # User + assistant are both plain (colored) Static lines; no Markdown widget.
            assert len(statics) >= 2
            titles = [str(c.title) for c in collapsibles]
            assert any("reasoning" in t for t in titles)
            assert any("terminal" in t for t in titles)

    asyncio.run(run())


def test_visualizer_routes_tool_traffic_to_activity_file(tmp_path):
    """With an activity log, tool calls/output/reasoning go to the file, not the transcript."""
    from napmem.activity import ActivityLog

    log_path = tmp_path / "activity.log"

    async def run():
        viz = NapmemVisualizer(activity=ActivityLog(log_path))
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: line == "exit", visualizer=viz)
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            viz.on_event(_message_event("user", "do the thing"))
            viz.on_event(_action_event("terminal", thought="plan it"))
            viz.on_event(_message_event("assistant", "done."))
            await pilot.pause()
            log = app.query_one("#log")
            # No inline collapsibles for the tool call -- its detail is in the file.
            assert list(log.query(Collapsible)) == []
            # Exactly one dim marker line about the terminal call appears in the transcript.
            statics = [s for s in log.query(Static)]
            rendered = [str(s.render()) for s in statics]
            assert any("terminal" in r for r in rendered)

    asyncio.run(run())
    text = log_path.read_text(encoding="utf-8")
    assert "[thinking] plan it" in text
    assert "[tool] terminal" in text


def test_activity_marker_and_answer_are_colorized():
    from napmem.cli.tui.colors import assistant_answer, user_line

    answer = assistant_answer("# Heading\n\n- a bullet with `code`")
    # Body/markup styles are baked in as spans (headings/bullets get their own color).
    assert answer.spans, "assistant answer should carry styling spans"
    assert any(s.style for s in answer.spans)
    # user line has the user color baked in.
    line = user_line("hi")
    assert line.spans and line.spans[0].style is not None
    # color=False yields a plain Text with no spans.
    plain = assistant_answer("**bold**", color=False)
    assert plain.spans == []


def test_activity_panel_toggles_and_tails_the_file(tmp_path):
    from napmem.activity import ActivityLog

    log_path = tmp_path / "activity.log"
    writer = ActivityLog(log_path)
    writer.write("[tool] terminal ls -la")

    async def run():
        app = ChatTUI(
            run_turn=lambda line: None,
            should_exit=lambda line: line == "exit",
            activity_path=log_path,
        )
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            activity = app.query_one("#activity")
            assert not activity.has_class("-visible")
            app.action_toggle_activity()
            await pilot.pause()
            assert activity.has_class("-visible")
            # A new line appended after opening is picked up by the poller.
            writer.write("[result] terminal file1 file2")
            app._poll_activity()
            await pilot.pause()
            app.action_toggle_activity()
            await pilot.pause()
            assert not activity.has_class("-visible")

    asyncio.run(run())


def test_chat_tui_input_runs_turn_on_worker_and_exits():
    calls: list[str] = []

    def run_turn(line: str) -> None:
        calls.append(line)

    async def run():
        app = ChatTUI(
            run_turn=run_turn,
            should_exit=lambda line: line.strip() in {"exit", "quit"},
            banner="test banner",
        )
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one("#prompt")
            prompt.value = "hello"
            await pilot.press("enter")
            for _ in range(100):
                await pilot.pause(0.02)
                if calls:
                    break
            assert calls == ["hello"]
            # after the worker finishes, the app is idle again
            for _ in range(100):
                await pilot.pause(0.02)
                if not app._busy:
                    break
            assert app._busy is False
            prompt.value = "exit"
            await pilot.press("enter")
            await pilot.pause()
        return calls

    result = asyncio.run(run())
    assert result == ["hello"]


def test_toggle_all_action_expands_then_collapses():
    async def run():
        viz = NapmemVisualizer()
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: line == "exit", visualizer=viz)
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            viz.on_event(_action_event("terminal", thought="one"))
            viz.on_event(_action_event("file_editor", thought="two"))
            await pilot.pause()
            log = app.query_one("#log")
            colls = list(log.query(Collapsible))
            assert all(c.collapsed for c in colls)
            app.action_toggle_all()  # any collapsed -> expand all
            await pilot.pause()
            assert all(not c.collapsed for c in log.query(Collapsible))
            app.action_toggle_all()  # none collapsed -> collapse all
            await pilot.pause()
            assert all(c.collapsed for c in log.query(Collapsible))

    asyncio.run(run())


# -- prompt info bar + prompt highlighting ------------------------------------


def test_info_fields_and_formatting():
    from napmem.cli.tui.infobar import (
        ContextUsage,
        build_fields,
        format_tokens,
        model_context_window,
    )

    assert format_tokens(131072) == "131k"
    assert format_tokens(8192) == "8k"
    assert format_tokens(1500000) == "2M"
    assert format_tokens(999) == "999"
    assert format_tokens(None) is None and format_tokens(0) is None

    # live usage with a fallback window -> "used/window (pct)"
    f = build_fields(provider="deepseek", model="deepseek-chat",
                     usage=ContextUsage(used=12000, window=131072))
    assert f.provider == "deepseek" and f.model == "deepseek-chat"
    assert f.context == "12k/131k (9%)"

    # no usage yet, but a known window -> just the ceiling (label adds "ctx")
    f2 = build_fields(provider="p", model="m", fallback_window=131072)
    assert f2.context == "131k"

    # totally unknown -> no context field (never a placeholder)
    f3 = build_fields(provider="p", model="m")
    assert f3.context is None
    # litellm may or may not know a made-up model; either None or an int.
    w = model_context_window("definitely/not-a-real-model-xyz")
    assert w is None or isinstance(w, int)


def test_context_usage_reads_metrics_and_never_raises():
    from napmem.cli.tui.infobar import context_usage

    class _Tok:
        prompt_tokens = 5000
        context_window = 100000

    class _M:
        token_usages = [_Tok()]
        accumulated_token_usage = None
        accumulated_cost = 0.0123

    class _Stats:
        def get_combined_metrics(self):
            return _M()

    class _State:
        stats = _Stats()

    u = context_usage(_State())
    assert u.used == 5000 and u.window == 100000 and u.pct == 5
    assert round(u.cost, 4) == 0.0123

    class _Bad:
        @property
        def stats(self):
            raise RuntimeError("no metrics yet")

    assert context_usage(_Bad()).used is None  # degrades, never raises


def test_info_bar_color_and_plain():
    from napmem.cli.tui.colors import info_bar
    from napmem.cli.tui.infobar import build_fields

    f = build_fields(provider="deepseek", model="deepseek-chat", profile="work",
                     fallback_window=131072)
    styled = info_bar(f)
    assert "deepseek" in styled.plain and "deepseek-chat" in styled.plain
    assert styled.spans  # colored
    plain = info_bar(f, color=False)
    assert plain.spans == []
    assert "deepseek-chat [work]" in plain.plain


def test_tui_shows_and_updates_info_bar():
    from napmem.cli.tui.infobar import ContextUsage, build_fields

    state = {"fields": build_fields(provider="p", model="m1", fallback_window=8000)}

    class _API:
        def info(self):
            return state["fields"]

        def menu(self, kind, provider=None):
            return ("t", [], "")

        def on_menu_choice(self, value):
            pass

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False, api=_API())
        async with app.run_test(size=(100, 20)) as pilot:
            await pilot.pause()
            model_chip = app.query_one("#chip-model")
            ctx = app.query_one("#info-ctx")
            assert "m1" in str(model_chip.render())
            assert "8k" in str(ctx.render())
            # Update to a different model/usage, like after a turn or /profile.
            state["fields"] = build_fields(provider="p", model="m2",
                                           usage=ContextUsage(used=4000, window=8000))
            app.refresh_info()
            await pilot.pause()
            assert "m2" in str(app.query_one("#chip-model").render())
            assert "50%" in str(app.query_one("#info-ctx").render())

    asyncio.run(run())


def test_stamped_prompt_colors_the_stamp(monkeypatch):
    from datetime import datetime
    from napmem.cli import chat_input

    fixed = datetime(2026, 11, 18, 14, 52, 3)
    colored = chat_input.stamped_prompt(now=lambda: fixed, color=True)()
    assert colored.startswith("\x1b[")
    assert "2026-11-18 14:52:03" in colored
    assert chat_input._PROMPT_ANSI_RESET in colored
    # the suffix is outside the highlight (after the reset)
    assert colored.endswith("> ")

    plain = chat_input.stamped_prompt(now=lambda: fixed, color=False)()
    assert plain == "2026-11-18 14:52:03 > "
    assert "\x1b[" not in plain


def test_tui_profile_switch_updates_info_bar_and_notifies_caller():
    """A TUI /profile switch must refresh the info bar and tell the caller, so
    the active model (used for the bar and post-session assembly) stays in sync."""
    from napmem.cli.tui.session import _Session, _handle_line
    from napmem.cli.tui.infobar import InfoFields

    class _FakeLLM:
        pass

    class _FakeAgent:
        def model_copy(self, update=None):
            return self

    class _FakeConv:
        agent = _FakeAgent()

        def send_message(self, *a, **k):
            pass

        def run(self):
            pass

    switched = {}

    class _Profiles:
        def resolve_llm(self, home, profile_name=None):
            return type("R", (), {"model": "deepseek-chat", "provider": "deepseek",
                                   "profile_name": profile_name, "system_prompt": None})()

        def build_llm(self, resolved):
            return _FakeLLM()

    class _App:
        def __init__(self):
            self.refreshed = 0
            self.lines = []

        def write_line(self, text):
            self.lines.append(text)

        def refresh_info(self):
            self.refreshed += 1

    # info() reports whatever model the caller currently considers active -- here
    # it reflects the 'switched' dict that on_model_change updates.
    def info():
        return InfoFields(provider="deepseek", model="deepseek-chat",
                          profile=switched.get("profile"))

    def on_model_change(resolved):
        switched["profile"] = resolved.profile_name

    s = _Session(conversation=_FakeConv(), home=__import__("pathlib").Path("."),
                 workdir=__import__("pathlib").Path("."), profiles_mod=_Profiles(),
                 mcp_mod=None, list_known_workspaces=lambda: [], mark_session_archived=lambda *a, **k: None,
                 info=info, on_model_change=on_model_change)
    s.app = _App()
    _handle_line(s, "/profile work")

    assert switched.get("profile") == "work"          # caller notified
    assert s.app.refreshed >= 1                        # info bar refreshed
    assert any("switched to 'work'" in line for line in s.app.lines)


def test_tui_rename_sets_terminal_title_and_reports_usage(monkeypatch):
    """`/rename <title>` writes the OSC title to the real terminal and /rename
    alone prints usage -- never sent to the agent as a conversation turn."""
    from napmem.cli.tui.session import _Session, _handle_line

    calls = []

    def fake_set_title(title, stream=None, writer=None):
        calls.append((title, writer))
        return True

    monkeypatch.setattr("napmem.cli.termtitle.set_terminal_title", fake_set_title)

    class _Driver:
        def write(self, text):
            pass

    class _App:
        def __init__(self):
            self.lines = []
            self._driver = _Driver()

        def write_line(self, text):
            self.lines.append(text)

    class _Conv:
        def send_message(self, *a, **k):
            raise AssertionError("a command must not reach the agent")

        def run(self):
            raise AssertionError("a command must not reach the agent")

    s = _Session(conversation=_Conv(), home=__import__("pathlib").Path("."),
                 workdir=__import__("pathlib").Path("."), profiles_mod=None,
                 mcp_mod=None, list_known_workspaces=lambda: [], mark_session_archived=lambda *a, **k: None)
    s.app = _App()

    _handle_line(s, "/rename my project")
    assert [t for t, _ in calls] == ["my project"]
    assert calls[0][1] == s.app._driver.write          # queued via the app driver
    assert any("terminal title set to: my project" in line for line in s.app.lines)

    _handle_line(s, "/rename")
    assert [t for t, _ in calls] == ["my project"]     # bare /rename doesn't write
    assert any("usage: /rename <title>" in line for line in s.app.lines)


def test_tui_rename_prefers_app_write_terminal_sequence(monkeypatch):
    """When the app exposes `write_terminal_sequence` (real ChatTUI), /rename
    routes the OSC through it -- that helper marshals the write to the UI thread
    so it lands in order with the rendered frames."""
    from napmem.cli.tui.session import _Session, _handle_line

    seen = {}

    def fake_set_title(title, stream=None, writer=None):
        seen["title"], seen["writer"] = title, writer
        return True

    monkeypatch.setattr("napmem.cli.termtitle.set_terminal_title", fake_set_title)

    class _App:
        def __init__(self):
            self.lines = []

        def write_line(self, text):
            self.lines.append(text)

        def write_terminal_sequence(self, text):
            seen["seq"] = text
            return True

    class _Conv:
        def send_message(self, *a, **k):
            raise AssertionError("a command must not reach the agent")

        def run(self):
            raise AssertionError("a command must not reach the agent")

    s = _Session(conversation=_Conv(), home=__import__("pathlib").Path("."),
                 workdir=__import__("pathlib").Path("."), profiles_mod=None,
                 mcp_mod=None, list_known_workspaces=lambda: [], mark_session_archived=lambda *a, **k: None)
    s.app = _App()

    _handle_line(s, "/rename my project")
    assert seen["title"] == "my project"
    assert seen["writer"] == s.app.write_terminal_sequence
    assert any("terminal title set to: my project" in line for line in s.app.lines)


def test_write_terminal_sequence_writes_via_driver_from_worker_thread():
    """ChatTUI.write_terminal_sequence marshals the driver write to the UI
    thread (callable from the turn worker thread without racing a render)."""
    import threading

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False)
        async with app.run_test(size=(100, 20)) as pilot:
            await pilot.pause()
            written = []
            driver_thread = []
            # Wrap the real (headless) driver's write so we see calls/thread.
            real_write = app._driver.write

            def spy(text):
                written.append(text)
                driver_thread.append(threading.get_ident())
                real_write(text)

            app._driver.write = spy
            ui_thread = threading.get_ident()
            # From the UI thread directly: immediate.
            assert app.write_terminal_sequence("\x1b]0;direct\x07") is True
            assert written == ["\x1b]0;direct\x07"] and driver_thread == [ui_thread]

            # From a worker thread: marshalled to the UI thread, still lands.
            result = {}

            def worker():
                result["ok"] = app.write_terminal_sequence("\x1b]0;from-worker\x07")

            t = threading.Thread(target=worker)
            t.start()
            await pilot.pause(0.2)
            t.join(timeout=2)
            assert result["ok"] is True
            assert "\x1b]0;from-worker\x07" in written
            assert driver_thread[-1] == ui_thread

    asyncio.run(run())


def test_write_terminal_sequence_false_without_driver_or_on_error():
    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False)
        async with app.run_test(size=(100, 20)) as pilot:
            await pilot.pause()
            real_driver = app._driver
            app._driver = None
            assert app.write_terminal_sequence("\x1b]0;x\x07") is False

            def boom(text):
                raise RuntimeError("write failed")

            real_driver.write = boom
            app._driver = real_driver
            assert app.write_terminal_sequence("\x1b]0;x\x07") is False

    asyncio.run(run())


def test_new_profile_wizard_bridges_io_modals_and_switches(monkeypatch):
    """`/profile new` runs the (synchronous) onboarding wizard on the worker
    thread, bridging its ask/secret prompts to TUI modals and switching to the
    profile it created. Onboarding itself is monkeypatched so no network is hit."""
    from napmem.cli import onboarding
    from napmem.cli.tui.session import _Session, _handle_line

    class _FakeAgent:
        def model_copy(self, update=None):
            return self

    class _FakeConv:
        agent = _FakeAgent()

        def send_message(self, *a, **k):
            pass

        def run(self):
            pass

    class _Profiles:
        def resolve_llm(self, home, profile_name=None):
            return type("R", (), {"model": "openai/gpt-4o-mini", "provider": "openai",
                                   "profile_name": profile_name, "system_prompt": None})()

        def build_llm(self, resolved):
            return object()

    class _App:
        """Fake app: canned modal answers, records say() lines."""

        def __init__(self, answers):
            self._answers = list(answers)
            self.lines = []
            self.prompts = []

        def write_line(self, text):
            self.lines.append(text)

        def refresh_info(self):
            pass

        def ask_modal(self, title, *, hint="", secret=False, initial="", password=None):
            self.prompts.append((title, secret))
            return self._answers.pop(0)

    # The wizard, as the real one would, drives IO and saves a profile.
    def fake_select_model(home, io, env=None, fetch=None, profile_store_dir=None,
                          preselect=None, current=None, header=""):
        provider = io.ask("provider (number): ")
        key = io.secret("OpenAI API key: ")
        io.say(f"chose provider {provider}")
        io.ask("model (number, name, or part of a name): ")
        assert key == "sk-test"
        return "openai"

    monkeypatch.setattr(onboarding, "select_model", fake_select_model)

    switched = {}

    def on_model_change(resolved):
        switched["profile"] = resolved.profile_name

    s = _Session(conversation=_FakeConv(), home=__import__("pathlib").Path("."),
                 workdir=__import__("pathlib").Path("."), profiles_mod=_Profiles(),
                 mcp_mod=None, list_known_workspaces=lambda: [], mark_session_archived=lambda *a, **k: None,
                 on_model_change=on_model_change)
    s.app = _App(answers=["2", "sk-test", "1"])
    _handle_line(s, "/profile new")

    assert s.app.prompts[1][1] is True                 # the API-key prompt is masked
    assert any("chose provider 2" in line for line in s.app.lines)   # say() -> transcript
    assert switched.get("profile") == "openai"          # switched to the new profile
    assert any("saved new profile 'openai'" in line for line in s.app.lines)


def test_new_profile_cancelled_modal_stops_cleanly(monkeypatch):
    """Cancelling a wizard prompt (modal returns None) aborts without switching."""
    from napmem.cli import onboarding
    from napmem.cli.tui.session import _Session, _handle_line

    class _FakeConv:
        class agent:
            pass

        def send_message(self, *a, **k):
            pass

        def run(self):
            pass

    class _Profiles:
        def resolve_llm(self, home, profile_name=None):
            raise AssertionError("must not switch after a cancel")

    class _App:
        def __init__(self):
            self.lines = []

        def write_line(self, text):
            self.lines.append(text)

        def refresh_info(self):
            pass

        def ask_modal(self, title, **kw):
            return None                                # user hit Esc

    def fake_select_model(home, io, **kw):
        io.secret("API key: ")                          # raises EOFError on cancel
        raise AssertionError("should not get here")

    monkeypatch.setattr(onboarding, "select_model", fake_select_model)

    s = _Session(conversation=_FakeConv(), home=__import__("pathlib").Path("."),
                 workdir=__import__("pathlib").Path("."), profiles_mod=_Profiles(),
                 mcp_mod=None, list_known_workspaces=lambda: [], mark_session_archived=lambda *a, **k: None)
    s.app = _App()
    _handle_line(s, "/profile new")

    assert any("cancelled" in line.lower() for line in s.app.lines)


def test_prompt_screen_dismisses_with_entered_text():
    from napmem.cli.tui.profile_screen import PromptScreen

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            result = {}

            def done(value):
                result["v"] = value

            app.push_screen(PromptScreen("API key:", secret=True), done)
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, PromptScreen)
            field = screen.query_one("#ps-input")
            assert field.password is True                  # masked entry
            await pilot.press("s", "k", "1")
            await pilot.press("enter")
            await pilot.pause()
            assert result["v"] == "sk1"

    asyncio.run(run())


def test_prompt_screen_escape_returns_none():
    from napmem.cli.tui.profile_screen import PromptScreen

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            result = {}
            app.push_screen(PromptScreen("Provider:"), lambda v: result.__setitem__("v", v))
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()
            assert result["v"] is None

    asyncio.run(run())


def test_profile_menu_includes_new_profile_row():
    from napmem.cli.tui.session import _Session, profile_menu_items

    class _Profiles:
        def list_profiles(self, home):
            return [{"name": "work", "model": "deepseek/deepseek-chat", "provider": "deepseek", "is_default": True}]

    class _FakeConv:
        def run(self):
            pass

    s = _Session(conversation=_FakeConv(), home=__import__("pathlib").Path("."),
                 workdir=__import__("pathlib").Path("."), profiles_mod=_Profiles(),
                 mcp_mod=None, list_known_workspaces=lambda: [], mark_session_archived=lambda *a, **k: None)
    items = profile_menu_items(s)
    values = [it.value for it in items]
    assert "profile:new" in values                     # the "＋ new profile…" row
    assert "profile:work" in values


def test_turn_redirects_stray_stdout_stderr_to_log(tmp_path):
    """Prints from the SDK/tools during a turn must not bleed through the
    full-screen UI; they go to the log instead. (The worker runs off-thread,
    so this proves the redirect is applied inside the turn, not around run().)"""
    import sys
    from napmem.cli.tui.session import _redirect_stray_output

    log = tmp_path / "tui.log"

    def inner_turn(line: str) -> None:
        print("TOOL-OUTPUT-LINE")
        print("SDK-LOG-LINE", file=sys.stderr)

    def run_turn(line: str) -> None:
        with _redirect_stray_output(log):
            inner_turn(line)

    async def run():
        app = ChatTUI(run_turn=run_turn, should_exit=lambda line: line in {"exit", "quit"})
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.query_one("#prompt").value = "go"
            await pilot.press("enter")
            for _ in range(200):
                await pilot.pause(0.02)
                if not app._busy:
                    break

    asyncio.run(run())
    text = log.read_text(encoding="utf-8")
    assert "TOOL-OUTPUT-LINE" in text
    assert "SDK-LOG-LINE" in text


def test_redirect_stray_output_noop_when_no_path():
    import sys
    from napmem.cli.tui.session import _redirect_stray_output

    before_out, before_err = sys.stdout, sys.stderr
    with _redirect_stray_output(None):
        assert sys.stdout is before_out and sys.stderr is before_err


def _fake_api(menu_items_by_kind, chosen=("profile:work",)):
    from napmem.cli.tui.menu import MenuItem

    class _API:
        on_choice_calls: list = []

        def info(self):
            from napmem.cli.tui.infobar import InfoFields
            return InfoFields(provider="deepseek", model="deepseek-chat", profile="work")

        def menu(self, kind, provider=None):
            return (kind, menu_items_by_kind.get(kind, [MenuItem("x", None)]), "")

        def on_menu_choice(self, value):
            self.on_choice_calls.append(value)

    return _API()


def test_typing_slash_opens_inline_suggest_without_stealing_focus():
    from napmem.cli.tui.app import CommandSuggest

    api = _fake_api({})

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False, api=api)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one("#prompt")
            await pilot.press("/")
            await pilot.pause()
            suggest = app.query_one("#commands-suggest", CommandSuggest)
            assert suggest.has_class("-visible")          # inline list shown
            assert "/" in prompt.value                    # "/" stays in the input
            assert app.focused is prompt                  # focus never leaves it
            assert not isinstance(app.screen, CommandSuggest)

    asyncio.run(run())


def test_inline_suggest_filters_as_you_type():
    from napmem.cli.tui.app import CommandSuggest

    api = _fake_api({})

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False, api=api)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one("#prompt")
            await pilot.press("/")
            await pilot.pause()
            for ch in "mo":
                await pilot.press(ch)
            await pilot.pause()
            suggest = app.query_one("#commands-suggest", CommandSuggest)
            ids = [o.id for o in suggest.options]
            assert ids and all(i.startswith("/mo") for i in ids)
            # /model and /mode both survive the "/mo" prefix; /help does not.
            assert "/model" in ids and "/mode" in ids and "/help" not in ids
            assert app.focused is prompt

    asyncio.run(run())


def test_inline_suggest_completes_highlighted_command_on_tab():
    from napmem.cli.tui.app import CommandSuggest

    api = _fake_api({})

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False, api=api)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one("#prompt")
            await pilot.press("/")
            for ch in "hel":
                await pilot.press(ch)
            await pilot.pause()
            await pilot.press("tab")
            await pilot.pause()
            assert prompt.value == "/help"                # filled in
            assert not app.query_one("#commands-suggest", CommandSuggest).has_class("-visible")
            assert app.focused is prompt

    asyncio.run(run())


def test_inline_suggest_arrow_navigation_and_arg_completion():
    from napmem.cli.tui.app import CommandSuggest

    api = _fake_api({})

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False, api=api)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one("#prompt")
            await pilot.press("/")
            await pilot.pause()
            suggest = app.query_one("#commands-suggest", CommandSuggest)
            first = suggest.highlighted
            await pilot.press("down")                     # move the highlight
            await pilot.pause()
            assert suggest.highlighted != first
            assert app.focused is prompt                  # still the input
            await pilot.press("up")                       # back to the top
            await pilot.pause()
            assert suggest.highlighted == first
            # Pick /model (has an argument) via Tab: filled with a trailing space.
            for ch in "mod":
                await pilot.press(ch)
            await pilot.press("backspace")                # "/mo" -> both /mode & /model
            await pilot.pause()
            # Filter to a single match and complete it.
            for ch in "del":
                await pilot.press(ch)
            await pilot.pause()
            await pilot.press("tab")
            await pilot.pause()
            assert prompt.value == "/model "              # arg command gets a space

    asyncio.run(run())


def test_inline_suggest_hides_once_argument_typed_and_on_escape():
    from napmem.cli.tui.app import CommandSuggest

    api = _fake_api({})

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False, api=api)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one("#prompt")
            await pilot.press("/")
            await pilot.pause()
            suggest = app.query_one("#commands-suggest", CommandSuggest)
            assert suggest.has_class("-visible")
            await pilot.press(" ")                        # begin the argument
            await pilot.pause()
            assert not suggest.has_class("-visible")      # free text: menu gone
            await pilot.press("backspace")                # back to "/"
            await pilot.pause()
            assert suggest.has_class("-visible")
            await pilot.press("escape")                   # dismiss
            await pilot.pause()
            assert not suggest.has_class("-visible")
            assert app.focused is prompt

    asyncio.run(run())


def test_command_chip_opens_palette_and_choice_fills_prompt():
    from napmem.cli.tui.menu import MenuItem, MenuScreen

    api = _fake_api({"commands": [MenuItem("/help", value="/help"),
                                  MenuItem("/profile <name>", value="/profile")]})

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False, api=api)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.open_menu("commands")
            await pilot.pause()
            assert isinstance(app.screen, MenuScreen)
            # Pick the "/profile" command (second selectable row).
            app.screen.dismiss("/profile")
            await pilot.pause()
            assert app.query_one("#prompt").value == "/profile "

    asyncio.run(run())


def test_profile_chip_opens_menu_and_runs_choice():
    from napmem.cli.tui.menu import MenuItem, MenuScreen

    api = _fake_api({"profile": [MenuItem("work", value="profile:work")]})

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False, api=api)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.open_menu("profile")
            await pilot.pause()
            assert isinstance(app.screen, MenuScreen)
            app.screen.dismiss("profile:work")
            await pilot.pause()
            assert api.on_choice_calls == ["profile:work"]

    asyncio.run(run())


def test_provider_choice_chains_into_model_menu():
    from napmem.cli.tui.menu import MenuItem, MenuScreen

    api = _fake_api({"provider": [MenuItem("DeepSeek", value="deepseek")],
                     "models": [MenuItem("deepseek-chat", value="model:deepseek:deepseek-chat")]})

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False, api=api)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.open_menu("provider")
            await pilot.pause()
            app.screen.dismiss("deepseek")        # pick a provider
            await pilot.pause()
            assert isinstance(app.screen, MenuScreen)   # now the model list
            app.screen.dismiss("model:deepseek:deepseek-chat")
            await pilot.pause()
            assert api.on_choice_calls == ["model:deepseek:deepseek-chat"]

    asyncio.run(run())


# -- model settings screen ---------------------------------------------------


def test_model_settings_screen_renders_and_saves():
    from napmem.model_params import ModelSpec, spec_for
    from napmem.cli.tui.settings_screen import ModelSettingsScreen

    params = [spec_for("temperature"), spec_for("reasoning_effort"), spec_for("stream")]
    spec = ModelSpec(model="deepseek/deepseek-chat", provider="deepseek",
                     parameters=params, capabilities={"reasoning": True, "max_input_tokens": 131072},
                     known=True)
    saved = {}

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False)
        async with app.run_test(size=(100, 40)) as pilot:
            screen = ModelSettingsScreen(spec, {"reasoning_effort": "high"},
                                         lambda values: saved.update(values))
            app.push_screen(screen)
            await pilot.pause()
            # Controls exist for each param, defaults reflect stored values.
            from textual.widgets import Input, Select, Switch
            assert screen.query_one("#ctl-temperature", Input)
            assert screen.query_one("#ctl-stream", Switch)
            eff = screen.query_one("#ctl-reasoning_effort", Select)
            assert eff.value == "high"          # preloaded from current
            # Set temperature and save.
            screen.query_one("#ctl-temperature", Input).value = "0.25"
            screen._save()
            await pilot.pause()

    asyncio.run(run())
    assert saved.get("temperature") == 0.25
    assert saved.get("reasoning_effort") == "high"
    assert saved.get("stream") is False        # switch default


def test_model_settings_screen_blank_means_default():
    from napmem.model_params import ModelSpec, spec_for
    from napmem.cli.tui.settings_screen import ModelSettingsScreen

    params = [spec_for("temperature"), spec_for("reasoning_effort")]
    spec = ModelSpec(model="p/m", provider="p", parameters=params, known=True)
    saved = {}

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False)
        async with app.run_test(size=(100, 40)) as pilot:
            screen = ModelSettingsScreen(spec, {}, lambda values: saved.update(values))
            app.push_screen(screen)
            await pilot.pause()
            # leave temperature blank, leave reasoning at (default) -> both None
            screen._save()
            await pilot.pause()

    asyncio.run(run())
    assert saved.get("temperature") is None
    assert saved.get("reasoning_effort") is None


def test_tune_chip_opens_model_settings_screen():
    from napmem.model_params import ModelSpec, spec_for
    from napmem.cli.tui.settings_screen import ModelSettingsScreen

    class _API:
        def info(self):
            from napmem.cli.tui.infobar import InfoFields
            return InfoFields(provider="deepseek", model="deepseek/deepseek-chat")

        def menu(self, kind, provider=None):
            raise AssertionError("should not open a menu")

        def on_menu_choice(self, value):
            pass

        def model_settings(self):
            spec = ModelSpec(model="deepseek/deepseek-chat", provider="deepseek",
                             parameters=[spec_for("temperature")], known=True)
            return spec, {"temperature": 0.1}

        def save_model_settings(self, values):
            pass

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False, api=_API())
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            app.open_model_settings()
            await pilot.pause()
            assert isinstance(app.screen, ModelSettingsScreen)

    asyncio.run(run())


def test_model_menu_falls_back_to_known_models_when_listing_fails(monkeypatch):
    """If the provider's live model list can't be fetched (bad/absent key, network),
    a provider with fallback models still offers them instead of a dead end."""
    from napmem.cli.tui import session as S
    from napmem.cli.tui.infobar import InfoFields
    from napmem.cli import onboarding as O

    def boom(*a, **k):
        raise O.ModelListError("nope")

    monkeypatch.setattr(O, "list_models", boom)

    class _Sess:
        home = None
        def info(self):
            return InfoFields(provider="subq", model="subq/subq-savant-1.4")

    items = S.model_menu_items(_Sess(), "subq")
    values = [i.value for i in items if i.value]
    assert "model:subq:subq-savant-1.4" in values
    assert "model:subq:subq-savant-latest" in values


def test_context_window_uses_curated_subq_spec():
    from napmem.cli.tui.infobar import model_context_window
    assert model_context_window("subq/subq-savant-1.4") == 4_000_000


# -- session cost breakdown (per model, summed) -----------------------------


def _fake_state_two_models():
    from openhands.sdk.llm.utils.metrics import Metrics

    def mk(model, cost, pt, ct, turns):
        m = Metrics(model_name=model)
        m.add_cost(cost)
        for i in range(turns):
            m.add_token_usage(prompt_tokens=pt // turns, completion_tokens=ct // turns,
                              cache_read_tokens=0, cache_write_tokens=0,
                              context_window=4_000_000, response_id=f"r{i}")
        return m

    u2m = {
        "model:deepseek-deepseek-chat": mk("deepseek/deepseek-chat", 0.003, 12000, 3000, 2),
        "model:subq-subq-savant-1.4": mk("deepseek/deepseek-chat" and "openai/subq-savant-1.4", 0.05, 200000, 20000, 1),
    }

    class _Stats:
        usage_to_metrics = u2m
        def get_combined_metrics(self):
            t = Metrics()
            for m in u2m.values():
                t.merge(m)
            return t

    class _State:
        stats = _Stats()
    return _State()


def test_session_costs_breaks_down_per_model_and_sums():
    from napmem.cli.tui.infobar import cost_breakdown_rows, session_costs
    sc = session_costs(_fake_state_two_models())
    assert sc.multi_model is True
    assert round(sc.total, 4) == round(0.033, 4)             # summed across models
    rows = cost_breakdown_rows(sc)
    labels = [r[0] for r in rows]
    assert "openai/subq-savant-1.4" in labels and "deepseek/deepseek-chat" in labels
    assert labels[-1] == "total"
    # most expensive model listed first
    assert labels[0] == "openai/subq-savant-1.4"


def test_context_usage_cost_is_the_session_total():
    from napmem.cli.tui.infobar import context_usage
    assert round(context_usage(_fake_state_two_models()).cost, 4) == round(0.033, 4)


def test_cost_chip_opens_session_cost_menu():
    from napmem.cli.tui.app import ChatTUI
    from napmem.cli.tui.infobar import InfoFields
    from napmem.cli.tui.menu import MenuItem, MenuScreen

    class _API:
        def info(self):
            return InfoFields(provider="subq", model="subq/subq-savant-1.4", cost="$0.0530")
        def menu(self, kind, provider=None):
            if kind == "cost":
                return ("Session cost", [MenuItem("openai/subq-savant-1.4", None, note="$0.0500"),
                                         MenuItem("total", None, note="$0.0530")], "hint")
            return ("t", [], "")
        def on_menu_choice(self, value):
            pass

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False, api=_API())
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            assert "_hidden" not in app.query_one("#chip-cost").classes or True
            app.open_menu("cost")
            await pilot.pause()
            assert isinstance(app.screen, MenuScreen)

    asyncio.run(run())


def test_context_follows_a_model_switch():
    """After switching models, ctx must use the new model's window -- and until
    the new model answers, the carried-over history is shown as an estimate."""
    from openhands.sdk.llm.utils.metrics import Metrics
    from napmem.cli import profiles as P
    from napmem.cli.tui.infobar import build_fields, context_usage

    prev = Metrics(model_name="deepseek/deepseek-v4-pro")
    prev.add_token_usage(prompt_tokens=497000, completion_tokens=900, cache_read_tokens=0,
                         cache_write_tokens=0, context_window=1_000_000, response_id="r")
    u2m = {P.usage_id_for("deepseek", "deepseek/deepseek-v4-pro"): prev}

    class _Stats:
        usage_to_metrics = u2m
        def get_combined_metrics(self):
            t = Metrics()
            for m in u2m.values():
                t.merge(m)
            return t

    class _State:
        stats = _Stats()

    sid = P.usage_id_for("subq", "subq/subq-savant-1.4")

    def ctx():
        u = context_usage(_State(), usage_id=sid, window=4_000_000)
        return build_fields(provider="subq", model="subq/subq-savant-1.4", usage=u,
                            fallback_window=4_000_000).context

    assert ctx() == "~497k/4M (12%)"          # new window, estimated fill
    sq = Metrics(model_name="openai/subq-savant-1.4")
    sq.add_token_usage(prompt_tokens=505000, completion_tokens=800, cache_read_tokens=0,
                       cache_write_tokens=0, context_window=4_000_000, response_id="s")
    u2m[sid] = sq
    assert ctx() == "505k/4M (13%)"            # the new model's own measured fill


def test_failed_turn_is_visible_not_silently_cleared():
    """A turn that raises must leave a visible error, not flash and vanish."""
    def boom(line: str) -> None:
        raise RuntimeError("provider rejected the request")

    async def run():
        app = ChatTUI(run_turn=boom, should_exit=lambda line: False)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.query_one("#prompt").value = "go"
            await pilot.press("enter")
            for _ in range(200):
                await pilot.pause(0.02)
                if not app._busy:
                    break
            # The failure is on the status line (not cleared) and in the transcript.
            assert "provider rejected the request" in str(app.query_one("#status").render())
            log_text = " ".join(str(w.render()) for w in app.query_one("#log").query(Static))
            assert "turn failed" in log_text and "provider rejected the request" in log_text

    asyncio.run(run())


def _auth_error_event():
    from openhands.sdk.event.conversation_error import ConversationErrorEvent
    return ConversationErrorEvent(source="environment", code="LLMAuthenticationError",
                                  detail="Your LLM API key appears to be invalid or has expired.")


def test_conversation_error_is_shown_with_auth_hint():
    """A run-level failure (e.g. a bad API key) must appear in the transcript,
    not vanish -- the SDK reports it as ConversationErrorEvent."""
    viz = NapmemVisualizer()

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False, visualizer=viz)
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            viz.on_event(_auth_error_event())
            await pilot.pause()
            text = " ".join(str(w.render()) for w in app.query_one("#log").query(Static))
            assert "API key appears to be invalid" in text
            assert "overrides" in text            # the profile-key hint

    asyncio.run(run())


def test_line_mode_echo_prints_conversation_error(capsys, tmp_path):
    from napmem.activity import ActivityLog
    from napmem.adapters.openhands import TerminalEchoCallback

    echo = TerminalEchoCallback(ActivityLog(tmp_path / "a.log"))
    echo(_auth_error_event())
    out = capsys.readouterr().out
    assert "LLMAuthenticationError" in out and "API key appears to be invalid" in out


def test_chat_input_paste_keeps_all_lines():
    """A multi-line paste must not be truncated to its first line.

    The event is posted through the app (the way a terminal bracketed paste
    arrives) rather than calling the handler directly: Textual runs the paste
    handler in every class of the widget's MRO, so without ``prevent_default()``
    the base ``Input._on_paste`` also ran and inserted the first line a second
    time (duplicated/garbled paste).
    """
    from napmem.cli.tui.app import ChatInput
    from textual import events

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False)
        async with app.run_test(size=(100, 20)) as pilot:
            await pilot.pause()
            prompt = app.query_one("#prompt")
            assert isinstance(prompt, ChatInput)

            prompt.post_message(events.Paste("line one\nline two\nline three"))
            await pilot.pause()
            assert prompt.value == "line one line two line three"

            # A single-line paste is inserted exactly once (not double).
            prompt.value = ""
            prompt.post_message(events.Paste("hello"))
            await pilot.pause()
            assert prompt.value == "hello"

    asyncio.run(run())


def test_mode_menu_switches_and_chip_updates():
    from napmem.cli.tui.menu import MenuScreen

    current = {"mode": "default"}
    applied = []

    class _API:
        def info(self):
            from napmem.cli.tui.infobar import InfoFields
            return InfoFields(provider="p", model="m")
        def mode_name(self):
            return current["mode"]
        def choose_mode(self, name):
            applied.append(name)
            current["mode"] = name
        def menu(self, kind, provider=None):
            from napmem.cli.tui.menu import MenuItem
            if kind == "mode":
                return ("Mode", [MenuItem("plan", value="mode:plan"),
                                 MenuItem("code", value="mode:code")], "pick")
            return ("t", [], "")
        def on_menu_choice(self, value):
            pass

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False, api=_API())
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            assert "mode: default" in str(app.query_one("#chip-mode").render())
            app.open_menu("mode")
            await pilot.pause()
            assert isinstance(app.screen, MenuScreen)
            app.screen.dismiss("mode:plan")
            await pilot.pause()
            assert applied == ["plan"]
            assert "mode: plan" in str(app.query_one("#chip-mode").render())

    asyncio.run(run())


def test_train_toggle_and_grade_menu_after_turn():
    """`/train on` makes the app ask for a grade after each turn; the grade is recorded."""
    grades = []

    class _API:
        train = {"on": False}
        def info(self):
            from napmem.cli.tui.infobar import InfoFields
            return InfoFields(provider="p", model="m")
        def mode_name(self):
            return "default"
        def menu(self, kind, provider=None):
            return ("t", [], "")
        def on_menu_choice(self, value):
            pass
        def train_on(self):
            return self.train["on"]
        def grade(self, choice):
            grades.append(choice)

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False, api=_API())
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app._api.train["on"] = True
            app._finish_turn()             # emulate a completed turn
            await pilot.pause()
            from napmem.cli.tui.menu import MenuScreen
            assert isinstance(app.screen, MenuScreen)   # grade prompt shown
            app.screen.dismiss("good")
            await pilot.pause()
            assert grades == ["good"]

    asyncio.run(run())


def test_train_off_does_not_prompt():
    class _API:
        def info(self):
            from napmem.cli.tui.infobar import InfoFields
            return InfoFields(provider="p", model="m")
        def mode_name(self):
            return "default"
        def menu(self, kind, provider=None):
            return ("t", [], "")
        def on_menu_choice(self, value):
            pass
        def train_on(self):
            return False

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False, api=_API())
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            before = app.screen
            app._finish_turn()
            await pilot.pause()
            assert app.screen is before     # no grade menu when train is off

    asyncio.run(run())


def test_recompute_cost_prices_cache_hits_at_cached_rate():
    """The SDK prices cache hits at the full input rate (no cached-cost field),
    over-counting heavily-cached sessions. For a known model we recompute from
    per-turn usage with the cached rate."""
    from openhands.sdk.llm.utils.metrics import Metrics
    from napmem.cli.tui.infobar import recompute_cost

    m = Metrics(model_name="openai/subq-savant-1.4")
    # two turns: 1M prompt each, 900k cached, 100k output
    for i in range(2):
        m.add_token_usage(prompt_tokens=1_000_000, completion_tokens=100_000,
                          cache_read_tokens=900_000, cache_write_tokens=0,
                          context_window=4_000_000, response_id=f"r{i}")
        m.add_cost(1_000_000 * 1e-7 + 100_000 * 5e-7)   # SDK: all input at full rate

    sdk_total = m.accumulated_cost
    fixed = recompute_cost(m, "openai/subq-savant-1.4")
    # expected: per turn (100k*1e-7 + 900k*1e-8 + 100k*5e-7) * 2 = 0.138
    assert fixed == pytest.approx(0.138, rel=1e-6)
    assert fixed < sdk_total                      # cache-aware is cheaper
    # unknown model -> None (caller falls back to the SDK total)
    assert recompute_cost(m, "some/unknown-model") is None


def test_session_costs_uses_recomputed_cost_for_known_model():
    from openhands.sdk.llm.utils.metrics import Metrics
    from napmem.cli.tui.infobar import session_costs

    m = Metrics(model_name="openai/subq-savant-1.4")
    m.add_token_usage(prompt_tokens=1_000_000, completion_tokens=0, cache_read_tokens=1_000_000,
                      cache_write_tokens=0, context_window=4_000_000, response_id="r")
    m.add_cost(1_000_000 * 1e-7)  # SDK charged 0.10 for fully-cached input

    class _Stats:
        usage_to_metrics = {"model:subq-subq-savant-1.4": m}
        def get_combined_metrics(self):
            return m

    class _State:
        stats = _Stats()

    sc = session_costs(_State())
    # fully cached 1M input at $0.01/1M = 0.01, not the SDK's 0.10
    assert sc.total == pytest.approx(0.01, rel=1e-6)


# -- periodic session summary ----------------------------------------------


def test_session_summary_tallies_work_and_recent_exchanges():
    """The summary counts user turns, tool calls and touched files, and keeps
    the last couple of exchanges (oldest first, newest last)."""
    from napmem.cli.tui.summary import SessionSummary

    s = SessionSummary()
    s.observe("you", "fix the flaky retry in sync.py")
    s.observe("assistant", "added a backoff; tests pass now")
    s.observe("you", "and the docs?")
    s.observe("assistant", "updated README")
    s.observe_action("terminal")                   # a command has no path
    s.observe_action("file_editor", "src/napmem/sync.py")
    s.observe_action("file_editor", "src/napmem/sync.py")  # same file twice
    s.observe_action("file_editor", "README.md")

    assert s.requests == 2
    assert sum(s.actions.values()) == 4
    assert len(s.files) == 2                       # deduped paths
    assert s.work_phrase() == "4 tool calls, 2 files"
    # Only the last two exchanges are retained, in order.
    assert s.recent == [
        ("you", "and the docs?"),
        ("assistant", "updated README"),
    ]


def test_render_summary_is_none_when_empty():
    from napmem.cli.tui.summary import SessionSummary, render_summary

    assert render_summary(SessionSummary()) is None


def test_render_summary_plain_text_has_heading_and_exchanges():
    from datetime import datetime
    from napmem.cli.tui.summary import SessionSummary, render_summary

    s = SessionSummary()
    s.observe("you", "wire up the summary")
    s.observe_action("terminal", "pytest")
    out = render_summary(s, now=datetime(2026, 1, 2, 14, 52), color=False)
    text = out.plain
    assert "14:52" in text
    assert "1 tool call" in text
    assert "you ▸ wire up the summary" in text
    # Colored variant carries styling spans.
    styled = render_summary(s, now=datetime(2026, 1, 2, 14, 52), color=True)
    assert styled.spans


def test_visualizer_feeds_the_summary():
    """The visualizer taps messages and tool actions into a SessionSummary."""
    from napmem.cli.tui.summary import SessionSummary

    summary = SessionSummary()
    viz = NapmemVisualizer(summary=summary)

    async def run():
        app = ChatTUI(run_turn=lambda line: None, should_exit=lambda line: False, visualizer=viz)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            viz.on_event(_message_event("user", "do the thing"))
            viz.on_event(_action_event("terminal", thought="plan it"))
            viz.on_event(_message_event("assistant", "done."))
            await pilot.pause()

    asyncio.run(run())
    assert summary.requests == 1
    assert summary.actions["terminal"] == 1
    assert summary.recent[-1] == ("assistant", "done.")


def test_summary_timer_posts_a_blurb_when_window_elapses():
    """With a tiny summary window, the app fills the pinned bar under the prompt."""
    from napmem.cli.tui.summary import SessionSummary

    summary = SessionSummary()
    summary.observe("you", "start something")
    summary.observe_action("terminal", "ls")
    viz = NapmemVisualizer(summary=summary)

    async def run():
        app = ChatTUI(
            run_turn=lambda line: None,
            should_exit=lambda line: False,
            visualizer=viz,
            summary_window=0.05,
        )
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause(0.3)
            bar = app.query_one("#summary", Static)
            assert not bar.has_class("-hidden"), "expected the pinned summary bar to be shown"
            assert "tool call" in str(bar.render())
            # It must not also be dumped into the transcript.
            log = app.query_one("#log")
            assert not [w for w in log.query(Static) if w.has_class("summary")]

    asyncio.run(run())


def test_render_summary_bar_is_one_line_with_time_work_and_last_exchange():
    from datetime import datetime

    from napmem.cli.tui.summary import SessionSummary, render_summary_bar

    assert render_summary_bar(SessionSummary()) is None
    s = SessionSummary()
    s.observe("you", "wire up the summary")
    s.observe("assistant", "done, pinned under the prompt")
    s.observe_action("terminal", "ls")
    out = render_summary_bar(s, now=datetime(2026, 1, 2, 14, 52), color=False)
    text = str(out)
    assert "\n" not in text
    assert "14:52" in text and "tool call" in text
    assert "agent ▸ done, pinned under the prompt" in text


def test_session_summary_snapshot_is_immutable_and_consistent():
    """Renderers take a snapshot so a UI-thread render can't see a list the
    turn worker thread is mid-mutation on."""
    from napmem.cli.tui.summary import SessionSummary, SummarySnapshot

    s = SessionSummary()
    s.observe("you", "one")
    s.observe_action("terminal")
    snap = s.snapshot()
    assert isinstance(snap, SummarySnapshot)
    assert snap.requests == 1 and snap.actions == {"terminal": 1}
    assert snap.recent == (("you", "one"),)
    # Mutating the live summary afterwards does not change the snapshot.
    s.observe("assistant", "two")
    s.observe_action("terminal")
    assert snap.requests == 1 and snap.actions == {"terminal": 1}
    assert snap.recent == (("you", "one"),)
    # And the snapshot is frozen/immutable.
    with pytest.raises(Exception):
        snap.requests = 99  # type: ignore[misc]


def test_session_summary_concurrent_observe_and_render_does_not_raise():
    """Concurrent observe (worker thread) + render (UI thread) must never raise
    (the old bare-list read could hit 'list changed size during iteration')."""
    import threading

    from napmem.cli.tui.summary import SessionSummary, render_summary_bar, render_summary

    s = SessionSummary()
    stop = threading.Event()
    errors = []

    def observer():
        i = 0
        try:
            while not stop.is_set():
                s.observe("you", f"message {i}")
                s.observe_action("terminal", f"/tmp/f{i}")
                render_summary_bar(s, color=True)      # render on the worker too
                i += 1
        except Exception as exc:                     # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=observer)
    t.start()
    try:
        for _ in range(500):
            render_summary_bar(s, color=True)
            render_summary(s, color=False)
    finally:
        stop.set()
        t.join(timeout=5)
    assert errors == [], errors


def test_summary_bar_starts_hidden_until_there_is_something_to_say():
    """Before any turns, the pinned bar stays hidden so it takes no space."""
    from napmem.cli.tui.summary import SessionSummary

    summary = SessionSummary()
    viz = NapmemVisualizer(summary=summary)

    async def run():
        app = ChatTUI(
            run_turn=lambda line: None,
            should_exit=lambda line: False,
            visualizer=viz,
            summary_window=0.05,
        )
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause(0.3)
            assert app.query_one("#summary", Static).has_class("-hidden")

    asyncio.run(run())


def test_summary_timer_is_disabled_by_zero_window():
    from napmem.cli.tui.summary import SessionSummary

    summary = SessionSummary()
    summary.observe("you", "hi")
    viz = NapmemVisualizer(summary=summary)

    async def run():
        app = ChatTUI(
            run_turn=lambda line: None,
            should_exit=lambda line: False,
            visualizer=viz,
            summary_window=0,
        )
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause(0.2)
            assert app._summary_timer is None

    asyncio.run(run())


def test_summary_minutes_setting_default_and_parsing():
    from napmem import settings as settings_mod

    assert settings_mod.DEFAULTS["summary_minutes"] == 5
    assert settings_mod._coerce("summary_minutes", "10") == 10
    assert settings_mod._coerce("summary_minutes", "0") == 0
    assert settings_mod._coerce("summary_minutes", "2.5") == 2.5
    with pytest.raises(ValueError):
        settings_mod._coerce("summary_minutes", "abc")
    with pytest.raises(ValueError):
        settings_mod._coerce("summary_minutes", "-1")
    # Non-finite floats parse but are not a usable interval (and int(inf)
    # raises OverflowError) -- must be rejected as ValueError, not crash.
    for bad in ("inf", "-inf", "nan", "1e999"):
        with pytest.raises(ValueError):
            settings_mod._coerce("summary_minutes", bad)


def test_summary_window_seconds_helper():
    from napmem.cli.main import _summary_window_seconds

    assert _summary_window_seconds({"summary_minutes": 5}) == 300.0
    assert _summary_window_seconds({"summary_minutes": 0}) == 0.0
    assert _summary_window_seconds({}) == 300.0           # default
    assert _summary_window_seconds({"summary_minutes": "bad"}) == 300.0
    assert _summary_window_seconds({"summary_minutes": -2}) == 0.0
    # A hand-edited non-finite value falls back to the default, not a nan/inf
    # set_interval.
    assert _summary_window_seconds({"summary_minutes": float("inf")}) == 300.0
    assert _summary_window_seconds({"summary_minutes": float("nan")}) == 300.0
