from __future__ import annotations

import pytest

from napmem.cli import chat_input as CI


def names(text, profiles=lambda: []):
    return [c.text for c in CI.completions(text, profiles)]


def test_typing_a_slash_lists_every_command_with_descriptions():
    all_ = CI.completions("/")
    assert [c.text for c in all_] == [c.name for c in CI.CHAT_COMMANDS]
    assert all(c.meta and c.start_position == -1 for c in all_)
    assert any("rate the last answer" in c.meta for c in all_ if c.text == "/rate")


def test_prefixes_narrow_the_list_and_plain_text_gets_no_completions():
    assert names("/pro") == ["/profile", "/profiles"] and names("/r") == ["/rate", "/reject", "/rename"]
    assert names("/zzz") == [] and names("hello") == [] and names("") == [] and names("!ls") == []
    c = CI.completions("/co")[0]
    assert c.text == "/correct" and c.start_position == -3                       # replaces what was typed


def test_arguments_complete_for_profile_and_rate():
    profiles = lambda: ["fast", "deep", "fallback"]                               # noqa: E731
    assert names("/profile ", profiles) == ["fast", "deep", "fallback"]
    assert names("/profile f", profiles) == ["fast", "fallback"] and CI.completions("/profile f", profiles)[0].start_position == -1
    assert names("/rate ") == ["1", "2", "3", "4", "5"] and names("/rate 4") == ["4"]
    assert names("/good ") == [] and names("/rate 4 a note ") == []


def test_every_command_is_in_the_help_text_and_unique():
    text = CI.help_text()
    assert all(c.name in text for c in CI.CHAT_COMMANDS)
    assert len({c.name for c in CI.CHAT_COMMANDS}) == len(CI.CHAT_COMMANDS)
    assert "!<command>" in text and "exit | quit" in text
    assert CI.SIGNAL_COMMANDS <= {c.name for c in CI.CHAT_COMMANDS}


def test_reader_is_plain_input_when_not_interactive(monkeypatch):
    import builtins

    monkeypatch.setattr(builtins, "input", lambda prompt="": f"typed:{prompt}")
    read = CI.make_reader()                      # pytest's stdin/stdout are not TTYs
    assert read("> ") == "typed:> " and read("... ", complete=False) == "typed:... "


def test_the_prompt_toolkit_completer_wiring(monkeypatch):
    """With a TTY, the completer yields prompt_toolkit Completions built from the pure function."""
    pt = pytest.importorskip("prompt_toolkit")
    from prompt_toolkit.document import Document

    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    captured = {}

    class FakeSession:
        def __init__(self, completer=None, complete_while_typing=None, history=None):
            captured.update(completer=completer, cwt=complete_while_typing, history=history)

        def prompt(self, text, refresh_interval=None):
            captured["refresh"] = refresh_interval
            return "from-session"

    monkeypatch.setattr("prompt_toolkit.PromptSession", FakeSession)
    read = CI.make_reader(lambda: ["alpha"])
    assert read("> ") == "from-session" and captured["cwt"] is True
    from prompt_toolkit.history import InMemoryHistory

    assert isinstance(captured["history"], InMemoryHistory)                       # never a file
    comps = list(captured["completer"].get_completions(Document("/ra"), None))
    assert [c.text for c in comps] == ["/rate"] and comps[0].start_position == -3
    assert [c.text for c in captured["completer"].get_completions(Document("/profile a"), None)] == ["alpha"]


def test_a_terminal_prompt_toolkit_cannot_drive_degrades_to_plain_input(monkeypatch):
    pytest.importorskip("prompt_toolkit")
    import builtins

    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)

    class Broken:
        def __init__(self, **kw):
            raise RuntimeError("Found a non-Windows-console terminal")

    monkeypatch.setattr("prompt_toolkit.PromptSession", Broken)
    monkeypatch.setattr(builtins, "input", lambda prompt="": "plain")
    read = CI.make_reader()
    assert read("> ") == "plain" and read("> ") == "plain"                         # and it stays plain


def test_ctrl_d_and_ctrl_c_still_propagate(monkeypatch):
    pytest.importorskip("prompt_toolkit")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)

    class Quitting:
        def __init__(self, **kw):
            pass

        def prompt(self, text, refresh_interval=None):
            raise EOFError

    monkeypatch.setattr("prompt_toolkit.PromptSession", Quitting)
    with pytest.raises(EOFError):
        CI.make_reader()("> ")


def test_model_command_completes_provider_names_with_their_status():
    providers = lambda: [("deepseek", "key saved in profile 'd'"), ("openai", "needs a key"), ("ollama", "local")]    # noqa: E731
    got = CI.completions("/model ", providers=providers)
    assert [(c.text, c.meta) for c in got] == [("deepseek", "key saved in profile 'd'"), ("openai", "needs a key"), ("ollama", "local")]
    assert [c.text for c in CI.completions("/model o", providers=providers)] == ["openai", "ollama"]
    assert CI.completions("/model o", providers=providers)[0].start_position == -1
    assert "/model" in [c.text for c in CI.completions("/mo")] and CI.completions("/model x y", providers=providers) == []


# ── timestamped prompt ──────────────────────────────────────────────────────


def test_stamped_prompt_is_local_time_in_the_requested_format():
    import re
    from datetime import datetime

    p = CI.stamped_prompt(now=lambda: datetime(2026, 11, 18, 9, 5, 3))
    assert p() == "2026-11-18 09:05:03 > "                                       # zero padded, date then time
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d > ", CI.stamped_prompt()())
    ticks = iter([datetime(2026, 1, 2, 3, 4, 5), datetime(2026, 1, 2, 3, 4, 6)])
    q = CI.stamped_prompt(now=lambda: next(ticks))
    assert (q(), q()) == ("2026-01-02 03:04:05 > ", "2026-01-02 03:04:06 > ")    # re-evaluated every call, not frozen


def test_plain_reader_shows_the_time_the_prompt_appeared(monkeypatch):
    import builtins
    from datetime import datetime

    seen = []
    monkeypatch.setattr(builtins, "input", lambda prompt="": seen.append(prompt) or "x")
    read = CI.make_reader()
    read(CI.stamped_prompt(now=lambda: datetime(2026, 11, 18, 14, 52, 3)))
    read("... ", complete=False)                                                 # plain string prompts still work
    assert seen == ["2026-11-18 14:52:03 > ", "... "]


def test_terminal_reader_redraws_a_callable_prompt_every_second_but_not_a_plain_one(monkeypatch):
    pytest.importorskip("prompt_toolkit")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    seen = []

    class FakeSession:
        def __init__(self, **kw):
            pass

        def prompt(self, text, refresh_interval=None):
            seen.append((text, refresh_interval))
            return "ok"

    monkeypatch.setattr("prompt_toolkit.PromptSession", FakeSession)
    read = CI.make_reader()
    # An uncoloured callable prompt is passed through unchanged (live clock).
    stamp = CI.stamped_prompt(color=False)
    read(stamp)
    read("> ")
    assert seen[0] == (stamp, 1.0) and callable(seen[0][0])                      # the live clock
    assert seen[1] == ("> ", None)

    # A coloured callable prompt is wrapped so prompt_toolkit renders the ANSI
    # instead of printing escape codes; it is still redrawn every second.
    seen.clear()
    colored = CI.stamped_prompt(color=True)
    read(colored)
    text, interval = seen[0]
    assert interval == 1.0 and callable(text)
    rendered = str(text())
    assert "2026-" in rendered  # the stamp (ANSI-wrapped) is still what's drawn
