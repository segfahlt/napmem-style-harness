from __future__ import annotations

import io

from napmem.cli.termtitle import set_terminal_title, title_sequence


class _TTY(io.StringIO):
    def isatty(self) -> bool:
        return True


class _NotTTY(io.StringIO):
    def isatty(self) -> bool:
        return False


def test_writes_osc_title_sequence_to_a_tty(monkeypatch):
    monkeypatch.delenv("TERM", raising=False)
    out = _TTY()
    assert set_terminal_title("napmem work", stream=out) is True
    assert out.getvalue() == "\x1b]0;napmem work\x07"


def test_strips_control_chars_that_could_inject_escapes(monkeypatch):
    monkeypatch.delenv("TERM", raising=False)
    out = _TTY()
    assert set_terminal_title("bad\x07\x1b[31mtitle\x7f", stream=out) is True
    body = out.getvalue()[len("\x1b]0;"):-1]
    assert "\x07" not in body and "\x1b" not in body and "\x7f" not in body
    assert body == "bad[31mtitle"


def test_strips_c1_controls_too(monkeypatch):
    """C1 controls (U+0080-U+009F, e.g. ST U+009C) are stripped as well."""
    monkeypatch.delenv("TERM", raising=False)
    out = _TTY()
    assert set_terminal_title("a\x9cb\x85c\x80d", stream=out) is True
    body = out.getvalue()[len("\x1b]0;"):-1]
    assert body == "abcd"


def test_noop_when_stream_is_not_a_tty():
    out = _NotTTY()
    assert set_terminal_title("x", stream=out) is False
    assert out.getvalue() == ""


def test_noop_when_term_is_dumb(monkeypatch):
    monkeypatch.setenv("TERM", "dumb")
    out = _TTY()
    assert set_terminal_title("x", stream=out) is False
    assert out.getvalue() == ""


def test_empty_or_whitespace_title_is_a_noop(monkeypatch):
    monkeypatch.delenv("TERM", raising=False)
    out = _TTY()
    assert set_terminal_title("   ", stream=out) is False
    assert set_terminal_title("", stream=out) is False
    assert out.getvalue() == ""


def test_title_sequence_is_pure_and_empty_for_blocked_titles():
    assert title_sequence("alpha") == "\x1b]0;alpha\x07"
    assert title_sequence("  alpha  ") == "\x1b]0;alpha\x07"
    assert title_sequence("\x07\x1b\x7f") == ""              # nothing printable -> no sequence
    assert title_sequence("") == ""


def test_writer_wins_over_stream_and_skips_tty_check(monkeypatch):
    # A TUI passes the app driver as ``writer``; it must be used directly even
    # though there is no TTY stream involved.
    monkeypatch.setenv("TERM", "dumb")                        # writer path ignores TERM
    written = []
    assert set_terminal_title("via writer", writer=written.append) is True
    assert written == ["\x1b]0;via writer\x07"]
