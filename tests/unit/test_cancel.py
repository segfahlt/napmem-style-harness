"""Tests for :mod:`napmem.cli.cancel` -- stopping a running chat turn."""

from __future__ import annotations

from types import SimpleNamespace

from napmem.cli.cancel import execution_status, is_running, request_cancel


class _Conversation:
    """Minimal stand-in for an OpenHands ``Conversation``."""

    def __init__(self, status: str = "RUNNING") -> None:
        self.calls = 0
        self.state = SimpleNamespace(
            execution_status=SimpleNamespace(name=status)
        )

    def interrupt(self) -> None:
        self.calls += 1
        self.state.execution_status = SimpleNamespace(name="PAUSED")


def test_request_cancel_calls_interrupt():
    conv = _Conversation()
    assert request_cancel(conv) is True
    assert conv.calls == 1
    assert execution_status(conv) == "PAUSED"


def test_request_cancel_is_false_for_none_or_a_conversation_without_interrupt():
    assert request_cancel(None) is False
    assert request_cancel(object()) is False


def test_request_cancel_swallows_an_interrupt_error():
    class _Broken:
        def interrupt(self) -> None:
            raise RuntimeError("boom")

    assert request_cancel(_Broken()) is False


def test_execution_status_and_is_running_read_the_state():
    assert execution_status(_Conversation("RUNNING")) == "RUNNING"
    assert is_running(_Conversation("RUNNING")) is True
    assert is_running(_Conversation("PAUSED")) is False
    assert execution_status(object()) is None
    assert is_running(object()) is False
