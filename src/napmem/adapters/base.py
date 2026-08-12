"""Harness-agnostic pieces shared by every per-harness adapter.

ADR 0001's framing: the harness is a delivery vehicle for the capture
layer, not the product. Concretely, that means anything not specific to
one harness's native event types belongs here, not in
:mod:`napmem.adapters.openhands` -- so that Phase 2's opencode adapter and
Phase 3's OpenClaw channel can reuse it instead of re-deriving it.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from napmem.events.envelope import EventEnvelope, EventType
from napmem.recorder import EventRecorder

# What every harness's native "an event happened" callback looks like once
# adapted -- matches OpenHands' `Conversation(callbacks=[...])` shape
# (`Callable[[Event], None]`), which this plan's PoC confirmed is invoked
# synchronously per event.
CaptureCallback = Callable[[Any], None]

# Command-name substrings used to bucket a shell/terminal command into
# AGENTS.md's "command.outcome" category heuristic (payload.category).
# Deliberately simple substring matching -- good enough for personal-scale
# heuristics; a misclassified command just gets category="command", never
# a dropped event.
_BUILD_HINTS = ("make", "cmake", "cargo build", "go build", "npm run build", "uv build", "docker build")
_TEST_HINTS = ("pytest", "go test", "cargo test", "npm test", "npm run test", "jest", "unittest", "rspec", "tox")
_LINT_HINTS = ("ruff", "flake8", "eslint", "pylint", "mypy", "black --check", "prettier --check", "shellcheck")


def classify_command_category(command: str) -> str:
    """Heuristic bucket for a shell command: command|build|test|lint.

    Shared across adapters so the same command produces the same category
    regardless of which harness ran it.
    """
    lowered = command.lower()
    if any(hint in lowered for hint in _TEST_HINTS):
        return "test"
    if any(hint in lowered for hint in _BUILD_HINTS):
        return "build"
    if any(hint in lowered for hint in _LINT_HINTS):
        return "lint"
    return "command"


class SessionCapture:
    """Thin convenience wrapper for the session.started/session.ended bookends.

    OpenHands (and, per ADR 0001, opencode later) emits no native
    session-end signal, so these are driven explicitly by the adapter's
    wrapping context manager rather than by a harness event.
    """

    def __init__(self, recorder: EventRecorder):
        self.recorder = recorder

    def session_started(self, **payload: Any) -> Optional[EventEnvelope]:
        return self.recorder.record(EventType.SESSION_STARTED, payload=payload)

    def session_ended(self, status: str = "ok", **extra: Any) -> Optional[EventEnvelope]:
        payload: dict[str, Any] = {"status": status, **extra}
        return self.recorder.record(EventType.SESSION_ENDED, payload=payload)
