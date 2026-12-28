"""Cancel a running chat turn (``Ctrl-C`` / ``/cancel``).

A conversation turn is one blocking ``conversation.run()`` on a worker thread:
the model call and any tool it runs happen inside it, so from the UI's point of
view the app is simply *busy* for as long as the model takes. There was no way
to stop that: ``Ctrl-C`` quit the whole session, and typing another message was
refused ("busy — wait for the current turn to finish"). If the second message
was a correction ("no, I meant ...") the only options were to wait it out or
lose the session.

:func:`request_cancel` asks the SDK to stop. ``Conversation.interrupt()`` sets
the run's :class:`~openhands.sdk.conversation.cancellation.CancellationToken`
*and* cancels an in-flight async run; on the synchronous ``run()`` used here it
falls back to ``pause()``, which stops the run loop at the next step boundary
(and sets the token so tools that cooperatively check it bail out early).

**Limits, honestly.** A synchronous, non-streaming model call is one blocking
HTTP request with no in-process cancellation point: the token is honoured
between steps, so a cancel can still take up to the rest of the current model
call (bounded by the SDK's request timeout, 300s by default). Tools that don't
check the token likewise finish first. What cancellation *does* guarantee is
that the run stops rather than continuing through the rest of its steps, the
conversation is left PAUSED (resumable), and the next message the user sends is
picked up from there.
"""

from __future__ import annotations

from typing import Any, Optional


def request_cancel(conversation: Any) -> bool:
    """Ask a running conversation to stop. Returns True if a request was made.

    Best-effort: a conversation that has already finished (nothing to cancel)
    or lacks the SDK method is a silent ``False`` -- cancelling must never be
    what breaks a session.
    """
    if conversation is None:
        return False
    interrupt = getattr(conversation, "interrupt", None)
    if not callable(interrupt):
        return False
    try:
        interrupt()
    except Exception:  # noqa: BLE001 - a cancel is best-effort
        return False
    return True


def execution_status(conversation: Any) -> Optional[str]:
    """The conversation's execution status name (``"RUNNING"`` etc.) or None.

    Used to tell whether a turn is still in flight after a cancel was asked for
    -- a paused/idle/finished conversation is no longer running.
    """
    state = getattr(conversation, "state", None)
    status = getattr(state, "execution_status", None)
    if status is None:
        return None
    return getattr(status, "name", str(status))


def is_running(conversation: Any) -> bool:
    """Is the conversation still executing a turn?"""
    return execution_status(conversation) == "RUNNING"
