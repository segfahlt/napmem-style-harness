"""What counts as "the assistant's response" in a captured session.

OpenHands delivers an agent's final answer as a ``finish`` *tool call* (a ``FinishAction``
carrying a ``message``), not as a ``MessageEvent``; the adapter therefore records it as a
``tool.invoked`` event whose artifact is ``{"message": "...", "kind": "FinishAction"}``
(see ``tests/fixtures/openhands_events``). Plain ``message.assistant`` events exist too (e.g. a
clarifying question without a tool call). Anything that needs "the answer" -- rating or
correcting it, building training examples, assembling conversation context -- must treat both
the same way, so the definition lives here, once.
"""

from __future__ import annotations

import json
from typing import Optional

from napmem.events.envelope import EventEnvelope, EventType

FINISH_TOOL = "finish"


def is_finish_response(event: EventEnvelope) -> bool:
    return event.event_type == EventType.TOOL_INVOKED and event.payload.get("tool_name") == FINISH_TOOL


def is_assistant_response(event: EventEnvelope) -> bool:
    """A plain assistant message, or a ``finish`` call that carries the final answer."""
    return event.event_type == EventType.MESSAGE_ASSISTANT or is_finish_response(event)


def finish_message(artifact_text: Optional[str]) -> Optional[str]:
    """The answer inside a ``finish`` action's (JSON) artifact, or None."""
    if not artifact_text:
        return None
    try:
        data = json.loads(artifact_text)
    except ValueError:
        return None
    msg = data.get("message") if isinstance(data, dict) else None
    return msg if isinstance(msg, str) and msg.strip() else None
