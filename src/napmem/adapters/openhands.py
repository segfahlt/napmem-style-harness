"""The only OpenHands-specific file in the codebase.

Maps `openhands-sdk`'s native event classes onto the canonical
:class:`~napmem.events.envelope.EventEnvelope` via
:class:`OpenHandsCaptureCallback`, a ``Callable[[Event], None]`` passed to
``Conversation(callbacks=[...])`` -- confirmed synchronous, per-event, with
no gaps across system prompt / messages / tool actions / tool observations
in the PoC this plan is based on.

Requires the ``napmem[openhands]`` extra at runtime (only this module
imports ``openhands.sdk``/``openhands.tools``, and only inside
:func:`captured_conversation` -- ``OpenHandsCaptureCallback`` itself is
duck-typed against plain event objects and has no import-time dependency on
the SDK, so it stays importable, and unit-testable, without it).

**Verified-before-coding item (per the plan):** ``FileEditorTool``'s exact
field names, checked against the installed ``openhands-tools`` package
(v1.41.0, matching the SDK version used in today's PoC):

- ``FileEditorAction`` fields: ``command``, ``path``, ``file_text``,
  ``old_str``, ``new_str``, ``insert_line``, ``view_range``. There is no
  single "diff" field -- ``old_str``/``new_str`` (for ``str_replace``) or
  ``file_text`` (for ``create``) carry the change.
- ``FileEditorObservation`` fields: ``content``, ``is_error``, ``command``,
  ``path``, ``prev_exist``, ``old_content``, ``new_content`` -- the
  before/after pair actually used here for the ``patch.*`` payload's large
  content.
- ``FileEditorTool.name == "file_editor"`` (the string ``register_tool()``
  registers it under, and the value on ``ActionEvent.tool_name``).
- ``TerminalTool.name == "terminal"``; ``ApplyPatchTool.name ==
  "apply_patch"``.
- Read-only ``view`` isn't a patch: only ``create``/``str_replace``/
  ``insert``/``undo_edit`` commands trigger ``patch.proposed``.
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from ulid import ULID

from napmem.adapters.base import SessionCapture, classify_command_category
from napmem.events.envelope import EventType
from napmem.recorder import EventRecorder

logger = logging.getLogger("napmem.adapters.openhands")

SOURCE_HARNESS = "openhands"

# Verified against the installed openhands-tools package -- see module
# docstring. Both "file_editor" and "apply_patch" produce patch.* events.
FILE_EDITING_TOOL_NAMES = {"file_editor", "apply_patch"}
_MUTATING_FILE_EDITOR_COMMANDS = {"create", "str_replace", "insert", "undo_edit"}

SHELL_TOOL_NAMES = {"terminal"}


def _model_dump(obj: Any) -> Any:
    """Best-effort dump: works on live SDK pydantic objects and on plain
    dicts alike (the latter matters for fixture-driven unit tests that feed
    already-decoded JSON event objects through the same handlers)."""
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    return obj


def _is_mutating_file_command(action: Optional[dict]) -> bool:
    if not action:
        return False
    return action.get("command") in _MUTATING_FILE_EDITOR_COMMANDS


def _extract_text_content(value: Any) -> Optional[str]:
    """Unwrap a `TextContent`-shaped value (has a `.text`/`["text"]` field) to plain text.

    `SystemPromptEvent.system_prompt` is typed as `TextContent`, not `str`
    (found while verifying this adapter against the installed SDK) -- this
    keeps the extraction tolerant of that, plain strings, and dicts alike.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return value.get("text")
    text = getattr(value, "text", None)
    return text if text is not None else str(value)


def _extract_message_text(event: Any) -> str:
    msg = _model_dump(getattr(event, "llm_message", None))
    if not msg:
        return ""
    content = msg.get("content") or []
    parts = [
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    return "\n".join(p for p in parts if p)


def _dump_json(obj: Optional[dict]) -> Optional[str]:
    return json.dumps(obj, sort_keys=True, default=str) if obj is not None else None


class OpenHandsCaptureCallback:
    """``Callable[[Event], None]`` -- pass as ``Conversation(callbacks=[this])``.

    Dispatches on ``type(event).__name__`` via a small `_handle_<Kind>`
    method table. Unmapped event kinds are logged at debug level (not
    silently dropped), since OpenHands may add event kinds this adapter
    doesn't know about yet.
    """

    def __init__(
        self,
        recorder: EventRecorder,
        model: str,
        provider: str,
        profile_name: Optional[str] = None,
    ):
        self.recorder = recorder
        self.model = model
        self.provider = provider
        self.profile_name = profile_name

    def __call__(self, event: Any) -> None:
        kind = type(event).__name__
        handler = getattr(self, f"_handle_{kind}", None)
        if handler is None:
            logger.debug(
                "unmapped OpenHands event kind %s (id=%s)", kind, getattr(event, "id", None)
            )
            return
        handler(event)

    def _handle_SystemPromptEvent(self, event: Any) -> None:
        tools = getattr(event, "tools", None) or []
        self.recorder.record(
            EventType.SYSTEM_PROMPT_REFERENCE,
            payload={"tool_count": len(tools)},
            large_payload=_extract_text_content(getattr(event, "system_prompt", None)),
            large_payload_content_type="text/plain",
            parent_event_id=getattr(event, "parent_id", None),
        )
        self.recorder.record(
            EventType.MODEL_REQUEST_METADATA,
            payload={
                "model": self.model,
                "provider": self.provider,
                "profile_name": self.profile_name,
            },
            parent_event_id=getattr(event, "parent_id", None),
        )

    def _handle_MessageEvent(self, event: Any) -> None:
        source = getattr(event, "source", None)
        event_type = (
            EventType.MESSAGE_USER if source == "user" else EventType.MESSAGE_ASSISTANT
        )
        text = _extract_message_text(event)
        self.recorder.record(
            event_type,
            payload={"source": source},
            large_payload=text or None,
            large_payload_content_type="text/plain",
            parent_event_id=getattr(event, "parent_id", None),
        )

    def _handle_ActionEvent(self, event: Any) -> None:
        tool_name = getattr(event, "tool_name", None)
        action = _model_dump(getattr(event, "action", None))
        self.recorder.record(
            EventType.TOOL_INVOKED,
            payload={"tool_name": tool_name, "tool_call_id": getattr(event, "tool_call_id", None)},
            large_payload=_dump_json(action),
            large_payload_content_type="application/json",
            parent_event_id=getattr(event, "parent_id", None),
        )
        if tool_name in FILE_EDITING_TOOL_NAMES and _is_mutating_file_command(action):
            self.recorder.record(
                EventType.PATCH_PROPOSED,
                payload={
                    "tool_name": tool_name,
                    "command": action.get("command") if action else None,
                    "path": action.get("path") if action else None,
                },
                large_payload=_dump_json(action),
                large_payload_content_type="application/json",
                parent_event_id=getattr(event, "id", None),
            )

    def _handle_ObservationEvent(self, event: Any) -> None:
        tool_name = getattr(event, "tool_name", None)
        observation = _model_dump(getattr(event, "observation", None))
        parent = getattr(event, "action_id", None) or getattr(event, "parent_id", None)
        self.recorder.record(
            EventType.TOOL_COMPLETED,
            payload={"tool_name": tool_name, "tool_call_id": getattr(event, "tool_call_id", None)},
            large_payload=_dump_json(observation),
            large_payload_content_type="application/json",
            parent_event_id=parent,
        )
        if tool_name in SHELL_TOOL_NAMES:
            command = (observation or {}).get("command")
            self.recorder.record(
                EventType.COMMAND_OUTCOME,
                payload={
                    "tool_name": tool_name,
                    "category": classify_command_category(command or ""),
                    "is_error": (observation or {}).get("is_error"),
                },
                large_payload=_dump_json(observation),
                large_payload_content_type="application/json",
                parent_event_id=parent,
            )

    def _handle_UserRejectObservation(self, event: Any) -> None:
        tool_name = getattr(event, "tool_name", None)
        parent = getattr(event, "action_id", None) or getattr(event, "parent_id", None)
        self.recorder.record(
            EventType.TOOL_DENIED,
            payload={
                "tool_name": tool_name,
                "rejection_reason": getattr(event, "rejection_reason", None),
                "rejection_source": getattr(event, "rejection_source", None),
            },
            parent_event_id=parent,
        )
        if tool_name in FILE_EDITING_TOOL_NAMES:
            self.recorder.record(
                EventType.PATCH_REJECTED,
                payload={"tool_name": tool_name},
                parent_event_id=getattr(event, "id", None),
            )

    def _handle_AgentErrorEvent(self, event: Any) -> None:
        self.recorder.record(
            EventType.TOOL_FAILED,
            payload={
                "tool_name": getattr(event, "tool_name", None),
                "error": getattr(event, "error", None),
                "classification": getattr(event, "classification", None),
            },
            parent_event_id=getattr(event, "parent_id", None),
        )


@contextmanager
def captured_conversation(
    agent: Any,
    workspace: str,
    home: Optional[Path] = None,
    session_id: Optional[str] = None,
    incognito: bool = False,
    model: str = "",
    provider: str = "",
    profile_name: Optional[str] = None,
    **conversation_kwargs: Any,
) -> Iterator[Any]:
    """Wrap a real OpenHands ``Conversation`` with full napmem capture.

    OpenHands emits no native session-end signal, so ``session.started`` /
    ``session.ended`` are driven here rather than by any harness event.
    On an exception inside the ``with`` block, ``session.ended`` is still
    recorded (with ``status="error:<ExceptionType>"``) before the exception
    propagates -- capture must observe failures too, not just happy paths.

    Requires the ``napmem[openhands]`` extra; imports ``openhands.sdk``
    lazily so the rest of napmem stays importable without it.
    """
    from openhands.sdk import Conversation  # optional dependency

    session_id = session_id or str(ULID())
    recorder = EventRecorder(
        source_harness=SOURCE_HARNESS,
        session_id=session_id,
        home=home,
        incognito=incognito,
    )
    capture = SessionCapture(recorder)
    callback = OpenHandsCaptureCallback(
        recorder, model=model, provider=provider, profile_name=profile_name
    )

    conversation = Conversation(
        agent=agent,
        workspace=workspace,
        callbacks=[callback],
        **conversation_kwargs,
    )
    capture.session_started(
        model=model,
        provider=provider,
        profile_name=profile_name,
        openhands_conversation_id=str(conversation.state.id),
    )
    try:
        yield conversation
    except Exception as exc:
        capture.session_ended(status=f"error:{type(exc).__name__}", message=str(exc))
        raise
    else:
        capture.session_ended(status="ok")
    finally:
        try:
            conversation.close()
        except Exception:
            pass
