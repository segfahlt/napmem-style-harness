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
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Optional

from ulid import ULID

from napmem.adapters.base import SessionCapture, classify_command_category
from napmem.events.envelope import EventType
from napmem.recorder import EventRecorder

if TYPE_CHECKING:
    from napmem.activity import ActivityLog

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


def _is_mutating_file_command(action: Optional[dict], tool_name: Optional[str] = None) -> bool:
    if not isinstance(action, dict):
        return False
    if tool_name == "apply_patch":
        return isinstance(action.get("patch"), str) and bool(action.get("patch"))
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

    def set_model(self, model: str, provider: str, profile_name: Optional[str] = None) -> None:
        """Re-point attribution after a mid-session model switch (``/profile``).

        Without this, events recorded by this callback afterwards would still
        name the model the conversation started with.
        """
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
        try:
            handler(event)
        except Exception as exc:  # noqa: BLE001 - capture must remain fail-open
            logger.debug("capture handler failed for %s: %s", kind, exc)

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
                "sdk_version": _sdk_version(),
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
        if tool_name in FILE_EDITING_TOOL_NAMES and _is_mutating_file_command(action, tool_name):
            self.recorder.record(
                EventType.PATCH_PROPOSED,
                payload={
                    "tool_name": tool_name,
                    "command": action.get("command") if isinstance(action, dict) else None,
                    "path": action.get("path") if isinstance(action, dict) else None,
                },
                large_payload=_dump_json(action),
                large_payload_content_type="application/json",
                parent_event_id=getattr(event, "id", None),
            )

    def _handle_ConversationErrorEvent(self, event: Any) -> None:
        self.recorder.record(
            EventType.TOOL_FAILED,
            payload={
                "kind": "conversation_error",
                "code": getattr(event, "code", None),
                "detail": str(getattr(event, "detail", "") or ""),
            },
            parent_event_id=getattr(event, "parent_id", None),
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


class TerminalEchoCallback:
    """``Callable[[Event], None]`` -- an *extra* callback (see
    ``captured_conversation``'s ``extra_callbacks``) for ``napmem chat``.

    Two sinks, chosen by whether ``activity`` was supplied:

    - **no activity log** (the old behaviour): a live, human-readable trace of
      the whole turn to stdout.
    - **with an** :class:`~napmem.activity.ActivityLog`: the assistant's answers
      stay on stdout (line mode *is* the conversation), while tool calls,
      observations, errors, and reasoning go to the activity log instead -- so
      the chat window shows the conversation and the "working" traffic lives in
      the file you can tail separately.

    Same ``type(event).__name__``-keyed dispatch pattern as
    ``OpenHandsCaptureCallback``, deliberately a *separate* class: printing
    and capturing are independent concerns with independent failure modes.
    A rendering bug here must never abort a live agent turn, so ``__call__``
    swallows any exception from a handler (logged at debug level) rather
    than letting it propagate -- the mirror image of why capture itself is
    fail-open (see ``napmem.recorder``).
    """

    def __init__(self, activity: Optional["ActivityLog"] = None) -> None:
        self.activity = activity

    def _emit_tool(self, text: str) -> None:
        """Route a tool/reasoning line to whatever sink is configured."""
        if self.activity is not None:
            self.activity.write(text)
        else:
            print(text)

    def __call__(self, event: Any) -> None:
        kind = type(event).__name__
        handler = getattr(self, f"_handle_{kind}", None)
        if handler is None:
            return
        try:
            handler(event)
        except Exception:
            logger.debug("TerminalEchoCallback failed to render %s", kind, exc_info=True)

    def _handle_MessageEvent(self, event: Any) -> None:
        # Mirrors OpenHandsCaptureCallback._handle_MessageEvent's source
        # check: MessageEvent.source is "user" for the user and "agent"
        # (not "assistant") for the model -- confirmed against a live
        # captured session, where message.assistant's payload was
        # {"source": "agent"}. Comparing against "user" and treating
        # everything else as the model's turn is the same convention
        # already used (correctly) by the capture callback.
        if getattr(event, "source", None) == "user":
            return  # the user already sees what they just typed
        text = _extract_message_text(event)
        if text:
            print(f"\nassistant: {text}\n")

    def _handle_ActionEvent(self, event: Any) -> None:
        tool_name = getattr(event, "tool_name", None)
        action = _model_dump(getattr(event, "action", None)) or {}
        # OpenHands delivers the agent's final answer as a `finish` tool call. Show it as the
        # assistant's reply; printing only "[tool] finish" hid every answer from the terminal.
        if tool_name == "finish" and isinstance(action.get("message"), str) and action["message"].strip():
            print(f"\nassistant: {action['message'].strip()}\n")
            return
        thought = _extract_thought(event)
        if thought:
            self._emit_tool(f"  [thinking] {thought}")
        detail = action.get("path") or action.get("command") or ""
        self._emit_tool(f"  [tool] {tool_name} {detail}".rstrip())

    def _handle_ObservationEvent(self, event: Any) -> None:
        tool_name = getattr(event, "tool_name", None)
        observation = _model_dump(getattr(event, "observation", None)) or {}
        if observation.get("is_error"):
            self._emit_tool(f"  [tool] {tool_name} failed")

    def _handle_UserRejectObservation(self, event: Any) -> None:
        self._emit_tool(f"  [tool] rejected: {getattr(event, 'rejection_reason', None)}")

    def _handle_AgentErrorEvent(self, event: Any) -> None:
        self._emit_tool(f"  [error] {getattr(event, 'error', None)}")

    def _handle_ConversationErrorEvent(self, event: Any) -> None:
        # A run-level failure must be seen, so it goes to the terminal even
        # when tool traffic is routed to the activity log.
        message = conversation_error_text(event)
        if self.activity is not None:
            self.activity.write(f"  [error] {message}")
        print(f"\n✗ {message}\n")


def conversation_error_text(event: Any) -> str:
    """One readable line for a run-level ``ConversationErrorEvent``.

    The SDK emits this when a turn can't run at all (bad API key, unreachable
    provider, iteration limit). Auth failures get a hint, because the usual
    cause is a stale key saved in the profile, which takes precedence over the
    ``<PROVIDER>_API_KEY`` environment variable.
    """
    code = getattr(event, "code", None) or "error"
    detail = (str(getattr(event, "detail", "") or "").strip().splitlines() or [""])[0][:300]
    text = f"{code}: {detail}" if detail else str(code)
    classification = getattr(event, "classification", None)
    kind = getattr(classification, "kind", None)
    if kind is None and isinstance(classification, dict):
        kind = classification.get("kind")
    if kind == "auth" or "Authentication" in str(code):
        text += ("  -- check this model's API key: a key saved in the profile overrides "
                 "the <PROVIDER>_API_KEY environment variable")
    return text


def _sdk_version() -> str:
    """The installed openhands-sdk version, for provenance ('' if unknown)."""
    try:
        from importlib.metadata import version

        return version("openhands-sdk")
    except Exception:  # noqa: BLE001 - provenance is best-effort, never fatal
        return ""


def system_prompt_report(agent: Any, *, mode: str = "default", tool_count: Optional[int] = None) -> str:
    """A readable dump of the effective instruction block.

    Shows the agent's system prompt (OpenHands' built-in template when no
    override is set), a header naming the mode and tool count, and -- because
    the model is stateless and the prompt is re-sent every call -- a reminder
    that this is the stable instructions, not the growing history.
    """
    prompt = getattr(agent, "system_prompt", None)
    lines = [f"mode: {mode}" + (f"   tools: {tool_count}" if tool_count is not None else "")]
    if prompt:
        lines.append(prompt)
    else:
        lines.append(
            "(no override set -- using OpenHands' built-in system prompt template, "
            "which includes the tool-use and safety instructions)"
        )
    lines.append(
        "-- the system prompt is re-sent on every model call (the model is stateless); "
        "the conversation history is separate and grows each turn. Tool descriptions "
        "are part of it, so this reflects the current mode/tools."
    )
    return "\n".join(lines)


def _extract_thought(event: Any) -> str:
    """The agent's private reasoning carried on an ``ActionEvent`` (thought field)."""
    thought = _extract_text_content(getattr(event, "thought", None))
    if thought and thought.strip():
        return " ".join(thought.split())
    reasoning = getattr(event, "reasoning_content", None)
    if reasoning and str(reasoning).strip():
        return " ".join(str(reasoning).split())
    return ""


@dataclass
class CapturedSession:
    """What :func:`captured_conversation` yields: the live OpenHands
    ``Conversation`` plus the napmem plumbing behind it, for callers (like
    ``chat``) that need to record their own additional events (e.g. a
    ``/profile`` switch) or know their own ``session_id`` (e.g. to assemble
    an episode once the session ends)."""

    conversation: Any
    recorder: EventRecorder
    session_id: str
    callback: Optional[OpenHandsCaptureCallback] = None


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
    conversation_id: Optional[str] = None,
    extra_callbacks: Optional[list[Any]] = None,
    **conversation_kwargs: Any,
) -> Iterator[CapturedSession]:
    """Wrap a real OpenHands ``Conversation`` with full napmem capture.

    Yields a :class:`CapturedSession` (conversation + recorder + session_id),
    not the bare conversation -- see that class's docstring for why.

    ``conversation_id`` is OpenHands' own conversation UUID. ``None`` (default)
    lets OpenHands mint a fresh one; a non-``None`` value resumes that
    conversation from ``conversation_kwargs["persistence_dir"]`` (the replay
    the harness ADR proved). A resumed napmem session should reuse its original
    ``session_id`` so capture appends to the same session and assembly yields
    one episode across both runs.

    OpenHands emits no native session-end signal, so ``session.started`` /
    ``session.ended`` are driven here rather than by any harness event.
    On an exception inside the ``with`` block, ``session.ended`` is still
    recorded (with ``status="error:<ExceptionType>"``) before the exception
    propagates -- capture must observe failures too, not just happy paths.

    ``extra_callbacks`` are appended after the capture callback (e.g.
    ``napmem chat`` passes a :class:`TerminalEchoCallback` here) -- purely
    additive, so callers that don't pass any (like ``demo-openhands``) are
    unaffected.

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

    if conversation_id is not None:
        # OpenHands expects a uuid.UUID (conversation_id.hex is used for the
        # persistence dir); the session registry stores it as a string, so
        # parse it here and surface a bad value cleanly (not a raw traceback
        # mid-resume) -- the registry is ours, but the value is still opaque.
        try:
            conversation_kwargs.setdefault("conversation_id", uuid.UUID(conversation_id))
        except ValueError as exc:
            raise ValueError(
                f"invalid OpenHands conversation_id for resume: {conversation_id!r}"
            ) from exc
    conversation = Conversation(
        agent=agent,
        workspace=workspace,
        callbacks=[callback, *(extra_callbacks or [])],
        **conversation_kwargs,
    )
    capture.session_started(
        model=model,
        provider=provider,
        profile_name=profile_name,
        openhands_conversation_id=str(conversation.state.id),
    )
    try:
        yield CapturedSession(conversation=conversation, recorder=recorder, session_id=session_id, callback=callback)
    except BaseException as exc:
        capture.session_ended(status=f"error:{type(exc).__name__}", message=str(exc))
        raise
    else:
        capture.session_ended(status="ok")
    finally:
        try:
            conversation.close()
        except Exception:
            pass
        try:
            recorder.close()
        except Exception:
            pass
