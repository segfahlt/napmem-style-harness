"""Textual visualizer for an OpenHands conversation, for ``napmem chat --tui``.

A :class:`~openhands.sdk.conversation.visualizer.base.ConversationVisualizerBase`
subclass: the SDK calls :meth:`on_event` once per conversation event, and each
becomes something appended to a scrolling transcript.

Design goals:

- **The transcript is the conversation.** Your turns are one gold line; the
  agent's answers are colorized Markdown (see :mod:`napmem.cli.tui.colors`).
- **The work goes elsewhere.** Tool calls, observations and private reasoning do
  not clutter the transcript: their detail is written to an
  :class:`~napmem.activity.ActivityLog` (a file you can tail in another terminal,
  or open in the TUI's activity panel), and the transcript gets just a single dim
  one-line marker so you still see *that* something happened and *what*. If no
  activity log is supplied, the old inline collapsibles are used instead.

Threading: the SDK may invoke ``on_event`` from a worker thread (that is how
the TUI runs the conversation, off the UI thread). Textual widgets must only be
mutated on the UI thread, so every mount is marshalled through
:meth:`textual.app.App.call_from_thread`.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

from openhands.sdk.conversation.visualizer.base import ConversationVisualizerBase
from openhands.sdk.event import (
    ActionEvent,
    AgentErrorEvent,
    MessageEvent,
    ObservationEvent,
    SystemPromptEvent,
    UserRejectObservation,
)
from openhands.sdk.event.base import Event
from textual.widgets import Static

from napmem.cli.tui.colors import (
    COLORS,
    activity_marker,
    assistant_answer,
    error_line,
    user_line,
)
from napmem.adapters.openhands import conversation_error_text
from napmem.cli.tui.widgets import Collapsible

if TYPE_CHECKING:
    from napmem.activity import ActivityLog
    from napmem.cli.tui.summary import SessionSummary
    from openhands.sdk.conversation.base import ConversationStateProtocol
    from textual.app import App
    from textual.containers import VerticalScroll


__all__ = ["COLORS", "NapmemVisualizer"]


def _text_content_to_str(value: Any) -> str:
    """Flatten a TextContent / str / list-of-TextContent into plain text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    text = getattr(value, "text", None)
    if text is not None:
        return str(text)
    if isinstance(value, (list, tuple)):
        parts = []
        for item in value:
            t = getattr(item, "text", None)
            parts.append(str(t) if t is not None else str(item))
        return "\n".join(p for p in parts if p)
    return str(value)


def _truncate(text: str, limit: int = 70) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


class NapmemVisualizer(ConversationVisualizerBase):
    """Render conversation events as Textual widgets in a scrolling log.

    ``container`` is the ``VerticalScroll`` the widgets are mounted into;
    ``app`` is the running ``App`` (used to marshal cross-thread updates).
    """

    def __init__(
        self,
        container: VerticalScroll | None = None,
        app: App | None = None,
        activity: "ActivityLog | None" = None,
        color: bool = True,
        summary: "SessionSummary | None" = None,
    ) -> None:
        super().__init__()
        self._container = container
        self._app = app
        self._activity = activity
        self._color = color
        self._summary = summary
        self._ui_thread = threading.get_ident()

    def attach(self, container: VerticalScroll, app: App) -> None:
        """Late-bind the UI (the conversation may be built before the app mounts)."""
        self._container = container
        self._app = app
        self._ui_thread = threading.get_ident()

    def set_activity(self, activity: "ActivityLog | None") -> None:
        self._activity = activity

    # -- thread-safe mount helpers -----------------------------------------

    def _mount(self, widget: Any) -> None:
        if self._container is None or self._app is None:
            return  # not attached yet; nothing to render into
        if threading.get_ident() == self._ui_thread:
            self._container.mount(widget)
            self._container.scroll_end(animate=False)
        else:
            self._app.call_from_thread(self._mount, widget)

    # -- ConversationVisualizerBase ----------------------------------------

    def on_event(self, event: Event) -> None:
        """Dispatch one SDK event onto the appropriate widget(s)."""
        try:
            self._dispatch(event)
        except Exception:  # noqa: BLE001 - rendering must never break the session
            # A rendering failure is cosmetic; the conversation must continue.
            self._mount(Static(error_line("(failed to render this event)", self._color), markup=False))

    def _dispatch(self, event: Event) -> None:
        if isinstance(event, SystemPromptEvent):
            self._render_system_prompt(event)
        elif isinstance(event, MessageEvent):
            self._render_message(event)
        elif isinstance(event, ActionEvent):
            self._render_action(event)
        elif isinstance(event, ObservationEvent):
            self._render_observation(event)
        elif isinstance(event, UserRejectObservation):
            self._render_reject(event)
        elif isinstance(event, AgentErrorEvent):
            self._render_error(event)
        elif type(event).__name__ == "ConversationErrorEvent":
            self._render_conversation_error(event)

    # -- activity routing ---------------------------------------------------

    @property
    def _has_activity(self) -> bool:
        return self._activity is not None

    def _to_activity(self, text: str) -> None:
        if self._activity is not None:
            self._activity.write(text)

    def _mount_marker(self, text: str) -> None:
        self._mount(Static(activity_marker(text, self._color), markup=False))

    # -- per-event rendering -----------------------------------------------

    def _render_system_prompt(self, event: SystemPromptEvent) -> None:
        tool_count = len(event.tools or [])
        if self._has_activity:
            # The system prompt is pure internals; only the file wants it whole.
            self._to_activity(
                f"── system prompt ({tool_count} tools loaded) ──\n"
                + _text_content_to_str(event.system_prompt)
            )
            return
        body = _text_content_to_str(event.system_prompt)
        self._mount(Collapsible(
            body, title=f"system prompt ({tool_count} tools loaded)",
            collapsed=True, symbol_color=COLORS["system"],
        ))

    def _render_message(self, event: MessageEvent) -> None:
        source = getattr(event, "source", None)
        msg = getattr(event, "llm_message", None)
        body = self._message_text(msg)
        if source == "user":
            if self._summary is not None:
                self._summary.observe("you", body)
            self._mount(Static(user_line(body, color=self._color), markup=False))
        else:
            # Assistant turn: colorized Markdown (the actual answer text).
            if self._summary is not None and body.strip():
                self._summary.observe("assistant", body)
            if body.strip():
                self._mount(Static(assistant_answer(body, color=self._color), markup=False))

    def _render_action(self, event: ActionEvent) -> None:
        tool_name = getattr(event, "tool_name", None) or "tool"
        action_obj = getattr(event, "action", None)
        if tool_name == "finish":
            msg = getattr(action_obj, "message", None) if not isinstance(action_obj, dict) else action_obj.get("message")
            if isinstance(msg, str) and msg.strip():
                self._mount(Static(assistant_answer(msg, color=self._color), markup=False))
                return
        reasoning = self._reasoning_text(event)
        detail = self._action_title_detail(event)
        if self._summary is not None:
            self._summary.observe_action(tool_name, self._action_path(event))
        if self._has_activity:
            # Detail to the file; a single dim marker in the transcript.
            if reasoning.strip():
                self._to_activity(f"  [thinking] {_truncate(reasoning, 2000)}")
            body = self._action_detail(getattr(event, "action", None))
            self._to_activity(f"  [tool] {tool_name} {detail}".rstrip() + "\n" + body)
            self._mount_marker(f"  🔧 {tool_name}" + (f" · {detail}" if detail else ""))
            return
        # No activity log: fall back to inline collapsibles.
        if reasoning.strip():
            self._mount(Collapsible(
                reasoning,
                title=f"reasoning · {_truncate(reasoning)}",
                collapsed=True, symbol_color=COLORS["reasoning"],
            ))
        title = f"🔧 {tool_name}" + (f" · {_truncate(str(detail))}" if detail else "")
        self._mount(Collapsible(
            self._action_detail(getattr(event, "action", None)), title=title,
            collapsed=True, symbol_color=COLORS["tool"],
        ))

    def _render_observation(self, event: ObservationEvent) -> None:
        tool_name = getattr(event, "tool_name", None) or "result"
        is_error = bool(getattr(event.observation, "is_error", False))
        body = self._observation_text(event.observation)
        if self._has_activity:
            label = f"  [result] {tool_name}{' (failed)' if is_error else ''}"
            self._to_activity(f"{label}\n{body}")
            if is_error:
                # Surface failures in the transcript too -- you want to notice.
                self._mount(Static(error_line(f"  ↳ {tool_name} failed (see activity)", self._color), markup=False))
            return
        color = COLORS["error"] if is_error else COLORS["tool"]
        self._mount(Collapsible(
            body, title=f"↳ {tool_name}{' (failed)' if is_error else ''}",
            collapsed=not is_error, symbol_color=color,
        ))

    def _render_reject(self, event: UserRejectObservation) -> None:
        reason = str(getattr(event, "rejection_reason", None) or "rejected")
        if self._has_activity:
            self._to_activity(f"  [rejected] {reason}")
            self._mount(Static(error_line(f"  ↳ tool rejected: {reason}", self._color), markup=False))
            return
        self._mount(Collapsible(
            reason, title="tool rejected", collapsed=True,
            symbol_color=COLORS["error"],
        ))

    def _render_error(self, event: AgentErrorEvent) -> None:
        message = str(getattr(event, "error", ""))
        if self._has_activity:
            self._to_activity(f"  [error] {message}")
        # Errors always surface in the transcript, regardless of sink.
        self._mount(Static(error_line(f"  ✗ {message}", self._color), markup=False))

    def _render_conversation_error(self, event: Any) -> None:
        # A run-level failure (bad key, unreachable provider, ...): always shown
        # in the transcript, never only in the activity log.
        message = conversation_error_text(event)
        if self._has_activity:
            self._to_activity(f"  [error] {message}")
        self._mount(Static(error_line(f"  ✗ {message}", self._color), markup=False))

    def _action_title_detail(self, event: ActionEvent) -> str:
        action = getattr(event, "action", None)
        try:
            if action is not None and hasattr(action, "model_dump"):
                dumped = action.model_dump(mode="json")
                value = dumped.get("command") or dumped.get("path") or dumped.get("url") or ""
                return _truncate(str(value))
        except Exception:  # noqa: BLE001
            pass
        return ""

    @staticmethod
    def _action_path(event: ActionEvent) -> str:
        """The file path an action touched, if it has one (for the session tally)."""
        action = getattr(event, "action", None)
        if action is None:
            return ""
        # Fast path: the action carries the path as a plain attribute
        # (FileEditorAction.path). Fall back to a JSON dump for actions whose
        # path is only exposed through the serialized form.
        for attr in ("path", "file_path"):
            try:
                path = getattr(action, attr, None)
            except Exception:  # noqa: BLE001
                path = None
            if isinstance(path, str) and path:
                return path
        try:
            if hasattr(action, "model_dump"):
                dumped = action.model_dump(mode="json")
                path = dumped.get("path") or dumped.get("file_path") or ""
                if path:
                    return str(path)
        except Exception:  # noqa: BLE001
            pass
        return ""

    # -- text extraction helpers -------------------------------------------

    @staticmethod
    def _message_text(msg: Any) -> str:
        if msg is None:
            return ""
        return _text_content_to_str(getattr(msg, "content", None))

    @staticmethod
    def _reasoning_text(event: ActionEvent) -> str:
        parts = []
        thought = getattr(event, "thought", None)
        if thought:
            t = _text_content_to_str(thought)
            if t.strip():
                parts.append(t)
        rc = getattr(event, "reasoning_content", None)
        if rc and str(rc).strip():
            parts.append(str(rc))
        return "\n".join(parts)

    @staticmethod
    def _action_detail(action: Any) -> str:
        if action is None:
            return "(no action payload)"
        try:
            if hasattr(action, "model_dump"):
                import json

                return json.dumps(action.model_dump(mode="json"), indent=2, default=str)
        except Exception:  # noqa: BLE001
            pass
        return str(action)

    @staticmethod
    def _observation_text(observation: Any) -> str:
        if observation is None:
            return "(no result)"
        for attr in ("content", "text", "output"):
            val = getattr(observation, attr, None)
            if val:
                return _text_content_to_str(val)
        try:
            if hasattr(observation, "model_dump"):
                import json

                return json.dumps(observation.model_dump(mode="json"), indent=2, default=str)
        except Exception:  # noqa: BLE001
            pass
        return str(observation)
