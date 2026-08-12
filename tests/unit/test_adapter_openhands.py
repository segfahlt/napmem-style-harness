"""OpenHands adapter unit tests.

Fed the four real event JSON files captured during the plan's PoC
(``tests/fixtures/openhands_events/``) -- not hand-written synthetic
equivalents -- plus two hand-built fixtures for `UserRejectObservation` and
`AgentErrorEvent`, which the PoC's four-event ping/pong run never
exercised.

Requires the ``openhands`` extra (to parse the fixture JSON back into real,
typed SDK event objects via ``Event.model_validate_json`` -- the same
mechanism OpenHands' own ``EventLog`` replay uses). Skipped entirely if the
extra isn't installed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

openhands_sdk = pytest.importorskip("openhands.sdk")

from napmem.events.envelope import EventType  # noqa: E402
from napmem.recorder import EventRecorder  # noqa: E402
from napmem.adapters.openhands import OpenHandsCaptureCallback  # noqa: E402


def _load_fixture_events(fixtures_dir: Path) -> list:
    # Import tool modules so their ToolDefinition subclasses self-register
    # with the SDK's polymorphic Tool registry before we try to parse
    # SystemPromptEvent.tools, which references them by name.
    import openhands.tools.file_editor  # noqa: F401
    import openhands.tools.terminal  # noqa: F401

    from openhands.sdk.event import Event

    fixture_dir = fixtures_dir / "openhands_events"
    files = sorted(fixture_dir.glob("event-*.json"))
    assert len(files) == 4, f"expected 4 fixture events, found {len(files)}"
    return [Event.model_validate_json(f.read_text()) for f in files]


@pytest.fixture
def recorder(napmem_home: Path) -> EventRecorder:
    return EventRecorder(source_harness="openhands", session_id="sess-fixture", home=napmem_home)


def _recorded_event_types(napmem_home: Path) -> list[str]:
    from napmem.cli.main import _iter_all_events

    return [e.event_type.value for e in _iter_all_events(napmem_home)]


def test_fixture_replay_produces_expected_event_type_sequence(
    napmem_home: Path, fixtures_dir: Path, recorder: EventRecorder
):
    events = _load_fixture_events(fixtures_dir)
    callback = OpenHandsCaptureCallback(recorder, model="deepseek/deepseek-chat", provider="deepseek")
    for ev in events:
        callback(ev)

    types = _recorded_event_types(napmem_home)
    assert types == [
        EventType.SYSTEM_PROMPT_REFERENCE.value,
        EventType.MODEL_REQUEST_METADATA.value,
        EventType.MESSAGE_USER.value,
        EventType.TOOL_INVOKED.value,  # ActionEvent: finish tool, not file-editing -> no patch.*
        EventType.TOOL_COMPLETED.value,  # ObservationEvent: finish tool, not shell -> no command.outcome
    ]


def test_parent_event_id_linkage_preserved(
    napmem_home: Path, fixtures_dir: Path, recorder: EventRecorder
):
    from napmem.cli.main import _iter_all_events

    events = _load_fixture_events(fixtures_dir)
    callback = OpenHandsCaptureCallback(recorder, model="m", provider="p")
    for ev in events:
        callback(ev)

    recorded = list(_iter_all_events(napmem_home))
    # message.user's parent_event_id must be the SystemPromptEvent's OpenHands id
    message_user = next(e for e in recorded if e.event_type == EventType.MESSAGE_USER)
    system_prompt_ev = next(e for e in recorded if e.event_type == EventType.SYSTEM_PROMPT_REFERENCE)
    assert message_user.parent_event_id == events[0].id
    assert system_prompt_ev.parent_event_id is None  # SystemPromptEvent.parent_id was None in the fixture

    # tool.completed's parent must trace back to the ActionEvent's id (via action_id)
    tool_invoked = next(e for e in recorded if e.event_type == EventType.TOOL_INVOKED)
    tool_completed = next(e for e in recorded if e.event_type == EventType.TOOL_COMPLETED)
    assert tool_invoked.parent_event_id == events[1].id  # ActionEvent.parent_id == MessageEvent.id
    assert tool_completed.parent_event_id == events[2].id  # ObservationEvent.action_id == ActionEvent.id


def test_finish_tool_is_not_treated_as_file_editing_or_shell(
    napmem_home: Path, fixtures_dir: Path, recorder: EventRecorder
):
    from napmem.cli.main import _iter_all_events

    events = _load_fixture_events(fixtures_dir)
    callback = OpenHandsCaptureCallback(recorder, model="m", provider="p")
    for ev in events:
        callback(ev)

    recorded = list(_iter_all_events(napmem_home))
    assert not any(e.event_type == EventType.PATCH_PROPOSED for e in recorded)
    assert not any(e.event_type == EventType.COMMAND_OUTCOME for e in recorded)


class _FakeUserRejectObservationImpl:
    def __init__(self, tool_name: str, id_: str = "reject-1", action_id: str = "action-1", parent_id: str | None = None):
        self.id = id_
        self.tool_name = tool_name
        self.action_id = action_id
        self.parent_id = parent_id
        self.rejection_reason = "user said no"
        self.rejection_source = "user"


class _FakeAgentErrorEventImpl:
    def __init__(self, tool_name: str, id_: str = "error-1", parent_id: str | None = "action-1"):
        self.id = id_
        self.tool_name = tool_name
        self.parent_id = parent_id
        self.error = "boom: something failed"
        self.classification = "runtime_error"


# Adapter dispatch keys off `type(event).__name__`, so these hand-built
# fixtures must be *named* exactly like the real SDK classes they stand in
# for (the adapter has no other way to distinguish OpenHands event kinds).
_FakeUserRejectObservation = type("UserRejectObservation", (_FakeUserRejectObservationImpl,), {})
_FakeAgentErrorEvent = type("AgentErrorEvent", (_FakeAgentErrorEventImpl,), {})


def test_user_reject_observation_maps_to_tool_denied(napmem_home: Path, recorder: EventRecorder):
    from napmem.cli.main import _iter_all_events

    fake = _FakeUserRejectObservation(tool_name="terminal")
    callback = OpenHandsCaptureCallback(recorder, model="m", provider="p")
    callback(fake)

    recorded = list(_iter_all_events(napmem_home))
    assert [e.event_type for e in recorded] == [EventType.TOOL_DENIED]
    assert recorded[0].payload["rejection_reason"] == "user said no"


def test_user_reject_observation_on_file_editor_also_emits_patch_rejected(
    napmem_home: Path, recorder: EventRecorder
):
    from napmem.cli.main import _iter_all_events

    fake = _FakeUserRejectObservation(tool_name="file_editor")
    callback = OpenHandsCaptureCallback(recorder, model="m", provider="p")
    callback(fake)

    recorded = list(_iter_all_events(napmem_home))
    types = [e.event_type for e in recorded]
    assert types == [EventType.TOOL_DENIED, EventType.PATCH_REJECTED]
    assert recorded[1].parent_event_id == fake.id


def test_agent_error_event_maps_to_tool_failed(napmem_home: Path, recorder: EventRecorder):
    from napmem.cli.main import _iter_all_events

    fake = _FakeAgentErrorEvent(tool_name="terminal")
    callback = OpenHandsCaptureCallback(recorder, model="m", provider="p")
    callback(fake)

    recorded = list(_iter_all_events(napmem_home))
    assert [e.event_type for e in recorded] == [EventType.TOOL_FAILED]
    assert "boom" in recorded[0].payload["error"]


def test_unmapped_event_kind_is_not_silently_dropped_but_logged(
    napmem_home: Path, recorder: EventRecorder, caplog
):
    from napmem.cli.main import _iter_all_events

    class SomeUnknownEvent:
        id = "unknown-1"

    callback = OpenHandsCaptureCallback(recorder, model="m", provider="p")
    with caplog.at_level("DEBUG", logger="napmem.adapters.openhands"):
        callback(SomeUnknownEvent())

    assert list(_iter_all_events(napmem_home)) == []
    assert any("unmapped" in rec.message for rec in caplog.records)
