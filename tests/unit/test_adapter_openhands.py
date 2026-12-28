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

import sys
import uuid
from pathlib import Path

import pytest

openhands_sdk = pytest.importorskip("openhands.sdk")

from napmem.events.envelope import EventType  # noqa: E402
from napmem.recorder import EventRecorder  # noqa: E402
from napmem.adapters.openhands import (  # noqa: E402
    OpenHandsCaptureCallback,
    TerminalEchoCallback,
    captured_conversation,
)
from napmem.cli import main as cli_main  # noqa: E402
from napmem.session_registry import record_session as record_resumable_session  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

runner = CliRunner()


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
    return [Event.model_validate_json(f.read_text(encoding="utf-8")) for f in files]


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


# --------------------------------------------------------------------------
# TerminalEchoCallback: printing only, never touches capture/disk
# --------------------------------------------------------------------------


def test_terminal_echo_prints_assistant_message_and_skips_user(fixtures_dir: Path, capsys):
    events = _load_fixture_events(fixtures_dir)
    echo = TerminalEchoCallback()
    for ev in events:
        echo(ev)

    out = capsys.readouterr().out
    # The one MessageEvent in this fixture set is the user's -- must not be echoed.
    message_events = [e for e in events if type(e).__name__ == "MessageEvent"]
    assert len(message_events) == 1
    assert getattr(message_events[0], "source", None) == "user"
    assert "assistant: PONG" in out        # the agent's answer arrives as a `finish` call and must be SHOWN
    assert "user:" not in out and "ping" not in out.lower().replace("pong", "")


class _FakeContent:
    type = "text"

    def __init__(self, text):
        self.text = text


class _FakeLLMMessage:
    def __init__(self, text):
        self.content = [_FakeContent(text)]

    def model_dump(self, mode="json"):
        return {"content": [{"type": "text", "text": c.text} for c in self.content]}


class _FakeAssistantMessageEventImpl:
    # The real SDK's MessageEvent.source for the model's own turn is
    # "agent", not "assistant" -- confirmed against a live captured
    # session's message.assistant payload ({"source": "agent"}).
    source = "agent"

    def __init__(self, text):
        self.llm_message = _FakeLLMMessage(text)


# Dispatch keys off type(event).__name__, so this must be literally named
# "MessageEvent" -- same convention as _FakeUserRejectObservation above.
_FakeAssistantMessageEvent = type("MessageEvent", (_FakeAssistantMessageEventImpl,), {})


def test_terminal_echo_prints_assistant_text_for_assistant_message():
    echo = TerminalEchoCallback()
    import io
    import contextlib

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        echo(_FakeAssistantMessageEvent("here is my plan"))

    assert "assistant: here is my plan" in buf.getvalue()


def test_terminal_echo_prints_tool_invocation(fixtures_dir: Path, capsys):
    events = _load_fixture_events(fixtures_dir)
    echo = TerminalEchoCallback()
    for ev in events:
        echo(ev)

    out = capsys.readouterr().out
    action_events = [e for e in events if type(e).__name__ == "ActionEvent"]
    assert len(action_events) == 1
    assert getattr(action_events[0], "tool_name", None) == "finish"
    # A finish call is shown as the assistant's reply, not as a bare "[tool] finish" line that hides the answer.
    assert "[tool] finish" not in out and "assistant: PONG" in out


class _FakeErrorObservationEventImpl:
    tool_name = "terminal"
    observation = {"is_error": True}


_FakeErrorObservationEvent = type("ObservationEvent", (_FakeErrorObservationEventImpl,), {})


def test_terminal_echo_prints_tool_failure_when_is_error():
    echo = TerminalEchoCallback()
    import io
    import contextlib

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        echo(_FakeErrorObservationEvent())

    assert "terminal failed" in buf.getvalue()


def test_terminal_echo_prints_rejection(capsys):
    fake = _FakeUserRejectObservation(tool_name="terminal")
    echo = TerminalEchoCallback()
    echo(fake)
    out = capsys.readouterr().out
    assert "rejected" in out
    assert "user said no" in out


def test_terminal_echo_prints_agent_error(capsys):
    fake = _FakeAgentErrorEvent(tool_name="terminal")
    echo = TerminalEchoCallback()
    echo(fake)
    out = capsys.readouterr().out
    assert "[error]" in out
    assert "boom" in out


class _BrokenMessageEventImpl:
    source = "agent"

    @property
    def llm_message(self):
        raise RuntimeError("boom")


_BrokenMessageEvent = type("MessageEvent", (_BrokenMessageEventImpl,), {})


def test_terminal_echo_never_raises_on_handler_exception(caplog):
    echo = TerminalEchoCallback()
    with caplog.at_level("DEBUG", logger="napmem.adapters.openhands"):
        echo(_BrokenMessageEvent())  # must not raise

    assert any("failed to render" in rec.message for rec in caplog.records)


# --------------------------------------------------------------------------
# captured_conversation: conversation_id / session_id threading (resume)
# --------------------------------------------------------------------------


class _FakeState:
    def __init__(self, conv_id: str) -> None:
        self.id = conv_id


class _FakeConversation:
    def __init__(self, **kwargs) -> None:
        self.state = _FakeState(kwargs.get("conversation_id") or "fresh-uuid")

    def close(self) -> None:
        pass


def test_captured_conversation_threads_conversation_id_and_session_id(
    monkeypatch, napmem_home: Path
) -> None:
    captured_kwargs: dict = {}

    def fake_conversation(agent=None, workspace=None, **kwargs):
        captured_kwargs.update(kwargs)
        return _FakeConversation(**kwargs)

    monkeypatch.setattr("openhands.sdk.Conversation", fake_conversation)

    with captured_conversation(
        agent=object(),
        workspace="/tmp/ws",
        home=napmem_home,
        session_id="resumed-session",
        conversation_id="11111111-2222-3333-4444-555555555555",
    ) as session:
        assert session.session_id == "resumed-session"

    # OpenHands needs a uuid.UUID (it uses conversation_id.hex for the
    # persistence dir), so the adapter converts the stored string.
    assert captured_kwargs["conversation_id"] == uuid.UUID("11111111-2222-3333-4444-555555555555")


def test_captured_conversation_without_conversation_id_leaves_openhands_to_mint(
    monkeypatch, napmem_home: Path
) -> None:
    captured_kwargs: dict = {}

    def fake_conversation(agent=None, workspace=None, **kwargs):
        captured_kwargs.update(kwargs)
        return _FakeConversation(**kwargs)

    monkeypatch.setattr("openhands.sdk.Conversation", fake_conversation)

    with captured_conversation(
        agent=object(),
        workspace="/tmp/ws",
        home=napmem_home,
    ) as session:
        assert session.conversation.state.id == "fresh-uuid"

    assert "conversation_id" not in captured_kwargs


def test_captured_conversation_rejects_malformed_conversation_id(
    monkeypatch, napmem_home: Path
) -> None:
    monkeypatch.setattr("openhands.sdk.Conversation", _FakeConversation)
    with pytest.raises(ValueError):
        with captured_conversation(
            agent=object(),
            workspace="/tmp/ws",
            home=napmem_home,
            conversation_id="not-a-uuid",
        ):
            pass


# --------------------------------------------------------------------------
# chat --resume: look up the stored session and thread resume metadata
# --------------------------------------------------------------------------


def test_chat_resume_unknown_session_errors(napmem_home: Path, monkeypatch) -> None:
    monkeypatch.setattr("napmem.cli.main._build_openhands_agent", lambda resolved: object())
    res = runner.invoke(
        cli_main.app,
        ["chat", "--resume", "does-not-exist", "--model", "deepseek/deepseek-chat"],
    )
    assert res.exit_code == 1
    assert "no resumable session 'does-not-exist'" in res.output


def test_chat_resume_reuses_stored_identity(napmem_home: Path, monkeypatch) -> None:
    workspace = napmem_home / "ws"
    workspace.mkdir(parents=True)
    persistence_base = napmem_home / "state"
    record_resumable_session(
        "resumed-session",
        openhands_conversation_id="11111111-2222-3333-4444-555555555555",
        workspace=str(workspace),
        persistence_dir=str(persistence_base),
        home=napmem_home,
    )

    kwargs_seen: dict = {}

    class FakeSessionContext:
        def __enter__(self):
            class _S:
                session_id = "resumed-session"
                conversation = _FakeConversation()
            return _S()

        def __exit__(self, *exc):
            return False

    def fake_captured_conversation(**kwargs):
        kwargs_seen.update(kwargs)
        return FakeSessionContext()

    monkeypatch.setattr("napmem.adapters.openhands.captured_conversation", fake_captured_conversation)
    monkeypatch.setattr("napmem.cli.main._build_openhands_agent", lambda resolved: object())
    # Don't actually assemble/extract at the end.
    monkeypatch.setattr(
        "napmem.cli.main.assemble_new_events", lambda *a, **k: (_ for _ in ()).throw(ValueError("boom"))
    )

    # Provide a model so resolution doesn't need a default profile.
    res = runner.invoke(cli_main.app, ["chat", "--resume", "resumed-session", "--model", "deepseek/deepseek-chat"])
    assert res.exit_code == 0, res.output

    assert kwargs_seen.get("session_id") == "resumed-session"
    assert kwargs_seen.get("conversation_id") == "11111111-2222-3333-4444-555555555555"
    assert kwargs_seen.get("workspace") == str(workspace)
    assert kwargs_seen.get("persistence_dir") == str(persistence_base)
    assert "[resumed session]" in res.output


# --------------------------------------------------------------------------
# workspaces list: aggregate unique workspaces from the resume registry
# --------------------------------------------------------------------------


def test_workspaces_list_empty(napmem_home: Path) -> None:
    res = runner.invoke(cli_main.app, ["workspaces", "list"])
    assert res.exit_code == 0, res.output
    assert "no workspaces yet" in res.output


def test_workspaces_list_aggregates_unique_dirs(napmem_home: Path) -> None:
    record_resumable_session(
        "s1", openhands_conversation_id="1" * 36, workspace=str(napmem_home / "ws-a"),
        persistence_dir=str(napmem_home / "state-a"), home=napmem_home,
    )
    record_resumable_session(
        "s2", openhands_conversation_id="2" * 36, workspace=str(napmem_home / "ws-b"),
        persistence_dir=str(napmem_home / "state-b"), home=napmem_home,
    )
    # Second use of ws-a collapses to one row with session_count=2.
    record_resumable_session(
        "s3", openhands_conversation_id="3" * 36, workspace=str(napmem_home / "ws-a"),
        persistence_dir=str(napmem_home / "state-a"), home=napmem_home,
    )

    res = runner.invoke(cli_main.app, ["workspaces", "list"])
    assert res.exit_code == 0, res.output
    out = res.output
    # ws-a was used most recently (recorded last), so it lists first.
    assert out.index(str(napmem_home / "ws-a")) < out.index(str(napmem_home / "ws-b"))
    assert "sessions=2" in out.split(str(napmem_home / "ws-a"))[1]
    assert "sessions=1" in out.split(str(napmem_home / "ws-b"))[1]


# --------------------------------------------------------------------------
# chat in-session commands: /mcp list and !<shell escape>
# --------------------------------------------------------------------------


def _drive_chat_loop(napmem_home: Path, monkeypatch, scripted_inputs: list[str], *, incognito: bool = True):
    """Run chat with a faked input stream and faked conversation/no-extract.

    Returns the CliRunner result so assertions can check captured output.
    """
    import builtins

    fake = iter(scripted_inputs)
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(fake))

    class FakeSessionContext:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            class _S:
                session_id = "chat-loop-session"
                conversation = _FakeConversation()
            return _S()

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr("napmem.cli.main._build_openhands_agent", lambda resolved: object())
    monkeypatch.setattr("napmem.adapters.openhands.captured_conversation", FakeSessionContext)
    monkeypatch.setattr(
        "napmem.cli.main.assemble_new_events", lambda *a, **k: (_ for _ in ()).throw(ValueError("boom"))
    )
    args = ["chat", "--no-extract", "--model", "deepseek/deepseek-chat"]
    if incognito:
        args.insert(1, "--incognito")
    return runner.invoke(cli_main.app, args)


def test_chat_slash_mcp_lists_registered_servers(napmem_home: Path, monkeypatch) -> None:
    cli_main.mcp_mod.add_server("fs", command="npx", args=["server-fs"], home=napmem_home)

    res = _drive_chat_loop(napmem_home, monkeypatch, ["/mcp", "exit"])
    assert res.exit_code == 0, res.output
    assert "fs" in res.output
    assert "stdio" in res.output


def test_chat_slash_mcp_empty_state(napmem_home: Path, monkeypatch) -> None:
    res = _drive_chat_loop(napmem_home, monkeypatch, ["/mcp", "exit"])
    assert "no MCP servers registered" in res.output


def test_chat_slash_workspaces_shows_current_session_workspace(napmem_home: Path, monkeypatch) -> None:
    # A non-incognito session records its own workspace as soon as it opens, so by the time
    # /workspaces runs there is always at least the default `~/napmem` entry.
    res = _drive_chat_loop(napmem_home, monkeypatch, ["/workspaces", "exit"], incognito=False)
    assert res.exit_code == 0, res.output
    assert str(Path.home() / "napmem") in res.output
    assert "sessions=1" in res.output
    assert "/workspaces" not in res.output  # handled locally, never sent to the agent


def test_chat_slash_workspaces_lists_known_workspaces(napmem_home: Path, monkeypatch) -> None:
    record_resumable_session(
        "ws1", openhands_conversation_id="1" * 36, workspace=str(napmem_home / "ws-a"),
        persistence_dir=str(napmem_home / "state"), home=napmem_home,
    )
    record_resumable_session(
        "ws2", openhands_conversation_id="2" * 36, workspace=str(napmem_home / "ws-b"),
        persistence_dir=str(napmem_home / "state"), home=napmem_home,
    )

    res = _drive_chat_loop(napmem_home, monkeypatch, ["/workspaces", "exit"])
    assert res.exit_code == 0, res.output
    assert str(napmem_home / "ws-a") in res.output
    assert str(napmem_home / "ws-b") in res.output
    assert "sessions=1" in res.output


def test_chat_slash_rename_sets_title_and_warns_when_unsupported(napmem_home: Path, monkeypatch) -> None:
    titles = []
    monkeypatch.setattr(
        "napmem.cli.termtitle.set_terminal_title", lambda title, stream=None: titles.append(title) or True
    )

    res = _drive_chat_loop(napmem_home, monkeypatch, ["/rename my session", "exit"])
    assert res.exit_code == 0, res.output
    assert titles == ["my session"]
    assert "terminal title set to: my session" in res.output

    # Bare /rename prints usage and writes nothing; a non-writable title is reported.
    monkeypatch.setattr("napmem.cli.termtitle.set_terminal_title", lambda title, stream=None: False)
    res = _drive_chat_loop(napmem_home, monkeypatch, ["/rename", "/rename nope", "exit"])
    assert "usage: /rename <title>" in res.output
    assert "not supported" in res.output


def test_chat_bang_runs_host_command_in_workspace(napmem_home: Path, monkeypatch) -> None:
    res = _drive_chat_loop(napmem_home, monkeypatch, ["!echo hello-from-workspace", "/mcp", "exit"])
    assert res.exit_code == 0, res.output
    assert "hello-from-workspace" in res.output


def test_chat_bang_reports_nonzero_exit(napmem_home: Path, monkeypatch) -> None:
    res = _drive_chat_loop(napmem_home, monkeypatch, ["!exit 3", "exit"])
    assert "exit status 3" in res.output


def test_chat_bang_streams_stdout_and_stderr(napmem_home: Path, monkeypatch) -> None:
    # Both streams must flow through into the session. The old
    # capture_output+replay implementation withheld stderr too, so assert both
    # appear. The threaded reader is what keeps a mixed stdio burst from
    # deadlocking the chat loop.
    res = _drive_chat_loop(
        napmem_home, monkeypatch, ["!echo OUT-LINE; echo ERR-LINE 1>&2", "exit"]
    )
    assert res.exit_code == 0, res.output
    assert "OUT-LINE" in res.output
    assert "ERR-LINE" in res.output


def test_chat_bang_streams_output_produced_before_exit(napmem_home: Path, monkeypatch) -> None:
    # Regression: output emitted partway through a long-running command must be
    # delivered, not dropped when the process later exits (the buffered
    # capture path delivered it, but only *after* exit -- invisible vs. a
    # session that never returns). All three lines must be present.
    # A Python one-liner instead of `printf; sleep; echo`: identical meaning under
    # /bin/sh and cmd.exe, so this test runs on Windows, Linux and WSL.
    cmd = f"\"{sys.executable}\" -c \"import time;print('line-A',flush=True);time.sleep(1);print('line-B')\""
    res = _drive_chat_loop(napmem_home, monkeypatch, [f"!{cmd}", "exit"])
    assert res.exit_code == 0, res.output
    assert "line-A" in res.output
    assert "line-B" in res.output


def test_set_model_changes_attribution_of_later_events(napmem_home: Path, recorder: EventRecorder, fixtures_dir: Path):
    """After a mid-session /profile switch the callback must name the new model."""
    from napmem.query import iter_all_events

    system_prompt_event = _load_fixture_events(fixtures_dir)[0]
    callback = OpenHandsCaptureCallback(recorder, model="model-a", provider="prov-a", profile_name="a")
    callback(system_prompt_event)
    callback.set_model("model-b", "prov-b", "b")
    callback(system_prompt_event)

    metas = [
        e.payload for e in iter_all_events(napmem_home) if e.event_type == EventType.MODEL_REQUEST_METADATA
    ]
    assert [(m["model"], m["provider"], m["profile_name"]) for m in metas] == [
        ("model-a", "prov-a", "a"),
        ("model-b", "prov-b", "b"),
    ]


# --------------------------------------------------------------------------
# In-chat feedback shortcuts (/good, /rate, /correct, /accept, ...) with REAL capture
# --------------------------------------------------------------------------


def _drive_chat_with_capture(napmem_home: Path, monkeypatch, scripted_inputs: list[str], seed) -> object:
    """Like _drive_chat_loop but NOT incognito: ``seed(recorder)`` pre-records what the agent 'did'."""
    import builtins

    fake = iter(scripted_inputs)
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(fake))

    class FakeSessionContext:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            recorder = EventRecorder(source_harness="openhands", session_id="chat-loop-session", home=napmem_home)
            seed(recorder)
            recorder.close()

            class _S:
                session_id = "chat-loop-session"
                conversation = _FakeConversation()
                callback = None

            return _S()

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr("napmem.cli.main._build_openhands_agent", lambda resolved: object())
    monkeypatch.setattr("napmem.adapters.openhands.captured_conversation", FakeSessionContext)
    monkeypatch.setattr("napmem.cli.main.assemble_new_events", lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
    return runner.invoke(cli_main.app, ["chat", "--no-extract", "--model", "deepseek/deepseek-chat"])


def _seed_answer_and_patch(rec: EventRecorder) -> None:
    import json

    rec.record(EventType.MESSAGE_USER, payload={"text": "fix it"})
    rec.record(EventType.PATCH_PROPOSED, payload={"tool_name": "file_editor", "command": "str_replace", "path": "util.py"},
               large_payload=json.dumps({"path": "util.py"}), large_payload_content_type="application/json")
    rec.record(EventType.TOOL_INVOKED, payload={"tool_name": "finish", "tool_call_id": "c1"},
               large_payload=json.dumps({"message": "done: fixed util.py", "kind": "FinishAction"}), large_payload_content_type="application/json")


def _signal_events(home: Path):
    from napmem.query import iter_all_events

    kinds = {EventType.USER_RATING, EventType.USER_CORRECTION, EventType.PATCH_ACCEPTED, EventType.PATCH_REJECTED, EventType.PATCH_EDITED}
    return [e for e in iter_all_events(home) if e.event_type in kinds]


def test_chat_feedback_shortcuts_record_real_annotations(napmem_home: Path, monkeypatch) -> None:
    res = _drive_chat_with_capture(
        napmem_home, monkeypatch,
        ["/good", "/rate 2 too slow", "/accept", "/reject", "/correct the answer I wanted", "/signals", "exit"],
        _seed_answer_and_patch,
    )
    assert res.exit_code == 0, res.output
    events = _signal_events(napmem_home)
    got = sorted(e.event_type.value for e in events)
    assert got == ["patch.accepted", "patch.rejected", "user.correction", "user.rating", "user.rating"]
    ratings = sorted(e.payload["score"] for e in events if e.event_type == EventType.USER_RATING)
    assert ratings == [2, 5]
    assert "rated the last answer 5/5" in res.output and "conflicting ratings" in res.output
    assert "accepted the last proposed change to util.py" in res.output
    assert "rated good 1, bad 1" in res.output and "corrected 1" in res.output
    assert "/good" not in res.output.replace("/good,", "")          # handled locally, never sent to the agent


def test_chat_multiline_correction_and_edit(napmem_home: Path, monkeypatch) -> None:
    res = _drive_chat_with_capture(
        napmem_home, monkeypatch,
        ["/correct", "line one of the fix", "line two", ".", "/edit", "my edited patch", ".", "/edit", ".", "exit"],
        _seed_answer_and_patch,
    )
    assert res.exit_code == 0, res.output
    from napmem.artifacts.store import ArtifactStore
    from napmem.config import artifacts_root

    store = ArtifactStore(artifacts_root(napmem_home))
    by_type = {e.event_type: store.get(e.artifact_ref.sha256).decode() for e in _signal_events(napmem_home)}
    assert by_type[EventType.USER_CORRECTION] == "line one of the fix\nline two"
    assert by_type[EventType.PATCH_EDITED] == "my edited patch"
    assert "cancelled: no text given" in res.output                 # an empty block cancels


def test_chat_feedback_edge_cases(napmem_home: Path, monkeypatch) -> None:
    res = _drive_chat_with_capture(napmem_home, monkeypatch, ["/rate", "/rate banana", "/rate 9", "/good", "/accept", "/signals", "exit"], lambda rec: None)
    assert res.exit_code == 0, res.output
    assert "usage: /rate <1-5>" in res.output and "a rating is a whole number 1-5" in res.output
    assert "reply first" in res.output and "no file change has been proposed" in res.output
    assert "nothing yet" in res.output and _signal_events(napmem_home) == []


def test_chat_feedback_is_refused_in_incognito(napmem_home: Path, monkeypatch) -> None:
    res = _drive_chat_loop(napmem_home, monkeypatch, ["/good", "/correct", "/signals", "exit"])
    assert res.exit_code == 0, res.output
    assert res.output.count("incognito session: nothing is recorded") == 3
    assert not (napmem_home / "events").exists() or _signal_events(napmem_home) == []


def test_chat_help_lists_the_new_commands(napmem_home: Path, monkeypatch) -> None:
    res = _drive_chat_loop(napmem_home, monkeypatch, ["/help", "exit"])
    for cmd in ("/rate", "/good", "/bad", "/correct", "/accept", "/reject", "/edit", "/signals", "/profile", "/archive", "/rename", "!<command>"):
        assert cmd in res.output


# --------------------------------------------------------------------------
# First-run onboarding inside `napmem chat` (no profile, no flags)
# --------------------------------------------------------------------------


def _onboarding_chat(napmem_home: Path, monkeypatch, tmp_path: Path, *, interactive: bool, answers: list[str], env_key=None):
    import builtins

    from napmem.cli import onboarding as O
    from napmem.cli import profiles as P
    from openhands.sdk.llm import LLMProfileStore

    store_dir = tmp_path / "ohprofiles"
    monkeypatch.setattr(P, "_profile_store", lambda base_dir=None: LLMProfileStore(base_dir=store_dir))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    if env_key:
        monkeypatch.setenv("DEEPSEEK_API_KEY", env_key)
    monkeypatch.setattr(O, "interactive", lambda: interactive)
    monkeypatch.setattr(O, "fetch_json", lambda url, headers, timeout=15.0: {"data": [{"id": "deepseek-chat"}, {"id": "deepseek-flash"}]})
    feed = iter(answers)

    def typed(prompt: str = "") -> str:
        try:
            return next(feed)
        except StopIteration:
            raise EOFError from None          # what Ctrl-D does at a real prompt

    monkeypatch.setattr("getpass.getpass", typed)
    monkeypatch.setattr(builtins, "input", typed)

    built = {}

    def fake_agent(resolved):
        built["resolved"] = resolved
        return object()

    class Ctx:
        def __init__(self, *a, **k):
            built["ctx"] = k

        def __enter__(self):
            class _S:
                session_id = "s"
                conversation = _FakeConversation()
                callback = None
            return _S()

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr("napmem.cli.main._build_openhands_agent", fake_agent)
    monkeypatch.setattr("napmem.adapters.openhands.captured_conversation", Ctx)
    monkeypatch.setattr("napmem.cli.main.assemble_new_events", lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
    res = runner.invoke(cli_main.app, ["chat", "--incognito", "--no-extract", "--new", "--workspace", str(tmp_path / "ws")])
    return res, built, P, store_dir


def test_chat_with_no_model_walks_through_setup_in_the_console(napmem_home: Path, monkeypatch, tmp_path: Path) -> None:
    # key found in the env -> provider 1 (deepseek), model 2, then in chat: exit
    res, built, P, _ = _onboarding_chat(napmem_home, monkeypatch, tmp_path, interactive=True,
                                        answers=["1", "2", "exit"], env_key="sk-env")
    assert res.exit_code == 0, res.output
    assert "No model is set up yet" in res.output and "Saved profile 'deepseek'" in res.output
    assert built["resolved"].model == "deepseek/deepseek-flash" and built["resolved"].api_key == "sk-env"
    assert "sk-env" not in res.output
    # and the NEXT start is silent: the default profile resolves with no questions
    assert P.resolve_llm(napmem_home).profile_name == "deepseek"


def test_chat_with_no_model_and_no_terminal_keeps_the_plain_error(napmem_home: Path, monkeypatch, tmp_path: Path) -> None:
    res, built, P, _ = _onboarding_chat(napmem_home, monkeypatch, tmp_path, interactive=False, answers=[])
    assert res.exit_code == 1 and "no default profile is set" in res.output and "in a terminal" in res.output
    assert "resolved" not in built


def test_chat_setup_cancelled_saves_nothing(napmem_home: Path, monkeypatch, tmp_path: Path) -> None:
    res, built, P, store_dir = _onboarding_chat(napmem_home, monkeypatch, tmp_path, interactive=True, answers=[], env_key="sk")
    assert res.exit_code == 1 and "setup cancelled" in res.output and "resolved" not in built
    assert not store_dir.exists() or not list(store_dir.glob("*.json"))


# --------------------------------------------------------------------------
# /model and /profile: the LIVE switch (agent swap, capture event, saved profiles)
# --------------------------------------------------------------------------


class _SwitchAgent:
    """Stands in for the frozen pydantic Agent: model_copy(update=...) returns a changed copy."""

    def __init__(self, llm=None, system_prompt=None):
        self.llm, self.system_prompt = llm, system_prompt

    def model_copy(self, update):
        new = _SwitchAgent(self.llm, self.system_prompt)
        for k, v in update.items():
            setattr(new, k, v)
        return new


def _switch_chat(napmem_home: Path, monkeypatch, tmp_path: Path, answers: list[str], *, env: dict | None = None,
                 saved: tuple = (("deepseek", "deepseek/deepseek-chat", "dk"),), models=("gpt-4o", "gpt-4o-mini")):
    import builtins
    import types

    from napmem.cli import onboarding as O
    from napmem.cli import profiles as P
    from openhands.sdk.llm import LLMProfileStore

    store_dir = tmp_path / "ohprofiles"
    monkeypatch.setattr(P, "_profile_store", lambda base_dir=None: LLMProfileStore(base_dir=store_dir))
    for var in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    for i, (name, model, key) in enumerate(saved):
        P.save_profile(name, model, api_key=key, home=napmem_home)
        if i == 0:
            P.use_profile(name, home=napmem_home)
    monkeypatch.setattr(O, "interactive", lambda: True)
    monkeypatch.setattr(O, "fetch_json", lambda url, headers, timeout=15.0: {"data": [{"id": m} for m in models]})
    feed = iter(answers)

    def typed(prompt: str = "") -> str:
        try:
            return next(feed)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("getpass.getpass", typed)
    monkeypatch.setattr(builtins, "input", typed)

    seen = types.SimpleNamespace(conversation=None, callback_calls=[], first_agent=None)

    def fake_agent(resolved):
        seen.first_agent = _SwitchAgent(llm=P.build_llm(resolved), system_prompt=resolved.system_prompt)
        return seen.first_agent

    class Ctx:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            conv = _FakeConversation()
            conv.agent, conv.send_message, conv.run = seen.first_agent, (lambda m: None), (lambda: None)
            seen.conversation = conv
            rec = EventRecorder(source_harness="openhands", session_id="switch-session", home=napmem_home)
            cb = types.SimpleNamespace(set_model=lambda *a: seen.callback_calls.append(a))
            seen.recorder = rec
            return types.SimpleNamespace(session_id="switch-session", conversation=conv, recorder=rec, callback=cb)

        def __exit__(self, *exc):
            seen.recorder.close()
            return False

    monkeypatch.setattr("napmem.cli.main._build_openhands_agent", fake_agent)
    monkeypatch.setattr("napmem.adapters.openhands.captured_conversation", Ctx)
    monkeypatch.setattr("napmem.cli.main.assemble_new_events", lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
    res = runner.invoke(cli_main.app, ["chat", "--no-extract", "--new", "--workspace", str(tmp_path / "ws")])
    return res, seen, P


def _switch_events(home: Path):
    from napmem.query import iter_all_events

    return [e.payload for e in iter_all_events(home)
            if e.event_type == EventType.MODEL_REQUEST_METADATA and e.payload.get("reason")]


def test_chat_model_command_switches_provider_and_can_become_the_default(napmem_home: Path, monkeypatch, tmp_path: Path) -> None:
    # menu: deepseek (saved key) = 1, openai (key in env) = 2; pick openai, first model, make default, exit
    res, seen, P = _switch_chat(napmem_home, monkeypatch, tmp_path, ["/model", "2", "1", "y", "exit"], env={"OPENAI_API_KEY": "sk-o"})
    assert res.exit_code == 0, res.output
    assert "key saved in profile 'deepseek'" in res.output and "key found in $OPENAI_API_KEY" in res.output
    assert "current model: deepseek/deepseek-chat" in res.output
    assert seen.conversation.agent.llm.model == "openai/gpt-4o"                 # the live conversation really switched
    assert seen.first_agent.llm.model == "deepseek/deepseek-chat"               # (the frozen original was copied, not mutated)
    assert seen.callback_calls == [("openai/gpt-4o", "openai", "openai")]
    assert _switch_events(napmem_home) == [{"model": "openai/gpt-4o", "provider": "openai", "profile_name": "openai", "reason": "model_switch"}]
    assert "switched to 'openai' (openai/gpt-4o)" in res.output and "'openai' is now your default" in res.output
    assert P.resolve_llm(napmem_home).profile_name == "openai"
    assert {r["name"] for r in P.list_profiles(napmem_home)} == {"deepseek", "openai"}
    assert "sk-o" not in res.output


def test_chat_model_with_a_provider_name_skips_the_menu_and_stays_session_only(napmem_home: Path, monkeypatch, tmp_path: Path) -> None:
    res, seen, P = _switch_chat(napmem_home, monkeypatch, tmp_path, ["/model opena", "2", "n", "exit"], env={"OPENAI_API_KEY": "sk-o"})
    assert res.exit_code == 0, res.output
    assert "Switch to which provider?" not in res.output                         # "opena" is a unique prefix of openai
    assert seen.conversation.agent.llm.model == "openai/gpt-4o-mini"
    assert P.resolve_llm(napmem_home).profile_name == "deepseek"                 # default unchanged


def test_chat_model_unknown_provider_shows_the_full_list_and_cancel_keeps_the_model(napmem_home: Path, monkeypatch, tmp_path: Path) -> None:
    res, seen, P = _switch_chat(napmem_home, monkeypatch, tmp_path, ["/model zzz", "exit"])           # then input runs out = Ctrl-D at the menu
    assert res.exit_code == 0, res.output
    assert "'zzz' is not one provider name here" in res.output and "Switch to which provider?" in res.output
    assert "cancelled; still using deepseek/deepseek-chat" in res.output
    assert seen.conversation.agent is seen.first_agent and _switch_events(napmem_home) == []
    assert [r["name"] for r in P.list_profiles(napmem_home)] == ["deepseek"]


def test_chat_model_picking_a_model_that_is_already_saved_reuses_its_profile(napmem_home: Path, monkeypatch, tmp_path: Path) -> None:
    res, seen, P = _switch_chat(napmem_home, monkeypatch, tmp_path, ["/model deepseek", "1", "exit"], models=("deepseek-chat", "deepseek-flash"))
    assert res.exit_code == 0, res.output
    assert "switched to 'deepseek' (deepseek/deepseek-chat)" in res.output
    assert [r["name"] for r in P.list_profiles(napmem_home)] == ["deepseek"]       # no deepseek-2 clutter
    assert "Make it your default" not in res.output                               # it already is


def test_chat_model_new_model_on_the_same_provider_uses_the_saved_key_silently(napmem_home: Path, monkeypatch, tmp_path: Path) -> None:
    res, seen, P = _switch_chat(napmem_home, monkeypatch, tmp_path, ["/model deepseek", "2", "n", "exit"], models=("deepseek-chat", "deepseek-flash"))
    assert res.exit_code == 0, res.output
    assert seen.conversation.agent.llm.model == "deepseek/deepseek-flash"
    assert "Using the key saved in profile 'deepseek'" in res.output              # never asked for a key it already had
    assert {r["name"] for r in P.list_profiles(napmem_home)} == {"deepseek", "deepseek-2"}


def test_chat_profile_command_switches_the_live_conversation(napmem_home: Path, monkeypatch, tmp_path: Path) -> None:
    res, seen, P = _switch_chat(napmem_home, monkeypatch, tmp_path, ["/profile other", "/profile ghost", "exit"],
                                saved=(("deepseek", "deepseek/deepseek-chat", "dk"), ("other", "openai/gpt-4o", "ok")))
    assert res.exit_code == 0, res.output
    assert seen.conversation.agent.llm.model == "openai/gpt-4o"
    assert _switch_events(napmem_home) == [{"model": "openai/gpt-4o", "provider": "openai", "profile_name": "other", "reason": "profile_switch"}]
    assert "switched to 'other' (openai/gpt-4o)" in res.output and "ghost" in res.output


def test_chat_model_ambiguous_prefix_falls_back_to_the_full_list(napmem_home: Path, monkeypatch, tmp_path: Path) -> None:
    res, seen, P = _switch_chat(napmem_home, monkeypatch, tmp_path, ["/model open", "exit"])       # openai AND openrouter
    assert "'open' is not one provider name here" in res.output and "Switch to which provider?" in res.output
    assert seen.conversation.agent is seen.first_agent


def test_chat_extraction_failure_after_exit_is_one_line_not_a_traceback(napmem_home: Path, monkeypatch, tmp_path: Path) -> None:
    """A provider error (here a class napmem does not know: like litellm's auth error) must not crash the exit."""
    import types

    class ProviderAuthError(Exception):
        pass

    def boom(*a, **k):
        raise ProviderAuthError('Authentication Fails, Your api key: ****-key is invalid\n{"error": "long json ..."}')

    res, seen, P = _switch_chat(napmem_home, monkeypatch, tmp_path, ["exit"])
    # _switch_chat made assemble raise; now let assemble succeed and extraction fail
    monkeypatch.setattr("napmem.cli.main.assemble_new_events",
                        lambda *a, **k: (types.SimpleNamespace(derived_id="EP1", source_event_ids=["e1", "e2"]), 2))
    monkeypatch.setattr("napmem.cli.main.run_extraction", boom)
    import builtins
    monkeypatch.setattr(builtins, "input", lambda prompt="": "exit")
    res = runner.invoke(cli_main.app, ["chat", "--new", "--workspace", str(tmp_path / "ws2")])
    assert res.exit_code == 0, res.output
    assert "assembled episode EP1" in res.output
    assert "extraction failed (ProviderAuthError: Authentication Fails" in res.output and "the session itself is saved" in res.output
    assert "long json" not in res.output and "Traceback" not in res.output


def test_terminal_echo_routes_tool_traffic_to_activity_log(tmp_path, capsys):
    """With an ActivityLog, tool calls go to the file; assistant answers stay on stdout."""
    from napmem.activity import ActivityLog

    log_path = tmp_path / "activity.log"
    echo = TerminalEchoCallback(ActivityLog(log_path))
    import io
    import contextlib

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        echo(_FakeAssistantMessageEvent("here is the answer"))
        echo(_FakeErrorObservationEvent())

    printed = out.getvalue()
    # The answer is the conversation, so it stays on stdout; the tool failure does not.
    assert "assistant: here is the answer" in printed
    assert "terminal failed" not in printed
    text = log_path.read_text(encoding="utf-8")
    assert "terminal failed" in text


def test_chat_routes_tool_traffic_to_default_activity_file(napmem_home: Path, monkeypatch, tmp_path: Path) -> None:
    """End-to-end: a chat turn's tool calls land in NAPMEM_HOME/activity/<session>.log,
    the transcript still gets the assistant's answer, and the path is announced."""
    import builtins

    feed = iter(["hi", "exit"])

    def typed(prompt: str = "") -> str:
        try:
            return next(feed)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr(builtins, "input", typed)
    monkeypatch.setattr("napmem.cli.main._build_openhands_agent", lambda resolved: object())
    monkeypatch.setattr(
        "napmem.cli.main.assemble_new_events",
        lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")),
    )

    # A fake OpenHands Conversation that fires the capture+echo callbacks on run():
    # one tool action + its success observation, then the assistant's answer.
    from napmem.activity import default_path

    class _EchoConv:
        def __init__(self, agent=None, workspace=None, callbacks=None, **kw) -> None:
            self.state = _FakeState("conv-uuid")
            self._callbacks = list(callbacks or [])

        def send_message(self, text, *a, **k):
            pass

        def run(self):
            events = [
                _FakeActionEvent(tool_name="terminal"),
                _FakeOkObservationEvent(tool_name="terminal"),
                _FakeAssistantMessageEvent("all done, see the file"),
            ]
            for ev in events:
                for cb in self._callbacks:
                    cb(ev)

        def close(self) -> None:
            pass

    monkeypatch.setattr("openhands.sdk.Conversation", _EchoConv)

    res = runner.invoke(
        cli_main.app,
        ["chat", "--no-extract", "--new", "--model", "deepseek/deepseek-chat",
         "--workspace", str(tmp_path / "ws")],
    )
    assert res.exit_code == 0, res.output

    # Tool traffic is in the per-session activity file, not dumped to the terminal.
    out = res.output
    activity_dir = napmem_home / "activity"
    logs = list(activity_dir.glob("*.log"))
    assert logs, f"expected an activity log under {activity_dir}; output was:\n{out}"
    text = logs[0].read_text(encoding="utf-8")
    assert "[tool] terminal" in text
    assert f"activity -> {logs[0]}" in out or str(logs[0]) in out
    # The answer is still part of the conversation on the terminal.
    assert "all done, see the file" in out


class _FakeActionEventImpl:
    source = "agent"

    def __init__(self, tool_name: str) -> None:
        self.tool_name = tool_name
        self.tool_call_id = "c1"
        self.thought = []
        self.reasoning_content = None
        self.action = {"command": "ls"}
        self.id = "a1"
        self.parent_id = None


_FakeActionEvent = type("ActionEvent", (_FakeActionEventImpl,), {})


class _FakeOkObservationEventImpl:
    def __init__(self, tool_name: str) -> None:
        self.tool_name = tool_name
        self.observation = {"is_error": False, "content": "file1"}


_FakeOkObservationEvent = type("ObservationEvent", (_FakeOkObservationEventImpl,), {})


def test_chat_activity_off_creates_no_file(napmem_home: Path, monkeypatch, tmp_path: Path) -> None:
    import builtins
    _feed = iter(["hi", "exit"])
    def typed(prompt: str = "") -> str:
        try:
            return next(_feed)
        except StopIteration:
            raise EOFError from None
    monkeypatch.setattr(builtins, "input", typed)
    monkeypatch.setattr("napmem.cli.main._build_openhands_agent", lambda resolved: object())
    monkeypatch.setattr("napmem.cli.main.assemble_new_events",
                        lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))

    class _Conv:
        def __init__(self, agent=None, workspace=None, callbacks=None, **kw):
            self.state = _FakeState("conv")
            self.cb = list(callbacks or [])
        def send_message(self, *a, **k): pass
        def run(self):
            for ev in [_FakeActionEvent("terminal")]:
                for cb in self.cb:
                    cb(ev)
        def close(self): pass

    monkeypatch.setattr("openhands.sdk.Conversation", _Conv)
    res = runner.invoke(cli_main.app,
                        ["chat", "--activity", "off", "--no-extract", "--new",
                         "--model", "deepseek/deepseek-chat", "--workspace", str(tmp_path / "ws")])
    assert res.exit_code == 0, res.output
    assert not (napmem_home / "activity").exists() or not list((napmem_home / "activity").glob("*.log"))


def test_chat_first_turn_mcp_banner_is_diverted_to_activity_log(
    napmem_home: Path, monkeypatch, tmp_path: Path, capsys
) -> None:
    """The first turn is where the SDK connects MCP servers and their stdio
    banner is written to stderr. That banner must land in the activity log, not
    the terminal -- and later turns are unaffected."""
    import builtins
    import sys as _sys

    # A configured server so the first-turn stderr diversion is armed.
    from napmem import mcp as mcp_mod

    mcp_mod.add_server("ddg", command="uvx", args=["x"], home=napmem_home)

    _feed = iter(["hi", "again", "exit"])
    def typed(prompt: str = "") -> str:
        try:
            return next(_feed)
        except StopIteration:
            raise EOFError from None
    monkeypatch.setattr(builtins, "input", typed)
    monkeypatch.setattr("napmem.cli.main._build_openhands_agent", lambda resolved: object())
    monkeypatch.setattr("napmem.cli.main.assemble_new_events",
                        lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))

    turns = {"n": 0}

    class _Conv:
        def __init__(self, agent=None, workspace=None, callbacks=None, **kw):
            self.state = _FakeState("conv")
            self.cb = list(callbacks or [])
        def send_message(self, *a, **k):
            pass
        def run(self):
            turns["n"] += 1
            # Emulate the SDK's MCP connect banner on the first turn only.
            if turns["n"] == 1:
                print("DuckDuckGo MCP Server initialized:", file=_sys.stderr)
        def close(self):
            pass

    monkeypatch.setattr("openhands.sdk.Conversation", _Conv)
    res = runner.invoke(cli_main.app,
                        ["chat", "--no-extract", "--new", "--model", "deepseek/deepseek-chat",
                         "--workspace", str(tmp_path / "ws")])
    assert res.exit_code == 0, res.output

    captured = capsys.readouterr()
    streamed = res.output + captured.out + captured.err
    assert "DuckDuckGo MCP Server initialized" not in streamed, streamed
    logs = list((napmem_home / "activity").glob("*.log"))
    assert logs, "expected an activity log"
    assert "DuckDuckGo MCP Server initialized" in logs[0].read_text(encoding="utf-8")


def test_nsh_enables_tui_when_no_setting_saved_and_honors_explicit_off(napmem_home: Path, monkeypatch) -> None:
    from napmem.cli import nsh
    from napmem import settings

    seen = {}

    class _App:
        def __call__(self):
            import sys
            seen["argv"] = list(sys.argv)

    monkeypatch.setattr(nsh, "app", _App())
    # no saved setting -> TUI on
    monkeypatch.setattr("sys.argv", ["nsh"])
    nsh.main()
    assert "--tui" in seen["argv"]

    # explicit --no-tui wins
    monkeypatch.setattr("sys.argv", ["nsh", "--no-tui"])
    nsh.main()
    assert "--tui" not in seen["argv"]

    # saved tui off -> honored
    settings.set_value("tui", "off", napmem_home)
    monkeypatch.setattr("sys.argv", ["nsh"])
    nsh.main()
    assert "--tui" not in seen["argv"]

    # saved tui on -> on
    settings.set_value("tui", "on", napmem_home)
    monkeypatch.setattr("sys.argv", ["nsh"])
    nsh.main()
    assert "--tui" in seen["argv"]


def test_chat_exit_with_no_new_events_skips_extraction(napmem_home: Path, monkeypatch, tmp_path: Path) -> None:
    """When the cursor says there's nothing new, chat's exit must skip extraction
    entirely (no rework) and say so."""
    extraction_ran = {"n": 0}

    class FakeSessionContext:
        def __enter__(self):
            class _S:
                session_id = "sess-done"
                conversation = _FakeConversation()
                callback = None
                recorder = None
            return _S()
        def __exit__(self, *exc):
            return False

    monkeypatch.setattr("napmem.adapters.openhands.captured_conversation", lambda **k: FakeSessionContext())
    monkeypatch.setattr("napmem.cli.main._build_openhands_agent", lambda resolved: object())
    # Nothing new to assemble:
    monkeypatch.setattr("napmem.cli.main.assemble_new_events", lambda *a, **k: (None, 0))
    monkeypatch.setattr("napmem.cli.main.run_extraction",
                        lambda *a, **k: extraction_ran.__setitem__("n", extraction_ran["n"] + 1))
    import builtins
    monkeypatch.setattr(builtins, "input", lambda prompt="": (_ for _ in ()).throw(EOFError()))

    res = runner.invoke(cli_main.app, ["chat", "--new", "--model", "deepseek/deepseek-chat", "--workspace", str(tmp_path / "ws")])
    assert res.exit_code == 0, res.output
    assert "no new events since the last assembly" in res.output
    assert extraction_ran["n"] == 0


def test_resume_restores_the_session_model(napmem_home: Path, monkeypatch, tmp_path: Path) -> None:
    """Resuming must rebuild the agent with the model the session was using,
    not the default profile."""
    import builtins
    from napmem.session_registry import record_session

    workspace = tmp_path / "ws"; workspace.mkdir()
    persistence = napmem_home / "state"
    # A default profile exists (DeepSeek) -- the common case -- so the session
    # resolves to it first, then must be restored to the recorded SubQ model.
    from napmem.cli import profiles as _P
    _P.save_profile("default-model", "deepseek/deepseek-chat", provider="deepseek",
                    api_key="sk-d", home=napmem_home)
    _P.use_profile("default-model", home=napmem_home)
    record_session("resume-me", openhands_conversation_id="11111111-2222-3333-4444-555555555555",
                   workspace=str(workspace), persistence_dir=str(persistence),
                   model="subq/subq-savant-1.4", provider="subq", profile_name="subq-savant",
                   home=napmem_home)

    built = {}

    class FakeSessionContext:
        def __enter__(self):
            class _S:
                session_id = "resume-me"
                conversation = _FakeConversation()
                callback = None
                recorder = None
            return _S()
        def __exit__(self, *exc):
            return False

    def fake_agent(resolved):
        built["model"] = resolved.model
        return object()

    monkeypatch.setattr("napmem.adapters.openhands.captured_conversation", lambda **k: FakeSessionContext())
    monkeypatch.setattr("napmem.cli.main._build_openhands_agent", fake_agent)
    monkeypatch.setattr("napmem.cli.main.assemble_new_events", lambda *a, **k: (None, 0))
    monkeypatch.setattr(builtins, "input", lambda prompt="": (_ for _ in ()).throw(EOFError()))

    res = runner.invoke(cli_main.app, ["chat", "--resume", "resume-me"])
    assert res.exit_code == 0, res.output
    # The agent was built (at least once) with the restored SubQ model.
    assert built.get("model") == "subq/subq-savant-1.4"


def test_system_prompt_report_shows_override_and_builtin_note():
    """`/system-prompt` shows the effective instruction block, honestly noting
    when it's OpenHands' built-in template rather than an override."""
    from napmem.adapters.openhands import system_prompt_report

    class WithOverride:
        system_prompt = "PLAN FIRST. Do not edit files."

    out = system_prompt_report(WithOverride(), mode="plan", tool_count=4)
    assert "mode: plan" in out and "tools: 4" in out
    assert "PLAN FIRST. Do not edit files." in out
    assert "re-sent on every model call" in out        # the stateless reminder

    class NoOverride:
        system_prompt = None

    out2 = system_prompt_report(NoOverride())
    assert "OpenHands' built-in system prompt template" in out2


def test_chat_keyboard_interrupt_cancels_the_turn_and_keeps_the_session(
    napmem_home: Path, monkeypatch, tmp_path: Path
) -> None:
    """Ctrl-C mid-turn (KeyboardInterrupt out of run()) cancels the run instead of
    killing the session, and the conversation is asked to interrupt so its state
    settles (a bare KeyboardInterrupt leaves the SDK state stuck RUNNING)."""
    import builtins

    _feed = iter(["first", "second", "exit"])

    def typed(prompt: str = "") -> str:
        try:
            return next(_feed)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr(builtins, "input", typed)
    monkeypatch.setattr("napmem.cli.main._build_openhands_agent", lambda resolved: object())
    monkeypatch.setattr(
        "napmem.cli.main.assemble_new_events",
        lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")),
    )

    calls = {"run": 0, "interrupt": 0, "sent": []}

    class _Conv:
        def __init__(self, agent=None, workspace=None, callbacks=None, **kw):
            self.state = _FakeState("conv")
            self.cb = list(callbacks or [])

        def send_message(self, text, *a, **k):
            calls["sent"].append(text)

        def run(self):
            calls["run"] += 1
            if calls["run"] == 1:
                raise KeyboardInterrupt   # the user hit Ctrl-C during the model call

        def interrupt(self):
            calls["interrupt"] += 1

        def close(self):
            pass

    monkeypatch.setattr("openhands.sdk.Conversation", _Conv)
    res = runner.invoke(
        cli_main.app,
        ["chat", "--no-extract", "--new", "--model", "deepseek/deepseek-chat",
         "--workspace", str(tmp_path / "ws")],
    )
    assert res.exit_code == 0, res.output
    assert "turn cancelled" in res.output
    # the interrupted conversation was told to interrupt, and the loop went on
    assert calls["interrupt"] == 1
    assert calls["sent"] == ["first", "second"]
