"""In-session modes: named stances that adjust the agent's instructions.

A mode is a small, additive delta on top of the base system prompt -- "what kind
of work am I doing right now" -- so the same conversation can be re-read under
different intent. Modes are explicit and sticky (see ``docs/modes.md``): you
switch with ``/mode <name>`` and it holds until you change it, because a wrong
auto-guess is more disruptive than one keystroke, and because the switch itself
recolors how the model reads the whole history (it is a semantic event, not just
a config flip).

Design rules baked in here:

- **Additive, never replacing.** Each delta is a short paragraph appended to the
  base prompt. A wholesale replacement would make the model feel it "woke up in
  a different body" and mishandle the prior turns.
- **No tool gating yet.** ``tool_policy`` / ``model_hint`` are reserved fields --
  the enforced levers (restricting the tool set, overriding the model) need more
  plumbing; v1 is prompt-delta only.
- **Cheap and total.** ``get_mode`` never raises: an unknown name falls back to
  ``default`` so a typo can't break a session.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Mode:
    """One stance: a label and an additive prompt delta (plus reserved fields)."""

    name: str
    label: str
    prompt_delta: str = ""
    # Reserved: the enforced levers. A tuple of allowed tool names (empty =
    # all tools) and an optional model to prefer in this mode.
    tool_policy: tuple[str, ...] = field(default_factory=tuple)
    model_hint: Optional[str] = None


MODES: dict[str, Mode] = {
    "default": Mode(
        "default", "Default",
        prompt_delta="",
    ),
    "plan": Mode(
        "plan", "Plan",
        prompt_delta=(
            "You are in PLAN mode. Focus on understanding and proposing: read, "
            "reason, outline an approach, surface tradeoffs and open questions. "
            "Prefer a clear plan over making changes; only act when the user "
            "explicitly asks you to proceed."
        ),
    ),
    "code": Mode(
        "code", "Code",
        prompt_delta=(
            "You are in CODE mode. Make the change, then verify it (run the "
            "tests, the command, the build). Be precise and minimal; prefer "
            "working code over discussion, and report exactly what you changed."
        ),
    ),
    "learn": Mode(
        "learn", "Learn",
        prompt_delta=(
            "You are in LEARN mode. The user is absorbing information, not "
            "shipping code. Explain thoroughly and build up from first "
            "principles: define terms, give concrete examples, connect ideas, "
            "and don't assume prior context. Depth and clarity over brevity."
        ),
    ),
    "chat": Mode(
        "chat", "Chat",
        prompt_delta=(
            "You are in CHAT mode. Be conversational and follow the drift of the "
            "conversation; no agenda, no forcing structure. Kicking ideas around "
            "is the point -- be curious and brief rather than exhaustive."
        ),
    ),
}


def get_mode(name: Optional[str]) -> Mode:
    """Return the named mode, or ``default`` for an unknown/empty name."""
    if not name:
        return MODES["default"]
    return MODES.get(name.strip().lower(), MODES["default"])


def list_modes() -> list[Mode]:
    """All modes, ``default`` first then the rest in definition order."""
    names = ["default", *[n for n in MODES if n != "default"]]
    return [MODES[n] for n in names]


def effective_system_prompt(base: Optional[str], mode: Mode) -> Optional[str]:
    """The base prompt with the mode's delta appended (additive, not replacing).

    ``base`` is the agent's own system prompt (OpenHands' template is applied
    downstream when this is ``None``); the delta is always appended so a mode
    composes with a custom prompt too. ``default`` (empty delta) returns
    ``base`` unchanged.
    """
    if not mode.prompt_delta:
        return base
    if base:
        return f"{base}\n\n{mode.prompt_delta}"
    return mode.prompt_delta


def apply_mode_to_agent(agent, base_prompt: Optional[str], mode_name: str):
    """Return ``(new_agent, Mode)`` with the mode delta layered onto ``base_prompt``.

    ``agent`` is an OpenHands ``Agent`` (frozen); ``base_prompt`` is the model's
    own system prompt *without* any mode delta (so switching modes doesn't stack
    deltas). Rebuilds via ``model_copy(update={system_prompt: ...})`` -- the same
    swap used for model changes.
    """
    mode = get_mode(mode_name)
    new_prompt = effective_system_prompt(base_prompt, mode)
    return agent.model_copy(update={"system_prompt": new_prompt}), mode
