"""Tests for napmem.modes -- the mode registry and prompt composition."""

from __future__ import annotations

from napmem import modes


def test_default_and_unknown_fall_back():
    assert modes.get_mode(None).name == "default"
    assert modes.get_mode("").name == "default"
    assert modes.get_mode("nonsense").name == "default"      # typo never breaks a session


def test_case_insensitive_lookup():
    assert modes.get_mode("PLAN").name == "plan"
    assert modes.get_mode("  code ").name == "code"


def test_list_modes_default_first():
    names = [m.name for m in modes.list_modes()]
    assert names[0] == "default"
    assert set(names) == set(modes.MODES)


def test_effective_system_prompt_is_additive():
    plan = modes.get_mode("plan")
    # default (empty delta) leaves the base unchanged, including None
    assert modes.effective_system_prompt("BASE", modes.get_mode("default")) == "BASE"
    assert modes.effective_system_prompt(None, modes.get_mode("default")) is None
    # a real mode appends its delta and keeps the base
    out = modes.effective_system_prompt("BASE", plan)
    assert out.startswith("BASE") and plan.prompt_delta in out
    # ...and composes with no base too (delta alone)
    assert modes.effective_system_prompt(None, plan) == plan.prompt_delta


def test_each_mode_has_distinct_nonempty_delta_except_default():
    deltas = {}
    for m in modes.list_modes():
        if m.name == "default":
            assert m.prompt_delta == ""
        else:
            assert m.prompt_delta, f"{m.name} should have a delta"
            deltas[m.name] = m.prompt_delta
    assert len(set(deltas.values())) == len(deltas)          # all different
