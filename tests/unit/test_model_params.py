"""Tests for per-model tunable settings (napmem.model_params): discovery of
what a model accepts, the per-model sidecar store, and applying values to the
LLM constructor kwargs."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from napmem import model_params as mp


def test_catalog_specs_are_well_formed():
    keys = [s.key for s in mp.CATALOG]
    assert len(keys) == len(set(keys))                       # unique keys
    for spec in mp.CATALOG:
        assert spec.kind in {"enum", "float", "int", "bool"}
        if spec.kind == "enum":
            assert spec.choices                         # enums list their values
        assert mp.spec_for(spec.key) is spec


def test_describe_known_model_lists_relevant_params():
    spec = mp.describe("deepseek", "deepseek/deepseek-chat")
    assert spec.known is True
    keys = {p.key for p in spec.parameters}
    # sampling + limits + the always-on napmem knobs
    assert "temperature" in keys and "max_output_tokens" in keys
    assert "timeout" in keys and "stream" in keys
    # capabilities surfaced
    assert spec.capabilities.get("max_input_tokens")


def test_describe_unknown_model_falls_back_to_portable_set():
    spec = mp.describe("myprov", "myprov/totally-made-up-model")
    assert spec.known is False
    keys = {p.key for p in spec.parameters}
    # portable subset + always-on knobs, even though litellm doesn't know it
    assert "temperature" in keys and "timeout" in keys
    assert spec.note                                  # explains the fallback


def test_describe_lets_a_model_drop_unsupported_params(monkeypatch):
    # Simulate a model that takes no temperature (only max/tokens/seed).
    monkeypatch.setattr(mp, "_supported_params", lambda m: {"max_tokens", "seed"})
    monkeypatch.setattr(mp, "_model_info", lambda m: {})
    spec = mp.describe("p", "p/m")
    keys = {s.key for s in spec.parameters}
    assert "temperature" not in keys and "top_p" not in keys
    assert "max_output_tokens" in keys and "seed" in keys


def test_sidecar_roundtrip_and_none_clears(tmp_path: Path):
    home = tmp_path
    mp.save_params("deepseek", "deepseek/deepseek-chat",
                   {"temperature": 0.4, "reasoning_effort": "high", "stream": None}, home=home)
    got = mp.get_params("deepseek", "deepseek/deepseek-chat", home=home)
    assert got == {"temperature": 0.4, "reasoning_effort": "high"}   # None not stored
    # file private (POSIX mode bits; Windows access is governed by ACLs)
    import stat
    if sys.platform != "win32":
        assert stat.S_IMODE(mp.params_file(home).stat().st_mode) == 0o600
    # clearing a key
    mp.save_params("deepseek", "deepseek/deepseek-chat", {"temperature": None}, home=home)
    assert "temperature" not in mp.get_params("deepseek", "deepseek/deepseek-chat", home=home)


def test_sidecar_ignores_unknown_keys_and_clears_empty_entry(tmp_path: Path):
    home = tmp_path
    mp.save_params("p", "p/m", {"nonsense": 1, "temperature": 0.1}, home=home)
    assert mp.get_params("p", "p/m", home=home) == {"temperature": 0.1}
    mp.clear_params("p", "p/m", home=home)
    assert mp.get_params("p", "p/m", home=home) == {}
    assert mp._read(home).get("models", {}) == {}


def test_apply_to_kwargs_maps_to_llm_fields(tmp_path: Path):
    home = tmp_path
    mp.save_params("deepseek", "deepseek/deepseek-chat",
                   {"temperature": 0.2, "max_output_tokens": 1024, "stream": True}, home=home)
    kwargs: dict = {"model": "deepseek/deepseek-chat"}
    mp.apply_to_kwargs("deepseek", "deepseek/deepseek-chat", kwargs, home=home)
    assert kwargs["temperature"] == 0.2
    assert kwargs["max_output_tokens"] == 1024
    assert kwargs["stream"] is True
    assert kwargs["model"] == "deepseek/deepseek-chat"   # untouched


def test_apply_to_kwargs_noop_without_stored(tmp_path: Path):
    kwargs = {"model": "x"}
    mp.apply_to_kwargs("p", "p/m", kwargs, home=tmp_path)
    assert kwargs == {"model": "x"}


def test_key_normalizes_bare_model_name(tmp_path: Path):
    # A bare model name (no provider prefix) is stored under provider/model.
    mp.save_params("deepseek", "deepseek-chat", {"temperature": 0.5}, home=tmp_path)
    assert mp.get_params("deepseek", "deepseek/deepseek-chat", home=tmp_path) == {"temperature": 0.5}


def test_build_llm_applies_sidecar_params(tmp_path: Path, monkeypatch):
    """The whole point: build_llm must pick up per-model settings from the sidecar."""
    pytest.importorskip("openhands.sdk")
    from napmem.cli import profiles

    monkeypatch.setenv("NAPMEM_HOME", str(tmp_path))
    mp.save_params("deepseek", "deepseek/deepseek-chat",
                   {"temperature": 0.15, "reasoning_effort": "medium"}, home=tmp_path)
    resolved = profiles.ResolvedModel(model="deepseek/deepseek-chat", provider="deepseek",
                                      api_key="sk-test", ollama_base_url=None)
    llm = profiles.build_llm(resolved)
    assert abs(float(llm.temperature) - 0.15) < 1e-9
    assert llm.reasoning_effort == "medium"


# -- curated/known models (SubQ) --------------------------------------------


def test_describe_uses_curated_subq_spec():
    from napmem import model_params as mp2
    spec = mp2.describe("subq", "subq/subq-savant-1.4")
    assert spec.known is True and "curated" in spec.note.lower()
    by_key = {p.key: p for p in spec.parameters}
    # temperature fixed at 1
    assert by_key["temperature"].minimum == 1.0 == by_key["temperature"].maximum
    # reasoning: low/high/max only (not the SDK's none/medium/xhigh)
    assert by_key["reasoning_effort"].choices == ("low", "high", "max")
    # 4M context advertised
    assert spec.capabilities.get("max_input_tokens") == 4_000_000


def test_apply_subq_defaults_then_user_override(tmp_path):
    from napmem import model_params as mp2
    kw = {}
    mp2.apply_to_kwargs("subq", "subq/subq-savant-1.4", kw, home=tmp_path)
    assert kw["temperature"] == 1.0
    assert kw["reasoning_effort"] == "high"          # provider default
    assert kw["max_input_tokens"] == 4_000_000
    assert kw["input_cost_per_token"] == 1.0e-7      # $0.10 / 1M
    assert kw["output_cost_per_token"] == 5.0e-7     # $0.50 / 1M

    # A user override wins over the curated default.
    mp2.save_params("subq", "subq/subq-savant-1.4", {"reasoning_effort": "max"}, home=tmp_path)
    kw2 = {}
    mp2.apply_to_kwargs("subq", "subq/subq-savant-1.4", kw2, home=tmp_path)
    assert kw2["reasoning_effort"] == "max"


def test_build_llm_applies_subq_curated_settings(tmp_path, monkeypatch):
    pytest.importorskip("openhands.sdk")
    from napmem.cli import profiles
    monkeypatch.setenv("NAPMEM_HOME", str(tmp_path))
    resolved = profiles.ResolvedModel(model="subq/subq-savant-1.4", provider="subq",
                                      api_key="sk-x", ollama_base_url=None,
                                      base_url="https://api.subq.ai/v1")
    llm = profiles.build_llm(resolved)
    assert llm.model == "openai/subq-savant-1.4"
    assert llm.base_url == "https://api.subq.ai/v1"
    assert llm.temperature == 1.0
    assert llm.reasoning_effort == "high"
    assert llm.max_input_tokens == 4_000_000
    assert llm.output_cost_per_token == 5.0e-7


# -- per-model usage_id (so cost is tracked per model) ----------------------


def test_usage_id_is_stable_and_distinct_per_model():
    from napmem.cli import profiles
    a = profiles.usage_id_for("deepseek", "deepseek/deepseek-chat")
    b = profiles.usage_id_for("subq", "subq/subq-savant-1.4")
    assert a != b                                   # distinct models -> distinct ids
    assert a == profiles.usage_id_for("deepseek", "deepseek/deepseek-chat")  # stable
    # bare model name normalizes to provider/model
    assert profiles.usage_id_for("deepseek", "deepseek-chat") == a
    # id is a slug (no slashes / spaces)
    assert "/" not in a and " " not in a


def test_build_llm_uses_distinct_usage_id_per_model(tmp_path, monkeypatch):
    pytest.importorskip("openhands.sdk")
    from napmem.cli import profiles
    monkeypatch.setenv("NAPMEM_HOME", str(tmp_path))
    a = profiles.build_llm(profiles.ResolvedModel(model="deepseek/deepseek-chat", provider="deepseek",
                                                  api_key="x", ollama_base_url=None))
    b = profiles.build_llm(profiles.ResolvedModel(model="subq/subq-savant-1.4", provider="subq",
                                                  api_key="x", ollama_base_url=None,
                                                  base_url="https://api.subq.ai/v1"))
    assert a.usage_id != b.usage_id
    assert a.usage_id == profiles.usage_id_for("deepseek", "deepseek/deepseek-chat")
    assert b.usage_id == profiles.usage_id_for("subq", "subq/subq-savant-1.4")


def test_base_url_provider_without_key_gets_placeholder(monkeypatch):
    """An OpenAI-compatible provider (SubQ) routed via litellm's openai/ client
    must not fall back to hunting OPENAI_API_KEY when it has no key of its own --
    that produced 'Missing credentials' errors."""
    pytest.importorskip("openhands.sdk")
    from napmem.cli import profiles

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("SUBQ_API_KEY", raising=False)

    r = profiles.ResolvedModel(model="subq/subq-savant-1.4", provider="subq",
                               api_key=None, ollama_base_url=None,
                               base_url="https://api.subq.ai/v1")
    llm = profiles.build_llm(r)
    # A non-empty placeholder so litellm's openai/ client doesn't demand OPENAI_API_KEY.
    assert llm.api_key is not None and llm.api_key.get_secret_value()
    assert llm.base_url == "https://api.subq.ai/v1"
