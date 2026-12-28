"""napmem.cli.profiles tests -- always against an isolated temp
LLMProfileStore(base_dir=...), never the real ~/.openhands/profiles.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

openhands_sdk = pytest.importorskip("openhands.sdk")

from napmem.cli import profiles as p  # noqa: E402


@pytest.fixture
def store_dir(tmp_path: Path) -> Path:
    return tmp_path / "openhands_profiles"


def test_derive_provider_from_model_string():
    assert p.derive_provider("deepseek/deepseek-chat") == "deepseek"
    assert p.derive_provider("anthropic/claude-x") == "anthropic"
    assert p.derive_provider("gpt-5") == "unknown"


def test_save_creates_locked_down_profile_file(napmem_home: Path, store_dir: Path):
    p.save_profile("mine", model="deepseek/deepseek-chat", api_key="sk-x", home=napmem_home, profile_store_dir=store_dir)

    profile_path = store_dir / "mine.json"
    assert profile_path.exists()
    if os.name != "nt":  # POSIX mode bits; Windows uses ACLs
        assert stat.S_IMODE(profile_path.stat().st_mode) == 0o600


def test_save_derives_provider_when_not_given(napmem_home: Path, store_dir: Path):
    provider = p.save_profile("mine", model="deepseek/deepseek-chat", home=napmem_home, profile_store_dir=store_dir)
    assert provider == "deepseek"


def test_save_uses_explicit_provider_override(napmem_home: Path, store_dir: Path):
    provider = p.save_profile(
        "mine", model="litellm_proxy/some-model", provider="myprovider", home=napmem_home, profile_store_dir=store_dir
    )
    assert provider == "myprovider"
    rows = p.list_profiles(home=napmem_home, profile_store_dir=store_dir)
    assert rows[0]["provider"] == "myprovider"


def test_list_profiles_marks_default(napmem_home: Path, store_dir: Path):
    p.save_profile("a", model="deepseek/deepseek-chat", home=napmem_home, profile_store_dir=store_dir)
    p.save_profile("b", model="anthropic/claude-x", home=napmem_home, profile_store_dir=store_dir)
    p.use_profile("b", home=napmem_home, profile_store_dir=store_dir)

    rows = {row["name"]: row for row in p.list_profiles(home=napmem_home, profile_store_dir=store_dir)}
    assert rows["a"]["is_default"] is False
    assert rows["b"]["is_default"] is True


def test_use_unknown_profile_raises(napmem_home: Path, store_dir: Path):
    with pytest.raises(p.ProfileNotFoundError):
        p.use_profile("does-not-exist", home=napmem_home, profile_store_dir=store_dir)


def test_delete_clears_sidecar_and_default_pointer(napmem_home: Path, store_dir: Path):
    p.save_profile("mine", model="deepseek/deepseek-chat", home=napmem_home, profile_store_dir=store_dir)
    p.use_profile("mine", home=napmem_home, profile_store_dir=store_dir)

    p.delete_profile("mine", home=napmem_home, profile_store_dir=store_dir)

    assert p.list_profiles(home=napmem_home, profile_store_dir=store_dir) == []
    with pytest.raises(p.ProfileResolutionError):
        p.resolve_llm(home=napmem_home, profile_store_dir=store_dir)


def test_resolve_llm_profile_name_takes_precedence_over_model(napmem_home: Path, store_dir: Path):
    p.save_profile("mine", model="deepseek/deepseek-chat", api_key="sk-profile", home=napmem_home, profile_store_dir=store_dir)

    resolved = p.resolve_llm(
        home=napmem_home,
        profile_name="mine",
        model="anthropic/claude-x",  # should be ignored -- profile_name wins
        profile_store_dir=store_dir,
    )
    assert resolved.model == "deepseek/deepseek-chat"
    assert resolved.api_key == "sk-profile"
    assert resolved.profile_name == "mine"


def test_resolve_llm_model_takes_precedence_over_default(napmem_home: Path, store_dir: Path):
    p.save_profile("default-one", model="deepseek/deepseek-chat", home=napmem_home, profile_store_dir=store_dir)
    p.use_profile("default-one", home=napmem_home, profile_store_dir=store_dir)

    resolved = p.resolve_llm(home=napmem_home, model="anthropic/claude-x", profile_store_dir=store_dir)
    assert resolved.model == "anthropic/claude-x"
    assert resolved.profile_name is None


def test_resolve_llm_falls_back_to_default_profile(napmem_home: Path, store_dir: Path):
    p.save_profile("default-one", model="deepseek/deepseek-chat", home=napmem_home, profile_store_dir=store_dir)
    p.use_profile("default-one", home=napmem_home, profile_store_dir=store_dir)

    resolved = p.resolve_llm(home=napmem_home, profile_store_dir=store_dir)
    assert resolved.model == "deepseek/deepseek-chat"
    assert resolved.profile_name == "default-one"


def test_resolve_llm_no_args_no_default_raises_clear_error(napmem_home: Path, store_dir: Path):
    with pytest.raises(p.ProfileResolutionError, match="no --model or --profile-name"):
        p.resolve_llm(home=napmem_home, profile_store_dir=store_dir)


def test_resolve_llm_unknown_profile_name_raises_not_found(napmem_home: Path, store_dir: Path):
    with pytest.raises(p.ProfileNotFoundError):
        p.resolve_llm(home=napmem_home, profile_name="nope", profile_store_dir=store_dir)


def test_build_llm_from_resolved_model():
    resolved = p.ResolvedModel(model="deepseek/deepseek-chat", provider="deepseek", api_key="sk-x", ollama_base_url=None)
    llm = p.build_llm(resolved)
    assert llm.model == "deepseek/deepseek-chat"


def test_build_llm_falls_back_to_provider_env_var(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-from-env")
    resolved = p.ResolvedModel(model="deepseek/deepseek-chat", provider="deepseek", api_key=None, ollama_base_url=None)
    llm = p.build_llm(resolved)
    assert llm.api_key.get_secret_value() == "sk-from-env"


# ---------------------------------------------------------------------------
# system-prompt: save, resolve, precedence, live re-read from file
# ---------------------------------------------------------------------------


def test_resolve_system_prompt_text_mutual_exclusivity(tmp_path: Path):
    f = tmp_path / "p.txt"
    f.write_text("from file", encoding="utf-8")
    with pytest.raises(ValueError, match="mutually exclusive"):
        p.resolve_system_prompt_text("inline text", f)


def test_resolve_system_prompt_text_none_when_neither_given():
    assert p.resolve_system_prompt_text(None, None) is None


def test_resolve_system_prompt_text_reads_file(tmp_path: Path):
    f = tmp_path / "p.txt"
    f.write_text("prompt from file", encoding="utf-8")
    assert p.resolve_system_prompt_text(None, f) == "prompt from file"


def test_save_with_inline_system_prompt_round_trips(napmem_home: Path, store_dir: Path):
    p.save_profile(
        "mine", model="deepseek/deepseek-chat", system_prompt="be terse",
        home=napmem_home, profile_store_dir=store_dir,
    )
    resolved = p.resolve_llm(home=napmem_home, profile_name="mine", profile_store_dir=store_dir)
    assert resolved.system_prompt == "be terse"

    rows = p.list_profiles(home=napmem_home, profile_store_dir=store_dir)
    assert rows[0]["system_prompt_source"] == "inline"


def test_save_with_system_prompt_file_is_reread_live(napmem_home: Path, store_dir: Path, tmp_path: Path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("version 1", encoding="utf-8")
    p.save_profile(
        "mine", model="deepseek/deepseek-chat", system_prompt_file=prompt_file,
        home=napmem_home, profile_store_dir=store_dir,
    )

    resolved = p.resolve_llm(home=napmem_home, profile_name="mine", profile_store_dir=store_dir)
    assert resolved.system_prompt == "version 1"

    # Editing the file after save must be picked up on the next resolve --
    # the sidecar stores a path reference, not a frozen copy of the text.
    prompt_file.write_text("version 2", encoding="utf-8")
    resolved_again = p.resolve_llm(home=napmem_home, profile_name="mine", profile_store_dir=store_dir)
    assert resolved_again.system_prompt == "version 2"

    rows = p.list_profiles(home=napmem_home, profile_store_dir=store_dir)
    assert rows[0]["system_prompt_source"] == str(prompt_file.resolve())


def test_save_rejects_both_system_prompt_and_file(napmem_home: Path, store_dir: Path, tmp_path: Path):
    f = tmp_path / "p.txt"
    f.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="mutually exclusive"):
        p.save_profile(
            "mine", model="deepseek/deepseek-chat", system_prompt="inline", system_prompt_file=f,
            home=napmem_home, profile_store_dir=store_dir,
        )


def test_save_with_unreadable_system_prompt_file_raises(napmem_home: Path, store_dir: Path, tmp_path: Path):
    with pytest.raises(OSError):
        p.save_profile(
            "mine", model="deepseek/deepseek-chat", system_prompt_file=tmp_path / "does-not-exist.txt",
            home=napmem_home, profile_store_dir=store_dir,
        )


def test_profile_without_system_prompt_resolves_to_none(napmem_home: Path, store_dir: Path):
    p.save_profile("mine", model="deepseek/deepseek-chat", home=napmem_home, profile_store_dir=store_dir)
    resolved = p.resolve_llm(home=napmem_home, profile_name="mine", profile_store_dir=store_dir)
    assert resolved.system_prompt is None

    rows = p.list_profiles(home=napmem_home, profile_store_dir=store_dir)
    assert rows[0]["system_prompt_source"] is None


def test_explicit_system_prompt_override_beats_profile_stored(napmem_home: Path, store_dir: Path):
    p.save_profile(
        "mine", model="deepseek/deepseek-chat", system_prompt="from profile",
        home=napmem_home, profile_store_dir=store_dir,
    )
    resolved = p.resolve_llm(
        home=napmem_home, profile_name="mine", system_prompt="from CLI override", profile_store_dir=store_dir
    )
    assert resolved.system_prompt == "from CLI override"


def test_delete_profile_clears_system_prompt_entries(napmem_home: Path, store_dir: Path):
    p.save_profile(
        "mine", model="deepseek/deepseek-chat", system_prompt="be terse",
        home=napmem_home, profile_store_dir=store_dir,
    )
    p.delete_profile("mine", home=napmem_home, profile_store_dir=store_dir)

    # Re-saving under the same name with no system prompt must not resurrect
    # the deleted one from a stale sidecar entry.
    p.save_profile("mine", model="deepseek/deepseek-chat", home=napmem_home, profile_store_dir=store_dir)
    resolved = p.resolve_llm(home=napmem_home, profile_name="mine", profile_store_dir=store_dir)
    assert resolved.system_prompt is None


def test_resaving_profile_clears_previous_system_prompt(napmem_home: Path, store_dir: Path):
    """Saving over an existing profile without --system-prompt/--system-prompt-file
    must clear any previously-stored one, not leave it dangling."""
    p.save_profile(
        "mine", model="deepseek/deepseek-chat", system_prompt="old prompt",
        home=napmem_home, profile_store_dir=store_dir,
    )
    p.save_profile("mine", model="deepseek/deepseek-chat", home=napmem_home, profile_store_dir=store_dir)

    resolved = p.resolve_llm(home=napmem_home, profile_name="mine", profile_store_dir=store_dir)
    assert resolved.system_prompt is None


def test_abliteration_provider_is_registered_as_openai_compatible():
    """abliteration.ai is not in litellm's provider table, so it must be routed
    through litellm's `openai/` client with a custom base_url (same shape as SubQ)."""
    pytest.importorskip("openhands.sdk")
    from napmem.cli import onboarding as onb

    prov = onb.provider_for("abliteration")
    assert prov is not None
    assert prov.env_var == "ABLITERATION_API_KEY"
    assert prov.api_prefix == "openai"
    assert prov.base_url == "https://api.abliteration.ai/v1"
    assert prov.models_url == "https://api.abliteration.ai/v1/models"


def test_build_llm_routes_abliteration_with_openai_prefix_and_base_url(napmem_home: Path):
    pytest.importorskip("openhands.sdk")
    resolved = p.resolve_llm(napmem_home, model="abliteration/abliterated-model-large-flash-v2",
                             api_key="k")
    assert resolved.provider == "abliteration"
    assert resolved.base_url == "https://api.abliteration.ai/v1"
    llm = p.build_llm(resolved)
    # litellm form: openai/<id> against the abliteration base URL
    assert llm.model == "openai/abliterated-model-large-flash-v2"
    assert llm.base_url == "https://api.abliteration.ai/v1"


def test_abliteration_model_knowledge_sets_context_and_cost():
    from napmem import model_params

    spec = model_params.describe("abliteration", "abliterated-model-large-flash-v2")
    assert spec.known is True
    assert spec.capabilities["max_input_tokens"] == 1_048_576
    kwargs: dict = {}
    model_params.apply_to_kwargs("abliteration", "abliterated-model-large-flash-v2", kwargs)
    assert kwargs["max_input_tokens"] == 1_048_576
    # pricing from the endpoint's /v1/models: $1/M in, $0.10/M cached, $2/M out
    assert kwargs["input_cost_per_token"] == 1.0e-6
    assert kwargs["output_cost_per_token"] == 2.0e-6
