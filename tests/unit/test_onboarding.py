from __future__ import annotations

import json
import stat
import sys
import tempfile
from pathlib import Path

import pytest

from napmem.cli import onboarding as O
from napmem.cli import profiles as P

HOME_ENV: dict[str, str] = {}


class Script:
    """Scripted terminal: answers are consumed in order; everything said is kept."""

    def __init__(self, answers: list[str]):
        self.answers, self.said, self.secrets_asked, self.asked = list(answers), [], [], []

    def io(self) -> O.IO:
        def ask(prompt: str) -> str:
            self.asked.append(prompt)
            if not self.answers:
                raise EOFError
            return self.answers.pop(0)

        def secret(prompt: str) -> str:
            self.secrets_asked.append(prompt)
            return ask(prompt)

        return O.IO(say=self.said.append, ask=ask, secret=secret)

    @property
    def text(self) -> str:
        return "\n".join(self.said)


def fake_fetch(models, calls=None):
    def fetch(url, headers):
        if calls is not None:
            calls.append((url, dict(headers)))
        return models

    return fetch


def openai_style(*ids):
    return {"data": [{"id": i} for i in ids]}


@pytest.fixture
def store(tmp_path: Path) -> Path:
    return tmp_path / "profiles"


def run(home, store, answers, env=None, fetch=None):
    s = Script(answers)
    name = O.run(home, s.io(), env=env if env is not None else {}, fetch=fetch, profile_store_dir=store)
    return name, s


# ── list parsing and request shape ─────────────────────────────────────────


def test_model_lists_are_parsed_from_every_supported_shape():
    assert O._ids({"data": [{"id": "b"}, {"id": "a"}, {"id": "a"}]}) == ["a", "b"]           # OpenAI / DeepSeek / Anthropic style
    assert O._ids({"models": [{"name": "llama3:8b"}, {"name": "qwen"}]}) == ["llama3:8b", "qwen"]  # Ollama
    assert O._ids({"models": [{"name": "models/gemini-x"}]}) == ["gemini-x"]
    assert O._ids({"data": "nope"}) == [] and O._ids(None) == [] and O._ids({"data": [{"id": ""}, 3]}) == []


def test_requests_use_the_right_url_and_auth_header_without_leaking_the_key_elsewhere():
    calls: list = []
    O.list_models(O._BY_NAME["deepseek"], "KEY1", fetch=fake_fetch(openai_style("deepseek-chat"), calls))
    O.list_models(O._BY_NAME["anthropic"], "KEY2", fetch=fake_fetch(openai_style("claude-x"), calls))
    O.list_models(O._BY_NAME["ollama"], None, "http://box:11434/", fetch=fake_fetch({"models": [{"name": "m"}]}, calls))
    assert calls[0] == ("https://api.deepseek.com/models", {"Authorization": "Bearer KEY1"})
    assert calls[1] == ("https://api.anthropic.com/v1/models", {"x-api-key": "KEY2", "anthropic-version": "2023-06-01"})
    assert calls[2] == ("http://box:11434/api/tags", {})


def test_openai_non_chat_models_are_hidden_and_an_empty_list_is_an_error():
    ids = O.list_models(O._BY_NAME["openai"], "k", fetch=fake_fetch(openai_style("gpt-4o", "text-embedding-3", "whisper-1", "gpt-4o-mini")))
    assert ids == ["gpt-4o", "gpt-4o-mini"]
    with pytest.raises(O.ModelListError):
        O.list_models(O._BY_NAME["groq"], "k", fetch=fake_fetch({"data": []}))


def test_http_errors_become_safe_messages(monkeypatch):
    import urllib.error
    import urllib.request

    def boom(code):
        def _open(req, timeout=0):
            raise urllib.error.HTTPError(req.full_url, code, "x", {}, None)
        return _open

    monkeypatch.setattr(urllib.request, "urlopen", boom(401))
    with pytest.raises(O.ModelListError, match="rejected the API key"):
        O.fetch_json("https://x", {"Authorization": "Bearer SECRETKEY"})
    monkeypatch.setattr(urllib.request, "urlopen", boom(500))
    with pytest.raises(O.ModelListError, match="HTTP 500"):
        O.fetch_json("https://x", {})

    def offline(req, timeout=0):
        raise urllib.error.URLError("dns failure")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    with pytest.raises(O.ModelListError, match="could not reach") as ei:
        O.fetch_json("https://x", {"Authorization": "Bearer SECRETKEY"})
    assert "SECRETKEY" not in str(ei.value)


# ── the interactive flow ───────────────────────────────────────────────────


def test_a_key_in_the_environment_is_used_and_models_are_chosen_from_the_list(napmem_home: Path, store: Path):
    calls: list = []
    env = {"DEEPSEEK_API_KEY": "sk-from-env"}
    # deepseek is offered first because its key was found -> "1"; then model number 2
    name, s = run(napmem_home, store, ["1", "2"], env, fake_fetch(openai_style("deepseek-chat", "deepseek-flash"), calls))
    assert name == "deepseek" and s.secrets_asked == []                      # never asked for a key it already had
    assert calls == [("https://api.deepseek.com/models", {"Authorization": "Bearer sk-from-env"})]
    assert "key found in $DEEPSEEK_API_KEY" in s.text and "Using the key found in $DEEPSEEK_API_KEY" in s.text
    resolved = P.resolve_llm(napmem_home, profile_store_dir=store)           # default profile now resolves: next start is silent
    assert resolved.model == "deepseek/deepseek-flash" and resolved.provider == "deepseek" and resolved.profile_name == "deepseek"
    assert resolved.api_key == "sk-from-env"


def test_without_a_key_it_asks_hidden_then_lists(napmem_home: Path, store: Path):
    # provider 2 (openai: deepseek is 1, no keys found so table order), key, model 1
    name, s = run(napmem_home, store, ["2", "sk-typed", "1"], {}, fake_fetch(openai_style("gpt-4o", "gpt-4o-mini")))
    assert s.secrets_asked == ["OpenAI API key: "]
    assert P.resolve_llm(napmem_home, profile_store_dir=store).model == "openai/gpt-4o"
    assert "sk-typed" not in s.text                                           # never echoed


def test_a_rejected_key_can_be_retyped(napmem_home: Path, store: Path):
    attempts = []

    def fetch(url, headers):
        attempts.append(headers["Authorization"])
        if headers["Authorization"].endswith("bad"):
            raise O.ModelListError("the provider rejected the API key")
        return openai_style("deepseek-chat")

    name, s = run(napmem_home, store, ["1", "bad", "r", "good", "1"], {}, fetch)
    assert attempts == ["Bearer bad", "Bearer good"] and "rejected the API key" in s.text
    assert P.resolve_llm(napmem_home, profile_store_dir=store).api_key == "good"


def test_when_listing_fails_the_user_can_type_a_model_name(napmem_home: Path, store: Path):
    def fetch(url, headers):
        raise O.ModelListError("could not reach the provider (offline)")

    name, s = run(napmem_home, store, ["1", "k", "t", "deepseek-flash"], {}, fetch)
    assert "Could not list models: could not reach" in s.text
    assert P.resolve_llm(napmem_home, profile_store_dir=store).model == "deepseek/deepseek-flash"


def test_quitting_or_empty_input_saves_nothing(napmem_home: Path, store: Path):
    def fetch(url, headers):
        raise O.ModelListError("nope")

    for answers in (["1", "k", "q"], ["1", ""], [], ["9", "1", ""], ["99", "x"]):
        with pytest.raises((O.SetupCancelled,)):
            run(napmem_home, store, answers, {}, fetch)
    assert not list(store.glob("*.json")) if store.exists() else True        # no profile saved (a lock file may exist)
    assert not (napmem_home / "profiles.json").exists()


def test_long_lists_are_paged_and_narrowed_by_typing(napmem_home: Path, store: Path):
    models = [f"vendor/model-{i:03d}" for i in range(120)] + ["vendor/special-one"]
    # openrouter (4th in table order): key, then "special" (one match -> confirm), accept
    name, s = run(napmem_home, store, ["4", "k", "special", "y"], {}, fake_fetch(openai_style(*models)))
    assert "96 more" in s.text or "more: type part of a name" in s.text
    assert P.resolve_llm(napmem_home, profile_store_dir=store).model == "openrouter/vendor/special-one"


def test_choose_model_by_exact_name_ambiguous_match_and_unlisted_name():
    models = ["alpha-1", "alpha-2", "beta"]
    s = Script(["beta"]);                       assert O.choose_model(models, s.io()) == "beta"
    s = Script(["alpha", "2"]);                 assert O.choose_model(models, s.io()) == "alpha-2"     # narrowed, then number into the narrowed list
    s = Script(["7", "1"]);                     assert O.choose_model(models, s.io()) == "alpha-1"     # bad number re-asks
    s = Script(["zzz", "y"]);                   assert O.choose_model(models, s.io()) == "zzz"          # unlisted but confirmed
    s = Script(["zzz", "n", "3"]);              assert O.choose_model(models, s.io()) == "beta"


def _menu_index(provider_name: str, env=None) -> str:
    """The number the provider menu offers for ``provider_name`` (1-based).

    The menu lists providers that already have a key first, so the number
    depends on ``env`` -- look it up rather than hardcoding (adding a provider
    used to shift everyone below it).
    """
    statuses = O.provider_statuses(Path(tempfile.mkdtemp()), env or {})
    ordered = [s for s in statuses if s.key] + [s for s in statuses if not s.key]
    names = [s.provider.name for s in ordered]
    return str(names.index(provider_name) + 1)


def _something_else_index(env=None) -> str:
    statuses = O.provider_statuses(Path(tempfile.mkdtemp()), env or {})
    return str(len(statuses) + 1)


def test_ollama_needs_no_key_and_uses_the_given_url(napmem_home: Path, store: Path):
    calls: list = []
    name, s = run(napmem_home, store, [_menu_index("ollama"), "http://gpu-box:11434", "1"], {},
                  fake_fetch({"models": [{"name": "qwen2.5:7b"}]}, calls))
    assert s.secrets_asked == [] and calls[0][0] == "http://gpu-box:11434/api/tags"
    r = P.resolve_llm(napmem_home, profile_store_dir=store)
    assert r.model == "ollama/qwen2.5:7b" and r.ollama_base_url == "http://gpu-box:11434"


def test_something_else_accepts_a_litellm_name(napmem_home: Path, store: Path):
    other = _something_else_index()
    name, s = run(napmem_home, store, [other, "togetherai/meta-llama-3", "tk"], {})
    assert name == "togetherai" and P.resolve_llm(napmem_home, profile_store_dir=store).model == "togetherai/meta-llama-3"
    with pytest.raises(O.SetupCancelled):
        run(napmem_home, store, [other, "no-slash"], {})


def test_existing_profiles_are_never_overwritten(napmem_home: Path, store: Path):
    env = {"DEEPSEEK_API_KEY": "k"}
    a, _ = run(napmem_home, store, ["1", "1"], env, fake_fetch(openai_style("m1")))
    b, _ = run(napmem_home, store, ["1", "1"], env, fake_fetch(openai_style("m2")))
    assert (a, b) == ("deepseek", "deepseek-2")
    assert {r["name"] for r in P.list_profiles(napmem_home, store)} == {"deepseek", "deepseek-2"}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode bits")
def test_the_saved_profile_file_is_private(napmem_home: Path, store: Path):
    run(napmem_home, store, ["1", "1"], {"DEEPSEEK_API_KEY": "k"}, fake_fetch(openai_style("m")))
    assert stat.S_IMODE((store / "deepseek.json").stat().st_mode) == 0o600


# ── a configured model with no key ─────────────────────────────────────────


def resolved(model="deepseek/m", key=None, name="p"):
    return P.ResolvedModel(model=model, provider=P.derive_provider(model), api_key=key, ollama_base_url=None, profile_name=name)


def test_missing_key_is_asked_and_can_be_kept_in_the_profile(napmem_home: Path, store: Path):
    P.save_profile("p", "deepseek/m", api_key="old", home=napmem_home, profile_store_dir=store)
    P.update_profile_key("p", "", profile_store_dir=store)                    # now a profile with no key
    P.use_profile("p", home=napmem_home, profile_store_dir=store)
    r = P.resolve_llm(napmem_home, profile_store_dir=store)
    assert r.api_key is None
    s = Script(["new-key", "y"])
    out = O.ensure_key(r, napmem_home, s.io(), env={}, profile_store_dir=store)
    assert out.api_key == "new-key" and "new-key" not in s.text
    assert P.resolve_llm(napmem_home, profile_store_dir=store).api_key == "new-key"
    rows = P.list_profiles(napmem_home, store)
    assert rows[0]["model"] == "deepseek/m" and rows[0]["is_default"]         # only the key changed


def test_ensure_key_is_silent_when_a_key_exists_or_none_is_needed(napmem_home: Path, store: Path):
    s = Script([])
    assert O.ensure_key(resolved(key="k"), napmem_home, s.io(), env={}) .api_key == "k"
    assert O.ensure_key(resolved(), napmem_home, s.io(), env={"DEEPSEEK_API_KEY": "e"}).api_key is None
    assert O.ensure_key(resolved("ollama/x"), napmem_home, s.io(), env={}).api_key is None
    assert O.ensure_key(resolved("nomodelprefix"), napmem_home, s.io(), env={}).api_key is None
    assert s.asked == [] and s.said == []


def test_ensure_key_empty_answer_continues_without_one_and_session_only_when_declined(napmem_home: Path, store: Path):
    assert O.ensure_key(resolved(), napmem_home, Script([""]).io(), env={}).api_key is None
    P.save_profile("p", "deepseek/m", api_key="x", home=napmem_home, profile_store_dir=store)
    out = O.ensure_key(resolved(), napmem_home, Script(["tmp-key", "n"]).io(), env={}, profile_store_dir=store)
    assert out.api_key == "tmp-key"
    assert P.resolve_llm(napmem_home, profile_name="p", profile_store_dir=store).api_key == "x"   # not saved


def test_update_profile_key_unknown_profile(napmem_home: Path, store: Path):
    with pytest.raises(P.ProfileNotFoundError):
        P.update_profile_key("ghost", "k", profile_store_dir=store)


def test_providers_with_a_key_in_the_environment_are_listed_first(napmem_home: Path, store: Path):
    # Only OPENAI_API_KEY is set: OpenAI must be option 1 (not 2 as in the plain table order).
    name, s = run(napmem_home, store, ["1", "1"], {"OPENAI_API_KEY": "sk-o"}, fake_fetch(openai_style("gpt-4o")))
    assert name == "openai" and s.secrets_asked == []
    first = next(line for line in s.said if line.startswith("  1."))
    assert "OpenAI" in first and "key found in $OPENAI_API_KEY" in first
    

def test_repicking_a_saved_model_with_a_newly_typed_key_replaces_the_stored_key(napmem_home: Path, store: Path):
    P.save_profile("deepseek", "deepseek/deepseek-chat", api_key="stale", home=napmem_home, profile_store_dir=store)
    P.update_profile_key("deepseek", "", profile_store_dir=store)                # key lost/blank: provider shows "needs a key"
    s = Script(["new-key", "1"])
    name = O.select_model(napmem_home, s.io(), env={}, fetch=fake_fetch(openai_style("deepseek-chat", "deepseek-flash")),
                          profile_store_dir=store, preselect="deepseek")
    assert name == "deepseek" and s.secrets_asked == ["DeepSeek API key: "]
    assert P.profile_api_key("deepseek", store) == "new-key"
    assert [r["name"] for r in P.list_profiles(napmem_home, store)] == ["deepseek"]


# ── masked key entry ────────────────────────────────────────────────────────


def test_masked_input_uses_a_masked_prompt_in_a_terminal_and_getpass_otherwise(monkeypatch):
    import getpass

    import prompt_toolkit

    calls = {}
    monkeypatch.setattr(prompt_toolkit, "prompt", lambda text, **kw: calls.update(text=text, **kw) or "typed-key")
    monkeypatch.setattr(getpass, "getpass", lambda prompt="": "hidden-key")

    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    assert O.masked_input("key: ") == "typed-key" and calls == {"text": "key: ", "is_password": True}

    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)          # piped: no masking possible
    assert O.masked_input("key: ") == "hidden-key"


def test_masked_input_falls_back_when_the_terminal_cannot_be_driven_and_propagates_ctrl_c(monkeypatch):
    import getpass

    import prompt_toolkit

    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    monkeypatch.setattr(getpass, "getpass", lambda prompt="": "fallback")

    def broken(text, **kw):
        raise RuntimeError("Found a non-Windows-console terminal")

    monkeypatch.setattr(prompt_toolkit, "prompt", broken)
    assert O.masked_input("k: ") == "fallback"

    def interrupted(text, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(prompt_toolkit, "prompt", interrupted)
    with pytest.raises(KeyboardInterrupt):
        O.masked_input("k: ")


def test_default_io_reads_secrets_through_masked_input():
    assert O.default_io().secret is O.masked_input


def test_missing_key_help_names_each_shell_and_the_wsl_caveat():
    msg = O.missing_key_help("deepseek")
    assert "DEEPSEEK_API_KEY" in msg
    assert "export DEEPSEEK_API_KEY" in msg          # linux/wsl
    assert "$env:DEEPSEEK_API_KEY" in msg            # powershell
    assert "set DEEPSEEK_API_KEY" in msg             # cmd
    assert "WSLENV" in msg                            # the Windows<->WSL caveat


def test_api_key_env_var_name():
    assert O.api_key_env_var("deepseek") == "DEEPSEEK_API_KEY"
    assert O.api_key_env_var("openai") == "OPENAI_API_KEY"


def test_ensure_key_prints_help_when_key_missing_then_accepts_entered(napmem_home, store):
    sc = Script(["sk-entered"])
    from napmem.cli.profiles import ResolvedModel

    resolved = ResolvedModel(model="deepseek/deepseek-flash", provider="deepseek", api_key=None,
                             ollama_base_url=None, profile_name=None, system_prompt=None)
    out = O.ensure_key(resolved, napmem_home, sc.io(), env={})
    assert any("No deepseek API key" in s for s in sc.said)
    assert out.api_key == "sk-entered"


# ── SubQ (OpenAI-compatible provider with a custom base URL) ──────────────


def test_subq_is_registered_as_openai_compatible_with_base_url():
    p = O.provider_for("subq")
    assert p is not None
    assert p.label.startswith("SubQ")
    assert p.env_var == "SUBQ_API_KEY"
    assert p.api_prefix == "openai"                      # routed via litellm's openai/ client
    assert p.base_url == "https://api.subq.ai/v1"
    assert p.litellm_prefix == "openai"
    # canonical (napmem) model name keeps the subq identity; prefix translation
    # happens at build time, not here.
    assert O.litellm_name(p, "subq-savant-1.4") == "subq/subq-savant-1.4"


def test_subq_list_models_hits_its_endpoint_and_filters_snap():
    calls: list = []
    ids = O.list_models(O.provider_for("subq"), "KEY",
                        fetch=fake_fetch(openai_style("subq-savant-1.4", "subq-snap-1.2"), calls))
    assert calls[0][0] == "https://api.subq.ai/v1/models"
    assert calls[0][1]["Authorization"] == "Bearer KEY"
    assert ids == ["subq-savant-1.4"]                    # Snap (decisions model) filtered out


def test_subq_profile_resolves_and_builds_with_base_url(napmem_home: Path, store: Path):
    pytest.importorskip("openhands.sdk")
    name = O.litellm_name(O.provider_for("subq"), "subq-savant-1.4")
    P.save_profile("subq-savant", name, provider="subq", api_key="sk-x",
                   home=napmem_home, profile_store_dir=store)
    r = P.resolve_llm(napmem_home, profile_name="subq-savant", profile_store_dir=store)
    assert r.provider == "subq"
    assert r.model == "subq/subq-savant-1.4"            # canonical, kept on reload
    assert r.base_url == "https://api.subq.ai/v1"
    llm = P.build_llm(r)
    assert llm.model == "openai/subq-savant-1.4"        # litellm form
    assert llm.base_url == "https://api.subq.ai/v1"
