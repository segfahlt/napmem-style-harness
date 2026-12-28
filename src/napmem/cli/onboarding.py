"""First-run setup inside the console: pick a provider, give a key, choose from the provider's own model list.

Nobody should have to run shell commands to bootstrap a harness. When ``napmem chat`` starts
with no model configured (or a configured model has no API key), it asks here, in the console,
and saves the result as an ordinary profile (``napmem.cli.profiles``) so the next start is silent.

* Providers whose key is already in the environment (``OPENAI_API_KEY`` ...) are offered first
  and the key is used as is.
* The model list comes from the provider's own "list models" endpoint, using the key.
  If that fails (bad key, offline), say why and let the user type a model name instead.
* The key is only ever shown to the provider's list endpoint and stored in the profile file
  (private permissions, same as ``napmem profile save``). It is never printed or logged.

Terminal I/O and the HTTP fetch are injected so the flow is testable without a network.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from napmem.cli import profiles as profiles_mod

PAGE = 25
OLLAMA_DEFAULT_URL = "http://localhost:11434"


class SetupCancelled(Exception):
    """The user ended input (Ctrl-C/Ctrl-D) or gave an empty answer to a required question."""


class ModelListError(Exception):
    """Could not get the provider's model list; the message is safe to show (never contains the key)."""


@dataclass(frozen=True)
class Provider:
    name: str                 # also the profile name and the napmem provider label
    label: str
    env_var: Optional[str]    # None: no key needed (local)
    models_url: Optional[str]
    anthropic_headers: bool = False
    skip_words: tuple[str, ...] = ()   # list entries that are clearly not chat models
    api_prefix: Optional[str] = None   # litellm prefix for the model string (defaults to name)
    base_url: Optional[str] = None     # custom OpenAI-compatible base URL, if any
    fallback_models: tuple[str, ...] = ()   # known ids to offer if listing fails

    @property
    def litellm_prefix(self) -> str:
        """The prefix that goes in front of a bare model id for litellm."""
        return self.api_prefix or self.name


PROVIDERS: tuple[Provider, ...] = (
    Provider("deepseek", "DeepSeek", "DEEPSEEK_API_KEY", "https://api.deepseek.com/models"),
    Provider("openai", "OpenAI", "OPENAI_API_KEY", "https://api.openai.com/v1/models",
             skip_words=("embedding", "whisper", "tts", "dall-e", "moderation", "davinci", "babbage",
                         "image", "audio", "realtime", "transcribe", "search")),
    Provider("anthropic", "Anthropic", "ANTHROPIC_API_KEY", "https://api.anthropic.com/v1/models", anthropic_headers=True),
    Provider("openrouter", "OpenRouter", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1/models"),
    Provider("groq", "Groq", "GROQ_API_KEY", "https://api.groq.com/openai/v1/models"),
    Provider("mistral", "Mistral", "MISTRAL_API_KEY", "https://api.mistral.ai/v1/models"),
    # SubQ (Subquadratic) is OpenAI-compatible: route it through litellm's
    # `openai/` provider with a custom base URL, keeping "subq" as the napmem
    # provider identity (used for the info bar, sidecars, model_params keys).
    Provider("subq", "SubQ (Subquadratic)", "SUBQ_API_KEY", "https://api.subq.ai/v1/models",
             api_prefix="openai", base_url="https://api.subq.ai/v1",
             skip_words=("snap",),   # Snap is a decisions model, not chat completions
             fallback_models=("subq-savant-1.4", "subq-savant-latest")),
    # abliteration.ai (abliterated models): OpenAI-compatible chat completions
    # at https://api.abliteration.ai/v1/chat/completions, so route it through
    # litellm's `openai/` client with this base URL, keeping "abliteration" as
    # the napmem provider identity.
    Provider("abliteration", "Abliteration", "ABLITERATION_API_KEY",
             "https://api.abliteration.ai/v1/models",
             api_prefix="openai", base_url="https://api.abliteration.ai/v1",
             fallback_models=("abliterated-model-large-flash-v2",
                              "abliterated-model-large-v2", "abliterated-model")),
    Provider("ollama", "Ollama (local, no key)", None, None),
)
_BY_NAME = {p.name: p for p in PROVIDERS}


def provider_for(name: str) -> Optional[Provider]:
    return _BY_NAME.get(name)


Fetch = Callable[[str, Mapping[str, str]], Any]


@dataclass
class IO:
    say: Callable[[str], None]
    ask: Callable[[str], str]
    secret: Callable[[str], str]


def interactive() -> bool:
    return bool(sys.stdin.isatty() and sys.stdout.isatty())


def masked_input(prompt: str) -> str:
    """Read a secret, echoing one ``*`` per character (so you can see a paste or keystroke landed).

    Needs a real terminal and prompt_toolkit; otherwise (piped input, a terminal prompt_toolkit cannot
    drive) it falls back to ``getpass``, which shows nothing at all. Either way the key is never
    echoed in the clear.
    """
    import getpass

    if sys.stdin.isatty() and sys.stdout.isatty():
        try:
            from prompt_toolkit import prompt as pt_prompt

            return pt_prompt(prompt, is_password=True)
        except (EOFError, KeyboardInterrupt):
            raise
        except Exception:  # noqa: BLE001 - e.g. a console prompt_toolkit cannot drive
            pass
    return getpass.getpass(prompt)


def default_io() -> IO:
    return IO(say=print, ask=input, secret=masked_input)


def fetch_json(url: str, headers: Mapping[str, str], timeout: float = 15.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "napmem", "Accept": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https endpoints / user-given ollama URL
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise ModelListError("the provider rejected the API key") from None
        raise ModelListError(f"the provider answered HTTP {exc.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ModelListError(f"could not reach the provider ({getattr(exc, 'reason', exc)})") from None
    except ValueError:
        raise ModelListError("the provider's model list was not readable") from None


def _ids(payload: Any) -> list[str]:
    """Model ids from the common list shapes: {"data":[{"id"}]}, {"models":[{"name"}]}."""
    rows = payload.get("data") if isinstance(payload, dict) and "data" in payload else (
        payload.get("models") if isinstance(payload, dict) else payload)
    out: list[str] = []
    for row in rows if isinstance(rows, list) else []:
        ident = row.get("id") or row.get("name") if isinstance(row, dict) else row
        if isinstance(ident, str) and ident.strip():
            out.append(ident.strip().removeprefix("models/"))
    return sorted(set(out))


def list_models(provider: Provider, api_key: Optional[str], base_url: Optional[str] = None, fetch: Optional[Fetch] = None) -> list[str]:
    fetch = fetch or fetch_json
    if provider.name == "ollama":
        url, headers = f"{(base_url or OLLAMA_DEFAULT_URL).rstrip('/')}/api/tags", {}
    else:
        if not provider.models_url:
            raise ModelListError("this provider has no model list")
        if provider.anthropic_headers:
            headers = {"x-api-key": api_key or "", "anthropic-version": "2023-06-01"}
        else:
            headers = {"Authorization": f"Bearer {api_key or ''}"}
        url = provider.models_url
    ids = _ids(fetch(url, headers))
    if provider.skip_words:
        ids = [m for m in ids if not any(w in m.lower() for w in provider.skip_words)]
    if not ids:
        raise ModelListError("the provider returned no models")
    return ids


def litellm_name(provider: Provider, model_id: str) -> str:
    """Canonical ``provider/id`` name used for storage, display and identity.

    Note this is *napmem's* canonical name; :func:`napmem.cli.profiles.build_llm`
    translates it to the litellm form (e.g. ``openai/id`` + base URL) when a
    provider needs a different prefix at call time.
    """
    return f"{provider.name}/{model_id}"


def _ask(io: IO, prompt: str) -> str:
    try:
        return io.ask(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        raise SetupCancelled from None


def _secret(io: IO, prompt: str) -> str:
    try:
        return io.secret(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        raise SetupCancelled from None


def choose_model(models: list[str], io: IO) -> str:
    """Pick by number, by exact name, or by typing part of a name to narrow a long list."""
    shown = models
    while True:
        for i, m in enumerate(shown[:PAGE], 1):
            io.say(f"  {i:>2}. {m}")
        if len(shown) > PAGE:
            io.say(f"  ... {len(shown) - PAGE} more: type part of a name to narrow the list")
        answer = _ask(io, "model (number, name, or part of a name): ")
        if not answer:
            continue
        if answer.isdigit():
            idx = int(answer)
            if 1 <= idx <= len(shown[:PAGE]):
                return shown[idx - 1]
            io.say("  no such number")
            continue
        if answer in models:
            return answer
        matches = [m for m in models if answer.lower() in m.lower()]
        if len(matches) == 1:
            if _ask(io, f"use {matches[0]}? [Y/n] ").lower() in ("", "y", "yes"):
                return matches[0]
            continue
        if matches:
            shown = matches
            continue
        if _ask(io, f"'{answer}' is not in the list; use it anyway? [y/N] ").lower() in ("y", "yes"):
            return answer
        shown = models


@dataclass(frozen=True)
class Status:
    provider: Provider
    key: Optional[str]          # a usable key, if one is already available
    note: str                   # shown beside the provider in the menu


def provider_statuses(home: Path, env: Mapping[str, str], profile_store_dir: Optional[Path] = None) -> list[Status]:
    """Each known provider with whatever key is already available: the environment wins, then a saved profile."""
    saved: dict[str, tuple[str, str]] = {}
    try:
        for row in profiles_mod.list_profiles(home, profile_store_dir):
            key = profiles_mod.profile_api_key(row["name"], profile_store_dir)
            if key and row["provider"] not in saved:
                saved[row["provider"]] = (row["name"], key)
    except Exception:  # noqa: BLE001 - a broken profile store must not stop setup
        saved = {}
    out: list[Status] = []
    for p in PROVIDERS:
        if p.env_var is None:
            out.append(Status(p, None, "local, no key needed"))
        elif env.get(p.env_var):
            out.append(Status(p, env[p.env_var], f"key found in ${p.env_var}"))
        elif p.name in saved:
            out.append(Status(p, saved[p.name][1], f"key saved in profile '{saved[p.name][0]}'"))
        else:
            out.append(Status(p, None, "needs a key"))
    return out


def _pick_provider(io: IO, statuses: list[Status], preselect: Optional[str], current: Optional[str], header: str) -> Optional[Status]:
    """A Status, or None for 'something else'."""
    if preselect:
        wanted = preselect.lower()
        hits = [st for st in statuses if st.provider.name == wanted] or [st for st in statuses if st.provider.name.startswith(wanted)]
        if len(hits) == 1:
            return hits[0]
        io.say(f"'{preselect}' is not one provider name here; here is the full list.")
    io.say(header)
    if current:
        io.say(f"current model: {current}")
    ordered = [st for st in statuses if st.key] + [st for st in statuses if not st.key]   # providers with a key first
    for i, st in enumerate(ordered, 1):
        io.say(f"  {i}. {st.provider.label:<24} ({st.note})")
    io.say(f"  {len(ordered) + 1}. Something else (type a litellm model name yourself)")
    while True:
        answer = _ask(io, "provider (number): ")
        if answer.isdigit() and 1 <= int(answer) <= len(ordered) + 1:
            n = int(answer)
            return None if n == len(ordered) + 1 else ordered[n - 1]
        io.say("  please type one of the numbers above")


def _unique_name(base: str, home: Path, profile_store_dir: Optional[Path]) -> str:
    taken = {r["name"] for r in profiles_mod.list_profiles(home, profile_store_dir)}
    name, n = base, 2
    while name in taken:
        name, n = f"{base}-{n}", n + 1
    return name


FIRST_RUN_HEADER = "No model is set up yet. Let's pick one (this is saved; you won't be asked again)."
SWITCH_HEADER = "Switch to which provider?"


def select_model(home: Path, io: IO, env: Optional[Mapping[str, str]] = None, fetch: Optional[Fetch] = None,
                 profile_store_dir: Optional[Path] = None, preselect: Optional[str] = None,
                 current: Optional[str] = None, header: str = FIRST_RUN_HEADER) -> str:
    """Interactive provider -> key -> model choice. Returns the name of a saved profile for that model
    (an existing one is reused; otherwise a new one is saved, never overwriting another).

    Raises :class:`SetupCancelled`; nothing is saved unless the whole flow completed."""
    env = os.environ if env is None else env
    statuses = provider_statuses(home, env, profile_store_dir)
    chosen = _pick_provider(io, statuses, preselect, current, header)
    api_key: Optional[str] = None
    typed_key = False
    base_url: Optional[str] = None

    if chosen is None:                                      # free-form litellm name
        model = _ask(io, "litellm model name, e.g. openai/gpt-4o-mini: ")
        if "/" not in model:
            raise SetupCancelled
        provider_label = profiles_mod.derive_provider(model)
        env_var = f"{provider_label.upper()}_API_KEY"
        api_key = env.get(env_var)
        if not api_key:
            api_key = _secret(io, f"API key for {provider_label} (empty to rely on ${env_var}): ") or None
            typed_key = api_key is not None
    else:
        provider = chosen.provider
        provider_label = provider.name
        if provider.name == "ollama":
            base_url = _ask(io, f"Ollama URL [{OLLAMA_DEFAULT_URL}]: ") or OLLAMA_DEFAULT_URL
        elif chosen.key:
            api_key = chosen.key
            io.say(f"Using the {chosen.note}.")
        else:
            api_key = _secret(io, f"{provider.label} API key: ")
            typed_key = True
            if not api_key:
                raise SetupCancelled
        while True:
            try:
                models = list_models(provider, api_key, base_url, fetch)
                break
            except ModelListError as exc:
                io.say(f"Could not list models: {exc}.")
                choice = _ask(io, "[r]etype the key/URL, [t]ype a model name yourself, or [q]uit? ").lower()
                if choice.startswith("r"):
                    if provider.name == "ollama":
                        base_url = _ask(io, f"Ollama URL [{OLLAMA_DEFAULT_URL}]: ") or OLLAMA_DEFAULT_URL
                    else:
                        new_key = _secret(io, f"{provider.label} API key: ")
                        if new_key:
                            api_key, typed_key = new_key, True
                elif choice.startswith("t"):
                    models = []
                    break
                else:
                    raise SetupCancelled from None
        if models:
            io.say(f"{len(models)} model(s) available:")
            model_id = choose_model(models, io)
        else:
            model_id = _ask(io, "model name: ")
            if not model_id:
                raise SetupCancelled
        model = litellm_name(provider, model_id)

    for row in profiles_mod.list_profiles(home, profile_store_dir):       # same model already saved: reuse it
        if row["model"] == model:
            if typed_key and api_key:
                profiles_mod.update_profile_key(row["name"], api_key, profile_store_dir=profile_store_dir)
            return row["name"]
    name = _unique_name(provider_label, home, profile_store_dir)
    profiles_mod.save_profile(name, model, provider=provider_label, api_key=api_key,
                              ollama_base_url=base_url, home=home, profile_store_dir=profile_store_dir)
    return name


def run(home: Path, io: IO, env: Optional[Mapping[str, str]] = None, fetch: Optional[Fetch] = None,
        profile_store_dir: Optional[Path] = None) -> str:
    """First-run setup: choose a model, save it, make it the default. Returns the profile name."""
    name = select_model(home, io, env=env, fetch=fetch, profile_store_dir=profile_store_dir)
    profiles_mod.use_profile(name, home=home, profile_store_dir=profile_store_dir)
    row = next(r for r in profiles_mod.list_profiles(home, profile_store_dir) if r["name"] == name)
    io.say(f"Saved profile '{name}' ({row['model']}) as your default. Switch any time with /model.")
    return name


def provider_hints(home: Path, env: Optional[Mapping[str, str]] = None, profile_store_dir: Optional[Path] = None) -> list[tuple[str, str]]:
    """(provider name, status note) for the ``/model`` completion menu."""
    try:
        return [(st.provider.name, st.note) for st in provider_statuses(home, os.environ if env is None else env, profile_store_dir)]
    except Exception:  # noqa: BLE001 - completion must never break typing
        return []


def api_key_env_var(provider: str) -> str:
    return f"{provider.upper()}_API_KEY"


def missing_key_help(provider: str) -> str:
    """Platform-aware instructions for supplying a provider's API key.

    napmem reads keys only from the ``<PROVIDER>_API_KEY`` environment variable
    (or a saved profile). The way you *set* an env var differs by shell, and
    Windows and WSL do NOT share environment variables by default -- so this
    spells out the exact command for the common cases instead of leaving the
    user to guess. Multi-line; callers print it as-is.
    """
    var = api_key_env_var(provider)
    return (
        f"No {provider} API key found (looked in the profile and ${var}).\n"
        f"Set it in your shell and restart:\n"
        f"  Linux / WSL (bash/zsh):   export {var}=sk-...\n"
        f"  PowerShell (Windows):     $env:{var} = \"sk-...\"\n"
        f"  cmd.exe (Windows):        set {var}=sk-...\n"
        f"Note: Windows and WSL don't share env vars -- if you run napmem inside WSL, "
        f"set it in WSL (e.g. ~/.bashrc); setting it in PowerShell won't reach a WSL shell "
        f"unless you forward it via WSLENV."
    )


def ensure_key(resolved: "profiles_mod.ResolvedModel", home: Path, io: IO, env: Optional[Mapping[str, str]] = None,
               profile_store_dir: Optional[Path] = None) -> "profiles_mod.ResolvedModel":
    """If the chosen model has no API key anywhere, ask for one (and offer to keep it in the profile)."""
    env = os.environ if env is None else env
    if resolved.api_key or resolved.ollama_base_url or resolved.provider in ("ollama", "unknown"):
        return resolved
    if env.get(api_key_env_var(resolved.provider)):
        return resolved
    io.say(missing_key_help(resolved.provider))
    key = _secret(io, f"{resolved.provider} API key (empty to continue without): ")
    if not key:
        return resolved
    if resolved.profile_name and _ask(io, f"Keep it in profile '{resolved.profile_name}' so you are not asked again? [Y/n] ").lower() in ("", "y", "yes"):
        profiles_mod.update_profile_key(resolved.profile_name, key, profile_store_dir=profile_store_dir)
        io.say("Saved.")
    from dataclasses import replace

    return replace(resolved, api_key=key)
