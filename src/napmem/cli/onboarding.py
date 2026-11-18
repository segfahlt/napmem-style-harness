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
    name: str                 # also the litellm prefix and the profile name
    label: str
    env_var: Optional[str]    # None: no key needed (local)
    models_url: Optional[str]
    anthropic_headers: bool = False
    skip_words: tuple[str, ...] = ()   # list entries that are clearly not chat models


PROVIDERS: tuple[Provider, ...] = (
    Provider("deepseek", "DeepSeek", "DEEPSEEK_API_KEY", "https://api.deepseek.com/models"),
    Provider("openai", "OpenAI", "OPENAI_API_KEY", "https://api.openai.com/v1/models",
             skip_words=("embedding", "whisper", "tts", "dall-e", "moderation", "davinci", "babbage",
                         "image", "audio", "realtime", "transcribe", "search")),
    Provider("anthropic", "Anthropic", "ANTHROPIC_API_KEY", "https://api.anthropic.com/v1/models", anthropic_headers=True),
    Provider("openrouter", "OpenRouter", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1/models"),
    Provider("groq", "Groq", "GROQ_API_KEY", "https://api.groq.com/openai/v1/models"),
    Provider("mistral", "Mistral", "MISTRAL_API_KEY", "https://api.mistral.ai/v1/models"),
    Provider("ollama", "Ollama (local, no key)", None, None),
)
_BY_NAME = {p.name: p for p in PROVIDERS}

Fetch = Callable[[str, Mapping[str, str]], Any]


@dataclass
class IO:
    say: Callable[[str], None]
    ask: Callable[[str], str]
    secret: Callable[[str], str]


def interactive() -> bool:
    return bool(sys.stdin.isatty() and sys.stdout.isatty())


def default_io() -> IO:
    import getpass

    return IO(say=print, ask=input, secret=getpass.getpass)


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


def _choose_provider(io: IO, env: Mapping[str, str]) -> Optional[Provider]:
    with_key = [p for p in PROVIDERS if p.env_var and env.get(p.env_var)]
    io.say("No model is set up yet. Let's pick one (this is saved; you won't be asked again).")
    if with_key:
        io.say("Found API keys in your environment for: " + ", ".join(p.label for p in with_key))
    ordered = with_key + [p for p in PROVIDERS if p not in with_key]
    for i, p in enumerate(ordered, 1):
        io.say(f"  {i}. {p.label}" + ("   (key found)" if p in with_key else ""))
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


def run(home: Path, io: IO, env: Optional[Mapping[str, str]] = None, fetch: Optional[Fetch] = None,
        profile_store_dir: Optional[Path] = None) -> str:
    """Interactive setup. Saves a profile and makes it the default. Returns the profile name.

    Raises :class:`SetupCancelled`; nothing is saved unless the whole flow completed."""
    env = os.environ if env is None else env
    provider = _choose_provider(io, env)
    api_key: Optional[str] = None
    base_url: Optional[str] = None

    if provider is None:                                   # free-form litellm name
        model = _ask(io, "litellm model name, e.g. openai/gpt-4o-mini: ")
        if "/" not in model:
            raise SetupCancelled
        provider_label = profiles_mod.derive_provider(model)
        env_var = f"{provider_label.upper()}_API_KEY"
        api_key = env.get(env_var) or _secret(io, f"API key for {provider_label} (input hidden; empty to rely on ${env_var}): ") or None
        profile_name = _unique_name(provider_label, home, profile_store_dir)
    else:
        provider_label = provider.name
        if provider.name == "ollama":
            base_url = _ask(io, f"Ollama URL [{OLLAMA_DEFAULT_URL}]: ") or OLLAMA_DEFAULT_URL
        else:
            if env.get(provider.env_var or ""):
                api_key = env[provider.env_var]
                io.say(f"Using the key in ${provider.env_var}.")
            else:
                api_key = _secret(io, f"{provider.label} API key (input hidden): ")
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
                        api_key = _secret(io, f"{provider.label} API key (input hidden): ") or api_key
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
        profile_name = _unique_name(provider.name, home, profile_store_dir)

    profiles_mod.save_profile(profile_name, model, provider=provider_label, api_key=api_key,
                              ollama_base_url=base_url, home=home, profile_store_dir=profile_store_dir)
    profiles_mod.use_profile(profile_name, home=home, profile_store_dir=profile_store_dir)
    io.say(f"Saved profile '{profile_name}' ({model}) as your default. Change it later with /profile, "
           "or re-run setup by deleting it.")
    return profile_name


def ensure_key(resolved: "profiles_mod.ResolvedModel", home: Path, io: IO, env: Optional[Mapping[str, str]] = None,
               profile_store_dir: Optional[Path] = None) -> "profiles_mod.ResolvedModel":
    """If the chosen model has no API key anywhere, ask for one (and offer to keep it in the profile)."""
    env = os.environ if env is None else env
    if resolved.api_key or resolved.ollama_base_url or resolved.provider in ("ollama", "unknown"):
        return resolved
    if env.get(f"{resolved.provider.upper()}_API_KEY"):
        return resolved
    io.say(f"There is no API key for {resolved.provider} (looked in the profile and ${resolved.provider.upper()}_API_KEY).")
    key = _secret(io, f"{resolved.provider} API key (input hidden; empty to continue without): ")
    if not key:
        return resolved
    if resolved.profile_name and _ask(io, f"Keep it in profile '{resolved.profile_name}' so you are not asked again? [Y/n] ").lower() in ("", "y", "yes"):
        profiles_mod.update_profile_key(resolved.profile_name, key, profile_store_dir=profile_store_dir)
        io.say("Saved.")
    from dataclasses import replace

    return replace(resolved, api_key=key)
