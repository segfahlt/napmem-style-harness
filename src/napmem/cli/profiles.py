"""Named model/provider profiles.

Reuses ``openhands.sdk.llm.llm_profile_store.LLMProfileStore`` for
persistence (model, API key) rather than inventing a parallel napmem config
format -- it's already OpenHands' own model-agnostic profile mechanism,
storing named ``LLM`` configs at ``~/.openhands/profiles/{name}.json``.

``LLMProfileStore`` has no slot for napmem's own ``provider`` label (used
for capture metadata and ``${PROVIDER}_API_KEY`` env fallback), "which
profile is the default," or a per-profile system-prompt override, so a tiny
napmem-side sidecar (``napmem.config.profiles_file`` -- ``profiles.json``
under ``NAPMEM_HOME``) holds that non-secret metadata: ``{"default":
name|null, "providers": {name: label}, "system_prompts": {name: text},
"system_prompt_files": {name: path}}``. A profile has at most one of
``system_prompts``/``system_prompt_files`` set (same mutual-exclusivity as
the ``--system-prompt``/``--system-prompt-file`` CLI flags). A file
reference is stored as an absolute path and re-read fresh every time the
profile is resolved -- not frozen into the sidecar -- so editing the file
takes effect on the next use without re-saving the profile.

Deliberately decoupled from ``napmem.derived.extract``: everything here
resolves to plain ``(model, provider, api_key, ollama_base_url)`` primitives
(:class:`ResolvedModel`), not an ``LLM``/``Agent`` object, except
:func:`build_llm` itself (used only by callers that need a live OpenHands
``Agent``, i.e. ``chat``/``demo-openhands``). This keeps the derived layer's
extraction pipeline unaware profiles exist at all.

``LLMProfileStore.save()`` does not itself restrict the saved file's
permissions, so a plaintext API key would otherwise land in a
normally-permissioned file -- :func:`save_profile` chmods it ``0600``
afterward as defense in depth (same convention as ``device.json``). Still
plaintext at rest: the same local-trust posture the rest of napmem already
documents in ``docs/privacy.md``, not a new gap.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

from napmem.config import atomic_write_json, napmem_home, profiles_file
from napmem.osutil import chmod_private, read_text_shared


class ProfileResolutionError(RuntimeError):
    """No model/profile could be resolved: no explicit flags, no default set."""


class ProfileNotFoundError(RuntimeError):
    """A named profile doesn't exist in the ``LLMProfileStore``."""


@dataclass(frozen=True)
class ResolvedModel:
    model: str
    provider: str
    api_key: Optional[str]
    ollama_base_url: Optional[str]
    profile_name: Optional[str] = None
    system_prompt: Optional[str] = None
    base_url: Optional[str] = None     # OpenAI-compatible endpoint (e.g. SubQ)


def derive_provider(model: str) -> str:
    """Best-effort provider label from a litellm-style ``provider/model`` string."""
    return model.split("/", 1)[0] if "/" in model else "unknown"


def _provider_base_url(provider_name: str) -> Optional[str]:
    """The custom base URL a known provider needs (e.g. SubQ), else None.

    Lazily imported so the base profiles module stays free of the onboarding
    registry at import time (and importable without the openhands extra).
    """
    try:
        from napmem.cli.onboarding import provider_for

        p = provider_for(provider_name)
        return p.base_url if p is not None else None
    except Exception:  # noqa: BLE001 - never break resolution over a lookup
        return None


def _litellm_model(provider_name: str, model: str) -> str:
    """Translate napmem's canonical ``provider/id`` to litellm's prefix form.

    Most providers are addressed as ``provider/id`` directly; a few (SubQ) are
    OpenAI-compatible and must reach litellm as ``openai/id`` *with* a base_url.
    Preserves any other model string untouched (free-form names, etc.).
    """
    try:
        from napmem.cli.onboarding import provider_for

        p = provider_for(provider_name)
    except Exception:  # noqa: BLE001
        return model
    if p is None or p.api_prefix is None:
        return model
    canonical_prefix = f"{p.name}/"
    if model.startswith(canonical_prefix):
        return f"{p.api_prefix}/{model[len(canonical_prefix):]}"
    return model


def usage_id_for(provider_name: str, model: str) -> str:
    """A stable per-model ``usage_id`` so the SDK tracks one ``Metrics`` per model.

    The SDK groups metrics by ``usage_id`` in ``ConversationStats``. Giving each
    model its own id (instead of a single shared id) is what lets a mid-session
    model switch keep *separate* cost/token totals per model -- which is
    otherwise merged into one blended blob. Two profiles on the same model share
    the id (and thus one correct total). The canonical model name is sanitized
    so the id is a plain slug (``provider/model`` -> ``provider--model``).
    """
    canonical = model if "/" in model else f"{provider_name}/{model}"
    slug = "".join(c if (c.isalnum() or c in "._-") else "-" for c in canonical)
    return f"model:{slug}"



def _profile_store(base_dir: Optional[Path] = None) -> Any:
    try:
        from openhands.sdk.llm import LLMProfileStore
    except ImportError as exc:
        raise RuntimeError(f"napmem[openhands] extra is required: {exc}") from exc
    return LLMProfileStore(base_dir=base_dir) if base_dir is not None else LLMProfileStore()


def _read_sidecar(home: Optional[Path]) -> dict:
    path = profiles_file(home)
    if not path.exists():
        return {"default": None, "providers": {}, "system_prompts": {}, "system_prompt_files": {}}
    data = json.loads(read_text_shared(path))
    data.setdefault("default", None)
    data.setdefault("providers", {})
    data.setdefault("system_prompts", {})
    data.setdefault("system_prompt_files", {})
    return data


def _write_sidecar(home: Optional[Path], data: dict) -> None:
    atomic_write_json(profiles_file(home), data, 0o600)


def resolve_system_prompt_text(
    system_prompt: Optional[str], system_prompt_file: Optional[Path]
) -> Optional[str]:
    """Resolve a ``--system-prompt``/``--system-prompt-file`` pair to text.

    ``None`` means "no override given" -- distinct from an (unlikely) empty
    string override. Raises ``ValueError`` if both are given.
    """
    if system_prompt and system_prompt_file:
        raise ValueError("--system-prompt and --system-prompt-file are mutually exclusive")
    if system_prompt_file:
        return Path(system_prompt_file).read_text(encoding="utf-8")
    return system_prompt


def _system_prompt_for_profile(name: str, sidecar: dict) -> Optional[str]:
    inline = sidecar["system_prompts"].get(name)
    if inline is not None:
        return inline
    file_path = sidecar["system_prompt_files"].get(name)
    if file_path:
        try:
            return Path(file_path).read_text(encoding="utf-8")
        except OSError as exc:
            raise RuntimeError(
                f"profile {name!r} references --system-prompt-file {file_path!r}, "
                f"which could not be read: {exc}"
            ) from exc
    return None


def _resolved_from_profile(
    name: str, home: Optional[Path], profile_store_dir: Optional[Path]
) -> ResolvedModel:
    store = _profile_store(profile_store_dir)
    try:
        llm = store.load(name)
    except FileNotFoundError as exc:
        raise ProfileNotFoundError(str(exc)) from exc

    sidecar = _read_sidecar(home)
    provider = sidecar["providers"].get(name) or derive_provider(llm.model)
    api_key = llm.api_key
    if api_key is not None and hasattr(api_key, "get_secret_value"):
        api_key = api_key.get_secret_value()
    return ResolvedModel(
        model=llm.model,
        provider=provider,
        api_key=api_key or None,
        ollama_base_url=llm.ollama_base_url,
        profile_name=name,
        system_prompt=_system_prompt_for_profile(name, sidecar),
        base_url=getattr(llm, "base_url", None),
    )


def resolve_llm(
    home: Optional[Path] = None,
    profile_name: Optional[str] = None,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    ollama_base_url: Optional[str] = None,
    system_prompt: Optional[str] = None,
    system_prompt_file: Optional[Path] = None,
    profile_store_dir: Optional[Path] = None,
) -> ResolvedModel:
    """Resolve model/provider/api_key/system_prompt, in order: --profile-name
    -> --model -> persisted default. An explicit ``system_prompt``/
    ``system_prompt_file`` always wins over whatever a resolved profile has
    stored -- same "explicit beats implicit" precedence as model/provider.

    Raises ``ProfileNotFoundError`` for an unknown ``profile_name``,
    ``ProfileResolutionError`` when nothing was given and there is no
    persisted default to fall back to, or ``ValueError`` if both
    ``system_prompt`` and ``system_prompt_file`` are given.
    """
    home = home or napmem_home()
    system_prompt_override = resolve_system_prompt_text(system_prompt, system_prompt_file)

    if profile_name:
        resolved = _resolved_from_profile(profile_name, home, profile_store_dir)
    elif model:
        provider_label = provider or derive_provider(model)
        resolved = ResolvedModel(
            model=model,
            provider=provider_label,
            api_key=api_key,
            ollama_base_url=ollama_base_url,
            base_url=_provider_base_url(provider_label),
        )
    else:
        default_name = _read_sidecar(home).get("default")
        if not default_name:
            raise ProfileResolutionError(
                "no --model or --profile-name given, and no default profile is set. "
                "Run `napmem profile save <name> --model ...` then `napmem profile use <name>`, "
                "or pass --model explicitly."
            )
        resolved = _resolved_from_profile(default_name, home, profile_store_dir)

    if system_prompt_override is not None:
        resolved = replace(resolved, system_prompt=system_prompt_override)
    return resolved


def build_llm(resolved: ResolvedModel) -> Any:
    """Construct a real ``openhands.sdk.llm.LLM`` from a :class:`ResolvedModel`."""
    try:
        from pydantic import SecretStr

        from openhands.sdk.llm import LLM
    except ImportError as exc:
        raise RuntimeError(f"napmem[openhands] extra is required: {exc}") from exc

    resolved_api_key = resolved.api_key or os.environ.get(f"{resolved.provider.upper()}_API_KEY", "")
    litellm_model = _litellm_model(resolved.provider, resolved.model)
    if not resolved_api_key and resolved.base_url and litellm_model.split("/", 1)[0] == "openai":
        # An OpenAI-compatible provider (e.g. SubQ) routed via litellm's openai/
        # client, with no key resolved: litellm then falls back to hunting for
        # OPENAI_API_KEY and fails with "Missing credentials" (and retries). Give
        # it a non-empty placeholder so it uses the custom base_url with the
        # key we'd otherwise have -- the provider's own key, if any, was tried
        # above; an empty string is what triggers the OpenAI fallback.
        resolved_api_key = "not-needed"
    llm_kwargs: dict = dict(
        # One usage_id per model => one Metrics per model in the conversation
        # stats, so switching models mid-session keeps cost/tokens separate per
        # model (see usage_id_for).
        usage_id=usage_id_for(resolved.provider, resolved.model),
        model=litellm_model,
        api_key=SecretStr(resolved_api_key),
        reasoning_effort="none",
    )
    if resolved.ollama_base_url:
        llm_kwargs["ollama_base_url"] = resolved.ollama_base_url
    if resolved.base_url:
        # An OpenAI-compatible endpoint (e.g. SubQ): litellm routes via the
        # openai/ client with this base_url.
        llm_kwargs["base_url"] = resolved.base_url
    # Per-model tunables (temperature, reasoning effort, token caps, ...) live in
    # a sidecar keyed by provider/model -- see napmem.model_params. Applying them
    # here means every build (startup, /profile, the model menu) picks them up,
    # and tuning a model once carries across every profile that uses it.
    try:
        from napmem import model_params

        model_params.apply_to_kwargs(resolved.provider, resolved.model, llm_kwargs)
    except Exception:  # noqa: BLE001 - a bad sidecar must never break a launch
        pass
    return LLM(**llm_kwargs)


def save_profile(
    name: str,
    model: str,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    ollama_base_url: Optional[str] = None,
    system_prompt: Optional[str] = None,
    system_prompt_file: Optional[Path] = None,
    home: Optional[Path] = None,
    profile_store_dir: Optional[Path] = None,
) -> str:
    """Build and persist a named profile. Returns the resolved provider label.

    Raises ``ValueError`` if both ``system_prompt`` and ``system_prompt_file``
    are given, or if ``system_prompt_file`` can't be read (fail loud at save
    time, not silently at every later resolve).
    """
    if system_prompt and system_prompt_file:
        raise ValueError("--system-prompt and --system-prompt-file are mutually exclusive")
    resolved_system_prompt_path: Optional[str] = None
    if system_prompt_file:
        Path(system_prompt_file).read_text(encoding="utf-8")  # validate readability up front
        resolved_system_prompt_path = str(Path(system_prompt_file).resolve())

    resolved_provider = provider or derive_provider(model)
    resolved = ResolvedModel(
        model=model, provider=resolved_provider, api_key=api_key, ollama_base_url=ollama_base_url,
        base_url=_provider_base_url(resolved_provider),
    )
    llm = build_llm(resolved)
    # Store the *canonical* napmem model name (provider/id), not the litellm
    # form build_llm produced (e.g. SubQ builds as openai/id). Every runtime use
    # rebuilds via build_llm, so the stored copy is for display/reload only --
    # and keeping canonical preserves provider identity across reloads.
    updates: dict = {}
    if llm.model != model:
        updates["model"] = model
    if api_key is None:
        # Never silently copy an environment API key (or "not-needed" placeholder)
        # into plaintext profile storage when --api-key was not explicitly passed.
        from pydantic import SecretStr

        updates["api_key"] = SecretStr("")
    if updates:
        llm = llm.model_copy(update=updates)

    store = _profile_store(profile_store_dir)
    old_umask = os.umask(0o077) if hasattr(os, "umask") and os.name != "nt" else None
    try:
        store.save(name, llm, include_secrets=api_key is not None)
    finally:
        if old_umask is not None:
            os.umask(old_umask)
    chmod_private(store.base_dir / f"{name}.json", 0o600)  # defense in depth -- see module docstring

    home = home or napmem_home()
    sidecar = _read_sidecar(home)
    sidecar["providers"][name] = resolved_provider
    sidecar["system_prompts"].pop(name, None)
    sidecar["system_prompt_files"].pop(name, None)
    if resolved_system_prompt_path is not None:
        sidecar["system_prompt_files"][name] = resolved_system_prompt_path
    elif system_prompt is not None:
        sidecar["system_prompts"][name] = system_prompt
    _write_sidecar(home, sidecar)
    return resolved_provider


def list_profiles(home: Optional[Path] = None, profile_store_dir: Optional[Path] = None) -> list[dict]:
    """Return ``[{"name", "model", "provider", "is_default", "system_prompt_source"}, ...]``
    for every saved profile. ``system_prompt_source`` is ``None``, ``"inline"``, or the file path."""
    store = _profile_store(profile_store_dir)
    sidecar = _read_sidecar(home)
    default = sidecar.get("default")

    rows = []
    for filename in sorted(store.list()):
        name = filename.removesuffix(".json")
        try:
            llm = store.load(name)
        except Exception:
            continue
        if name in sidecar["system_prompts"]:
            system_prompt_source: Optional[str] = "inline"
        else:
            system_prompt_source = sidecar["system_prompt_files"].get(name)
        rows.append(
            {
                "name": name,
                "model": llm.model,
                "provider": sidecar["providers"].get(name) or derive_provider(llm.model),
                "is_default": name == default,
                "system_prompt_source": system_prompt_source,
            }
        )
    return rows


def use_profile(name: str, home: Optional[Path] = None, profile_store_dir: Optional[Path] = None) -> None:
    """Set the persisted default profile. Raises ``ProfileNotFoundError`` if it doesn't exist."""
    store = _profile_store(profile_store_dir)
    if f"{name}.json" not in store.list():
        raise ProfileNotFoundError(f"no such profile: {name!r}")
    home = home or napmem_home()
    sidecar = _read_sidecar(home)
    sidecar["default"] = name
    _write_sidecar(home, sidecar)


def delete_profile(name: str, home: Optional[Path] = None, profile_store_dir: Optional[Path] = None) -> None:
    """Delete a profile (no-op if it doesn't exist, matching ``LLMProfileStore.delete``)."""
    store = _profile_store(profile_store_dir)
    store.delete(name)
    home = home or napmem_home()
    sidecar = _read_sidecar(home)
    sidecar["providers"].pop(name, None)
    sidecar["system_prompts"].pop(name, None)
    sidecar["system_prompt_files"].pop(name, None)
    if sidecar.get("default") == name:
        sidecar["default"] = None
    _write_sidecar(home, sidecar)


def update_profile_key(name: str, api_key: str, profile_store_dir: Optional[Path] = None) -> None:
    """Replace only the API key of a saved profile (model, prompts and the default are untouched)."""
    try:
        from pydantic import SecretStr
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(f"napmem[openhands] extra is required: {exc}") from exc
    store = _profile_store(profile_store_dir)
    try:
        llm = store.load(name)
    except FileNotFoundError as exc:
        raise ProfileNotFoundError(str(exc)) from exc
    store.save(name, llm.model_copy(update={"api_key": SecretStr(api_key)}), include_secrets=True)
    chmod_private(store.base_dir / f"{name}.json", 0o600)


def profile_api_key(name: str, profile_store_dir: Optional[Path] = None) -> Optional[str]:
    """The API key stored in a saved profile, or None (never raises for a missing/unreadable profile)."""
    try:
        llm = _profile_store(profile_store_dir).load(name)
    except Exception:  # noqa: BLE001
        return None
    key = llm.api_key
    if key is not None and hasattr(key, "get_secret_value"):
        key = key.get_secret_value()
    return key or None
