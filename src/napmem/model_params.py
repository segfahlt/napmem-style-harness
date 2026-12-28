"""Per-model tunable settings (sampling / reasoning / limits) and how to find
out which ones a given model actually accepts.

Different providers and models take different knobs: some have no temperature,
some expose a reasoning ``effort``, some take ``top_k``, and token ceilings
vary. Rather than guess, :func:`describe` asks litellm -- ``get_supported_openai_params``
for the accepted parameter set and ``get_model_info`` for capabilities and token
limits -- and turns the answer into a small list of :class:`ParamSpec` the UI can
render (a dropdown for enums, a numeric field for numbers, etc.).

Settings are stored in a **per-model sidecar** (``NAPMEM_HOME/model_params.json``)
keyed by ``provider/model`` -- so tuning a model once applies to every profile
that uses it, and you never have to re-tune per profile. :func:`apply_to_kwargs`
folds the stored values into the ``openhands.sdk.llm.LLM`` constructor kwargs so
:func:`napmem.cli.profiles.build_llm` picks them up on every build (startup,
``/profile``, the clickable model menu, ...).

The sidecar stores only *preferences* (no keys), is written atomically at
``0600``, preserves unknown keys, and a corrupt/missing file falls back to
"nothing tuned" rather than failing a launch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional

from napmem.config import atomic_write_json, napmem_home
from napmem.osutil import read_text_shared

_PARAMS_FILE_MODE = 0o600


# -- the tuning catalog ------------------------------------------------------
# Each entry is one user-facing knob. ``llm_field`` is the openhands LLM kwarg
# the value lands in; ``needle`` is the litellm "openai param" name that says
# whether a model accepts it (None = always offered, an napmem-level knob).


@dataclass(frozen=True)
class ParamSpec:
    key: str                       # stable id used in the sidecar
    llm_field: str                 # LLM(...) kwarg
    label: str
    kind: str                      # "enum" | "float" | "int" | "bool"
    needle: Optional[str]          # litellm param name that gates this (None=always)
    help: str = ""
    choices: tuple = ()
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    default: Any = None


CATALOG: tuple[ParamSpec, ...] = (
    ParamSpec("temperature", "temperature", "Temperature", "float", "temperature",
              help="0 = deterministic, higher = more random", minimum=0.0, maximum=2.0),
    ParamSpec("top_p", "top_p", "Top-p", "float", "top_p",
              help="nucleus sampling: consider tokens up to this cumulative probability",
              minimum=0.0, maximum=1.0),
    ParamSpec("top_k", "top_k", "Top-k", "int", "top_k",
              help="only sample from the k most likely tokens", minimum=0, maximum=100000),
    ParamSpec("max_output_tokens", "max_output_tokens", "Max output tokens", "int",
              "max_completion_tokens", help="cap on generated tokens per reply", minimum=1),
    ParamSpec("reasoning_effort", "reasoning_effort", "Reasoning effort", "enum",
              "reasoning_effort", help="how hard a reasoning model thinks",
              choices=("none", "low", "medium", "high", "xhigh")),
    ParamSpec("seed", "seed", "Seed", "int", "seed",
              help="fix the RNG seed for (best-effort) reproducible sampling", minimum=0),
    ParamSpec("frequency_penalty", "frequency_penalty", "Frequency penalty", "float",
              "frequency_penalty", help="penalise tokens by how often they appear",
              minimum=-2.0, maximum=2.0),
    ParamSpec("presence_penalty", "presence_penalty", "Presence penalty", "float",
              "presence_penalty", help="penalise tokens that have appeared at all",
              minimum=-2.0, maximum=2.0),
    # napmem-level knobs that every SDK LLM supports regardless of provider.
    ParamSpec("timeout", "timeout", "Request timeout (s)", "int", None,
              help="seconds to wait for a reply", minimum=1),
    ParamSpec("num_retries", "num_retries", "Retries", "int", None,
              help="retries on a transient provider error", minimum=0, maximum=20),
    ParamSpec("stream", "stream", "Stream", "bool", None,
              help="stream tokens as they arrive", default=False),
    ParamSpec("caching_prompt", "caching_prompt", "Prompt caching", "bool", None,
              help="reuse cached prompt prefixes where the provider supports it", default=True),
)

_BY_KEY = {spec.key: spec for spec in CATALOG}
# Which litellm param names satisfy each spec's gate (so max-output can be shown
# if either max_tokens or max_completion_tokens is present).
_GATE_ALIASES = {"max_completion_tokens": ("max_tokens", "max_completion_tokens")}


def spec_for(key: str) -> Optional[ParamSpec]:
    return _BY_KEY.get(key)


# -- hand-known models --------------------------------------------------------
# For models litellm has no metadata for (like SubQ), a small curated spec beats
# guessing: it tells the tune screen exactly what is accepted, fixes what the
# provider fixes, records the default, and lets build_llm set costs/context.
# Keyed by napmem's canonical ``provider/model`` name.


@dataclass
class ModelKnowledge:
    parameters: list[ParamSpec] = field(default_factory=list)
    capabilities: dict[str, Any] = field(default_factory=dict)
    # LLM-kwarg defaults applied when the user hasn't tuned them (overrides the
    # SDK/hardcoded defaults in build_llm).
    llm_defaults: dict[str, Any] = field(default_factory=dict)
    # Per-token prices used to *recompute* an accurate cost from recorded usage
    # (the SDK's own accumulation prices cache hits at the full input rate,
    # because the LLM has no cached-input cost field). None = unknown.
    input_cost_per_token: Optional[float] = None
    cached_input_cost_per_token: Optional[float] = None
    output_cost_per_token: Optional[float] = None


# A ParamSpec whose value is fixed by the provider (min == max, single choice).
def _fixed_float(key: str, llm_field: str, label: str, value: float, help_text: str) -> ParamSpec:
    return ParamSpec(key, llm_field, label, "float", None, help=help_text,
                     minimum=value, maximum=value)


KNOWN_MODELS: dict[str, ModelKnowledge] = {
    # SubQ Savant 1.4 (https://docs.subq.ai): OpenAI-compatible, huge context.
    # Temperature is fixed at 1; reasoning is low|high|max (default high).
    "subq/subq-savant-1.4": ModelKnowledge(
        parameters=[
            _fixed_float("temperature", "temperature", "Temperature", 1.0,
                         "fixed at 1 by the provider"),
            ParamSpec("reasoning_effort", "reasoning_effort", "Reasoning effort", "enum", None,
                      help="how hard it thinks (provider default: high)",
                      choices=("low", "high", "max")),
            ParamSpec("max_output_tokens", "max_output_tokens", "Max output tokens", "int",
                      None, help="cap on generated tokens per reply", minimum=1),
        ],
        capabilities={
            "reasoning": True,
            "function_calling": True,
            "max_input_tokens": 4_000_000,
        },
        llm_defaults={
            "temperature": 1.0,
            "reasoning_effort": "high",
            "max_input_tokens": 4_000_000,
            # $0.10 / 1M input, $0.01 / 1M cached input, $0.50 / 1M output.
            "input_cost_per_token": 1.0e-7,
            "output_cost_per_token": 5.0e-7,
        },
        input_cost_per_token=1.0e-7,
        cached_input_cost_per_token=1.0e-8,
        output_cost_per_token=5.0e-7,
    ),
    # Any other Savant tag SubQ lists resolves to the same family defaults.
    "subq/subq-savant-latest": ModelKnowledge(
        parameters=[
            _fixed_float("temperature", "temperature", "Temperature", 1.0,
                         "fixed at 1 by the provider"),
            ParamSpec("reasoning_effort", "reasoning_effort", "Reasoning effort", "enum", None,
                      help="how hard it thinks (provider default: high)",
                      choices=("low", "high", "max")),
            ParamSpec("max_output_tokens", "max_output_tokens", "Max output tokens", "int",
                      None, help="cap on generated tokens per reply", minimum=1),
        ],
        capabilities={"reasoning": True, "function_calling": True, "max_input_tokens": 4_000_000},
        llm_defaults={
            "temperature": 1.0,
            "reasoning_effort": "high",
            "max_input_tokens": 4_000_000,
            "input_cost_per_token": 1.0e-7,
            "output_cost_per_token": 5.0e-7,
        },
        input_cost_per_token=1.0e-7,
        cached_input_cost_per_token=1.0e-8,
        output_cost_per_token=5.0e-7,
    ),
}


# abliteration.ai's published per-token prices ($1/M input, $0.10/M cached
# input, $2/M output). The endpoint's /v1/models quotes one price list, so all
# its models share these; pass different numbers to _abliteration_knowledge if
# the endpoint ever starts pricing them separately.
_ABLIT_IN = 1.0e-6
_ABLIT_CACHED_IN = 1.0e-7
_ABLIT_OUT = 2.0e-6


def _abliteration_params() -> list[ParamSpec]:
    """The tunable knobs abliteration accepts, derived from ``CATALOG``.

    Built from the shared catalog (so the labels/help/minima can't drift out of
    sync with every other model) with the two deliberate provider differences:
    its reasoning-effort has no ``xhigh``, and it takes ``max_tokens`` (not
    ``max_completion_tokens``). ``seed`` is accepted, so its ``needle`` is None
    (always offered) rather than gated on litellm's ``seed`` support.
    """
    overrides = {
        "max_output_tokens": {"needle": "max_tokens"},
        "reasoning_effort": {"needle": None, "choices": ("none", "low", "medium", "high")},
        "seed": {"needle": None},
    }
    out: list[ParamSpec] = []
    for key in ("temperature", "top_p", "top_k", "max_output_tokens",
                "reasoning_effort", "seed"):
        spec = _BY_KEY[key]
        changes = overrides.get(key)
        out.append(replace(spec, **changes) if changes else spec)
    return out


def _abliteration_knowledge(
    context: int,
    max_output: int,
    *,
    input_cost: float = _ABLIT_IN,
    cached_input_cost: float = _ABLIT_CACHED_IN,
    output_cost: float = _ABLIT_OUT,
) -> ModelKnowledge:
    """Curated spec for abliteration.ai's OpenAI-compatible models.

    They are not in litellm's model table (so cost lookup would log "isn't
    mapped yet"), but the endpoint's ``/v1/models`` advertises the context,
    sampling params and pricing: temperature 0-2, top_p, top_k, penalties,
    seed, tools, json_mode, structured output, reasoning and web_search.
    """
    return ModelKnowledge(
        parameters=_abliteration_params(),
        capabilities={
            "reasoning": True,
            "function_calling": True,
            "max_input_tokens": context,
            "max_output_tokens": max_output,
        },
        llm_defaults={
            "max_input_tokens": context,
            "input_cost_per_token": input_cost,
            "output_cost_per_token": output_cost,
        },
        input_cost_per_token=input_cost,
        cached_input_cost_per_token=cached_input_cost,
        output_cost_per_token=output_cost,
    )


KNOWN_MODELS.update({
    # abliteration.ai (https://api.abliteration.ai/v1): OpenAI-compatible.
    # Contexts/output caps are from the endpoint's /v1/models.
    "abliteration/abliterated-model-large-flash-v2": _abliteration_knowledge(1_048_576, 393_216),
    "abliteration/abliterated-model-large-flash": _abliteration_knowledge(1_048_576, 262_144),
    "abliteration/abliterated-model-large-v2": _abliteration_knowledge(1_000_000, 999_990),
    "abliteration/abliterated-model-large": _abliteration_knowledge(1_000_000, 999_990),
    "abliteration/abliterated-model": _abliteration_knowledge(262_144, 262_134),
    "abliteration/arlen-1": _abliteration_knowledge(1_048_576, 1_048_576),
})


# -- discovery ---------------------------------------------------------------


@dataclass
class ModelSpec:
    """What a model accepts and its capabilities, from litellm (best-effort)."""

    model: str
    provider: str
    parameters: list[ParamSpec] = field(default_factory=list)
    capabilities: dict[str, Any] = field(default_factory=dict)
    known: bool = False            # litellm recognised the model
    note: str = ""                 # why it's unknown, if so


def _supported_params(model: str) -> Optional[set[str]]:
    try:
        import litellm

        params = litellm.get_supported_openai_params(model=model)
        return set(params) if params else set()
    except Exception:
        return None


def _model_info(model: str) -> dict:
    try:
        import litellm

        return dict(litellm.get_model_info(model))
    except Exception:
        return {}


def _gated(spec: ParamSpec, supported: set[str]) -> bool:
    if spec.needle is None:
        return True
    names = _GATE_ALIASES.get(spec.needle, (spec.needle,))
    return any(n in supported for n in names)


def describe(provider: str, model: str, *, supported: Optional[set[str]] = None) -> ModelSpec:
    """The tunable parameters for ``model`` and its notable capabilities.

    ``model`` is a litellm-style ``provider/model`` name. If litellm doesn't
    know it (a custom/self-hosted tag), ``known`` is False and we return a
    conservative default set (temperature/top_p/max-output + the always-on
    napmem knobs) so the screen is still usable, with a note explaining why the
    list may not be exact.
    """
    full = model if "/" in model else f"{provider}/{model}"
    # A hand-known model (e.g. SubQ) takes precedence over litellm heuristics.
    curated = KNOWN_MODELS.get(full)
    if curated is not None:
        return ModelSpec(model=full, provider=provider, parameters=list(curated.parameters),
                         capabilities=dict(curated.capabilities), known=True,
                         note="curated spec for this model")

    supported = _supported_params(full) if supported is None else supported
    # litellm is inconsistent for unknown models: sometimes it raises, sometimes
    # it returns an empty list. Both mean "we don't really know" -- fall back to
    # a portable default set rather than showing a near-empty screen.
    known = bool(supported)
    if not supported:
        supported = {"temperature", "top_p", "max_tokens", "top_k"}

    info = _model_info(full) if known else {}
    caps = {
        "reasoning": info.get("supports_reasoning"),
        "vision": info.get("supports_vision"),
        "function_calling": info.get("supports_function_calling"),
        "max_input_tokens": info.get("max_input_tokens"),
        "max_output_tokens": info.get("max_output_tokens"),
        "mode": info.get("mode"),
    }
    params = [spec for spec in CATALOG if _gated(spec, supported)]
    note = ""
    if not known:
        note = f"litellm doesn't recognise '{full}'; showing a portable default set."
    return ModelSpec(model=full, provider=provider, parameters=params,
                     capabilities=caps, known=known, note=note)


# -- sidecar store -----------------------------------------------------------


def params_file(home: Optional[Path] = None) -> Path:
    return (home or napmem_home()) / "model_params.json"


def _read(home: Optional[Path]) -> dict:
    try:
        data = json.loads(read_text_shared(params_file(home)))
    except (FileNotFoundError, ValueError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _key(provider: str, model: str) -> str:
    return model if "/" in model else (f"{provider}/{model}" if provider else model)


def get_params(provider: str, model: str, home: Optional[Path] = None) -> dict[str, Any]:
    """Stored tunables for ``provider/model`` (empty if none tuned)."""
    return dict(_read(home).get("models", {}).get(_key(provider, model), {}))


def save_params(provider: str, model: str, values: dict[str, Any],
                home: Optional[Path] = None) -> None:
    """Merge ``values`` into the stored tunables for ``provider/model``.

    Only catalogued keys with a non-``None`` value are kept; passing ``None``
    for a key clears it (falls back to the model/SDK default).
    """
    home = home or napmem_home()
    data = _read(home)
    models = data.setdefault("models", {})
    key = _key(provider, model)
    entry = dict(models.get(key, {}))
    for k, v in values.items():
        if k not in _BY_KEY:
            continue
        if v is None:
            entry.pop(k, None)
        else:
            entry[k] = v
    if entry:
        models[key] = entry
    else:
        models.pop(key, None)
    atomic_write_json(params_file(home), data, _PARAMS_FILE_MODE)


def clear_params(provider: str, model: str, home: Optional[Path] = None) -> None:
    home = home or napmem_home()
    data = _read(home)
    models = data.get("models", {})
    if models.pop(_key(provider, model), None) is not None:
        atomic_write_json(params_file(home), data, _PARAMS_FILE_MODE)


# -- apply to an LLM constructor call ---------------------------------------


def apply_to_kwargs(provider: str, model: str, kwargs: dict[str, Any],
                    home: Optional[Path] = None) -> dict[str, Any]:
    """Fold per-model settings into ``LLM(**kwargs)``.

    Order, lowest precedence first: (1) the model's curated ``llm_defaults``
    (e.g. SubQ fixes temperature=1, reasoning defaults to high, sets costs and
    context), then (2) the user's stored overrides from the sidecar. So a
    hand-known model gets correct provider defaults, and whatever the user tunes
    on top wins.
    """
    full = model if "/" in model else f"{provider}/{model}"
    curated = KNOWN_MODELS.get(full) or KNOWN_MODELS.get(model)
    if curated is not None:
        kwargs.update(curated.llm_defaults)

    stored = get_params(provider, model, home)
    for key, value in stored.items():
        spec = _BY_KEY.get(key)
        if spec is None or value is None:
            continue
        kwargs[spec.llm_field] = value
    return kwargs
