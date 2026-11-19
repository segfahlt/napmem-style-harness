"""The prompt info bar for ``napmem chat --tui``.

A persistent one-line summary under the input box: provider, model, the saved
profile name (if any), and context-window usage -- so you can see what you're
talking to and how full its context is without digging. Everything here is pure
and best-effort: if a value isn't known (no metrics yet, litellm can't price the
model, no context window advertised) the field is simply omitted rather than
shown as a placeholder, so the bar never lies or crashes a render.

Coloring lives in :mod:`napmem.cli.tui.colors`; this module only builds plain
text and hands back the pieces so the caller can style them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


def format_tokens(n: Optional[int]) -> Optional[str]:
    """Human-friendly token count: ``131072`` -> ``131k``, ``999`` -> ``999``."""
    if n is None or n <= 0:
        return None
    if n >= 1_000_000:
        return f"{n / 1_000_000:.0f}M"
    if n >= 1000:
        return f"{n / 1000:.0f}k"
    return str(n)


def model_context_window(model: str) -> Optional[int]:
    """Best-effort context-window size for ``model``.

    Checks napmem's curated/hand-known model specs first (e.g. SubQ, which is
    OpenAI-compatible and unknown to litellm), then litellm's model table.
    Returns ``None`` when nothing knows the model (callers omit the field).
    """
    if not model:
        return None
    # Curated knowledge wins (it's exact for the models we've verified).
    try:
        from napmem import model_params

        curated = model_params.KNOWN_MODELS.get(model)
        if curated is not None:
            w = curated.capabilities.get("max_input_tokens")
            if w:
                return int(w)
    except Exception:  # noqa: BLE001
        pass
    try:
        import litellm

        info = litellm.get_model_info(model)
        window = info.get("max_input_tokens")
        return int(window) if window else None
    except Exception:
        return None


@dataclass
class ContextUsage:
    """What we know about context fill, from the SDK's live metrics."""

    used: Optional[int] = None       # last-turn prompt tokens (the live context size)
    window: Optional[int] = None     # context window, if advertised
    cost: Optional[float] = None     # accumulated cost, if tracked

    @property
    def pct(self) -> Optional[int]:
        if self.used and self.window:
            return max(0, min(100, round(100 * self.used / self.window)))
        return None


def context_usage(state: Any) -> ContextUsage:
    """Read live context usage off a conversation's ``state.stats`` metrics.

    The SDK reports each turn's prompt size in ``TokenUsage``; the most recent
    one is the current context size, and ``context_window`` (when set) is the
    ceiling. Wrapped in a blanket try -- a metrics shape change must degrade to
    "unknown", never break the info bar.
    """
    try:
        metrics = state.stats.get_combined_metrics()
    except Exception:
        return ContextUsage()
    used = window = None
    cost = None
    try:
        usages = getattr(metrics, "token_usages", None) or []
        if usages:
            last = usages[-1]
            used = int(getattr(last, "prompt_tokens", 0) or 0) or None
            window = int(getattr(last, "context_window", 0) or 0) or None
        acc = getattr(metrics, "accumulated_token_usage", None)
        if window is None and acc is not None:
            window = int(getattr(acc, "context_window", 0) or 0) or None
        accumulated_cost = getattr(metrics, "accumulated_cost", None)
        if accumulated_cost:
            cost = float(accumulated_cost)
    except Exception:
        pass
    return ContextUsage(used=used, window=window, cost=cost)


@dataclass
class InfoFields:
    """The styled pieces of the info bar, in display order."""

    provider: str = ""
    model: str = ""
    profile: Optional[str] = None
    context: Optional[str] = None     # e.g. "12k/131k (9%)"
    cost: Optional[str] = None        # e.g. "$0.0042"

    def is_empty(self) -> bool:
        return not (self.provider or self.model or self.profile or self.context or self.cost)


def build_fields(
    *,
    provider: str,
    model: str,
    profile: Optional[str] = None,
    usage: Optional[ContextUsage] = None,
    fallback_window: Optional[int] = None,
) -> InfoFields:
    """Assemble the info bar's pieces from resolution + live usage.

    ``fallback_window`` (a litellm lookup done once at startup) is used when the
    metrics have not reported a window yet -- so the ceiling is visible before
    the first turn, and ``used`` shows as ``0`` only once there's a window.
    """
    usage = usage or ContextUsage()
    window = usage.window or fallback_window

    context = None
    used_fmt = format_tokens(usage.used)
    window_fmt = format_tokens(window)
    if used_fmt and window_fmt:
        pct = usage.pct
        context = f"{used_fmt}/{window_fmt}" + (f" ({pct}%)" if pct is not None else "")
    elif window_fmt:
        # Only the ceiling is known (no usage yet); the info bar's "ctx" label
        # supplies the word, so don't repeat it here.
        context = window_fmt
    elif used_fmt:
        context = f"~{used_fmt}"

    cost = f"${usage.cost:.4f}" if usage.cost else None

    return InfoFields(
        provider=provider or "",
        model=model or "",
        profile=profile,
        context=context,
        cost=cost,
    )
