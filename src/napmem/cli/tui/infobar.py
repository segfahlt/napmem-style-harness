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
    estimated: bool = False          # fill is carried over from a previous model

    @property
    def pct(self) -> Optional[int]:
        if self.used and self.window:
            return max(0, min(100, round(100 * self.used / self.window)))
        return None


@dataclass
class ModelCost:
    """One model's contribution to the session (for the cost breakdown)."""

    model: str                       # e.g. "deepseek/deepseek-chat"
    cost: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_read_tokens: int = 0
    turns: int = 0


@dataclass
class SessionCost:
    """The whole session's cost, broken down per model and summed."""

    per_model: list[ModelCost] = field(default_factory=list)

    @property
    def total(self) -> float:
        return sum(m.cost for m in self.per_model)

    @property
    def multi_model(self) -> bool:
        return len([m for m in self.per_model if m.cost or m.turns]) > 1


def _friendly_model(model: str) -> str:
    """Strip an OpenAI-compat routing prefix (SubQ builds as openai/<id>)."""
    return model or "?"


def recompute_cost(metrics: Any, model: str) -> Optional[float]:
    """Recompute a model's cost correctly from recorded usage, if prices are known.

    The SDK's ``accumulated_cost`` prices *every* prompt token at the input rate
    -- including cache hits -- because ``LLM`` has no cached-input cost field. So
    a session heavy on prompt caching is badly over-counted (e.g. SubQ showing
    ~$17 when the provider bills ~$3). When we know the model's per-token prices
    (:data:`napmem.model_params.KNOWN_MODELS`), recompute from the per-turn
    ``TokenUsage`` (which keeps ``cache_read_tokens``):

        (prompt - cached) * input + cached * cached_input + completion * output

    Returns ``None`` when the model's prices aren't known, so the caller falls
    back to the SDK's own ``accumulated_cost``.
    """
    try:
        from napmem.model_params import KNOWN_MODELS

        kn = KNOWN_MODELS.get(model)
        if kn is None:
            # metrics.model_name is the litellm form (e.g. openai/subq-savant-1.4)
            # while KNOWN_MODELS is keyed by the canonical provider/id -- match by
            # the trailing model id so the lookup still finds it.
            tail = model.split("/", 1)[-1]
            kn = next((v for k, v in KNOWN_MODELS.items() if k.split("/", 1)[-1] == tail), None)
        if kn is None or kn.input_cost_per_token is None or kn.output_cost_per_token is None:
            return None
        cached_rate = kn.cached_input_cost_per_token if kn.cached_input_cost_per_token is not None else kn.input_cost_per_token
        total = 0.0
        usages = getattr(metrics, "token_usages", None) or []
        for u in usages:
            pt = int(getattr(u, "prompt_tokens", 0) or 0)
            ct = int(getattr(u, "completion_tokens", 0) or 0)
            cr = int(getattr(u, "cache_read_tokens", 0) or 0)
            cr = min(cr, pt)                      # never price more cached than was sent
            total += (pt - cr) * kn.input_cost_per_token
            total += cr * cached_rate
            total += ct * kn.output_cost_per_token
        return total if usages else None
    except Exception:  # noqa: BLE001
        return None


def session_costs(state: Any) -> SessionCost:
    """Per-model cost/token breakdown from the conversation's usage metrics.

    Each model gets its own ``usage_id`` (see ``profiles.usage_id_for``), so the
    SDK keeps a separate ``Metrics`` per model in ``stats.usage_to_metrics``.
    We read them all and assemble one entry per model, plus (via ``.total``) the
    summed session cost -- which stays correct across a mid-session model switch.
    Cost is recomputed from usage when the model's prices are known (so cache
    hits are priced correctly), else the SDK's ``accumulated_cost``.
    Blanket try: a metrics shape change must degrade to "unknown", not crash.
    """
    per_model: list[ModelCost] = []
    try:
        stats = state.stats
        usage_to_metrics = getattr(stats, "usage_to_metrics", None)
        if not usage_to_metrics:
            return SessionCost()
        for _usage_id, metrics in usage_to_metrics.items():
            try:
                model = getattr(metrics, "model_name", "") or "?"
                acc = getattr(metrics, "accumulated_token_usage", None)
                cost = recompute_cost(metrics, model)
                if cost is None:
                    cost = float(getattr(metrics, "accumulated_cost", 0.0) or 0.0)
                per_model.append(ModelCost(
                    model=_friendly_model(model),
                    cost=cost,
                    prompt_tokens=int(getattr(acc, "prompt_tokens", 0) or 0) if acc else 0,
                    completion_tokens=int(getattr(acc, "completion_tokens", 0) or 0) if acc else 0,
                    cache_read_tokens=int(getattr(acc, "cache_read_tokens", 0) or 0) if acc else 0,
                    turns=len(getattr(metrics, "token_usages", []) or []),
                ))
            except Exception:  # noqa: BLE001 - skip a malformed entry
                continue
    except Exception:  # noqa: BLE001
        return SessionCost()
    # Order most-expensive first, then anything with only turns.
    per_model.sort(key=lambda m: (m.cost, m.turns), reverse=True)
    return SessionCost(per_model=per_model)


def _last_turn(metrics: Any) -> Any:
    usages = getattr(metrics, "token_usages", None) or []
    return usages[-1] if usages else None


def context_usage(state: Any, *, usage_id: Optional[str] = None,
                  window: Optional[int] = None) -> ContextUsage:
    """Read live context usage off a conversation's ``state.stats`` metrics.

    ``usage_id`` names the *current* model's metrics (see
    ``profiles.usage_id_for``) and ``window`` is the current model's context
    ceiling. Both matter after a mid-session model switch: the combined metrics'
    last turn belongs to the *previous* model, so reading it would show that
    model's window and fill.

    Fill: the current model's own last prompt size once it has taken a turn.
    Before that, the conversation history still carries over to the new model,
    so the best estimate is the most recent prompt size from any model, flagged
    ``estimated`` (rendered with a ``~``). Cost is the summed session cost
    across every model (see :func:`session_costs`). Never raises.
    """
    try:
        stats = state.stats
        combined = stats.get_combined_metrics()
    except Exception:
        return ContextUsage(window=window)
    used = None
    estimated = False
    cost = None
    try:
        current = (getattr(stats, "usage_to_metrics", None) or {}).get(usage_id) if usage_id else None
        last = _last_turn(current) if current is not None else None
        if last is None and usage_id is None:
            last = _last_turn(combined)          # legacy: no current-model id known
        if last is not None:
            used = int(getattr(last, "prompt_tokens", 0) or 0) or None
            if window is None:
                window = int(getattr(last, "context_window", 0) or 0) or None
        else:
            # The new model hasn't answered yet; history carries over, so the
            # next prompt is roughly the previous model's last prompt size.
            prev = _last_turn(combined)
            if prev is not None:
                used = int(getattr(prev, "prompt_tokens", 0) or 0) or None
                estimated = used is not None
    except Exception:
        pass
    # Sum cost across all models (per-model usage_ids), not the blended metric.
    # Fall back to the combined metric's accumulated cost when per-model data
    # isn't available (older state shapes, or before any usage id is registered).
    try:
        total = session_costs(state).total
        if total:
            cost = total
    except Exception:  # noqa: BLE001
        total = 0
    if not cost:
        acc_cost = getattr(combined, "accumulated_cost", None)
        cost = float(acc_cost) if acc_cost else None
    return ContextUsage(used=used, window=window, cost=cost, estimated=estimated)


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
    # The current model's own ceiling wins over anything read off metrics: after
    # a model switch the metrics can still describe the previous model.
    window = fallback_window or usage.window

    context = None
    used_fmt = format_tokens(usage.used)
    window_fmt = format_tokens(window)
    if used_fmt and window_fmt:
        prefix = "~" if usage.estimated else ""
        pct = (max(0, min(100, round(100 * usage.used / window))) if usage.used and window else None)
        context = f"{prefix}{used_fmt}/{window_fmt}" + (f" ({pct}%)" if pct is not None else "")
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


def format_cost(amount: Optional[float]) -> str:
    """A readable dollar amount; more precision for very small totals."""
    if not amount:
        return "$0"
    if amount < 0.01:
        return f"${amount:.6f}".rstrip("0").rstrip(".")
    return f"${amount:.4f}"


def cost_breakdown_rows(scost: SessionCost) -> list[tuple[str, str]]:
    """Rows for the session-cost menu: (label, detail) per model, then a total.

    ``label`` is the model name (``detail`` carries tokens/turns/cost); the last
    row labelled "total" carries the summed session cost. Only models that saw
    any use are shown, most expensive first.
    """
    rows: list[tuple[str, str]] = []
    for m in scost.per_model:
        if not (m.cost or m.turns):
            continue
        bits = [format_cost(m.cost)]
        if m.turns:
            bits.append(f"{m.turns} turn" + ("s" if m.turns != 1 else ""))
        tok = m.prompt_tokens + m.completion_tokens
        if tok:
            bits.append(f"in {format_tokens(m.prompt_tokens) or 0} / out {format_tokens(m.completion_tokens) or 0}")
        if m.cache_read_tokens:
            bits.append(f"cached {format_tokens(m.cache_read_tokens)}")
        rows.append((m.model, "  ·  ".join(bits)))
    if rows:
        rows.append(("total", format_cost(scost.total)))
    return rows
