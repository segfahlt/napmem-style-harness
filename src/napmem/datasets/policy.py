"""The dataset policy: what may become training data.

Fail-closed by construction. With no policy file every default is the restrictive
one: nothing is eligible until it is explicitly made eligible (per event, per
session, or globally with ``default_eligibility: "eligible"``), no model's output
may be a training target until its provider is on ``allowed_providers`` (the
provider-terms review AGENTS.md requires), and an example containing a secret is
excluded, not patched up.

The policy's canonical hash is written into every dataset manifest, so a dataset
records exactly which rules produced it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from napmem.config import atomic_write_json, dataset_policy_file
from napmem.osutil import read_text_shared

POLICY_VERSION = 1
_ELIGIBILITY = ("unknown", "eligible")
_GROUP_BY = ("session", "repository")
_ON_SECRET = ("exclude", "redact")
LABEL_STRENGTHS = ("inferred", "verified", "explicit")  # weakest -> strongest


class PolicyError(ValueError):
    """The policy file is malformed or unsafe."""


@dataclass(frozen=True)
class DatasetPolicy:
    # Eligibility. "unknown" means: only data explicitly marked eligible qualifies.
    default_eligibility: str = "unknown"
    # Providers (or "provider/model") whose OUTPUT may be a training target. Empty =
    # no model-generated content may be trained on. Never assume it is allowed.
    allowed_providers: tuple[str, ...] = ()
    allow_unattributed_model_output: bool = False
    # Exclusions (AGENTS.md: configurable excluded paths, repositories, file types,
    # tools, sessions). Paths are glob patterns (fnmatch); file types are "*.ext".
    exclude_harnesses: tuple[str, ...] = ()
    exclude_event_types: tuple[str, ...] = ()
    exclude_tools: tuple[str, ...] = ()
    exclude_paths: tuple[str, ...] = ()
    exclude_repositories: tuple[str, ...] = ()
    exclude_sessions: tuple[str, ...] = ()
    # Permanent evaluation holdout: basis points of GROUPS (sessions by default).
    holdout_bp: int = 1000
    holdout_group_by: str = "session"
    # A secret still matching the current scrubber patterns: exclude the example
    # (default, fail closed) or redact it in the dataset copy only.
    on_secret: str = "exclude"
    # Weakest label strength an example may carry. "explicit" = a human said so (rating,
    # correction, edit, accept/reject, label); "verified" = an objective outcome (a test,
    # build or lint result); "inferred" = anything weaker. Passive signals (no
    # complaint, the conversation simply continuing) are never turned into labels.
    min_label_strength: str = "verified"
    # user.rating scores at or above this are positive, at or below the other negative.
    positive_rating_min: int = 4
    negative_rating_max: int = 2
    max_context_chars: int = 24_000
    version: int = POLICY_VERSION

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, tuple):
                d[k] = sorted(v) if k != "allowed_providers" else sorted(v)
        return d

    def canonical_hash(self) -> str:
        canonical = json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def provider_allowed(self, provider: Optional[str], model: Optional[str]) -> bool:
        if not provider:
            return False
        allowed = set(self.allowed_providers)
        return provider in allowed or (model is not None and f"{provider}/{model}" in allowed)


def _strs(raw: dict, key: str) -> tuple[str, ...]:
    value = raw.get(key, [])
    if not isinstance(value, list) or not all(isinstance(x, str) and x for x in value):
        raise PolicyError(f"{key} must be a list of non-empty strings")
    return tuple(value)


def parse_policy(raw: object) -> DatasetPolicy:
    if not isinstance(raw, dict):
        raise PolicyError("dataset policy must be a JSON object")
    default = DatasetPolicy()
    unknown = set(raw) - set(asdict(default))
    if unknown:
        raise PolicyError(f"unknown policy field(s): {', '.join(sorted(unknown))}")

    def choice(key: str, allowed: tuple[str, ...]) -> str:
        value = raw.get(key, getattr(default, key))
        if value not in allowed:
            raise PolicyError(f"{key} must be one of {', '.join(allowed)}")
        return value

    holdout_bp = raw.get("holdout_bp", default.holdout_bp)
    if not isinstance(holdout_bp, int) or isinstance(holdout_bp, bool) or not 0 <= holdout_bp <= 5000:
        raise PolicyError("holdout_bp must be an integer 0..5000 (basis points of groups held out)")
    ratings = {}
    for key in ("positive_rating_min", "negative_rating_max"):
        v = raw.get(key, getattr(default, key))
        if not isinstance(v, int) or isinstance(v, bool):
            raise PolicyError(f"{key} must be an integer")
        ratings[key] = v
    if ratings["negative_rating_max"] >= ratings["positive_rating_min"]:
        raise PolicyError("negative_rating_max must be below positive_rating_min")
    max_ctx = raw.get("max_context_chars", default.max_context_chars)
    if not isinstance(max_ctx, int) or isinstance(max_ctx, bool) or max_ctx < 100:
        raise PolicyError("max_context_chars must be an integer >= 100")
    unattributed = raw.get("allow_unattributed_model_output", False)
    if not isinstance(unattributed, bool):
        raise PolicyError("allow_unattributed_model_output must be true or false")
    version = raw.get("version", POLICY_VERSION)
    if version != POLICY_VERSION:
        raise PolicyError(f"unsupported policy version {version!r}")

    return DatasetPolicy(
        default_eligibility=choice("default_eligibility", _ELIGIBILITY),
        allowed_providers=_strs(raw, "allowed_providers"),
        allow_unattributed_model_output=unattributed,
        exclude_harnesses=_strs(raw, "exclude_harnesses"),
        exclude_event_types=_strs(raw, "exclude_event_types"),
        exclude_tools=_strs(raw, "exclude_tools"),
        exclude_paths=_strs(raw, "exclude_paths"),
        exclude_repositories=_strs(raw, "exclude_repositories"),
        exclude_sessions=_strs(raw, "exclude_sessions"),
        holdout_bp=holdout_bp,
        holdout_group_by=choice("holdout_group_by", _GROUP_BY),
        on_secret=choice("on_secret", _ON_SECRET),
        min_label_strength=choice("min_label_strength", LABEL_STRENGTHS),
        positive_rating_min=ratings["positive_rating_min"],
        negative_rating_max=ratings["negative_rating_max"],
        max_context_chars=max_ctx,
    )


def load_policy(home: Optional[Path] = None) -> DatasetPolicy:
    """Missing file => the restrictive defaults. A malformed file raises (never allows)."""
    path = dataset_policy_file(home)
    try:
        text = read_text_shared(path)
    except FileNotFoundError:
        return DatasetPolicy()
    try:
        return parse_policy(json.loads(text))
    except json.JSONDecodeError as exc:
        raise PolicyError(f"{path}: not valid JSON ({exc.msg})") from None


def save_policy(policy: DatasetPolicy, home: Optional[Path] = None) -> Path:
    path = dataset_policy_file(home)
    atomic_write_json(path, policy.to_json(), 0o600)
    return path
