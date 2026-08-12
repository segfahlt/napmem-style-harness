"""The event envelope integrity-hash recipe.

Documented verbatim in ``docs/event-schema.md`` so it is independently
reproducible by anything that reads the raw JSONL (a dataset compiler, an
external auditor, a different language's implementation) without needing to
import this module.

Recipe: sha256 over
``json.dumps(fields_minus_hash, sort_keys=True, separators=(",", ":"), default=str)``
where ``fields_minus_hash`` is the envelope's field dict, JSON-mode
serialized (enums to their values, datetimes to ISO 8601 strings, etc. --
i.e. ``model_dump(mode="json")``) with the ``integrity_hash`` key itself
removed. ``default=str`` is a defensive fallback for any value JSON-mode
dumping didn't already reduce to a native JSON type; it should not normally
be exercised.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping


def compute_integrity_hash(fields_minus_hash: Mapping[str, Any]) -> str:
    """Return the hex sha256 digest for a field dict with no ``integrity_hash`` key."""
    if "integrity_hash" in fields_minus_hash:
        raise ValueError(
            "fields_minus_hash must not contain 'integrity_hash' "
            "(the hash cannot include itself)"
        )
    canonical = json.dumps(
        fields_minus_hash,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
