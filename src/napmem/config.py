"""Runtime data location for napmem.

Everything napmem writes at runtime (device identity, sequence state, event
segments, artifacts, the error log) lives under a single root directory,
``~/.napmem`` by default. This keeps the git repository free of any captured
data and makes the on-disk layout trivially relocatable for tests (via the
``NAPMEM_HOME`` environment variable) or multi-profile setups.
"""

from __future__ import annotations

import os
from pathlib import Path

NAPMEM_HOME_ENV_VAR = "NAPMEM_HOME"
_DEFAULT_HOME = "~/.napmem"


def napmem_home() -> Path:
    """Return the root directory for napmem's runtime data.

    Resolution order:
      1. ``$NAPMEM_HOME``, if set (not expanded further — used verbatim,
         though ``~`` is still expanded for convenience).
      2. ``~/.napmem``.

    The directory is *not* created here; callers that need it to exist
    should create it explicitly (see :mod:`napmem.device`).
    """
    override = os.environ.get(NAPMEM_HOME_ENV_VAR)
    if override:
        return Path(override).expanduser()
    return Path(_DEFAULT_HOME).expanduser()


def events_root(home: Path | None = None) -> Path:
    return (home or napmem_home()) / "events" / "v1"


def derived_root(home: Path | None = None) -> Path:
    """Root of the derived-data tree (episodes/nodes/relationships).

    Physically separate from ``events_root`` -- see
    ``docs/episode-architecture.md`` -- so derivation activity (which may be
    slow, e.g. a future model-based enrichment step) can never contend for
    the raw-capture write lock, and so the whole tree can be deleted and
    regenerated from raw events without touching canonical capture data.
    """
    return (home or napmem_home()) / "derived" / "v1"


def derived_seq_root(home: Path | None = None) -> Path:
    """Root for derived-stream per-device sequence counters.

    A separate namespace from ``seq_root`` (raw events' counters) for the
    same reason as ``derived_root``: independent write paths, never
    contending with each other.
    """
    return (home or napmem_home()) / "seq" / "derived"


def artifacts_root(home: Path | None = None) -> Path:
    return (home or napmem_home()) / "artifacts" / "v1"


def seq_root(home: Path | None = None) -> Path:
    return (home or napmem_home()) / "seq"


def device_file(home: Path | None = None) -> Path:
    return (home or napmem_home()) / "device.json"


def capture_errors_log(home: Path | None = None) -> Path:
    return (home or napmem_home()) / "capture.errors.log"


def append_capture_log(record: dict, home: Path | None = None) -> None:
    """Append one JSON-line record to ``capture.errors.log``.

    Shared, best-effort operational log for the capture subsystem: recorder
    failures (see :mod:`napmem.recorder`) and scrubber redaction audit
    entries (see :mod:`napmem.events.scrubber`) both land here. Never raises
    -- a logging failure must not compound a capture failure.
    """
    import json as _json

    path = capture_errors_log(home)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(_json.dumps(record, sort_keys=True, default=str) + "\n")
    except Exception:
        pass
