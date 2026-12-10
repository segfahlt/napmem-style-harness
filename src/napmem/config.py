"""Runtime data location for napmem.

Everything napmem writes at runtime (device identity, sequence state, event
segments, artifacts, the error log) lives under a single root directory,
``~/.napmem`` by default. This keeps the git repository free of any captured
data and makes the on-disk layout trivially relocatable for tests (via the
``NAPMEM_HOME`` environment variable) or multi-profile setups.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from napmem.osutil import O_BINARY, chmod_private, publish_create_only, replace_atomic, unlink_quiet

NAPMEM_HOME_ENV_VAR = "NAPMEM_HOME"
_DEFAULT_HOME = "~/.napmem"
_DIR_MODE = 0o700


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


def sync_state_file(remote: str, home: Path | None = None) -> Path:
    """Per-remote sync bookkeeping (what was pushed/pulled). A rebuildable cache,
    never the source of truth: losing it only costs redundant (idempotent) work."""
    return (home or napmem_home()) / "sync" / f"{remote}.json"


def sync_policy_file(home: Path | None = None) -> Path:
    return (home or napmem_home()) / "sync_policy.json"


def sync_remotes_file(home: Path | None = None) -> Path:
    return (home or napmem_home()) / "sync_remotes.json"


def memory_index_file(home: Path | None = None) -> Path:
    """The rebuildable SQLite search index over raw events and derived records."""
    return (home or napmem_home()) / "index" / "v1" / "memory.sqlite"


def dataset_policy_file(home: Path | None = None) -> Path:
    return (home or napmem_home()) / "dataset_policy.json"


def datasets_root(home: Path | None = None) -> Path:
    """Compiled datasets, the permanent split ledger and their audit records."""
    return (home or napmem_home()) / "datasets" / "v1"


def models_root(home: Path | None = None) -> Path:
    """Model registry ledger, promotion policy, and registered candidate metadata."""
    return (home or napmem_home()) / "models" / "v1"


def training_root(home: Path | None = None) -> Path:
    """Training job directories (spec, state, checkpoints, final record)."""
    return (home or napmem_home()) / "training" / "v1"


def device_file(home: Path | None = None) -> Path:
    return (home or napmem_home()) / "device.json"


def capture_errors_log(home: Path | None = None) -> Path:
    return (home or napmem_home()) / "capture.errors.log"


def profiles_file(home: Path | None = None) -> Path:
    return (home or napmem_home()) / "profiles.json"


def atomic_write_json(path: Path, data: dict, mode: int) -> None:
    """Write ``data`` as JSON to ``path`` via tmp-then-rename, ``mode``-permissioned.

    Shared by :mod:`napmem.device` (``device.json``) and
    :mod:`napmem.cli.profiles` (``profiles.json``) -- a crash mid-write can
    never leave a corrupt/partial file behind, and the parent directory is
    locked to ``0700`` along the way.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    chmod_private(path.parent, _DIR_MODE)
    tmp_path = path.with_name(f".{path.name}.tmp-{os.getpid()}-{os.urandom(4).hex()}")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_BINARY, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        chmod_private(tmp_path, mode)
        replace_atomic(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_create_json(path: Path, data: dict, mode: int) -> bool:
    """Create ``path`` with ``data`` only if it does not exist yet; never overwrite.

    Returns True if this call created it, False if it already existed (another
    process won the race). The content is fully written and fsync'd to a private
    temp file first and then published atomically, so a concurrent reader can
    never see a partial file -- whoever loses the race can safely read the
    winner's file back.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    chmod_private(path.parent, _DIR_MODE)
    tmp_path = path.with_name(f".{path.name}.new-{os.getpid()}-{os.urandom(4).hex()}")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_BINARY, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        chmod_private(tmp_path, mode)
        try:
            publish_create_only(tmp_path, path)
        except FileExistsError:
            return False
        return True
    finally:
        unlink_quiet(tmp_path)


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
        chmod_private(path.parent, _DIR_MODE)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | O_BINARY, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8", newline="\n") as f:
            f.write(_json.dumps(record, sort_keys=True, default=str) + "\n")
    except Exception:
        pass
