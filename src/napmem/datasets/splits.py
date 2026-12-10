"""The permanent train / evaluation split ledger.

AGENTS.md: "Prevent evaluation examples from entering training datasets" and keep a
*permanent* held-out evaluation set. The split is therefore decided **once per group
and never changed**:

* A *group* is a session by default (or a repository, so near-duplicate work in one
  repo cannot straddle the boundary). Examples inherit their group's split, which
  also keeps one session's turns from leaking across it.
* On first sight a group is assigned by a fixed hash rule --
  ``sha256("napmem-split-v1:" + group) % 10000 < holdout_bp`` -- or to the holdout if
  it was pinned with an ``eval.pinned`` event. The result is appended to an
  append-only, hash-chained ledger.
* **First assignment wins.** Afterwards the ledger is authoritative: changing
  ``holdout_bp`` later affects only groups never seen before, and a group that has
  been trained on can never become evaluation data (nor the reverse). Pinning a group
  that was already assigned to train is reported as a conflict, not applied.
* Tampering is detectable: every entry carries the hash of the previous entry.

The hash rule is deterministic, so two devices with the same policy assign unseen
groups identically without coordinating.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from napmem.config import datasets_root
from napmem.locking import device_lock
from napmem.osutil import O_BINARY, write_all

RULE_VERSION = 1
GENESIS = "0" * 64


class LedgerCorruptError(RuntimeError):
    """The split ledger was edited or truncated. Refuse to build anything."""


@dataclass(frozen=True)
class SplitDecision:
    split: str            # "train" | "holdout"
    source: str           # "hash" | "pin" | "ledger"
    conflict: Optional[str] = None


def hash_bucket(group_key: str) -> int:
    digest = hashlib.sha256(f"napmem-split-v{RULE_VERSION}:{group_key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % 10_000


def rule_split(group_key: str, holdout_bp: int) -> str:
    return "holdout" if hash_bucket(group_key) < holdout_bp else "train"


def _entry_hash(prev: str, entry: dict) -> str:
    canonical = json.dumps(entry, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256((prev + canonical).encode("utf-8")).hexdigest()


class SplitLedger:
    def __init__(self, home: Path):
        self.dir = datasets_root(home)
        self.path = self.dir / "splits.jsonl"
        self._entries: dict[str, dict] = {}
        self._tip = GENESIS
        self._load()

    def _load(self) -> None:
        self._entries.clear()
        self._tip = GENESIS
        if not self.path.exists():
            return
        data = self.path.read_bytes()
        if data and not data.endswith(b"\n"):
            raise LedgerCorruptError(f"{self.path}: truncated last line")
        for lineno, line in enumerate(data.split(b"\n"), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line.decode("utf-8"))
                entry, claimed, prev = record["entry"], record["hash"], record["prev"]
            except (ValueError, KeyError, UnicodeDecodeError):
                raise LedgerCorruptError(f"{self.path}:{lineno}: unreadable entry") from None
            if prev != self._tip or _entry_hash(prev, entry) != claimed:
                raise LedgerCorruptError(f"{self.path}:{lineno}: hash chain broken (ledger was modified)")
            if entry["group_key"] in self._entries:
                raise LedgerCorruptError(f"{self.path}:{lineno}: group assigned twice")
            self._entries[entry["group_key"]] = entry
            self._tip = claimed

    def get(self, group_key: str) -> Optional[dict]:
        return self._entries.get(group_key)

    @property
    def tip(self) -> str:
        return self._tip

    def __len__(self) -> int:
        return len(self._entries)

    def groups(self, split: Optional[str] = None) -> list[str]:
        return sorted(k for k, e in self._entries.items() if split is None or e["split"] == split)

    def decide(self, group_key: str, holdout_bp: int, pinned: bool, record: bool) -> SplitDecision:
        """Return (and, if ``record``, persist) the split for a group. First assignment wins."""
        def _from_existing(existing: dict[str, Any]) -> SplitDecision:
            conflict = None
            if pinned and existing["split"] != "holdout":
                conflict = "pinned to evaluation after it was assigned to train; keeping train (cannot un-train)"
            return SplitDecision(existing["split"], "ledger", conflict)

        existing = self.get(group_key)
        if existing is not None:
            return _from_existing(existing)
        if pinned:
            decision = SplitDecision("holdout", "pin")
        else:
            decision = SplitDecision(rule_split(group_key, holdout_bp), "hash")
        if record:
            winner = self._append(group_key, decision, holdout_bp)
            if winner is not None:
                return _from_existing(winner)
        return decision

    def _append(self, group_key: str, decision: SplitDecision, holdout_bp: int) -> Optional[dict[str, Any]]:
        entry = {
            "group_key": group_key,
            "split": decision.split,
            "source": decision.source,
            "rule_version": RULE_VERSION,
            "holdout_bp": holdout_bp,
            "assigned_at": datetime.now(timezone.utc).isoformat(),
        }
        self.dir.mkdir(parents=True, exist_ok=True)
        with device_lock(self.dir):
            self._load()  # another process may have appended while we waited
            if group_key in self._entries:
                return self._entries[group_key]
            digest = _entry_hash(self._tip, entry)
            line = json.dumps({"entry": entry, "prev": self._tip, "hash": digest}, sort_keys=True, separators=(",", ":")) + "\n"
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | O_BINARY, 0o600)
            try:
                write_all(fd, line.encode("utf-8"))
                os.fsync(fd)
            finally:
                os.close(fd)
            self._entries[group_key] = entry
            self._tip = digest
            return None
