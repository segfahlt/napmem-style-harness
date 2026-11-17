"""Evaluate memory retrieval against labelled queries.

The gate for adding embeddings (ADR 0003): keyword search stays unless this
shows it missing things that matter. Each case names a query and the ids a good
answer must surface; the report gives hit@k, recall@k, MRR and per-query misses,
so a future semantic backend can be scored on the *same* file and compared.

Case file (JSONL), one object per line::

    {"query": "why no marker files", "kind": "evidence", "expected_ids": ["01J..."], "note": "optional"}

``kind`` is ``evidence`` (raw events, default) or ``records`` (derived records).
Read-only: it only queries the index.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from napmem.memory import tools

SearchFn = Callable[[str, str, int], list[str]]
"""``(kind, query, limit) -> ranked ids``. Swap in another backend to compare."""


class CaseFileError(ValueError):
    pass


@dataclass(frozen=True)
class Case:
    query: str
    expected_ids: tuple[str, ...]
    kind: str = "evidence"
    note: str = ""


@dataclass
class CaseResult:
    case: Case
    returned: list[str]
    rank: Optional[int]  # 1-based rank of the first expected id, or None
    found: int
    latency_ms: float


@dataclass
class SearchReport:
    k: int
    total: int = 0
    hits: int = 0
    recall_sum: float = 0.0
    mrr_sum: float = 0.0
    latencies_ms: list[float] = field(default_factory=list)
    misses: list[CaseResult] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        return self.hits / self.total if self.total else 0.0

    @property
    def recall(self) -> float:
        return self.recall_sum / self.total if self.total else 0.0

    @property
    def mrr(self) -> float:
        return self.mrr_sum / self.total if self.total else 0.0

    @property
    def p95_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        ordered = sorted(self.latencies_ms)
        return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]

    def to_dict(self) -> dict:
        return {
            "k": self.k, "cases": self.total, "hit_rate": round(self.hit_rate, 4),
            "recall": round(self.recall, 4), "mrr": round(self.mrr, 4), "p95_ms": round(self.p95_ms, 1),
            "misses": [
                {"query": m.case.query, "kind": m.case.kind, "expected": list(m.case.expected_ids), "note": m.case.note,
                 "returned": m.returned[: self.k]}
                for m in self.misses
            ],
        }


def load_cases(path: Path) -> list[Case]:
    cases: list[Case] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CaseFileError(f"line {lineno}: invalid JSON ({exc.msg})") from None
        query, expected = raw.get("query"), raw.get("expected_ids")
        if not isinstance(query, str) or not query.strip():
            raise CaseFileError(f"line {lineno}: 'query' must be a non-empty string")
        if not isinstance(expected, list) or not expected or not all(isinstance(i, str) for i in expected):
            raise CaseFileError(f"line {lineno}: 'expected_ids' must be a non-empty list of ids")
        kind = raw.get("kind", "evidence")
        if kind not in ("evidence", "records"):
            raise CaseFileError(f"line {lineno}: 'kind' must be 'evidence' or 'records'")
        cases.append(Case(query, tuple(expected), kind, str(raw.get("note", ""))))
    if not cases:
        raise CaseFileError("no cases in file")
    return cases


def lexical_search(home: Path) -> SearchFn:
    """The shipped backend: the FTS5 tools, with sensitive data excluded as in production."""

    def search(kind: str, query: str, limit: int) -> list[str]:
        if kind == "records":
            return [h["derived_id"] for h in tools.search_records(query, limit, home=home)["hits"]]
        return [h["event_id"] for h in tools.search_evidence(query, limit, home=home)["hits"]]

    return search


def evaluate_search(cases: list[Case], search: SearchFn, k: int = 5) -> SearchReport:
    report = SearchReport(k=k)
    for case in cases:
        start = time.perf_counter()
        returned = search(case.kind, case.query, k)
        latency = (time.perf_counter() - start) * 1000
        top = returned[:k]
        wanted = set(case.expected_ids)
        rank = next((i for i, rid in enumerate(top, start=1) if rid in wanted), None)
        found = len(wanted & set(top))
        result = CaseResult(case, returned, rank, found, latency)
        report.total += 1
        report.latencies_ms.append(latency)
        report.recall_sum += found / len(wanted)
        if rank is not None:
            report.hits += 1
            report.mrr_sum += 1 / rank
        else:
            report.misses.append(result)
    return report
