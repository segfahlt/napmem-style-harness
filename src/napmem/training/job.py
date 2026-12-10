"""Training job specification and preflight.

A job reads ONLY the ``train/`` files of an *audited, untainted* dataset. Preflight refuses
to start otherwise, so a dataset that has had a later invalidation, whose files were tampered
with, or that fails the independent audit can never be trained on.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from napmem.datasets import audit as dataset_audit
from napmem.datasets import store as dataset_store
from napmem.models.registry import PURPOSES
from napmem.training.hardware import Probe, describe_hardware, nvidia_smi_probe

METHODS = ("qlora", "lora", "sft", "dpo")


class JobSpecError(ValueError):
    pass


@dataclass(frozen=True)
class Resources:
    min_free_vram_mb: int = 8_000
    max_gpu_util_pct: int = 30          # do not START if the GPU is already this busy
    yield_if_other_gpu_mb: int = 1_024  # STOP/yield if other processes hold more than this
    allow_cpu: bool = False


@dataclass(frozen=True)
class JobSpec:
    name: str
    purpose: str
    dataset: str                        # "name" (latest) or "name@version"; resolved and pinned at start
    products: tuple[str, ...]
    base_model: str
    method: str = "qlora"
    hyperparams: dict = field(default_factory=dict)
    seed: int = 1234
    max_steps: int = 100
    checkpoint_every: int = 10
    resources: Resources = field(default_factory=Resources)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["products"] = sorted(self.products)
        return d

    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def parse_spec(raw: object) -> JobSpec:
    if not isinstance(raw, dict):
        raise JobSpecError("job spec must be a JSON object")
    for key in ("name", "purpose", "dataset", "products", "base_model"):
        if key not in raw:
            raise JobSpecError(f"missing field: {key}")
    unknown = set(raw) - set(JobSpec.__dataclass_fields__)
    if unknown:
        raise JobSpecError(f"unknown field(s): {', '.join(sorted(unknown))}")
    if raw["purpose"] not in PURPOSES:
        raise JobSpecError(f"purpose must be one of {', '.join(PURPOSES)}")
    if not isinstance(raw["name"], str) or not raw["name"].replace("-", "").replace("_", "").isalnum():
        raise JobSpecError("name must be letters, digits, - and _")
    products = raw["products"]
    if not isinstance(products, list) or not products or not all(isinstance(p, str) for p in products):
        raise JobSpecError("products must be a non-empty list of product names")
    method = raw.get("method", "qlora")
    if method not in METHODS:
        raise JobSpecError(f"method must be one of {', '.join(METHODS)}")
    for key in ("seed", "max_steps", "checkpoint_every"):
        v = raw.get(key, getattr(JobSpec, key, 1))
        if isinstance(v, bool) or not isinstance(v, int) or v < (0 if key == "seed" else 1):
            raise JobSpecError(f"{key} must be an integer >= {0 if key == 'seed' else 1}")
    if not isinstance(raw.get("hyperparams", {}), dict):
        raise JobSpecError("hyperparams must be an object")
    res_raw = raw.get("resources", {})
    if not isinstance(res_raw, dict) or set(res_raw) - set(Resources.__dataclass_fields__):
        raise JobSpecError("resources has unknown fields")
    return JobSpec(
        name=raw["name"], purpose=raw["purpose"], dataset=str(raw["dataset"]), products=tuple(products),
        base_model=str(raw["base_model"]), method=method, hyperparams=dict(raw.get("hyperparams", {})),
        seed=raw.get("seed", 1234), max_steps=raw.get("max_steps", 100), checkpoint_every=raw.get("checkpoint_every", 10),
        resources=Resources(**res_raw),
    )


@dataclass
class Preflight:
    problems: list[str] = field(default_factory=list)
    dataset: Optional[dict] = None                 # {"name","version","dataset_id","manifest_sha256"}
    train_files: list[Path] = field(default_factory=list)
    train_example_count: int = 0
    train_data_sha256: str = ""
    hardware: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.problems


def preflight(home: Path, spec: JobSpec, probe: Probe = nvidia_smi_probe) -> Preflight:
    out = Preflight(hardware=describe_hardware(probe))
    try:
        ref = dataset_store.resolve(home, spec.dataset)
        manifest = dataset_store.load_manifest(ref)
    except dataset_store.DatasetError as exc:
        out.problems.append(str(exc))
        return out
    out.dataset = {"name": ref.name, "version": ref.version, "dataset_id": manifest["dataset_id"],
                   "manifest_sha256": hashlib.sha256((ref.path / "manifest.json").read_bytes()).hexdigest()}

    # The LIVE state decides, not a marker file someone may never have written: verify re-evaluates every
    # example's source events against the governance annotations that exist right now.
    ver = dataset_audit.verify(home, ref)
    out.problems += [f"verify: {p}" for p in ver.problems]
    out.problems += [f"verify: tainted example {eid[:12]} ({', '.join(why)})" for eid, why in sorted(ver.tainted_examples.items())]
    aud = dataset_audit.audit(home, ref)
    out.problems += [f"audit: {p}" for p in aud.problems]

    available = {f["product"] for f in manifest["files"] if f["split"] == "train"}
    missing = sorted(set(spec.products) - available)
    if missing:
        out.problems.append(f"dataset has no train/ data for product(s): {', '.join(missing)}")
    from napmem.osutil import resolve_within

    h = hashlib.sha256()
    for f in sorted(manifest["files"], key=lambda f: f["path"]):
        if f["split"] != "train" or f["product"] not in spec.products:
            continue
        try:
            path = resolve_within(ref.path, f["path"])
        except ValueError as exc:
            out.problems.append(f"unsafe manifest path {f['path']!r}: {exc}")
            continue
        if path.parent.name != "train":
            out.problems.append(f"refusing non-train path {f['path']!r}")
            continue
        out.train_files.append(path)
        out.train_example_count += f["lines"]
        h.update(f["path"].encode("utf-8") + b":" + f["sha256"].encode("ascii") + b"\n")
    out.train_data_sha256 = h.hexdigest()
    if not out.train_files:
        out.problems.append("no training files selected")
    elif out.train_example_count == 0:
        out.problems.append("the selected training files contain no examples")
    return out
