"""Hardware description and GPU probing (via ``nvidia-smi`` when present)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class GpuStatus:
    name: str
    total_mb: int
    free_mb: int
    utilization_pct: int


Probe = Callable[[], Optional[list[GpuStatus]]]


def nvidia_smi_probe() -> Optional[list[GpuStatus]]:
    """GPU status from ``nvidia-smi``, or None if it is not installed or fails."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            try:
                gpus.append(GpuStatus(parts[0], int(parts[1]), int(parts[2]), int(parts[3])))
            except ValueError:
                continue
    return gpus or None


def describe_hardware(probe: Probe = nvidia_smi_probe) -> dict:
    gpus = probe()
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "gpus": [{"name": g.name, "total_mb": g.total_mb} for g in gpus] if gpus else [],
    }
