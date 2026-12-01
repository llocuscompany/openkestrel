"""Linux process-tree CPU accounting, owned-process NVIDIA memory snapshots and NVIDIA energy."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import NamedTuple


class Process(NamedTuple):
    parent: int
    start: int
    ticks: int


def proc_table(root: Path = Path("/proc")) -> dict[int, Process]:
    result = {}
    for path in root.iterdir():
        if not path.name.isdecimal():
            continue
        try:
            # comm may contain spaces and parentheses; fields below start at field 3.
            stat = (path / "stat").read_text()
            fields = stat[stat.rfind(")") + 2:].split()
            result[int(path.name)] = Process(int(fields[1]), int(fields[19]),
                                            sum(int(fields[i]) for i in (11, 12, 13, 14)))
        except (OSError, ValueError, IndexError):
            continue  # racing process exit or a process we cannot read
    return result


def tree_pids(table: dict[int, Process], roots: list[int]) -> set[int]:
    owned = set(roots) & table.keys()
    while True:
        new = {pid for pid, record in table.items() if record.parent in owned} - owned
        if not new:
            return owned
        owned.update(new)


def cpu_tree_seconds(roots: list[int] | None = None, proc: Path = Path("/proc")) -> float:
    table = proc_table(proc)
    roots = roots or [os.getpid()]
    if any(pid not in table for pid in roots):
        raise RuntimeError("CPU accounting root disappeared or is unreadable")
    owned = tree_pids(table, roots)
    # Include waited-for children's CPU, which migrates to the parent after reaping.
    return sum(table[pid].ticks for pid in owned) / os.sysconf("SC_CLK_TCK")


def gpu_tree_memory(roots: list[int] | None = None) -> int | None:
    owned = tree_pids(proc_table(), roots or [os.getpid()])
    try:
        query = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                                "--format=csv,noheader,nounits"], capture_output=True,
                               text=True, timeout=10, check=True)
        total = 0
        for line in query.stdout.splitlines():
            pid, memory = (part.strip() for part in line.split(",", 1))
            if int(pid) in owned:
                total += int(memory) * 1024 * 1024
        return total
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def gpu_energy_mj() -> int | None:
    """Every NVIDIA GPU's energy counter (NVML, mJ since the driver loaded). Device-wide: it
    counts whatever else runs on the GPU too, so measure on a GPU nothing else uses."""
    try:
        import pynvml

        pynvml.nvmlInit()
        return sum(int(pynvml.nvmlDeviceGetTotalEnergyConsumption(
            pynvml.nvmlDeviceGetHandleByIndex(index))) for index in range(pynvml.nvmlDeviceGetCount()))
    except Exception:  # noqa: BLE001 - no NVML, no NVIDIA GPU, or a GPU without the counter
        return None
