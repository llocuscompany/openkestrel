"""Energy the CPU package drew, from Linux's RAPL counters (Intel, and AMD's under the
same name). On a laptop SoC the package counter covers the cores, the integrated GPU and
the NPU, so it compares plans on any of them.

The counters are readable by root only by default, since the Platypus power side channel.
Granting one group read access (a udev rule; docs/onnx-sdk.md) lets Kestrel measure; where
they cannot be read, energy is not measured (None).

NVIDIA GPUs count their own energy (NVML, Volta and newer: the whole board, its memory
included), readable by anyone; ``gpu_counters`` reads it through the driver's library, so it
needs no Python package."""

import ctypes
import os
import subprocess
from functools import cache
from pathlib import Path

POWERCAP = Path("/sys/class/powercap")
SUPPLIES = Path("/sys/class/power_supply")
PROFILE = Path("/sys/firmware/acpi/platform_profile")


def package_counters() -> tuple[tuple[int, int], ...] | None:
    """Each package's energy counter and the value it wraps at, in microjoules."""
    try:
        return tuple((int((zone / "energy_uj").read_text()),
                      int((zone / "max_energy_range_uj").read_text()))
                     for zone in sorted(POWERCAP.glob("intel-rapl:*"))
                     if zone.name.count(":") == 1) or None  # packages, not their cores
    except (OSError, ValueError):
        return None


@cache
def _nvml() -> ctypes.CDLL | None:
    try:
        nvml = ctypes.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
    except OSError:
        return None
    return nvml if nvml.nvmlInit_v2() == 0 else None


def gpu_counters() -> tuple[int, ...] | None:
    """The energy each NVIDIA GPU has drawn since its driver loaded, in millijoules; None
    without a driver, or on a GPU older than Volta."""
    # ponytail: every GPU counts, idle ones too; match the session's by PCI bus ID once a
    # multi-GPU host matters.
    nvml = _nvml()
    count = ctypes.c_uint()
    if nvml is None or nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)):
        return None
    readings = []
    for index in range(count.value):
        handle, energy = ctypes.c_void_p(), ctypes.c_ulonglong()
        if (nvml.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle))
                or nvml.nvmlDeviceGetTotalEnergyConsumption(handle, ctypes.byref(energy))):
            return None
        readings.append(energy.value)
    return tuple(readings) or None


def joules_between(start: tuple[tuple[int, int], ...], end: tuple[tuple[int, int], ...],
                   ) -> float:
    """Energy drawn between two readings of ``package_counters``, across wrap-arounds of
    at most one turn each (a 262 J counter turns in minutes at 30 W)."""
    return sum((after - before) % (span + 1)
               for (before, span), (after, _) in zip(start, end, strict=True)) / 1e6


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _said(command: list[str]) -> str:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout if done.returncode == 0 else ""


def power_issues() -> list[str]:
    """What holds this machine below its full speed now, in words: running on battery, a power-saving profile, an
    NVIDIA GPU capped under its default power or slowing itself down, a Jetson in a mode other than MAXN. Speeds
    measured then are lower, and the fastest setting can differ (25 Nov 2026: a laptop on battery saver made its
    GPU 1.05x the defaults, plugged in 3.2-3.5x). Empty when nothing does, or the machine does not say."""
    said = []
    if any(_read(b / "type") == "Battery" and _read(b / "status") == "Discharging" for b in SUPPLIES.glob("*")):
        said.append("on battery")
    if _read(PROFILE) in ("low-power", "quiet", "cool"):
        said.append(f"in a power-saving mode ({_read(PROFILE)})")
    query = "index,power.limit,power.default_limit,clocks_throttle_reasons.hw_slowdown," \
            "clocks_throttle_reasons.sw_thermal_slowdown"
    for row in _said(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"]).splitlines():
        fields = [x.strip() for x in row.split(",")]
        if len(fields) != 5:
            continue
        index, limit, default, slowdown, thermal = fields
        try:
            if float(limit) < 0.95 * float(default):
                said.append(f"GPU {index} capped at {float(limit):.0f} W of its {float(default):.0f} W")
        except ValueError:  # [N/A]: a board that does not report its power
            pass
        if "Active" in (slowdown, thermal):
            said.append(f"GPU {index} slowing itself down for heat or power")
    mode = next((line.split(":", 1)[1].strip() for line in _said(["nvpmodel", "-q"]).splitlines()
                 if "Power Mode" in line), "")
    if mode and "MAXN" not in mode:
        said.append(f"a Jetson in power mode {mode}, not MAXN")
    return said
