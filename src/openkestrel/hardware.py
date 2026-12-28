"""Hardware discovery, mixed-generation GPU placement, unmodified checkpoint recommender,
and deterministic 3-tier fallback ladder (Zero Weight Mutation compliant).

Zero third-party runtime dependencies — uses nvidia-smi, sysctl, and /proc directly.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class GpuDevice:
    index: int
    name: str
    compute_cap: tuple[int, int]
    arch_family: str
    vram_mib: int
    driver_version: str
    utilization_pct: int = 0
    vram_used_mib: int = 0

    @property
    def cc_str(self) -> str:
        return f"{self.compute_cap[0]}.{self.compute_cap[1]}"

    @property
    def generation_key(self) -> tuple[tuple[int, int], str]:
        return (self.compute_cap, self.arch_family)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["compute_cap"] = self.cc_str
        return d


@dataclass(frozen=True)
class DriverPolicy:
    driver_version: str
    major: int
    tier: str  # "cuda13" | "cuda12_pin" | "unsupported" | "none"
    wheel_strategy: str
    vllm_spec: str
    torch_backend: str
    message: str


@dataclass(frozen=True)
class HardwareProfile:
    os_name: str
    arch: str
    is_wsl2: bool
    is_apple_silicon: bool
    unified_memory_gib: float
    host_ram_gib: float
    gpus: tuple[GpuDevice, ...]
    driver_policy: DriverPolicy
    mixed_generation: bool
    gpu_groups: dict[str, list[int]]
    installed_backends: dict[str, str | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "os_name": self.os_name,
            "arch": self.arch,
            "is_wsl2": self.is_wsl2,
            "is_apple_silicon": self.is_apple_silicon,
            "unified_memory_gib": round(self.unified_memory_gib, 2),
            "host_ram_gib": round(self.host_ram_gib, 2),
            "gpus": [g.to_dict() for g in self.gpus],
            "driver_policy": asdict(self.driver_policy),
            "mixed_generation": self.mixed_generation,
            "gpu_groups": dict(self.gpu_groups),
            "installed_backends": dict(self.installed_backends),
        }


def classify_cuda_arch(cc: tuple[int, int], gpu_name: str = "") -> str:
    """Map CUDA compute capability + name to canonical GPU architecture family."""
    major, minor = cc
    upper = gpu_name.upper()
    if (major, minor) in ((8, 0), (8, 6), (8, 7)):
        return "Ampere"
    if (major, minor) == (8, 9):
        return "Ada Lovelace"
    if (major, minor) == (9, 0):
        return "Hopper"
    if (major, minor) in ((10, 0), (10, 1), (10, 3)):
        return "Datacenter Blackwell"
    if (major, minor) in ((12, 0), (12, 1)):
        if "GB10" in upper or "SPARK" in upper:
            return "Blackwell (DGX Spark GB10)"
        if "PRO 6000" in upper or "RTX PRO" in upper:
            return "Pro Blackwell (RTX PRO 6000)"
        if "5090" in upper or "5080" in upper or "5070" in upper:
            return "Consumer Blackwell (RTX 50-series)"
        return "Consumer/Pro Blackwell"
    if major == 7:
        return "Volta/Turing"
    return f"CUDA sm_{major}{minor}"


def evaluate_driver_policy(driver_version: str | None) -> DriverPolicy:
    """Select CUDA wheel strategy strictly from host NVIDIA driver version."""
    if not driver_version:
        return DriverPolicy(
            driver_version="",
            major=0,
            tier="none",
            wheel_strategy="cpu_or_metal",
            vllm_spec="",
            torch_backend="cpu",
            message="No NVIDIA driver detected; using Apple Silicon / llama.cpp CPU fallback.",
        )
    m = re.match(r"(\d+)", driver_version.strip())
    major = int(m.group(1)) if m else 0
    if major >= 580:
        return DriverPolicy(
            driver_version=driver_version,
            major=major,
            tier="cuda13",
            wheel_strategy="cuda13_auto",
            vllm_spec="vllm",
            torch_backend="auto",
            message=f"Driver {driver_version} (>= 580, CUDA 13.0+): using prebuilt CUDA 13 wheels (--torch-backend=auto).",
        )
    if 535 <= major <= 579:
        return DriverPolicy(
            driver_version=driver_version,
            major=major,
            tier="cuda12_pin",
            wheel_strategy="cuda12_9_pin",
            vllm_spec="vllm==0.32.0",
            torch_backend="cu129",
            message=(
                f"Driver {driver_version} (535-579, CUDA 12.2-12.9): pinning CUDA 12.9 wheels "
                "(vllm==0.32.0) to prevent CUDA 13 ABI crashes on datacenter drivers."
            ),
        )
    return DriverPolicy(
        driver_version=driver_version,
        major=major,
        tier="unsupported",
        wheel_strategy="upgrade_required",
        vllm_spec="",
        torch_backend="none",
        message=(
            f"NVIDIA driver {driver_version} is below minimum 535. "
            "Please upgrade your NVIDIA driver to >= 535 (CUDA 12.2+) or >= 580 (CUDA 13.0+) "
            "for GPU acceleration, or use the llama.cpp CPU fallback."
        ),
    )


def _detect_wsl2() -> bool:
    if platform.system().lower() != "linux":
        return False
    try:
        txt = Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
        return "microsoft" in txt or "wsl" in txt
    except OSError:
        return False


def _detect_host_ram_gib() -> float:
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            return int(out) / (1024.0 ** 3)
        except Exception:
            return 0.0
    if sys_name == "linux":
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 ** 2)
        except OSError:
            return 0.0
    return 0.0


def parse_nvidia_smi_csv(csv_text: str) -> list[GpuDevice]:
    gpus: list[GpuDevice] = []
    for raw in csv_text.strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            idx = int(parts[0])
            name = parts[1]
            cc_parts = parts[2].split(".")
            cc = (int(cc_parts[0]), int(cc_parts[1]) if len(cc_parts) > 1 else 0)
            vram_mib = int(float(parts[3].split()[0]))
            drv = parts[4]
            util = int(float(parts[5].split()[0])) if len(parts) > 5 and parts[5].split()[0].replace(".", "").isdigit() else 0
            used = int(float(parts[6].split()[0])) if len(parts) > 6 and parts[6].split()[0].replace(".", "").isdigit() else 0
        except (ValueError, IndexError):
            continue
        gpus.append(
            GpuDevice(
                index=idx,
                name=name,
                compute_cap=cc,
                arch_family=classify_cuda_arch(cc, name),
                vram_mib=vram_mib,
                driver_version=drv,
                utilization_pct=util,
                vram_used_mib=used,
            )
        )
    return gpus


def probe_nvidia_gpus() -> list[GpuDevice]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        out = subprocess.check_output(
            [
                smi,
                "--query-gpu=index,name,compute_cap,memory.total,driver_version,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return parse_nvidia_smi_csv(out)
    except Exception:
        return []


def _find_binary(name: str, extra_dirs: Sequence[Path] = ()) -> str | None:
    for d in extra_dirs:
        cand = d / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return shutil.which(name)


def probe_installed_backends(kestrel_home: Path | None = None) -> dict[str, str | None]:
    home = kestrel_home or (Path.home() / ".kestrel")
    bin_dirs = [home / "venv" / "bin", home / "bin", Path.home() / ".local" / "bin"]
    backends: dict[str, str | None] = {
        "kestrel-runtime": None,
        "vllm": _find_binary("vllm", bin_dirs),
        "sglang": _find_binary("sglang", bin_dirs),
        "vllm-metal": _find_binary("vllm-metal", bin_dirs),
        "llama-server": _find_binary("llama-server", bin_dirs),
        "uv": _find_binary("uv", bin_dirs),
    }
    # Check licensed read-only Kestrel optimized runtime plugin if present
    try:
        from openkestrel.plugins import discover_plugins
        plugins = discover_plugins()
        if plugins:
            backends["kestrel-runtime"] = getattr(plugins[0], "name", "kestrel-runtime")
    except Exception:
        pass
    return backends


def discover_hardware(
    *,
    gpus_override: Sequence[GpuDevice] | None = None,
    os_override: str | None = None,
    arch_override: str | None = None,
    wsl2_override: bool | None = None,
    ram_gib_override: float | None = None,
    backends_override: Mapping[str, str | None] | None = None,
) -> HardwareProfile:
    os_name = os_override or platform.system()
    arch = arch_override or platform.machine()
    is_wsl2 = _detect_wsl2() if wsl2_override is None else wsl2_override
    is_apple_silicon = os_name.lower() == "darwin" and arch.lower() in ("arm64", "aarch64")
    ram_gib = _detect_host_ram_gib() if ram_gib_override is None else float(ram_gib_override)
    unified_gib = ram_gib if is_apple_silicon else 0.0
    gpus = tuple(probe_nvidia_gpus() if gpus_override is None else gpus_override)
    drv_ver = gpus[0].driver_version if gpus else None
    policy = evaluate_driver_policy(drv_ver)
    groups: dict[str, list[int]] = {}
    for g in gpus:
        key = f"{g.arch_family} (sm_{g.compute_cap[0]}{g.compute_cap[1]})"
        groups.setdefault(key, []).append(g.index)
    installed = dict(probe_installed_backends() if backends_override is None else backends_override)
    return HardwareProfile(
        os_name=os_name,
        arch=arch,
        is_wsl2=is_wsl2,
        is_apple_silicon=is_apple_silicon,
        unified_memory_gib=unified_gib,
        host_ram_gib=ram_gib,
        gpus=gpus,
        driver_policy=policy,
        mixed_generation=len(groups) > 1,
        gpu_groups=groups,
        installed_backends=installed,
    )


@dataclass(frozen=True)
class ModelPlacement:
    model: str
    gpu_indices: tuple[int, ...]
    arch_family: str
    compute_cap: str
    tp_size: int
    total_vram_gib: float


def plan_mixed_gpu_placement(
    hw: HardwareProfile,
    models: Sequence[dict[str, Any]],
) -> list[ModelPlacement]:
    """Place one or more models onto GPUs while NEVER sharding a model across mixed GPU generations.

    Each entry in ``models`` is ``{"model": str, "tp": int (default 1), "min_vram_gib": float (default 0)}``.
    Models can run concurrently on different GPU generations, while each individual model's TP
    shards stay strictly inside a single homogeneous ``(compute_cap, arch_family)`` bucket.
    """
    if not hw.gpus:
        return [
            ModelPlacement(
                model=str(m["model"]),
                gpu_indices=(),
                arch_family="Apple Silicon" if hw.is_apple_silicon else "CPU",
                compute_cap="none",
                tp_size=1,
                total_vram_gib=round(hw.unified_memory_gib if hw.is_apple_silicon else hw.host_ram_gib, 2),
            )
            for m in models
        ]

    # Group free GPUs by strict generation key (compute_cap, arch_family)
    buckets: dict[tuple[tuple[int, int], str], list[GpuDevice]] = {}
    for g in hw.gpus:
        buckets.setdefault(g.generation_key, []).append(g)

    placements: list[ModelPlacement] = []
    for spec in models:
        name = str(spec["model"])
        tp = max(1, int(spec.get("tp", 1)))
        min_vram = float(spec.get("min_vram_gib", 0.0))
        chosen: list[GpuDevice] | None = None
        # Prefer the smallest generation bucket that fits tp & min_vram cleanly (best-fit)
        candidates = sorted(
            buckets.items(),
            key=lambda kv: (len(kv[1]) < tp, sum(g.vram_mib for g in kv[1][:tp])),
        )
        for key, avail in candidates:
            if len(avail) < tp:
                continue
            slice_gpus = avail[:tp]
            total_gib = sum(g.vram_mib for g in slice_gpus) / 1024.0
            if total_gib + 1e-6 >= min_vram:
                chosen = slice_gpus
                buckets[key] = avail[tp:]
                break
        if chosen is None:
            raise ValueError(
                f"Cannot place model {name!r} (tp={tp}, min_vram_gib={min_vram}) within a single "
                f"homogeneous GPU generation group (mixed-generation TP sharding is forbidden). "
                f"Available groups: {hw.gpu_groups}"
            )
        placements.append(
            ModelPlacement(
                model=name,
                gpu_indices=tuple(g.index for g in chosen),
                arch_family=chosen[0].arch_family,
                compute_cap=chosen[0].cc_str,
                tp_size=tp,
                total_vram_gib=round(sum(g.vram_mib for g in chosen) / 1024.0, 2),
            )
        )
    return placements


# Strictly official, unmodified upstream checkpoints (Zero Weight Mutation invariant).
OFFICIAL_CHECKPOINT_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "checkpoint_id": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "format": "bf16 (unmodified HF)",
        "gguf_checkpoint_id": "bartowski/SmolLM2-135M-Instruct-GGUF",
        "min_vram_gib": 0.6,
        "recommended_engine": "vllm",
        "fallback_engine": "llamacpp",
        "use_case": "Ultra-fast smoke testing, CI, CPU/edge",
    },
    {
        "checkpoint_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "format": "bf16 (unmodified HF)",
        "min_vram_gib": 1.5,
        "recommended_engine": "vllm",
        "fallback_engine": "llamacpp",
        "use_case": "Lightweight tool-calling & appliance verification",
    },
    {
        "checkpoint_id": "Qwen/Qwen2.5-3B-Instruct",
        "format": "bf16 (unmodified HF)",
        "min_vram_gib": 7.5,
        "recommended_engine": "vllm",
        "fallback_engine": "llamacpp",
        "use_case": "8-12 GiB GPUs & Apple Silicon laptops",
    },
    {
        "checkpoint_id": "Qwen/Qwen2.5-7B-Instruct",
        "format": "bf16 (unmodified HF)",
        "min_vram_gib": 16.0,
        "recommended_engine": "vllm",
        "fallback_engine": "llamacpp",
        "use_case": "24 GiB Ada/Ampere (L4, RTX 3090/4090) & 24+ GiB Mac",
    },
    {
        "checkpoint_id": "Qwen/Qwen2.5-14B-Instruct",
        "format": "bf16 (unmodified HF)",
        "min_vram_gib": 31.0,
        "recommended_engine": "vllm",
        "fallback_engine": "llamacpp",
        "use_case": "32-48 GiB Pro/Consumer Blackwell (RTX 5090, L40S)",
    },
    {
        "checkpoint_id": "Qwen/Qwen2.5-32B-Instruct",
        "format": "bf16 (unmodified HF)",
        "min_vram_gib": 68.0,
        "recommended_engine": "vllm",
        "fallback_engine": "llamacpp",
        "use_case": "80-96 GiB Hopper/Blackwell (H100, RTX PRO 6000, DGX Spark GB10)",
    },
    {
        "checkpoint_id": "nvidia/Llama-3.3-70B-Instruct-FP8",
        "format": "fp8 (official unmodified upstream checkpoint)",
        "min_vram_gib": 76.0,
        "recommended_engine": "vllm",
        "fallback_engine": "sglang",
        "use_case": "80-192 GiB Hopper/Blackwell (H100/H200/B200) — unmodified official FP8",
    },
    {
        "checkpoint_id": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "format": "mxfp4+fp8 (official unmodified upstream checkpoint)",
        "min_vram_gib": 320.0,
        "recommended_engine": "vllm",
        "fallback_engine": "sglang",
        "use_case": "2x+ Datacenter Blackwell (B200) with pinned-host Engram offload",
    },
)


def recommend_checkpoints(hw: HardwareProfile) -> list[dict[str, Any]]:
    """Recommend strictly unmodified official upstream checkpoints fitting available memory.

    NEVER proposes re-quantizing or modifying weights.
    """
    if hw.gpus:
        # Largest homogeneous GPU group total VRAM
        group_vram: dict[tuple[tuple[int, int], str], float] = {}
        for g in hw.gpus:
            group_vram[g.generation_key] = group_vram.get(g.generation_key, 0.0) + (g.vram_mib / 1024.0)
        avail_gib = max(group_vram.values())
    elif hw.is_apple_silicon:
        avail_gib = hw.unified_memory_gib * 0.75
    else:
        avail_gib = hw.host_ram_gib * 0.60

    recs: list[dict[str, Any]] = []
    for item in OFFICIAL_CHECKPOINT_CATALOG:
        if float(item["min_vram_gib"]) <= avail_gib:
            entry = dict(item)
            entry["available_memory_gib"] = round(avail_gib, 1)
            entry["weight_mutation"] = "none (unmodified official upstream checkpoint)"
            if not hw.gpus:
                entry["recommended_engine"] = "vllm-metal" if hw.is_apple_silicon and hw.installed_backends.get("vllm-metal") else "llamacpp"
            recs.append(entry)
    return recs


@dataclass(frozen=True)
class BackendSelection:
    tier: int  # 1=kestrel-runtime, 2=vllm/sglang/vllm-metal, 3=llamacpp
    engine: str
    binary: str | None
    checkpoint_id: str
    checkpoint_revision: str
    reason: str
    weight_mutation: str = "none (unmodified)"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_gguf_checkpoint(checkpoint: str) -> bool:
    low = checkpoint.lower()
    if low.endswith(".gguf") or "gguf" in Path(checkpoint).name.lower():
        return True
    p = Path(checkpoint)
    if p.is_dir() and any(p.glob("*.gguf")):
        return True
    return False


def select_backend(
    checkpoint: str,
    hw: HardwareProfile,
    *,
    preferred_engine: str = "auto",
    revision: str = "main",
) -> BackendSelection:
    """Deterministic 3-tier fallback ladder (Zero Weight Mutation invariant):
      1. Kestrel optimized runtime (read-only on weights)
      2. vLLM or SGLang (NVIDIA CUDA unmodified HF checkpoints; optional vllm-metal on Apple Silicon)
      3. llama.cpp (llama-server prebuilt binary for user-supplied unmodified GGUF, CPU, macOS, WSL2, or fallback)
    """
    pref = preferred_engine.lower().strip()
    gguf = is_gguf_checkpoint(checkpoint)

    # Explicit engine override
    if pref in ("llamacpp", "llama.cpp", "llama-server"):
        return BackendSelection(
            tier=3,
            engine="llamacpp",
            binary=hw.installed_backends.get("llama-server"),
            checkpoint_id=checkpoint,
            checkpoint_revision=revision,
            reason="Explicit llama.cpp backend selected (unmodified GGUF/local checkpoint).",
        )
    if pref in ("vllm", "sglang", "vllm-metal"):
        return BackendSelection(
            tier=2,
            engine=pref,
            binary=hw.installed_backends.get(pref),
            checkpoint_id=checkpoint,
            checkpoint_revision=revision,
            reason=f"Explicit {pref} backend selected (unmodified upstream checkpoint).",
        )

    # User-supplied GGUF always routes cleanly to Tier 3 llama-server
    if gguf:
        return BackendSelection(
            tier=3,
            engine="llamacpp",
            binary=hw.installed_backends.get("llama-server"),
            checkpoint_id=checkpoint,
            checkpoint_revision=revision,
            reason="Detected user-supplied unmodified GGUF checkpoint -> Tier 3 llama-server.",
        )

    # Tier 1: Kestrel optimized runtime (read-only on weights) when installed + compatible GPU
    if hw.installed_backends.get("kestrel-runtime") and hw.gpus and hw.driver_policy.tier in ("cuda13", "cuda12_pin"):
        return BackendSelection(
            tier=1,
            engine="kestrel-runtime",
            binary=hw.installed_backends.get("kestrel-runtime"),
            checkpoint_id=checkpoint,
            checkpoint_revision=revision,
            reason="Tier 1 Kestrel optimized runtime detected (read-only on unmodified weights).",
        )

    # Tier 2: NVIDIA CUDA vLLM / SGLang or Apple Silicon vllm-metal
    if hw.gpus and hw.driver_policy.tier in ("cuda13", "cuda12_pin"):
        if hw.installed_backends.get("vllm"):
            return BackendSelection(
                tier=2,
                engine="vllm",
                binary=hw.installed_backends["vllm"],
                checkpoint_id=checkpoint,
                checkpoint_revision=revision,
                reason=f"Tier 2 vLLM selected for {hw.gpus[0].arch_family} ({hw.driver_policy.tier}).",
            )
        if hw.installed_backends.get("sglang"):
            return BackendSelection(
                tier=2,
                engine="sglang",
                binary=hw.installed_backends["sglang"],
                checkpoint_id=checkpoint,
                checkpoint_revision=revision,
                reason=f"Tier 2 SGLang selected for {hw.gpus[0].arch_family} ({hw.driver_policy.tier}).",
            )
        return BackendSelection(
            tier=2,
            engine="vllm",
            binary=None,
            checkpoint_id=checkpoint,
            checkpoint_revision=revision,
            reason=f"Tier 2 vLLM selected for {hw.gpus[0].arch_family} (will auto-bootstrap on first serve).",
        )

    if hw.is_apple_silicon and hw.installed_backends.get("vllm-metal"):
        return BackendSelection(
            tier=2,
            engine="vllm-metal",
            binary=hw.installed_backends["vllm-metal"],
            checkpoint_id=checkpoint,
            checkpoint_revision=revision,
            reason="Tier 2 vllm-metal selected on Apple Silicon unified memory.",
        )

    # Tier 3: Universal fallback to llama-server
    return BackendSelection(
        tier=3,
        engine="llamacpp",
        binary=hw.installed_backends.get("llama-server"),
        checkpoint_id=checkpoint,
        checkpoint_revision=revision,
        reason="Tier 3 llama.cpp (llama-server) universal fallback for CPU / macOS / WSL2 / unsupported driver.",
    )
