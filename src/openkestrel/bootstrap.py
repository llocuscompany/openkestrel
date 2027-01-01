"""Zero-dependency runtime auto-bootstrap for OpenKestrel (Gap 2).

Bootstraps standalone uv + managed Python venv under ~/.kestrel/ and installs driver-matched
vLLM/SGLang wheels or prebuilt llama-server binaries without requiring host Python, conda,
or a CUDA toolkit.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import stat
import subprocess
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from openkestrel.hardware import HardwareProfile, discover_hardware
from openkestrel.security import kestrel_home


def ensure_uv(home: Path | None = None) -> Path:
    base = kestrel_home(home)
    bin_dir = base / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for cand in (bin_dir / "uv", Path.home() / ".local/bin/uv"):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("uv")
    if found:
        return Path(found)
    env = dict(os.environ)
    env["UV_INSTALL_DIR"] = str(bin_dir)
    env["INSTALLER_NO_MODIFY_PATH"] = "1"
    subprocess.run(
        ["bash", "-lc", "curl -LsSf https://astral.sh/uv/install.sh | sh"],
        check=True,
        env=env,
        timeout=180,
    )
    uv_bin = bin_dir / "uv"
    if not uv_bin.is_file():
        raise RuntimeError("Failed to bootstrap standalone uv into ~/.kestrel/bin/uv")
    return uv_bin


def ensure_managed_venv(home: Path | None = None, python_version: str = "3.12") -> Path:
    base = kestrel_home(home)
    venv_dir = base / "venv"
    py_bin = venv_dir / "bin" / "python"
    if py_bin.is_file():
        return venv_dir
    uv_bin = ensure_uv(base)
    subprocess.run(
        [str(uv_bin), "venv", "--managed-python", "--python", python_version, str(venv_dir)],
        check=True,
        timeout=300,
    )
    return venv_dir


def bootstrap_backend(
    engine: str,
    hw: HardwareProfile | None = None,
    *,
    home: Path | None = None,
) -> dict[str, Any]:
    """Auto-install matched runtime engine into ~/.kestrel/venv or ~/.kestrel/bin."""
    base = kestrel_home(home)
    profile = hw or discover_hardware()
    eng = engine.lower().strip()

    if eng == "llamacpp":
        bin_path = ensure_llama_server(base)
        return {"engine": "llamacpp", "binary": str(bin_path), "strategy": "prebuilt_release"}

    if eng in ("vllm", "sglang"):
        if profile.driver_policy.tier == "unsupported":
            raise RuntimeError(profile.driver_policy.message)
        uv_bin = ensure_uv(base)
        venv_dir = ensure_managed_venv(base)
        py_bin = venv_dir / "bin" / "python"
        pkg_spec = profile.driver_policy.vllm_spec if eng == "vllm" else "sglang[all]"
        cmd = [str(uv_bin), "pip", "install", "--python", str(py_bin)]
        if profile.driver_policy.tier == "cuda13":
            cmd += ["--torch-backend=auto", pkg_spec]
        elif profile.driver_policy.tier == "cuda12_pin":
            cmd += ["--torch-backend=cu129", pkg_spec]
        else:
            cmd += [pkg_spec]
        subprocess.run(cmd, check=True, timeout=900)
        binary = venv_dir / "bin" / eng
        return {
            "engine": eng,
            "binary": str(binary),
            "strategy": profile.driver_policy.wheel_strategy,
            "package": pkg_spec,
        }

    raise ValueError(f"Unsupported bootstrap engine: {engine!r}")


def ensure_llama_server(home: Path | None = None) -> Path:
    """Locate or download prebuilt llama.cpp llama-server binary into ~/.kestrel/bin/."""
    base = kestrel_home(home)
    bin_dir = base / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    target = bin_dir / ("llama-server.exe" if platform.system().lower() == "windows" else "llama-server")
    if target.is_file() and os.access(target, os.X_OK):
        return target
    found = shutil.which("llama-server")
    if found:
        return Path(found)

    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    req = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
        headers={"Accept": "application/vnd.github+json", "User-Agent": "openkestrel/0.3.1"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        rels = json.loads(resp.read().decode("utf-8"))

    want_tokens: list[str]
    if sys_name == "linux" and arch in ("x86_64", "amd64"):
        want_tokens = ["bin-ubuntu-x64"]
    elif sys_name == "linux" and arch in ("arm64", "aarch64"):
        want_tokens = ["bin-ubuntu-arm64"]
    elif sys_name == "darwin" and arch in ("arm64", "aarch64"):
        want_tokens = ["bin-macos-arm64"]
    elif sys_name == "windows":
        want_tokens = ["bin-win-cpu-x64"]
    else:
        want_tokens = ["bin-ubuntu-x64"]

    chosen = None
    for rel in rels:
        for a in rel.get("assets", []):
            aname = str(a.get("name", "")).lower()
            if (
                aname.startswith("llama-")
                and any(tok in aname for tok in want_tokens)
                and (aname.endswith(".tar.gz") or aname.endswith(".zip"))
                and not any(bad in aname for bad in ("vulkan", "rocm", "sycl", "cuda", "cudart", "opencl"))
            ):
                chosen = a
                break
        if chosen is not None:
            break
    if chosen is None:
        raise RuntimeError(f"Could not find prebuilt llama-server asset for {sys_name}/{arch}")

    url = chosen["browser_download_url"]
    with tempfile.TemporaryDirectory() as td:
        arc = Path(td) / chosen["name"]
        urllib.request.urlretrieve(url, arc)
        ext_dir = Path(td) / "extract"
        ext_dir.mkdir()
        if arc.name.endswith(".tar.gz"):
            with tarfile.open(arc, "r:gz") as tf:
                tf.extractall(ext_dir)
        else:
            with zipfile.ZipFile(arc, "r") as zf:
                zf.extractall(ext_dir)
        # Copy llama-server plus sibling shared libs (.so/.dylib) into ~/.kestrel/bin/
        found_srv = None
        for p in ext_dir.rglob("llama-server*"):
            if p.is_file() and p.name in ("llama-server", "llama-server.exe"):
                found_srv = p
                break
        if found_srv is None:
            raise RuntimeError(f"llama-server binary missing in archive {chosen['name']}")
        src_dir = found_srv.parent
        for item in src_dir.iterdir():
            if item.is_file() and (item.name in ("llama-server", "llama-server.exe") or ".so" in item.name or item.suffix in (".dylib", ".dll")):
                dst = bin_dir / item.name
                shutil.copy2(item, dst)
        target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return target
