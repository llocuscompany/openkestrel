"""Multi-model serving supervisor, crash-recovery watchdog, and daemon lifecycle.

Permanent invariant: Zero Weight Mutation — every launched backend serves the
exact unmodified upstream checkpoint and logs explicit provenance:
  {engine, engine_version, checkpoint_id, checkpoint_revision, weight_mutation: "none (unmodified)"}
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from openkestrel.bootstrap import bootstrap_backend, ensure_llama_server
from openkestrel.gateway import MetricsCollector, MultiGpuGateway, PrefixAwareRouter, WorkerEndpoint
from openkestrel.hardware import (
    BackendSelection,
    HardwareProfile,
    discover_hardware,
    is_gguf_checkpoint,
    plan_mixed_gpu_placement,
    select_backend,
)
from openkestrel.security import KeyStore, kestrel_home


FORBIDDEN_SERVE_FLAGS = frozenset({
    "--quantization",
    "-q",
    "--load-format",
    "--qlora-adapter-name-or-path",
})


@dataclass
class ModelSpec:
    """User-requested model specification for `kestrel serve` / `kestrel up`."""

    checkpoint: str
    alias: str | None = None
    engine: str = "auto"
    revision: str = "main"
    tensor_parallel_size: int | None = None
    max_model_len: int | None = None
    gpu_memory_utilization: float | None = None
    enforce_eager: bool = False
    extra_args: list[str] = field(default_factory=list)
    estimated_vram_gib: float = 4.0

    @property
    def display_name(self) -> str:
        return self.alias or self.checkpoint


def find_free_port(start: int = 18080, *, host: str = "127.0.0.1") -> int:
    for port in range(start, start + 500):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _detect_engine_version(engine: str, python_bin: str | None = None, binary: str | None = None) -> str:
    try:
        if engine in ("vllm", "sglang", "vllm-metal") and python_bin and Path(python_bin).exists():
            pkg = "vllm" if engine in ("vllm", "vllm-metal") else "sglang"
            res = subprocess.run(
                [python_bin, "-c", f"import importlib.metadata as m; print(m.version('{pkg}'))"],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
        if engine in ("llama-server", "llamacpp") and binary and Path(binary).exists():
            res = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=8)
            out = (res.stdout + "\n" + res.stderr).strip()
            if out:
                return out.splitlines()[0][:80]
    except Exception:
        pass
    return "unknown"


def _resolve_python_for_engine(engine: str, home: Path) -> str:
    venv_py = home / "venv" / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def _assert_no_weight_mutation_args(args: Sequence[str]) -> None:
    for arg in args:
        flag = arg.split("=", 1)[0].strip()
        if flag in FORBIDDEN_SERVE_FLAGS:
            raise ValueError(
                f"Zero Weight Mutation invariant violated: forbidden flag '{flag}' in worker args. "
                "OpenKestrel never mutates or re-quantizes checkpoint weights at load time."
            )



def _infer_vllm_tool_call_parser(checkpoint: str) -> str:
    low = checkpoint.lower()
    if "llama-3" in low or "llama3" in low:
        return "llama3_json"
    if "mistral" in low or "mixtral" in low:
        return "mistral"
    if "deepseek-v3" in low or "deepseek-v4" in low or "deepseek-r1" in low:
        return "deepseek_v3"
    return "hermes"


def build_worker_command(
    spec: ModelSpec,
    selection: BackendSelection,
    *,
    port: int,
    gpu_ids: Sequence[int],
    home: Path,
    auto_bootstrap: bool = True,
) -> tuple[list[str], dict[str, str], str]:
    """Build exact unmodified-checkpoint launch command, env, and engine_version."""
    _assert_no_weight_mutation_args(spec.extra_args)

    env = dict(os.environ)
    kestrel_bin_dir = str(home / "bin")
    env["PATH"] = f"{kestrel_bin_dir}:{env.get('PATH', '')}"
    if not env.get("CC") and not (shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")):
        cc_shim = home / "bin" / "cc"
        if cc_shim.exists():
            env["CC"] = str(cc_shim)
    if gpu_ids:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_ids)
    engine = selection.engine
    tp = spec.tensor_parallel_size or max(1, len(gpu_ids))

    if engine in ("vllm", "vllm-metal"):
        py = _resolve_python_for_engine(engine, home)
        cmd = [
            py,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            spec.checkpoint,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--enable-prefix-caching",
            "--tensor-parallel-size",
            str(tp),
        ]
        if spec.revision and spec.revision != "main":
            cmd.extend(["--revision", spec.revision])
        if spec.max_model_len is not None:
            cmd.extend(["--max-model-len", str(spec.max_model_len)])
        if spec.gpu_memory_utilization is not None:
            cmd.extend(["--gpu-memory-utilization", str(spec.gpu_memory_utilization)])
        if spec.enforce_eager:
            cmd.append("--enforce-eager")
        if not any(a.startswith("--tool-call-parser") for a in spec.extra_args):
            cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", _infer_vllm_tool_call_parser(spec.checkpoint)])
        cmd.extend(spec.extra_args)
        ver = _detect_engine_version(engine, python_bin=py)
        return cmd, env, ver

    if engine == "sglang":
        py = _resolve_python_for_engine(engine, home)
        cmd = [
            py,
            "-m",
            "sglang.launch_server",
            "--model-path",
            spec.checkpoint,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--tp",
            str(tp),
        ]
        if spec.max_model_len is not None:
            cmd.extend(["--context-length", str(spec.max_model_len)])
        if spec.gpu_memory_utilization is not None:
            cmd.extend(["--mem-fraction-static", str(spec.gpu_memory_utilization)])
        cmd.extend(spec.extra_args)
        ver = _detect_engine_version(engine, python_bin=py)
        return cmd, env, ver

    if engine in ("llama-server", "llamacpp"):
        binary = shutil.which("llama-server")
        if not binary:
            local_bin = home / "bin" / "llama-server"
            if local_bin.exists():
                binary = str(local_bin)
            elif auto_bootstrap:
                binary = str(ensure_llama_server(home=home))
            else:
                raise RuntimeError("llama-server not found. Run `kestrel doctor` or enable auto-bootstrap.")
        cmd = [
            binary,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--alias",
            spec.display_name,
            "--jinja",
        ]
        ckpt_path = Path(spec.checkpoint)
        if ckpt_path.exists():
            cmd.extend(["-m", str(ckpt_path)])
        else:
            cmd.extend(["-hf", spec.checkpoint])
        if spec.max_model_len is not None:
            cmd.extend(["-c", str(spec.max_model_len)])
        if gpu_ids:
            cmd.extend(["-ngl", "99"])
        cmd.extend(spec.extra_args)
        lib_dir = str(Path(binary).parent)
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}" if env.get("LD_LIBRARY_PATH") else lib_dir
        ver = _detect_engine_version(engine, binary=binary)
        return cmd, env, ver

    raise RuntimeError(f"Unsupported backend engine: {engine}")


def _http_get_ok(url: str, timeout: float = 2.0) -> tuple[bool, int]:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return (200 <= resp.status < 300), resp.status
    except urllib.error.HTTPError as e:
        return False, e.code
    except Exception:
        return False, 0


class WorkerProcess:
    """Managed single-worker process with readiness probe & crash restart."""

    def __init__(
        self,
        *,
        worker_id: str,
        spec: ModelSpec,
        selection: BackendSelection,
        port: int,
        gpu_ids: list[int],
        home: Path,
        command: list[str],
        env: dict[str, str],
        engine_version: str,
    ) -> None:
        self.worker_id = worker_id
        self.spec = spec
        self.selection = selection
        self.port = port
        self.gpu_ids = list(gpu_ids)
        self.home = home
        self.command = list(command)
        self.env = dict(env)
        self.engine_version = engine_version
        self.base_url = f"http://127.0.0.1:{port}"
        self.log_path = home / "logs" / f"{worker_id}.log"
        self.proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any = None
        self.restart_count = 0
        self.endpoint = WorkerEndpoint(
            worker_id=worker_id,
            model=spec.display_name,
            base_url=self.base_url,
            engine=selection.engine,
            engine_version=engine_version,
            checkpoint_id=spec.checkpoint,
            checkpoint_revision=spec.revision,
            weight_mutation="none (unmodified)",
            gpu_ids=list(gpu_ids),
            aliases=[a for a in (spec.alias, spec.checkpoint) if a],
            supports_anthropic_messages=(selection.engine in ("vllm", "sglang", "llama-server", "llamacpp")),
            healthy=False,
        )

    def provenance(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "pid": self.proc.pid if self.proc else None,
            "port": self.port,
            "engine": self.selection.engine,
            "engine_version": self.engine_version,
            "checkpoint_id": self.spec.checkpoint,
            "checkpoint_revision": self.spec.revision,
            "weight_mutation": "none (unmodified)",
            "gpu_ids": list(self.gpu_ids),
            "log_path": str(self.log_path),
            "restart_count": self.restart_count,
        }

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = open(self.log_path, "ab")
        self.proc = subprocess.Popen(
            self.command,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            env=self.env,
            start_new_session=True,
        )

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def wait_ready(self, timeout_s: float = 300.0) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if not self.is_alive():
                return False
            ok_health, _ = _http_get_ok(f"{self.base_url}/health", timeout=2.0)
            if ok_health:
                self.endpoint.healthy = True
                return True
            ok_models, _ = _http_get_ok(f"{self.base_url}/v1/models", timeout=2.0)
            if ok_models:
                self.endpoint.healthy = True
                return True
            time.sleep(0.5)
        return False

    def stop(self, timeout_s: float = 8.0) -> None:
        self.endpoint.healthy = False
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    self.proc.terminate()
                except Exception:
                    pass
            try:
                self.proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
                try:
                    self.proc.wait(timeout=3.0)
                except Exception:
                    pass
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None


class MultiModelSupervisor:
    """Supervises one or more inference workers behind a single MultiGpuGateway."""

    def __init__(
        self,
        specs: Sequence[ModelSpec],
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        home: Path | None = None,
        hw: HardwareProfile | None = None,
        auto_bootstrap: bool = True,
        require_auth: bool = False,
        tls_cert: str | Path | None = None,
        tls_key: str | Path | None = None,
        watchdog_interval_s: float = 1.0,
        ready_timeout_s: float = 300.0,
        command_builder: Callable[..., tuple[list[str], dict[str, str], str]] | None = None,
        overload_delta: int = 2,
        max_active_ratio: float | None = None,
        kv_pressure_delta_tokens: int = 6144,
        ttft_skew_ratio: float = 2.0,
        min_prefix_depth: int = 1,
        min_sticky_match_ratio: float = 0.5,
    ) -> None:
        if not specs:
            raise ValueError("At least one model must be provided")
        self.specs = list(specs)
        self.host = host
        self.port = int(port)
        self.home = kestrel_home(home)
        self.hw = hw or discover_hardware()
        self.auto_bootstrap = auto_bootstrap
        self.require_auth = require_auth
        self.tls_cert = tls_cert
        self.tls_key = tls_key
        self.watchdog_interval_s = max(0.2, float(watchdog_interval_s))
        self.ready_timeout_s = float(ready_timeout_s)
        self._command_builder = command_builder or build_worker_command

        self.router = PrefixAwareRouter(
            overload_delta=overload_delta,
            max_active_ratio=max_active_ratio,
            kv_pressure_delta_tokens=kv_pressure_delta_tokens,
            ttft_skew_ratio=ttft_skew_ratio,
            min_prefix_depth=min_prefix_depth,
            min_sticky_match_ratio=min_sticky_match_ratio,
        )
        self.metrics = MetricsCollector(home=self.home)
        self.key_store = KeyStore(path=(self.home / "keys.json"))
        self.gateway = MultiGpuGateway(
            self.router,
            host=self.host,
            port=self.port,
            key_store=self.key_store,
            require_auth=self.require_auth,
            metrics=self.metrics,
            tls_cert=self.tls_cert,
            tls_key=self.tls_key,
            home=self.home,
        )
        self.workers: list[WorkerProcess] = []
        self._stop_event = threading.Event()
        self._watchdog_thread: threading.Thread | None = None

    def _plan_and_prepare(self) -> list[WorkerProcess]:
        placement_inputs = [
            {
                "model": s.display_name,
                "estimated_vram_gib": s.estimated_vram_gib,
                "tp": s.tensor_parallel_size or 1,
            }
            for s in self.specs
        ]
        placements = plan_mixed_gpu_placement(self.hw, placement_inputs)
        workers: list[WorkerProcess] = []
        next_port = 18080

        for idx, (spec, placement) in enumerate(zip(self.specs, placements)):
            selection = select_backend(
                spec.checkpoint,
                self.hw,
                preferred_engine=spec.engine,
                revision=spec.revision,
            )
            if selection.binary is None and self.auto_bootstrap and self._command_builder is build_worker_command:
                bootstrap_backend(selection.engine, self.hw, home=self.home)

            w_port = find_free_port(next_port)
            next_port = w_port + 1
            cmd, env, engine_ver = self._command_builder(
                spec,
                selection,
                port=w_port,
                gpu_ids=list(placement.gpu_indices),
                home=self.home,
                auto_bootstrap=self.auto_bootstrap,
            )
            worker_id = f"worker-{idx}-{selection.engine}"
            wp = WorkerProcess(
                worker_id=worker_id,
                spec=spec,
                selection=selection,
                port=w_port,
                gpu_ids=list(placement.gpu_indices),
                home=self.home,
                command=cmd,
                env=env,
                engine_version=engine_ver,
            )
            workers.append(wp)
        return workers

    def _write_state(self) -> None:
        state_path = self.home / "state.json"
        self.home.mkdir(parents=True, exist_ok=True)
        payload = {
            "pid": os.getpid(),
            "host": self.host,
            "port": self.gateway.port,
            "base_url": self.gateway.base_url,
            "started_at": self.gateway.started_at,
            "weight_mutation": "none (unmodified)",
            "workers": [w.provenance() for w in self.workers],
        }
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, state_path)

    def _watchdog_loop(self) -> None:
        while not self._stop_event.wait(self.watchdog_interval_s):
            for w in self.workers:
                if self._stop_event.is_set():
                    return
                if not w.is_alive():
                    self.router.update_worker(w.worker_id, healthy=False)
                    w.stop(timeout_s=2.0)
                    w.restart_count += 1
                    w.start()
                    ready = w.wait_ready(timeout_s=min(self.ready_timeout_s, 180.0))
                    self.router.update_worker(
                        w.worker_id,
                        healthy=ready,
                        restart_count=w.restart_count,
                    )
                    self.metrics.record_worker_restart(w.worker_id)
                    self._write_state()

    def start(self) -> dict[str, Any]:
        self.workers = self._plan_and_prepare()
        for w in self.workers:
            self.router.register_worker(w.endpoint)
            w.start()

        for w in self.workers:
            ready = w.wait_ready(timeout_s=self.ready_timeout_s)
            if not ready:
                tail = ""
                if w.log_path.exists():
                    tail = w.log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
                self.stop()
                raise RuntimeError(
                    f"Worker {w.worker_id} ({w.selection.engine}) failed to become ready on port {w.port}.\n"
                    f"Log tail ({w.log_path}):\n{tail}"
                )
            self.router.update_worker(w.worker_id, healthy=True)

        self.gateway.start()
        self._write_state()
        self.metrics.flush(self.router.list_workers())

        self._stop_event.clear()
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop,
            name="kestrel-watchdog",
            daemon=True,
        )
        self._watchdog_thread.start()
        return self.status()

    def status(self) -> dict[str, Any]:
        return {
            "base_url": self.gateway.base_url,
            "host": self.host,
            "port": self.gateway.port,
            "weight_mutation": "none (unmodified)",
            "workers": [w.provenance() for w in self.workers],
        }

    def stop(self) -> None:
        self._stop_event.set()
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=3.0)
            self._watchdog_thread = None
        self.gateway.stop()
        for w in self.workers:
            w.stop()
        state_path = self.home / "state.json"
        try:
            if state_path.exists():
                state_path.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Daemon lifecycle (`kestrel up` / `kestrel down`) & Service Unit Generators
# ---------------------------------------------------------------------------

def daemon_pid_path(home: Path | None = None) -> Path:
    return kestrel_home(home) / "daemon.pid"


def load_daemon_state(home: Path | None = None) -> dict[str, Any] | None:
    p = kestrel_home(home) / "state.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def stop_daemon(home: Path | None = None, *, timeout_s: float = 10.0) -> dict[str, Any]:
    h = kestrel_home(home)
    pid_file = daemon_pid_path(h)
    state = load_daemon_state(h)
    pid: int | None = None
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except Exception:
            pid = None
    if pid is None and isinstance(state, dict) and state.get("pid"):
        pid = int(state["pid"])

    if pid is None:
        return {"stopped": False, "reason": "No running kestrel daemon found"}

    # Stop any recorded worker PIDs as well as supervisor PID
    worker_pids = [
        int(w["pid"])
        for w in (state or {}).get("workers", [])
        if isinstance(w, dict) and w.get("pid")
    ]
    killed: list[int] = []
    for target in [pid] + worker_pids:
        try:
            os.kill(target, signal.SIGTERM)
            killed.append(target)
        except ProcessLookupError:
            pass
        except PermissionError:
            pass

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
            time.sleep(0.2)
        except ProcessLookupError:
            break
    else:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

    for p in (pid_file, h / "state.json"):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass

    return {"stopped": True, "pid": pid, "signaled_pids": killed}


def generate_systemd_unit(
    *,
    models: Sequence[str],
    host: str = "127.0.0.1",
    port: int = 8000,
    kestrel_bin: str | None = None,
) -> str:
    exe = kestrel_bin or shutil.which("kestrel") or f"{kestrel_home()}/bin/kestrel"
    models_arg = ",".join(models)
    return (
        "[Unit]\n"
        "Description=OpenKestrel Multi-Model Inference Appliance\n"
        "After=network-online.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"ExecStart={exe} serve --models {models_arg} --host {host} --port {port}\n"
        "Restart=on-failure\n"
        "RestartSec=3\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def generate_launchd_plist(
    *,
    models: Sequence[str],
    host: str = "127.0.0.1",
    port: int = 8000,
    kestrel_bin: str | None = None,
    home: Path | None = None,
) -> str:
    h = kestrel_home(home)
    exe = kestrel_bin or shutil.which("kestrel") or str(h / "bin" / "kestrel")
    models_arg = ",".join(models)
    log_out = str(h / "logs" / "daemon.out.log")
    log_err = str(h / "logs" / "daemon.err.log")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0">\n'
        "<dict>\n"
        "  <key>Label</key><string>cc.llocus.openkestrel</string>\n"
        "  <key>ProgramArguments</key>\n"
        "  <array>\n"
        f"    <string>{exe}</string>\n"
        "    <string>serve</string>\n"
        "    <string>--models</string>\n"
        f"    <string>{models_arg}</string>\n"
        "    <string>--host</string>\n"
        f"    <string>{host}</string>\n"
        "    <string>--port</string>\n"
        f"    <string>{port}</string>\n"
        "  </array>\n"
        "  <key>RunAtLoad</key><true/>\n"
        "  <key>KeepAlive</key><true/>\n"
        f"  <key>StandardOutPath</key><string>{log_out}</string>\n"
        f"  <key>StandardErrorPath</key><string>{log_err}</string>\n"
        "</dict>\n"
        "</plist>\n"
    )
