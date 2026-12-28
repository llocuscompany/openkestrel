"""Appliance DX subcommands for OpenKestrel v0.3.0.

Subcommands:
  serve, up, down, doctor, recommend, key, api, metrics, packs

Permanent invariant: Zero Weight Mutation — OpenKestrel never mutates,
re-quantizes, prunes, or alters checkpoint weights.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from openkestrel import __version__
from openkestrel.hardware import (
    discover_hardware,
    plan_mixed_gpu_placement,
    recommend_checkpoints,
    select_backend,
)
from openkestrel.licensing import read_stored_token, validate_token_syntax
from openkestrel.plugins import discover_plugins
from openkestrel.security import (
    parse_duration_seconds,
    KeyStore,
    configure_exposure,
    detect_cloud_environment,
    detect_vpn_interfaces,
    kestrel_home,
)
from openkestrel.serve import (
    ModelSpec,
    MultiModelSupervisor,
    daemon_pid_path,
    generate_launchd_plist,
    generate_systemd_unit,
    load_daemon_state,
    stop_daemon,
)


def _load_exposure_config(home: Path) -> dict[str, Any]:
    p = home / "exposure.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _parse_model_specs(args: argparse.Namespace) -> list[ModelSpec]:
    raw_models: list[str] = []
    if getattr(args, "model", None):
        raw_models.append(args.model)
    if getattr(args, "models", None):
        for item in args.models.split(","):
            item = item.strip()
            if item:
                raw_models.append(item)
    if not raw_models:
        raise SystemExit("error: provide a model checkpoint (e.g. `kestrel serve Qwen/Qwen2.5-0.5B-Instruct` or `--models a,b`)")
    specs: list[ModelSpec] = []
    for idx, ckpt in enumerate(raw_models):
        specs.append(
            ModelSpec(
                checkpoint=ckpt,
                alias=getattr(args, "alias", None) if idx == 0 else None,
                engine=getattr(args, "engine", "auto"),
                revision=getattr(args, "revision", "main"),
                tensor_parallel_size=getattr(args, "tp", None),
                max_model_len=getattr(args, "max_model_len", None),
                gpu_memory_utilization=getattr(args, "gpu_memory_utilization", None),
                enforce_eager=bool(getattr(args, "enforce_eager", False)),
            )
        )
    return specs


def _resolve_bind_and_tls(args: argparse.Namespace, home: Path) -> tuple[str, int, str | None, str | None]:
    exp = _load_exposure_config(home)
    host = args.host if getattr(args, "host", None) is not None else exp.get("bind_host", "127.0.0.1")
    port = int(args.port if getattr(args, "port", None) is not None else exp.get("port", 8000))
    tls_cert = getattr(args, "tls_cert", None) or exp.get("cert_path")
    tls_key = getattr(args, "tls_key", None) or exp.get("key_path")
    return str(host), port, tls_cert, tls_key


def _cmd_doctor(args: argparse.Namespace) -> int:
    home = kestrel_home()
    hw = discover_hardware()
    ks = KeyStore(path=(home / "keys.json"))
    exp = _load_exposure_config(home)
    state = load_daemon_state(home)
    cloud = detect_cloud_environment(port=int(exp.get("port", 8000)), use_tls=bool(exp.get("tls")))
    report = {
        "openkestrel_version": __version__,
        "weight_mutation_policy": "zero_weight_mutation (unmodified checkpoints only)",
        "kestrel_home": str(home),
        "hardware": hw.to_dict(),
        "cloud": cloud,
        "vpn_interfaces": detect_vpn_interfaces(),
        "auth": {
            "active_keys": len([k for k in ks.list_keys() if not k.get("revoked")]),
            "enforced": ks.has_active_keys(),
        },
        "exposure": exp or {"mode": "localhost", "bind_host": "127.0.0.1", "port": 8000},
        "daemon": state or {"running": False},
    }
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"OpenKestrel v{__version__} Doctor (Zero Weight Mutation invariant: ACTIVE)")
    print(f"OS / Arch      : {hw.os_name} / {hw.arch}" + (" (WSL2)" if hw.is_wsl2 else "") + (" (Apple Silicon)" if hw.is_apple_silicon else ""))
    print(f"Host RAM       : {hw.host_ram_gib:.1f} GiB")
    if hw.gpus:
        for g in hw.gpus:
            print(f"GPU [{g.index}]        : {g.name} | CC {g.cc_str} ({g.arch_family}) | {g.vram_mib} MiB | driver {g.driver_version}")
        if hw.mixed_generation:
            print("Multi-GPU Note : Mixed GPU generations detected; Kestrel isolates workers per generation.")
    else:
        print("GPUs           : None detected (CPU / Apple Silicon llama-server fallback ready)")
    dp = hw.driver_policy
    print(f"Driver Policy  : {dp.tier} — {dp.message}")
    backends = ", ".join(f"{k}={'OK' if v else 'missing'}" for k, v in hw.installed_backends.items())
    print(f"Backends       : {backends}")
    print(f"Cloud / Net    : {cloud['provider']} | Exposure: {report['exposure'].get('mode', 'localhost')} ({report['exposure'].get('bind_host', '127.0.0.1')}:{report['exposure'].get('port', 8000)})")
    print(f"API Keys       : {report['auth']['active_keys']} active (auth {'ENFORCED' if report['auth']['enforced'] else 'open on localhost'})")
    print(f"Daemon         : {'RUNNING (' + str(state.get('base_url')) + ')' if state else 'stopped'}")
    return 0


def _cmd_recommend(args: argparse.Namespace) -> int:
    hw = discover_hardware()
    recs = recommend_checkpoints(hw)
    payload = {
        "hardware_summary": {
            "os": hw.os_name,
            "arch": hw.arch,
            "gpu_count": len(hw.gpus),
            "gpus": [g.to_dict() for g in hw.gpus],
            "host_ram_gib": hw.host_ram_gib,
        },
        "weight_mutation": "none (unmodified upstream checkpoints only)",
        "recommendations": recs,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print("Recommended Unmodified Checkpoints for This Machine (Zero Weight Mutation):")
    for r in recs:
        print(f"  - {r['checkpoint_id']} [{r['format']}] via {r['recommended_engine']} (~{r['min_vram_gib']} GiB) — {r['use_case']}")
    return 0


def _cmd_key(args: argparse.Namespace) -> int:
    ks = KeyStore(path=(kestrel_home() / "keys.json"))
    if args.create:
        scopes = [s.strip() for s in (args.scope or "").split(",") if s.strip() and s.strip() != "inference"]
        raw_secret, rec = ks.create_key(
            name=args.label or "default",
            scope=scopes,
            rate_limit_rpm=args.rpm,
            expires_in_s=parse_duration_seconds(args.expires),
        )
        created = dict(rec)
        created["key_id"] = rec["id"]
        created["api_key"] = raw_secret
        if args.json:
            print(json.dumps(created, indent=2))
        else:
            print(f"Created API key {created['key_id']} (name={created['name']}, scope={created['scope'] or ['*']})")
            print(f"  Secret (shown ONCE, stored salted PBKDF2-SHA256 hash only): {raw_secret}")
            print(f"  OpenAI usage    : Authorization: Bearer {raw_secret}")
            print(f"  Anthropic usage : x-api-key: {raw_secret}")
        return 0

    if args.revoke:
        ok = ks.revoke_key(args.revoke)
        out = {"revoked": ok, "key_id": args.revoke}
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            print(f"Key {args.revoke}: {'revoked' if ok else 'not found'}")
        return 0 if ok else 1

    if args.renew:
        try:
            raw_secret, rec = ks.renew_key(
                args.renew,
                expires_in_s=parse_duration_seconds(args.expires) or 2592000.0,
            )
        except KeyError:
            if args.json:
                print(json.dumps({"renewed": False, "key_id": args.renew}, indent=2))
            else:
                print(f"Key {args.renew} not found")
            return 1
        renewed = dict(rec)
        renewed["key_id"] = rec["id"]
        renewed["api_key"] = raw_secret
        if args.json:
            print(json.dumps(renewed, indent=2))
        else:
            print(f"Renewed key {renewed['key_id']} — new secret (shown ONCE): {raw_secret}")
        return 0

    keys = ks.list_keys()
    if args.json:
        print(json.dumps({"keys": keys}, indent=2))
        return 0
    if not keys:
        print("No API keys configured. Create one with: kestrel key --create --label prod")
        return 0
    for k in keys:
        status = "REVOKED" if k.get("revoked") else "ACTIVE"
        print(f"  {k['id']}  [{status}]  name={k['name']}  scope={k.get('scope') or ['*']}  rpm={k.get('rate_limit_rpm') or 'unlimited'}")
    return 0


def _cmd_api_expose(args: argparse.Namespace) -> int:
    cfg = configure_exposure(
        mode=args.mode,
        port=args.port,
        cert=args.tls_cert,
        key=args.tls_key,
        self_signed=args.self_signed,
    )
    if args.json:
        print(json.dumps(cfg, indent=2))
        return 0
    print(f"Configured OpenKestrel API exposure: mode={cfg['mode']} bind={cfg['bind_host']}:{cfg['port']}")
    print(f"  Endpoint        : {cfg['reachable_url']}")
    print(f"  Cloud detected  : {cfg['cloud']['provider']} ({cfg['cloud']['reachable_url']})")
    if cfg["tls"]:
        print(f"  TLS             : ENABLED (cert={cfg['cert_path']})")
    print(f"  Anthropic SDK   : export ANTHROPIC_BASE_URL={cfg['reachable_url']}")
    print(f"  OpenAI SDK      : export OPENAI_BASE_URL={cfg['reachable_url']}/v1")
    return 0


def _cmd_api_status(args: argparse.Namespace) -> int:
    home = kestrel_home()
    exp = _load_exposure_config(home) or {"mode": "localhost", "bind_host": "127.0.0.1", "port": 8000}
    state = load_daemon_state(home)
    out = {"exposure": exp, "daemon": state}
    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    print(f"Exposure: {exp.get('mode', 'localhost')} ({exp.get('bind_host', '127.0.0.1')}:{exp.get('port', 8000)})")
    print(f"Daemon  : {'RUNNING ' + str(state.get('base_url')) if state else 'stopped'}")
    return 0


def _cmd_metrics(args: argparse.Namespace) -> int:
    home = kestrel_home()
    state = load_daemon_state(home)
    base_url = args.url or (state.get("base_url") if isinstance(state, dict) else None)
    if base_url:
        endpoint = "/metrics" if args.prometheus else "/v1/metrics"
        try:
            req = urllib.request.Request(f"{base_url.rstrip('/')}{endpoint}", method="GET")
            if args.api_key:
                req.add_header("Authorization", f"Bearer {args.api_key}")
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                raw = resp.read().decode("utf-8")
                if args.prometheus or args.json:
                    print(raw.rstrip())
                    return 0
                data = json.loads(raw)
                _print_metrics_summary(data)
                return 0
        except Exception:
            pass

    metrics_file = home / "metrics.json"
    if metrics_file.exists():
        data = json.loads(metrics_file.read_text(encoding="utf-8"))
        if args.json:
            print(json.dumps(data, indent=2))
        else:
            _print_metrics_summary(data)
        return 0

    empty = {"total_requests": 0, "cached_tokens": 0, "prefix_cache_hit_rate": 0.0, "worker_restarts": 0}
    if args.json:
        print(json.dumps(empty, indent=2))
    else:
        print("No metrics recorded yet. Start serving with `kestrel serve <model>` or `kestrel up <model>`.")
    return 0


def _print_metrics_summary(data: dict[str, Any]) -> None:
    print("OpenKestrel Live Metrics:")
    print(f"  Requests           : {data.get('total_requests', 0)} (errors: {data.get('total_errors', 0)})")
    print(f"  Prompt / Output    : {data.get('prompt_tokens', 0)} / {data.get('completion_tokens', 0)} tokens")
    print(f"  Prefix Cache Hits  : {data.get('cached_tokens', 0)} cached tokens ({data.get('prefix_cache_hit_rate', 0.0)*100:.1f}%)")
    print(f"  TTFT p50 / p95     : {data.get('ttft_p50_ms', 0.0):.1f} ms / {data.get('ttft_p95_ms', 0.0):.1f} ms")
    print(f"  Worker Restarts    : {data.get('worker_restarts', 0)}")


def _cmd_packs(args: argparse.Namespace) -> int:
    hw = discover_hardware()
    plugins = discover_plugins()
    tok_res = read_stored_token()
    tok_str = tok_res[0] if isinstance(tok_res, tuple) else tok_res
    lic_valid = bool(tok_str and validate_token_syntax(tok_str))
    packs = [
        {
            "pack_id": "openkestrel-universal-serve",
            "tier": "open-source",
            "installed": True,
            "weight_mutation": "none (unmodified)",
            "supported_architectures": ["Ampere sm_80/86", "Ada sm_89", "Hopper sm_90", "Blackwell sm_100/103/120/121", "Apple Silicon", "CPU GGUF"],
        },
        {
            "pack_id": "kestrel-frontier-sm100",
            "tier": "licensed-plugin",
            "installed": any("frontier" in p.name.lower() for p in plugins),
            "license_active": lic_valid,
            "weight_mutation": "none (unmodified)",
            "supported_architectures": ["Blackwell sm_100/103"],
        },
    ]
    payload = {"hardware_gpus": [g.to_dict() for g in hw.gpus], "packs": packs}
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print("OpenKestrel Acceleration Packs (Zero Weight Mutation):")
    for p in packs:
        state = "INSTALLED" if p["installed"] else "available"
        print(f"  - {p['pack_id']} ({p['tier']}, {state}) — {', '.join(p['supported_architectures'])}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    home = kestrel_home()
    specs = _parse_model_specs(args)
    hw = discover_hardware()
    host, port, tls_cert, tls_key = _resolve_bind_and_tls(args, home)

    if args.dry_run:
        placements = plan_mixed_gpu_placement(
            hw,
            [{"model": s.display_name, "estimated_vram_gib": s.estimated_vram_gib, "tp": s.tensor_parallel_size or 1} for s in specs],
        )
        plan = []
        for s, pl in zip(specs, placements):
            sel = select_backend(s.checkpoint, hw, preferred_engine=s.engine, revision=s.revision)
            plan.append({
                "model": s.display_name,
                "checkpoint_id": s.checkpoint,
                "checkpoint_revision": s.revision,
                "weight_mutation": "none (unmodified)",
                "gpu_ids": list(pl.gpu_indices),
                "selection": sel.to_dict(),
            })
        out = {"host": host, "port": port, "tls": bool(tls_cert and tls_key), "plan": plan}
        print(json.dumps(out, indent=2))
        return 0

    sup = MultiModelSupervisor(
        specs,
        host=host,
        port=port,
        home=home,
        hw=hw,
        auto_bootstrap=not args.no_bootstrap,
        require_auth=args.require_auth,
        tls_cert=tls_cert,
        tls_key=tls_key,
    )
    status = sup.start()
    if args.json:
        print(json.dumps(status, indent=2), flush=True)
    else:
        print(f"OpenKestrel v{__version__} serving on {status['base_url']} (Zero Weight Mutation: unmodified checkpoints)", flush=True)
        print(f"  OpenAI API    : {status['base_url']}/v1/chat/completions", flush=True)
        print(f"  Anthropic API : {status['base_url']}/v1/messages  (export ANTHROPIC_BASE_URL={status['base_url']})", flush=True)
        print(f"  Metrics       : {status['base_url']}/metrics", flush=True)
        for w in status["workers"]:
            print(
                f"  Worker {w['worker_id']}: engine={w['engine']} ({w['engine_version']}) "
                f"checkpoint={w['checkpoint_id']}@{w['checkpoint_revision']} "
                f"weight_mutation={w['weight_mutation']} gpus={w['gpu_ids']} pid={w['pid']}",
                flush=True,
            )

    stop_flag = False

    def _on_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    try:
        while not stop_flag:
            time.sleep(0.5)
    finally:
        sup.stop()
    return 0


def _cmd_up(args: argparse.Namespace) -> int:
    home = kestrel_home()
    specs = _parse_model_specs(args)
    host, port, tls_cert, tls_key = _resolve_bind_and_tls(args, home)
    model_names = [s.checkpoint for s in specs]

    if args.install_service:
        if platform.system() == "Darwin":
            plist = generate_launchd_plist(models=model_names, host=host, port=port, home=home)
            target = Path.home() / "Library" / "LaunchAgents" / "cc.llocus.openkestrel.plist"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(plist, encoding="utf-8")
            msg = {"service_type": "launchd", "path": str(target), "models": model_names}
        else:
            unit = generate_systemd_unit(models=model_names, host=host, port=port)
            target = Path.home() / ".config" / "systemd" / "user" / "openkestrel.service"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(unit, encoding="utf-8")
            msg = {"service_type": "systemd", "path": str(target), "models": model_names}
        if args.json:
            print(json.dumps(msg, indent=2))
        else:
            print(f"Wrote {msg['service_type']} service unit to {msg['path']}")
        return 0

    if args.dry_run:
        out = {"daemon_models": model_names, "host": host, "port": port, "weight_mutation": "none (unmodified)"}
        print(json.dumps(out, indent=2))
        return 0

    log_dir = home / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "daemon.log"

    cmd = [
        sys.executable,
        "-m",
        "openkestrel.cli",
        "serve",
        "--models",
        ",".join(model_names),
        "--host",
        host,
        "--port",
        str(port),
        "--engine",
        args.engine,
    ]
    if args.max_model_len is not None:
        cmd.extend(["--max-model-len", str(args.max_model_len)])
    if args.gpu_memory_utilization is not None:
        cmd.extend(["--gpu-memory-utilization", str(args.gpu_memory_utilization)])
    if args.enforce_eager:
        cmd.append("--enforce-eager")
    if args.no_bootstrap:
        cmd.append("--no-bootstrap")
    if tls_cert and tls_key:
        cmd.extend(["--tls-cert", tls_cert, "--tls-key", tls_key])

    with open(log_path, "ab") as log_fh:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)

    pid_file = daemon_pid_path(home)
    pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")

    scheme = "https" if (tls_cert and tls_key) else "http"
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    health_url = f"{scheme}://{probe_host}:{port}/health"

    deadline = time.time() + float(args.wait_timeout)
    ready = False
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.5)

    out = {
        "started": ready,
        "pid": proc.pid,
        "base_url": f"{scheme}://{probe_host}:{port}",
        "models": model_names,
        "log_path": str(log_path),
        "weight_mutation": "none (unmodified)",
    }
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        if ready:
            print(f"OpenKestrel daemon UP (pid={proc.pid}) -> {out['base_url']} (logs: {log_path})")
        else:
            print(f"OpenKestrel daemon failed to become healthy within {args.wait_timeout}s. Check {log_path}")
    return 0 if ready else 1


def _cmd_down(args: argparse.Namespace) -> int:
    res = stop_daemon()
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        if res.get("stopped"):
            print(f"Stopped OpenKestrel daemon (pid={res.get('pid')})")
        else:
            print(res.get("reason", "No running daemon"))
    return 0


def register_appliance_subcommands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register v0.3.0 appliance DX subcommands on the main CLI parser."""
    p_serve = sub.add_parser("serve", help="Serve one or more unmodified models behind OpenAI + Anthropic gateway")
    p_serve.add_argument("model", nargs="?", default=None, help="Unmodified HuggingFace repo ID or local GGUF/checkpoint path")
    p_serve.add_argument("--models", default=None, help="Comma-separated list of models to serve simultaneously")
    p_serve.add_argument("--host", default=None, help="Gateway bind host (default from exposure.json or 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=None, help="Gateway listen port (default: 8000)")
    p_serve.add_argument("--engine", default="auto", choices=["auto", "vllm", "sglang", "llamacpp", "llama-server", "vllm-metal"])
    p_serve.add_argument("--revision", default="main", help="Checkpoint Git/HF revision")
    p_serve.add_argument("--alias", default=None, help="Optional model alias")
    p_serve.add_argument("--tp", type=int, default=None, help="Tensor parallel size")
    p_serve.add_argument("--max-model-len", type=int, default=None, help="Maximum context length")
    p_serve.add_argument("--gpu-memory-utilization", type=float, default=None, help="GPU memory utilization fraction")
    p_serve.add_argument("--enforce-eager", action="store_true", help="Disable CUDA graph capture for faster cold boot")
    p_serve.add_argument("--no-bootstrap", action="store_true", help="Do not auto-install missing inference engines")
    p_serve.add_argument("--require-auth", action="store_true", help="Require API key even when no keys are created")
    p_serve.add_argument("--tls-cert", default=None, help="Path to TLS certificate")
    p_serve.add_argument("--tls-key", default=None, help="Path to TLS private key")
    p_serve.add_argument("--dry-run", action="store_true", help="Print resolved hardware placement and backend plan without launching")
    p_serve.add_argument("--json", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    p_up = sub.add_parser("up", help="Start OpenKestrel as a background multi-model daemon (or install systemd/launchd service)")
    p_up.add_argument("model", nargs="?", default=None, help="Primary model checkpoint")
    p_up.add_argument("--models", default=None, help="Comma-separated list of models")
    p_up.add_argument("--host", default=None)
    p_up.add_argument("--port", type=int, default=None)
    p_up.add_argument("--engine", default="auto", choices=["auto", "vllm", "sglang", "llamacpp", "llama-server", "vllm-metal"])
    p_up.add_argument("--revision", default="main")
    p_up.add_argument("--max-model-len", type=int, default=None)
    p_up.add_argument("--gpu-memory-utilization", type=float, default=None)
    p_up.add_argument("--enforce-eager", action="store_true")
    p_up.add_argument("--no-bootstrap", action="store_true")
    p_up.add_argument("--install-service", action="store_true", help="Generate user-level systemd / launchd service unit")
    p_up.add_argument("--wait-timeout", type=float, default=180.0, help="Seconds to wait for /health readiness")
    p_up.add_argument("--dry-run", action="store_true")
    p_up.add_argument("--json", action="store_true")
    p_up.set_defaults(func=_cmd_up)

    p_down = sub.add_parser("down", help="Stop the running OpenKestrel background daemon and workers")
    p_down.add_argument("--json", action="store_true")
    p_down.set_defaults(func=_cmd_down)

    p_doc = sub.add_parser("doctor", help="Inspect GPUs, NVIDIA driver tier, installed backends, cloud, auth, and daemon health")
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=_cmd_doctor)

    p_rec = sub.add_parser("recommend", help="Recommend unmodified upstream checkpoints sized to this machine")
    p_rec.add_argument("--json", action="store_true")
    p_rec.set_defaults(func=_cmd_recommend)

    p_key = sub.add_parser("key", help="Create, list, renew, or revoke salted PBKDF2-SHA256 API keys")
    p_key.add_argument("--create", action="store_true", help="Create a new API key (plaintext printed once)")
    p_key.add_argument("--list", action="store_true", help="List API keys (default)")
    p_key.add_argument("--revoke", default=None, metavar="KEY_ID", help="Revoke key by ID")
    p_key.add_argument("--renew", default=None, metavar="KEY_ID", help="Rotate/renew key secret by ID")
    p_key.add_argument("--label", default="default")
    p_key.add_argument("--scope", default="inference", help="Comma-separated model scope filter (empty = all models)")
    p_key.add_argument("--rpm", type=int, default=None, help="Per-key requests-per-minute limit")
    p_key.add_argument("--expires", default=None, help="Expiry duration (e.g. 30d, 12h, 90m)")
    p_key.add_argument("--json", action="store_true")
    p_key.set_defaults(func=_cmd_key)

    p_api = sub.add_parser("api", help="Configure network exposure, TLS, and cloud endpoints")
    api_sub = p_api.add_subparsers(dest="api_command", required=True)
    p_exp = api_sub.add_parser("expose", help="Configure localhost, VPN (Tailscale/WireGuard), or public exposure + TLS")
    p_exp.add_argument("--mode", choices=["localhost", "vpn", "public"], default="localhost")
    p_exp.add_argument("--port", type=int, default=8000)
    p_exp.add_argument("--tls-cert", default=None)
    p_exp.add_argument("--tls-key", default=None)
    p_exp.add_argument("--self-signed", action="store_true", help="Generate runtime self-signed TLS cert under ~/.kestrel/tls/")
    p_exp.add_argument("--json", action="store_true")
    p_exp.set_defaults(func=_cmd_api_expose)

    p_ast = api_sub.add_parser("status", help="Show current API exposure and daemon status")
    p_ast.add_argument("--json", action="store_true")
    p_ast.set_defaults(func=_cmd_api_status)

    p_met = sub.add_parser("metrics", help="Show live token throughput, prefix-cache hit rate, TTFT, and worker restarts")
    p_met.add_argument("--url", default=None, help="Gateway URL (auto-detected from running daemon)")
    p_met.add_argument("--api-key", default=None, help="Optional API key if auth is enforced")
    p_met.add_argument("--prometheus", action="store_true", help="Output raw Prometheus exposition text")
    p_met.add_argument("--json", action="store_true")
    p_met.set_defaults(func=_cmd_metrics)

    p_packs = sub.add_parser("packs", help="List available OpenKestrel and Kestrel Frontier acceleration packs")
    p_packs.add_argument("--json", action="store_true")
    p_packs.set_defaults(func=_cmd_packs)
