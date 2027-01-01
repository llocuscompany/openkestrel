"""`kestrel asap` and `kestrel llm` (serve, capture, certificate) — strictly public settings.

`kestrel asap` detects the GPU, installed engines (vLLM, SGLang, TensorRT-LLM, or local Ollama),
and any running server on :8000. It builds a synthetic standard mix (or records/imports real
OpenAI-format traffic), searches ONLY public serving settings (Ollama switches on laptops/desktops;
BF16, FP8, FP8 KV, FlashInfer vs Triton swap-control, stock n-gram on GPU servers), certifies the
winner pair-by-pair against a stock swap control, and shows one summary screen.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import shlex
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.request
from openkestrel.llm.model_info import inspect_model_dir
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

from openkestrel import energy
from openkestrel.llm import certificate, local
from openkestrel.llm.adapters.ollama import http, stop_server
from openkestrel.llm.files import write_json
from openkestrel.llm.optimize import LONG_CONTEXT_THRESHOLD, build_optimization_plan

LONG_CHARS = 32768
TYPES = ("chat", "long")
SYLLABLES = "ka ve ro ti mu sel dan or bri lo fen ga zu ham pel ris".split()
BOXED = " Answer with the number in \\boxed{}."
TERSE = " Reply with only the number, in \\boxed{}."
ENGINES = {"vllm": "vllm", "sglang": "sglang", "trtllm": "tensorrt_llm"}
SAMPLING = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")
SWAPS = ("same-weights-cross-engine", "same-weights-other-attention")

NON_SERVED_HINTS = (
    (
        (".gguf",),
        "an LLM weights file. Add it to Ollama (a Modelfile with `FROM ./FILE`, then `ollama create NAME`), then run `kestrel asap NAME`.",
    ),
    (
        (".pt", ".pth", ".pt2"),
        "a PyTorch checkpoint. Convert to a Hugging Face model folder or GGUF (for Ollama) before running `kestrel asap`.",
    ),
    (
        (".onnx",),
        "an ONNX model. OpenKestrel `asap` currently tunes LLM servers (Ollama, vLLM, SGLang, TensorRT-LLM).",
    ),
)


def kind(record: dict[str, Any]) -> str:
    text = record.get("prompt") or "".join(
        str(m.get("content", "")) for m in record.get("messages", [])
    )
    return "long" if len(text) >= LONG_CHARS else "chat"


def imported(lines: Sequence[str] | Any) -> list[dict[str, Any]]:
    """Parse OpenAI-format JSONL request logs."""
    records: list[dict[str, Any]] = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        body = (row.get("body") or row.get("request") or row) if isinstance(row, dict) else None
        if not isinstance(body, dict):
            continue
        kept: dict[str, Any] = (
            {"tools": body["tools"]}
            if isinstance(body.get("tools"), list) and body["tools"]
            else {}
        )
        sampling = {k: body[k] for k in SAMPLING if isinstance(body.get(k), (int, float))}
        if sampling:
            kept["sampling"] = sampling
        think = (body.get("chat_template_kwargs") or {}).get(
            "enable_thinking", body.get("enable_thinking")
        )
        if isinstance(think, bool):
            kept["think"] = think
        limit = body.get("max_completion_tokens") or body.get("max_tokens")
        if isinstance(limit, int) and limit > 0:
            kept["new_tokens"] = min(limit, 512)
        if isinstance(body.get("messages"), list):
            records.append({"messages": body["messages"], **kept})
        elif isinstance(body.get("prompt"), str):
            records.append({"prompt": body["prompt"], **kept})
    return records


def capture(upstream: str, port: int, out: Path, minutes: float) -> int:
    """Record OpenAI-compatible traffic via a local loopback relay for `minutes`."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    lock, count = threading.Lock(), [0]
    out.parent.mkdir(parents=True, exist_ok=True)

    class Relay(BaseHTTPRequestHandler):
        def _relay(self, body: bytes | None = None) -> None:
            req = urllib.request.Request(
                upstream + self.path, body, {"Content-Type": "application/json"}
            )
            try:
                r = urllib.request.urlopen(req, timeout=3600)
                status = r.status
                ctype = r.headers.get("Content-Type", "application/json")
                data = r.read()
            except urllib.error.HTTPError as e:
                status = e.code
                ctype = e.headers.get("Content-Type", "application/json")
                data = e.read()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            self._relay()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            if self.path.startswith(("/v1/chat/completions", "/v1/completions")):
                with lock, out.open("a", encoding="utf-8") as fh:
                    fh.write(body.decode("utf-8", "replace").strip() + "\n")
                    count[0] += 1
            self._relay(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", port), Relay)
    timer = threading.Timer(minutes * 60.0, server.shutdown)
    timer.daemon = True
    timer.start()
    try:
        server.serve_forever()
    finally:
        timer.cancel()
        server.server_close()
    return count[0]


def standard(
    types: Sequence[str],
    prompts: int,
    tasks: int,
    long_tokens: int,
    seed: int = 0,
    ask: str = BOXED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Synthetic standard mix: computed arithmetic chat + needle-in-locker long documents."""
    r = random.Random(seed)

    def sums() -> tuple[str, int]:
        a, b, c, d = r.randint(20, 99), r.randint(2, 19), r.randint(3, 9), r.randint(3, 12)
        return (
            f"A warehouse holds {a} crates. It ships out {b}, then receives {c} pallets of {d} crates "
            "each. How many crates does it hold now?",
            a - b + c * d,
        )

    def records() -> tuple[str, dict[str, int]]:
        names: dict[str, int] = {}
        while len(names) < max(4, long_tokens // 12):
            name = (
                "".join(r.choice(SYLLABLES) for _ in range(2)).title()
                + " "
                + "".join(r.choice(SYLLABLES) for _ in range(3)).title()
            )
            names[name] = r.randint(1000, 9999)
        return "\n".join(f"{name}'s locker code is {code}." for name, code in names.items()), names

    def asked(text: str, think: bool) -> dict[str, Any]:
        return {"messages": [{"role": "user", "content": text}], "think": think}

    timing: list[dict[str, Any]] = []
    task: list[dict[str, Any]] = []
    typed: list[str] = []
    n_types = max(1, len(types))
    for t in types:
        for _ in range(prompts // n_types):
            if t == "chat":
                timing.append(asked("Explain, step by step, how to work this out: " + sums()[0], True))
            else:
                doc, _ = records()
                timing.append(asked(doc + "\n\nList everyone whose locker code starts with 7.", False))
        for _ in range(tasks):
            if t == "chat":
                question, answer = sums()
            else:
                doc, names = records()
                name = r.choice(list(names))
                question, answer = doc + f"\n\nWhat is {name}'s locker code?", names[name]
            task.append({**asked(question + ask, False), "answer": str(answer)})
            typed.append(t)
    return timing, task, typed


def certificates(
    report: dict[str, Any],
    typed: Sequence[str],
    min_tasks: int = certificate.MIN_TASKS,
) -> dict[str, dict[str, Any] | None]:
    by = {r["name"]: r for r in report["results"]}
    reference, winner = report["results"][0], by[report["winner"]]
    pairs = [
        n["plans"]
        for n in report.get("noise", [])
        if n["kind"] in SWAPS and reference["name"] in n["plans"]
    ]
    twin = next(
        (other for plans in pairs for other in plans if other not in (reference["name"], report["winner"])),
        report["winner"] if any(report["winner"] in plans for plans in pairs) else None,
    )
    swap = by.get(twin, {}) if twin else {}
    out: dict[str, dict[str, Any] | None] = {}
    for t in dict.fromkeys(typed):
        def _scores(result: dict[str, Any]) -> dict[int, int]:
            done = result.get("correct", "")
            return {i: int(done[i]) for i, k in enumerate(typed) if k == t and i < len(done)}

        out[t] = (
            certificate.certify(_scores(reference), _scores(swap), _scores(winner), min_tasks=min_tasks)
            if swap
            else None
        )
    return out


def _free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def _detect_gpu() -> dict[str, Any]:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            rows = [line.strip() for line in res.stdout.splitlines() if line.strip()]
            first = [x.strip() for x in rows[0].split(",")]
            cap = float(first[1])
            return {
                "gpu": first[0],
                "capability": cap,
                "memory_gib": float(first[2]) / 1024.0,
                "free_gib": float(first[3]) / 1024.0,
                "fp8": cap >= 8.9,
                "gpu_count": len(rows),
            }
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    return {"gpu": None, "capability": 0.0, "memory_gib": 0.0, "free_gib": 0.0, "fp8": False, "gpu_count": 0}


def detect(port: int = 8000) -> dict[str, Any]:
    """Detect GPU, installed server engines, running :8000 server, and local Ollama."""
    found: dict[str, Any] = {
        **_detect_gpu(),
        "engines": [e for e, module in ENGINES.items() if importlib.util.find_spec(module)],
        "server": None,
        "ollama": local.found(),
    }
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
            served = json.load(r)["data"][0]
        found["server"] = {"port": port, "model": served.get("root") or served["id"]}
    except (OSError, ValueError, KeyError, IndexError):
        pass
    return found


def _ask(question: str, default: str) -> str:
    if not sys.stdin.isatty():
        return default
    return input(question).strip().lower() or default


PHASES = {
    "answers": "recording the model's answers",
    "check": "checking accuracy",
    "confirm": "checking accuracy",
}
_run: dict[str, Any] = {
    "details": False,
    "tried": 0,
    "best": 0.0,
    "first": None,
    "phase": "",
    "step": None,
    "total": None,
    "detail": "",
    "eta_s": None,
    "started_at": 0.0,
    "open": False,
}


def _fmt_elapsed(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m{s % 60:02d}s"


def _reset_progress(details: bool) -> None:
    _run.update(
        details=details,
        tried=0,
        best=0.0,
        first=None,
        phase="",
        step=None,
        total=None,
        detail="",
        eta_s=None,
        started_at=time.monotonic(),
        open=False,
    )


def _format_progress_line() -> str:
    if not _run["started_at"]:
        _run["started_at"] = time.monotonic()
    elapsed = _fmt_elapsed(time.monotonic() - _run["started_at"])
    phase = _run["phase"]
    step = _run.get("step")
    total = _run.get("total")
    detail = _run.get("detail") or ""
    eta_s = _run.get("eta_s")

    bracket_parts: list[str] = []
    if step is not None and total:
        bracket_parts.append(f"{step}/{total}")
    elif step is not None:
        bracket_parts.append(str(step))
    if detail:
        bracket_parts.append(detail)

    if bracket_parts:
        head = f"{phase} [{': '.join(bracket_parts)}]"
    elif _run["tried"]:
        head = f"{phase}: {_run['tried']} tried"
    else:
        head = phase

    parts = [head, elapsed]
    if eta_s is not None and eta_s >= 1:
        parts.append(f"~{_fmt_elapsed(eta_s)} left")
    elif _run["first"]:
        parts.append(f"best {_run['best'] / _run['first'][0]:.2f}x")
    return "  " + " · ".join(parts)


def _progress(event: dict[str, Any]) -> None:
    live, details, ev_kind = sys.stderr.isatty(), _run["details"], event.get("event")
    if not _run["started_at"]:
        _run["started_at"] = time.monotonic()

    def say(line: str, status: bool = False) -> None:
        print(
            ("\r\033[K" if live else "") + line,
            end="" if status and live else "\n",
            file=sys.stderr,
            flush=True,
        )
        _run["open"] = status and live

    state_changed = False
    if ev_kind == "measurement":
        _run["tried"] += 1
        rate = event.get("tokens_per_second")
        if rate and _run["first"] is None:
            _run["first"] = (rate, local.described(event["name"]))
            if details:
                say(f"  {'tokens/s':>8}  {'reads/s':>7}  {'writes/s':>8}  {'vs first':>8}  setting")
        if rate:
            _run["best"] = max(_run["best"], rate)
        if details and rate:
            reads = event.get("prefill_tokens_per_second")
            writes = event.get("decode_tokens_per_second")
            reads_str = f"{reads:.0f}" if reads else "-"
            writes_str = f"{writes:.1f}" if writes else "-"
            ratio_str = f"{rate / _run['first'][0]:.2f}x"
            say(
                f"  {rate:>8.1f}  {reads_str:>7}  "
                f"{writes_str:>8}  "
                f"{ratio_str:>8}  {local.described(event['name'])}"
            )
        elif details and "error" in event:
            say(
                f"  {'-':>8}  {'':>7}  {'':>8}  {'':>8}  "
                f"{local.described(event['name'])}: did not run ({event['error']})"
            )
    elif ev_kind in ("stage", "status"):
        if details:
            say(f"  {'... ' if ev_kind == 'status' else ''}{event['stage']}", status=ev_kind == "status")
            return
        phase = event.get("phase") or (
            "timing settings" if "candidate" in event else PHASES.get(event.get("stage", ""), "preparing")
        )
        prev_key = (_run["phase"], _run["step"], _run["total"], _run["detail"])
        if phase != _run["phase"]:
            _run["phase"] = phase
            _run["step"] = None
            _run["total"] = None
            _run["detail"] = ""
            _run["eta_s"] = None
        if "step" in event:
            _run["step"] = event["step"]
        if "total" in event:
            _run["total"] = event["total"]
        if "detail" in event:
            _run["detail"] = event["detail"] or ""
        if "eta_s" in event:
            _run["eta_s"] = event["eta_s"]
        new_key = (_run["phase"], _run["step"], _run["total"], _run["detail"])
        state_changed = new_key != prev_key
        if not state_changed and not live:
            return
    elif ev_kind == "warning":
        say(f"  warning: {event['message']}")
        return
    else:
        return
    if not details and _run["phase"]:
        line = _format_progress_line()
        if live:
            say(line, status=True)
        elif ev_kind != "measurement" and state_changed:
            say(line)


def _settle() -> None:
    if _run["open"]:
        print(file=sys.stderr, flush=True)
        _run["open"] = False


def _ollama_model(named: str | None, models: list[str] | None) -> str | None:
    if models is None:
        print("Start Ollama (its service, or `ollama serve`) so OpenKestrel can see your models.")
        return None
    if named:
        model = named if ":" in named.split("/")[-1] else named + ":latest"
    elif len(models) > 1:
        pick = _ask(
            "Which model? " + ", ".join(f"[{i}] {m}" for i, m in enumerate(models, 1)) + " [1] ",
            "1",
        )
        model = models[int(pick) - 1] if pick.isdigit() and 0 < int(pick) <= len(models) else pick
    else:
        model = models[0] if models else ""
    if model not in models:
        print(f"Ollama has no model {model or 'yet'}: `ollama list` shows yours (OpenKestrel downloads none).")
        return None
    return model


def _server_ready(base: str) -> bool:
    try:
        http(base, "/v1/models", timeout=1)
        return True
    except Exception:
        return False



PREFIX_CACHE_CONTAMINATION_THRESHOLD = 0.01  # >1% cached prompt tokens flags a cold benchmark as contaminated


def _chat_stream_request(
    base: str,
    payload: dict[str, Any],
    *,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """
    Send a streaming OpenAI /v1/chat/completions request using pure stdlib urllib.
    Measures true TTFT (first content/delta chunk), decode latency, prompt/completion tokens,
    and cached prompt tokens (`usage.prompt_tokens_details.cached_tokens`).
    Falls back cleanly if the server responds with non-streaming JSON.
    """
    req_body = {
        **payload,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(req_body).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks: list[str] = []
    usage: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/event-stream" not in ctype:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed = time.perf_counter() - t0
            obj = json.loads(raw)
            msg = ((obj.get("choices") or [{}])[0].get("message") or {})
            text = str(msg.get("content") or "")
            usage = obj.get("usage") or {}
            comp = int(usage.get("completion_tokens") or max(1, len(text.split())))
            prompt_tok = int(usage.get("prompt_tokens") or 0)
            cached_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            return {
                "content": text,
                "total_s": elapsed,
                "ttft_s": elapsed,
                "decode_s": 0.0,
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp,
                "cached_tokens": cached_tok,
                "streamed": False,
            }

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
            except json.JSONDecodeError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks.append(piece)

    t_end = time.perf_counter()
    total_s = max(t_end - t0, 1e-9)
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else total_s
    decode_s = max(total_s - ttft_s, 0.0)
    text = "".join(chunks)
    comp = int(usage.get("completion_tokens") or len(chunks))
    prompt_tok = int(usage.get("prompt_tokens") or 0)
    cached_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return {
        "content": text,
        "total_s": total_s,
        "ttft_s": ttft_s,
        "decode_s": decode_s,
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp,
        "cached_tokens": cached_tok,
        "streamed": True,
    }


def _slice_unseen_prompts_per_load(
    prompts: list[dict[str, Any]],
    loads: Sequence[int],
) -> dict[int, list[dict[str, Any]]]:
    """
    Partition timing prompts into disjoint unseen slices across concurrency loads
    so higher-concurrency loads never get inflated by prefix-cache hits from earlier loads.
    If the pool is too small, attaches a unique per-request nonce prefix to guarantee fresh prefixes.
    """
    out: dict[int, list[dict[str, Any]]] = {}
    if not prompts:
        return {int(ld): [] for ld in loads}
    cursor = 0
    nonce_seq = 0
    for ld in loads:
        ld_i = max(1, int(ld))
        want = max(ld_i, min(len(prompts), max(4, ld_i)))
        if cursor + want <= len(prompts):
            out[ld_i] = prompts[cursor : cursor + want]
            cursor += want
        else:
            fresh: list[dict[str, Any]] = []
            for i in range(want):
                src = prompts[(cursor + i) % len(prompts)]
                nonce_seq += 1
                msgs = [dict(m) for m in src.get("messages", [])]
                if msgs:
                    msgs[0] = {**msgs[0], "content": f"[kestrel-fresh-{ld_i}-{nonce_seq}] " + str(msgs[0].get("content", ""))}
                fresh.append({**src, "messages": msgs})
            out[ld_i] = fresh
            cursor += want
    return out


def _read_prefix_cache_metric(base: str) -> float | None:
    """Best-effort read of vLLM/SGLang Prometheus prefix-cache hit rate from /metrics."""
    try:
        with urllib.request.urlopen(f"{base}/metrics", timeout=2.0) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    hits = queries = None
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        if "prefix_cache_hits_total" in line:
            try:
                hits = float(line.rsplit(None, 1)[-1])
            except ValueError:
                pass
        elif "prefix_cache_queries_total" in line:
            try:
                queries = float(line.rsplit(None, 1)[-1])
            except ValueError:
                pass
    if hits is not None and queries and queries > 0:
        return hits / queries
    return None


def _apply_thinking_off(payload: dict[str, Any], thinking_disable_kwargs: dict[str, Any] | None) -> dict[str, Any]:
    """Attach model-appropriate thinking-disable chat_template_kwargs cleanly."""
    if not thinking_disable_kwargs:
        return payload
    merged = {**thinking_disable_kwargs, **(payload.get("chat_template_kwargs") or {})}
    return {**payload, "chat_template_kwargs": merged}


def _percentile(vals: Sequence[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def _run_openai_server_plan(
    engine: str,
    plan_entry: dict[str, Any],
    timing: list[dict[str, Any]],
    task: list[dict[str, Any]],
    new_tokens: int,
    task_tokens: int,
    emit: Any,
    *,
    loads: Sequence[int] = (1,),
    thinking_disable_kwargs: dict[str, Any] | None = None,
    server_base_override: str | None = None,
) -> dict[str, Any]:
    """Run one public server setting on loopback and measure streaming TTFT/prefill/decode + accuracy."""
    name = plan_entry["label"]
    out: dict[str, Any] = {
        "name": name,
        "engine": engine,
        "args": plan_entry["server_args"],
        "env": plan_entry.get("env", {}),
        "public": not bool(plan_entry.get("frontier", False)),
        "lossless": bool(plan_entry.get("lossless", False)),
    }

    proc: subprocess.Popen[str] | None = None
    if server_base_override:
        base = server_base_override.rstrip("/")
    else:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        if engine == "vllm":
            cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", *plan_entry["server_args"],
                   "--host", "127.0.0.1", "--port", str(port)]
        elif engine == "sglang":
            cmd = [sys.executable, "-m", "sglang.launch_server", *plan_entry["server_args"],
                   "--host", "127.0.0.1", "--port", str(port)]
        elif engine == "llamacpp":
            cmd = ["llama-server", *plan_entry["server_args"], "--host", "127.0.0.1", "--port", str(port)]
        elif engine == "basalt":
            cmd = ["basalt", "serve", *plan_entry["server_args"], "--host", "127.0.0.1", "--port", str(port)]
        else:
            out["error"] = f"Live server benchmarking for {engine} requires vllm, sglang, llamacpp, or basalt"
            return out

        base = f"http://127.0.0.1:{port}"
        proc = subprocess.Popen(
            cmd,
            env={**os.environ, **plan_entry.get("env", {})},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )

    try:
        if proc is not None:
            deadline = time.monotonic() + 300
            while not _server_ready(base):
                if proc.poll() is not None:
                    err = (proc.stderr.read() if proc.stderr else "").strip().splitlines()
                    raise RuntimeError(err[-1] if err else f"{engine} exited with {proc.returncode}")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{engine} startup timed out")
                time.sleep(0.5)

        served_id = http(base, "/v1/models", timeout=5)["data"][0]["id"]
        # Warmup (tiny neutral prompt unrelated to timing set)
        warmup_payload = _apply_thinking_off(
            {"model": served_id, "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 4, "temperature": 0},
            thinking_disable_kwargs,
        )
        http(base, "/v1/chat/completions", warmup_payload, timeout=120)

        if timing:
            load_list = [max(1, int(ld)) for ld in (loads or (1,))]
            per_load_prompts = _slice_unseen_prompts_per_load(timing, load_list)
            loads_out: dict[str, Any] = {}
            any_contaminated = False

            for ld in load_list:
                batch = per_load_prompts[ld]
                before_gpu = energy.gpu_counters()
                t_wall0 = time.perf_counter()

                def _one_req(prompt: dict[str, Any]) -> dict[str, Any]:
                    p_payload: dict[str, Any] = {
                        "model": served_id,
                        "messages": prompt["messages"],
                        "max_tokens": prompt.get("new_tokens", new_tokens),
                        "temperature": 0,
                    }
                    if not prompt.get("think", False):
                        p_payload = _apply_thinking_off(p_payload, thinking_disable_kwargs)
                    return _chat_stream_request(base, p_payload, timeout=600)

                if ld == 1:
                    recs = [_one_req(p) for p in batch]
                else:
                    with ThreadPoolExecutor(max_workers=ld) as pool:
                        recs = list(pool.map(_one_req, batch))

                wall_s = max(time.perf_counter() - t_wall0, 1e-9)
                after_gpu = energy.gpu_counters()
                gpu_j = (
                    sum(a - b for a, b in zip(before_gpu, after_gpu)) / 1000.0
                    if before_gpu and after_gpu
                    else None
                )
                counts = [r["completion_tokens"] for r in recs]
                times = [r["total_s"] for r in recs]
                ttfts = [r["ttft_s"] for r in recs]
                dec_times = [r["decode_s"] for r in recs]
                prompt_toks = [r["prompt_tokens"] for r in recs]
                cached_toks = [r["cached_tokens"] for r in recs]

                tot_comp = sum(counts)
                tot_prompt = sum(prompt_toks)
                tot_cached = sum(cached_toks)
                e2e_rate = tot_comp / (sum(times) if ld == 1 else wall_s)
                tot_ttft = sum(ttfts)
                tot_dec = sum(dec_times)
                prefill_tps = (tot_prompt / tot_ttft) if (tot_prompt > 0 and tot_ttft > 0) else None
                decode_tps = (max(0, tot_comp - len(recs)) / tot_dec) if (tot_dec > 1e-6 and tot_comp > len(recs)) else None

                cache_hit_rate = (tot_cached / tot_prompt) if tot_prompt > 0 else 0.0
                prom_rate = _read_prefix_cache_metric(base)
                if prom_rate is not None:
                    cache_hit_rate = max(cache_hit_rate, prom_rate)
                contaminated = cache_hit_rate > PREFIX_CACHE_CONTAMINATION_THRESHOLD
                if contaminated:
                    any_contaminated = True

                loads_out[str(ld)] = {
                    "tokens_per_second": e2e_rate,
                    "prefill_tokens_per_second": prefill_tps,
                    "decode_tokens_per_second": decode_tps,
                    "ttft_p50_s": _percentile(ttfts, 50),
                    "ttft_p95_s": _percentile(ttfts, 95),
                    "prefix_cache_hit_rate": round(cache_hit_rate, 4),
                    "contaminated": contaminated,
                    "gpu_joules_per_token": (gpu_j / tot_comp) if (gpu_j and tot_comp) else None,
                    "prompts": {"tokens": counts, "seconds": times, "ttft_seconds": ttfts},
                }

            primary = loads_out[str(load_list[0])]
            out.update(
                tokens_per_second=primary["tokens_per_second"],
                prefill_tokens_per_second=primary["prefill_tokens_per_second"],
                decode_tokens_per_second=primary["decode_tokens_per_second"],
                ttft_p50_s=primary["ttft_p50_s"],
                ttft_p95_s=primary["ttft_p95_s"],
                prefix_cache_hit_rate=primary["prefix_cache_hit_rate"],
                contaminated=any_contaminated,
                loads=loads_out,
            )

        if task:
            correct_chars: list[str] = []
            for t_item in task:
                t_payload = _apply_thinking_off(
                    {
                        "model": served_id,
                        "messages": t_item["messages"],
                        "max_tokens": task_tokens,
                        "temperature": 0,
                    },
                    thinking_disable_kwargs,
                )
                r = http(base, "/v1/chat/completions", t_payload, timeout=600)
                reply = r["choices"][0]["message"].get("content") or ""
                correct_chars.append("1" if local.score_reply(reply, t_item["answer"], "number") else "0")
            correct = "".join(correct_chars)
            out.update(accuracy=correct.count("1") / max(1, len(correct)), correct=correct)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if proc is not None:
            stop_server(proc)
    return out


def _search_server(config: dict[str, Any], emit: Any) -> dict[str, Any]:
    """Benchmark public (and, when licensed, Kestrel Frontier) server plans."""
    began = time.time()
    work = Path(config["work_dir"])
    timing = json.loads(Path(config["prompts"]).read_text(encoding="utf-8"))
    task = [
        json.loads(line)
        for line in Path(config["task"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    engine = config["engine"]
    plans: list[dict[str, Any]] = config["plans"]
    plan_by_label = {p["label"]: p for p in plans}

    profile = inspect_model_dir(str(config.get("model", "")))
    thinking_kwargs = (config.get("model_profile") or {}).get("thinking_disable_kwargs") or profile.thinking_disable_kwargs
    search_loads = config.get("loads") or [1]
    max_minutes = config.get("max_minutes")
    deadline_ts = (began + float(max_minutes) * 60.0) if max_minutes is not None else None

    by: dict[str, dict[str, Any]] = {}
    skipped_budget: list[str] = []
    for idx, p in enumerate(plans):
        if deadline_ts is not None and idx > 0 and time.time() >= deadline_ts:
            skipped_budget.append(p["label"])
            by[p["label"]] = {
                "name": p["label"],
                "error": f"Skipped: --max-minutes ({max_minutes}) budget cap reached",
                "args": p.get("server_args", []),
                "env": p.get("env", {}),
                "skipped_budget": True,
            }
            continue
        if p.get("eval_only") and not p.get("server_args"):
            by[p["label"]] = {
                "name": p["label"],
                "error": "Eval-tier frontier plan requires a paid Kestrel Frontier license to serve",
                "args": [],
                "env": p.get("env", {}),
            }
            continue
        phase = "timing frontier settings" if p.get("frontier") else "timing public settings"
        emit({"event": "status", "stage": f"{p['label']}: timing", "phase": phase})
        r = _run_openai_server_plan(
            engine,
            p,
            timing,
            [],
            config["new_tokens"],
            config["task_tokens"],
            emit,
            loads=search_loads,
            thinking_disable_kwargs=thinking_kwargs,
        )
        by[p["label"]] = r
        emit({"event": "measurement", **{k: v for k, v in r.items() if k != "loads"}})

    plain = by[plans[0]["label"]]
    if "error" in plain:
        raise RuntimeError(f"Baseline {plain['name']} failed to run: {plain['error']}")
    ran = [r for r in by.values() if "error" not in r and r.get("tokens_per_second")]
    winner = max(ran, key=lambda r: r["tokens_per_second"])
    ran_public = [r for r in ran if not plan_by_label[r["name"]].get("frontier")]
    best_public = max(ran_public, key=lambda r: r["tokens_per_second"]) if ran_public else plain

    # Swap control: FlashInfer vs Triton attention backend if available
    swap_label = next(
        (
            p["label"]
            for p in plans
            if p["label"] in by
            and "error" not in by[p["label"]]
            and p["label"] != plain["name"]
            and ("triton" in p["label"] or "flashinfer" in p["label"])
        ),
        None,
    )
    graded_names = list(dict.fromkeys([plain["name"], *([swap_label] if swap_label else []), winner["name"]]))
    emit({"event": "stage", "stage": f"grading {len(task)} tasks on {len(graded_names)} settings", "phase": "checking accuracy"})
    for gname in graded_names:
        gr = _run_openai_server_plan(
            engine,
            plan_by_label[gname],
            [],
            task,
            config["new_tokens"],
            config["task_tokens"],
            emit,
            thinking_disable_kwargs=thinking_kwargs,
        )
        by[gname].update(
            accuracy=gr.get("accuracy"),
            correct=gr.get("correct", ""),
            **({"error": gr["error"]} if "error" in gr else {}),
        )

    results = [by[p["label"]] for p in plans]
    rate = winner["tokens_per_second"]
    report: dict[str, Any] = {
        "winner": winner["name"],
        "results": results,
        "engine": engine,
        "mode": config.get("mode", "public_only"),
        "noise": (
            [{"kind": "same-weights-other-attention", "plans": [plain["name"], swap_label]}]
            if swap_label
            else []
        ),
        "against": {
            "1": {
                "vs_plain": rate / plain["tokens_per_second"],
                "vs_best_public": rate / best_public["tokens_per_second"],
                "best_public": best_public["name"],
                "label": best_public["name"],
                "plain_label": plain["name"],
            }
        },
        "serve": {
            "engine": engine,
            "model": config["model"],
            "args": winner["args"],
            "env": winner.get("env", {}),
        },
        "wall_hours": round((time.time() - began) / 3600, 2),
    }
    write_json(work / "report.json", report)
    return report


_search_public_server = _search_server


def screen(
    report: dict[str, Any],
    certs: dict[str, dict[str, Any] | None],
    found: dict[str, Any],
    model: Any,
    traffic: str,
    work: Path,
) -> str:
    """Format the one-screen summary and write open HTML accuracy certificates."""
    by = {r["name"]: r for r in report["results"]}
    load = str(report.get("load", 1))
    winner, versus = by[report["winner"]], report["against"][load]
    public = by[versus["best_public"]]

    name = getattr(model, "name", str(model))
    against = versus.get("label", "the best stock setup")
    plain = versus.get("plain_label", "the plain model")
    said = local.described(report["winner"])
    best = local.described(versus["best_public"])

    lines = [
        f"Kestrel asap: {name} on {found['gpu']}, {report['wall_hours'] * 60:.0f} min",
        "",
        f"  Winner   {said} ({report['winner']})" if said != report["winner"] else f"  Winner   {report['winner']}",
        f"  Speed    {versus['vs_best_public']:.2f}x {against}"
        + (f" ({versus['best_public']})" if best == versus["best_public"] else "")
        + (f", {versus['vs_plain']:.2f}x {plain}" if plain != against else ""),
    ]
    seconds = [r.get("loads", {}).get(load, {}).get("prompts", {}).get("seconds") for r in (winner, public)]
    if all(seconds):
        each = [sum(s) / len(s) for s in seconds]
        lines.append(f"  Answers  {each[0]:.1f} s each, instead of {each[1]:.1f} s with {against}")
    if winner.get("prefill_tokens_per_second") and public.get("prefill_tokens_per_second"):
        lines.append(
            f"  Reading  {winner['prefill_tokens_per_second'] / public['prefill_tokens_per_second']:.2f}x "
            f"as fast through a prompt, writing "
            f"{winner['decode_tokens_per_second'] / public['decode_tokens_per_second']:.2f}x"
        )
    for meter, what in (("gpu_joules_per_token", "GPU energy"), ("package_joules_per_token", "processor energy")):
        joules = [r.get("loads", {}).get(load, {}).get(meter) for r in (winner, public)]
        if all(joules):
            lines.append(f"  Energy   {joules[0] / joules[1]:.2f}x the {what} per token of that setup")

    for t, cert in certs.items():
        if cert is None:
            lines.append(f"  {t:<8} NOT CERTIFIED: no stock kernel swap ran")
            continue
        page = Path(work) / f"certificate-{t}.html"
        page.write_text(
            certificate.render(
                cert,
                report["winner"],
                model=name,
                hardware=str(found.get("gpu") or ""),
                tasks=f"standard {t} tasks",
                speed=[[f"Against {against}", f"{versus['vs_best_public']:.2f}x"]],
            ),
            encoding="utf-8",
        )
        lines.append(
            f"  {t:<8} {'PASS' if cert['passed'] else 'FAIL'}  {cert['tasks']} tasks, harmed "
            f"{cert['candidate']['harmed']} vs {cert['swap']['harmed']} for a stock kernel swap  {page}"
        )

    if report.get("fastest_failed"):
        lines.append(
            f"  Fastest  {local.described(report['fastest_failed'])} was faster but changed answers a stock "
            "kernel swap kept: the winner is the fastest that passed"
        )
    if report.get("budget_stopped"):
        lines.append("  Budget   stopped early after reaching --max-minutes; remaining checks were skipped")
    if report.get("power"):
        lines.append(
            f"  Power    measured {', '.join(report['power'])}: at full power the numbers, and the winner, can differ"
        )
    lines.append(
        "  Traffic  "
        + (
            "your recorded requests"
            if traffic == "record"
            else "standard mix (synthetic), not your traffic"
            if traffic == "standard"
            else f"your requests from {traffic}"
        )
    )
    if any(r.get("contaminated") for r in report["results"]):
        lines.append("  WARNING  Prefix-cache contamination detected (>1% cached prompt tokens) on cold timing.")
    if versus["vs_best_public"] < 1.02:
        lines.append("  Your stock setup is already about the best here.")
    return "\n".join(lines)


def serve(work: Path, port: int = 8000, host: str = "127.0.0.1") -> int:
    """Serve the certified public winner saved in `work/report.json`."""
    report = json.loads((Path(work) / "report.json").read_text(encoding="utf-8"))
    certs = report.get("certificates", {})
    if certs and not all(c and c.get("passed") for c in certs.values()):
        print("Not served: the winner did not pass every certificate.", file=sys.stderr)
        return 1
    how = report["serve"]
    if how["engine"] == "ollama":
        return local.serve(how)
    if how["engine"] not in ("vllm", "sglang"):
        print(f"Unsupported serving engine: {how['engine']}", file=sys.stderr)
        return 1
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server" if how["engine"] == "vllm" else "sglang.launch_server",
        *how["args"],
        "--host",
        host,
        "--port",
        str(port),
    ]
    env = how.get("env", {})
    print(" ".join([*(f"{k}={v}" for k, v in env.items()), *cmd]), file=sys.stderr)
    return subprocess.call(cmd, env={**os.environ, **env})


def _check_non_served_file(model_arg: str | None) -> int | None:
    if not model_arg:
        return None
    p = Path(model_arg)
    if not p.exists() or p.is_dir():
        return None
    low = p.name.lower()
    for exts, advice in NON_SERVED_HINTS:
        if any(low.endswith(ext) for ext in exts):
            print(f"{p.name} is {advice}")
            return 2
    return None


def run_asap(args: argparse.Namespace) -> int:
    """Execute `kestrel asap` across Ollama or GPU servers (auto-enabling licensed Kestrel Frontier unless --no-frontier)."""
    _reset_progress(args.details)
    non_served = _check_non_served_file(args.model)
    if non_served is not None:
        return non_served

    found = detect()
    ollama = None if found["engines"] else found.get("ollama")
    engines = ", ".join(found["engines"]) or ("Ollama" if ollama else "none")
    print(
        f"{'Hardware: ' + ollama['hardware'] if ollama else 'GPU: ' + (found['gpu'] or 'none')}. "
        f"Engines: {engines}. Server on :8000: "
        f"{found['server']['model'] if found['server'] else 'none'}"
    )

    if ollama:
        model: Any = _ollama_model(args.model, ollama["models"])
        if model is None:
            return 1
        found["gpu"] = ollama["hardware"]
    else:
        model = (
            Path(args.model)
            if args.model
            else (Path(found["server"]["model"]) if found["server"] else None)
        )
        if model is None or (not (model / "config.json").exists() and not args.explain):
            print("Name the model's folder (with config.json): Kestrel does not download models.")
            return 1
        if not (found["gpu"] or args.explain):
            print("No NVIDIA GPU here; `kestrel asap --explain` shows what it would run.")
            return 1
        if not (found["engines"] or args.explain):
            print("No engine installed: pip install vllm (or sglang) in this environment, or install Ollama.")
            return 1

    traffic = args.traffic or (
        "record"
        if _ask("Record your real requests for 15 minutes [r], or use the standard mix [s]? [s] ", "s").startswith("r")
        else "standard"
    )
    args.work.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    if traffic == "record":
        upstream = "http://127.0.0.1:11434" if ollama else "http://127.0.0.1:8000"
        if not (ollama["models"] is not None if ollama else found["server"]):
            print(f"Recording needs your server on {upstream}; start it, or use the standard mix.")
            return 1
        print("Recording for 15 minutes: point your clients at http://127.0.0.1:8001 meanwhile.")
        capture(upstream, 8001, args.work / "traffic.jsonl", 15)
        with (args.work / "traffic.jsonl").open(encoding="utf-8") as fh:
            records = imported(fh)
    elif traffic != "standard":
        with Path(traffic).open(encoding="utf-8") as fh:
            records = imported(fh)

    is_quick = bool(getattr(args, "quick", False))
    is_thorough = bool(getattr(args, "thorough", False)) and not is_quick
    if ollama:
        n_prompts = 2 if is_quick else 4
        n_tasks = 16 if is_quick else (200 if is_thorough else 40)
        timing = records[:n_prompts] or standard(list(TYPES), n_prompts, 0, 512)[0]
        _, task, _ = standard(["long"], 0, n_tasks, 96, ask=TERSE)
        task = [{**t, "prefix": "The answer is \\boxed{"} for t in task]
        typed = ["lookup"] * len(task)
        config: dict[str, Any] = {
            "engine": "ollama",
            "mode": "public_only",
            "model": model,
            "work_dir": str(args.work),
            "prompts": str(args.work / "prompts.json"),
            "task": str(args.work / "task.jsonl"),
            "new_tokens": 64,
            "task_tokens": 16,
            "quick": is_quick,
            "thorough": is_thorough,
            "max_minutes": getattr(args, "max_minutes", None),
            "ollama": ollama,
        }
    else:
        types = sorted({kind(r) for r in records} | {"chat"}) if records else list(TYPES)
        long_tokens = 8192 if args.quick else 16384
        timing, task, typed = standard(types, 16 if args.quick else 32, 200, long_tokens)
        if records:
            timing = records + timing[: max(0, 16 - len(records))]
        engine = found["engines"][0] if found["engines"] else "vllm"
        host_args = shlex.split(args.server_args) if args.server_args else []
        use_frontier = not bool(getattr(args, "no_frontier", False))
        lossless_only = bool(getattr(args, "lossless", False))
        decisive_first = bool(getattr(args, "decisive_first", False))
        no_prefix_cache = bool(getattr(args, "no_prefix_cache", False))
        opt_plan = build_optimization_plan(
            str(model),
            engine=engine,
            context_length=max(8192, long_tokens + 512),
            prompt_tokens=long_tokens,
            use_frontier=use_frontier,
            lossless_only=lossless_only,
            decisive_first=decisive_first,
            disable_prefix_caching=no_prefix_cache,
            host_args=host_args,
        )
        has_frontier = any(p.get("frontier") for p in opt_plan["plans"])
        config = {
            "engine": engine,
            "mode": "frontier+public" if has_frontier else "public_only",
            "model": str(model),
            "work_dir": str(args.work),
            "prompts": str(args.work / "prompts.json"),
            "task": str(args.work / "task.jsonl"),
            "new_tokens": 128,
            "task_tokens": 256,
            "loads": [int(n) for n in args.loads.split(",")],
            "lossless_only": lossless_only,
            "decisive_first": decisive_first,
            "max_minutes": getattr(args, "max_minutes", None),
            "model_profile": opt_plan["model_profile"],
            "plugin": opt_plan["plugin"],
            "plans": opt_plan["plans"],
            "frontier_hint": opt_plan["frontier_hint"],
        }

    write_json(args.work / "prompts.json", timing)
    (args.work / "task.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in task), encoding="utf-8"
    )
    write_json(args.work / "config.json", config)
    write_json(args.work / "types.json", typed)

    if args.explain:
        print(json.dumps(config, indent=2))
        print(f"kestrel llm serve {args.work}" + ("" if ollama else " --port 8000"))
        return 0

    if not ollama and config.get("frontier_hint"):
        print(f"Note: {config['frontier_hint']['message']}")

    if ollama:
        mode_name = "quick" if is_quick else ("thorough" if is_thorough else "standard")
        est_candidates = local.estimate_candidates(ollama)
        budget = config.get("max_minutes")
        budget_note = f", max {float(budget):g} min" if budget is not None else ""
        face_note = ", no head-to-head" if is_quick else ""
        print(
            f"Ollama search ({mode_name}): ~{est_candidates} settings, "
            f"{len(timing)} timing prompts, {len(task)} accuracy tasks{face_note}{budget_note}."
        )

    power = energy.power_issues()
    report = local.search(config, _progress) if ollama else _search_server(config, _progress)
    _settle()
    report["power"] = list(dict.fromkeys(power + energy.power_issues()))
    min_cert_tasks = min(certificate.MIN_TASKS, len(task)) if ollama else certificate.MIN_TASKS
    certs = certificates(report, typed, min_tasks=min_cert_tasks)
    report["certificates"] = certs
    write_json(args.work / "report.json", report)
    print(screen(report, certs, found, model, traffic, args.work))

    if not all(c and c["passed"] for c in certs.values()):
        print("Not served: it did not pass every certificate. Your current setup stays.")
        return 1

    if ollama:
        tag = report["serve"]["tag"]
        if sys.stdin.isatty() and _ask(f"Set it up in your Ollama as {tag}? [Y/n] ", "y").startswith("y"):
            return serve(args.work, 0)
        print(f"Set it up later with: kestrel llm serve {args.work}")
        return 0

    port = 8000 if _free(8000) else 8100
    where = f":{port}" + ("" if port == 8000 else " (your server holds :8000)")
    if sys.stdin.isatty() and _ask(f"Serve it now on {where}? [Y/n] ", "y").startswith("y"):
        return serve(args.work, port)
    print(f"Serve it later with: kestrel llm serve {args.work} --port {port}")
    return 0
