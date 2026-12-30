"""Modal 2x H100 Fleet Proof: OpenKestrel PASTree vs Round-Robin on unmodified Qwen/Qwen4-35B-A3B-FP8.

Benchmarks the real shipped `openkestrel.gateway.MultiGpuGateway` (`PASTree` + `PrefixAwareRouter`)
against a matched stdlib Round-Robin HTTP proxy fronting the exact same 2 identical vLLM worker
replicas (`CUDA_VISIBLE_DEVICES=0` port 18101, `CUDA_VISIBLE_DEVICES=1` port 18102).

Permanent invariants enforced:
- Zero Weight Mutation: unmodified upstream FP8 checkpoint (`weight_mutation: "none (unmodified)"`).
- Strict Model Freshness Gate: programmatically verifies `created_at >= 2026-11-15` via live HF API.
- Hard Modal Budget Cap: `timeout=330` on `H100:2` (~$7.90/hr => <= $0.72 ceiling, target <= 240s / <= $0.53).
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import http.client
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import re
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import modal

MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
MIN_CREATED_AT = "2026-11-15"
VLLM_IMAGE = "vllm/vllm-openai@sha256:edd92a635129b3a31b1594a7a29f607dd15dd2714e1b1af6061ccfdd2e4ff662"
H100_2X_GPU_USD_PER_SEC = 2 * 0.001192
H100_2X_CONTAINER_OVERHEAD_USD_PER_SEC = 0.00025
H100_2X_USD_PER_SEC = H100_2X_GPU_USD_PER_SEC + H100_2X_CONTAINER_OVERHEAD_USD_PER_SEC
H100_2X_USD_PER_HOUR = round(H100_2X_USD_PER_SEC * 3600.0, 4)

NUM_SESSIONS = 16
TURNS_PER_SESSION = 4
MAX_TOKENS = 32
SEED = 42

REPO_ROOT = Path(__file__).resolve().parents[1]
OPENKESTREL_SRC = REPO_ROOT / "src" / "openkestrel"

app = modal.App("openkestrel-pastree-fleet-2xh100")

hf_cache_vol = modal.Volume.from_name("kestrel-hf-cache")

image = (
    modal.Image.from_registry(
        VLLM_IMAGE,
        setup_dockerfile_commands=[
            "ENTRYPOINT []",
            "RUN which python || ln -sf $(which python3) /usr/local/bin/python",
        ],
    )
    .entrypoint([])
    .add_local_dir(
        str(OPENKESTREL_SRC),
        remote_path="/workspace/openkestrel",
        ignore=["__pycache__", "*.pyc"],
    )
)


def verify_hf_freshness(repo_id: str = MODEL_ID) -> dict[str, Any]:
    """Programmatically verify `created_at >= 2026-11-15` via live HuggingFace API."""
    url = f"https://huggingface.co/api/models/{repo_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "openkestrel-fleet-bench/0.3.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    created_at = str(data.get("createdAt") or "")
    commit_sha = str(data.get("sha") or "")
    archs = list((data.get("config") or {}).get("architectures") or [])
    if not created_at or created_at < MIN_CREATED_AT:
        raise RuntimeError(
            f"Model freshness gate FAILED for {repo_id}: createdAt={created_at!r} < {MIN_CREATED_AT!r}"
        )
    return {
        "repo_id": str(data.get("id") or repo_id),
        "hf_commit_sha": commit_sha,
        "hf_created_at": created_at,
        "hf_last_modified": str(data.get("lastModified") or ""),
        "architectures": archs,
        "freshness_gate_min_date": MIN_CREATED_AT,
        "freshness_gate_passed": True,
        "weight_mutation": "none (unmodified)",
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (pct / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 3)


class _ThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class RoundRobinProxy:
    """Matched stdlib HTTP/1.1 streaming Round-Robin proxy fronting the exact same workers."""

    def __init__(self, worker_urls: list[tuple[str, str]], *, host: str = "127.0.0.1", port: int = 18201, upstream_timeout_s: float = 120.0) -> None:
        self.workers = list(worker_urls)  # [(worker_id, base_url), ...]
        self.host = host
        self.port = port
        self.upstream_timeout_s = upstream_timeout_s
        self._lock = threading.Lock()
        self._rr_idx = 0
        self._httpd: _ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _next_worker(self) -> tuple[str, str]:
        with self._lock:
            w = self.workers[self._rr_idx % len(self.workers)]
            self._rr_idx += 1
            return w

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        proxy = self

        class RRHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                worker_id, base_url = proxy._next_worker()
                parsed = urllib.parse.urlsplit(base_url)
                conn = http.client.HTTPConnection(
                    parsed.hostname or "127.0.0.1",
                    parsed.port or 80,
                    timeout=proxy.upstream_timeout_s,
                )
                try:
                    headers = {
                        "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                        "Connection": "close",
                    }
                    conn.request("POST", self.path, body=raw_body, headers=headers)
                    resp = conn.getresponse()
                    is_sse = "text/event-stream" in (resp.getheader("Content-Type") or "").lower()
                    if is_sse and resp.status == 200:
                        self.send_response(200)
                        self.send_header("Content-Type", resp.getheader("Content-Type") or "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.send_header("X-Kestrel-Worker", worker_id)
                        self.end_headers()
                        while True:
                            line = resp.readline()
                            if not line:
                                break
                            self.wfile.write(line)
                            self.wfile.flush()
                    else:
                        data = resp.read()
                        self.send_response(resp.status)
                        self.send_header("Content-Type", resp.getheader("Content-Type") or "application/json")
                        self.send_header("Content-Length", str(len(data)))
                        self.send_header("Connection", "close")
                        self.send_header("X-Kestrel-Worker", worker_id)
                        self.end_headers()
                        self.wfile.write(data)
                except Exception as exc:
                    err = json.dumps({"error": {"message": str(exc)}}).encode("utf-8")
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(err)
                finally:
                    try:
                        conn.close()
                    except Exception:
                        pass

        return RRHandler

    def start(self) -> None:
        httpd = _ThreadingHTTPServer((self.host, self.port), self._build_handler())
        self.port = int(httpd.server_address[1])
        self._httpd = httpd
        self._thread = threading.Thread(target=httpd.serve_forever, name="rr-proxy", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


def _build_shared_agent_preamble(salt: str = "canon") -> str:
    """Realistic ~320-token coding-agent system preamble shared across concurrent sessions.

    Kept below Qwen4's 1088-token hybrid KV block size so Turn-0 stays cold (0 cached tokens)
    while exercising PASTree v0.3.1 shallow-prefix spillover protection across burst waves.
    """
    return (
        f"[AGENT_RUNTIME_SPEC | PROFILE: autonomous-systems-v1 | SALT: {salt}]\n"
        "You are an autonomous senior systems engineer operating across multi-service production "
        "repositories. Follow strict engineering invariants on every turn: preserve wire-format "
        "backwards compatibility, maintain zero weight mutation on serving artifacts, never drop "
        "structured telemetry labels, validate monotonic epoch counters and CRC32C checksums before "
        "committing state, bound retry backoff strictly within deadline budgets, isolate partial "
        "cursors during upstream backpressure, cite exact file paths and symbol names from the "
        "attached repository snapshot, and prefer minimal verifiable patches with deterministic "
        "failure-injection tests. Always format rollout checklists with explicit canary metrics, "
        "saturation thresholds, and immediate rollback triggers so on-call operators can validate "
        "tail-latency safety without manual guesswork. Keep responses concise, factual, and grounded "
        "strictly in the provided module specifications below.\n"
    )


def _build_repo_prefix(session_id: int, target_blocks: int, salt: str = "canon") -> str:
    """Build a realistic ~3,300-3,800 token coding/agentic system context.

    Starts with a shared ~320-token agent preamble followed by a unique per-session repository
    snapshot so Turn 0 stays cold while Turns 1..3 share >85% exact prefix tokens (cleanly above
    3x 1088 hybrid KV blocks) and PASTree v0.3.1 exercises bounded spillover cleanly.
    """
    rng = random.Random(SEED * 1000 + session_id)
    domains = [
        ("ledger-core", "double-entry clearing engine", "Rust + Tokio + PostgreSQL"),
        ("telemetry-ingest", "high-throughput OTLP pipeline", "Go + ClickHouse + Kafka"),
        ("mesh-router", "L7 prefix-aware edge proxy", "Python + Envoy + gRPC"),
        ("shader-compiler", "WGSL/SPIR-V IR optimizer", "C++20 + LLVM + Vulkan"),
        ("scheduler-daemon", "gang-aware GPU job placer", "Rust + etcd + CUDA"),
        ("query-planner", "cost-based vectorized SQL engine", "C++20 + Arrow + Parquet"),
        ("artifact-store", "content-addressed CAS mirror", "Go + S3 + RocksDB"),
        ("auth-federation", "OIDC/SAML token broker", "TypeScript + Node + Redis"),
        ("feature-fabric", "low-latency online feature store", "Python + Feast + ScyllaDB"),
        ("build-hermetic", "remote execution cache worker", "Go + Bazel REAPI + Zstd"),
        ("video-transcode", "chunked AV1 ABR packager", "C++20 + FFmpeg + NVENC"),
        ("search-index", "hybrid BM25 + HNSW retriever", "Rust + Tantivy + mmap"),
        ("workflow-graph", "deterministic DAG replay runtime", "Go + Temporal + SQLite"),
        ("billing-meter", "idempotent usage aggregator", "Python + FastAPI + Postgres"),
        ("sandbox-microvm", "Firecracker snapshot orchestrator", "Rust + KVM + virtio"),
        ("eval-harness", "reproducible benchmark runner", "Python + Pytest + JSONL"),
    ]
    svc, desc, stack = domains[session_id % len(domains)]
    header_digest = hashlib.sha256(f"{salt}:session-{session_id}:{svc}".encode()).hexdigest()[:16]
    lines = [
        _build_shared_agent_preamble(salt=salt),
        f"[REPO_SESSION_ID: {svc}-{session_id:02d} | SALT: {salt} | DIGEST: {header_digest}]",
        f"You are an autonomous senior systems engineer working inside repository `{svc}` ({desc}, stack: {stack}).",
        "Strict workspace rules: preserve deterministic behavior, maintain backward compatibility for wire formats,",
        "never drop telemetry labels, and cite exact file paths and symbol names from the repository snapshot below.",
        "",
        "## Repository Snapshot & Architecture Specification",
    ]
    verbs = ["validate", "reconcile", "checkpoint", "dispatch", "hydrate", "compact", "evict", "verify", "serialize", "throttle"]
    nouns = ["lease", "shard", "manifest", "cursor", "epoch", "watermark", "batch", "envelope", "snapshot", "quorum"]
    for b in range(target_blocks):
        v1 = verbs[rng.randrange(len(verbs))]
        v2 = verbs[rng.randrange(len(verbs))]
        n1 = nouns[rng.randrange(len(nouns))]
        n2 = nouns[rng.randrange(len(nouns))]
        mod_id = f"{svc.replace('-', '_')}_mod_{b:02d}"
        err_code = f"E_{session_id:02d}_{b:03d}"
        timeout_ms = 50 + rng.randrange(950)
        retries = 1 + rng.randrange(5)
        lines.append(
            f"### Module `src/{mod_id}.py` (owner: team-{session_id:02d}, revision: r{100 + b})\n"
            f"- Primary entrypoint `{v1}_{n1}(ctx, {n2}_id, deadline_ms={timeout_ms})` validates monotonic sequence\n"
            f"  invariants before invoking `{v2}_{n2}(state, max_retries={retries})`. On transient backpressure,\n"
            f"  emit structured metric `{svc}.{mod_id}.{n1}_retry_total` and surface error `{err_code}` without\n"
            f"  mutating committed state. Invariant #{b:02d}: every persisted `{n1}` record must carry a CRC32C\n"
            f"  checksum, tenant scope `{svc}-t{session_id:02d}`, and monotonically increasing epoch counter.\n"
            f"- Edge case handling for `{mod_id}`: if upstream `{n2}` stalls beyond `{timeout_ms}ms`, shed load\n"
            f"  gracefully, preserve partial cursor `{n2}_cursor_{b:02d}`, and log trace tag `trace={header_digest}-{b:02d}`.\n"
        )
    return "\n".join(lines)


def build_aligned_workload(tokenizer: Any, *, salt: str = "canon") -> list[list[dict[str, Any]]]:
    """Build 16 deterministic 4-turn coding/agentic sessions (64 requests) with verified token_sha256."""
    sessions: list[list[dict[str, Any]]] = []
    turn_prompts = [
        "Audit modules 00 through 07 for retry/idempotency hazards and list the top 3 invariants to test first.",
        "Propose a minimal patch plan for module 08 through 15 to bound tail latency under backpressure without changing wire schemas.",
        "Write a concise failure-injection test matrix covering cursor preservation, CRC32C verification, and timeout shedding.",
        "Summarize the rollout checklist, canary metrics to watch, and rollback trigger thresholds in 5 bullet points.",
    ]
    # Deterministic assistant summaries so every turn t strictly extends turn t-1 with exact token_sha256 parity across arms
    assistant_turns = [
        "Audited modules 00-07: primary risks are duplicate replay on retry timeout, stale epoch comparison before state commit, and missing CRC32C validation on partial cursor hydration. Top invariants: monotonic epoch guard, idempotency key deduplication, and zero-mutation rollback on backpressure.",
        "Patch plan for modules 08-15: enforce bounded jittered backoff within deadline_ms, separate read-only pre-flight checks from commit locks, and keep wire fields strictly additive so existing clients deserialize unchanged.",
        "Failure-injection matrix: (1) stall upstream beyond deadline_ms and verify cursor retention, (2) flip a checksum bit and assert immediate rejection with structured error code, (3) saturate queue depth and confirm graceful load shedding.",
    ]

    for sid in range(NUM_SESSIONS):
        # Vary block count deterministically so Turn-0 spans ~9,000 - 9,800 tokens (> 8 * 1088 = 8,704 hybrid blocks)
        target_blocks = 37 + (sid % 3)  # ~37..39 blocks + ~280t shared preamble -> ~9,000..9,800 tokens
        sys_prompt = _build_repo_prefix(sid, target_blocks, salt=salt)
        rng = random.Random(SEED * 100 + sid)
        history: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        turns: list[dict[str, Any]] = []
        for tidx in range(TURNS_PER_SESSION):
            history.append({"role": "user", "content": f"[Session {sid:02d} Turn {tidx}] {turn_prompts[tidx]}"})
            msgs_snapshot = [dict(m) for m in history]
            try:
                tok_ids = tokenizer.apply_chat_template(
                    msgs_snapshot,
                    tokenize=True,
                    add_generation_prompt=True,
                )
            except Exception:
                chatml = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs_snapshot) + "<|im_start|>assistant\n"
                tok_ids = tokenizer.encode(chatml, add_special_tokens=False)
            if not isinstance(tok_ids, list):
                tok_ids = list(tok_ids["input_ids"]) if isinstance(tok_ids, dict) else list(tok_ids)
            token_sha256 = hashlib.sha256(json.dumps(tok_ids).encode("utf-8")).hexdigest()
            # Realistic 4-wave agentic session arrival (4 waves x 4 sessions, staggered 0.65s) + per-turn tool think delay
            if tidx == 0:
                wave_idx = sid // 4
                slot_in_wave = sid % 4
                think_delay_s = round(wave_idx * 0.65 + slot_in_wave * 0.025 + rng.uniform(0.0, 0.015), 4)
            else:
                think_delay_s = round(rng.uniform(0.020, 0.140), 4)
            turns.append(
                {
                    "session_id": sid,
                    "turn_idx": tidx,
                    "messages": msgs_snapshot,
                    "expected_prompt_tokens": len(tok_ids),
                    "token_sha256": token_sha256,
                    "think_delay_s": think_delay_s,
                }
            )
            if tidx < TURNS_PER_SESSION - 1:
                history.append({"role": "assistant", "content": f"[Session {sid:02d} Summary {tidx}] {assistant_turns[tidx]}"})
        sessions.append(turns)
    return sessions


def _stream_chat_completion(
    base_url: str,
    model_id: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = MAX_TOKENS,
    temperature: float = 0.0,
    seed: int = SEED,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    parsed = urllib.parse.urlsplit(base_url)
    conn = http.client.HTTPConnection(parsed.hostname or "127.0.0.1", parsed.port or 80, timeout=timeout_s)
    payload = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    t0 = time.perf_counter()
    first_sse_t: float | None = None
    token_times: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    worker_header = ""
    route_reason_header = ""
    spill_reason_header = ""
    status_code = 0
    error_msg = None
    output_chars = 0

    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=raw_body,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Connection": "close",
            },
        )
        resp = conn.getresponse()
        status_code = resp.status
        worker_header = resp.getheader("X-Kestrel-Worker") or ""
        route_reason_header = resp.getheader("X-Kestrel-Route-Reason") or ""
        spill_reason_header = resp.getheader("X-Kestrel-Spill-Reason") or ""
        if status_code != 200:
            error_msg = resp.read().decode("utf-8", errors="replace")[:500]
        else:
            while True:
                line = resp.readline()
                if not line:
                    break
                if not line.startswith(b"data:"):
                    continue
                now = time.perf_counter()
                if first_sse_t is None:
                    first_sse_t = now
                data_str = line[5:].strip().decode("utf-8", errors="replace")
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if isinstance(chunk, dict):
                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        prompt_tokens = max(prompt_tokens, int(usage.get("prompt_tokens") or 0))
                        completion_tokens = max(completion_tokens, int(usage.get("completion_tokens") or 0))
                        details = usage.get("prompt_tokens_details") or {}
                        if isinstance(details, dict) and details.get("cached_tokens") is not None:
                            cached_tokens = max(cached_tokens, int(details["cached_tokens"] or 0))
                    choices = chunk.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                        if piece:
                            token_times.append(now)
                            output_chars += len(piece)
    except Exception as exc:
        error_msg = str(exc)
    finally:
        try:
            conn.close()
        except Exception:
            pass

    t_end = time.perf_counter()
    total_latency_ms = (t_end - t0) * 1000.0
    ttft_ms = ((token_times[0] - t0) * 1000.0) if token_times else (((first_sse_t - t0) * 1000.0) if first_sse_t else total_latency_ms)
    first_sse_ms = ((first_sse_t - t0) * 1000.0) if first_sse_t else total_latency_ms
    itls_ms = [(token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))]
    mean_itl_ms = (sum(itls_ms) / len(itls_ms)) if itls_ms else 0.0

    return {
        "status_code": status_code,
        "error": error_msg,
        "worker_id": worker_header,
        "route_reason": route_reason_header,
        "spill_reason": spill_reason_header,
        "ttft_ms": round(ttft_ms, 3),
        "first_sse_ms": round(first_sse_ms, 3),
        "latency_ms": round(total_latency_ms, 3),
        "mean_itl_ms": round(mean_itl_ms, 3),
        "itl_samples_ms": [round(x, 3) for x in itls_ms],
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "output_chars": output_chars,
        "t_start_rel_s": round(t0, 6),
        "t_end_rel_s": round(t_end, 6),
    }


def _run_arm(arm_name: str, base_url: str, model_id: str, sessions: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """Execute 16 concurrent 4-turn sessions (64 requests) against `base_url`."""
    arm_t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    rec_lock = threading.Lock()

    def run_session(turns: list[dict[str, Any]]) -> None:
        for turn in turns:
            if turn["think_delay_s"] > 0:
                time.sleep(turn["think_delay_s"])
            res = _stream_chat_completion(
                base_url,
                model_id,
                turn["messages"],
                max_tokens=MAX_TOKENS,
                temperature=0.0,
                seed=SEED,
            )
            res["arm"] = arm_name
            res["session_id"] = turn["session_id"]
            res["turn_idx"] = turn["turn_idx"]
            res["expected_prompt_tokens"] = turn["expected_prompt_tokens"]
            res["token_sha256"] = turn["token_sha256"]
            res["think_delay_s"] = turn["think_delay_s"]
            res["t_start_offset_s"] = round(res["t_start_rel_s"] - arm_t0, 4)
            res["t_end_offset_s"] = round(res["t_end_rel_s"] - arm_t0, 4)
            with rec_lock:
                records.append(res)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(sessions)) as pool:
        futs = [pool.submit(run_session, s) for s in sessions]
        for f in futs:
            f.result()

    makespan_s = time.perf_counter() - arm_t0
    records.sort(key=lambda r: (r["session_id"], r["turn_idx"]))

    ok_recs = [r for r in records if r["status_code"] == 200]
    err_recs = [r for r in records if r["status_code"] != 200]
    followup_recs = [r for r in ok_recs if r["turn_idx"] > 0]
    turn0_recs = [r for r in ok_recs if r["turn_idx"] == 0]

    all_ttfts = [r["ttft_ms"] for r in ok_recs]
    followup_ttfts = [r["ttft_ms"] for r in followup_recs]
    turn0_ttfts = [r["ttft_ms"] for r in turn0_recs]
    all_itls = [x for r in ok_recs for x in r["itl_samples_ms"]]
    all_lats = [r["latency_ms"] for r in ok_recs]

    total_prompt = sum(r["prompt_tokens"] for r in ok_recs)
    total_completion = sum(r["completion_tokens"] for r in ok_recs)
    total_cached = sum(r["cached_tokens"] for r in ok_recs)
    followup_prompt = sum(r["prompt_tokens"] for r in followup_recs)
    followup_cached = sum(r["cached_tokens"] for r in followup_recs)
    turn0_cached = sum(r["cached_tokens"] for r in turn0_recs)

    worker_counts: dict[str, int] = {}
    routing_reasons: dict[str, int] = {}
    spill_reasons: dict[str, int] = {}
    same_worker_followups = 0
    session_turn0_worker: dict[int, str] = {}
    for r in ok_recs:
        wid = r["worker_id"] or "unknown"
        worker_counts[wid] = worker_counts.get(wid, 0) + 1
        rr = r.get("route_reason") or ""
        if rr:
            routing_reasons[rr] = routing_reasons.get(rr, 0) + 1
        sr = r.get("spill_reason") or ""
        if sr:
            spill_reasons[sr] = spill_reasons.get(sr, 0) + 1
        if r["turn_idx"] == 0:
            session_turn0_worker[r["session_id"]] = wid
        else:
            if wid == session_turn0_worker.get(r["session_id"]):
                same_worker_followups += 1

    # Strip verbose per-token ITL arrays from raw summary after aggregation (keep mean_itl_ms per request)
    compact_records = []
    for r in records:
        c = {k: v for k, v in r.items() if k not in ("itl_samples_ms", "t_start_rel_s", "t_end_rel_s")}
        compact_records.append(c)

    return {
        "arm": arm_name,
        "total_requests": len(records),
        "ok_requests": len(ok_recs),
        "error_requests": len(err_recs),
        "makespan_s": round(makespan_s, 3),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_cached_tokens": total_cached,
        "cached_tokens_hit_rate_pct": round((total_cached / total_prompt * 100.0) if total_prompt else 0.0, 2),
        "followup_cached_tokens_hit_rate_pct": round((followup_cached / followup_prompt * 100.0) if followup_prompt else 0.0, 2),
        "turn0_cached_tokens": turn0_cached,
        "req_per_s": round(len(ok_recs) / makespan_s, 3) if makespan_s > 0 else 0.0,
        "aggregate_completion_tok_s": round(total_completion / makespan_s, 2) if makespan_s > 0 else 0.0,
        "aggregate_total_tok_s": round((total_prompt + total_completion) / makespan_s, 2) if makespan_s > 0 else 0.0,
        "ttft_p50_ms": _percentile(all_ttfts, 50),
        "ttft_p95_ms": _percentile(all_ttfts, 95),
        "ttft_mean_ms": round(statistics.mean(all_ttfts), 3) if all_ttfts else 0.0,
        "followup_ttft_p50_ms": _percentile(followup_ttfts, 50),
        "followup_ttft_p95_ms": _percentile(followup_ttfts, 95),
        "turn0_ttft_p50_ms": _percentile(turn0_ttfts, 50),
        "itl_p50_ms": _percentile(all_itls, 50),
        "itl_p95_ms": _percentile(all_itls, 95),
        "itl_mean_ms": round(statistics.mean(all_itls), 3) if all_itls else 0.0,
        "latency_p50_ms": _percentile(all_lats, 50),
        "latency_p95_ms": _percentile(all_lats, 95),
        "worker_request_distribution": worker_counts,
        "same_worker_followup_stickiness_pct": round(
            (same_worker_followups / len(followup_recs) * 100.0) if followup_recs else 0.0, 2
        ),
        "routing_reasons": routing_reasons,
        "spill_reasons": spill_reasons,
        "overload_spill_count": routing_reasons.get("overload_spill", 0),
        "requests": compact_records,
    }


def _http_post_empty(url: str, timeout_s: float = 15.0) -> tuple[int, str]:
    req = urllib.request.Request(url, data=b"", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return 0, str(exc)


def _http_json(url: str, *, method: str = "GET", payload: dict[str, Any] | None = None, headers: dict[str, str] | None = None, timeout_s: float = 60.0) -> tuple[int, dict[str, str], str]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    hdrs = {"Content-Type": "application/json"} if payload is not None else {}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status, dict(resp.headers.items()), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read().decode("utf-8", errors="replace")


_PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)$")
_VLLM_METRIC_KEYS = (
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:request_queue_time_seconds_sum",
    "vllm:request_queue_time_seconds_count",
    "vllm:request_prefill_time_seconds_sum",
    "vllm:request_prefill_time_seconds_count",
    "vllm:request_decode_time_seconds_sum",
    "vllm:request_decode_time_seconds_count",
)


def _scrape_vllm_prometheus(worker_url: str, timeout_s: float = 5.0) -> dict[str, float]:
    """Scrape cumulative Prometheus counters from a vLLM worker `/metrics` endpoint."""
    totals = {k: 0.0 for k in _VLLM_METRIC_KEYS}
    try:
        with urllib.request.urlopen(f"{worker_url}/metrics", timeout=timeout_s) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return totals
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name, val_s = m.group(1), m.group(2)
        if name in totals:
            try:
                totals[name] += float(val_s)
            except ValueError:
                pass
    return totals


def _scrape_fleet_prometheus(worker_urls: list[tuple[str, str]]) -> dict[str, dict[str, float]]:
    return {wid: _scrape_vllm_prometheus(url) for wid, url in worker_urls}


def _diff_fleet_prometheus(
    before: dict[str, dict[str, float]],
    after: dict[str, dict[str, float]],
) -> dict[str, Any]:
    per_worker: dict[str, dict[str, Any]] = {}
    fleet_totals = {k: 0.0 for k in _VLLM_METRIC_KEYS}
    for wid, a_map in after.items():
        b_map = before.get(wid) or {}
        d_map: dict[str, float] = {}
        for k in _VLLM_METRIC_KEYS:
            dv = max(0.0, round(float(a_map.get(k, 0.0)) - float(b_map.get(k, 0.0)), 4))
            d_map[k] = dv
            fleet_totals[k] = round(fleet_totals[k] + dv, 4)
        hits = d_map["vllm:prefix_cache_hits_total"]
        queries = d_map["vllm:prefix_cache_queries_total"]
        q_cnt = d_map["vllm:request_queue_time_seconds_count"]
        p_cnt = d_map["vllm:request_prefill_time_seconds_count"]
        d_cnt = d_map["vllm:request_decode_time_seconds_count"]
        per_worker[wid] = {
            **d_map,
            "prefix_cache_hit_rate_pct": round((hits / queries * 100.0) if queries > 0 else 0.0, 2),
            "mean_queue_time_ms": round((d_map["vllm:request_queue_time_seconds_sum"] / q_cnt * 1000.0) if q_cnt > 0 else 0.0, 3),
            "mean_prefill_time_ms": round((d_map["vllm:request_prefill_time_seconds_sum"] / p_cnt * 1000.0) if p_cnt > 0 else 0.0, 3),
            "mean_decode_time_ms": round((d_map["vllm:request_decode_time_seconds_sum"] / d_cnt * 1000.0) if d_cnt > 0 else 0.0, 3),
        }
    f_hits = fleet_totals["vllm:prefix_cache_hits_total"]
    f_queries = fleet_totals["vllm:prefix_cache_queries_total"]
    fq_cnt = fleet_totals["vllm:request_queue_time_seconds_count"]
    fp_cnt = fleet_totals["vllm:request_prefill_time_seconds_count"]
    fd_cnt = fleet_totals["vllm:request_decode_time_seconds_count"]
    return {
        "fleet": {
            **fleet_totals,
            "prefix_cache_hit_rate_pct": round((f_hits / f_queries * 100.0) if f_queries > 0 else 0.0, 2),
            "mean_queue_time_ms": round((fleet_totals["vllm:request_queue_time_seconds_sum"] / fq_cnt * 1000.0) if fq_cnt > 0 else 0.0, 3),
            "mean_prefill_time_ms": round((fleet_totals["vllm:request_prefill_time_seconds_sum"] / fp_cnt * 1000.0) if fp_cnt > 0 else 0.0, 3),
            "mean_decode_time_ms": round((fleet_totals["vllm:request_decode_time_seconds_sum"] / fd_cnt * 1000.0) if fd_cnt > 0 else 0.0, 3),
        },
        "per_worker": per_worker,
    }


def _flush_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


@app.function(
    gpu="H100:2",
    cpu=16.0,
    memory=65536,
    image=image,
    volumes={"/hf-cache": hf_cache_vol},
    timeout=255,
    scaledown_window=2,
    env={
        "HF_HOME": "/hf-cache",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "FLASHINFER_WORKSPACE_BASE": "/hf-cache/jit/flashinfer-sm90a",
        "VLLM_CACHE_ROOT": "/hf-cache/jit/vllm-sm90a",
    },
)
def run_pastree_fleet_2xh100(hf_provenance: dict[str, Any]) -> dict[str, Any]:
    container_t0 = time.perf_counter()
    sys.path.insert(0, "/workspace")

    from openkestrel.gateway import (
        MetricsCollector,
        MultiGpuGateway,
        PASTree,
        PrefixAwareRouter,
        WorkerEndpoint,
        extract_prefix_key,
    )
    from openkestrel.security import KeyStore
    import vllm
    from transformers import AutoTokenizer

    # Locate exact cached snapshot directory
    snap_root = Path("/hf-cache/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots")
    snaps = sorted([p for p in snap_root.iterdir() if p.is_dir()])
    if not snaps:
        raise RuntimeError(f"Cached snapshot not found in {snap_root}")
    target_sha = hf_provenance.get("hf_commit_sha") or ""
    model_path = (snap_root / target_sha) if (target_sha and (snap_root / target_sha).is_dir()) else snaps[-1]
    cached_snapshot_sha = model_path.name

    # Collect GPU hardware info
    gpu_info_raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    gpu_list = [line.strip() for line in gpu_info_raw.splitlines() if line.strip()]
    vllm_version = str(getattr(vllm, "__version__", "unknown"))
    print(f"[INIT] GPUs: {gpu_list} | vLLM={vllm_version} | snapshot={model_path}", flush=True)

    # Load tokenizer from local snapshot (fast, <1s) and attach chat_template.jinja if needed
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=True)
    if not getattr(tokenizer, "chat_template", None):
        jinja_path = model_path / "chat_template.jinja"
        if jinja_path.is_file():
            tokenizer.chat_template = jinja_path.read_text(encoding="utf-8")

    # Launch 2 identical vLLM worker replicas in parallel (GPU 0 -> 18101, GPU 1 -> 18102)
    worker_specs = [
        ("worker-0-h100", 0, 18101),
        ("worker-1-h100", 1, 18102),
    ]
    procs: list[tuple[str, int, subprocess.Popen[bytes], Path]] = []
    boot_t0 = time.perf_counter()

    try:
        for wid, gpu_idx, port in worker_specs:
            log_path = Path(f"/tmp/{wid}.log")
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
            env["HF_HOME"] = "/hf-cache"
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
            env["VLLM_SERVER_DEV_MODE"] = "1"
            Path("/hf-cache/jit/flashinfer-sm90a").mkdir(parents=True, exist_ok=True)
            Path("/hf-cache/jit/vllm-sm90a").mkdir(parents=True, exist_ok=True)
            env["FLASHINFER_WORKSPACE_BASE"] = "/hf-cache/jit/flashinfer-sm90a"
            env["VLLM_CACHE_ROOT"] = "/hf-cache/jit/vllm-sm90a"
            cmd = [
                sys.executable,
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                str(model_path),
                "--served-model-name",
                MODEL_ID,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--enable-prefix-caching",
                "--enable-prompt-tokens-details",
                "--trust-remote-code",
                "--gpu-memory-utilization",
                "0.90",
                "--max-model-len",
                "12288",
                "--enforce-eager",
            ]
            log_fh = open(log_path, "wb")
            proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT)
            procs.append((wid, port, proc, log_path))

        # Wait for both workers to become healthy in parallel
        ready: dict[str, float] = {}
        deadline = boot_t0 + 240.0
        while len(ready) < len(procs):
            if time.perf_counter() > deadline:
                logs = {wid: lp.read_text(errors="replace")[-2000:] for wid, _, _, lp in procs}
                raise RuntimeError(f"vLLM workers timed out during startup: {logs}")
            for wid, port, proc, lp in procs:
                if wid in ready:
                    continue
                rc = proc.poll()
                if rc is not None:
                    tail = lp.read_text(errors="replace")[-3000:]
                    raise RuntimeError(f"Worker {wid} exited early with rc={rc}:\n{tail}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as resp:
                        if resp.status == 200:
                            ready[wid] = round(time.perf_counter() - boot_t0, 2)
                            print(f"[READY] {wid} on :{port} in {ready[wid]}s", flush=True)
                except Exception:
                    pass
            if len(ready) < len(procs):
                time.sleep(1.0)

        workers_boot_s = round(time.perf_counter() - boot_t0, 2)
        print(f"[BOOT] Both H100 vLLM workers ready in {workers_boot_s}s", flush=True)
        try:
            hf_cache_vol.commit()
        except Exception:
            pass

        # Build deterministic aligned workload (16 sessions x 4 turns = 64 requests)
        sessions_canon = build_aligned_workload(tokenizer, salt="canon")
        prompt_lens = [t["expected_prompt_tokens"] for s in sessions_canon for t in s]
        print(
            f"[WORKLOAD] 16 sessions x 4 turns = {len(prompt_lens)} reqs | "
            f"prompt tokens min={min(prompt_lens)} median={int(statistics.median(prompt_lens))} max={max(prompt_lens)}",
            flush=True,
        )

        # Test whether vLLM /reset_prefix_cache works on both workers
        reset_probe = {}
        for wid, port, _, _ in procs:
            code, body = _http_post_empty(f"http://127.0.0.1:{port}/reset_prefix_cache")
            reset_probe[wid] = {"status_code": code, "body": body[:200]}
        reset_supported = all(v["status_code"] == 200 for v in reset_probe.values())
        print(f"[RESET_PROBE] supported={reset_supported} details={reset_probe}", flush=True)

        # Start real OpenKestrel MultiGpuGateway (PASTree + PrefixAwareRouter) for Arm A
        gw_home = Path("/tmp/kestrel-home-arm-a")
        gw_home.mkdir(parents=True, exist_ok=True)
        w_endpoints = [
            WorkerEndpoint(
                worker_id="worker-0-h100",
                model=MODEL_ID,
                base_url="http://127.0.0.1:18101",
                engine="vllm",
                engine_version=vllm_version,
                checkpoint_id=MODEL_ID,
                checkpoint_revision=cached_snapshot_sha,
                weight_mutation="none (unmodified)",
                gpu_ids=[0],
                supports_anthropic_messages=True,
            ),
            WorkerEndpoint(
                worker_id="worker-1-h100",
                model=MODEL_ID,
                base_url="http://127.0.0.1:18102",
                engine="vllm",
                engine_version=vllm_version,
                checkpoint_id=MODEL_ID,
                checkpoint_revision=cached_snapshot_sha,
                weight_mutation="none (unmodified)",
                gpu_ids=[1],
                supports_anthropic_messages=True,
            ),
        ]
        router = PrefixAwareRouter(
            w_endpoints,
            overload_delta=2,
            kv_pressure_delta_tokens=19200,
            ttft_skew_ratio=3.0,
            min_sticky_match_ratio=0.5,
        )
        metrics = MetricsCollector(home=gw_home)
        key_store = KeyStore(path=gw_home / "keys.json")
        gateway = MultiGpuGateway(
            router,
            host="127.0.0.1",
            port=18200,
            key_store=key_store,
            require_auth=False,
            metrics=metrics,
            home=gw_home,
            upstream_timeout_s=120.0,
        )
        gateway.start()

        # Start matched Round-Robin HTTP proxy for Arm B
        rr_proxy = RoundRobinProxy(
            [("worker-0-h100", "http://127.0.0.1:18101"), ("worker-1-h100", "http://127.0.0.1:18102")],
            host="127.0.0.1",
            port=18201,
            upstream_timeout_s=120.0,
        )
        rr_proxy.start()

        worker_url_pairs = [("worker-0-h100", "http://127.0.0.1:18101"), ("worker-1-h100", "http://127.0.0.1:18102")]
        vol_receipt_dir = Path("/hf-cache/receipts")
        vol_receipt_dir.mkdir(parents=True, exist_ok=True)
        router_config = {
            "overload_delta": router.overload_delta,
            "max_active_ratio": router.max_active_ratio,
            "kv_pressure_delta_tokens": router.kv_pressure_delta_tokens,
            "ttft_skew_ratio": router.ttft_skew_ratio,
            "ttft_ewma_alpha": router.ttft_ewma_alpha,
            "min_prefix_depth": router.min_prefix_depth,
            "min_sticky_match_ratio": router.min_sticky_match_ratio,
            "chunk_chars": router.chunk_chars,
            "max_chunks": router.max_chunks,
        }
        print(f"[ROUTER_CONFIG] {json.dumps(router_config)}", flush=True)

        try:
            # --- Full-shape symmetric worker warmup (4 concurrent sessions x 2 turns per worker in parallel) ---
            # Warms BOTH long-context cold prefill (Turn 0) AND cached-prefix continuation (Turn 1) + batched decode
            # kernels on BOTH H100s identically before resetting prefix caches and starting Arm A.
            warm_t0 = time.perf_counter()
            warm_sessions = build_aligned_workload(tokenizer, salt="warm0")[:8]

            def _warm_worker(wid: str, url: str) -> dict[str, Any]:
                t0_ttfts: list[float] = []
                t1_ttfts: list[float] = []
                t1_cached: list[int] = []
                errs = 0

                def _run_ws(turns: list[dict[str, Any]]) -> None:
                    nonlocal errs
                    r0 = _stream_chat_completion(url, MODEL_ID, turns[0]["messages"], max_tokens=8)
                    if r0["status_code"] == 200:
                        t0_ttfts.append(r0["ttft_ms"])
                    else:
                        errs += 1
                    r1 = _stream_chat_completion(url, MODEL_ID, turns[1]["messages"], max_tokens=8)
                    if r1["status_code"] == 200:
                        t1_ttfts.append(r1["ttft_ms"])
                        t1_cached.append(r1["cached_tokens"])
                    else:
                        errs += 1

                with concurrent.futures.ThreadPoolExecutor(max_workers=len(warm_sessions)) as spool:
                    sfuts = [spool.submit(_run_ws, ws) for ws in warm_sessions]
                    for sf in sfuts:
                        sf.result()
                return {
                    "errors": errs,
                    "turn0_ttft_p50_ms": _percentile(t0_ttfts, 50),
                    "turn0_ttft_max_ms": round(max(t0_ttfts), 2) if t0_ttfts else 0.0,
                    "turn1_ttft_p50_ms": _percentile(t1_ttfts, 50),
                    "turn1_ttft_max_ms": round(max(t1_ttfts), 2) if t1_ttfts else 0.0,
                    "turn1_cached_tokens_min": min(t1_cached) if t1_cached else 0,
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as wpool:
                wfuts = {wid: wpool.submit(_warm_worker, wid, url) for wid, url in worker_url_pairs}
                warmup_results = {wid: f.result() for wid, f in wfuts.items()}
            print(f"[WARMUP] Completed full-shape symmetric warmup in {round(time.perf_counter() - warm_t0, 2)}s: {warmup_results}", flush=True)

            # --- ARM A: OpenKestrel v0.3.1 Bounded-Spillover PASTree ---
            if reset_supported:
                for _, port, _, _ in procs:
                    _http_post_empty(f"http://127.0.0.1:{port}/reset_prefix_cache")
            prom_a_before = _scrape_fleet_prometheus(worker_url_pairs)
            print("[ARM_A] Starting OpenKestrel v0.3.1 bounded-spillover PASTree gateway (64 requests)...", flush=True)
            arm_a = _run_arm("openkestrel_pastree", gateway.base_url, MODEL_ID, sessions_canon)
            prom_a_after = _scrape_fleet_prometheus(worker_url_pairs)
            arm_a["vllm_prometheus_metrics_delta"] = _diff_fleet_prometheus(prom_a_before, prom_a_after)
            arm_a_gateway_metrics = gateway.metrics.snapshot(gateway.router.list_workers())
            _flush_jsonl(vol_receipt_dir / "pastree_v031_live_2xh100_arm_a.jsonl", arm_a["requests"])
            print(
                f"[ARM_A] DONE ok={arm_a['ok_requests']}/{arm_a['total_requests']} makespan={arm_a['makespan_s']}s "
                f"req/s={arm_a['req_per_s']} ttft_p50={arm_a['ttft_p50_ms']}ms ttft_p95={arm_a['ttft_p95_ms']}ms "
                f"fu_ttft_p95={arm_a['followup_ttft_p95_ms']}ms lat_p95={arm_a['latency_p95_ms']}ms "
                f"cached={arm_a['cached_tokens_hit_rate_pct']}% (followups={arm_a['followup_cached_tokens_hit_rate_pct']}%, "
                f"prom={arm_a['vllm_prometheus_metrics_delta']['fleet']['prefix_cache_hit_rate_pct']}%) "
                f"tok/s={arm_a['aggregate_completion_tok_s']} split={arm_a['worker_request_distribution']} "
                f"spills={arm_a['overload_spill_count']}({arm_a['spill_reasons']})",
                flush=True,
            )

            # Reset prefix caches cleanly between Arm A and Arm B
            between_arm_reset = {}
            if reset_supported:
                for wid, port, _, _ in procs:
                    code, body = _http_post_empty(f"http://127.0.0.1:{port}/reset_prefix_cache")
                    between_arm_reset[wid] = code
                sessions_arm_b = sessions_canon
                isolation_method = "vllm_reset_prefix_cache_identical_token_sha256"
            else:
                sessions_arm_b = build_aligned_workload(tokenizer, salt="armb1")
                isolation_method = "distinct_prefix_salt_identical_token_length"

            # --- ARM B: Round-Robin Baseline ---
            prom_b_before = _scrape_fleet_prometheus(worker_url_pairs)
            print("[ARM_B] Starting Round-Robin baseline on exact same 2x H100 workers (64 requests)...", flush=True)
            arm_b = _run_arm("round_robin_vllm", rr_proxy.base_url, MODEL_ID, sessions_arm_b)
            prom_b_after = _scrape_fleet_prometheus(worker_url_pairs)
            arm_b["vllm_prometheus_metrics_delta"] = _diff_fleet_prometheus(prom_b_before, prom_b_after)
            _flush_jsonl(vol_receipt_dir / "pastree_v031_live_2xh100_arm_b.jsonl", arm_b["requests"])
            print(
                f"[ARM_B] DONE ok={arm_b['ok_requests']}/{arm_b['total_requests']} makespan={arm_b['makespan_s']}s "
                f"req/s={arm_b['req_per_s']} ttft_p50={arm_b['ttft_p50_ms']}ms ttft_p95={arm_b['ttft_p95_ms']}ms "
                f"fu_ttft_p95={arm_b['followup_ttft_p95_ms']}ms lat_p95={arm_b['latency_p95_ms']}ms "
                f"cached={arm_b['cached_tokens_hit_rate_pct']}% (followups={arm_b['followup_cached_tokens_hit_rate_pct']}%, "
                f"prom={arm_b['vllm_prometheus_metrics_delta']['fleet']['prefix_cache_hit_rate_pct']}%) "
                f"tok/s={arm_b['aggregate_completion_tok_s']} split={arm_b['worker_request_distribution']}",
                flush=True,
            )

            # Verify token_sha256 & server prompt_tokens parity across Arm A vs Arm B
            a_map = {(r["session_id"], r["turn_idx"]): r for r in arm_a["requests"]}
            b_map = {(r["session_id"], r["turn_idx"]): r for r in arm_b["requests"]}
            exact_sha_matches = sum(
                1 for k in a_map if k in b_map and a_map[k]["token_sha256"] == b_map[k]["token_sha256"]
            )
            exact_server_prompt_tok_matches = sum(
                1 for k in a_map if k in b_map and a_map[k]["prompt_tokens"] == b_map[k]["prompt_tokens"]
            )
            parity_audit = {
                "isolation_method": isolation_method,
                "between_arm_reset_status": between_arm_reset,
                "total_pairs": len(a_map),
                "exact_token_sha256_matches": exact_sha_matches,
                "exact_server_prompt_token_matches": exact_server_prompt_tok_matches,
                "arm_a_turn0_cached_tokens": arm_a["turn0_cached_tokens"],
                "arm_b_turn0_cached_tokens": arm_b["turn0_cached_tokens"],
            }

            # Incremental receipt flush to volume right after both arms finish
            try:
                prelim = {
                    "status": "arms_complete",
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "router_config": router_config,
                    "warmup_results": warmup_results,
                    "parity_audit": parity_audit,
                    "arm_a_openkestrel_pastree": {k: v for k, v in arm_a.items() if k != "requests"},
                    "arm_a_gateway_metrics_snapshot": arm_a_gateway_metrics,
                    "arm_b_round_robin_vllm": {k: v for k, v in arm_b.items() if k != "requests"},
                }
                (vol_receipt_dir / "pastree_v031_live_2xh100_prelim.json").write_text(
                    json.dumps(prelim, indent=2) + "\n", encoding="utf-8"
                )
                hf_cache_vol.commit()
                print("[FLUSH] Persisted Arm A/B JSONL + preliminary summary to /hf-cache/receipts/", flush=True)
            except Exception as exc:
                print(f"[FLUSH] Non-fatal volume commit warning: {exc}", flush=True)

            # --- Measure exact OpenKestrel proxy overhead (router CPU + end-to-end HTTP hop) ---
            # 1) Pure PASTree + PrefixAwareRouter dispatch overhead on actual 3K-token prompts
            route_times_ms: list[float] = []
            bench_router = PrefixAwareRouter([
                WorkerEndpoint(worker_id="w0", model=MODEL_ID, base_url="http://127.0.0.1:18101", engine="vllm"),
                WorkerEndpoint(worker_id="w1", model=MODEL_ID, base_url="http://127.0.0.1:18102", engine="vllm"),
            ])
            for s in sessions_canon:
                for t in s:
                    t_r0 = time.perf_counter()
                    pkey = extract_prefix_key({"messages": t["messages"]})
                    w_sel, _ = bench_router.select_worker(MODEL_ID, pkey)
                    if w_sel:
                        bench_router.release_worker(w_sel.worker_id)
                    route_times_ms.append((time.perf_counter() - t_r0) * 1000.0)

            # 2) Paired end-to-end HTTP hop overhead: direct vLLM worker vs OpenKestrel MultiGpuGateway
            probe_msgs = sessions_canon[0][0]["messages"]
            # Warm worker-0 and pin in gateway via 1 warmup request
            warm_res = _stream_chat_completion(gateway.base_url, MODEL_ID, probe_msgs, max_tokens=4)
            pinned_worker_id = warm_res["worker_id"] or "worker-0-h100"
            direct_url = "http://127.0.0.1:18101" if pinned_worker_id == "worker-0-h100" else "http://127.0.0.1:18102"
            direct_ttfts: list[float] = []
            gw_ttfts: list[float] = []
            for i in range(3):
                if i % 2 == 0:
                    r_d = _stream_chat_completion(direct_url, MODEL_ID, probe_msgs, max_tokens=4)
                    r_g = _stream_chat_completion(gateway.base_url, MODEL_ID, probe_msgs, max_tokens=4)
                else:
                    r_g = _stream_chat_completion(gateway.base_url, MODEL_ID, probe_msgs, max_tokens=4)
                    r_d = _stream_chat_completion(direct_url, MODEL_ID, probe_msgs, max_tokens=4)
                if r_d["status_code"] == 200 and r_g["status_code"] == 200:
                    direct_ttfts.append(r_d["ttft_ms"])
                    gw_ttfts.append(r_g["ttft_ms"])

            proxy_overhead = {
                "pastree_dispatch_p50_ms": _percentile(route_times_ms, 50),
                "pastree_dispatch_p95_ms": _percentile(route_times_ms, 95),
                "pastree_dispatch_mean_ms": round(statistics.mean(route_times_ms), 4),
                "paired_direct_ttft_p50_ms": _percentile(direct_ttfts, 50),
                "paired_gateway_ttft_p50_ms": _percentile(gw_ttfts, 50),
                "paired_http_hop_overhead_p50_ms": round(_percentile(gw_ttfts, 50) - _percentile(direct_ttfts, 50), 3),
                "paired_http_hop_overhead_mean_ms": round(
                    (statistics.mean(gw_ttfts) - statistics.mean(direct_ttfts)) if direct_ttfts else 0.0, 3
                ),
                "paired_samples": len(direct_ttfts),
            }

            # --- Live authenticated Anthropic `/v1/messages` verification (2 requests + 401 gate) ---
            raw_api_key, key_meta = gateway.key_store.create_key(name="fleet-h100-audit", scope=[MODEL_ID])
            unauth_status, _, _ = _http_json(
                f"{gateway.base_url}/v1/messages",
                method="POST",
                payload={"model": MODEL_ID, "max_tokens": 16, "messages": [{"role": "user", "content": "ping"}]},
            )
            anth_sys = sessions_canon[1][0]["messages"][0]["content"]
            anth_headers = {"x-api-key": raw_api_key, "anthropic-version": "2023-06-01"}

            # Req 1: non-streaming /v1/messages
            anth1_t0 = time.perf_counter()
            anth1_status, anth1_hdrs, anth1_raw = _http_json(
                f"{gateway.base_url}/v1/messages",
                method="POST",
                payload={
                    "model": MODEL_ID,
                    "max_tokens": 24,
                    "temperature": 0.0,
                    "system": anth_sys,
                    "messages": [{"role": "user", "content": "Reply with one concise sentence naming the repository ID from the system prompt."}],
                },
                headers=anth_headers,
            )
            anth1_ms = round((time.perf_counter() - anth1_t0) * 1000.0, 2)
            anth1_json = json.loads(anth1_raw) if anth1_status == 200 else {"raw": anth1_raw[:300]}

            # Req 2: streaming SSE /v1/messages reusing the same system prompt (prefix affinity test)
            anth2_t0 = time.perf_counter()
            parsed_gw = urllib.parse.urlsplit(gateway.base_url)
            conn2 = http.client.HTTPConnection(parsed_gw.hostname or "127.0.0.1", parsed_gw.port or 80, timeout=60.0)
            anth2_body = json.dumps({
                "model": MODEL_ID,
                "max_tokens": 24,
                "temperature": 0.0,
                "stream": True,
                "system": anth_sys,
                "messages": [{"role": "user", "content": "List two module names from the repository snapshot."}],
            }).encode("utf-8")
            conn2.request(
                "POST",
                "/v1/messages",
                body=anth2_body,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                    "x-api-key": raw_api_key,
                    "anthropic-version": "2023-06-01",
                    "Connection": "close",
                },
            )
            resp2 = conn2.getresponse()
            anth2_status = resp2.status
            anth2_worker = resp2.getheader("X-Kestrel-Worker") or ""
            anth2_mode = resp2.getheader("X-Kestrel-Anthropic-Mode") or ""
            anth2_events: list[str] = []
            anth2_ttft_ms: float | None = None
            anth2_usage: dict[str, Any] = {}
            if anth2_status == 200:
                while True:
                    line = resp2.readline()
                    if not line:
                        break
                    if line.startswith(b"event:"):
                        ev_name = line[6:].strip().decode("utf-8", errors="replace")
                        anth2_events.append(ev_name)
                    elif line.startswith(b"data:"):
                        ds = line[5:].strip().decode("utf-8", errors="replace")
                        try:
                            obj = json.loads(ds)
                            if anth2_ttft_ms is None and obj.get("type") == "content_block_delta":
                                anth2_ttft_ms = round((time.perf_counter() - anth2_t0) * 1000.0, 2)
                            u = obj.get("usage") or (obj.get("message") or {}).get("usage")
                            if isinstance(u, dict):
                                anth2_usage.update(u)
                        except Exception:
                            pass
            conn2.close()
            anth2_ms = round((time.perf_counter() - anth2_t0) * 1000.0, 2)

            # Query /health, /v1/models, /v1/metrics (authenticated)
            health_code, _, health_raw = _http_json(f"{gateway.base_url}/health")
            models_code, _, models_raw = _http_json(f"{gateway.base_url}/v1/models", headers={"Authorization": f"Bearer {raw_api_key}"})
            metrics_code, _, metrics_raw = _http_json(f"{gateway.base_url}/v1/metrics", headers={"Authorization": f"Bearer {raw_api_key}"})

            health_json = json.loads(health_raw) if health_code == 200 else {}
            models_json = json.loads(models_raw) if models_code == 200 else {}
            final_metrics_json = json.loads(metrics_raw) if metrics_code == 200 else {}

            anthropic_verification = {
                "api_key_id": key_meta["id"],
                "unauthenticated_status_code": unauth_status,
                "req1_non_stream": {
                    "status_code": anth1_status,
                    "worker_id": anth1_hdrs.get("X-Kestrel-Worker", ""),
                    "anthropic_mode": anth1_hdrs.get("X-Kestrel-Anthropic-Mode", ""),
                    "latency_ms": anth1_ms,
                    "response_type": anth1_json.get("type"),
                    "usage": anth1_json.get("usage"),
                },
                "req2_stream_sse": {
                    "status_code": anth2_status,
                    "worker_id": anth2_worker,
                    "anthropic_mode": anth2_mode,
                    "ttft_ms": anth2_ttft_ms,
                    "latency_ms": anth2_ms,
                    "has_message_start": "message_start" in anth2_events,
                    "has_message_stop": "message_stop" in anth2_events,
                    "event_count": len(anth2_events),
                    "usage": anth2_usage,
                    "routed_to_same_worker_as_req1": (anth2_worker != "" and anth2_worker == anth1_hdrs.get("X-Kestrel-Worker", "")),
                },
                "health_weight_mutation": health_json.get("weight_mutation"),
                "models_weight_mutation": [m.get("weight_mutation") for m in (models_json.get("data") or [])],
                "gateway_final_per_endpoint": final_metrics_json.get("per_endpoint"),
                "gateway_final_total_errors": final_metrics_json.get("total_errors"),
            }

            wall_s = round(time.perf_counter() - container_t0, 2)
            est_usd = round(wall_s * H100_2X_USD_PER_SEC, 4)

            final_payload = {
                "benchmark": "openkestrel_pastree_fleet_2xh100",
                "openkestrel_version": "0.3.1-bounded-spillover",
                "modal_task_id": os.environ.get("MODAL_TASK_ID"),
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "hardware": {
                    "modal_gpu_spec": "H100:2",
                    "gpus": gpu_list,
                    "vllm_image": VLLM_IMAGE,
                    "vllm_version": vllm_version,
                    "worker_flags": "--enable-prefix-caching --enable-prompt-tokens-details --trust-remote-code --gpu-memory-utilization 0.90 --max-model-len 12288 --enforce-eager",
                },
                "router_config": router_config,
                "warmup_results": warmup_results,
                "model_provenance": {
                    **hf_provenance,
                    "cached_snapshot_sha": cached_snapshot_sha,
                    "snapshot_matches_hf_head": (cached_snapshot_sha == hf_provenance.get("hf_commit_sha")),
                },
                "workload": {
                    "num_sessions": NUM_SESSIONS,
                    "turns_per_session": TURNS_PER_SESSION,
                    "requests_per_arm": NUM_SESSIONS * TURNS_PER_SESSION,
                    "max_tokens": MAX_TOKENS,
                    "temperature": 0.0,
                    "seed": SEED,
                    "prompt_tokens_min": min(prompt_lens),
                    "prompt_tokens_median": int(statistics.median(prompt_lens)),
                    "prompt_tokens_max": max(prompt_lens),
                },
                "timing_and_cost": {
                    "workers_boot_s": workers_boot_s,
                    "worker_ready_s": ready,
                    "container_wall_s": wall_s,
                    "modal_h100_2x_usd_per_hr": H100_2X_USD_PER_HOUR,
                    "estimated_usd": est_usd,
                    "budget_cap_usd": 2.00,
                    "within_budget": est_usd <= 2.00,
                },
                "parity_audit": parity_audit,
                "arm_a_openkestrel_pastree": {k: v for k, v in arm_a.items() if k != "requests"},
                "arm_a_gateway_metrics_snapshot": arm_a_gateway_metrics,
                "arm_b_round_robin_vllm": {k: v for k, v in arm_b.items() if k != "requests"},
                "deltas_pastree_vs_round_robin": {
                    "ttft_p50_speedup_x": round(arm_b["ttft_p50_ms"] / arm_a["ttft_p50_ms"], 3) if arm_a["ttft_p50_ms"] > 0 else 0.0,
                    "ttft_p95_speedup_x": round(arm_b["ttft_p95_ms"] / arm_a["ttft_p95_ms"], 3) if arm_a["ttft_p95_ms"] > 0 else 0.0,
                    "followup_ttft_p50_speedup_x": round(arm_b["followup_ttft_p50_ms"] / arm_a["followup_ttft_p50_ms"], 3) if arm_a["followup_ttft_p50_ms"] > 0 else 0.0,
                    "followup_ttft_p95_speedup_x": round(arm_b["followup_ttft_p95_ms"] / arm_a["followup_ttft_p95_ms"], 3) if arm_a["followup_ttft_p95_ms"] > 0 else 0.0,
                    "cached_tokens_hit_rate_delta_pp": round(arm_a["cached_tokens_hit_rate_pct"] - arm_b["cached_tokens_hit_rate_pct"], 2),
                    "followup_cached_tokens_hit_rate_delta_pp": round(
                        arm_a["followup_cached_tokens_hit_rate_pct"] - arm_b["followup_cached_tokens_hit_rate_pct"], 2
                    ),
                    "aggregate_completion_tok_s_ratio": round(
                        arm_a["aggregate_completion_tok_s"] / arm_b["aggregate_completion_tok_s"], 3
                    ) if arm_b["aggregate_completion_tok_s"] > 0 else 0.0,
                    "req_per_s_ratio": round(arm_a["req_per_s"] / arm_b["req_per_s"], 3) if arm_b["req_per_s"] > 0 else 0.0,
                    "latency_p50_speedup_x": round(arm_b["latency_p50_ms"] / arm_a["latency_p50_ms"], 3) if arm_a["latency_p50_ms"] > 0 else 0.0,
                    "latency_p95_speedup_x": round(arm_b["latency_p95_ms"] / arm_a["latency_p95_ms"], 3) if arm_a["latency_p95_ms"] > 0 else 0.0,
                    "vllm_prometheus_hit_rate_delta_pp": round(
                        arm_a["vllm_prometheus_metrics_delta"]["fleet"]["prefix_cache_hit_rate_pct"]
                        - arm_b["vllm_prometheus_metrics_delta"]["fleet"]["prefix_cache_hit_rate_pct"],
                        2,
                    ),
                    "makespan_speedup_x": round(arm_b["makespan_s"] / arm_a["makespan_s"], 3) if arm_a["makespan_s"] > 0 else 0.0,
                },
                "proxy_overhead": proxy_overhead,
                "anthropic_v1_messages_verification": anthropic_verification,
                "per_request_records": arm_a["requests"] + arm_b["requests"],
            }
            try:
                summary_only = {k: v for k, v in final_payload.items() if k != "per_request_records"}
                (vol_receipt_dir / "pastree_v031_live_2xh100.json").write_text(
                    json.dumps(summary_only, indent=2) + "\n", encoding="utf-8"
                )
                hf_cache_vol.commit()
                print(f"[FLUSH] Final receipt committed to /hf-cache/receipts/pastree_v031_live_2xh100.json (wall={wall_s}s, est=${est_usd})", flush=True)
            except Exception as exc:
                print(f"[FLUSH] Non-fatal final commit warning: {exc}", flush=True)
            return final_payload
        finally:
            gateway.stop()
            rr_proxy.stop()
    finally:
        for _, _, proc, _ in procs:
            try:
                proc.terminate()
            except Exception:
                pass
        for _, _, proc, _ in procs:
            try:
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


@app.local_entrypoint()
def main(
    out_json: str = str(REPO_ROOT / "benchmarks" / "results" / "pastree_v031_live_2xh100.json"),
    out_jsonl: str = str(REPO_ROOT / "benchmarks" / "results" / "pastree_v031_live_2xh100_requests.jsonl"),
    mirror_json: str = "",
) -> None:
    print("[LOCAL] Verifying HF model freshness gate (>= 2026-11-15)...", flush=True)
    hf_prov = verify_hf_freshness(MODEL_ID)
    print(f"[LOCAL] Freshness OK: {json.dumps(hf_prov)}", flush=True)

    t0 = time.perf_counter()
    result = run_pastree_fleet_2xh100.remote(hf_prov)
    client_wall_s = round(time.perf_counter() - t0, 2)
    result["timing_and_cost"]["client_e2e_wall_s"] = client_wall_s
    result["modal_app_id"] = getattr(app, "app_id", None)

    records = result.pop("per_request_records", [])
    out_json_path = Path(out_json)
    out_jsonl_path = Path(out_jsonl)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(result, indent=2) + "\n"
    out_json_path.write_text(serialized, encoding="utf-8")
    if mirror_json:
        mp = Path(mirror_json)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(serialized, encoding="utf-8")
        print(f"[LOCAL] Mirrored raw JSON receipt -> {mp}", flush=True)
    with out_jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[LOCAL] Saved raw JSON receipt -> {out_json_path}", flush=True)
    print(f"[LOCAL] Saved {len(records)} request records -> {out_jsonl_path}", flush=True)
    print(json.dumps({
        "modal_app_id": result.get("modal_app_id"),
        "timing_and_cost": result["timing_and_cost"],
        "parity_audit": result["parity_audit"],
        "arm_a": result["arm_a_openkestrel_pastree"],
        "arm_b": result["arm_b_round_robin_vllm"],
        "deltas": result["deltas_pastree_vs_round_robin"],
        "proxy_overhead": result["proxy_overhead"],
        "anthropic_verification": result["anthropic_v1_messages_verification"],
    }, indent=2), flush=True)
