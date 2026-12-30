"""Multi-model prefix-aware OpenAI + Anthropic gateway for OpenKestrel.

Permanent invariant: Zero Weight Mutation — the gateway routes to and proxies
unmodified upstream checkpoints without ever mutating or re-quantizing weights.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from openkestrel.security import KeyStore, kestrel_home


# ---------------------------------------------------------------------------
# Prefix-Aware Routing (Radix Prefix Tree)
# ---------------------------------------------------------------------------

@dataclass
class WorkerEndpoint:
    """Single backend inference worker managed by OpenKestrel."""

    worker_id: str
    model: str
    base_url: str
    engine: str
    engine_version: str = "unknown"
    checkpoint_id: str = ""
    checkpoint_revision: str = "main"
    weight_mutation: str = "none (unmodified)"
    gpu_ids: list[int] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    supports_anthropic_messages: bool = False
    healthy: bool = True
    active_requests: int = 0
    total_requests: int = 0
    restart_count: int = 0
    active_prompt_tokens: int = 0
    ewma_ttft_ms: float | None = None
    ttft_samples: int = 0

    def matches_model(self, requested: str | None) -> bool:
        if not requested:
            return True
        if requested == self.model or requested == self.checkpoint_id:
            return True
        if requested in self.aliases:
            return True
        if "/" in self.model and self.model.rsplit("/", 1)[-1] == requested:
            return True
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "model": self.model,
            "base_url": self.base_url,
            "engine": self.engine,
            "engine_version": self.engine_version,
            "checkpoint_id": self.checkpoint_id or self.model,
            "checkpoint_revision": self.checkpoint_revision,
            "weight_mutation": self.weight_mutation,
            "gpu_ids": list(self.gpu_ids),
            "aliases": list(self.aliases),
            "supports_anthropic_messages": self.supports_anthropic_messages,
            "healthy": self.healthy,
            "active_requests": self.active_requests,
            "total_requests": self.total_requests,
            "restart_count": self.restart_count,
            "active_prompt_tokens": self.active_prompt_tokens,
            "ewma_ttft_ms": round(self.ewma_ttft_ms, 3) if self.ewma_ttft_ms is not None else None,
            "ttft_samples": self.ttft_samples,
        }


class _RadixNode:
    __slots__ = ("children", "worker_id", "last_seen", "workers")

    def __init__(self) -> None:
        self.children: dict[str, _RadixNode] = {}
        self.worker_id: str | None = None
        self.last_seen: float = 0.0
        self.workers: dict[str, float] = {}


class PASTree:
    """Lightweight prefix-affinity radix tree mapping prompt chunks -> worker recency map."""

    def __init__(
        self,
        *,
        chunk_chars: int = 128,
        max_chunks: int = 128,
        min_prefix_depth: int = 1,
        max_workers_per_node: int = 16,
    ) -> None:
        self.chunk_chars = max(16, int(chunk_chars))
        self.max_chunks = max(4, int(max_chunks))
        self.min_prefix_depth = max(1, int(min_prefix_depth))
        self.max_workers_per_node = max(1, int(max_workers_per_node))
        self._root = _RadixNode()
        self._lock = threading.Lock()

    def _chunk_keys(self, prefix_text: str) -> list[str]:
        if not prefix_text:
            return []
        keys: list[str] = []
        n = min(len(prefix_text), self.chunk_chars * self.max_chunks)
        for i in range(0, n, self.chunk_chars):
            seg = prefix_text[i : i + self.chunk_chars]
            keys.append(hashlib.blake2b(seg.encode("utf-8", errors="ignore"), digest_size=8).hexdigest())
        return keys

    def record(
        self,
        prefix_text: str,
        worker_id: str,
        *,
        preserve_existing: bool = False,
        min_depth: int | None = None,
    ) -> None:
        keys = self._chunk_keys(prefix_text)
        if not keys:
            return
        effective_min_depth = max(1, int(min_depth)) if min_depth is not None else 1
        now = time.time()
        with self._lock:
            node = self._root
            for depth, k in enumerate(keys, start=1):
                nxt = node.children.get(k)
                if nxt is None:
                    nxt = _RadixNode()
                    node.children[k] = nxt
                node = nxt
                if depth < effective_min_depth:
                    continue
                node.workers[worker_id] = now
                if len(node.workers) > self.max_workers_per_node:
                    oldest_wid = min(node.workers, key=node.workers.__getitem__)
                    if oldest_wid != worker_id:
                        node.workers.pop(oldest_wid, None)
                if not preserve_existing or node.worker_id is None:
                    node.worker_id = worker_id
                    node.last_seen = now

    def match_candidates(
        self,
        prefix_text: str,
        allowed_workers: set[str],
        *,
        min_depth: int | None = None,
    ) -> tuple[list[str], int, int]:
        """Return (matched_worker_ids_most_recent_first, best_depth, total_chunks)."""
        keys = self._chunk_keys(prefix_text)
        total_chunks = len(keys)
        if not keys:
            return [], 0, 0
        effective_min_depth = (
            max(1, int(min_depth)) if min_depth is not None else self.min_prefix_depth
        )
        best_workers: list[str] = []
        best_depth = 0
        with self._lock:
            node = self._root
            for depth, k in enumerate(keys, start=1):
                nxt = node.children.get(k)
                if nxt is None:
                    break
                node = nxt
                if depth < effective_min_depth:
                    continue
                present = [wid for wid in node.workers if wid in allowed_workers]
                if present:
                    present.sort(key=lambda wid: node.workers[wid], reverse=True)
                    best_workers = present
                    best_depth = depth
        return best_workers, best_depth, total_chunks

    def match(self, prefix_text: str, allowed_workers: set[str]) -> tuple[str | None, int]:
        workers, depth, _ = self.match_candidates(prefix_text, allowed_workers)
        return (workers[0] if workers else None), depth


def extract_prefix_key(payload: Mapping[str, Any]) -> str:
    """Extract a canonical prefix string preserving exact role/message ordering."""
    parts: list[str] = []
    if "system" in payload and payload["system"] is not None:
        parts.append("sys:" + json.dumps(payload["system"], sort_keys=True, ensure_ascii=False))
    messages = payload.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role", ""))
            content = msg.get("content", "")
            if isinstance(content, str):
                parts.append(f"{role}:{content}")
            else:
                parts.append(f"{role}:{json.dumps(content, sort_keys=True, ensure_ascii=False)}")
    elif isinstance(payload.get("prompt"), str):
        parts.append("prompt:" + str(payload["prompt"]))
    return "\n".join(parts)


class PrefixAwareRouter:
    """Multi-model prefix-aware sticky router with bounded overload spillover."""

    def __init__(
        self,
        workers: Sequence[WorkerEndpoint] | None = None,
        *,
        overload_delta: int = 2,
        max_active_ratio: float | None = None,
        kv_pressure_delta_tokens: int = 6144,
        ttft_skew_ratio: float = 2.0,
        ttft_ewma_alpha: float = 0.25,
        min_prefix_depth: int = 1,
        min_sticky_match_ratio: float = 0.5,
        chunk_chars: int = 128,
        max_chunks: int = 128,
    ) -> None:
        self._lock = threading.Lock()
        self._workers: dict[str, WorkerEndpoint] = {}
        self._trees: dict[str, PASTree] = {}
        self._inflight_tokens: dict[str, deque[int]] = {}
        self.overload_delta = max(1, int(overload_delta))
        self.max_active_ratio = (
            float(max_active_ratio) if max_active_ratio is not None and float(max_active_ratio) > 0.0 else None
        )
        self.kv_pressure_delta_tokens = max(0, int(kv_pressure_delta_tokens))
        self.ttft_skew_ratio = max(0.0, float(ttft_skew_ratio))
        self.ttft_ewma_alpha = min(1.0, max(0.01, float(ttft_ewma_alpha)))
        self.min_prefix_depth = max(1, int(min_prefix_depth))
        self.min_sticky_match_ratio = min(1.0, max(0.0, float(min_sticky_match_ratio)))
        self.chunk_chars = max(16, int(chunk_chars))
        self.max_chunks = max(4, int(max_chunks))
        for w in workers or ():
            self.register_worker(w)

    def _new_tree(self) -> PASTree:
        return PASTree(
            chunk_chars=self.chunk_chars,
            max_chunks=self.max_chunks,
            min_prefix_depth=self.min_prefix_depth,
        )

    def register_worker(self, worker: WorkerEndpoint) -> None:
        with self._lock:
            self._workers[worker.worker_id] = worker
            self._inflight_tokens.setdefault(worker.worker_id, deque())
            self._trees.setdefault(worker.model, self._new_tree())

    def update_worker(
        self,
        worker_id: str,
        *,
        healthy: bool | None = None,
        base_url: str | None = None,
        supports_anthropic_messages: bool | None = None,
        restart_count: int | None = None,
    ) -> None:
        with self._lock:
            w = self._workers.get(worker_id)
            if w is None:
                return
            if healthy is not None:
                w.healthy = healthy
            if base_url is not None:
                w.base_url = base_url
            if supports_anthropic_messages is not None:
                w.supports_anthropic_messages = supports_anthropic_messages
            if restart_count is not None:
                w.restart_count = restart_count

    def list_workers(self) -> list[WorkerEndpoint]:
        with self._lock:
            return list(self._workers.values())

    def list_models(self) -> list[dict[str, Any]]:
        seen: dict[str, WorkerEndpoint] = {}
        with self._lock:
            for w in self._workers.values():
                if w.model not in seen:
                    seen[w.model] = w
        now = int(time.time())
        return [
            {
                "id": w.model,
                "object": "model",
                "created": now,
                "owned_by": "openkestrel",
                "engine": w.engine,
                "checkpoint_revision": w.checkpoint_revision,
                "weight_mutation": w.weight_mutation,
            }
            for w in seen.values()
        ]

    @staticmethod
    def _load_key(w: WorkerEndpoint) -> tuple[int, int, int, float, str]:
        return (
            w.active_requests,
            w.active_prompt_tokens,
            w.total_requests,
            w.ewma_ttft_ms if w.ewma_ttft_ms is not None else 0.0,
            w.worker_id,
        )

    def _estimate_prompt_tokens(self, prefix_text: str, prompt_tokens: int | None) -> int:
        if prompt_tokens is not None:
            return max(0, int(prompt_tokens))
        if not prefix_text:
            return 0
        return max(1, len(prefix_text) // 4)

    def select_worker(
        self,
        model: str | None,
        prefix_text: str = "",
        *,
        prompt_tokens: int | None = None,
    ) -> tuple[WorkerEndpoint | None, dict[str, Any]]:
        est_tokens = self._estimate_prompt_tokens(prefix_text, prompt_tokens)
        with self._lock:
            candidates = [w for w in self._workers.values() if w.matches_model(model)]
            if not candidates and not model and self._workers:
                candidates = list(self._workers.values())
            healthy = [w for w in candidates if w.healthy]
            pool = healthy or candidates
            if not pool:
                return None, {"reason": "no_matching_model"}

            allowed_ids = {w.worker_id for w in pool}
            tree = self._trees.setdefault(pool[0].model, self._new_tree())
            matched_ids, depth, total_chunks = tree.match_candidates(prefix_text, allowed_ids)
            match_ratio = (depth / total_chunks) if total_chunks > 0 else 0.0

            chosen: WorkerEndpoint | None = None
            reason = "least_loaded"
            spill_reason: str | None = None
            sticky: WorkerEndpoint | None = None

            ewma_vals = [w.ewma_ttft_ms for w in pool if w.ewma_ttft_ms is not None and w.ewma_ttft_ms > 0.0]
            min_pool_ewma = min(ewma_vals) if ewma_vals else None

            def _is_ttft_skewed(w: WorkerEndpoint) -> bool:
                return (
                    self.ttft_skew_ratio > 0.0
                    and min_pool_ewma is not None
                    and w.ewma_ttft_ms is not None
                    and w.ewma_ttft_ms >= self.ttft_skew_ratio * min_pool_ewma
                )

            min_active = min(w.active_requests for w in pool)
            min_tokens = min(w.active_prompt_tokens for w in pool)

            def _candidate_key(w: WorkerEndpoint) -> tuple[int, int, int, int, float, str]:
                skew_pen = 1 if _is_ttft_skewed(w) else 0
                return (
                    w.active_requests,
                    skew_pen,
                    w.active_prompt_tokens,
                    w.total_requests,
                    w.ewma_ttft_ms if w.ewma_ttft_ms is not None else 0.0,
                    w.worker_id,
                )

            if matched_ids:
                matched_workers = [self._workers[wid] for wid in matched_ids if wid in self._workers]
                if matched_workers:
                    is_shallow = (
                        self.min_sticky_match_ratio > 0.0
                        and total_chunks > 0
                        and match_ratio < self.min_sticky_match_ratio
                    )
                    sticky = min(matched_workers, key=_candidate_key if is_shallow else self._load_key)
                    if len(pool) == 1:
                        chosen = sticky
                        reason = "prefix_affinity"
                    else:
                        if sticky.active_requests >= min_active + self.overload_delta:
                            spill_reason = "active_requests"
                        elif (
                            self.max_active_ratio is not None
                            and sticky.active_requests > min_active
                            and (sticky.active_requests + 1) > max(1, min_active) * self.max_active_ratio
                        ):
                            spill_reason = "active_ratio"
                        elif is_shallow and sticky.active_requests > min_active:
                            spill_reason = "shallow_prefix_load"
                        elif (
                            self.kv_pressure_delta_tokens > 0
                            and sticky.active_requests > 0
                            and (sticky.active_prompt_tokens - min_tokens) >= self.kv_pressure_delta_tokens
                        ):
                            spill_reason = "kv_pressure"
                        elif (
                            self.ttft_skew_ratio > 0.0
                            and sticky.active_requests > 0
                            and sticky.ewma_ttft_ms is not None
                        ):
                            faster_alts = [
                                w
                                for w in pool
                                if w.worker_id != sticky.worker_id
                                and w.ewma_ttft_ms is not None
                                and w.ewma_ttft_ms > 0.0
                                and w.active_requests <= sticky.active_requests
                                and sticky.ewma_ttft_ms >= self.ttft_skew_ratio * w.ewma_ttft_ms
                            ]
                            if faster_alts:
                                spill_reason = "ttft_skew"

                        if spill_reason is None:
                            chosen = sticky
                            reason = "prefix_affinity"
                        else:
                            reason = "overload_spill"

            if chosen is None:
                spill_pool = [w for w in pool if sticky is None or w.worker_id != sticky.worker_id]
                if not spill_pool:
                    spill_pool = list(pool)
                if spill_reason == "ttft_skew":
                    spill_pool.sort(
                        key=lambda w: (
                            w.active_requests,
                            w.ewma_ttft_ms if w.ewma_ttft_ms is not None else 0.0,
                            w.active_prompt_tokens,
                            w.total_requests,
                            w.worker_id,
                        )
                    )
                else:
                    spill_pool.sort(key=_candidate_key)
                chosen = spill_pool[0]

            chosen.active_requests += 1
            chosen.total_requests += 1
            chosen.active_prompt_tokens += est_tokens
            self._inflight_tokens.setdefault(chosen.worker_id, deque()).append(est_tokens)
            if prefix_text:
                tree.record(
                    prefix_text,
                    chosen.worker_id,
                    preserve_existing=(reason == "overload_spill"),
                )
            return chosen, {
                "reason": reason,
                "prefix_depth": depth,
                "worker_id": chosen.worker_id,
                "model": chosen.model,
                "spill_reason": spill_reason,
                "matched_workers": matched_ids,
                "prefix_match_ratio": round(match_ratio, 4),
            }

    def record_ttft_ms(self, worker_id: str, ttft_ms: float) -> None:
        try:
            val = float(ttft_ms)
        except (TypeError, ValueError):
            return
        if not math.isfinite(val) or val <= 0.0:
            return
        with self._lock:
            w = self._workers.get(worker_id)
            if w is None:
                return
            if w.ewma_ttft_ms is None:
                w.ewma_ttft_ms = val
            else:
                alpha = self.ttft_ewma_alpha
                w.ewma_ttft_ms = alpha * val + (1.0 - alpha) * w.ewma_ttft_ms
            w.ttft_samples += 1

    def release_worker(self, worker_id: str, *, prompt_tokens: int | None = None) -> None:
        with self._lock:
            w = self._workers.get(worker_id)
            if w is None:
                return
            if w.active_requests > 0:
                w.active_requests -= 1
            q = self._inflight_tokens.get(worker_id)
            if prompt_tokens is not None:
                tok = max(0, int(prompt_tokens))
                w.active_prompt_tokens = max(0, w.active_prompt_tokens - tok)
                if q:
                    try:
                        q.remove(tok)
                    except ValueError:
                        q.popleft()
            elif q:
                tok = q.popleft()
                w.active_prompt_tokens = max(0, w.active_prompt_tokens - tok)
            if w.active_requests == 0:
                w.active_prompt_tokens = 0
                if q is not None:
                    q.clear()


# ---------------------------------------------------------------------------
# Metrics Collector (Prometheus + JSON file for `kestrel metrics`)
# ---------------------------------------------------------------------------

def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 3)


class MetricsCollector:
    """Thread-safe request/token/prefix-cache/restart metrics collector."""

    def __init__(self, *, home: Path | None = None) -> None:
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.home = kestrel_home(home)
        self.metrics_path = self.home / "metrics.json"
        self.total_requests = 0
        self.total_errors = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0
        self.prefix_affinity_hits = 0
        self.overload_spills = 0
        self.worker_restarts = 0
        self._routing_reasons: dict[str, int] = {}
        self._spill_reasons: dict[str, int] = {}
        self._ttft_ms: list[float] = []
        self._latency_ms: list[float] = []
        self._per_model: dict[str, dict[str, Any]] = {}
        self._per_endpoint: dict[str, int] = {}

    def record_request(
        self,
        *,
        model: str,
        endpoint: str,
        status_code: int,
        latency_ms: float,
        ttft_ms: float | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        routing_reason: str = "",
        spill_reason: str | None = None,
    ) -> None:
        with self._lock:
            self.total_requests += 1
            if status_code >= 400:
                self.total_errors += 1
            self.prompt_tokens += max(0, int(prompt_tokens))
            self.completion_tokens += max(0, int(completion_tokens))
            self.cached_tokens += max(0, int(cached_tokens))
            if routing_reason:
                self._routing_reasons[routing_reason] = self._routing_reasons.get(routing_reason, 0) + 1
            if routing_reason == "prefix_affinity":
                self.prefix_affinity_hits += 1
            elif routing_reason == "overload_spill":
                self.overload_spills += 1
                skey = spill_reason or "unknown"
                self._spill_reasons[skey] = self._spill_reasons.get(skey, 0) + 1
            self._latency_ms.append(float(latency_ms))
            if len(self._latency_ms) > 2000:
                self._latency_ms = self._latency_ms[-2000:]
            if ttft_ms is not None:
                self._ttft_ms.append(float(ttft_ms))
                if len(self._ttft_ms) > 2000:
                    self._ttft_ms = self._ttft_ms[-2000:]
            self._per_endpoint[endpoint] = self._per_endpoint.get(endpoint, 0) + 1
            m = self._per_model.setdefault(
                model or "unknown",
                {
                    "requests": 0,
                    "errors": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                },
            )
            m["requests"] += 1
            if status_code >= 400:
                m["errors"] += 1
            m["prompt_tokens"] += max(0, int(prompt_tokens))
            m["completion_tokens"] += max(0, int(completion_tokens))
            m["cached_tokens"] += max(0, int(cached_tokens))
        self.flush()

    def record_worker_restart(self, worker_id: str) -> None:
        with self._lock:
            self.worker_restarts += 1
        self.flush()

    def snapshot(self, workers: Sequence[WorkerEndpoint] | None = None) -> dict[str, Any]:
        with self._lock:
            uptime = max(0.001, time.time() - self.started_at)
            cache_rate = (
                round(self.cached_tokens / self.prompt_tokens, 4)
                if self.prompt_tokens > 0
                else 0.0
            )
            tok_s = round(self.completion_tokens / uptime, 2)
            data: dict[str, Any] = {
                "uptime_s": round(uptime, 2),
                "total_requests": self.total_requests,
                "total_errors": self.total_errors,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cached_tokens": self.cached_tokens,
                "prefix_cache_hit_rate": cache_rate,
                "prefix_affinity_hits": self.prefix_affinity_hits,
                "overload_spills": self.overload_spills,
                "routing_reasons": dict(self._routing_reasons),
                "spill_reasons": dict(self._spill_reasons),
                "completion_tok_per_s": tok_s,
                "ttft_p50_ms": _percentile(self._ttft_ms, 50),
                "ttft_p95_ms": _percentile(self._ttft_ms, 95),
                "latency_p50_ms": _percentile(self._latency_ms, 50),
                "latency_p95_ms": _percentile(self._latency_ms, 95),
                "worker_restarts": self.worker_restarts,
                "per_endpoint": dict(self._per_endpoint),
                "per_model": {k: dict(v) for k, v in self._per_model.items()},
            }
        if workers is not None:
            data["workers"] = [w.to_dict() for w in workers]
        return data

    def flush(self, workers: Sequence[WorkerEndpoint] | None = None) -> None:
        try:
            self.home.mkdir(parents=True, exist_ok=True)
            tmp = self.metrics_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.snapshot(workers), indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.metrics_path)
        except OSError:
            pass

    def render_prometheus(self, workers: Sequence[WorkerEndpoint] | None = None) -> str:
        snap = self.snapshot(workers)
        lines = [
            "# HELP kestrel_requests_total Total API requests handled by OpenKestrel gateway",
            "# TYPE kestrel_requests_total counter",
            f"kestrel_requests_total {snap['total_requests']}",
            "# HELP kestrel_errors_total Total 4xx/5xx API responses",
            "# TYPE kestrel_errors_total counter",
            f"kestrel_errors_total {snap['total_errors']}",
            "# HELP kestrel_prompt_tokens_total Total prompt tokens processed",
            "# TYPE kestrel_prompt_tokens_total counter",
            f"kestrel_prompt_tokens_total {snap['prompt_tokens']}",
            "# HELP kestrel_completion_tokens_total Total completion tokens generated",
            "# TYPE kestrel_completion_tokens_total counter",
            f"kestrel_completion_tokens_total {snap['completion_tokens']}",
            "# HELP kestrel_cached_tokens_total Total prompt tokens served from KV prefix cache",
            "# TYPE kestrel_cached_tokens_total counter",
            f"kestrel_cached_tokens_total {snap['cached_tokens']}",
            "# HELP kestrel_prefix_cache_hit_rate Ratio of cached prompt tokens to total prompt tokens",
            "# TYPE kestrel_prefix_cache_hit_rate gauge",
            f"kestrel_prefix_cache_hit_rate {snap['prefix_cache_hit_rate']}",
            "# HELP kestrel_ttft_p50_ms Median time-to-first-token in milliseconds",
            "# TYPE kestrel_ttft_p50_ms gauge",
            f"kestrel_ttft_p50_ms {snap['ttft_p50_ms']}",
            "# HELP kestrel_worker_restarts_total Watchdog worker crash restarts",
            "# TYPE kestrel_worker_restarts_total counter",
            f"kestrel_worker_restarts_total {snap['worker_restarts']}",
            "# HELP kestrel_overload_spills_total Requests spilled by bounded-spillover guards",
            "# TYPE kestrel_overload_spills_total counter",
            f"kestrel_overload_spills_total {snap['overload_spills']}",
        ]
        for w in workers or ():
            lbl = f'worker="{w.worker_id}",model="{w.model}",engine="{w.engine}"'
            lines.append(f"kestrel_worker_healthy{{{lbl}}} {1 if w.healthy else 0}")
            lines.append(f"kestrel_worker_active_requests{{{lbl}}} {w.active_requests}")
            lines.append(f"kestrel_worker_active_prompt_tokens{{{lbl}}} {w.active_prompt_tokens}")
            if w.ewma_ttft_ms is not None:
                lines.append(f"kestrel_worker_ewma_ttft_ms{{{lbl}}} {round(w.ewma_ttft_ms, 3)}")
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Anthropic Messages API <-> OpenAI Chat Completions Translation
# Preserves exact message & system-role ordering so prefix caches never bust.
# ---------------------------------------------------------------------------

_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>\s*", re.DOTALL)


def _flatten_text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, Mapping) and blk.get("type") == "text":
                parts.append(str(blk.get("text", "")))
        return "\n".join(parts)
    return str(content) if content is not None else ""


def anthropic_to_openai_request(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Translate an Anthropic /v1/messages body to OpenAI /v1/chat/completions.

    CRITICAL PREFIX-CACHE INVARIANT:
    - Top-level `system` is emitted first in exact declared order.
    - Every item in `messages` keeps its exact relative position; we NEVER
      hoist or reorder later `system` blocks ahead of earlier turns.
    """
    oai_messages: list[dict[str, Any]] = []

    top_system = payload.get("system")
    if isinstance(top_system, str) and top_system:
        oai_messages.append({"role": "system", "content": top_system})
    elif isinstance(top_system, list):
        sys_text = _flatten_text_blocks(top_system)
        if sys_text:
            oai_messages.append({"role": "system", "content": sys_text})

    for msg in payload.get("messages") or ():
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")

        # Preserve in-conversation system messages at their exact index
        if role == "system":
            oai_messages.append({"role": "system", "content": _flatten_text_blocks(content)})
            continue

        if isinstance(content, str):
            oai_messages.append({"role": role, "content": content})
            continue

        if not isinstance(content, list):
            oai_messages.append({"role": role, "content": str(content)})
            continue

        # Multi-block Anthropic content (text, image, tool_use, tool_result, thinking)
        text_or_vision: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        reasoning_parts: list[str] = []

        for blk in content:
            if not isinstance(blk, Mapping):
                text_or_vision.append({"type": "text", "text": str(blk)})
                continue
            btype = blk.get("type")
            if btype == "text":
                text_or_vision.append({"type": "text", "text": str(blk.get("text", ""))})
            elif btype == "thinking":
                reasoning_parts.append(str(blk.get("thinking", "")))
            elif btype == "image":
                src = blk.get("source") or {}
                if isinstance(src, Mapping):
                    if src.get("type") == "base64":
                        media = src.get("media_type", "image/png")
                        data = src.get("data", "")
                        url = f"data:{media};base64,{data}"
                    else:
                        url = str(src.get("url", ""))
                    text_or_vision.append({"type": "image_url", "image_url": {"url": url}})
            elif btype == "tool_use":
                args_obj = blk.get("input", {})
                args_str = args_obj if isinstance(args_obj, str) else json.dumps(args_obj)
                tool_calls.append(
                    {
                        "id": str(blk.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {
                            "name": str(blk.get("name", "")),
                            "arguments": args_str,
                        },
                    }
                )
            elif btype == "tool_result":
                res_content = _flatten_text_blocks(blk.get("content", ""))
                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(blk.get("tool_use_id", "")),
                        "content": res_content,
                    }
                )

        if role == "assistant":
            out_msg: dict[str, Any] = {"role": "assistant"}
            if len(text_or_vision) == 1 and text_or_vision[0].get("type") == "text":
                out_msg["content"] = text_or_vision[0]["text"]
            elif text_or_vision:
                out_msg["content"] = text_or_vision
            else:
                out_msg["content"] = None if tool_calls else ""
            if tool_calls:
                out_msg["tool_calls"] = tool_calls
            if reasoning_parts:
                out_msg["reasoning_content"] = "\n".join(reasoning_parts)
            oai_messages.append(out_msg)
        else:
            # Emit tool results first if present in this user turn, then any user text/images
            for tr in tool_results:
                oai_messages.append(tr)
            if text_or_vision:
                if all(item.get("type") == "text" for item in text_or_vision):
                    joined = "\n".join(item["text"] for item in text_or_vision)
                    oai_messages.append({"role": role, "content": joined})
                else:
                    oai_messages.append({"role": role, "content": text_or_vision})

    oai: dict[str, Any] = {
        "model": payload.get("model", ""),
        "messages": oai_messages,
        "stream": bool(payload.get("stream", False)),
    }
    if "max_tokens" in payload and payload["max_tokens"] is not None:
        oai["max_tokens"] = int(payload["max_tokens"])
    if "temperature" in payload and payload["temperature"] is not None:
        oai["temperature"] = float(payload["temperature"])
    if "top_p" in payload and payload["top_p"] is not None:
        oai["top_p"] = float(payload["top_p"])
    if payload.get("stop_sequences"):
        oai["stop"] = list(payload["stop_sequences"])
    if oai["stream"]:
        oai["stream_options"] = {"include_usage": True}

    # Tools translation
    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        oai_tools = []
        for t in tools:
            if not isinstance(t, Mapping):
                continue
            oai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(t.get("name", "")),
                        "description": str(t.get("description", "")),
                        "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                    },
                }
            )
        if oai_tools:
            oai["tools"] = oai_tools

    tool_choice = payload.get("tool_choice")
    if isinstance(tool_choice, Mapping):
        tc_type = tool_choice.get("type")
        if tc_type == "auto":
            oai["tool_choice"] = "auto"
        elif tc_type == "any":
            oai["tool_choice"] = "required"
        elif tc_type == "none":
            oai["tool_choice"] = "none"
        elif tc_type == "tool" and tool_choice.get("name"):
            oai["tool_choice"] = {
                "type": "function",
                "function": {"name": str(tool_choice["name"])},
            }

    return oai


def _map_stop_reason(finish_reason: str | None, has_tool_use: bool) -> str:
    if has_tool_use or finish_reason == "tool_calls":
        return "tool_use"
    if finish_reason == "length":
        return "max_tokens"
    if finish_reason in ("stop", "eos", None):
        return "end_turn"
    return str(finish_reason)


def _extract_usage_counts(usage: Mapping[str, Any] | None) -> tuple[int, int, int]:
    if not isinstance(usage, Mapping):
        return 0, 0, 0
    prompt_t = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    comp_t = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    cached = int(usage.get("cache_read_input_tokens") or 0)
    details = usage.get("prompt_tokens_details")
    if isinstance(details, Mapping) and details.get("cached_tokens") is not None:
        cached = max(cached, int(details["cached_tokens"] or 0))
    return prompt_t, comp_t, cached


def openai_to_anthropic_response(
    oai_resp: Mapping[str, Any],
    *,
    requested_model: str,
) -> dict[str, Any]:
    """Translate an OpenAI /v1/chat/completions response into Anthropic /v1/messages JSON."""
    choices = oai_resp.get("choices") or []
    first = choices[0] if choices else {}
    message = first.get("message") if isinstance(first, Mapping) else {}
    if not isinstance(message, Mapping):
        message = {}

    content_blocks: list[dict[str, Any]] = []
    reasoning = message.get("reasoning_content")
    text = message.get("content") or ""

    if isinstance(reasoning, str) and reasoning:
        content_blocks.append({"type": "thinking", "thinking": reasoning})
    elif isinstance(text, str):
        m = _THINK_TAG_RE.match(text)
        if m:
            content_blocks.append({"type": "thinking", "thinking": m.group(1).strip()})
            text = text[m.end() :]

    if isinstance(text, str) and text:
        content_blocks.append({"type": "text", "text": text})

    tool_calls = message.get("tool_calls") or []
    has_tool_use = False
    for tc in tool_calls:
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                parsed_args = {"raw": raw_args}
        elif isinstance(raw_args, Mapping):
            parsed_args = dict(raw_args)
        else:
            parsed_args = {}
        content_blocks.append(
            {
                "type": "tool_use",
                "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                "name": str(fn.get("name", "")),
                "input": parsed_args,
            }
        )
        has_tool_use = True

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    prompt_t, comp_t, cached_t = _extract_usage_counts(oai_resp.get("usage"))
    usage_out: dict[str, Any] = {
        "input_tokens": prompt_t,
        "output_tokens": comp_t,
    }
    if cached_t > 0:
        usage_out["cache_read_input_tokens"] = cached_t

    msg_id = str(oai_resp.get("id") or f"msg_{uuid.uuid4().hex[:16]}")
    if not msg_id.startswith("msg_"):
        msg_id = f"msg_{msg_id}"

    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": str(oai_resp.get("model") or requested_model),
        "content": content_blocks,
        "stop_reason": _map_stop_reason(first.get("finish_reason"), has_tool_use),
        "stop_sequence": None,
        "usage": usage_out,
    }


def estimate_anthropic_input_tokens(payload: Mapping[str, Any]) -> int:
    """Fast deterministic token count estimate for /v1/messages/count_tokens."""
    chunks: list[str] = []
    if payload.get("system") is not None:
        chunks.append(_flatten_text_blocks(payload["system"]))
    for msg in payload.get("messages") or ():
        if isinstance(msg, Mapping):
            chunks.append(str(msg.get("role", "")))
            chunks.append(_flatten_text_blocks(msg.get("content", "")))
    if payload.get("tools"):
        chunks.append(json.dumps(payload["tools"]))
    total_chars = sum(len(c) for c in chunks)
    return max(1, (total_chars + 3) // 4)


def _format_sse(event: str, data: Mapping[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


# ---------------------------------------------------------------------------
# MultiGpuGateway HTTP/HTTPS Server
# ---------------------------------------------------------------------------

class _ThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class MultiGpuGateway:
    """Multi-model OpenAI + native Anthropic gateway with auth, prefix routing, and metrics."""

    def __init__(
        self,
        router: PrefixAwareRouter,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        key_store: KeyStore | None = None,
        require_auth: bool = False,
        metrics: MetricsCollector | None = None,
        tls_cert: str | Path | None = None,
        tls_key: str | Path | None = None,
        home: Path | None = None,
        upstream_timeout_s: float = 120.0,
    ) -> None:
        self.router = router
        self.host = host
        self.port = int(port)
        self.key_store = key_store or KeyStore(path=(kestrel_home(home) / "keys.json"))
        self.require_auth = require_auth
        self.metrics = metrics or MetricsCollector(home=home)
        self.tls_cert = Path(tls_cert) if tls_cert else None
        self.tls_key = Path(tls_key) if tls_key else None
        self.upstream_timeout_s = float(upstream_timeout_s)
        self.started_at = time.time()
        self._httpd: _ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def scheme(self) -> str:
        return "https" if (self.tls_cert and self.tls_key) else "http"

    @property
    def base_url(self) -> str:
        bind_host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        return f"{self.scheme}://{bind_host}:{self.port}"

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        gw = self

        class GatewayHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return  # Keep stdout clean; metrics & supervisor handle logging

            def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def _send_text(self, status: int, text: str, content_type: str = "text/plain; version=0.0.4") -> None:
                body = text.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def _send_api_error(self, status: int, message: str, *, anthropic: bool = False, err_type: str = "invalid_request_error") -> None:
                if anthropic:
                    self._send_json(status, {"type": "error", "error": {"type": err_type, "message": message}})
                else:
                    self._send_json(status, {"error": {"message": message, "type": err_type, "code": status}})

            def _extract_api_key(self) -> str | None:
                x_key = self.headers.get("x-api-key")
                if x_key:
                    return x_key.strip()
                auth = self.headers.get("Authorization") or ""
                if auth.lower().startswith("bearer "):
                    return auth[7:].strip()
                return None

            def _check_auth(self, *, model: str | None = None, anthropic: bool = False) -> bool:
                must_auth = gw.require_auth or gw.key_store.has_active_keys()
                if not must_auth:
                    return True
                token = self._extract_api_key()
                decision = gw.key_store.verify(token, model=model, require_auth=must_auth)
                if decision.allowed:
                    return True
                err_type = "rate_limit_error" if decision.status_code == 429 else "authentication_error"
                self._send_api_error(decision.status_code, decision.error or "Unauthorized", anthropic=anthropic, err_type=err_type)
                return False

            def _read_json_body(self, *, anthropic: bool = False) -> dict[str, Any] | None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8"))
                    if not isinstance(data, dict):
                        raise ValueError("JSON body must be an object")
                    return data
                except Exception as exc:
                    self._send_api_error(400, f"Invalid JSON body: {exc}", anthropic=anthropic)
                    return None

            def do_GET(self) -> None:
                path = urllib.parse.urlsplit(self.path).path
                if path in ("/health", "/healthz"):
                    workers = gw.router.list_workers()
                    healthy_cnt = sum(1 for w in workers if w.healthy)
                    self._send_json(
                        200,
                        {
                            "status": "ok" if (healthy_cnt > 0 or not workers) else "degraded",
                            "uptime_s": round(time.time() - gw.started_at, 2),
                            "weight_mutation": "none (unmodified)",
                            "models": [m["id"] for m in gw.router.list_models()],
                            "workers": [w.to_dict() for w in workers],
                        },
                    )
                    return

                if path == "/metrics":
                    text = gw.metrics.render_prometheus(gw.router.list_workers())
                    self._send_text(200, text)
                    return

                if path == "/v1/metrics":
                    if not self._check_auth():
                        return
                    self._send_json(200, gw.metrics.snapshot(gw.router.list_workers()))
                    return

                if path == "/v1/models":
                    if not self._check_auth():
                        return
                    self._send_json(200, {"object": "list", "data": gw.router.list_models()})
                    return

                self._send_api_error(404, f"Unknown endpoint: {path}")

            def do_POST(self) -> None:
                path = urllib.parse.urlsplit(self.path).path
                is_anthropic = path.startswith("/v1/messages")
                payload = self._read_json_body(anthropic=is_anthropic)
                if payload is None:
                    return
                if not self._check_auth(model=payload.get("model"), anthropic=is_anthropic):
                    return

                if path == "/v1/messages/count_tokens":
                    self._send_json(200, {"input_tokens": estimate_anthropic_input_tokens(payload)})
                    return

                if path in ("/v1/chat/completions", "/v1/completions"):
                    self._handle_openai_proxy(path, payload)
                    return

                if path == "/v1/messages":
                    self._handle_anthropic_messages(payload)
                    return

                self._send_api_error(404, f"Unknown endpoint: {path}", anthropic=is_anthropic)

            def _open_upstream(
                self,
                base_url: str,
                path: str,
                body_obj: Mapping[str, Any],
                extra_headers: Mapping[str, str] | None = None,
            ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
                parsed = urllib.parse.urlsplit(base_url)
                host = parsed.hostname or "127.0.0.1"
                port = parsed.port or (443 if parsed.scheme == "https" else 80)
                if parsed.scheme == "https":
                    conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port, timeout=gw.upstream_timeout_s)
                else:
                    conn = http.client.HTTPConnection(host, port, timeout=gw.upstream_timeout_s)
                headers = {
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                    "Connection": "close",
                }
                if extra_headers:
                    headers.update(extra_headers)
                raw_body = json.dumps(body_obj, ensure_ascii=False).encode("utf-8")
                conn.request("POST", path, body=raw_body, headers=headers)
                resp = conn.getresponse()
                return conn, resp

            def _handle_openai_proxy(self, path: str, payload: dict[str, Any]) -> None:
                t0 = time.perf_counter()
                prefix = extract_prefix_key(payload)
                est_prompt_tokens = max(1, len(prefix) // 4) if prefix else 0
                req_model = payload.get("model")
                worker, route_info = gw.router.select_worker(
                    req_model, prefix, prompt_tokens=est_prompt_tokens
                )
                if worker is None:
                    self._send_api_error(404, f"Model not loaded: {req_model}")
                    return

                upstream_payload = dict(payload)
                upstream_payload["model"] = worker.model
                is_stream = bool(upstream_payload.get("stream", False))
                status_code = 502
                prompt_t = comp_t = cached_t = 0
                ttft_ms: float | None = None
                conn: http.client.HTTPConnection | None = None
                try:
                    conn, resp = self._open_upstream(worker.base_url, path, upstream_payload)
                    status_code = resp.status
                    if is_stream and status_code == 200:
                        self.send_response(200)
                        self.send_header("Content-Type", resp.getheader("Content-Type") or "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.send_header("X-Kestrel-Worker", worker.worker_id)
                        if route_info.get("reason"):
                            self.send_header("X-Kestrel-Route-Reason", str(route_info["reason"]))
                        if route_info.get("spill_reason"):
                            self.send_header("X-Kestrel-Spill-Reason", str(route_info["spill_reason"]))
                        self.end_headers()
                        while True:
                            line = resp.readline()
                            if not line:
                                break
                            if ttft_ms is None and line.startswith(b"data:"):
                                ttft_ms = (time.perf_counter() - t0) * 1000.0
                            if line.startswith(b"data: {"):
                                try:
                                    chunk = json.loads(line[6:].decode("utf-8"))
                                    if isinstance(chunk, dict) and chunk.get("usage"):
                                        prompt_t, comp_t, cached_t = _extract_usage_counts(chunk["usage"])
                                except Exception:
                                    pass
                            self.wfile.write(line)
                            self.wfile.flush()
                    else:
                        raw = resp.read()
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                        if status_code == 200:
                            try:
                                parsed = json.loads(raw.decode("utf-8"))
                                if isinstance(parsed, dict):
                                    prompt_t, comp_t, cached_t = _extract_usage_counts(parsed.get("usage"))
                            except Exception:
                                pass
                        self.send_response(status_code)
                        self.send_header("Content-Type", resp.getheader("Content-Type") or "application/json")
                        self.send_header("Content-Length", str(len(raw)))
                        self.send_header("X-Kestrel-Worker", worker.worker_id)
                        if route_info.get("reason"):
                            self.send_header("X-Kestrel-Route-Reason", str(route_info["reason"]))
                        if route_info.get("spill_reason"):
                            self.send_header("X-Kestrel-Spill-Reason", str(route_info["spill_reason"]))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(raw)
                except Exception as exc:
                    status_code = 502
                    self._send_api_error(502, f"Upstream worker error ({worker.worker_id}): {exc}")
                finally:
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
                    gw.router.release_worker(worker.worker_id, prompt_tokens=est_prompt_tokens)
                    if status_code == 200 and ttft_ms is not None:
                        gw.router.record_ttft_ms(worker.worker_id, ttft_ms)
                    gw.metrics.record_request(
                        model=worker.model,
                        endpoint=path,
                        status_code=status_code,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        ttft_ms=ttft_ms,
                        prompt_tokens=prompt_t,
                        completion_tokens=comp_t,
                        cached_tokens=cached_t,
                        routing_reason=route_info.get("reason", ""),
                        spill_reason=route_info.get("spill_reason"),
                    )

            def _handle_anthropic_messages(self, payload: dict[str, Any]) -> None:
                t0 = time.perf_counter()
                prefix = extract_prefix_key(payload)
                est_prompt_tokens = estimate_anthropic_input_tokens(payload)
                req_model = payload.get("model")
                worker, route_info = gw.router.select_worker(
                    req_model, prefix, prompt_tokens=est_prompt_tokens
                )
                if worker is None:
                    self._send_api_error(404, f"Model not loaded: {req_model}", anthropic=True, err_type="not_found_error")
                    return

                is_stream = bool(payload.get("stream", False))
                status_code = 502
                prompt_t = comp_t = cached_t = 0
                ttft_ms: float | None = None
                conn: http.client.HTTPConnection | None = None

                try:
                    # 1. Try native backend /v1/messages pass-through if supported
                    if worker.supports_anthropic_messages:
                        native_payload = dict(payload)
                        native_payload["model"] = worker.model
                        extra = {}
                        if self.headers.get("anthropic-version"):
                            extra["anthropic-version"] = self.headers["anthropic-version"]
                        conn, resp = self._open_upstream(worker.base_url, "/v1/messages", native_payload, extra_headers=extra)
                        if resp.status not in (404, 405, 501):
                            status_code = resp.status
                            if is_stream and status_code == 200:
                                self.send_response(200)
                                self.send_header("Content-Type", "text/event-stream")
                                self.send_header("Cache-Control", "no-cache")
                                self.send_header("X-Kestrel-Worker", worker.worker_id)
                                self.send_header("X-Kestrel-Anthropic-Mode", "native")
                                self.send_header("Connection", "close")
                                self.end_headers()
                                while True:
                                    line = resp.readline()
                                    if not line:
                                        break
                                    if ttft_ms is None and line.startswith(b"data:"):
                                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                                    if line.startswith(b"data: {"):
                                        try:
                                            ev = json.loads(line[6:].decode("utf-8"))
                                            usage = ev.get("usage") or (ev.get("message") or {}).get("usage")
                                            if usage:
                                                p, c, ca = _extract_usage_counts(usage)
                                                prompt_t = max(prompt_t, p)
                                                comp_t = max(comp_t, c)
                                                cached_t = max(cached_t, ca)
                                        except Exception:
                                            pass
                                    self.wfile.write(line)
                                    self.wfile.flush()
                            else:
                                raw = resp.read()
                                ttft_ms = (time.perf_counter() - t0) * 1000.0
                                if status_code == 200:
                                    try:
                                        parsed = json.loads(raw.decode("utf-8"))
                                        prompt_t, comp_t, cached_t = _extract_usage_counts(parsed.get("usage"))
                                    except Exception:
                                        pass
                                self.send_response(status_code)
                                self.send_header("Content-Type", resp.getheader("Content-Type") or "application/json")
                                self.send_header("Content-Length", str(len(raw)))
                                self.send_header("X-Kestrel-Worker", worker.worker_id)
                                self.send_header("X-Kestrel-Anthropic-Mode", "native")
                                self.send_header("Connection", "close")
                                self.end_headers()
                                self.wfile.write(raw)
                            return
                        else:
                            # Backend doesn't support native /v1/messages -> mark & fallback
                            conn.close()
                            conn = None
                            gw.router.update_worker(worker.worker_id, supports_anthropic_messages=False)

                    # 2. Fallback: prefix-safe OpenAI translation
                    oai_req = anthropic_to_openai_request(payload)
                    oai_req["model"] = worker.model
                    conn, resp = self._open_upstream(worker.base_url, "/v1/chat/completions", oai_req)
                    status_code = resp.status
                    if status_code != 200:
                        raw_err = resp.read().decode("utf-8", errors="replace")
                        self._send_api_error(status_code, raw_err, anthropic=True, err_type="api_error")
                        return

                    if not is_stream:
                        raw = resp.read()
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                        oai_json = json.loads(raw.decode("utf-8"))
                        anth_json = openai_to_anthropic_response(oai_json, requested_model=worker.model)
                        prompt_t, comp_t, cached_t = _extract_usage_counts(anth_json.get("usage"))
                        body = json.dumps(anth_json, ensure_ascii=False).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.send_header("X-Kestrel-Worker", worker.worker_id)
                        self.send_header("X-Kestrel-Anthropic-Mode", "translated")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(body)
                        return

                    # Streaming Anthropic SSE translation from OpenAI SSE stream
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Kestrel-Worker", worker.worker_id)
                    self.send_header("X-Kestrel-Anthropic-Mode", "translated")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    msg_id = f"msg_{uuid.uuid4().hex[:16]}"
                    self.wfile.write(
                        _format_sse(
                            "message_start",
                            {
                                "type": "message_start",
                                "message": {
                                    "id": msg_id,
                                    "type": "message",
                                    "role": "assistant",
                                    "model": worker.model,
                                    "content": [],
                                    "stop_reason": None,
                                    "stop_sequence": None,
                                    "usage": {"input_tokens": 0, "output_tokens": 0},
                                },
                            },
                        )
                    )
                    self.wfile.flush()

                    next_block_idx = 0
                    text_block_idx: int | None = None
                    think_block_idx: int | None = None
                    tool_block_map: dict[int, int] = {}
                    open_blocks: set[int] = set()
                    finish_reason: str | None = None
                    has_tool_use = False

                    while True:
                        line = resp.readline()
                        if not line:
                            break
                        if not line.startswith(b"data:"):
                            continue
                        data_str = line[5:].strip().decode("utf-8", errors="replace")
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(chunk, dict) and chunk.get("usage"):
                            p, c, ca = _extract_usage_counts(chunk["usage"])
                            prompt_t = max(prompt_t, p)
                            comp_t = max(comp_t, c)
                            cached_t = max(cached_t, ca)
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        c0 = choices[0]
                        if c0.get("finish_reason"):
                            finish_reason = c0["finish_reason"]
                        delta = c0.get("delta") or {}

                        # Thinking delta
                        r_delta = delta.get("reasoning_content")
                        if r_delta:
                            if ttft_ms is None:
                                ttft_ms = (time.perf_counter() - t0) * 1000.0
                            if think_block_idx is None:
                                think_block_idx = next_block_idx
                                next_block_idx += 1
                                open_blocks.add(think_block_idx)
                                self.wfile.write(
                                    _format_sse(
                                        "content_block_start",
                                        {
                                            "type": "content_block_start",
                                            "index": think_block_idx,
                                            "content_block": {"type": "thinking", "thinking": ""},
                                        },
                                    )
                                )
                            self.wfile.write(
                                _format_sse(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": think_block_idx,
                                        "delta": {"type": "thinking_delta", "thinking": r_delta},
                                    },
                                )
                            )
                            self.wfile.flush()

                        # Text delta
                        t_delta = delta.get("content")
                        if t_delta:
                            if ttft_ms is None:
                                ttft_ms = (time.perf_counter() - t0) * 1000.0
                            if think_block_idx is not None and think_block_idx in open_blocks:
                                open_blocks.discard(think_block_idx)
                                self.wfile.write(
                                    _format_sse(
                                        "content_block_stop",
                                        {"type": "content_block_stop", "index": think_block_idx},
                                    )
                                )
                            if text_block_idx is None:
                                text_block_idx = next_block_idx
                                next_block_idx += 1
                                open_blocks.add(text_block_idx)
                                self.wfile.write(
                                    _format_sse(
                                        "content_block_start",
                                        {
                                            "type": "content_block_start",
                                            "index": text_block_idx,
                                            "content_block": {"type": "text", "text": ""},
                                        },
                                    )
                                )
                            self.wfile.write(
                                _format_sse(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": text_block_idx,
                                        "delta": {"type": "text_delta", "text": t_delta},
                                    },
                                )
                            )
                            self.wfile.flush()

                        # Tool-call deltas
                        for tc in delta.get("tool_calls") or ():
                            if ttft_ms is None:
                                ttft_ms = (time.perf_counter() - t0) * 1000.0
                            has_tool_use = True
                            tc_idx = int(tc.get("index", 0))
                            fn = tc.get("function") or {}
                            if tc_idx not in tool_block_map:
                                blk_idx = next_block_idx
                                next_block_idx += 1
                                tool_block_map[tc_idx] = blk_idx
                                open_blocks.add(blk_idx)
                                self.wfile.write(
                                    _format_sse(
                                        "content_block_start",
                                        {
                                            "type": "content_block_start",
                                            "index": blk_idx,
                                            "content_block": {
                                                "type": "tool_use",
                                                "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                                                "name": str(fn.get("name", "")),
                                                "input": {},
                                            },
                                        },
                                    )
                                )
                            args_piece = fn.get("arguments")
                            if args_piece:
                                self.wfile.write(
                                    _format_sse(
                                        "content_block_delta",
                                        {
                                            "type": "content_block_delta",
                                            "index": tool_block_map[tc_idx],
                                            "delta": {"type": "input_json_delta", "partial_json": args_piece},
                                        },
                                    )
                                )
                            self.wfile.flush()

                    for idx in sorted(open_blocks):
                        self.wfile.write(_format_sse("content_block_stop", {"type": "content_block_stop", "index": idx}))

                    usage_delta: dict[str, Any] = {"output_tokens": comp_t}
                    if prompt_t:
                        usage_delta["input_tokens"] = prompt_t
                    if cached_t:
                        usage_delta["cache_read_input_tokens"] = cached_t

                    self.wfile.write(
                        _format_sse(
                            "message_delta",
                            {
                                "type": "message_delta",
                                "delta": {
                                    "stop_reason": _map_stop_reason(finish_reason, has_tool_use),
                                    "stop_sequence": None,
                                },
                                "usage": usage_delta,
                            },
                        )
                    )
                    self.wfile.write(_format_sse("message_stop", {"type": "message_stop"}))
                    self.wfile.flush()
                except Exception as exc:
                    status_code = 502
                    self._send_api_error(502, f"Upstream worker error ({worker.worker_id}): {exc}", anthropic=True, err_type="api_error")
                finally:
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
                    gw.router.release_worker(worker.worker_id, prompt_tokens=est_prompt_tokens)
                    if status_code == 200 and ttft_ms is not None:
                        gw.router.record_ttft_ms(worker.worker_id, ttft_ms)
                    gw.metrics.record_request(
                        model=worker.model,
                        endpoint="/v1/messages",
                        status_code=status_code,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        ttft_ms=ttft_ms,
                        prompt_tokens=prompt_t,
                        completion_tokens=comp_t,
                        cached_tokens=cached_t,
                        routing_reason=route_info.get("reason", ""),
                        spill_reason=route_info.get("spill_reason"),
                    )

        return GatewayHandler

    def start(self) -> None:
        if self._httpd is not None:
            return
        httpd = _ThreadingHTTPServer((self.host, self.port), self._build_handler())
        self.port = int(httpd.server_address[1])
        if self.tls_cert and self.tls_key:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=str(self.tls_cert), keyfile=str(self.tls_key))
            httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
        self._httpd = httpd
        self._thread = threading.Thread(target=httpd.serve_forever, name="kestrel-gateway", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
