"""Deterministic CPU discrete-event simulator & unit tests for bounded-spillover PASTree."""
from __future__ import annotations

import hashlib
import heapq
import math
import random
import unittest
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from openkestrel.gateway import (
    PASTree,
    PrefixAwareRouter,
    WorkerEndpoint,
    extract_prefix_key,
)


# ---------------------------------------------------------------------------
# Reference Legacy Single-Owner PASTree Router (baseline unbounded-affinity baseline for sim)
# ---------------------------------------------------------------------------

class _LegacyRadixNode:
    __slots__ = ("children", "worker_id")

    def __init__(self) -> None:
        self.children: dict[str, _LegacyRadixNode] = {}
        self.worker_id: str | None = None


class _LegacySingleOwnerPASTree:
    """Exact pre-patch single-owner PASTree (chunk_chars=128, max_chunks=64)."""

    def __init__(self, *, chunk_chars: int = 128, max_chunks: int = 64) -> None:
        self.chunk_chars = chunk_chars
        self.max_chunks = max_chunks
        self._root = _LegacyRadixNode()

    def _chunk_keys(self, prefix_text: str) -> list[str]:
        if not prefix_text:
            return []
        n = min(len(prefix_text), self.chunk_chars * self.max_chunks)
        return [
            hashlib.blake2b(
                prefix_text[i : i + self.chunk_chars].encode("utf-8", errors="ignore"),
                digest_size=8,
            ).hexdigest()
            for i in range(0, n, self.chunk_chars)
        ]

    def record(self, prefix_text: str, worker_id: str) -> None:
        node = self._root
        for k in self._chunk_keys(prefix_text):
            nxt = node.children.get(k)
            if nxt is None:
                nxt = _LegacyRadixNode()
                node.children[k] = nxt
            node = nxt
            node.worker_id = worker_id

    def match(self, prefix_text: str, allowed_workers: set[str]) -> tuple[str | None, int]:
        node = self._root
        best_worker: str | None = None
        best_depth = 0
        for depth, k in enumerate(self._chunk_keys(prefix_text), start=1):
            nxt = node.children.get(k)
            if nxt is None:
                break
            node = nxt
            if node.worker_id in allowed_workers:
                best_worker = node.worker_id
                best_depth = depth
        return best_worker, best_depth


class _LegacyStaticRouter:
    """Exact pre-patch PrefixAwareRouter (static overload_delta=4, single-owner PASTree)."""

    def __init__(self, workers: list[WorkerEndpoint], *, overload_delta: int = 4) -> None:
        self._workers = {w.worker_id: w for w in workers}
        self._tree = _LegacySingleOwnerPASTree()
        self.overload_delta = overload_delta

    def select_worker(
        self,
        model: str,
        prefix_text: str,
        *,
        prompt_tokens: int | None = None,
    ) -> tuple[WorkerEndpoint, dict[str, Any]]:
        pool = [w for w in self._workers.values() if w.healthy] or list(self._workers.values())
        min_active = min(w.active_requests for w in pool)
        allowed = {w.worker_id for w in pool}
        matched_id, depth = self._tree.match(prefix_text, allowed)
        chosen: WorkerEndpoint | None = None
        reason = "least_loaded"
        if matched_id is not None:
            sticky = self._workers[matched_id]
            if sticky.active_requests <= min_active + self.overload_delta:
                chosen = sticky
                reason = "prefix_affinity"
            else:
                reason = "overload_spill"
        if chosen is None:
            pool.sort(key=lambda w: (w.active_requests, w.total_requests, w.worker_id))
            chosen = pool[0]
        chosen.active_requests += 1
        chosen.total_requests += 1
        if prefix_text:
            self._tree.record(prefix_text, chosen.worker_id)
        return chosen, {
            "reason": reason,
            "prefix_depth": depth,
            "worker_id": chosen.worker_id,
            "model": chosen.model,
        }

    def release_worker(self, worker_id: str, *, prompt_tokens: int | None = None) -> None:
        w = self._workers.get(worker_id)
        if w is not None and w.active_requests > 0:
            w.active_requests -= 1

    def record_ttft_ms(self, worker_id: str, ttft_ms: float) -> None:
        return


class _RoundRobinRouter:
    """Stateless round-robin baseline router."""

    def __init__(self, workers: list[WorkerEndpoint]) -> None:
        self._workers = list(workers)
        self._idx = 0

    def select_worker(
        self,
        model: str,
        prefix_text: str,
        *,
        prompt_tokens: int | None = None,
    ) -> tuple[WorkerEndpoint, dict[str, Any]]:
        chosen = self._workers[self._idx % len(self._workers)]
        self._idx += 1
        chosen.active_requests += 1
        chosen.total_requests += 1
        return chosen, {
            "reason": "round_robin",
            "prefix_depth": 0,
            "worker_id": chosen.worker_id,
            "model": chosen.model,
        }

    def release_worker(self, worker_id: str, *, prompt_tokens: int | None = None) -> None:
        for w in self._workers:
            if w.worker_id == worker_id and w.active_requests > 0:
                w.active_requests -= 1
                break

    def record_ttft_ms(self, worker_id: str, ttft_ms: float) -> None:
        return


# ---------------------------------------------------------------------------
# Deterministic CPU Discrete-Event Simulator (2-Worker Fleet, Lane A Workload)
# ---------------------------------------------------------------------------

def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (pct / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 2)


class _PrefixBlockLRU:
    """Fixed-capacity per-GPU KV prefix block cache (16 tokens/block, LRU eviction)."""

    def __init__(self, capacity_blocks: int) -> None:
        self.capacity_blocks = max(64, int(capacity_blocks))
        self._blocks: OrderedDict[str, None] = OrderedDict()

    def match_prefix_blocks(self, block_hashes: list[str]) -> int:
        matched = 0
        for bh in block_hashes:
            if bh in self._blocks:
                self._blocks.move_to_end(bh)
                matched += 1
            else:
                break
        return matched

    def insert_blocks(self, block_hashes: list[str]) -> None:
        for bh in block_hashes:
            self._blocks[bh] = None
            self._blocks.move_to_end(bh)
        while len(self._blocks) > self.capacity_blocks:
            self._blocks.popitem(last=False)


@dataclass
class _SimTurn:
    session_id: int
    turn_idx: int
    prefix_text: str
    prompt_tokens: int
    output_tokens: int
    block_hashes: list[str]
    think_delay_s: float


def _build_block_hashes(text: str, prompt_tokens: int, *, block_tokens: int = 16) -> list[str]:
    """Deterministic prefix-block hash chain with fixed 16-token (64-char) block boundaries."""
    chars_per_block = block_tokens * 4
    num_blocks = max(1, prompt_tokens // block_tokens)
    chain = b"kv-root"
    hashes: list[str] = []
    for b in range(num_blocks):
        start = b * chars_per_block
        end = start + chars_per_block
        seg = text[start:end].encode("utf-8", errors="ignore")
        chain = hashlib.blake2b(chain + b"|" + seg, digest_size=12).digest()
        hashes.append(chain.hex())
    return hashes


def build_lane_a_workload(
    *,
    num_sessions: int = 16,
    turns_per_session: int = 4,
    seed: int = 20260409,
    shared_sys_tokens: int = 512,
) -> list[list[_SimTurn]]:
    """Build deterministic 16-session x 4-turn (64-req) Lane A workload (2,800-3,960 tokens).

    Every session starts with an identical shared system prompt (~512 tokens) followed by
    unique per-session repository context (~2,300-3,050 tokens) and turn-by-turn extensions
    (~118 tokens/turn). Sessions arrive in bursty waves (4 waves of 4 sessions) with
    realistic per-turn agent tool-call think delays.
    """
    shared_sys_body = (
        "You are an autonomous systems engineer operating on a deterministic multi-service codebase. "
        "Preserve strict wire-format backwards compatibility, zero weight mutation, structured telemetry "
        "labels, CRC32C checksums, monotonic epoch validation, bounded retry backoff, and full auditability. "
    )
    shared_sys = (
        shared_sys_body * ((shared_sys_tokens * 4 // len(shared_sys_body)) + 2)
    )[: shared_sys_tokens * 4]

    sessions: list[list[_SimTurn]] = []
    for sid in range(num_sessions):
        rng = random.Random(seed * 100 + sid)
        # Turn 0 spans ~2,820-3,580 tokens; Turn 3 reaches ~3,180-3,940 (within 2,800-3,960)
        session_ctx_tokens = 2310 + (sid % 4) * 240 + rng.randrange(0, 60)
        ctx_blocks = []
        for b in range(32):
            ctx_blocks.append(
                f"### Session {sid:02d} Module src/svc_{sid:02d}_mod_{b:02d}.py rev={100 + b} "
                f"digest={hashlib.sha256(f'{seed}:{sid}:{b}'.encode()).hexdigest()[:16]} "
                f"invariant=monotonic_epoch_{sid:02d}_{b:02d} deadline_ms={80 + (b * 23) % 700} "
                f"quorum_policy=strict_crc32c_no_mutation_cursor_{b:02d}\n"
            )
        session_ctx_raw = "".join(ctx_blocks)
        session_ctx = (
            session_ctx_raw * ((session_ctx_tokens * 4 // len(session_ctx_raw)) + 2)
        )[: session_ctx_tokens * 4]

        history: list[dict[str, str]] = [{"role": "system", "content": shared_sys + "\n" + session_ctx}]
        turns: list[_SimTurn] = []
        running_tokens = shared_sys_tokens + session_ctx_tokens

        # Bursty multi-wave arrival profile (4 concurrent waves of 4 sessions)
        wave_idx = sid // 4
        slot_in_wave = sid % 4
        wave_start_s = round(wave_idx * 0.72 + slot_in_wave * 0.018 + rng.uniform(0.0, 0.012), 4)

        for tidx in range(turns_per_session):
            user_msg = (
                f"[Session {sid:02d} Turn {tidx}] Audit modules {tidx * 4:02d}-{tidx * 4 + 3:02d} for "
                f"tail-latency queueing, retry idempotency, cursor retention, and rollback invariants."
            )
            history.append({"role": "user", "content": user_msg})
            turn_prompt_tokens = running_tokens + (36 if tidx == 0 else 118)
            if tidx > 0:
                running_tokens = turn_prompt_tokens
            prefix_text = extract_prefix_key({"messages": history})
            block_hashes = _build_block_hashes(prefix_text, turn_prompt_tokens, block_tokens=16)
            think_delay_s = wave_start_s if tidx == 0 else round(rng.uniform(0.020, 0.140), 4)
            turns.append(
                _SimTurn(
                    session_id=sid,
                    turn_idx=tidx,
                    prefix_text=prefix_text,
                    prompt_tokens=turn_prompt_tokens,
                    output_tokens=128,
                    block_hashes=block_hashes,
                    think_delay_s=think_delay_s,
                )
            )
            if tidx < turns_per_session - 1:
                assistant_msg = (
                    f"[Session {sid:02d} Summary {tidx}] Verified modules {tidx * 4:02d}-{tidx * 4 + 3:02d}: "
                    f"enforced monotonic epoch checks, CRC32C cursor validation, bounded backoff, and "
                    f"additive telemetry labels without altering serialized wire schemas."
                )
                history.append({"role": "assistant", "content": assistant_msg})
        sessions.append(turns)
    return sessions


def run_fleet_simulation(
    router_factory: Any,
    sessions: list[list[_SimTurn]],
    *,
    num_workers: int = 2,
    prefill_tok_per_s: float = 16000.0,
    cached_tok_per_s: float = 300000.0,
    base_dispatch_ms: float = 18.0,
    base_itl_ms: float = 4.2,
    kv_cache_capacity_tokens: int = 34000,
    worker_speed_multipliers: list[float] | None = None,
) -> dict[str, Any]:
    """Deterministic event-driven 2-worker GPU serving simulator with LRU prefix KV cache."""
    workers = [
        WorkerEndpoint(
            worker_id=f"worker-{i}",
            model="qwen-bench-model",
            base_url=f"http://127.0.0.1:{9000 + i}",
            engine="vllm",
        )
        for i in range(num_workers)
    ]
    speeds = worker_speed_multipliers or [1.0] * num_workers
    router = router_factory(workers)

    prefill_free_t = {w.worker_id: 0.0 for w in workers}
    active_decodes = {w.worker_id: 0 for w in workers}
    kv_cache = {w.worker_id: _PrefixBlockLRU(kv_cache_capacity_tokens // 16) for w in workers}
    worker_speed = {workers[i].worker_id: speeds[i] for i in range(num_workers)}

    EVENT_ORDER = {"decode_done": 0, "prefill_done": 1, "submit": 2}
    heap: list[tuple[float, int, int, str, dict[str, Any]]] = []
    seq = 0

    for sid, turns in enumerate(sessions):
        t0 = turns[0].think_delay_s
        heapq.heappush(heap, (t0, EVENT_ORDER["submit"], seq, "submit", {"session_id": sid, "turn_idx": 0}))
        seq += 1

    records: list[dict[str, Any]] = []
    max_observed_skew = 0

    while heap:
        now, _, _, ev_type, ev = heapq.heappop(heap)

        if ev_type == "submit":
            sid = ev["session_id"]
            tidx = ev["turn_idx"]
            turn = sessions[sid][tidx]

            worker, route_info = router.select_worker(
                "qwen-bench-model",
                turn.prefix_text,
                prompt_tokens=turn.prompt_tokens,
            )
            wid = worker.worker_id
            counts = [w.active_requests for w in workers]
            max_observed_skew = max(max_observed_skew, max(counts) - min(counts))

            matched_blocks = kv_cache[wid].match_prefix_blocks(turn.block_hashes)
            cached_tokens = min(turn.prompt_tokens - 16, matched_blocks * 16)
            uncached_tokens = max(16, turn.prompt_tokens - cached_tokens)

            spd = worker_speed[wid]
            prefill_start = max(now, prefill_free_t[wid])
            contention = 1.0 + 0.14 * active_decodes[wid]
            prefill_dur_s = (
                (base_dispatch_ms / 1000.0)
                + (uncached_tokens / (prefill_tok_per_s * spd)) * contention
                + (cached_tokens / (cached_tok_per_s * spd))
            )
            prefill_end = prefill_start + prefill_dur_s
            prefill_free_t[wid] = prefill_end

            ttft_ms = (prefill_end - now) * 1000.0
            heapq.heappush(
                heap,
                (
                    prefill_end,
                    EVENT_ORDER["prefill_done"],
                    seq,
                    "prefill_done",
                    {
                        "session_id": sid,
                        "turn_idx": tidx,
                        "worker_id": wid,
                        "arrival_t": now,
                        "ttft_ms": ttft_ms,
                        "cached_tokens": cached_tokens,
                        "prompt_tokens": turn.prompt_tokens,
                        "output_tokens": turn.output_tokens,
                        "block_hashes": turn.block_hashes,
                        "route_info": route_info,
                    },
                ),
            )
            seq += 1

        elif ev_type == "prefill_done":
            wid = ev["worker_id"]
            kv_cache[wid].insert_blocks(ev["block_hashes"])
            router.record_ttft_ms(wid, ev["ttft_ms"])

            active_decodes[wid] += 1
            spd = worker_speed[wid]
            itl_s = (base_itl_ms / 1000.0) * (1.0 + 0.10 * max(0, active_decodes[wid] - 1)) / spd
            decode_end = now + ev["output_tokens"] * itl_s
            ev["completion_t"] = decode_end
            heapq.heappush(heap, (decode_end, EVENT_ORDER["decode_done"], seq, "decode_done", ev))
            seq += 1

        elif ev_type == "decode_done":
            wid = ev["worker_id"]
            active_decodes[wid] = max(0, active_decodes[wid] - 1)
            router.release_worker(wid, prompt_tokens=ev["prompt_tokens"])

            records.append(
                {
                    "session_id": ev["session_id"],
                    "turn_idx": ev["turn_idx"],
                    "worker_id": wid,
                    "ttft_ms": ev["ttft_ms"],
                    "latency_ms": (now - ev["arrival_t"]) * 1000.0,
                    "prompt_tokens": ev["prompt_tokens"],
                    "cached_tokens": ev["cached_tokens"],
                    "reason": ev["route_info"].get("reason"),
                    "spill_reason": ev["route_info"].get("spill_reason"),
                }
            )

            next_tidx = ev["turn_idx"] + 1
            sid = ev["session_id"]
            if next_tidx < len(sessions[sid]):
                next_t = now + sessions[sid][next_tidx].think_delay_s
                heapq.heappush(
                    heap,
                    (next_t, EVENT_ORDER["submit"], seq, "submit", {"session_id": sid, "turn_idx": next_tidx}),
                )
                seq += 1

    all_ttft = [r["ttft_ms"] for r in records]
    followup = [r for r in records if r["turn_idx"] > 0]
    followup_prompt = sum(r["prompt_tokens"] for r in followup)
    followup_cached = sum(r["cached_tokens"] for r in followup)
    followup_hit_pct = round(100.0 * followup_cached / followup_prompt, 2) if followup_prompt else 0.0

    overall_prompt = sum(r["prompt_tokens"] for r in records)
    overall_cached = sum(r["cached_tokens"] for r in records)
    overall_hit_pct = round(100.0 * overall_cached / overall_prompt, 2) if overall_prompt else 0.0

    worker_counts = {w.worker_id: 0 for w in workers}
    for r in records:
        worker_counts[r["worker_id"]] += 1

    spills = sum(1 for r in records if r["reason"] == "overload_spill")

    return {
        "total_requests": len(records),
        "ttft_p50_ms": _percentile(all_ttft, 50),
        "ttft_p95_ms": _percentile(all_ttft, 95),
        "ttft_mean_ms": round(sum(all_ttft) / len(all_ttft), 2),
        "followup_cache_hit_pct": followup_hit_pct,
        "overall_cache_hit_pct": overall_hit_pct,
        "worker_counts": worker_counts,
        "max_observed_skew": max_observed_skew,
        "spills": spills,
    }


# ---------------------------------------------------------------------------
# Unit Tests + Simulator Acceptance Gate Tests
# ---------------------------------------------------------------------------

class TestPASTreeBoundedSpillover(unittest.TestCase):
    def test_lane_a_2worker_simulator_cuts_p95_ttft_over_40pct_and_keeps_cache_hit(self):
        """Compare Round-Robin vs Legacy static overload_delta=4 vs Bounded-Spillover PASTree."""
        sessions = build_lane_a_workload(num_sessions=16, turns_per_session=4, seed=20260409)
        self.assertEqual(len(sessions), 16)
        self.assertEqual(sum(len(s) for s in sessions), 64)
        for s in sessions:
            for turn in s:
                self.assertGreaterEqual(turn.prompt_tokens, 2800)
                self.assertLessEqual(turn.prompt_tokens, 3960)

        rr = run_fleet_simulation(lambda ws: _RoundRobinRouter(ws), sessions)
        legacy = run_fleet_simulation(lambda ws: _LegacyStaticRouter(ws, overload_delta=4), sessions)
        bounded = run_fleet_simulation(lambda ws: PrefixAwareRouter(ws), sessions)

        p95_reduction_pct = 100.0 * (legacy["ttft_p95_ms"] - bounded["ttft_p95_ms"]) / legacy["ttft_p95_ms"]

        # Gate 1: Bounded-spillover PASTree reduces 2-worker p95 TTFT by >= 40% vs legacy overload_delta=4
        self.assertGreaterEqual(
            p95_reduction_pct,
            40.0,
            f"Expected >=40% p95 TTFT reduction vs legacy PASTree, got {p95_reduction_pct:.2f}% "
            f"(legacy={legacy}, bounded={bounded}, rr={rr})",
        )
        # Gate 2: Follow-up prefix-cache hit rate stays >= 75% and beats Round-Robin substantially
        self.assertGreaterEqual(
            bounded["followup_cache_hit_pct"],
            75.0,
            f"Expected >=75% follow-up cache hit rate, got {bounded['followup_cache_hit_pct']}% (bounded={bounded})",
        )
        self.assertGreater(
            bounded["followup_cache_hit_pct"],
            rr["followup_cache_hit_pct"] + 20.0,
            f"Bounded PASTree should strongly outperform RR on follow-up cache hit: bounded={bounded}, rr={rr}",
        )
        # Gate 3: Queue skew is strictly bounded (legacy piles up severely; bounded stays tight)
        self.assertLess(bounded["max_observed_skew"], legacy["max_observed_skew"])
        self.assertLessEqual(bounded["max_observed_skew"], 2)

    def test_degraded_worker_simulator_ttft_skew_guard_protects_tail(self):
        """When worker-0 is thermally degraded (0.4x speed), EWMA TTFT guard shifts traffic to worker-1."""
        sessions = build_lane_a_workload(num_sessions=16, turns_per_session=4, seed=20260410)
        rr = run_fleet_simulation(
            lambda ws: _RoundRobinRouter(ws),
            sessions,
            worker_speed_multipliers=[0.4, 1.0],
        )
        bounded = run_fleet_simulation(
            lambda ws: PrefixAwareRouter(ws, overload_delta=2, ttft_skew_ratio=1.8),
            sessions,
            worker_speed_multipliers=[0.4, 1.0],
        )
        # Shifts majority of traffic away from degraded worker-0 to healthy worker-1
        self.assertGreater(bounded["worker_counts"]["worker-1"], bounded["worker_counts"]["worker-0"] * 2)
        # Cuts p95 TTFT by > 50% compared to blind Round-Robin while keeping >= 75% follow-up cache hit
        self.assertLess(bounded["ttft_p95_ms"], rr["ttft_p95_ms"] * 0.50)
        self.assertGreaterEqual(bounded["followup_cache_hit_pct"], 75.0)
        self.assertLessEqual(bounded["max_observed_skew"], 2)

    def test_router_shallow_shared_prefix_spreads_across_workers(self):
        w1 = WorkerEndpoint("w1", "m", "http://127.0.0.1:1", "vllm")
        w2 = WorkerEndpoint("w2", "m", "http://127.0.0.1:2", "vllm")
        router = PrefixAwareRouter(
            [w1, w2],
            overload_delta=4,
            kv_pressure_delta_tokens=0,
            ttft_skew_ratio=0.0,
            min_sticky_match_ratio=0.5,
        )
        shared_sys = "S" * 512  # 4 chunks of 128 chars
        p1 = shared_sys + ("A" * 2048)  # 20 chunks total -> shared_sys is 20% (< 50%)
        p2 = shared_sys + ("B" * 2048)
        p3 = shared_sys + ("C" * 2048)

        c1, _ = router.select_worker("m", p1)
        self.assertEqual(c1.worker_id, "w1")
        # While w1 is active, new session matching only shallow shared_sys spills to idle w2
        c2, info2 = router.select_worker("m", p2)
        self.assertEqual(c2.worker_id, "w2")
        self.assertEqual(info2["reason"], "overload_spill")
        self.assertEqual(info2["spill_reason"], "shallow_prefix_load")
        # Now BOTH w1 and w2 hold shared_sys -> session 3 sees both in matched_workers!
        c3, info3 = router.select_worker("m", p3)
        self.assertEqual(set(info3["matched_workers"]), {"w1", "w2"})
        self.assertEqual(info3["reason"], "prefix_affinity")
        self.assertIn(c3.worker_id, {"w1", "w2"})

    def test_pastree_multi_worker_recency_and_spillover_safe_recording(self):
        tree = PASTree(chunk_chars=16, max_chunks=32, max_workers_per_node=2)
        tree.record("shared_system___" + "session_alpha___", "w1")
        # Spillover recording must NOT clobber w1 on shared prefix nodes
        tree.record("shared_system___" + "session_beta____", "w2", preserve_existing=True)

        # Shared prefix now lists both w2 (more recent) and w1
        shared_cands, shared_depth, _ = tree.match_candidates("shared_system___" + "session_gamma___", {"w1", "w2"})
        self.assertEqual(shared_depth, 1)
        self.assertEqual(set(shared_cands), {"w1", "w2"})

        # Legacy scalar node.worker_id on shared chunk was preserved as w1
        shared_key = tree._chunk_keys("shared_system___")[0]
        self.assertEqual(tree._root.children[shared_key].worker_id, "w1")

        # Deep session-specific prefix still matches exclusively its owner
        alpha_w, alpha_d = tree.match("shared_system___" + "session_alpha___" + "turn2", {"w1", "w2"})
        self.assertEqual(alpha_w, "w1")
        self.assertEqual(alpha_d, 2)

        # max_workers_per_node=2 evicts oldest when a 3rd worker records the same prefix
        tree.record("shared_system___" + "session_delta___", "w3")
        cands_after, _, _ = tree.match_candidates("shared_system___", {"w1", "w2", "w3"})
        self.assertEqual(len(cands_after), 2)
        self.assertIn("w3", cands_after)

    def test_pastree_min_prefix_depth(self):
        tree = PASTree(chunk_chars=16, min_prefix_depth=3)
        tree.record("a" * 64, "w1")
        # Only 2 chunks match -> below min_prefix_depth=3 -> no match
        w_short, d_short = tree.match("a" * 32 + "b" * 32, {"w1"})
        self.assertIsNone(w_short)
        self.assertEqual(d_short, 0)
        # 3 chunks match -> meets min_prefix_depth=3
        w_long, d_long = tree.match("a" * 48 + "b" * 16, {"w1"})
        self.assertEqual(w_long, "w1")
        self.assertEqual(d_long, 3)

    def test_router_bounded_overload_delta_and_max_active_ratio(self):
        w1 = WorkerEndpoint("w1", "m", "http://127.0.0.1:1", "vllm")
        w2 = WorkerEndpoint("w2", "m", "http://127.0.0.1:2", "vllm")
        router = PrefixAwareRouter([w1, w2], overload_delta=2, kv_pressure_delta_tokens=0, ttft_skew_ratio=0.0)
        prefix = "deep_session_prefix_" * 20

        # Request 1 -> w1 (active: w1=1, w2=0)
        c1, info1 = router.select_worker("m", prefix)
        self.assertEqual(c1.worker_id, "w1")
        self.assertEqual(info1["reason"], "least_loaded")

        # Request 2 -> sticks to w1 (active: w1=2, w2=0, skew=2 <= overload_delta=2)
        c2, info2 = router.select_worker("m", prefix)
        self.assertEqual(c2.worker_id, "w1")
        self.assertEqual(info2["reason"], "prefix_affinity")

        # Request 3 -> would create 3:0 skew (> overload_delta=2), MUST spill to w2!
        c3, info3 = router.select_worker("m", prefix)
        self.assertEqual(c3.worker_id, "w2")
        self.assertEqual(info3["reason"], "overload_spill")
        self.assertEqual(info3["spill_reason"], "active_requests")

        # Test max_active_ratio guard (ratio=1.5 prevents 2:1 -> 3:1 when min_active=1)
        w3 = WorkerEndpoint("w3", "m", "http://127.0.0.1:3", "vllm")
        w4 = WorkerEndpoint("w4", "m", "http://127.0.0.1:4", "vllm")
        router_ratio = PrefixAwareRouter(
            [w3, w4],
            overload_delta=4,
            max_active_ratio=1.5,
            kv_pressure_delta_tokens=0,
            ttft_skew_ratio=0.0,
        )
        router_ratio.select_worker("m", prefix)
        w3.active_requests = 2
        w4.active_requests = 1
        chosen, info = router_ratio.select_worker("m", prefix)
        self.assertEqual(chosen.worker_id, "w4")
        self.assertEqual(info["reason"], "overload_spill")
        self.assertEqual(info["spill_reason"], "active_ratio")

    def test_router_kv_token_pressure_spill_and_release_accounting(self):
        w1 = WorkerEndpoint("w1", "m", "http://127.0.0.1:1", "vllm")
        w2 = WorkerEndpoint("w2", "m", "http://127.0.0.1:2", "vllm")
        router = PrefixAwareRouter(
            [w1, w2],
            overload_delta=4,
            kv_pressure_delta_tokens=4000,
            ttft_skew_ratio=0.0,
        )
        prefix = "large_prompt_session_" * 40

        # Dispatch a heavy 5,000-token request to w1
        c1, _ = router.select_worker("m", prefix, prompt_tokens=5000)
        self.assertEqual(c1.worker_id, "w1")
        self.assertEqual(w1.active_prompt_tokens, 5000)

        # Even though w1.active_requests == 1 (well under overload_delta=4), 5000 >= 4000 spills to w2!
        c2, info2 = router.select_worker("m", prefix, prompt_tokens=500)
        self.assertEqual(c2.worker_id, "w2")
        self.assertEqual(info2["reason"], "overload_spill")
        self.assertEqual(info2["spill_reason"], "kv_pressure")
        self.assertEqual(w2.active_prompt_tokens, 500)

        # Legacy 1-arg release_worker cleanly releases tracked active_prompt_tokens without leaking
        router.release_worker("w1")
        self.assertEqual(w1.active_requests, 0)
        self.assertEqual(w1.active_prompt_tokens, 0)

        # Explicit prompt_tokens release works cleanly too
        router.release_worker("w2", prompt_tokens=500)
        self.assertEqual(w2.active_requests, 0)
        self.assertEqual(w2.active_prompt_tokens, 0)

    def test_router_ewma_ttft_spill_and_idle_no_starvation(self):
        w1 = WorkerEndpoint("w1", "m", "http://127.0.0.1:1", "vllm")
        w2 = WorkerEndpoint("w2", "m", "http://127.0.0.1:2", "vllm")
        router = PrefixAwareRouter(
            [w1, w2],
            overload_delta=4,
            kv_pressure_delta_tokens=0,
            ttft_skew_ratio=2.0,
            ttft_ewma_alpha=0.5,
        )
        prefix = "ttft_guarded_prefix_" * 20

        # Seed w1 with prefix and leave it active (1 active request)
        c1, _ = router.select_worker("m", prefix, prompt_tokens=1000)
        self.assertEqual(c1.worker_id, "w1")

        # Record slow EWMA on w1 vs fast EWMA on w2 (900ms vs 200ms -> 4.5x >= 2.0x)
        router.record_ttft_ms("w1", 900.0)
        router.record_ttft_ms("w2", 200.0)
        # Invalid samples must be ignored safely
        router.record_ttft_ms("w1", -10.0)
        router.record_ttft_ms("w1", math.nan)
        router.record_ttft_ms("w1", math.inf)
        self.assertEqual(w1.ttft_samples, 1)

        # Active w1 spills to faster w2 due to ttft_skew
        c2, info2 = router.select_worker("m", prefix, prompt_tokens=1000)
        self.assertEqual(c2.worker_id, "w2")
        self.assertEqual(info2["reason"], "overload_spill")
        self.assertEqual(info2["spill_reason"], "ttft_skew")

        # Once w1 drains to idle (active_requests == 0) while w2 is busy, w1 is NOT starved!
        router.release_worker("w1")
        c3, info3 = router.select_worker("m", prefix, prompt_tokens=1000)
        self.assertEqual(c3.worker_id, "w1")
        self.assertEqual(info3["reason"], "prefix_affinity")

    def test_router_healthy_worker_failover_and_backwards_compat(self):
        w1 = WorkerEndpoint("w1", "m", "http://127.0.0.1:1", "vllm")
        w2 = WorkerEndpoint("w2", "m", "http://127.0.0.1:2", "vllm")
        router = PrefixAwareRouter([w1, w2])
        prefix = "failover_session_" * 20

        c1, info1 = router.select_worker("m", prefix)
        self.assertEqual(c1.worker_id, "w1")
        # All legacy return dict keys are preserved
        for key in ("reason", "prefix_depth", "worker_id", "model"):
            self.assertIn(key, info1)
        router.release_worker("w1")

        # Mark w1 unhealthy -> must route cleanly to w2
        router.update_worker("w1", healthy=False)
        c2, info2 = router.select_worker("m", prefix)
        self.assertEqual(c2.worker_id, "w2")
        self.assertEqual(info2["worker_id"], "w2")
        self.assertEqual(info2["reason"], "least_loaded")

        # WorkerEndpoint.to_dict includes new additive telemetry without breaking legacy fields
        d = w1.to_dict()
        self.assertIn("active_prompt_tokens", d)
        self.assertIn("ewma_ttft_ms", d)
        self.assertIn("ttft_samples", d)
        self.assertEqual(d["worker_id"], "w1")
        self.assertFalse(d["healthy"])


    def test_metrics_collector_tracks_overload_spills(self):
        from openkestrel.gateway import MetricsCollector

        mc = MetricsCollector()
        mc.record_request(
            model="qwen-bench-model",
            endpoint="/v1/chat/completions",
            status_code=200,
            latency_ms=42.0,
            ttft_ms=12.0,
            routing_reason="prefix_affinity",
        )
        mc.record_request(
            model="qwen-bench-model",
            endpoint="/v1/chat/completions",
            status_code=200,
            latency_ms=48.0,
            ttft_ms=15.0,
            routing_reason="overload_spill",
            spill_reason="shallow_prefix_load",
        )
        snap = mc.snapshot()
        self.assertEqual(snap["prefix_affinity_hits"], 1)
        self.assertEqual(snap["overload_spills"], 1)
        self.assertEqual(snap["routing_reasons"], {"prefix_affinity": 1, "overload_spill": 1})
        self.assertEqual(snap["spill_reasons"], {"shallow_prefix_load": 1})
        self.assertIn("kestrel_overload_spills_total 1", mc.render_prometheus())

if __name__ == "__main__":
    unittest.main()


def test_prometheus_exposition_metric_families_contiguous() -> None:
    from openkestrel.gateway import MetricsCollector
    text = MetricsCollector().render_prometheus()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for i, ln in enumerate(lines):
        if ln.startswith("# HELP "):
            name = ln.split()[2]
            assert lines[i + 1].startswith(f"# TYPE {name} "), f"Broken TYPE after HELP for {name}"
            assert lines[i + 2].startswith(f"{name} ") or lines[i + 2].startswith(f"{name}{{"), f"Broken sample after TYPE for {name}"
