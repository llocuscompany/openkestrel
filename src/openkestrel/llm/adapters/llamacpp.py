"""Public llama.cpp (llama-server) adapter for OpenKestrel (100% open source)."""
from __future__ import annotations

from typing import Sequence

from openkestrel.llm.core import Plan
from openkestrel.plugins import FrontierPlugin, plan_uses_frontier, require_frontier_authorization

PUBLIC_LLAMA_KV_TYPES: frozenset[str] = frozenset({"f16", "bf16", "q8_0", "q4_0"})


def server_args(
    plan: Plan,
    host_args: Sequence[str] = (),
    plugin: FrontierPlugin | None = None,
) -> list[str]:
    if plan_uses_frontier(plan.settings):
        authorized = require_frontier_authorization(plan.settings, plugin)
        return list(authorized.server_args(plan, list(host_args)))
    s = dict(plan.settings)
    args = ["-m", plan.artifact] + list(host_args)
    if "context_length" in s:
        args += ["-c", str(int(s["context_length"]))]
    if s.get("flash_attn", False):
        args += ["-fa", "on"]
    if "batch_size" in s:
        args += ["-b", str(int(s["batch_size"]))]
    if "ubatch_size" in s:
        args += ["-ub", str(int(s["ubatch_size"]))]
    if "kv_cache_dtype" in s:
        kv = str(s["kv_cache_dtype"])
        if kv not in PUBLIC_LLAMA_KV_TYPES:
            raise ValueError(f"Unsupported llama.cpp kv_cache_dtype {kv!r}")
        args += ["-ctk", kv, "-ctv", kv]
    if "parallel" in s:
        args += ["-np", str(int(s["parallel"]))]
    if "speculative" in s and isinstance(s["speculative"], dict):
        sp = s["speculative"]
        if sp.get("model"):
            args += ["-md", str(sp["model"])]
        if sp.get("num_speculative_tokens"):
            args += ["--draft-max", str(int(sp["num_speculative_tokens"]))]
    return args
