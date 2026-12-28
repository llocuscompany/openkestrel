"""Public vLLM adapter for OpenKestrel (Zero Weight Mutation compliant).

Operates strictly on unmodified upstream checkpoints: attention backend swaps
(FLASHINFER/TRITON_ATTN/FLASH_ATTN), chunked prefill, exact speculative decoding,
and explicit user-visible runtime KV-cache precision (kv_cache_dtype).
Load-time or offline weight quantization/re-quantization is strictly forbidden.
"""
from __future__ import annotations

import json
from typing import Any, Sequence

from openkestrel.llm.core import Plan
from openkestrel.plugins import (
    FrontierPlugin,
    plan_uses_frontier,
    require_frontier_authorization,
)

PUBLIC_STOCK_BACKENDS: frozenset[str] = frozenset({"FLASHINFER", "TRITON_ATTN", "FLASH_ATTN"})
PUBLIC_KV_DTYPES: frozenset[str] = frozenset({"auto", "fp8", "fp8_e4m3", "fp8_e5m2"})
PUBLIC_SPEC_METHODS: frozenset[str] = frozenset({"ngram", "mtp", "dspark", "draft_model", "dflash", "eagle", "eagle3"})
FORBIDDEN_WEIGHT_MUTATION_KEYS: frozenset[str] = frozenset({
    "quantization",
    "quantize",
    "requantize",
    "prune",
    "hot_vocab_prune",
    "expert_drop",
    "layer_prune",
})


def _validate_public_settings(settings: dict[str, Any]) -> None:
    for bad in FORBIDDEN_WEIGHT_MUTATION_KEYS:
        if bad in settings and settings[bad] is not None:
            raise ValueError(
                f"Zero Weight Mutation invariant violation: setting {bad!r} is forbidden. "
                "Kestrel never modifies, re-quantizes, or prunes upstream weights; "
                "pass an unmodified official upstream checkpoint instead."
            )
    if "stock_backend" in settings:
        backend = settings["stock_backend"]
        if backend not in PUBLIC_STOCK_BACKENDS:
            raise ValueError(
                f"Unsupported public attention backend {backend!r}; "
                f"allowed: {sorted(PUBLIC_STOCK_BACKENDS)}"
            )
    if "kv_cache_dtype" in settings:
        kv = settings["kv_cache_dtype"]
        if kv not in PUBLIC_KV_DTYPES:
            raise ValueError(f"Unsupported kv_cache_dtype {kv!r}")
    if "speculative" in settings:
        sp = settings["speculative"]
        if not isinstance(sp, dict):
            raise ValueError("speculative setting must be a JSON object")
        method = str(sp.get("method", ""))
        if method and method not in PUBLIC_SPEC_METHODS:
            raise ValueError(
                f"Unsupported public speculative method {method!r}; "
                f"allowed: {sorted(PUBLIC_SPEC_METHODS)}"
            )


def server_args(
    plan: Plan,
    host_args: Sequence[str] = (),
    plugin: FrontierPlugin | None = None,
) -> list[str]:
    """Build `vllm serve` flags for a public or plugin-authorized plan."""
    s = dict(plan.settings)
    host = list(host_args)

    if plan_uses_frontier(s):
        authorized = require_frontier_authorization(s, plugin)
        return list(authorized.server_args(plan, host))

    _validate_public_settings(s)
    args = ["--model", plan.artifact, "--served-model-name", "kestrel"]
    args += host
    if "context_length" in s and not any(a.split("=")[0] == "--max-model-len" for a in host):
        args += ["--max-model-len", str(int(s["context_length"]))]
    if "max_num_batched_tokens" in s and not any(
        a.split("=")[0] == "--max-num-batched-tokens" for a in host
    ):
        args += ["--max-num-batched-tokens", str(int(s["max_num_batched_tokens"]))]
    if s.get("enable_prefix_caching") is False and "--no-enable-prefix-caching" not in host:
        args += ["--no-enable-prefix-caching"]
    if "speculative" in s:
        args += ["--speculative-config", json.dumps(s["speculative"], sort_keys=True)]
    if "kv_cache_dtype" in s:
        args += ["--kv-cache-dtype", str(s["kv_cache_dtype"])]
    if "stock_backend" in s:
        args += ["--attention-config", json.dumps({"backend": s["stock_backend"]})]
    return args


def plan_env(
    plan: Plan,
    plugin: FrontierPlugin | None = None,
) -> dict[str, str]:
    """Build process environment variables for a public or plugin-authorized plan."""
    if plan_uses_frontier(plan.settings):
        authorized = require_frontier_authorization(plan.settings, plugin)
        return dict(authorized.plan_env(plan))
    return {}
