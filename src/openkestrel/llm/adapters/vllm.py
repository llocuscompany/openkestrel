"""Public vLLM adapter for OpenKestrel (BF16, FP8, FP8 KV, FlashInfer/Triton, INT4, speculative).

Zero proprietary frontier code lives here. Any plan carrying reserved frontier
settings is rejected unless an active, cryptographically licensed FrontierPlugin
owns and authorizes it.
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
PUBLIC_QUANTIZATIONS: frozenset[str] = frozenset({"fp8", "awq", "gptq", "bitsandbytes", "compressed-tensors"})
PUBLIC_KV_DTYPES: frozenset[str] = frozenset({"auto", "fp8", "fp8_e4m3", "fp8_e5m2"})


def _validate_public_settings(settings: dict[str, Any]) -> None:
    if "stock_backend" in settings:
        backend = settings["stock_backend"]
        if backend not in PUBLIC_STOCK_BACKENDS:
            raise ValueError(
                f"Unsupported public attention backend {backend!r}; "
                f"allowed: {sorted(PUBLIC_STOCK_BACKENDS)}"
            )
    if "quantization" in settings:
        q = settings["quantization"]
        if q not in PUBLIC_QUANTIZATIONS:
            raise ValueError(f"Unsupported public quantization {q!r}")
    if "kv_cache_dtype" in settings:
        kv = settings["kv_cache_dtype"]
        if kv not in PUBLIC_KV_DTYPES:
            raise ValueError(f"Unsupported kv_cache_dtype {kv!r}")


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
    if "quantization" in s:
        args += ["--quantization", str(s["quantization"])]
    if "context_length" in s and not any(a.split("=")[0] == "--max-model-len" for a in host):
        args += ["--max-model-len", str(int(s["context_length"]))]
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
