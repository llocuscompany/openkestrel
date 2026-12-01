"""Public SGLang adapter for OpenKestrel."""
from __future__ import annotations

from typing import Sequence

from openkestrel.llm.core import Plan
from openkestrel.plugins import FrontierPlugin, plan_uses_frontier, require_frontier_authorization


def server_args(
    plan: Plan,
    host_args: Sequence[str] = (),
    plugin: FrontierPlugin | None = None,
) -> list[str]:
    if plan_uses_frontier(plan.settings):
        authorized = require_frontier_authorization(plan.settings, plugin)
        return list(authorized.server_args(plan, list(host_args)))
    from openkestrel.llm.adapters.vllm import PUBLIC_KV_DTYPES, PUBLIC_QUANTIZATIONS
    s = plan.settings
    if "quantization" in s and s["quantization"] not in PUBLIC_QUANTIZATIONS:
        raise ValueError(f"Unsupported public quantization {s['quantization']!r}")
    if "kv_cache_dtype" in s and s["kv_cache_dtype"] not in PUBLIC_KV_DTYPES:
        raise ValueError(f"Unsupported kv_cache_dtype {s['kv_cache_dtype']!r}")
    args = ["--model-path", plan.artifact] + list(host_args)
    if "quantization" in s:
        args += ["--quantization", str(s["quantization"])]
    if "context_length" in s:
        args += ["--context-length", str(int(s["context_length"]))]
    if "kv_cache_dtype" in s:
        args += ["--kv-cache-dtype", str(s["kv_cache_dtype"])]
    return args
