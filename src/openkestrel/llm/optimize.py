"""Public LLM serving optimizer and plan/recipe generator for OpenKestrel."""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Sequence

from openkestrel.llm.adapters import ollama, sglang, trtllm, vllm
from openkestrel.llm.core import Plan, digest_json
from openkestrel.plugins import (
    FrontierPlugin,
    LicenseRequiredError,
    get_frontier_plugin,
    plan_uses_frontier,
    require_frontier_authorization,
)

LONG_CONTEXT_THRESHOLD = 16384

_ADAPTERS = {
    "vllm": vllm,
    "sglang": sglang,
    "ollama": ollama,
    "trtllm": trtllm,
}


def public_candidates(
    model: str,
    *,
    engine: str = "vllm",
    context_length: int = 8192,
    include_int4: bool = False,
    include_mtp: bool = False,
    public_drafter: str | None = None,
) -> list[Plan]:
    """Generate open-source candidate serving plans (BF16, FP8, FP8 KV, swap-control, spec)."""
    if engine not in _ADAPTERS:
        raise ValueError(f"Unsupported engine {engine!r}; expected one of {sorted(_ADAPTERS)}")
    artifact_id = digest_json({"model": model})[:16]
    ctx = int(context_length)
    plans: list[Plan] = [
        Plan(engine=engine, artifact=model, artifact_id=artifact_id,
             settings={"context_length": ctx}, baseline=True, label=f"{engine}:bf16"),
    ]
    if engine == "vllm":
        plans.extend([
            Plan(engine="vllm", artifact=model, artifact_id=artifact_id,
                 settings={"context_length": ctx, "quantization": "fp8"},
                 label="vllm:fp8"),
            Plan(engine="vllm", artifact=model, artifact_id=artifact_id,
                 settings={"context_length": ctx, "quantization": "fp8", "kv_cache_dtype": "fp8"},
                 label="vllm:fp8+fp8kv"),
            Plan(engine="vllm", artifact=model, artifact_id=artifact_id,
                 settings={"context_length": ctx, "quantization": "fp8", "stock_backend": "FLASHINFER"},
                 label="vllm:fp8+flashinfer"),
            Plan(engine="vllm", artifact=model, artifact_id=artifact_id,
                 settings={"context_length": ctx, "quantization": "fp8", "stock_backend": "TRITON_ATTN"},
                 label="vllm:fp8+triton"),
            Plan(engine="vllm", artifact=model, artifact_id=artifact_id,
                 settings={
                     "context_length": ctx,
                     "quantization": "fp8",
                     "speculative": {
                         "method": "ngram",
                         "num_speculative_tokens": 5,
                         "prompt_lookup_max": 4,
                     },
                 },
                 label="vllm:fp8+ngram"),
        ])
        if include_int4:
            plans.append(
                Plan(engine="vllm", artifact=model, artifact_id=artifact_id,
                     settings={"context_length": ctx, "quantization": "awq"},
                     label="vllm:int4")
            )
        if include_mtp:
            plans.append(
                Plan(engine="vllm", artifact=model, artifact_id=artifact_id,
                     settings={
                         "context_length": ctx,
                         "quantization": "fp8",
                         "speculative": {"method": "mtp", "num_speculative_tokens": 2},
                     },
                     label="vllm:fp8+mtp")
            )
        if public_drafter:
            plans.append(
                Plan(engine="vllm", artifact=model, artifact_id=artifact_id,
                     settings={
                         "context_length": ctx,
                         "quantization": "fp8",
                         "speculative": {
                             "method": "draft_model",
                             "model": public_drafter,
                             "num_speculative_tokens": 5,
                         },
                     },
                     label="vllm:fp8+drafter")
            )
    elif engine == "sglang":
        plans.extend([
            Plan(engine="sglang", artifact=model, artifact_id=artifact_id,
                 settings={"context_length": ctx, "quantization": "fp8"},
                 label="sglang:fp8"),
            Plan(engine="sglang", artifact=model, artifact_id=artifact_id,
                 settings={"context_length": ctx, "quantization": "fp8", "kv_cache_dtype": "fp8_e4m3"},
                 label="sglang:fp8+fp8kv"),
        ])
    return plans


def build_optimization_plan(
    model: str,
    *,
    engine: str = "vllm",
    context_length: int = 8192,
    prompt_tokens: int = 2048,
    include_int4: bool = False,
    include_mtp: bool = False,
    public_drafter: str | None = None,
    use_frontier: bool = True,
    plugin: FrontierPlugin | None = None,
    host_args: Sequence[str] = (),
) -> dict[str, Any]:
    """Assemble public + (if licensed) frontier candidates and factual frontier_hint."""
    base_plans = public_candidates(
        model,
        engine=engine,
        context_length=context_length,
        include_int4=include_int4,
        include_mtp=include_mtp,
        public_drafter=public_drafter,
    )

    active_plugin = plugin if plugin is not None else (get_frontier_plugin() if use_frontier else None)
    plugin_status = active_plugin.status() if active_plugin is not None else None

    frontier_plans: list[Plan] = []
    if use_frontier and active_plugin is not None and plugin_status is not None and plugin_status.licensed:
        raw_frontier = active_plugin.candidates(
            model=model,
            engine=engine,
            context_length=int(context_length),
            prompt_tokens=int(prompt_tokens),
            base_plans=base_plans,
        )
        for item in raw_frontier:
            if isinstance(item, Plan):
                frontier_plans.append(item)
            elif isinstance(item, dict):
                frontier_plans.append(Plan(**item))

    all_plans = base_plans + frontier_plans
    adapter = _ADAPTERS[engine]
    rendered_plans: list[dict[str, Any]] = []
    for p in all_plans:
        is_frontier = plan_uses_frontier(p.settings)
        eval_only = is_frontier and plugin_status is not None and plugin_status.tier == "eval"
        if eval_only:
            args = []
            env = {"KESTREL_FRONTIER_TIER": "eval"}
        else:
            args = adapter.server_args(p, host_args, plugin=active_plugin)
            env = vllm.plan_env(p, plugin=active_plugin) if engine == "vllm" else {}
        entry = {
            "id": p.id,
            "label": p.label or p.id,
            "engine": p.engine,
            "baseline": p.baseline,
            "frontier": is_frontier,
            "settings": p.settings,
            "server_args": args,
            "env": env,
        }
        if eval_only:
            entry["eval_only"] = True
            entry["recipe_export_requires"] = "paid"
        rendered_plans.append(entry)

    in_long_context = (
        int(context_length) >= LONG_CONTEXT_THRESHOLD
        or int(prompt_tokens) >= LONG_CONTEXT_THRESHOLD
    )
    frontier_hint: dict[str, Any] | None = None
    if in_long_context and not frontier_plans:
        frontier_hint = {
            "regime": "long_context",
            "context_length": int(context_length),
            "prompt_tokens": int(prompt_tokens),
            "plugin_installed": active_plugin is not None,
            "licensed": bool(plugin_status and plugin_status.licensed),
            "reason": (
                plugin_status.error
                if (plugin_status is not None and not plugin_status.licensed and plugin_status.error)
                else "No active licensed frontier plugin installed."
            ),
            "message": (
                "Workload is in the long-context regime (>=16k tokens). OpenKestrel will optimize "
                "all open baselines (BF16, FP8, FP8 KV, FlashInfer vs Triton swap-control, INT4, "
                "n-gram/MTP/public drafters). Optional licensed Kestrel Frontier plugins add "
                "long-context frontier acceleration."
            ),
        }

    return {
        "model": model,
        "engine": engine,
        "context_length": int(context_length),
        "prompt_tokens": int(prompt_tokens),
        "plugin": plugin_status.to_dict() if plugin_status is not None else None,
        "plans": rendered_plans,
        "frontier_hint": frontier_hint,
    }


def export_serving_recipe(
    plan: Plan,
    *,
    host_args: Sequence[str] = (),
    plugin: FrontierPlugin | None = None,
) -> dict[str, Any]:
    """Export a production serving recipe. Frontier recipes require a paid plugin license."""
    if plan.engine not in _ADAPTERS:
        raise ValueError(f"Unsupported engine {plan.engine!r}")
    if plan_uses_frontier(plan.settings):
        active = plugin if plugin is not None else get_frontier_plugin()
        authorized = require_frontier_authorization(plan.settings, active)
        return dict(authorized.serving_recipe(plan))
    adapter = _ADAPTERS[plan.engine]
    return {
        "tier": "open",
        "engine": plan.engine,
        "plan_id": plan.id,
        "label": plan.label or plan.id,
        "settings": dict(plan.settings),
        "args": adapter.server_args(plan, host_args, plugin=None),
        "env": {},
    }
