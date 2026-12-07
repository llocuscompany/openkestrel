"""Public LLM serving optimizer and plan/recipe generator for OpenKestrel."""
from __future__ import annotations

from typing import Any, Sequence

from openkestrel.llm.adapters import basalt, llamacpp, ollama, sglang, trtllm, vllm
from openkestrel.llm.core import Plan, digest_json
from openkestrel.llm.model_info import ModelProfile, inspect_model_dir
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
    "llamacpp": llamacpp,
    "basalt": basalt,
}


def plan_is_lossless(settings: dict[str, Any]) -> bool:
    """Return True iff the serving settings apply zero lossy weight/KV quantization."""
    if "quantization" in settings and settings["quantization"] is not None:
        return False
    kv = str(settings.get("kv_cache_dtype", "auto")).lower()
    if kv not in ("auto", "bf16", "f16", "float16", "bfloat16"):
        return False
    if plan_uses_frontier(settings):
        return False
    return True


def _order_decisive_first(plans: list[Plan]) -> list[Plan]:
    """
    Place the baseline first, followed immediately by the highest-leverage candidate
    (frontier or speculative/quantized combo) and the swap-control plan, so time-capped
    searches answer the decisive head-to-head BEFORE spending budget on intermediate baselines.
    """
    if len(plans) <= 2:
        return list(plans)
    baseline = plans[0]
    rest = plans[1:]

    def _priority(p: Plan) -> tuple[int, int]:
        s = p.settings
        if plan_uses_frontier(s):
            return (0, -len(s))
        if "speculative" in s:
            method = str(s["speculative"].get("method", ""))
            if method in ("draft_model", "dflash", "dspark", "mtp", "eagle", "eagle3"):
                return (1, -len(s))
            return (3, -len(s))
        if "stock_backend" in s:
            return (2, 0)
        if "max_num_batched_tokens" in s:
            return (4, 0)
        return (5, -len(s))

    ordered = [baseline] + sorted(rest, key=_priority)
    return ordered


def public_candidates(
    model: str,
    *,
    engine: str = "vllm",
    context_length: int = 8192,
    include_int4: bool = False,
    include_mtp: bool = False,
    public_drafter: str | None = None,
    lossless_only: bool = False,
    disable_prefix_caching: bool = False,
    model_profile: ModelProfile | None = None,
) -> list[Plan]:
    """Generate open-source candidate serving plans (lossless-only or full public space)."""
    if engine not in _ADAPTERS:
        raise ValueError(f"Unsupported engine {engine!r}; expected one of {sorted(_ADAPTERS)}")
    profile = model_profile if model_profile is not None else inspect_model_dir(model)
    artifact_id = digest_json({"model": model})[:16]
    ctx = int(context_length)
    base_settings: dict[str, Any] = {"context_length": ctx}
    if disable_prefix_caching and engine == "vllm":
        base_settings["enable_prefix_caching"] = False

    base_tag = "native" if profile.is_prequantized else "bf16"
    plans: list[Plan] = [
        Plan(
            engine=engine,
            artifact=model,
            artifact_id=artifact_id,
            settings=dict(base_settings),
            baseline=True,
            label=f"{engine}:{base_tag}",
        ),
    ]

    # Auto-detect native draft head (dspark or mtp) when local config is available
    native_draft = profile.native_draft_method
    want_mtp = include_mtp or (native_draft == "mtp")
    want_dspark = native_draft == "dspark"

    if engine == "vllm":
        # Strict lossless-only plans OR pre-quantized checkpoints (never double-quantize!)
        if lossless_only or profile.is_prequantized:
            plans.extend([
                Plan(
                    engine="vllm",
                    artifact=model,
                    artifact_id=artifact_id,
                    settings={**base_settings, "stock_backend": "FLASHINFER"},
                    label=f"vllm:{base_tag}+flashinfer",
                ),
                Plan(
                    engine="vllm",
                    artifact=model,
                    artifact_id=artifact_id,
                    settings={**base_settings, "stock_backend": "TRITON_ATTN"},
                    label=f"vllm:{base_tag}+triton",
                ),
                Plan(
                    engine="vllm",
                    artifact=model,
                    artifact_id=artifact_id,
                    settings={**base_settings, "max_num_batched_tokens": max(8192, min(ctx, 16384))},
                    label=f"vllm:{base_tag}+chunk16k",
                ),
                Plan(
                    engine="vllm",
                    artifact=model,
                    artifact_id=artifact_id,
                    settings={
                        **base_settings,
                        "speculative": {
                            "method": "ngram",
                            "num_speculative_tokens": 5,
                            "prompt_lookup_max": 4,
                        },
                    },
                    label=f"vllm:{base_tag}+ngram",
                ),
            ])
            if want_dspark:
                plans.append(
                    Plan(
                        engine="vllm",
                        artifact=model,
                        artifact_id=artifact_id,
                        settings={
                            **base_settings,
                            "speculative": {"method": "dspark", "num_speculative_tokens": 3},
                        },
                        label=f"vllm:{base_tag}+dspark",
                    )
                )
            if want_mtp:
                plans.append(
                    Plan(
                        engine="vllm",
                        artifact=model,
                        artifact_id=artifact_id,
                        settings={
                            **base_settings,
                            "speculative": {"method": "mtp", "num_speculative_tokens": 2},
                        },
                        label=f"vllm:{base_tag}+mtp",
                    )
                )
            if public_drafter:
                method = "dflash" if "dflash" in public_drafter.lower() else "draft_model"
                plans.append(
                    Plan(
                        engine="vllm",
                        artifact=model,
                        artifact_id=artifact_id,
                        settings={
                            **base_settings,
                            "speculative": {
                                "method": method,
                                "model": public_drafter,
                                "num_speculative_tokens": 5,
                            },
                        },
                        label=f"vllm:{base_tag}+drafter",
                    )
                )
            if profile.is_prequantized and not lossless_only:
                plans.append(
                    Plan(
                        engine="vllm",
                        artifact=model,
                        artifact_id=artifact_id,
                        settings={**base_settings, "kv_cache_dtype": "fp8"},
                        label=f"vllm:{base_tag}+fp8kv",
                    )
                )
        else:
            # Standard full public search space (BF16 + FP8 + FP8 KV + swap-control + spec)
            plans.extend([
                Plan(
                    engine="vllm",
                    artifact=model,
                    artifact_id=artifact_id,
                    settings={**base_settings, "quantization": "fp8"},
                    label="vllm:fp8",
                ),
                Plan(
                    engine="vllm",
                    artifact=model,
                    artifact_id=artifact_id,
                    settings={**base_settings, "quantization": "fp8", "kv_cache_dtype": "fp8"},
                    label="vllm:fp8+fp8kv",
                ),
                Plan(
                    engine="vllm",
                    artifact=model,
                    artifact_id=artifact_id,
                    settings={**base_settings, "quantization": "fp8", "stock_backend": "FLASHINFER"},
                    label="vllm:fp8+flashinfer",
                ),
                Plan(
                    engine="vllm",
                    artifact=model,
                    artifact_id=artifact_id,
                    settings={**base_settings, "quantization": "fp8", "stock_backend": "TRITON_ATTN"},
                    label="vllm:fp8+triton",
                ),
                Plan(
                    engine="vllm",
                    artifact=model,
                    artifact_id=artifact_id,
                    settings={
                        **base_settings,
                        "quantization": "fp8",
                        "speculative": {
                            "method": "ngram",
                            "num_speculative_tokens": 5,
                            "prompt_lookup_max": 4,
                        },
                    },
                    label="vllm:fp8+ngram",
                ),
            ])
            if ctx >= LONG_CONTEXT_THRESHOLD:
                plans.append(
                    Plan(
                        engine="vllm",
                        artifact=model,
                        artifact_id=artifact_id,
                        settings={
                            **base_settings,
                            "quantization": "fp8",
                            "max_num_batched_tokens": 16384,
                        },
                        label="vllm:fp8+chunk16k",
                    )
                )
            if include_int4:
                plans.append(
                    Plan(
                        engine="vllm",
                        artifact=model,
                        artifact_id=artifact_id,
                        settings={**base_settings, "quantization": "awq"},
                        label="vllm:int4",
                    )
                )
            if want_dspark:
                plans.append(
                    Plan(
                        engine="vllm",
                        artifact=model,
                        artifact_id=artifact_id,
                        settings={
                            **base_settings,
                            "quantization": "fp8",
                            "speculative": {"method": "dspark", "num_speculative_tokens": 3},
                        },
                        label="vllm:fp8+dspark",
                    )
                )
            if want_mtp:
                plans.append(
                    Plan(
                        engine="vllm",
                        artifact=model,
                        artifact_id=artifact_id,
                        settings={
                            **base_settings,
                            "quantization": "fp8",
                            "speculative": {"method": "mtp", "num_speculative_tokens": 2},
                        },
                        label="vllm:fp8+mtp",
                    )
                )
            if public_drafter:
                method = "dflash" if "dflash" in public_drafter.lower() else "draft_model"
                plans.append(
                    Plan(
                        engine="vllm",
                        artifact=model,
                        artifact_id=artifact_id,
                        settings={
                            **base_settings,
                            "quantization": "fp8",
                            "speculative": {
                                "method": method,
                                "model": public_drafter,
                                "num_speculative_tokens": 5,
                            },
                        },
                        label="vllm:fp8+drafter",
                    )
                )
    elif engine == "sglang":
        if not lossless_only and not profile.is_prequantized:
            plans.extend([
                Plan(
                    engine="sglang",
                    artifact=model,
                    artifact_id=artifact_id,
                    settings={"context_length": ctx, "quantization": "fp8"},
                    label="sglang:fp8",
                ),
                Plan(
                    engine="sglang",
                    artifact=model,
                    artifact_id=artifact_id,
                    settings={"context_length": ctx, "quantization": "fp8", "kv_cache_dtype": "fp8_e4m3"},
                    label="sglang:fp8+fp8kv",
                ),
            ])
    elif engine == "llamacpp":
        plans.extend([
            Plan(
                engine="llamacpp",
                artifact=model,
                artifact_id=artifact_id,
                settings={"context_length": ctx, "flash_attn": True},
                label="llamacpp:fa",
            ),
            Plan(
                engine="llamacpp",
                artifact=model,
                artifact_id=artifact_id,
                settings={"context_length": ctx, "flash_attn": True, "batch_size": 2048, "ubatch_size": 512},
                label="llamacpp:fa+batch2048",
            ),
        ])
        if not lossless_only:
            plans.append(
                Plan(
                    engine="llamacpp",
                    artifact=model,
                    artifact_id=artifact_id,
                    settings={"context_length": ctx, "flash_attn": True, "kv_cache_dtype": "q8_0"},
                    label="llamacpp:fa+q8kv",
                )
            )
    elif engine == "basalt":
        plans.append(
            Plan(
                engine="basalt",
                artifact=model,
                artifact_id=artifact_id,
                settings={"context_length": ctx, "chat_sessions": True},
                label="basalt:chat",
            )
        )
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
    lossless_only: bool = False,
    decisive_first: bool = False,
    disable_prefix_caching: bool = False,
    plugin: FrontierPlugin | None = None,
    host_args: Sequence[str] = (),
) -> dict[str, Any]:
    """Assemble public + (if licensed) frontier candidates and factual frontier_hint."""
    profile = inspect_model_dir(model)
    base_plans = public_candidates(
        model,
        engine=engine,
        context_length=context_length,
        include_int4=include_int4,
        include_mtp=include_mtp,
        public_drafter=public_drafter,
        lossless_only=lossless_only,
        disable_prefix_caching=disable_prefix_caching,
        model_profile=profile,
    )

    active_plugin = plugin if plugin is not None else (get_frontier_plugin() if use_frontier else None)
    plugin_status = active_plugin.status() if active_plugin is not None else None

    frontier_plans: list[Plan] = []
    if (
        not lossless_only
        and use_frontier
        and active_plugin is not None
        and plugin_status is not None
        and plugin_status.licensed
    ):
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
    if decisive_first:
        all_plans = _order_decisive_first(all_plans)

    adapter = _ADAPTERS[engine]
    rendered_plans: list[dict[str, Any]] = []
    for p in all_plans:
        is_frontier = plan_uses_frontier(p.settings)
        eval_only = is_frontier and plugin_status is not None and plugin_status.tier == "eval"
        if eval_only:
            args: list[str] = []
            env: dict[str, str] = {"KESTREL_FRONTIER_TIER": "eval"}
        else:
            args = adapter.server_args(p, host_args, plugin=active_plugin)
            env = vllm.plan_env(p, plugin=active_plugin) if engine == "vllm" else {}
        entry: dict[str, Any] = {
            "id": p.id,
            "label": p.label or p.id,
            "engine": p.engine,
            "baseline": p.baseline,
            "frontier": is_frontier,
            "lossless": plan_is_lossless(p.settings),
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
    if in_long_context and not frontier_plans and not lossless_only:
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
                "Workload is in the long-context regime (>=16k tokens). Kestrel will optimize "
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
        "lossless_only": lossless_only,
        "decisive_first": decisive_first,
        "model_profile": profile.to_dict(),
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
        "lossless": plan_is_lossless(plan.settings),
        "settings": dict(plan.settings),
        "args": adapter.server_args(plan, host_args, plugin=None),
        "env": {},
    }
