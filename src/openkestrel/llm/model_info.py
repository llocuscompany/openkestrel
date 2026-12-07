"""Zero-dependency local model config & chat-template inspection for OpenKestrel.

Prevents common serving/benchmarking pitfalls:
  - Double-quantizing pre-quantized checkpoints (NVFP4, FP8, AWQ, GPTQ, compressed-tensors)
  - Failing to keep vision/audio multimodal towers in BF16
  - Letting reasoning models burn grading tokens on hidden CoT due to template-specific thinking keys
  - Missing native speculative draft heads (dspark, mtp)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelProfile:
    model: str
    model_type: str = ""
    architectures: tuple[str, ...] = ()
    is_prequantized: bool = False
    quant_method: str | None = None
    has_multimodal_towers: bool = False
    native_draft_method: str | None = None
    thinking_disable_kwargs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "model_type": self.model_type,
            "architectures": list(self.architectures),
            "is_prequantized": self.is_prequantized,
            "quant_method": self.quant_method,
            "has_multimodal_towers": self.has_multimodal_towers,
            "native_draft_method": self.native_draft_method,
            "thinking_disable_kwargs": dict(self.thinking_disable_kwargs),
        }


def _detect_thinking_kwargs(model_type: str, template_text: str) -> dict[str, Any]:
    """Detect template-specific variables used to turn off thinking/CoT cleanly."""
    kwargs: dict[str, Any] = {}
    mt = model_type.lower()
    if "enable_thinking" in template_text or "qwen3" in mt:
        kwargs["enable_thinking"] = False
    if "reasoning_effort" in template_text or "inkling" in mt or "gpt_oss" in mt:
        kwargs["reasoning_effort"] = "none"
    if "reasoning_strength" in template_text or "muse" in mt or "glimmer" in mt:
        kwargs["reasoning_strength"] = "none"
    if not kwargs:
        kwargs["enable_thinking"] = False
    return kwargs


def inspect_model_dir(model: str) -> ModelProfile:
    """Inspect a local HF model directory's config.json & chat template (graceful fallback for HF IDs)."""
    p = Path(model)
    cfg_path = p / "config.json"
    if not cfg_path.is_file():
        return ModelProfile(model=model, thinking_disable_kwargs=_detect_thinking_kwargs(model, ""))

    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ModelProfile(model=model)

    model_type = str(cfg.get("model_type") or "")
    archs = tuple(str(a) for a in (cfg.get("architectures") or ()))

    # 1. Pre-quantized checkpoint detection
    qcfg = cfg.get("quantization_config")
    quant_method: str | None = None
    is_prequantized = False
    if isinstance(qcfg, dict) and qcfg:
        is_prequantized = True
        quant_method = str(
            qcfg.get("quant_method")
            or qcfg.get("format")
            or qcfg.get("quant_algo")
            or "prequantized"
        ).lower()

    # 2. Multimodal towers detection (vision/audio encoders must remain BF16)
    mm_keys = ("vision_config", "audio_config", "visual", "mm_projector_type", "image_token_id")
    has_mm = any(k in cfg and cfg[k] is not None for k in mm_keys)

    # 3. Native speculative draft head detection (dspark vs mtp)
    native_draft: str | None = None
    mt_l = model_type.lower()
    if "dspark" in str(cfg).lower() or "inkling" in mt_l or cfg.get("num_dspark_layers"):
        if cfg.get("num_dspark_layers") or cfg.get("dspark_config") or "dspark" in str(cfg).lower():
            native_draft = "dspark"
    if native_draft is None and (
        cfg.get("num_nextn_predict_layers")
        or cfg.get("mtp_num_hidden_layers")
        or cfg.get("num_mtp_layers")
    ):
        native_draft = "mtp"

    # 4. Chat template thinking-variable inspection
    template_text = ""
    for fname in ("chat_template.jinja", "tokenizer_config.json"):
        fp = p / fname
        if fp.is_file():
            try:
                template_text += fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                pass
    thinking_kwargs = _detect_thinking_kwargs(model_type or model, template_text)

    return ModelProfile(
        model=model,
        model_type=model_type,
        architectures=archs,
        is_prequantized=is_prequantized,
        quant_method=quant_method,
        has_multimodal_towers=has_mm,
        native_draft_method=native_draft,
        thinking_disable_kwargs=thinking_kwargs,
    )
