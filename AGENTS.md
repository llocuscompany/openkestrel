# Repository instructions — OpenKestrel
## Zero Weight Mutation Invariant (Non-Negotiable)

Kestrel and `openkestrel` **never modify, re-quantize, prune, calibrate, or alter customer/upstream model weights**. Every optimization must operate strictly on unmodified upstream checkpoints.

### Explicitly FORBIDDEN (reject any PR, plan, or task proposing these)
- Offline or load-time lossy weight quantization / re-quantization (no GPTQ, AWQ, SmoothQuant, ternary/1.58-bit conversion, or custom calibrated weight packs).
- Structural weight edits: `lm_head` / hot-vocab pruning, expert dropping, layer pruning, distillation, or fine-tuning of customer weights.
- Any silent modification of checkpoint weight values on disk or in memory.

### Explicitly ALLOWED (our optimization surface)
- Bit-exact, strictly invertible load-time memory layout swizzling / tensor-core packing (`0` numerical weight change).
- Lossless metadata/scale compression with verified `0` bit error (e.g., lossless 2-bit `E8M0` scale packing).
- Memory hierarchy, offload, and interconnect engineering (`PinnedEngramOffloadStore`, async DMA overlap, `64-CTA 1-RTT NVLink P2P`, prefix-aware routing, `PASTree`).
- Execution & scheduling optimizations (fused norms/epilogues, CUDA graphs, batched chunked prefill, 1-step async GPU/CPU overlap, exact speculative decoding via `DFlash-2` / `EAGLE-3` / MTP).
- Runtime activation / KV-cache precision (e.g., FP8 KV) **only** as an explicit, user-visible runtime option backed by accuracy parity gates—never touching weight tensors.
