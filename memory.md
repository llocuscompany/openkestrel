# Standing Memory & Architectural Invariants

## Permanent Invariant: Zero Weight Mutation
- **Hard Rule:** Kestrel and `openkestrel` **never modify, re-quantize, prune, calibrate, or alter customer/upstream model weights**. Every optimization operates strictly on unmodified upstream checkpoints.
- **Forbidden:** Offline or load-time lossy weight quantization / re-quantization (GPTQ, AWQ, SmoothQuant, ternary/1.58-bit conversion, calibrated weight packs), `lm_head` / hot-vocab pruning, expert dropping, layer pruning, distillation, fine-tuning, or any silent weight modification on disk or in memory.
- **Allowed:** Bit-exact invertible load-time layout swizzling / tensor-core packing (`0` numerical weight change), lossless `0`-bit-error metadata/scale compression (e.g. 2-bit `E8M0` scale packing), memory hierarchy/offload/interconnect (`PinnedEngramOffloadStore`, async DMA overlap, `64-CTA 1-RTT NVLink P2P`, `PASTree`, prefix-aware routing), execution/scheduling (fused norms/epilogues, CUDA graphs, batched chunked prefill, 1-step async GPU/CPU overlap, exact speculative decoding via `DFlash-2`/`EAGLE-3`/MTP), and explicit user-visible runtime activation/KV-cache precision (e.g., FP8 KV) backed by accuracy parity gates.

## Report & Benchmark Hygiene
- Never conflate small-table microbench timings (e.g., `511.1 MiB` pinned Engram DMA `0.46%-1.20%`) with full live model timings (e.g., `188.8 GiB` live Engram store); report them in separate fields.
- Always label warm-cache startup separately from cold startup (e.g., vLLM warm-cache `~60s` vs cold DFlash-2 `334.7s`).
- Never sandbag competing baselines; preserve identical `token_sha256` workloads and accuracy parity gates.
