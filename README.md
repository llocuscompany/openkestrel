# OpenKestrel

Open-source LLM serving optimizer and statistical swap-control certification toolkit (Apache-2.0).

## What is included in OpenKestrel

- **Public serving optimizer** (`kestrel optimize`): generates and benchmarks serving plans across vLLM, SGLang, Ollama, and TensorRT-LLM using open techniques:
  - BF16 baseline
  - FP8 weights and FP8 KV cache
  - Attention backend swap-control (`FLASHINFER` vs `TRITON_ATTN`)
  - INT4 weight quantization
  - Stock n-gram speculative decoding, MTP, and public draft models
- **Statistical swap-control certification** (`kestrel certify`): exact two-look sequential harm-rate certification test (`openkestrel.llm.harm_test`) supporting Grasshopper, Vole, and Lizard swap-control evaluations against dense baselines (`P(certify | harm rate >= alpha) <= delta`).
- **Clean plugin SPI** (`openkestrel.plugins`): optional compiled commercial plugins (such as `kestrel-frontier` for long-context frontier optimizations) register via the standard `openkestrel.plugins` Python entry-point group.

## Quick start

```bash
pip install -e .
kestrel status
kestrel optimize --model meta-llama/Llama-3.1-8B-Instruct --context 8192 --dry-run
kestrel certify --n 40 --alpha 0.05 --delta 0.05
```

## Optional frontier plugins

OpenKestrel ships **zero** proprietary kernels or frontier algorithms. For long-context workloads (16k+ tokens), optional licensed plugins can be installed separately and activated via `kestrel login <token>`.
