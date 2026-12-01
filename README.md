# OpenKestrel

Open-source LLM serving optimizer, one-command public tuner (`kestrel asap`), and statistical swap-control accuracy certifier (Apache-2.0).

## What is included in OpenKestrel

- **One-command public tuning (`kestrel asap`)**: detects your local Ollama or GPU serving stack (vLLM / SGLang), benchmarks strictly **public** stock serving settings head-to-head on your traffic (or a standard mix), certifies accuracy against a stock kernel-swap noise floor, writes an open HTML accuracy certificate, and optionally serves or saves the winning setup.
  - On local **Ollama**: searches stock Ollama/llama.cpp switches (defaults, user environment, CPU vs Vulkan vs hybrid GPU-prefill, P-core pinning, flash attention, `num_batch=1024`, stock `ngram-mod`, and `draft-mtp`) with RAPL/NVML energy measurement.
  - On GPU servers (**vLLM** / **SGLang**): searches public serving plans only (BF16 baseline, FP8 weights/KV cache, attention backend swap-control, INT4, and stock speculative decoding).
- **Public serving planner (`kestrel optimize`)**: generates serving plans and exports recipes across vLLM, SGLang, Ollama, and TensorRT-LLM.
- **Statistical swap-control certification (`kestrel certify`, `kestrel llm certificate`)**: exact sequential harm-rate certification (`openkestrel.llm.harm_test`) and self-contained HTML accuracy certificates (`openkestrel.llm.certificate`) against stock kernel swaps.
- **Serving & capture utilities (`kestrel llm serve`, `kestrel llm capture`)**: launch or install the winning `kestrel asap` setting, or record real request traffic through a loopback proxy.
- **Clean plugin SPI (`openkestrel.plugins`)**: optional commercial plugins (such as `kestrel-frontier` for long-context frontier optimizations) register via the standard `openkestrel.plugins` Python entry-point group.

## Quick start

```bash
pip install -e .
kestrel status

# Preview what `kestrel asap` will benchmark on your local Ollama model:
kestrel asap qwen3-0.6b --explain --traffic standard --quick

# Run a quick public tuning + accuracy certification pass on Ollama:
kestrel asap qwen3-0.6b --traffic standard --quick --details

# Generate public GPU serving plans without running:
kestrel optimize --model meta-llama/Llama-3.1-8B-Instruct --context 8192

# Compute sequential swap-control thresholds:
kestrel certify --n 40 --alpha 0.05 --delta 0.05
```

## Optional frontier plugins

OpenKestrel ships **zero** proprietary kernels, telemetry, or frontier algorithms, and `kestrel asap` always chooses strictly among public settings. For long-context GPU workloads (16k+ tokens), optional licensed plugins can be installed separately and activated via `kestrel login <token>`.
