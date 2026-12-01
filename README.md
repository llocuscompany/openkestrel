<p align="center">
  <img src="assets/banner.svg" alt="OPENKESTREL" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/engines-Ollama%20%C2%B7%20vLLM%20%C2%B7%20SGLang%20%C2%B7%20TRT--LLM-16a34a?style=flat&labelColor=132a1c" alt="Engines: Ollama, vLLM, SGLang, TRT-LLM">
  <img src="https://img.shields.io/badge/deps-zero-22c55e?style=flat&labelColor=132a1c" alt="Zero runtime dependencies">
  <br>
  <img src="https://img.shields.io/badge/python-3.10%2B-2e7d32?style=flat&logo=python&logoColor=b7f7c4&labelColor=132a1c" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/license-Apache%202.0-15803d?style=flat&labelColor=132a1c" alt="License: Apache-2.0">
  <img src="https://img.shields.io/badge/v0.1.0-1e3a29?style=flat" alt="Version 0.1.0">
  <br>
  <img src="https://img.shields.io/badge/Linux-4d7c0f?style=flat&logo=linux&logoColor=white" alt="Linux">
  <img src="https://img.shields.io/badge/macOS-143322?style=flat&logo=apple&logoColor=b7f7c4" alt="macOS">
  <img src="https://img.shields.io/badge/Windows%20(WSL)-047857?style=flat&logo=windows&logoColor=white" alt="Windows (WSL)">
</p>

<h3 align="center">
  Tune your models in one command, and prove they kept accuracy.
</h3>

<p align="center">
  If OpenKestrel is useful to you, a ⭐ on <a href="https://github.com/llocuscompany/openkestrel">GitHub</a> helps others find it.
</p>

OpenKestrel benchmarks stock serving settings on your hardware and your traffic, then certifies the winner against a stock kernel swap. Run one command on Ollama, vLLM, or SGLang, inspect the self-contained HTML accuracy certificate, and serve the fastest setup that passes. Your prompts, your models, and your metrics stay on hardware you control.

Install OpenKestrel (Python 3.10+, zero runtime dependencies):

```bash
pip install git+https://github.com/llocuscompany/openkestrel.git
```

Or from a local clone:

```bash
git clone https://github.com/llocuscompany/openkestrel.git
cd openkestrel
pip install -e .
```

---

## Quick start: `kestrel asap`

Point `kestrel asap` at an Ollama model or a local Hugging Face model directory (with `config.json`). OpenKestrel detects your hardware and serving stack, benchmarks stock public switches head-to-head, certifies accuracy against a stock kernel swap, and writes a self-contained HTML certificate.

```bash
# Preview what OpenKestrel detects and plans to benchmark (no server restarts)
kestrel asap qwen3-0.6b --explain --traffic standard --quick

# Run a quick public tuning + accuracy certification pass on Ollama
kestrel asap qwen3-0.6b --traffic standard --quick --details

# Serve or install the certified winning setup later
kestrel llm serve .kestrel/asap
```

On a GPU host with **vLLM** or **SGLang**, pass your local model folder:

```bash
kestrel asap /path/to/model --traffic standard --quick --details
```

### What `kestrel asap` benchmarks

`kestrel asap` searches **strictly stock, public settings** — never proprietary kernels or hidden flags:

| Target | Stock settings benchmarked | Accuracy noise floor |
| --- | --- | --- |
| **Ollama** (local CPU / iGPU / GPU) | Defaults, your existing `OLLAMA_*` env, CPU vs. Vulkan vs. GPU-prefill hybrid, P-core thread pinning, flash attention, `num_batch=1024`, stock `ngram-mod` & `draft-mtp` speculation, plus winning combinations | Same weights across stock devices (e.g. GPU vs. CPU or CPU vs. Vulkan) |
| **vLLM / SGLang** (GPU servers) | BF16 baseline, FP8 weights + FP8 KV cache, stock attention backend swap (`FLASHINFER` vs. `TRITON_ATTN`), INT4 quantization, stock n-gram / MTP / public draft speculation | Same weights across stock attention backends |

Where supported on Linux, OpenKestrel also reads **RAPL** CPU package counters and **NVML** GPU energy counters so you can compare joules per token alongside throughput and latency.

### Recording your own traffic

Synthetic prompts are useful for a quick check, but real traffic is better. Record 15 minutes of live requests through a transparent loopback proxy without changing your model server:

```bash
# Built directly into kestrel asap (listens on http://127.0.0.1:8001)
kestrel asap qwen3-0.6b --traffic record

# Or capture traffic standalone to a JSONL file and replay it later
kestrel llm capture http://127.0.0.1:11434 --port 8001 --out traffic.jsonl --minutes 15
kestrel asap qwen3-0.6b --traffic traffic.jsonl
```

---

## Swap-control accuracy certification

Changing a serving engine or attention kernel on the **exact same weights** already flips a small fraction of model outputs because of floating-point reduction order. OpenKestrel treats that stock kernel swap as the **noise floor**:

1. Run the same paired tasks on the **reference** (stock defaults), the **swap control** (same weights on another stock device or attention backend), and each **candidate** setting.
2. Count tasks **harmed** (score drops below reference) and **helped** (score rises above reference).
3. A setting earns a **PASS** certificate only when it runs at least 200 paired tasks, harms no more tasks than the stock kernel swap, and scores no lower on average.

If a faster setting fails certification, OpenKestrel refuses to serve it and keeps your current setup intact.

You can also run certification standalone:

```bash
# Compute exact two-look sequential harm-rate thresholds: P(certify | harm >= alpha) <= delta
kestrel certify --family grasshopper --n 40 --alpha 0.05 --delta 0.05

# Score paired JSONL outcomes (baseline_pass / candidate_pass)
kestrel certify --family vole --n 40 --outcomes-json outcomes.json --json

# Render a standalone open HTML accuracy certificate from task JSONL logs
kestrel llm certificate \
  --reference ref.jsonl \
  --swap swap.jsonl \
  --candidate cand.jsonl \
  --setting "FP8 KV cache" \
  --model "Llama-3.1-8B-Instruct" \
  --out certificate.html
```

---

## Public plan generator & recipe export

Generate structured optimization plans or export serving recipes without launching a benchmark:

```bash
# Inspect public plans for vLLM, SGLang, Ollama, or TensorRT-LLM
kestrel optimize --model meta-llama/Llama-3.1-8B-Instruct --engine vllm --context 8192

# Include INT4 and speculative decoding candidates, emitted as JSON
kestrel optimize --model meta-llama/Llama-3.1-8B-Instruct --int4 --mtp --json

# Export the exact serving recipe for a specific candidate
kestrel optimize --model meta-llama/Llama-3.1-8B-Instruct --export-recipe vllm:fp8
```

---

## Command reference

| Command | Description |
| --- | --- |
| `kestrel asap [model]` | Detect hardware/engine, benchmark stock public settings, certify accuracy, and emit HTML certificates |
| `kestrel optimize --model <id>` | Generate public serving plans and export recipes (`vllm`, `sglang`, `ollama`, `trtllm`) |
| `kestrel certify` | Exact sequential swap-control harm-rate thresholds and verdict (`grasshopper`, `vole`, `lizard`) |
| `kestrel llm serve <work>` | Serve or install the certified winning setup from a `kestrel asap` working directory |
| `kestrel llm capture <upstream>` | Transparent loopback HTTP proxy that records live request traffic to JSONL |
| `kestrel llm certificate` | Build a swap-control verdict and self-contained HTML certificate from task JSONLs |
| `kestrel status` | Show OpenKestrel version, local machine ID, supported engines, and installed plugins |
| `kestrel plugins` | List plugins discovered via the `openkestrel.plugins` entry-point group |
| `kestrel login` / `logout` / `license` | Manage an optional plugin license token (stored locally with mode `0600`) |

---

## Privacy, security & optional plugins

- **Zero telemetry, zero phone-home:** OpenKestrel makes no outbound network requests and never downloads models behind your back. All benchmark traffic runs over loopback (`127.0.0.1`).
- **Pure Python standard library:** No third-party runtime dependencies are required to install or run the CLI, optimizer, proxy, certifier, or HTML report renderer.
- **Strict open-source boundary:** OpenKestrel contains zero proprietary kernels, compiled binaries, or closed algorithms. `kestrel asap` always chooses strictly among public settings.
- **Optional plugin SPI (`openkestrel.plugins`):** Third-party or commercial plugins (such as `kestrel-frontier` for 16k+ long-context GPU workloads) can register through Python's standard `openkestrel.plugins` entry-point group and activate via `kestrel login <token>`.

---

## Development

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The test suite includes an automated repository hygiene audit ([`tests/test_open_repo_hygiene.py`](tests/test_open_repo_hygiene.py)) that verifies zero proprietary symbols, binaries, or secrets exist anywhere in the tree.

## License

Licensed under the [Apache License 2.0](LICENSE).
