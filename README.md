![OpenKestrel — Fast LLM serving, accuracy certified](assets/banner.svg)

![License: Apache-2.0](https://img.shields.io/badge/license-Apache%202.0-15803d?style=flat-square&labelColor=102519)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-16a34a?style=flat-square&labelColor=102519)
![Zero Dependencies](https://img.shields.io/badge/deps-zero-22c55e?style=flat-square&labelColor=102519)
![Engines](https://img.shields.io/badge/engines-Ollama%20%C2%B7%20vLLM%20%C2%B7%20SGLang%20%C2%B7%20TRT--LLM-047857?style=flat-square&labelColor=102519)

Most serving tweaks come down to guesswork: flip flash attention, quantize the KV cache, adjust thread counts, and hope answers didn't quietly degrade. **OpenKestrel** takes the guesswork out. It benchmarks stock serving settings on your actual hardware and traffic, measures the natural noise floor of a stock kernel swap, and only certifies a faster setup if it stays within that noise floor.

```text
$ kestrel asap qwen3-0.6b --traffic standard --quick

OpenKestrel asap: qwen3-0.6b:latest on Intel(R) Core(TM) Ultra 7 155H, 4 min

  Winner   flash attention + batch 1024 (ollama+fa+batch1024)
  Speed    1.28x Ollama defaults
  Answers  1.9 s each, instead of 2.4 s with Ollama defaults
  Energy   0.81x the processor energy per token of that setup
  lookup   PASS  200 tasks, harmed 1 vs 2 for a stock kernel swap  .kestrel/asap/certificate-lookup.html
  Traffic  standard mix (synthetic), not your traffic
```

---

## Install

Requires **Python 3.10+** with **zero third-party runtime dependencies** (pure standard library).

```bash
pip install git+https://github.com/llocuscompany/openkestrel.git
```

Or install editable from a local checkout:

```bash
git clone https://github.com/llocuscompany/openkestrel.git
cd openkestrel
pip install -e .
```

## Run `kestrel asap`

Point `kestrel asap` at any local Ollama model or a local Hugging Face model directory containing `config.json`. OpenKestrel never downloads weights on its own.

```bash
# 1. Dry-run: inspect detected hardware, engine, and planned search
kestrel asap qwen3-0.6b --explain --traffic standard --quick

# 2. Benchmark stock settings and generate an HTML accuracy certificate
kestrel asap qwen3-0.6b --traffic standard --quick --details

# 3. Serve or install the certified winning configuration
kestrel llm serve .kestrel/asap
```

On a GPU host running **vLLM** or **SGLang**:

```bash
kestrel asap /path/to/model --traffic standard --quick --details
```

### Use your real traffic

Synthetic mixes are fine for a smoke test, but real prompts reveal real bottlenecks. Capture 15 minutes of live traffic through a transparent loopback proxy without touching your model server:

```bash
# Built into kestrel asap (listens on http://127.0.0.1:8001)
kestrel asap qwen3-0.6b --traffic record

# Or record standalone and replay the JSONL capture later
kestrel llm capture http://127.0.0.1:11434 --port 8001 --out traffic.jsonl --minutes 15
kestrel asap qwen3-0.6b --traffic traffic.jsonl
```

---

## What `kestrel asap` searches

`kestrel asap` strictly evaluates **public, stock serving switches** — never closed kernels or hidden parameters.

| Stack | Stock settings evaluated | Kernel-swap noise floor |
| --- | --- | --- |
| **Ollama** (CPU / iGPU / GPU) | Defaults, your existing `OLLAMA_*` env, CPU vs. Vulkan vs. hybrid GPU-prefill, P-core thread pinning, flash attention, `num_batch=1024`, stock `ngram-mod` & `draft-mtp` speculation, and top combinations | Same weights across stock devices (GPU vs. CPU or CPU vs. Vulkan) |
| **vLLM / SGLang** (GPU) | BF16 baseline, FP8 weights + FP8 KV cache, stock attention backend swap (`FLASHINFER` vs. `TRITON_ATTN`), INT4 quantization, and stock speculative decoding | Same weights across stock attention backends |

On Linux hosts with **RAPL** or **NVML**, OpenKestrel also records processor and GPU joules per token alongside throughput and latency.

---

## Swap-control accuracy certification

Running the **exact same weights** on a different stock device or attention backend already flips a small number of answers due to floating-point accumulation order. OpenKestrel uses that swap as an objective accuracy noise floor:

- **Reference:** stock default serving configuration.
- **Swap control:** identical weights on another stock device or attention backend.
- **Candidate:** a faster public configuration being tested.

Every arm answers the same paired tasks. A candidate earns a **PASS** certificate (written as a self-contained HTML file) only when it evaluates at least 200 paired tasks, harms no more tasks than the stock kernel swap, and achieves a mean score at least as high. If the fastest setting fails certification, OpenKestrel falls back to the fastest setting that passed — or leaves your existing setup untouched.

Run certification tools standalone at any time:

```bash
# Exact sequential harm-rate thresholds: P(certify | harm >= alpha) <= delta
kestrel certify --family grasshopper --n 40 --alpha 0.05 --delta 0.05

# Evaluate paired outcomes from JSON (baseline_pass / candidate_pass)
kestrel certify --family vole --n 40 --outcomes-json outcomes.json --json

# Render a standalone HTML accuracy certificate from task JSONL files
kestrel llm certificate \
  --reference ref.jsonl \
  --swap swap.jsonl \
  --candidate cand.jsonl \
  --setting "FP8 KV cache" \
  --model "Llama-3.1-8B-Instruct" \
  --out certificate.html
```

---

## Planning & recipe export

Generate structured public serving plans or export exact CLI flags without running a benchmark:

```bash
# List public plans for vLLM, SGLang, Ollama, or TensorRT-LLM
kestrel optimize --model meta-llama/Llama-3.1-8B-Instruct --engine vllm --context 8192

# Include INT4 and MTP candidates as JSON
kestrel optimize --model meta-llama/Llama-3.1-8B-Instruct --int4 --mtp --json

# Export the ready-to-run serving recipe for a candidate
kestrel optimize --model meta-llama/Llama-3.1-8B-Instruct --export-recipe vllm:fp8
```

---

## CLI reference

| Command | Purpose |
| --- | --- |
| `kestrel asap [model]` | Detect stack, benchmark stock settings, certify accuracy, write HTML certificates |
| `kestrel optimize --model <id>` | Generate public serving plans and export recipes (`vllm`, `sglang`, `ollama`, `trtllm`) |
| `kestrel certify` | Compute exact sequential swap-control harm-rate thresholds and verdicts |
| `kestrel llm serve <work>` | Launch or install the certified winning setup from a `kestrel asap` run |
| `kestrel llm capture <upstream>` | Loopback HTTP proxy that records live requests to JSONL |
| `kestrel llm certificate` | Score task JSONLs against a swap control and emit an HTML certificate |
| `kestrel status` | Show version, local machine ID, supported engines, and installed plugins |
| `kestrel plugins` | List plugins discovered via the `openkestrel.plugins` entry-point group |
| `kestrel login` / `logout` / `license` | Store or remove an optional plugin license token (`0600` local file) |

---

## Design principles & optional plugins

- **Local-only by construction:** Zero telemetry, zero analytics, zero unsolicited network calls. All traffic stays on loopback (`127.0.0.1`).
- **Zero runtime dependencies:** Built entirely on Python's standard library so it drops cleanly into existing serving environments without dependency conflicts.
- **Clean open-source boundary:** OpenKestrel contains zero proprietary kernels or compiled binaries, and `kestrel asap` exclusively compares public settings. Optional third-party or commercial plugins (such as `kestrel-frontier` for 16k+ long-context GPU workloads) can integrate cleanly through the standard `openkestrel.plugins` entry-point group.

## Development & tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Includes [`tests/test_open_repo_hygiene.py`](tests/test_open_repo_hygiene.py), which enforces that no proprietary code, binaries, or secrets enter the open repository.

## License

[Apache-2.0](LICENSE)
