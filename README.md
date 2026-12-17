![Kestrel by llocus — Fast LLM serving, accuracy certified](assets/banner.svg)

![License: Apache-2.0](https://img.shields.io/badge/license-Apache%202.0-15803d?style=flat-square&labelColor=102519)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-16a34a?style=flat-square&labelColor=102519)
![Zero Dependencies](https://img.shields.io/badge/deps-zero-22c55e?style=flat-square&labelColor=102519)
![Engines](https://img.shields.io/badge/engines-Ollama%20%C2%B7%20vLLM%20%C2%B7%20SGLang%20%C2%B7%20TRT--LLM%20%C2%B7%20llama.cpp%20%C2%B7%20Basalt-047857?style=flat-square&labelColor=102519)

**Kestrel** is the open-source AI serving optimizer and statistical accuracy certifier from **[llocus](https://llocus.cc)** — the frontier AI optimization lab.

Most serving tweaks come down to guesswork: flip flash attention, quantize the KV cache, tweak thread counts, and hope answers didn't quietly degrade. Kestrel takes the guesswork out. It benchmarks serving configurations on your actual hardware and traffic, measures the natural noise floor of a stock kernel swap, and only certifies a faster setup if it stays within that noise floor.

*(The repository and PyPI package are published under `openkestrel` because `kestrel` was already taken — the tool and CLI command are simply `kestrel`.)*

```text
$ kestrel asap qwen3-0.6b --traffic standard --quick

Kestrel asap: qwen3-0.6b:latest on Intel(R) Core(TM) Ultra 7 155H, 4 min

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

Point `kestrel asap` at any local Ollama model or a local Hugging Face model directory containing `config.json`. Kestrel never downloads weights on its own.

```bash
# 1. Dry-run: inspect detected hardware, engine, and planned search
kestrel asap qwen3-0.6b --explain --traffic standard --quick

# 2. Benchmark serving settings and generate an HTML accuracy certificate
kestrel asap qwen3-0.6b --traffic standard --quick --details

# 3. Serve or install the certified winning configuration
kestrel llm serve .kestrel/asap
```

On a GPU host running **vLLM**, **SGLang**, **llama.cpp**, or **Basalt**:

```bash
# Standard search with streaming TTFT/TPOT telemetry and prefix-cache contamination guards
kestrel asap /path/to/model --traffic standard --quick --details

# Strictly lossless mode (zero lossy weight/KV quantization), decisive candidate first, 30-min cap
kestrel asap /path/to/model --lossless --decisive-first --no-prefix-cache --max-minutes 30
```

Out of the box (Apache-2.0), `kestrel asap` benchmarks public stock settings. If you install an optional licensed **Kestrel Frontier** plugin (`kestrel login <token>`), the exact same `kestrel asap` and `kestrel optimize` commands automatically include llocus's frontier long-context primitives (pass `--no-frontier` at any time to compare public baselines only).

### Use your real traffic

Synthetic mixes are fine for a smoke test, but real prompts reveal real bottlenecks. Capture 15 minutes of live traffic through a transparent loopback proxy without touching your model server, profile it offline, and replay it:

```bash
# Built into kestrel asap (listens on http://127.0.0.1:8001)
kestrel asap qwen3-0.6b --traffic record

# Or record standalone, diagnose workload regime & prefix reuse, then replay
kestrel llm capture http://127.0.0.1:11434 --port 8001 --out traffic.jsonl --minutes 15
kestrel diagnose traffic.jsonl
kestrel asap qwen3-0.6b --traffic traffic.jsonl
```

### Offline traffic & prefix-cache diagnostics (`kestrel diagnose`)

Before changing serving flags, `kestrel diagnose <capture.jsonl>` profiles any OpenAI-compatible JSONL capture offline using pure stdlib (zero dependencies, zero model calls):

- **Prompt & output distributions:** `min`, `p50`, `p90`, `p95`, `max`, `mean`, `>=16k` / `>=32k` long-context shares, and prefill-to-decode ratio.
- **Block-chained LRU Automatic Prefix Caching (APC) simulation:** models paged KV prefix reuse (`--block-size 16`, `--cache-tokens 262144`) and reports overall & warm-turn hit rates, cache evictions, and multi-turn continuation chain depth.
- **Workload regime classification:** categorizes traffic as `short_context`, `sticky_multiturn_cached`, `decode_heavy_long_context`, or `dynamic_long_context`, with concrete engine recommendations (e.g., when stock prefix caching already wins vs. when decode tuning or prefill acceleration matters).
- **Near-miss prefix breakers.** When a changed value interrupts prefix reuse, `diagnose` reports the message or tools block, token offset, a pattern-masked snippet, and a suggested fix. See `prefix_breakers` in `--json` for the full estimate. By default, the detector looks up to 64 tokens ahead within the changed part for at least 64 matching tokens. It can also recognize longer permutations of the same tool schemas. Moving a value counts only the shared prefix and matching tail. Normalizing case also counts tokens that become identical. Both estimates count whole cache blocks and subtract existing hits. The simulated hit rate stays unchanged.

```bash
kestrel diagnose traffic.jsonl --block-size 16 --cache-tokens 262144
kestrel diagnose traffic.jsonl --json
```

---

## What `kestrel asap` searches

| Stack | Public stock settings evaluated | Kernel-swap noise floor |
| --- | --- | --- |
| **Ollama** (CPU / iGPU / GPU) | Defaults, your existing `OLLAMA_*` env, CPU vs. Vulkan vs. hybrid GPU-prefill, P-core thread pinning, flash attention, `num_batch=1024`, stock `ngram-mod` & `draft-mtp` speculation, and top combinations | Same weights across stock devices (GPU vs. CPU or CPU vs. Vulkan) |
| **vLLM / SGLang** (GPU) | BF16/native baseline (auto-preserves pre-quantized NVFP4/FP8/AWQ checkpoints & multimodal BF16 towers), FP8 + FP8 KV, stock attention swap (`FLASHINFER` vs. `TRITON_ATTN`), chunked prefill (`max_num_batched_tokens`), and speculative decoding (`ngram`, `mtp`, `dspark`, `dflash`/draft models). Pass `--lossless` to exclude all quantization. | Same weights across stock attention backends |
| **llama.cpp / Basalt** | Flash attention, batch/ubatch tuning, optional Q8 KV cache (excluded under `--lossless`), chat sessions | Paired accuracy against baseline |

**Built-in measurement integrity:** GPU server runs use SSE streaming to separate `TTFT (p50/p95)`, `prefill tok/s`, and `decode tok/s`, allocate disjoint unseen prompts across concurrency loads, auto-apply template-specific thinking-off kwargs (`enable_thinking`, `reasoning_effort`, `reasoning_strength`), and flag any cold benchmark with `>1%` prefix-cache hits.

On Linux hosts with **RAPL** or **NVML**, Kestrel also records processor and GPU joules per token alongside throughput and latency.

---

## Swap-control accuracy certification

Running the **exact same weights** on a different stock device or attention backend already flips a small number of answers due to floating-point accumulation order. Kestrel uses that swap as an objective accuracy noise floor:

- **Reference:** stock default serving configuration.
- **Swap control:** identical weights on another stock device or attention backend.
- **Candidate:** a faster configuration being tested.

Every arm answers the same paired tasks. Kestrel computes **exact Wilson 95% confidence intervals** on conditional and unconditional harm rates, **exact two-sided McNemar p-values**, **paired net-delta 95% CIs**, and enforces a **baseline floor-effect guard** (`--min-baseline-rate` / `--min-baseline-mean`, default `0.20`) so tasks where the baseline itself fails cannot spuriously certify with zero harms.

A candidate earns a **PASS** certificate (written as a self-contained HTML file) only when it evaluates at least 200 paired tasks, passes the baseline floor guard, harms no more tasks than the stock kernel swap, and achieves a mean score at least as high. If the fastest setting fails certification, Kestrel falls back to the fastest setting that passed — or leaves your existing setup untouched.

Run certification tools standalone at any time (supports built-in families `grasshopper`, `vole`, `retrieval`, `aggregation`, `summarization`, and `multidoc`):

```bash
# Exact sequential harm-rate thresholds: P(certify | harm >= alpha) <= delta
kestrel certify --family grasshopper --n 40 --alpha 0.05 --delta 0.05

# Evaluate paired outcomes from JSON (baseline_pass / candidate_pass) with Wilson CIs, McNemar p, & floor guard
kestrel certify --family summarization --n 40 --outcomes-json outcomes.json --min-baseline-rate 0.20 --json

# Render a standalone HTML accuracy certificate from task JSONL files
kestrel llm certificate \
  --reference ref.jsonl \
  --swap swap.jsonl \
  --candidate cand.jsonl \
  --setting "FP8 KV cache" \
  --model "Llama-3.1-8B-Instruct" \
  --min-baseline-mean 0.20 \
  --out certificate.html
```

---

## Planning & recipe export

Generate structured serving plans or export exact CLI flags without running a benchmark:

```bash
# List serving plans for vLLM, SGLang, Ollama, or TensorRT-LLM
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
| `kestrel diagnose <capture.jsonl>` | Offline traffic & block-chained LRU prefix-cache profiler with workload regime verdict and near-miss prefix-breaker root cause |
| `kestrel asap [model]` | Detect stack, benchmark settings, certify accuracy, write HTML certificates |
| `kestrel optimize --model <id>` | Generate serving plans and export recipes (`vllm`, `sglang`, `ollama`, `trtllm`, `llamacpp`, `basalt`) |
| `kestrel certify` | Sequential swap-control harm thresholds, Wilson 95% CIs, exact McNemar p-values, and floor-effect guard |
| `kestrel llm serve <work>` | Launch or install the certified winning setup from a `kestrel asap` run |
| `kestrel llm capture <upstream>` | Loopback HTTP proxy that records live requests to JSONL |
| `kestrel llm certificate` | Score task JSONLs against a swap control with Wilson CIs / McNemar p and emit an HTML certificate |
| `kestrel status` | Show version, local machine ID, supported engines, and installed plugins |
| `kestrel plugins` | List plugins discovered via the `openkestrel.plugins` entry-point group |
| `kestrel login` / `logout` / `license` | Store or remove a Kestrel Frontier license token (`0600` local file) |

---

## Open core + Kestrel Frontier

- **Local-only by construction:** Zero telemetry, zero analytics, zero unsolicited network calls. All benchmark traffic stays on loopback (`127.0.0.1`).
- **Zero runtime dependencies:** Built entirely on Python's standard library so it drops cleanly into existing serving environments without dependency conflicts.
- **One CLI, open core + frontier lab plugins:** This repository is 100% Apache-2.0 open source with zero proprietary binaries. For 16k+ long-context GPU fleets, **[Kestrel Frontier](https://llocus.cc/kestrel)** plugs into the exact same `kestrel` CLI via Python's standard `openkestrel.plugins` entry-point group.

## Development & tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Includes [`tests/test_open_repo_hygiene.py`](tests/test_open_repo_hygiene.py), which enforces that no proprietary code, binaries, or secrets enter the open repository.

## License

[Apache-2.0](LICENSE)
