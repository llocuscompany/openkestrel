# OpenKestrel (`v0.3.1`)

**Open-source (Apache-2.0) zero-dependency LLM serving appliance, prefix-aware multi-model OpenAI + Anthropic gateway (`PASTree`), and statistical swap-control certification toolkit.**

> **Open-Source vs. Licensed Scope:** `openkestrel` (this Apache-2.0 repository) ships the zero-dependency appliance CLI/installer, supervised multi-model OpenAI + Anthropic `/v1/messages` gateway, `PASTree` prefix-aware router, driver-matched `vLLM`/`SGLang` (Tier 2) and `llama-server` (Tier 3) orchestration, traffic diagnostics, and certification tooling. Proprietary Blackwell `SM100/103` custom kernels (e.g., 763B on 2× B200, fused lossless-unpack GEMV, 1-RTT NVLink P2P) ship separately in the licensed `kestrel-frontier` plugin (Tier 1) and are **not** included in this open-source core.

> **Permanent Invariant — Zero Weight Mutation:** OpenKestrel **never** quantizes, re-quantizes, prunes, or modifies checkpoint weights at load time or runtime. Every worker serves the exact unmodified upstream checkpoint you specify and logs `{engine, engine_version, checkpoint_id, checkpoint_revision, weight_mutation: "none (unmodified)"}`.

---

## One-Line Appliance Install (Zero Host Python / Conda / CUDA Toolkit Needed)

**Linux / macOS (Apple Silicon) — pinned `v0.3.1` release with SHA-256 verification:**
```bash
curl -fsSL https://raw.githubusercontent.com/llocuscompany/openkestrel/v0.3.1/install.sh | sh
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/llocuscompany/openkestrel/v0.3.1/install.ps1 | iex
```

`install.sh` bootstraps standalone `uv` + an isolated Python 3.12 runtime under `~/.kestrel/`, downloads the pinned `v0.3.1` wheel from GitHub Releases and verifies its SHA-256 checksum before installing (never pulling floating `main` unless you explicitly override `KESTREL_INSTALL_REF`), detects your NVIDIA driver (`>= 580` CUDA 13 auto wheels, `535–579` pinned CUDA 12.9 `vllm==0.32.0`, `< 535` upgrade warning + `llama.cpp` fallback), collects zero telemetry, and runs `kestrel doctor`.

---

## Serve Any Unmodified Model in One Command

```bash
# Foreground server (OpenAI /v1/chat/completions + native Anthropic /v1/messages + /metrics)
kestrel serve Qwen/Qwen2.5-7B-Instruct

# Multi-model supervised background daemon behind one URL with crash-recovery watchdog
kestrel up --models Qwen/Qwen2.5-7B-Instruct,Qwen/Qwen2.5-Coder-7B-Instruct --port 8000
kestrel metrics
kestrel down

# Install user-level systemd (Linux) or launchd (macOS) service
kestrel up Qwen/Qwen2.5-7B-Instruct --install-service
```

### Use Immediately with Claude Code, Anthropic SDK, or OpenAI SDK

```bash
# Create a salted PBKDF2-HMAC-SHA256 API key (secret shown once, never stored in plaintext)
kestrel key --create --label dev --rpm 120 --expires 30d

# Optional: expose on Tailscale/WireGuard VPN or public TLS
kestrel api expose --mode vpn --self-signed

# Point Claude Code / Anthropic SDK at OpenKestrel
export ANTHROPIC_BASE_URL=http://127.0.0.1:8000
export ANTHROPIC_API_KEY=ksk_...

# Point OpenAI SDK at OpenKestrel
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=ksk_...
```

---

## Hardware Discovery, Recommendations & Deterministic 3-Tier Fallback

```bash
kestrel doctor      # Inspect GPUs (Ampere/Ada/Hopper/Blackwell SM100/103/120/121, Apple Silicon, WSL2), driver tier, backends, cloud
kestrel recommend   # Unmodified upstream checkpoints sized to your machine's VRAM/RAM
kestrel packs       # Show OpenKestrel + licensed Kestrel Frontier acceleration packs
```

| Tier | Condition | Engine | License |
|---|---|---|---|
| **Tier 1** | Blackwell `SM100/103` + `kestrel-frontier` plugin installed | `kestrel-frontier` (unmodified checkpoint) | Commercial plugin (separate) |
| **Tier 2** | Linux + NVIDIA GPU (`driver >= 535`) or macOS `vllm-metal` | `vllm` / `sglang` (driver-matched wheels) | Apache-2.0 (this repo) |
| **Tier 3** | GGUF checkpoint, CPU-only, Apple Silicon, WSL2, or driver `< 535` | `llama-server` (`llama.cpp` prebuilt binary) | Apache-2.0 (this repo) |

Mixed-generation multi-GPU hosts (e.g., RTX 5090 + RTX 4090) automatically isolate workers per GPU generation so incompatible CUDA architectures never share a tensor-parallel group.

---

## Verified Receipts Included in This Repository

Every open-source appliance and router claim is backed by raw JSON/JSONL receipts in this repo, with exact hardware/model scope and caveats preserved:

- **Blank-Box Appliance Smoke & Recovery** ([`docs/appliance_e2e_l4_receipt.json`](docs/appliance_e2e_l4_receipt.json)): Clean `ubuntu:24.04` container on **`1× NVIDIA L4 (24 GB)`** serving **`Qwen/Qwen2.5-0.5B-Instruct`** (smoke-test model, not 763B) — `64.25 s` `install.sh` bootstrap, `401` unauthenticated gate, zero plaintext API key written to disk, OpenAI + native Anthropic `/v1/messages` SSE verified, and `53.05 s` automatic recovery after forced worker `kill -9`.
- **`PASTree` Interleaved A/B/A/B Multi-GPU Routing** ([`benchmarks/results/pastree_v031_clean_abab_2xh100.json`](benchmarks/results/pastree_v031_clean_abab_2xh100.json)): **`2× NVIDIA H100 80GB`** serving **`Qwen4-35B-A3B-FP8`** (`64/64` exact SHA/token parity, `max_tokens=32`) vs. round-robin `vLLM`:
  - **Where `PASTree` wins:** overall prefix-cache hit rate `66.33%` vs. `50.26%` (`+16.07 pp`), follow-up turns `87.92%` vs. `66.61%` (`+21.31 pp`), total makespan `5.653 s` vs. `7.123 s` (`1.26×`), end-to-end latency p95 `744.1 ms` vs. `1110.9 ms` (`1.493×`).
  - **Candid boundaries:** HTTP proxy hop adds `3.20 ms` median (`0.313 ms` router dispatch); on short `max_tokens=32` turns, overall TTFT p95 is near parity (`1.017×`, with Block 1 follow-up TTFT p50 `0.994×` / p95 `0.954×`).

---

## Optimization, Prefix-Cache Diagnostics & Swap-Control Certification

All existing `v0.2.x` workflows remain first-class (now strictly honoring Zero Weight Mutation):

```bash
kestrel diagnose traffic.jsonl --json
kestrel optimize --engine vllm --model Qwen/Qwen3-32B --decisive-first --json
kestrel asap --explain
kestrel certify --family grasshopper --n 40
kestrel llm capture http://127.0.0.1:8000 --minutes 15 --out traffic.jsonl
```

---

## License

Apache-2.0 — see [LICENSE](LICENSE).
