# OpenKestrel (`v0.3.0`)

**Zero-dependency LLM serving appliance, prefix-aware multi-model OpenAI + Anthropic gateway, and statistical swap-control certification toolkit.**

> **Permanent Invariant — Zero Weight Mutation:** OpenKestrel **never** quantizes, re-quantizes, prunes, or modifies checkpoint weights at load time or runtime. Every worker serves the exact unmodified upstream checkpoint you specify and logs `{engine, engine_version, checkpoint_id, checkpoint_revision, weight_mutation: "none (unmodified)"}`.

---

## One-Line Appliance Install (Zero Host Python / Conda / CUDA Toolkit Needed)

**Linux / macOS (Apple Silicon):**
```bash
curl -fsSL https://raw.githubusercontent.com/llocuscompany/openkestrel/main/install.sh | sh
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/llocuscompany/openkestrel/main/install.ps1 | iex
```

`install.sh` bootstraps standalone `uv` + an isolated Python 3.12 runtime under `~/.kestrel/`, detects your NVIDIA driver (`>= 580` CUDA 13 auto wheels, `535–579` pinned CUDA 12.9 `vllm==0.32.0`, `< 535` upgrade warning + `llama.cpp` fallback), and runs `kestrel doctor`.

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

| Tier | Condition | Engine |
|---|---|---|
| **Tier 1** | Blackwell `SM100/103` + licensed `kestrel-frontier` plugin | `kestrel-frontier` (unmodified checkpoint) |
| **Tier 2** | Linux + NVIDIA GPU (`driver >= 535`) or macOS `vllm-metal` | `vllm` / `sglang` (driver-matched wheels) |
| **Tier 3** | GGUF checkpoint, CPU-only, Apple Silicon, WSL2, or driver `< 535` | `llama-server` (`llama.cpp` prebuilt binary) |

Mixed-generation multi-GPU hosts (e.g., RTX 5090 + RTX 4090) automatically isolate workers per GPU generation so incompatible CUDA architectures never share a tensor-parallel group.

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
