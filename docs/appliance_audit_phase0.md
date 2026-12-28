# OpenKestrel Phase 0 Forensic Audit (Pre-v0.3.0 Baseline)

Executed **before writing any new code**, on a blank `ubuntu:24.04` container with `1× NVIDIA L4` (`driver 620.70.10`, `23,034 MiB`) and **libcuda passthrough only** (no `nvcc`, no CUDA toolkit, no `vLLM`, no `SGLang`; Modal App `ap-WRu5GaU84jhbmWosmO4Ni0`, `6.76s`, `$0.0015`).

## 1. Blank-Machine Truth Table (What Actually Broke)

| Check | Command | Exit Code | Observed Result |
|---|---|---:|---|
| Blank OS + Driver | `nvidia-smi` / `which nvcc` | `0` | `Ubuntu 24.04.5 LTS`, `NVIDIA L4` (`620.70.10`), `NO_NVCC`, `vllm` & `sglang` absent |
| PyPI Install | `pip install openkestrel` | **`1` (FAIL)** | `ERROR: No matching distribution found for openkestrel` (PyPI HTTP `404` — never published) |
| GitHub `v0.2.1` Install | `pip install git+...@v0.2.1` | `0` | Installed `openkestrel-0.2.1` (zero deps) |
| `kestrel serve` | `kestrel serve Qwen/Qwen2.5-0.5B-Instruct` | **`2` (FAIL)** | `invalid choice: 'serve'` — command did not exist in `openkestrel` |
| `kestrel doctor` | `kestrel doctor` | **`2` (FAIL)** | `invalid choice: 'doctor'` — command did not exist in `openkestrel` |
| `kestrel packs` | `kestrel packs` | **`2` (FAIL)** | `invalid choice: 'packs'` — command did not exist in `openkestrel` |

## 2. Real-GPU vs. Mocked-CI Audit
- **`openkestrel` `v0.2.1` (`5` test files):** 100% CPU unit tests or local `ThreadingHTTPServer` mocks (`_MockSSEServer`); **0** real-GPU worker tests; `MultiGpuGateway`, `PrefixAwareRouter`, and `PASTree` did not exist in `openkestrel`.
- **Private `Kestrel` (`PR #25..#32`):** `test_cli_devex_and_packs.py`, `test_multigpu_tier123.py`, `test_multiturn_router_and_proxy.py`, and `test_pastree.py` all run against mocked HTTP workers / `FakeMegaSpecBackend` in CI (real-GPU runs were only in standalone Modal benchmark scripts).

## 3. Release & Website Visibility Parity
- `v0.2.1` (`00b7ccd`) IS merged to `llocuscompany/openkestrel` `main` and tagged on GitHub Releases, **NOT live on PyPI (`HTTP 404`)**, and does **NOT** include `kestrel serve`, `kestrel doctor`, `kestrel packs`, `MultiGpuGateway`, `PrefixAwareRouter`, or `PASTree`.
- `llocus.cc/kestrel` (`llocus-website/src/app/kestrel/page.tsx`) still shows stale copy referencing only `kestrel asap`, `optimize`, `certify`, and `Subquadratizer`.

## 4. Protocol, Auth & Zero Weight Mutation Audit
- `/v1/chat/completions` serving gateway, `/v1/messages`, `/v1/messages/count_tokens`, salted hashed API keys, TLS/exposure CLI, and daemon crash recovery were **all missing (`0%`)** in `openkestrel` `v0.2.1`.
- **Zero Weight Mutation audit catch:** `src/openkestrel/llm/optimize.py` lines `206–339` generated load-time `"quantization": "fp8"` and `"quantization": "awq"` candidates for BF16 checkpoints. Stripped and guarded in `v0.3.0`.
