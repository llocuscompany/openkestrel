# Case Study: Prefix Reuse Collapse in Multi-Turn Coding Agents

Inspired by our lab's LK040 reproduction on a 5-turn `mini-SWE-agent` (`pytest-dev__pytest-7982`) trace, this self-contained example shows how a single dynamic field at the beginning of a system prompt (such as a per-request timestamp, trace ID, or casing change) destroys KV prefix-cache reuse — and how `kestrel diagnose` detects it offline in milliseconds with zero GPU calls.

## Run it

```bash
python examples/prefix_reuse_case_study/generate_demo.py

# 1. Stable prefix (multi-turn coding agent)
kestrel diagnose examples/prefix_reuse_case_study/session_stable.jsonl

# 2. Same prompts, with a per-request timestamp prepended at token 0
kestrel diagnose examples/prefix_reuse_case_study/session_broken_prefix.jsonl
```

## What happens

| Trace | Overall Prefix Hit Rate | Warm Turns (2–5) | Cached / Total Prompt Tokens | Max Chain Depth |
| --- | ---: | ---: | ---: | ---: |
| `session_stable.jsonl` | **77.35%** | **93.58%** | `7,264 / 9,391` | `5` |
| `session_broken_prefix.jsonl` | **0.68%** | **0.82%** | `64 / 9,481` | `1` |

In `session_broken_prefix.jsonl`, only the single leading 16-token block preceding the changing timestamp digit matches across turns (`64` cached tokens total); every downstream KV block hash breaks immediately, collapsing warm prefix reuse from **93.58% → 0.82%**.

## Takeaway

Before tuning engine flags or buying more GPUs, run `kestrel diagnose <capture.jsonl>` on real traffic. Moving dynamic fields (timestamps, request IDs, user metadata) to the **end** of the prompt — or stabilizing system prefixes — routinely recovers **70–90% prefix cache reuse** with zero model changes.
