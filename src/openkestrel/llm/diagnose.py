"""Offline traffic profiler and prefix-cache workload diagnostician (`kestrel diagnose`).

Analyzes OpenAI-compatible JSONL request captures (such as those recorded by
`kestrel llm capture`) using only Python's standard library:

- Input prompt-length distribution (min, p50, p90, p95, max, mean, long-context shares)
- Output-length distribution (actual usage when logged, or requested max_tokens cap)
- Block-chained LRU Automatic Prefix Caching (APC) simulation (default 16-token blocks)
- Multi-turn depth & prefix-continuation statistics (and inter-turn gaps when timestamps exist)
- Workload regime classification with concrete serving recommendations
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_BLOCK_SIZE = 16
DEFAULT_CACHE_TOKENS = 262_144
DEFAULT_LONG_THRESHOLD = 16_384

_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]|\n+")


def _flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
                elif item.get("type") in ("image_url", "input_image"):
                    parts.append("<|image|>")
        return "\n".join(parts)
    return str(content)


def _render_request_text(body: dict[str, Any]) -> tuple[str, int]:
    """Return canonical prompt text and user-turn count (1 for completions)."""
    prefix_parts: list[str] = []
    tools = body.get("tools")
    if isinstance(tools, list) and tools:
        prefix_parts.append("<|tools|>" + json.dumps(tools, sort_keys=True, separators=(",", ":")))

    messages = body.get("messages")
    if isinstance(messages, list):
        turns = 0
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "user"))
            if role == "user":
                turns += 1
            text = _flatten_content(msg.get("content"))
            if "tool_calls" in msg and msg["tool_calls"]:
                text += json.dumps(msg["tool_calls"], sort_keys=True, separators=(",", ":"))
            prefix_parts.append(f"<|{role}|>\n{text}\n")
        return "".join(prefix_parts), max(1, turns)

    prompt = body.get("prompt")
    if isinstance(prompt, str):
        prefix_parts.append(prompt)
        return "".join(prefix_parts), 1
    if isinstance(prompt, list) and prompt and all(isinstance(x, str) for x in prompt):
        prefix_parts.append(prompt[0])
        return "".join(prefix_parts), 1
    return "", 0


def pseudo_tokenize(text: str) -> list[str]:
    """Deterministic stdlib BPE-like tokenizer (~4 chars/token) preserving prefix boundaries."""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        piece = match.group(0)
        if len(piece) <= 6:
            tokens.append(piece)
        else:
            # Split long words/identifiers into 4-char BPE-sized chunks
            for i in range(0, len(piece), 4):
                tokens.append(piece[i : i + 4])
    return tokens


def _extract_tokens(
    body: dict[str, Any],
    tokenizer: Any | None = None,
) -> tuple[list[Any], int, str]:
    """Extract token sequence, user-turn count, and tokenization mode."""
    prompt_ids = body.get("prompt_token_ids") or body.get("token_ids")
    if isinstance(prompt_ids, list) and prompt_ids and all(isinstance(x, int) for x in prompt_ids):
        return list(prompt_ids), 1, "logged_token_ids"
    prompt = body.get("prompt")
    if isinstance(prompt, list) and prompt and all(isinstance(x, int) for x in prompt):
        return list(prompt), 1, "logged_token_ids"

    text, turns = _render_request_text(body)
    if not text:
        return [], 0, "empty"
    if tokenizer is not None:
        from openkestrel.llm.tokenization import encode

        return encode(tokenizer, text), turns, "tokenizer"
    return pseudo_tokenize(text), turns, "estimated"


def _extract_output_tokens(
    row: dict[str, Any],
    body: dict[str, Any],
    tokenizer: Any | None = None,
) -> tuple[int | None, str]:
    """Extract observed completion tokens, response text estimate, or max_tokens cap."""
    usage = None
    if isinstance(row.get("usage"), dict):
        usage = row["usage"]
    elif isinstance(row.get("response"), dict) and isinstance(row["response"].get("usage"), dict):
        usage = row["response"]["usage"]
    if usage is not None:
        ct = usage.get("completion_tokens") or usage.get("output_tokens")
        if isinstance(ct, int) and ct >= 0:
            return ct, "observed_usage"

    resp = row.get("response")
    if isinstance(resp, dict):
        choices = resp.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            c0 = choices[0]
            txt = ""
            if isinstance(c0.get("message"), dict):
                txt = _flatten_content(c0["message"].get("content"))
            elif isinstance(c0.get("text"), str):
                txt = c0["text"]
            if txt:
                if tokenizer is not None:
                    from openkestrel.llm.tokenization import encode

                    return len(encode(tokenizer, txt)), "response_text"
                return len(pseudo_tokenize(txt)), "response_text"

    cap = body.get("max_completion_tokens") or body.get("max_tokens")
    if isinstance(cap, int) and cap > 0:
        return cap, "max_tokens_cap"
    return None, "unknown"


def _extract_timestamp(row: dict[str, Any], body: dict[str, Any]) -> float | None:
    for container in (row, body):
        for key in ("timestamp", "ts", "created"):
            val = container.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                return float(val)
    return None


def _percentile(sorted_vals: Sequence[float | int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = (len(sorted_vals) - 1) * q
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _summary_stats(values: Sequence[float | int]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0}
    sv = sorted(values)
    return {
        "min": round(float(sv[0]), 2),
        "p50": round(_percentile(sv, 0.50), 2),
        "p90": round(_percentile(sv, 0.90), 2),
        "p95": round(_percentile(sv, 0.95), 2),
        "max": round(float(sv[-1]), 2),
        "mean": round(sum(sv) / len(sv), 2),
    }


def _block_hash(prev_digest: bytes, block: Sequence[Any]) -> bytes:
    h = hashlib.sha256()
    h.update(prev_digest)
    h.update(b"|")
    for tok in block:
        if isinstance(tok, int):
            h.update(tok.to_bytes(4, "little", signed=True))
        else:
            b = str(tok).encode("utf-8", "replace")
            h.update(len(b).to_bytes(2, "little", signed=False))
            h.update(b)
    return h.digest()


def classify_workload(
    *,
    p95_prompt_tokens: float,
    mean_prompt_tokens: float,
    prefix_cache_hit_rate: float,
    p50_output_tokens: float | None,
    long_threshold: int = DEFAULT_LONG_THRESHOLD,
) -> dict[str, Any]:
    """Classify serving traffic into a concrete optimization regime."""
    is_long = p95_prompt_tokens >= long_threshold
    out_p50 = p50_output_tokens if p50_output_tokens is not None else 0.0

    if not is_long:
        return {
            "regime": "short_context",
            "prefix_caching_recommended": prefix_cache_hit_rate >= 0.25,
            "prompt_pruning_fit": "not_needed",
            "summary": (
                f"Prompts stay below {long_threshold:,} tokens (p95={p95_prompt_tokens:.0f}); "
                "standard engine tuning (quantization, attention backend, speculative decoding) dominates."
            ),
            "recommendations": [
                "Run `kestrel asap` to benchmark stock FP8 / KV cache / attention backend / speculative decoding.",
                (
                    "Keep engine prefix caching enabled (`--enable-prefix-caching` / RadixAttention)."
                    if prefix_cache_hit_rate >= 0.25
                    else "Prefix reuse is low; disable prefix caching only during cold benchmarks."
                ),
            ],
        }

    if prefix_cache_hit_rate >= 0.35:
        return {
            "regime": "sticky_multiturn_cached",
            "prefix_caching_recommended": True,
            "prompt_pruning_fit": "avoid_on_warm_turns",
            "summary": (
                f"Long-context traffic (p95={p95_prompt_tokens:.0f} tok) with high prefix reuse "
                f"({prefix_cache_hit_rate * 100:.1f}% simulated block hit rate). Stock engine prefix caching "
                "already eliminates most warm-turn prefill; query-dependent prompt pruning would break KV cache reuse."
            ),
            "recommendations": [
                "Enable engine Automatic Prefix Caching (`--enable-prefix-caching` in vLLM or RadixAttention in SGLang).",
                "Do NOT apply query-dependent prompt pruning on warm multi-turn requests — it invalidates shared prefix blocks.",
                "Run `kestrel asap` to tune KV cache dtype (FP8 KV) and decode-side acceleration while preserving append-only prefixes.",
            ],
        }

    if out_p50 >= 1024:
        return {
            "regime": "decode_heavy_long_context",
            "prefix_caching_recommended": prefix_cache_hit_rate >= 0.15,
            "prompt_pruning_fit": "moderate",
            "summary": (
                f"Long-context traffic (p95={p95_prompt_tokens:.0f} tok) with low prefix reuse "
                f"({prefix_cache_hit_rate * 100:.1f}%) and long generations (p50 output={out_p50:.0f} tok). "
                "Decode bandwidth dominates total request time; prefill-only savings yield smaller end-to-end gains."
            ),
            "recommendations": [
                "Prioritize decode throughput and KV bandwidth: FP8 KV cache, speculative decoding (MTP/ngram/drafter), and chunked prefill.",
                "Run `kestrel asap` with your captured JSONL to measure end-to-end throughput at production output lengths.",
            ],
        }

    return {
        "regime": "dynamic_long_context",
        "prefix_caching_recommended": False,
        "prompt_pruning_fit": "strong",
        "summary": (
            f"Dynamic long-context traffic (p95={p95_prompt_tokens:.0f} tok, mean={mean_prompt_tokens:.0f} tok) "
            f"with low prefix reuse ({prefix_cache_hit_rate * 100:.1f}%) and prefill-dominated output lengths "
            f"(p50 output={out_p50:.0f} tok). Typical of RAG batches, document review, and fresh tool outputs."
        ),
        "recommendations": [
            "Stock prefix caching provides minimal benefit because prompts rarely share long prefixes.",
            "Optimize prefill compute and KV memory footprint via `kestrel optimize --context ...` and `kestrel asap --traffic <file>`.",
            "Strong candidate for long-context prefill acceleration (such as Kestrel Frontier plugins) alongside FP8 KV cache.",
        ],
    }


def diagnose_records(
    lines: Iterable[str],
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    cache_tokens: int = DEFAULT_CACHE_TOKENS,
    long_threshold: int = DEFAULT_LONG_THRESHOLD,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Analyze JSONL request lines and return a complete workload diagnostic report."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if cache_tokens < 0:
        raise ValueError("cache_tokens must be >= 0 (0 means unlimited)")
    if long_threshold <= 0:
        raise ValueError("long_threshold must be positive")

    max_blocks = (cache_tokens // block_size) if cache_tokens > 0 else 0
    cache: OrderedDict[bytes, float | None] = OrderedDict()
    # Map last-block digest -> (chain_depth, last_timestamp) for continuation detection
    chain_depth_by_block: dict[bytes, tuple[int, float | None]] = {}
    min_cont_blocks = max(1, math.ceil(64 / block_size))

    prompt_lengths: list[int] = []
    cached_counts: list[int] = []
    hit_ratios: list[float] = []
    output_lengths: list[int] = []
    output_sources: dict[str, int] = {}
    tok_modes: dict[str, int] = {}
    user_turns: list[int] = []
    chain_depths: list[int] = []
    inter_turn_gaps: list[float] = []
    high_reuse_reqs = 0
    evictions = 0
    skipped_lines = 0

    for raw_line in lines:
        s = raw_line.strip()
        if not s:
            continue
        try:
            row = json.loads(s)
        except ValueError:
            skipped_lines += 1
            continue
        if not isinstance(row, dict):
            skipped_lines += 1
            continue
        body = row.get("body") or row.get("request") or row
        if not isinstance(body, dict):
            skipped_lines += 1
            continue

        tokens, turns, tok_mode = _extract_tokens(body, tokenizer=tokenizer)
        if not tokens:
            skipped_lines += 1
            continue

        n_tok = len(tokens)
        prompt_lengths.append(n_tok)
        user_turns.append(turns)
        tok_modes[tok_mode] = tok_modes.get(tok_mode, 0) + 1

        out_tok, out_src = _extract_output_tokens(row, body, tokenizer=tokenizer)
        output_sources[out_src] = output_sources.get(out_src, 0) + 1
        if out_tok is not None:
            output_lengths.append(out_tok)

        ts = _extract_timestamp(row, body)

        # Simulate chained block prefix matching (full blocks only, matching PagedAttention APC)
        n_full_blocks = n_tok // block_size
        prev_h = b"\x00" * 32
        matched_blocks = 0
        still_matching = True
        last_matched_h: bytes | None = None
        req_digests: list[bytes] = []

        for b_idx in range(n_full_blocks):
            blk = tokens[b_idx * block_size : (b_idx + 1) * block_size]
            h = _block_hash(prev_h, blk)
            req_digests.append(h)
            if still_matching and h in cache:
                matched_blocks += 1
                last_matched_h = h
                cache.move_to_end(h)
            else:
                still_matching = False
            prev_h = h

        # Insert newly computed blocks into LRU cache
        for h in req_digests[matched_blocks:]:
            if h in cache:
                cache.move_to_end(h)
            else:
                cache[h] = ts
                if max_blocks > 0 and len(cache) > max_blocks:
                    cache.popitem(last=False)
                    evictions += 1

        cached_tok = matched_blocks * block_size
        cached_counts.append(cached_tok)
        ratio = cached_tok / n_tok if n_tok > 0 else 0.0
        hit_ratios.append(ratio)
        if ratio >= 0.50:
            high_reuse_reqs += 1

        # Continuation depth tracking
        depth = 1
        if matched_blocks >= min_cont_blocks and last_matched_h is not None:
            prev_depth, prev_ts = chain_depth_by_block.get(last_matched_h, (1, None))
            depth = prev_depth + 1
            if ts is not None and prev_ts is not None and ts >= prev_ts:
                inter_turn_gaps.append(ts - prev_ts)
        chain_depths.append(depth)
        if req_digests:
            # Record every tail boundary at full request end for future follow-up turns
            chain_depth_by_block[req_digests[-1]] = (depth, ts)
            if len(req_digests) >= min_cont_blocks:
                # Also index second-to-last block since final block often ends with a new user query
                chain_depth_by_block[req_digests[-2]] = (depth, ts)

    n_req = len(prompt_lengths)
    if n_req == 0:
        raise ValueError("No valid OpenAI-compatible requests found in input JSONL")

    total_prompt = sum(prompt_lengths)
    total_cached = sum(cached_counts)
    overall_hit_rate = total_cached / total_prompt if total_prompt > 0 else 0.0
    warm_ratios = hit_ratios[1:] if n_req > 1 else []
    warm_hit_rate = (
        sum(cached_counts[1:]) / max(1, sum(prompt_lengths[1:])) if n_req > 1 else 0.0
    )

    p_stats = _summary_stats(prompt_lengths)
    o_stats = _summary_stats(output_lengths) if output_lengths else None
    long_16k = sum(1 for x in prompt_lengths if x >= 16_384)
    long_32k = sum(1 for x in prompt_lengths if x >= 32_768)
    long_thresh = sum(1 for x in prompt_lengths if x >= long_threshold)

    prefill_to_decode = (
        round(p_stats["mean"] / max(1.0, o_stats["mean"]), 2) if o_stats is not None else None
    )

    verdict = classify_workload(
        p95_prompt_tokens=p_stats["p95"],
        mean_prompt_tokens=p_stats["mean"],
        prefix_cache_hit_rate=overall_hit_rate,
        p50_output_tokens=o_stats["p50"] if o_stats is not None else None,
        long_threshold=long_threshold,
    )

    return {
        "requests": n_req,
        "skipped_lines": skipped_lines,
        "tokenization_modes": tok_modes,
        "simulation": {
            "block_size": block_size,
            "cache_tokens": cache_tokens,
            "cache_evictions": evictions,
            "long_threshold": long_threshold,
        },
        "prompt_tokens": {
            **p_stats,
            "total": total_prompt,
            "share_ge_16k": round(long_16k / n_req, 4),
            "share_ge_32k": round(long_32k / n_req, 4),
            "share_ge_threshold": round(long_thresh / n_req, 4),
        },
        "output_tokens": {
            **(o_stats or {}),
            "count": len(output_lengths),
            "sources": output_sources,
        },
        "prefill_to_decode_ratio": prefill_to_decode,
        "prefix_cache": {
            "hit_rate": round(overall_hit_rate, 4),
            "warm_hit_rate": round(warm_hit_rate, 4),
            "cached_tokens_total": total_cached,
            "mean_request_hit_ratio": round(sum(hit_ratios) / n_req, 4),
            "share_requests_ge_50pct_cached": round(high_reuse_reqs / n_req, 4),
            "warm_requests_sampled": len(warm_ratios),
        },
        "sessions": {
            "mean_user_turns": round(sum(user_turns) / n_req, 2),
            "max_user_turns": max(user_turns),
            "mean_prefix_chain_depth": round(sum(chain_depths) / n_req, 2),
            "max_prefix_chain_depth": max(chain_depths),
            "inter_turn_gap_s": _summary_stats(inter_turn_gaps) if inter_turn_gaps else None,
        },
        "diagnosis": verdict,
    }


def diagnose_file(
    path: Path,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    cache_tokens: int = DEFAULT_CACHE_TOKENS,
    long_threshold: int = DEFAULT_LONG_THRESHOLD,
    tokenizer_path: str | None = None,
) -> dict[str, Any]:
    """Read a JSONL traffic capture from disk and run `diagnose_records`."""
    tok = None
    if tokenizer_path:
        from openkestrel.llm.tokenization import load_tokenizer

        tok = load_tokenizer(tokenizer_path)
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        report = diagnose_records(
            fh,
            block_size=block_size,
            cache_tokens=cache_tokens,
            long_threshold=long_threshold,
            tokenizer=tok,
        )
    report["source"] = str(path)
    return report
