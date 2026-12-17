"""Offline traffic profiler and prefix-cache workload diagnostician (`kestrel diagnose`).

Analyzes OpenAI-compatible JSONL request captures (such as those recorded by
`kestrel llm capture`) using only Python's standard library:

- Input prompt-length distribution (min, p50, p90, p95, max, mean, long-context shares)
- Output-length distribution (actual usage when logged, or requested max_tokens cap)
- Block-chained LRU Automatic Prefix Caching (APC) simulation (default 16-token blocks)
- Multi-turn depth & prefix-continuation statistics (and inter-turn gaps when timestamps exist)
- Near-miss prefix-breaker root cause: divergence point (role/index, token offset, redacted
  snippet) and the prompt tokens recoverable if the volatile span were stabilized
- Workload regime classification with concrete serving recommendations
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, NamedTuple, Sequence

DEFAULT_BLOCK_SIZE = 16
DEFAULT_CACHE_TOKENS = 262_144
DEFAULT_LONG_THRESHOLD = 16_384
DEFAULT_BREAKER_MIN_TAIL = 64
DEFAULT_BREAKER_WINDOW = 64
DEFAULT_BREAKER_TOKEN_BUDGET = 262_144
DEFAULT_BREAKER_SPAN_PROBE = 64
DEFAULT_BREAKER_TOP_N = 5
BREAKER_ANCHOR_TOKENS = 8
BREAKER_PROBE_SEGMENTS = 4
BREAKER_INDEX_CAPACITY = 8_192
BREAKER_MAX_CANDIDATES = 3
_BREAKER_SNIPPET_LIMIT = 48
_BREAKER_CONTEXT_TOKENS = 4
_BREAKER_CONTEXT_WINDOW = 64  # Include the label even for a key split into many short tokens.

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


class _Segment(NamedTuple):
    """One tokenizable prompt part (`tools`, or a single message) with its token span."""

    label: str
    role: str
    role_index: int
    message_index: int | None
    start: int
    end: int
    digest: bytes | None


def _prompt_segment(token_count: int) -> _Segment:
    return _Segment("prompt", "prompt", 0, None, 0, token_count, None)


def _render_segments(
    body: dict[str, Any],
) -> tuple[list[tuple[str, str, int, int | None, str]], int]:
    """Return per-part `(label, role, role_index, message_index, text)` and user-turn count."""
    parts: list[tuple[str, str, int, int | None, str]] = []
    tools = body.get("tools")
    if isinstance(tools, list) and tools:
        parts.append(
            (
                "tools",
                "tools",
                0,
                None,
                "<|tools|>" + json.dumps(tools, sort_keys=True, separators=(",", ":")),
            )
        )

    messages = body.get("messages")
    if isinstance(messages, list):
        turns = 0
        role_counts: dict[str, int] = {}
        for message_index, msg in enumerate(messages):
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "user"))
            if role == "user":
                turns += 1
            text = _flatten_content(msg.get("content"))
            if "tool_calls" in msg and msg["tool_calls"]:
                text += json.dumps(msg["tool_calls"], sort_keys=True, separators=(",", ":"))
            role_index = role_counts.get(role, 0)
            role_counts[role] = role_index + 1
            parts.append(
                (
                    f"{role}[{role_index}]",
                    role,
                    role_index,
                    message_index,
                    f"<|{role}|>\n{text}\n",
                )
            )
        return parts, max(1, turns)

    prompt = body.get("prompt")
    if isinstance(prompt, list) and prompt and all(isinstance(x, str) for x in prompt):
        prompt = prompt[0]
    if isinstance(prompt, str):
        parts.append(("prompt", "prompt", 0, None, prompt))
        return parts, 1
    return [], 0


def _render_request_text(body: dict[str, Any]) -> tuple[str, int]:
    """Return canonical prompt text and user-turn count (1 for completions)."""
    parts, turns = _render_segments(body)
    return "".join(part[4] for part in parts), turns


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


def _extract_prompt(
    body: dict[str, Any],
    tokenizer: Any | None = None,
) -> tuple[list[Any], int, str, list[_Segment]]:
    """Extract token sequence, user-turn count, tokenization mode, and prompt segment map."""
    prompt_ids = body.get("prompt_token_ids") or body.get("token_ids")
    if isinstance(prompt_ids, list) and prompt_ids and all(isinstance(x, int) for x in prompt_ids):
        tokens = list(prompt_ids)
        return tokens, 1, "logged_token_ids", [_prompt_segment(len(tokens))]
    prompt = body.get("prompt")
    if isinstance(prompt, list) and prompt and all(isinstance(x, int) for x in prompt):
        tokens = list(prompt)
        return tokens, 1, "logged_token_ids", [_prompt_segment(len(tokens))]

    parts, turns = _render_segments(body)
    if not parts:
        return [], 0, "empty", []
    rendered_text = any(part[4] for part in parts)

    def segment_digest(label: str, text: str) -> bytes:
        # The detector can safely skip a long tools block only for a permutation
        # of the same schemas. Keep the original order in the simulated prompt.
        if label == "tools":
            schemas = (
                json.dumps(tool, sort_keys=True, separators=(",", ":")) for tool in body["tools"]
            )
            text = ",".join(sorted(schemas))
        return hashlib.sha256(text.encode("utf-8", "replace")).digest()

    if tokenizer is None:
        tokens: list[Any] = []
        segments: list[_Segment] = []
        for label, role, role_index, message_index, text in parts:
            start = len(tokens)
            tokens.extend(pseudo_tokenize(text))
            segments.append(
                _Segment(
                    label,
                    role,
                    role_index,
                    message_index,
                    start,
                    len(tokens),
                    segment_digest(label, text),
                )
            )
        if not tokens:
            # Whitespace-only prompts keep their historical accounting ("estimated").
            return ([], turns, "estimated", []) if rendered_text else ([], 0, "empty", [])
        return tokens, turns, "estimated", segments

    from openkestrel.llm.tokenization import encode

    tokens = encode(tokenizer, "".join(part[4] for part in parts))
    if not tokens:
        return ([], turns, "tokenizer", []) if rendered_text else ([], 0, "empty", [])
    segments = []
    offset = 0
    for label, role, role_index, message_index, text in parts:
        start = offset
        offset += len(encode(tokenizer, text))
        segments.append(
            _Segment(
                label,
                role,
                role_index,
                message_index,
                start,
                offset,
                segment_digest(label, text),
            )
        )
    if offset != len(tokens):
        # Cross-boundary merges shifted the per-part offsets; keep attribution honest.
        segments = [_prompt_segment(len(tokens))]
    return tokens, turns, "tokenizer", segments


def _extract_tokens(
    body: dict[str, Any],
    tokenizer: Any | None = None,
) -> tuple[list[Any], int, str]:
    """Extract token sequence, user-turn count, and tokenization mode."""
    tokens, turns, mode, _segments = _extract_prompt(body, tokenizer=tokenizer)
    return tokens, turns, mode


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


class _Candidate(NamedTuple):
    """A retained request that later requests can be compared against."""

    index: int
    tokens: Sequence[Any]
    segments: Sequence[_Segment]


def _common_prefix(
    a: Sequence[Any],
    b: Sequence[Any],
    i: int = 0,
    j: int = 0,
    chunk: int = 256,
) -> int:
    """Length of the shared prefix of `a[i:]` and `b[j:]` (chunked slice compares, C speed)."""
    n = min(len(a) - i, len(b) - j)
    k = 0
    while k < n:
        step = min(chunk, n - k)
        if a[i + k : i + k + step] == b[j + k : j + k + step]:
            k += step
            continue
        while k < n and a[i + k] == b[j + k]:
            k += 1
        break
    return k


_UUID_SPAN_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_TIMESTAMP = r"\d{4}-\d{2}-\d{2}(?:[T ]?\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?"
_DATE_SPAN_RE = re.compile(_TIMESTAMP + r"|\d{1,2}:\d{2}(?::\d{2})?")
_DIGIT_SPAN_RE = re.compile(r"\d{2,}")
_HEX_SPAN_RE = re.compile(r"[0-9a-fA-F]{12,}")

_KEY_LABEL = (
    r"(?:api[-_ ]?key|secret(?:[-_ ]?key)?|(?:access[-_ ]?)?token|\bkey)"
    r"""["']?\s*[:=]\s*[(\["']?"""
)
_KEY_VALUE = r"[A-Za-z0-9_~+/=-]+(?:\.[A-Za-z0-9_~+/=-]+)*"
_REDACT_RE = re.compile(
    rf"(?P<uuid>{_UUID_SPAN_RE.pattern})"
    rf"|(?P<timestamp>{_TIMESTAMP})"
    # A key prefix or credential label is enough evidence even for short values.
    rf"|(?i:{_KEY_LABEL}(?:bearer\s*)?|bearer\s*)"
    rf"(?P<credential>{_KEY_VALUE})"
    rf"|(?P<opaque>(?i:\bsk[-_]){_KEY_VALUE}|[A-Za-z0-9_-]{{40,}})"
    r"|(?P<hex>0x[0-9a-fA-F]{6,}|[0-9a-fA-F]{16,})"
    r"|(?P<num>\d{8,})"
)

_KIND_NOUNS = {
    "tools_block": "tools block",
    "casing": "casing difference",
    "volatile_timestamp": "timestamp",
    "volatile_id": "identifier",
    "volatile_number": "number",
    "lexical": "text span",
}


def _redact(tokens: Sequence[Any], start: int = 0, end: int | None = None) -> str:
    """Mask reconstructed values, including ones split by the snippet boundaries."""
    if end is None:
        end = len(tokens)
    if start >= end:
        return ""
    base = max(0, start - _BREAKER_CONTEXT_WINDOW)
    pieces = [str(tok) for tok in tokens[base : end + _BREAKER_CONTEXT_WINDOW]]
    # A single word splits into four-letter chunks only above six letters.
    # Keep known breaks, including a four-letter word followed by "sk-".
    for i, piece in enumerate(pieces[:-1]):
        if not (piece.isalpha() and pieces[i + 1].isalpha()):
            continue
        continuation = i > 0 and pieces[i - 1].isalpha() and len(pieces[i - 1]) == 4
        if len(piece) != 4 or (not continuation and len(pieces[i + 1]) <= 2):
            pieces[i] += " "
    text = "".join(pieces)
    left = sum(map(len, pieces[: start - base]))
    right = left + sum(map(len, pieces[start - base : end - base]))
    parts = []
    for match in _REDACT_RE.finditer(text):
        if match.end() <= left:
            continue
        # Leave a credential's label visible when it falls inside the snippet.
        if match.lastgroup == "credential":
            value_start, kind = match.start("credential"), "opaque"
        else:
            value_start = match.start()
            kind = "num" if match[0].isdigit() else match.lastgroup
        if value_start >= right:
            break
        parts.append(text[left:value_start])
        parts.append(f" <{kind}> ")
        left = match.end()
    parts.append(text[left:right])
    rendered = " ".join("".join(parts).split())
    if len(rendered) > _BREAKER_SNIPPET_LIMIT:
        rendered = rendered[: _BREAKER_SNIPPET_LIMIT - 1] + "…"
    return rendered


def _classify_span(
    segment_label: str,
    before_text: str,
    after_text: str,
    prefix: str,
    suffix: str,
) -> str:
    if segment_label == "tools":
        return "tools_block"
    if before_text and after_text and before_text != after_text:
        if before_text.lower() == after_text.lower():
            return "casing"
    # Reconstruct each side independently. A deletion has no value on the new
    # side, and a nearby unchanged ID or timestamp must not determine the kind.
    for value in (after_text, before_text):
        if not value:
            continue
        text = prefix + value + suffix
        start, end = len(prefix), len(prefix) + len(value)
        for pattern, kind in ((_UUID_SPAN_RE, "volatile_id"), (_DATE_SPAN_RE, "volatile_timestamp")):
            if any(m.start() < end and m.end() > start for m in pattern.finditer(text)):
                return kind
    span_text = before_text + after_text
    if _DIGIT_SPAN_RE.search(span_text):
        return "volatile_number"
    if _HEX_SPAN_RE.search(span_text):
        return "volatile_id"
    return "lexical"


def _breaker_hint(kind: str, segment: str, before: str, after: str, token_index: int) -> str:
    if kind == "tools_block":
        return (
            "Emit `tools` in a canonical order (sort JSON keys and list order) so the leading "
            "schema block stays byte-identical across requests."
        )
    if kind == "casing":
        return (
            f"`{segment}` differs only by casing at token {token_index} ('{before}' -> '{after}'); "
            "normalize it so the first block hash stays stable."
        )
    if kind.startswith("volatile_"):
        return (
            f"Move the per-request {_KIND_NOUNS.get(kind, 'value')} out of `{segment}` (or bucket it) "
            "and append it after the static prefix instead of leading the prompt."
        )
    return (
        f"`{segment}` diverges at token {token_index} ('{before}' -> '{after}'); if that span is "
        "volatile (per-request id, timestamp, or retried text), stabilize it or move it after the "
        "static prefix so the matching tail can still hit the block cache."
    )


class _PrefixBreakerDetector:
    """Find requests that lose block-cache reuse to an early volatile span (near-miss prefix).

    A request is a near-miss when a later part of its prompt re-converges onto an earlier
    request's prompt tail, but an earlier volatile span (timestamp, id, casing, reordered
    `tools` block) breaks the block chain at the front. Retention is bounded by
    `window` requests and `token_budget` tokens, and candidate discovery uses a
    bounded content index, so total cost stays linear in trace size.
    """

    def __init__(
        self,
        *,
        block_size: int,
        min_tail_tokens: int,
        window: int,
        token_budget: int,
        span_probe: int,
        top_n: int,
    ) -> None:
        self.block_size = max(1, block_size)
        self.min_tail_tokens = max(1, min_tail_tokens)
        self.window = max(1, window)
        self.token_budget = max(0, token_budget)
        self.span_probe = max(0, span_probe)
        self.anchor_size = min(BREAKER_ANCHOR_TOKENS, self.min_tail_tokens)
        self.top_n = max(0, top_n)
        self._candidates: OrderedDict[int, _Candidate] = OrderedDict()
        self._index: OrderedDict[tuple[Any, ...], int] = OrderedDict()
        self._retained_tokens = 0
        self.events = 0
        self.recoverable_tokens = 0
        self.by_segment: dict[str, int] = {}
        self.by_kind: dict[str, int] = {}
        self.top: list[dict[str, Any]] = []

    def feed(
        self,
        index: int,
        tokens: Sequence[Any],
        segments: Sequence[_Segment],
        cached_tokens: int,
    ) -> dict[str, Any] | None:
        """Compare one request against retained candidates, then retain it."""
        keys = self._probe_keys(tokens, segments)
        best: dict[str, Any] | None = None
        best_score: tuple[int, int, int] | None = None
        for candidate in self._lookup(keys):
            event = self._evaluate(index, tokens, segments, candidate, cached_tokens)
            if event is None:
                continue
            score = (
                int(event["recoverable_tokens"]),
                int(event["reconnected_tail_tokens"]),
                candidate.index,
            )
            if best_score is None or score > best_score:
                best, best_score = event, score
        if best is not None:
            self._record(best)
        self._register(index, tokens, segments, keys)
        return best

    def _probe_keys(
        self,
        tokens: Sequence[Any],
        segments: Sequence[_Segment],
    ) -> list[tuple[Any, ...]]:
        """Index overlapping sequences by content, independent of block alignment."""
        width = self.anchor_size
        # Either the first anchor is shared, or the divergence is inside it.
        # In the latter case the next match can start up to span_probe tokens later.
        stop = min(len(tokens) - width + 1, self.span_probe + width)
        hashes = (hash(tuple(tokens[i : i + width])) for i in range(stop))
        keys: list[tuple[Any, ...]] = [("b", h) for h in dict.fromkeys(hashes)]
        for seg in segments[:BREAKER_PROBE_SEGMENTS]:
            if seg.digest is not None:
                keys.append(("s", seg.label, seg.digest))
        return keys

    def _lookup(self, keys: Sequence[tuple[Any, ...]]) -> list[_Candidate]:
        hits: dict[int, int] = {}
        for key in keys:
            cand_id = self._index.get(key)
            if cand_id is None:
                continue
            if cand_id not in self._candidates:
                self._index.pop(key, None)
                continue
            self._index.move_to_end(key)
            hits[cand_id] = hits.get(cand_id, 0) + 1
        if not hits:
            return []
        ranked = sorted(hits.items(), key=lambda item: (-item[1], -item[0]))
        found: list[_Candidate] = []
        for cand_id, _count in ranked[:BREAKER_MAX_CANDIDATES]:
            candidate = self._candidates.get(cand_id)
            if candidate is not None:
                found.append(candidate)
        return found

    def _register(
        self,
        index: int,
        tokens: Sequence[Any],
        segments: Sequence[_Segment],
        keys: Sequence[tuple[Any, ...]],
    ) -> None:
        self._candidates[index] = _Candidate(index, tokens, segments)
        self._retained_tokens += len(tokens)
        for key in keys:
            self._index[key] = index
            self._index.move_to_end(key)
        while len(self._index) > BREAKER_INDEX_CAPACITY:
            self._index.popitem(last=False)
        while self._candidates and (
            len(self._candidates) > self.window
            or (self.token_budget > 0 and self._retained_tokens > self.token_budget)
        ):
            _old_id, old = self._candidates.popitem(last=False)
            self._retained_tokens -= len(old.tokens)

    def _resync(
        self,
        p0: int,
        tokens: Sequence[Any],
        other: Sequence[Any],
        a: _Segment,
        b: _Segment,
    ) -> tuple[int, int, int] | None:
        """Find a verified matching run after a bounded change on either side."""
        # The changed span must stay in one part, even when the tail spans many.
        stop_a = min(a.end, p0 + self.span_probe, len(tokens) - self.min_tail_tokens)
        stop_b = min(b.end, p0 + self.span_probe, len(other) - self.min_tail_tokens)
        if min(stop_a, stop_b) < p0:
            return None

        # Match the entire minimum run at default settings, avoiding repeated
        # short anchors in boilerplate. Include p0 for insertions and deletions.
        width = min(self.min_tail_tokens, DEFAULT_BREAKER_MIN_TAIL)
        anchors: dict[tuple[Any, ...], list[int]] = {}
        for rb in range(p0, stop_b + 1):
            anchors.setdefault(tuple(other[rb : rb + width]), []).append(rb)
        for ra in range(p0, stop_a + 1):
            for rb in anchors.get(tuple(tokens[ra : ra + width]), ()):
                tail = _common_prefix(tokens, other, ra, rb)
                if tail >= max(self.min_tail_tokens, ra - p0, rb - p0):
                    return ra, rb, tail

        # A shared later message alone cannot justify skipping arbitrary content.
        # Only a verified tools permutation may exceed the local search window.
        if a.label == b.label == "tools" and a.digest is not None and a.digest == b.digest:
            tail = _common_prefix(tokens, other, a.end, b.end)
            if tail >= self.min_tail_tokens:
                return a.end, b.end, tail
        return None

    def _evaluate(
        self,
        index: int,
        tokens: Sequence[Any],
        segments: Sequence[_Segment],
        candidate: _Candidate,
        cached_tokens: int,
    ) -> dict[str, Any] | None:
        cand_tokens = candidate.tokens
        if len(tokens) < self.min_tail_tokens or len(cand_tokens) < self.min_tail_tokens:
            return None
        p0 = _common_prefix(tokens, cand_tokens)
        min_len = min(len(tokens), len(cand_tokens))
        if p0 >= min_len:
            return None  # clean extension: no reuse is lost

        div_seg = _segment_at(segments, p0, len(tokens))
        cand_seg = _segment_at(candidate.segments, p0, len(cand_tokens))
        chosen = self._resync(p0, tokens, cand_tokens, div_seg, cand_seg)
        if chosen is None:
            return None

        ra, rb, tail = chosen
        span_cur = ra - p0
        span_cand = rb - p0
        before_text = "".join(str(tok) for tok in cand_tokens[p0:rb])
        after_text = "".join(str(tok) for tok in tokens[p0:ra])
        prefix = "".join(map(str, tokens[max(0, p0 - _BREAKER_CONTEXT_WINDOW) : p0]))
        suffix = "".join(map(str, tokens[ra : ra + min(tail, _BREAKER_CONTEXT_WINDOW)]))
        kind = _classify_span(div_seg.label, before_text, after_text, prefix, suffix)
        # Moving the changed span leaves only the common prefix and tail.
        # Case normalization also makes the changed tokens themselves identical.
        shared = p0 + tail
        if kind == "casing" and span_cur == span_cand and all(
            str(a).lower() == str(b).lower()
            for a, b in zip(tokens[p0:ra], cand_tokens[p0:rb])
        ):
            shared += span_cur
        potential = (shared // self.block_size) * self.block_size
        recoverable = potential - cached_tokens
        if recoverable <= 0:
            return None

        before_snippet = _redact(cand_tokens, p0, rb)
        after_snippet = _redact(tokens, p0, ra)
        return {
            "request_index": index,
            "candidate_request_index": candidate.index,
            "segment": div_seg.label,
            "role": div_seg.role,
            "role_index": div_seg.role_index,
            "message_index": div_seg.message_index,
            "candidate_segment": cand_seg.label,
            "token_offset": p0,
            "token_index": p0 + 1,
            "volatile_span_tokens": span_cur,
            "candidate_volatile_span_tokens": span_cand,
            "resync_token_offset": ra,
            "reconnected_tail_tokens": tail,
            "potential_cached_tokens": potential,
            "actual_cached_tokens": cached_tokens,
            "recoverable_tokens": recoverable,
            "kind": kind,
            "change": {
                "before": before_snippet,
                "after": after_snippet,
                "context": _redact(cand_tokens, max(0, p0 - _BREAKER_CONTEXT_TOKENS), p0),
            },
            "hint": _breaker_hint(kind, div_seg.label, before_snippet, after_snippet, p0 + 1),
        }

    def _record(self, event: dict[str, Any]) -> None:
        self.events += 1
        self.recoverable_tokens += int(event["recoverable_tokens"])
        seg = str(event["segment"])
        kind = str(event["kind"])
        self.by_segment[seg] = self.by_segment.get(seg, 0) + 1
        self.by_kind[kind] = self.by_kind.get(kind, 0) + 1
        if self.top_n:
            self.top.append(event)
            self.top.sort(key=lambda item: (-int(item["recoverable_tokens"]), int(item["request_index"])))
            del self.top[self.top_n :]


def _segment_at(segments: Sequence[_Segment], offset: int, token_count: int) -> _Segment:
    for seg in segments:
        if seg.start <= offset < seg.end:
            return seg
    if segments:
        return segments[-1]
    return _prompt_segment(token_count)


def _prefix_breaker_payload(
    detector: _PrefixBreakerDetector,
    *,
    requests: int,
    total_prompt_tokens: int,
    cached_tokens: int,
) -> dict[str, Any]:
    recoverable = detector.recoverable_tokens
    actual_rate = cached_tokens / total_prompt_tokens if total_prompt_tokens else 0.0
    recoverable_share = recoverable / total_prompt_tokens if total_prompt_tokens else 0.0
    by_segment = dict(sorted(detector.by_segment.items()))
    by_kind = dict(sorted(detector.by_kind.items()))
    advice = None
    if detector.events and requests:
        seg = max(by_segment.items(), key=lambda item: (item[1], item[0]))[0] if by_segment else "prompt"
        kind = max(by_kind.items(), key=lambda item: (item[1], item[0]))[0] if by_kind else "lexical"
        advice = (
            f"{detector.events} of {requests} requests ({detector.events / requests * 100:.1f}%) would have "
            f"hit the prefix cache if the per-request {_KIND_NOUNS.get(kind, 'value')} in `{seg}` were "
            f"stabilized or moved after the static prefix; {recoverable:,} prompt tokens recoverable."
        )
    return {
        "assumption": (
            "Recoverable tokens assume the flagged span is volatile (per-request id, timestamp, "
            "ordering, or normalized text) and can be stabilized or moved after the static prefix. "
            "Moving a span counts only the shared prefix and matching tail. Case normalization "
            "also counts tokens that become identical. Estimates use full blocks net of cache hits. "
            "Genuinely different content is not recoverable."
        ),
        "requests_with_recoverable_breaks": detector.events,
        "share_of_requests": round(detector.events / requests, 4) if requests else 0.0,
        "recoverable_tokens": recoverable,
        "recoverable_share_of_prompt_tokens": round(recoverable_share, 4),
        "simulated_hit_rate": round(actual_rate, 4),
        "projected_hit_rate": round(min(1.0, actual_rate + recoverable_share), 4),
        "by_segment": by_segment,
        "by_kind": by_kind,
        "advice": advice,
        "top": detector.top,
        "detector": {
            "block_size": detector.block_size,
            "min_reconnected_tail_tokens": detector.min_tail_tokens,
            "candidate_window": detector.window,
            "retained_token_budget": detector.token_budget,
            "span_probe_tokens": detector.span_probe,
            "probe_blocks": detector.span_probe + detector.anchor_size,
            "probe_block_tokens": detector.anchor_size,
            "probe_segments": BREAKER_PROBE_SEGMENTS,
            "index_capacity": BREAKER_INDEX_CAPACITY,
        },
    }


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
    detect_breakers: bool = True,
    breaker_min_tail: int = DEFAULT_BREAKER_MIN_TAIL,
    breaker_window: int = DEFAULT_BREAKER_WINDOW,
    breaker_token_budget: int = DEFAULT_BREAKER_TOKEN_BUDGET,
    breaker_span_probe: int = DEFAULT_BREAKER_SPAN_PROBE,
    breaker_top_n: int = DEFAULT_BREAKER_TOP_N,
) -> dict[str, Any]:
    """Analyze JSONL request lines and return a complete workload diagnostic report."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if cache_tokens < 0:
        raise ValueError("cache_tokens must be >= 0 (0 means unlimited)")
    if long_threshold <= 0:
        raise ValueError("long_threshold must be positive")
    if breaker_min_tail <= 0:
        raise ValueError("breaker_min_tail must be positive")
    if breaker_window <= 0:
        raise ValueError("breaker_window must be positive")
    if breaker_token_budget < 0:
        raise ValueError("breaker_token_budget must be >= 0 (0 means unlimited)")
    if breaker_span_probe < 0:
        raise ValueError("breaker_span_probe must be >= 0")
    if breaker_top_n < 0:
        raise ValueError("breaker_top_n must be >= 0")

    detector = (
        _PrefixBreakerDetector(
            block_size=block_size,
            min_tail_tokens=max(breaker_min_tail, block_size),
            window=breaker_window,
            token_budget=breaker_token_budget,
            span_probe=breaker_span_probe,
            top_n=breaker_top_n,
        )
        if detect_breakers
        else None
    )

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
    n_req_seen = 0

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

        tokens, turns, tok_mode, segments = _extract_prompt(body, tokenizer=tokenizer)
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

        if detector is not None:
            detector.feed(n_req_seen, tokens, segments, cached_tok)
        n_req_seen += 1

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
            if len(req_digests) >= max(2, min_cont_blocks):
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
        **_breaker_section(detector, n_req, total_prompt, total_cached),
        "diagnosis": verdict,
    }


def _breaker_section(
    detector: _PrefixBreakerDetector | None,
    requests: int,
    total_prompt_tokens: int,
    cached_tokens: int,
) -> dict[str, Any]:
    if detector is None:
        return {}
    return {
        "prefix_breakers": _prefix_breaker_payload(
            detector,
            requests=requests,
            total_prompt_tokens=total_prompt_tokens,
            cached_tokens=cached_tokens,
        )
    }


def diagnose_file(
    path: Path,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    cache_tokens: int = DEFAULT_CACHE_TOKENS,
    long_threshold: int = DEFAULT_LONG_THRESHOLD,
    tokenizer_path: str | None = None,
    detect_breakers: bool = True,
    breaker_min_tail: int = DEFAULT_BREAKER_MIN_TAIL,
    breaker_window: int = DEFAULT_BREAKER_WINDOW,
    breaker_token_budget: int = DEFAULT_BREAKER_TOKEN_BUDGET,
    breaker_span_probe: int = DEFAULT_BREAKER_SPAN_PROBE,
    breaker_top_n: int = DEFAULT_BREAKER_TOP_N,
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
            detect_breakers=detect_breakers,
            breaker_min_tail=breaker_min_tail,
            breaker_window=breaker_window,
            breaker_token_budget=breaker_token_budget,
            breaker_span_probe=breaker_span_probe,
            breaker_top_n=breaker_top_n,
        )
    report["source"] = str(path)
    return report
