from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import random
import tempfile
import time
import unittest

from openkestrel import __version__, cli
from openkestrel.llm import certificate, diagnose, harm_test


def _make_unique_text(prefix: str, repeat: int) -> str:
    return " ".join(f"{prefix}_{i}" for i in range(repeat))


def _jsonl(rows: list[dict]) -> list[str]:
    return [json.dumps(row) for row in rows]


class TestDiagnoseProfiler(unittest.TestCase):
    def test_short_context_regime_and_skipped_lines(self) -> None:
        lines = [
            "",
            "not valid json",
            json.dumps({"messages": []}),
            json.dumps({
                "messages": [{"role": "user", "content": "What is the capital of France?"}],
                "max_tokens": 64,
            }),
            json.dumps({
                "body": {
                    "messages": [{"role": "user", "content": "Explain TCP three-way handshake briefly."}],
                },
                "response": {"usage": {"completion_tokens": 120}},
            }),
        ]
        rep = diagnose.diagnose_records(lines)
        self.assertEqual(rep["requests"], 2)
        self.assertEqual(rep["skipped_lines"], 2)
        self.assertEqual(rep["diagnosis"]["regime"], "short_context")
        self.assertEqual(rep["output_tokens"]["sources"].get("max_tokens_cap"), 1)
        self.assertEqual(rep["output_tokens"]["sources"].get("observed_usage"), 1)
        self.assertEqual(rep["prompt_tokens"]["share_ge_16k"], 0.0)

    def test_sticky_multiturn_cached_regime_and_inter_turn_gaps(self) -> None:
        # Build a growing 4-turn conversation over a long shared prefix using logged token IDs
        base = list(range(1, 513))  # 512 tokens
        rows = []
        ts = 1_700_000_000.0
        cur = list(base)
        for turn in range(4):
            rows.append(
                json.dumps({
                    "ts": ts + turn * 15.0,
                    "body": {"prompt_token_ids": list(cur), "max_tokens": 128},
                    "usage": {"completion_tokens": 96},
                })
            )
            # Append 64 new tokens each turn while keeping the prefix identical
            start = len(cur) + 1
            cur.extend(range(start, start + 64))

        rep = diagnose.diagnose_records(rows, block_size=16, long_threshold=512)
        self.assertEqual(rep["requests"], 4)
        self.assertEqual(rep["tokenization_modes"].get("logged_token_ids"), 4)
        self.assertEqual(rep["diagnosis"]["regime"], "sticky_multiturn_cached")
        self.assertTrue(rep["diagnosis"]["prefix_caching_recommended"])
        self.assertEqual(rep["diagnosis"]["prompt_pruning_fit"], "avoid_on_warm_turns")
        self.assertGreater(rep["prefix_cache"]["hit_rate"], 0.55)
        self.assertGreater(rep["prefix_cache"]["warm_hit_rate"], 0.80)
        self.assertGreaterEqual(rep["sessions"]["max_prefix_chain_depth"], 4)
        self.assertIsNotNone(rep["sessions"]["inter_turn_gap_s"])
        self.assertAlmostEqual(rep["sessions"]["inter_turn_gap_s"]["p50"], 15.0, places=2)

    def test_dynamic_long_context_regime(self) -> None:
        rows = [
            json.dumps({
                "prompt_token_ids": list(range(i * 1000 + 1, i * 1000 + 601)),
                "usage": {"completion_tokens": 180},
            })
            for i in range(6)
        ]
        rep = diagnose.diagnose_records(rows, block_size=16, long_threshold=512)
        self.assertEqual(rep["diagnosis"]["regime"], "dynamic_long_context")
        self.assertEqual(rep["diagnosis"]["prompt_pruning_fit"], "strong")
        self.assertFalse(rep["diagnosis"]["prefix_caching_recommended"])
        self.assertEqual(rep["prefix_cache"]["hit_rate"], 0.0)
        self.assertGreater(rep["prefill_to_decode_ratio"], 2.0)

    def test_decode_heavy_long_context_regime(self) -> None:
        rows = [
            json.dumps({
                "prompt_token_ids": list(range(i * 1000 + 1, i * 1000 + 601)),
                "usage": {"completion_tokens": 2048},
            })
            for i in range(4)
        ]
        rep = diagnose.diagnose_records(rows, block_size=16, long_threshold=512)
        self.assertEqual(rep["diagnosis"]["regime"], "decode_heavy_long_context")
        self.assertEqual(rep["diagnosis"]["prompt_pruning_fit"], "moderate")

    def test_lru_cache_eviction(self) -> None:
        # 2 blocks per request (32 tokens), cache capacity = 32 tokens (2 blocks)
        a = list(range(1, 33))
        b = list(range(101, 133))
        rows = [
            json.dumps({"prompt_token_ids": a}),
            json.dumps({"prompt_token_ids": b}),  # evicts a's 2 blocks
            json.dumps({"prompt_token_ids": a}),  # must miss now
        ]
        rep_evict = diagnose.diagnose_records(rows, block_size=16, cache_tokens=32, long_threshold=512)
        self.assertEqual(rep_evict["simulation"]["cache_evictions"], 4)
        self.assertEqual(rep_evict["prefix_cache"]["cached_tokens_total"], 0)

        # With 64 tokens of cache, a stays resident and hits on request 3
        rep_hit = diagnose.diagnose_records(rows, block_size=16, cache_tokens=64, long_threshold=512)
        self.assertEqual(rep_hit["simulation"]["cache_evictions"], 0)
        self.assertEqual(rep_hit["prefix_cache"]["cached_tokens_total"], 32)

    def test_response_text_fallback_and_validation_errors(self) -> None:
        rows = [
            json.dumps({
                "request": {
                    "tools": [{"type": "function", "function": {"name": "lookup"}}],
                    "messages": [{"role": "user", "content": _make_unique_text("doc", 40)}],
                },
                "response": {
                    "choices": [{"message": {"role": "assistant", "content": "Short grounded summary answer."}}]
                },
            })
        ]
        rep = diagnose.diagnose_records(rows)
        self.assertEqual(rep["output_tokens"]["sources"].get("response_text"), 1)
        self.assertGreater(rep["output_tokens"]["mean"], 0)

        with self.assertRaises(ValueError):
            diagnose.diagnose_records([], block_size=16)
        with self.assertRaises(ValueError):
            diagnose.diagnose_records(rows, block_size=0)
        with self.assertRaises(ValueError):
            diagnose.diagnose_records(rows, cache_tokens=-1)
        with self.assertRaises(ValueError):
            diagnose.diagnose_records(rows, long_threshold=0)


_SESSION_SYSTEM = (
    "You are a helpful assistant that can interact multiple times with a computer shell to solve "
    "programming tasks. Reply with exactly one bash code block."
)
_CASING_VARIANTS = ("you", "yOu", "yoU", "YOu", "YoU")
_STATIC_RUNBOOK = " ".join(
    f"step {i} of the recovery runbook for shard {i} stays byte identical on every call" for i in range(40)
)
_SHARED_TASK = " ".join(f"inspect file_{i} and report its imports" for i in range(12))
_LK040_CAPTURE = Path(__file__).resolve().parents[1] / "experiments" / "lk040" / "control.jsonl"


def _coding_session_rows(variants: tuple[str, ...] | None = None) -> list[dict]:
    """Growing 5-call coding session; `variants` flips the first system word casing per call."""
    history: list[dict] = [{"role": "system", "content": _SESSION_SYSTEM}]
    rows: list[dict] = []
    for index in range(5):
        if variants is not None:
            history[0] = {"role": "system", "content": variants[index] + _SESSION_SYSTEM[3:]}
        history.append(
            {
                "role": "user",
                "content": f"step {index}: list the repository layout and report what you find. "
                + _SHARED_TASK,
            }
        )
        rows.append({"messages": [dict(message) for message in history]})
        history.append(
            {"role": "assistant", "content": f"ran command {index} and captured its output {index}"}
        )
    return rows


class TestPrefixBreakerDetection(unittest.TestCase):
    def test_segment_split_preserves_pseudo_tokens(self) -> None:
        body = {
            "tools": [
                {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
            ],
            "messages": [
                {"role": "system", "content": "You are terse."},
                {"role": "user", "content": [{"type": "text", "text": "hello there"}]},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "call-1", "function": {"name": "lookup"}}],
                },
                {"role": "user", "content": "again"},
            ],
        }
        text, _turns = diagnose._render_request_text(body)
        tokens, _t, _mode, segments = diagnose._extract_prompt(body)
        self.assertEqual(tokens, diagnose.pseudo_tokenize(text))
        self.assertEqual(
            [segment.label for segment in segments],
            ["tools", "system[0]", "user[0]", "assistant[0]", "user[1]"],
        )
        self.assertEqual(segments[0].start, 0)
        self.assertEqual(segments[-1].end, len(tokens))
        for previous, current in zip(segments, segments[1:]):
            self.assertEqual(previous.end, current.start)

    def test_tools_precede_completion_prompt(self) -> None:
        tools = [{"name": "lookup"}]
        for prompt in ("hello", ["hello", "ignored"]):
            with self.subTest(prompt=prompt):
                body = {"tools": tools, "prompt": prompt}
                expected = '<|tools|>[{"name":"lookup"}]hello'
                self.assertEqual(diagnose._render_request_text(body), (expected, 1))
                tokens, turns, _, segments = diagnose._extract_prompt(body)
                self.assertEqual(tokens, diagnose.pseudo_tokenize(expected))
                self.assertEqual(turns, 1)
                self.assertEqual([seg.label for seg in segments], ["tools", "prompt"])
                self.assertEqual(segments[0].end, segments[1].start)

    def test_case_flip_recovers_clean_chain_reuse(self) -> None:
        clean = diagnose.diagnose_records(_jsonl(_coding_session_rows()))
        control = diagnose.diagnose_records(_jsonl(_coding_session_rows(_CASING_VARIANTS)))
        self.assertGreater(clean["prefix_cache"]["hit_rate"], 0.55)
        self.assertEqual(control["prefix_cache"]["hit_rate"], 0.0)

        breakers = control["prefix_breakers"]
        self.assertEqual(breakers["requests_with_recoverable_breaks"], 4)
        self.assertEqual(breakers["by_segment"], {"system[0]": 4})
        self.assertEqual(breakers["by_kind"], {"casing": 4})
        self.assertEqual(
            breakers["recoverable_tokens"], clean["prefix_cache"]["cached_tokens_total"]
        )
        self.assertAlmostEqual(
            breakers["projected_hit_rate"], clean["prefix_cache"]["hit_rate"], places=4
        )

        top = breakers["top"][0]
        self.assertEqual(top["segment"], "system[0]")
        self.assertEqual(top["role"], "system")
        self.assertEqual(top["message_index"], 0)
        self.assertEqual(top["token_offset"], 6)
        self.assertEqual(top["token_index"], 7)
        self.assertEqual(top["volatile_span_tokens"], 1)
        self.assertEqual(top["resync_token_offset"], 7)
        self.assertNotEqual(top["change"]["before"], top["change"]["after"])
        self.assertEqual(top["change"]["before"].lower(), top["change"]["after"].lower())
        self.assertEqual(top["kind"], "casing")
        self.assertIn("casing", top["hint"])

    def test_moved_span_excludes_changed_tokens_and_cached_blocks(self) -> None:
        head = list(range(17))
        tail = list(range(1000, 1078))
        rows = [{"prompt_token_ids": head + span + tail} for span in ([80] * 16, [90] * 17)]
        event = diagnose.diagnose_records(_jsonl(rows))["prefix_breakers"]["top"][0]
        self.assertEqual(event["token_offset"], 17)
        self.assertEqual(event["reconnected_tail_tokens"], 78)
        self.assertEqual(event["actual_cached_tokens"], 16)
        # 17 + 78 = 95 shared tokens, one short of the sixth block.
        self.assertEqual(event["potential_cached_tokens"], 80)
        self.assertEqual(event["recoverable_tokens"], 64)

    def test_shared_footer_does_not_bridge_unrelated_system_prompts(self) -> None:
        rows = [
            {"messages": [
                {"role": "system", "content": word * 6000},
                {"role": "user", "content": "end " * 200},
            ]}
            for word in ("one ", "two ", "three ", "four ", "five ")
        ]
        breakers = diagnose.diagnose_records(_jsonl(rows))["prefix_breakers"]
        self.assertEqual(breakers["requests_with_recoverable_breaks"], 0)
        self.assertEqual(breakers["recoverable_tokens"], 0)

    def test_shifted_tail_found_without_a_shared_block_or_segment(self) -> None:
        tail = list(range(1000, 1100))
        for spans in (([80], [90, 91]), ([90, 91], [80]), ([], [80]), ([80], [])):
            with self.subTest(spans=spans):
                rows = [
                    {"prompt_token_ids": span + tail + [i + 1]}
                    for i, span in enumerate(spans)
                ]
                event = diagnose.diagnose_records(_jsonl(rows))["prefix_breakers"]["top"][0]
                self.assertEqual(event["token_offset"], 0)
                self.assertEqual(event["resync_token_offset"], len(spans[1]))
                self.assertEqual(event["candidate_volatile_span_tokens"], len(spans[0]))
                self.assertEqual(event["reconnected_tail_tokens"], len(tail))
                self.assertEqual(event["recoverable_tokens"], 96)
                # With one complete 64-token block there is no penultimate block to index.
                single = diagnose.diagnose_records(_jsonl(rows), block_size=64)
                self.assertEqual(single["prefix_breakers"]["recoverable_tokens"], 64)

    def test_full_uuid_and_timestamp_changes_reconnect_in_same_message(self) -> None:
        cases = [
            (
                "volatile_id", "<uuid>",
                "550e8400-e29b-41d4-a716-446655440010", "d3c2aacf-0021-4b11-9ec2-fb1dce8a696b",
            ),
            (
                "volatile_timestamp", "<timestamp>",
                "2026-12-15T10:00:00.222Z", "2025-11-16T01:27:52.187Z",
            ),
        ]
        for kind, mask, before, after in cases:
            with self.subTest(kind=kind):
                rows = [
                    {"messages": [{"role": "system", "content": f"{value}. {_STATIC_RUNBOOK}"}]}
                    for value in (before, after)
                ]
                lines = _jsonl(rows)
                event = diagnose.diagnose_records(lines)["prefix_breakers"]["top"][0]
                self.assertEqual(event["kind"], kind)
                self.assertEqual(event["segment"], "system[0]")
                self.assertGreater(event["volatile_span_tokens"], 8)
                self.assertGreater(event["candidate_volatile_span_tokens"], 8)
                self.assertGreaterEqual(
                    event["reconnected_tail_tokens"], len(diagnose.pseudo_tokenize(_STATIC_RUNBOOK))
                )
                self.assertEqual(event["change"]["before"], mask)
                self.assertEqual(event["change"]["after"], mask)
                limited = diagnose.diagnose_records(lines, breaker_span_probe=8)["prefix_breakers"]
                self.assertEqual(limited["requests_with_recoverable_breaks"], 0)

    def test_inserting_or_removing_a_uuid_or_timestamp_preserves_its_kind(self) -> None:
        uid = "550e8400-e29b-41d4-a716-446655440010"
        stamp = "2026-12-15T10:03:55.222Z"
        for value, kind, mask in (
            (uid, "volatile_id", "<uuid>"),
            (stamp, "volatile_timestamp", "<timestamp>"),
        ):
            for before, after in ((value, ""), ("", value)):
                with self.subTest(kind=kind, removed=bool(before)):
                    rows = [{"prompt": f"Trace=({v}). {_STATIC_RUNBOOK}"} for v in (before, after)]
                    report = diagnose.diagnose_records(_jsonl(rows))["prefix_breakers"]
                    self.assertEqual(report["by_kind"], {kind: 1})
                    change = report["top"][0]["change"]
                    self.assertEqual(change["before"], mask if before else "")
                    self.assertEqual(change["after"], mask if after else "")

    def test_nearby_unchanged_uuid_does_not_hide_timestamp_change(self) -> None:
        uid = "550e8400-e29b-41d4-a716-446655440010"
        rows = [
            {"prompt": f"Trace={uid}, at 2026-12-15T10:03:{sec}Z. {_STATIC_RUNBOOK}"}
            for sec in ("12", "35")
        ]
        breakers = diagnose.diagnose_records(_jsonl(rows))["prefix_breakers"]
        self.assertEqual(breakers["by_kind"], {"volatile_timestamp": 1})

    def test_dynamic_timestamp_in_system_is_reported(self) -> None:
        rows = []
        for index in range(6):
            stamp = f"2026-12-{15 + index:02d}T{10 + index:02d}:{index:02d}:00Z"
            rows.append(
                {
                    "messages": [
                        {
                            "role": "system",
                            "content": f"Session started at {stamp}. You are an operations assistant.",
                        },
                        {"role": "user", "content": _STATIC_RUNBOOK},
                    ]
                }
            )
        report = diagnose.diagnose_records(_jsonl(rows))
        self.assertEqual(report["prefix_cache"]["hit_rate"], 0.0)
        breakers = report["prefix_breakers"]
        self.assertEqual(breakers["requests_with_recoverable_breaks"], 5)
        self.assertEqual(breakers["by_kind"], {"volatile_timestamp": 5})
        self.assertEqual(breakers["by_segment"], {"system[0]": 5})
        self.assertGreater(breakers["recoverable_share_of_prompt_tokens"], 0.5)
        top = breakers["top"][0]
        self.assertLess(top["token_offset"], 32)
        self.assertIn("timestamp", top["hint"])
        self.assertEqual(top["change"]["before"], "<timestamp>")
        self.assertEqual(top["change"]["after"], "<timestamp>")
        self.assertNotIn("2026", top["change"]["context"])

    def test_uuid_identifier_is_reported(self) -> None:
        rows = []
        for index in range(5):
            uid = f"550e8400-e29b-41d4-a716-44665544{index:04d}"
            rows.append(
                {
                    "messages": [
                        {"role": "system", "content": f"Trace {uid}. You are an operations assistant."},
                        {"role": "user", "content": _STATIC_RUNBOOK},
                    ]
                }
            )
        breakers = diagnose.diagnose_records(_jsonl(rows))["prefix_breakers"]
        self.assertEqual(breakers["requests_with_recoverable_breaks"], 4)
        self.assertEqual(breakers["by_kind"], {"volatile_id": 4})
        self.assertEqual(breakers["by_segment"], {"system[0]": 4})
        self.assertIn("identifier", breakers["top"][0]["hint"])
        # Pseudo-tokenization can join the label and UUID into one opaque value.
        for field in ("before", "after", "context"):
            self.assertIn(breakers["top"][0]["change"][field], ("<uuid>", "<opaque>"))

    def test_reordered_tools_block_is_reported(self) -> None:
        first = {"type": "function", "function": {"name": "lookup", "description": "Look up a record"}}
        second = {"type": "function", "function": {"name": "fetch", "description": "Fetch a URL"}}
        rows = [
            {
                "tools": [first, second] if index % 2 == 0 else [second, first],
                "messages": [
                    {"role": "system", "content": _SESSION_SYSTEM},
                    {"role": "user", "content": _STATIC_RUNBOOK},
                ],
            }
            for index in range(5)
        ]
        breakers = diagnose.diagnose_records(_jsonl(rows))["prefix_breakers"]
        # Only the first reordered request actually loses reuse; later ones hit their variant.
        self.assertEqual(breakers["requests_with_recoverable_breaks"], 1)
        self.assertEqual(breakers["by_segment"], {"tools": 1})
        self.assertEqual(breakers["by_kind"], {"tools_block": 1})
        self.assertGreater(breakers["recoverable_tokens"], 0)
        self.assertGreater(breakers["top"][0]["volatile_span_tokens"], 16)
        self.assertIn("canonical order", breakers["top"][0]["hint"])

    def test_append_only_chain_has_no_breakers(self) -> None:
        report = diagnose.diagnose_records(_jsonl(_coding_session_rows()))
        breakers = report["prefix_breakers"]
        self.assertEqual(breakers["requests_with_recoverable_breaks"], 0)
        self.assertEqual(breakers["recoverable_tokens"], 0)
        self.assertIsNone(breakers["advice"])
        self.assertGreater(report["prefix_cache"]["hit_rate"], 0.55)

    def test_long_tools_jump_requires_the_same_schemas(self) -> None:
        first = {"name": "one", "description": "read " * 100}
        second = {"name": "two", "description": "write " * 100}
        base = {"tools": [first, second], "prompt": "tail " * 200}
        reordered = {"tools": [second, first], "prompt": base["prompt"]}
        unrelated = {"tools": [second, second], "prompt": base["prompt"]}
        event = diagnose.diagnose_records(_jsonl([base, reordered]))["prefix_breakers"]["top"][0]
        self.assertEqual(event["kind"], "tools_block")
        self.assertGreater(event["volatile_span_tokens"], diagnose.DEFAULT_BREAKER_SPAN_PROBE)
        self.assertEqual(event["reconnected_tail_tokens"], 200)
        self.assertEqual(event["potential_cached_tokens"], (event["token_offset"] + 200) // 16 * 16)
        breakers = diagnose.diagnose_records(_jsonl([base, unrelated]))["prefix_breakers"]
        self.assertEqual(breakers["requests_with_recoverable_breaks"], 0)

    def test_interleaved_sessions_do_not_false_positive(self) -> None:
        rng = random.Random(7)
        words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
        unrelated = [
            {
                "messages": [
                    {
                        "role": "system",
                        "content": f"You are assistant {session}. "
                        + " ".join(rng.choice(words) for _ in range(40)),
                    },
                    {"role": "user", "content": " ".join(rng.choice(words) for _ in range(80))},
                ]
            }
            for _turn in range(15)
            for session in range(10)
        ]
        report = diagnose.diagnose_records(_jsonl(unrelated))
        self.assertEqual(report["requests"], 150)
        self.assertEqual(report["prefix_breakers"]["requests_with_recoverable_breaks"], 0)

        shared_system = [
            {
                "messages": [
                    {"role": "system", "content": _SESSION_SYSTEM},
                    {
                        "role": "user",
                        "content": f"session {session} turn {turn}: "
                        + " ".join(rng.choice(words) for _ in range(60)),
                    },
                ]
            }
            for turn in range(15)
            for session in range(10)
        ]
        shared_report = diagnose.diagnose_records(_jsonl(shared_system))
        self.assertEqual(
            shared_report["prefix_breakers"]["requests_with_recoverable_breaks"], 0
        )
        # The shared system prompt really is reused, so the zero above is not vacuous.
        self.assertGreater(shared_report["prefix_cache"]["hit_rate"], 0.0)

    def test_interleaved_sessions_still_detect_true_breakers(self) -> None:
        rows = []
        for turn in range(5):
            for session in range(10):
                stamp = f"2026-12-{15 + turn:02d}T{session:02d}:{turn:02d}:00Z"
                rows.append(
                    {
                        "messages": [
                            {
                                "role": "system",
                                "content": f"Session {stamp} helper. {_SESSION_SYSTEM}",
                            },
                            {
                                "role": "user",
                                "content": f"shard {session} " + _STATIC_RUNBOOK,
                            },
                        ]
                    }
                )
        breakers = diagnose.diagnose_records(_jsonl(rows))["prefix_breakers"]
        # 10 interleaved sessions x 5 turns; the first request of each session is cold.
        self.assertEqual(breakers["requests_with_recoverable_breaks"], 40)
        self.assertEqual(breakers["by_segment"], {"system[0]": 40})
        self.assertGreater(breakers["recoverable_share_of_prompt_tokens"], 0.5)

    def test_logged_token_id_trace_is_reported(self) -> None:
        head = list(range(1, 65))
        tail = list(range(1000, 1400))
        rows = [{"prompt_token_ids": head + [100 + index] + tail} for index in range(4)]
        breakers = diagnose.diagnose_records(_jsonl(rows))["prefix_breakers"]
        self.assertEqual(breakers["requests_with_recoverable_breaks"], 3)
        self.assertEqual(breakers["by_segment"], {"prompt": 3})
        top = breakers["top"][0]
        self.assertEqual(top["token_offset"], 64)
        self.assertEqual(top["token_index"], 65)
        self.assertEqual(top["segment"], "prompt")
        self.assertEqual(top["kind"], "volatile_number")
        self.assertGreater(top["reconnected_tail_tokens"], 300)
        self.assertEqual(top["potential_cached_tokens"], 464)
        self.assertEqual(top["recoverable_tokens"], 400)

    def test_snippets_are_redacted_and_bounded(self) -> None:
        opaque = diagnose._redact(diagnose.pseudo_tokenize("sk-abcdefghijklmnopqrstuvwxyz0123456789abcdef"))
        self.assertEqual(opaque, "<opaque>")
        uuid_like = diagnose._redact(diagnose.pseudo_tokenize("550e8400-e29b-41d4-a716-446655440010"))
        self.assertEqual(uuid_like, "<uuid>")
        stamp = diagnose._redact(diagnose.pseudo_tokenize("2026-12-15T10:00:00Z"))
        self.assertEqual(stamp, "<timestamp>")
        mixed = diagnose._redact(diagnose.pseudo_tokenize("user 1234567890 token"))
        self.assertEqual(mixed, "user <num> token")
        long_span = diagnose._redact(
            diagnose.pseudo_tokenize(" ".join(f"alpha {index}, beta." for index in range(60)))
        )
        self.assertLessEqual(len(long_span), diagnose._BREAKER_SNIPPET_LIMIT)
        self.assertTrue(long_span.endswith("…"))

    def test_redact_embedded_values_before_truncating(self) -> None:
        for value, mask in (
            ("550e8400-e29b-41d4-a716-446655440010", "<uuid>"),
            ("2026-12-15T10:00:00.222Z", "<timestamp>"),
            ("sk-abcdefghijklmnopqrstuvwxyz0123456789abcdef", "<opaque>"),
            ("1234567890abcdef0123456789abcdef", "<hex>"),
            ("1234567890", "<num>"),
        ):
            with self.subTest(mask=mask):
                tokens = diagnose.pseudo_tokenize(f"label=({value}),end")
                masked = diagnose._redact(tokens).replace(" ", "")
                self.assertEqual(masked, f"label=({mask}),end")

    def test_secret_split_across_change_and_context_is_masked(self) -> None:
        values = ("abcdefghijklmnopqrstuvwxyz", "zyxwvutsrqponmlkjihgfedcba")
        for suffix in ("0123456789abcdef", "0123456789", ""):
            with self.subTest(suffix=suffix):
                rows = [{"prompt": f"key=(sk-{v}{suffix}). {_STATIC_RUNBOOK}"} for v in values]
                report = diagnose.diagnose_records(_jsonl(rows))
                event = report["prefix_breakers"]["top"][0]
                self.assertEqual(event["change"]["before"], "<opaque>")
                self.assertEqual(event["change"]["after"], "<opaque>")
                for fragment in ("abcd", "zyxw", "sk-", "0123456789"):
                    self.assertNotIn(fragment, json.dumps(report["prefix_breakers"]))
                    self.assertNotIn(fragment, "\n".join(cli._diagnose_breaker_lines(report)))

    def test_short_keys_and_labelled_credentials_are_masked(self) -> None:
        for text in (
            "value=(sk-ShortKey9),end",
            "here sk-ShortKey9",
            "api_key=ShortKey9",
            "SERVICE_API_KEY=(ShortKey9)",
            '{"apiKey":"ShortKey9"}',
            "X-API-Key: ShortKey9",
            "Authorization: Bearer ShortKey9",
            "Authorization: Bearer 9ShortKey9",
            "token=Bearer ShortKey9",
        ):
            with self.subTest(text=text):
                rendered = diagnose._redact(diagnose.pseudo_tokenize(text))
                self.assertIn("<opaque>", rendered)
                self.assertNotIn("ShortKey9", rendered)
        self.assertEqual(diagnose._redact(diagnose.pseudo_tokenize("task-list")), "task-list")
        # The key alone consumes 39 tokens. The label still needs to be visible
        # to the matcher when only the final token is included in the snippet.
        tokens = diagnose.pseudo_tokenize("api_key=" + "z1" * 19 + "Q")
        self.assertEqual(diagnose._redact(tokens, len(tokens) - 1), "<opaque>")

    def test_detector_state_stays_bounded(self) -> None:
        detector = diagnose._PrefixBreakerDetector(
            block_size=16,
            min_tail_tokens=64,
            window=8,
            token_budget=2048,
            span_probe=8,
            top_n=3,
        )
        for index in range(200):
            tokens, _turns, _mode, segments = diagnose._extract_prompt(
                {
                    "messages": [
                        {"role": "system", "content": f"assistant {index} " + _make_unique_text(f"s{index}", 60)},
                        {"role": "user", "content": _make_unique_text(f"u{index}", 120)},
                    ]
                }
            )
            detector.feed(index, tokens, segments, 0)
        self.assertLessEqual(len(detector._candidates), 8)
        self.assertLessEqual(detector._retained_tokens, 2048)
        self.assertLessEqual(len(detector._index), diagnose.BREAKER_INDEX_CAPACITY)
        self.assertLessEqual(len(detector.top), 3)

    def test_ten_thousand_requests_stays_linear(self) -> None:
        rng = random.Random(11)
        words = ["engine", "prefill", "token", "prefix", "cache", "session", "result", "kernel"]
        lines: list[str] = []
        for session in range(2500):
            history: list[dict] = [
                {"role": "system", "content": f"You are helper {session}. " + " ".join(rng.choice(words) for _ in range(12))}
            ]
            for turn in range(4):
                history.append(
                    {"role": "user", "content": " ".join(rng.choice(words) for _ in range(18))}
                )
                lines.append(json.dumps({"messages": [dict(message) for message in history]}))
                history.append(
                    {"role": "assistant", "content": " ".join(rng.choice(words) for _ in range(18))}
                )
        self.assertEqual(len(lines), 10_000)

        start = time.perf_counter()
        baseline = diagnose.diagnose_records(lines, detect_breakers=False)
        baseline_s = time.perf_counter() - start
        start = time.perf_counter()
        detected = diagnose.diagnose_records(lines)
        detected_s = time.perf_counter() - start

        self.assertEqual(detected["requests"], 10_000)
        self.assertEqual(detected["prefix_cache"], baseline["prefix_cache"])
        self.assertLess(detected_s, 120.0)
        self.assertLess(detected_s, 2.5 * baseline_s + 1.0)

    def test_breaker_option_validation(self) -> None:
        rows = _jsonl(_coding_session_rows(_CASING_VARIANTS))
        for kwargs in (
            {"breaker_min_tail": 0},
            {"breaker_window": 0},
            {"breaker_token_budget": -1},
            {"breaker_span_probe": -1},
            {"breaker_top_n": -1},
        ):
            with self.assertRaises(ValueError):
                diagnose.diagnose_records(rows, **kwargs)
        self.assertNotIn("prefix_breakers", diagnose.diagnose_records(rows, detect_breakers=False))


@unittest.skipUnless(_LK040_CAPTURE.exists(), "LK040 capture not present in experiments/")
class TestLK040Capture(unittest.TestCase):
    def test_control_pinpoints_token_7_and_recovers_7486(self) -> None:
        report = diagnose.diagnose_file(_LK040_CAPTURE)
        breakers = report["prefix_breakers"]
        self.assertEqual(report["prefix_cache"]["hit_rate"], 0.0)
        self.assertEqual(breakers["requests_with_recoverable_breaks"], 4)
        self.assertEqual(breakers["recoverable_tokens"], 8880)
        self.assertEqual(breakers["recoverable_share_of_prompt_tokens"], 0.7486)
        self.assertEqual(breakers["projected_hit_rate"], 0.7486)
        self.assertEqual(breakers["by_segment"], {"system[0]": 4})
        top = breakers["top"][0]
        self.assertEqual(top["segment"], "system[0]")
        self.assertEqual(top["role"], "system")
        self.assertEqual(top["token_index"], 7)
        self.assertEqual(top["volatile_span_tokens"], 1)
        self.assertEqual(top["kind"], "casing")

        original = diagnose.diagnose_file(_LK040_CAPTURE.parent / "original.jsonl")
        self.assertEqual(original["prefix_breakers"]["requests_with_recoverable_breaks"], 0)
        self.assertEqual(original["prefix_cache"]["hit_rate"], 0.7486)
        self.assertEqual(
            original["prefix_cache"]["cached_tokens_total"], breakers["recoverable_tokens"]
        )


class TestStatisticalCertification(unittest.TestCase):
    def test_wilson_ci(self) -> None:
        lo, hi = harm_test.wilson_ci(0, 100)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.03699, places=4)

        lo2, hi2 = harm_test.wilson_ci(50, 100)
        self.assertAlmostEqual(lo2, 0.40383, places=4)
        self.assertAlmostEqual(hi2, 0.59617, places=4)

        self.assertEqual(harm_test.wilson_ci(0, 0), (0.0, 1.0))
        with self.assertRaises(ValueError):
            harm_test.wilson_ci(11, 10)

    def test_mcnemar_exact_p_small_and_large(self) -> None:
        self.assertEqual(harm_test.mcnemar_exact_p(0, 0), 1.0)
        self.assertEqual(harm_test.mcnemar_exact_p(5, 5), 1.0)
        self.assertAlmostEqual(harm_test.mcnemar_exact_p(10, 0), 2.0 / 1024.0, places=6)

        # Large discordant counts (n > 1000) must not overflow float
        p_eq = harm_test.mcnemar_exact_p(600, 600)
        self.assertEqual(p_eq, 1.0)
        p_sig = harm_test.mcnemar_exact_p(650, 500)
        self.assertGreater(p_sig, 0.0)
        self.assertLess(p_sig, 1e-4)

        with self.assertRaises(ValueError):
            harm_test.mcnemar_exact_p(-1, 2)

    def test_paired_delta_ci(self) -> None:
        lo, hi = harm_test.paired_delta_ci(100, helped=10, harmed=2)
        self.assertLess(lo, 0.08)
        self.assertGreater(hi, 0.08)
        self.assertEqual(harm_test.paired_delta_ci(0, 0, 0), (0.0, 0.0))

    def test_floor_effect_guard_and_long_context_families(self) -> None:
        for fam in ("retrieval", "aggregation", "summarization", "multidoc"):
            self.assertIn(fam, harm_test.PUBLIC_CERT_FAMILIES)

        # 0% baseline accuracy with 0 harms must NOT certify under default floor guard (0.20)
        res_floor = harm_test.certify_swap_control(
            family="aggregation",
            baseline_pass=[False] * 60,
            candidate_pass=[False] * 60,
            n=60,
            alpha=0.05,
            delta=0.05,
        )
        self.assertTrue(res_floor.floor_warning)
        self.assertFalse(res_floor.certified)
        self.assertEqual(res_floor.harms, 0)
        self.assertEqual(res_floor.baseline_rate, 0.0)

        # Explicitly disabling floor guard allows certification on the same data
        res_override = harm_test.certify_swap_control(
            family="aggregation",
            baseline_pass=[False] * 60,
            candidate_pass=[False] * 60,
            n=60,
            alpha=0.05,
            delta=0.05,
            min_baseline_rate=0.0,
        )
        self.assertFalse(res_override.floor_warning)
        self.assertTrue(res_override.certified)

        # Healthy baseline (90%) with 0 harms certifies cleanly with populated Wilson CI & McNemar p
        base = [True] * 54 + [False] * 6
        cand = [True] * 54 + [True, False, False, False, False, False]
        res_ok = harm_test.certify_swap_control(
            family="summarization",
            baseline_pass=base,
            candidate_pass=cand,
            n=60,
            alpha=0.05,
            delta=0.05,
        )
        self.assertFalse(res_ok.floor_warning)
        self.assertTrue(res_ok.certified)
        self.assertEqual(res_ok.baseline_passed, 54)
        self.assertEqual(res_ok.helped, 1)
        self.assertEqual(res_ok.harms, 0)
        self.assertEqual(res_ok.conditional_harm_rate, 0.0)
        self.assertGreater(res_ok.conditional_harm_95ci[1], 0.0)
        self.assertEqual(res_ok.mcnemar_p, 1.0)

    def test_certificate_floor_guard_and_html_stats(self) -> None:
        # 200 tasks where baseline gets only 10% right -> floor guard must fail certificate
        ref = {i: (1 if i < 20 else 0) for i in range(200)}
        swap = dict(ref)
        cand = dict(ref)

        cert_fail = certificate.certify(ref, swap, cand, min_tasks=200)
        self.assertTrue(cert_fail["floor_warning"])
        self.assertFalse(cert_fail["passed"])
        self.assertIn("harm_rate_95ci", cert_fail["candidate"])
        self.assertIn("mcnemar_p", cert_fail["candidate"])

        html_fail = certificate.render(cert_fail, setting="FP8 KV", model="TestModel")
        self.assertIn("FAIL", html_fail)
        self.assertIn("floor guard", html_fail)
        self.assertIn("95% Wilson CI", html_fail)
        self.assertIn("McNemar p", html_fail)

        # Healthy baseline (90%) passes and renders Wilson CI + McNemar p
        ref_ok = {i: (1 if i < 180 else 0) for i in range(200)}
        swap_ok = {i: (0 if i in (0, 1) else ref_ok[i]) for i in range(200)}
        cand_ok = {i: (0 if i == 0 else ref_ok[i]) for i in range(200)}
        cert_ok = certificate.certify(ref_ok, swap_ok, cand_ok, min_tasks=200)
        self.assertFalse(cert_ok["floor_warning"])
        self.assertTrue(cert_ok["passed"])
        self.assertEqual(cert_ok["candidate"]["harmed"], 1)
        self.assertAlmostEqual(cert_ok["candidate"]["harm_rate"], 0.005, places=5)
        html_ok = certificate.render(cert_ok, setting="FP8 KV", model="TestModel")
        self.assertIn("PASS", html_ok)


class TestCLIV020(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_version_is_0_2_0(self) -> None:
        self.assertEqual(__version__, "0.2.0")

    def test_cli_diagnose_json_and_text(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cap = Path(td) / "traffic.jsonl"
            cap.write_text(
                "\n".join(
                    json.dumps({
                        "messages": [{"role": "user", "content": _make_unique_text(f"req{i}", 25)}],
                        "max_tokens": 128,
                    })
                    for i in range(5)
                )
                + "\n",
                encoding="utf-8",
            )
            rc, out, _ = self._run_cli(["diagnose", str(cap), "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(out)
            self.assertEqual(data["requests"], 5)
            self.assertEqual(data["diagnosis"]["regime"], "short_context")

            rc2, text_out, _ = self._run_cli(["diagnose", str(cap)])
            self.assertEqual(rc2, 0)
            self.assertIn("Kestrel traffic diagnosis", text_out)
            self.assertIn("short_context", text_out)

    def test_cli_diagnose_prefix_breakers_json_and_text(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cap = Path(td) / "control.jsonl"
            cap.write_text("\n".join(_jsonl(_coding_session_rows(_CASING_VARIANTS))) + "\n", encoding="utf-8")
            rc, out, _ = self._run_cli(["diagnose", str(cap), "--json"])
            self.assertEqual(rc, 0)
            breakers = json.loads(out)["prefix_breakers"]
            self.assertEqual(breakers["by_segment"], {"system[0]": 4})
            self.assertEqual(breakers["requests_with_recoverable_breaks"], 4)
            self.assertIn("recoverable_tokens", breakers)
            self.assertEqual(breakers["top"][0]["token_index"], 7)

            rc2, text_out, _ = self._run_cli(["diagnose", str(cap)])
            self.assertEqual(rc2, 0)
            self.assertIn("Breakers:", text_out)
            self.assertIn("token 7", text_out)
            self.assertIn("recoverable", text_out)
            self.assertIn("Fix:", text_out)

    def test_cli_certify_with_floor_guard_and_stats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            outcomes = Path(td) / "outcomes.json"
            outcomes.write_text(
                json.dumps({
                    "baseline_pass": [False] * 60,
                    "candidate_pass": [False] * 60,
                }),
                encoding="utf-8",
            )
            rc, out, _ = self._run_cli([
                "certify",
                "--family",
                "retrieval",
                "--n",
                "60",
                "--outcomes-json",
                str(outcomes),
                "--min-baseline-rate",
                "0.20",
                "--json",
            ])
            self.assertEqual(rc, 1)
            payload = json.loads(out)
            self.assertTrue(payload["floor_warning"])
            self.assertFalse(payload["certified"])
            self.assertIn("conditional_harm_95ci", payload)
            self.assertIn("mcnemar_p", payload)

    def test_cli_llm_certificate_floor_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            for name in ("ref.jsonl", "swap.jsonl", "cand.jsonl"):
                (p / name).write_text(
                    "\n".join(
                        json.dumps({"event": "task", "seed": i, "score": 0})
                        for i in range(200)
                    )
                    + "\n",
                    encoding="utf-8",
                )
            html_out = p / "cert.html"
            rc, out, _ = self._run_cli([
                "llm",
                "certificate",
                "--reference",
                str(p / "ref.jsonl"),
                "--swap",
                str(p / "swap.jsonl"),
                "--candidate",
                str(p / "cand.jsonl"),
                "--setting",
                "FP8 KV",
                "--model",
                "TestModel",
                "--min-baseline-mean",
                "0.20",
                "--out",
                str(html_out),
                "--json",
            ])
            self.assertEqual(rc, 1)
            payload = json.loads(out)
            self.assertTrue(payload["floor_warning"])
            self.assertFalse(payload["passed"])
            self.assertTrue(html_out.exists())
            self.assertIn("floor guard", html_out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
