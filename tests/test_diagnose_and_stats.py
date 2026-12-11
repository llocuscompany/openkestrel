from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from openkestrel import __version__, cli
from openkestrel.llm import certificate, diagnose, harm_test


def _make_unique_text(prefix: str, repeat: int) -> str:
    return " ".join(f"{prefix}_{i}" for i in range(repeat))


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
