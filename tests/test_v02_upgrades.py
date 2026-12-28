"""End-to-end unit tests for OpenKestrel v0.2 lossless harness, SSE telemetry,
anti-contamination guards, thinking-off controls, decisive-first ordering, and new adapters."""
from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from openkestrel.cli import main as cli_main
from openkestrel.llm import asap
from openkestrel.llm.model_info import inspect_model_dir
from openkestrel.llm.optimize import build_optimization_plan, plan_is_lossless


class _MockSSEServer:
    """Loopback OpenAI-compatible SSE server recording payloads and simulating cached/fresh tokens."""

    def __init__(self, *, cached_tokens: int = 0):
        self.cached_tokens = cached_tokens
        self.received_payloads: list[dict] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "mock-model"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/metrics":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    hits = parent.cached_tokens
                    self.wfile.write(
                        f"vllm:prefix_cache_hits_total {hits}\n"
                        f"vllm:prefix_cache_queries_total 1000\n".encode()
                    )
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.received_payloads.append(payload)

                if payload.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    # Simulate prefill latency before first token
                    time.sleep(0.015)
                    for idx, tok in enumerate(["The ", "answer ", "is ", "42."]):
                        if idx > 0:
                            time.sleep(0.004)
                        ev = {"choices": [{"delta": {"content": tok}}]}
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                        self.wfile.flush()
                    usage_ev = {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 500,
                            "completion_tokens": 4,
                            "prompt_tokens_details": {"cached_tokens": parent.cached_tokens},
                        },
                    }
                    self.wfile.write(f"data: {json.dumps(usage_ev)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    body = json.dumps({
                        "choices": [{"message": {"content": "The answer is \\boxed{42}."}}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 6},
                    }).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self._srv.server_address[1]}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._srv.shutdown()
        self._srv.server_close()


class TestOpenKestrelV02(unittest.TestCase):
    def test_lossless_only_mode_excludes_all_quantization(self):
        res = build_optimization_plan(
            "Qwen/Qwen3-32B",
            engine="vllm",
            context_length=32768,
            prompt_tokens=16384,
            public_drafter="incoai/Qwen3-32B-DFlash2",
            include_mtp=True,
            lossless_only=True,
            disable_prefix_caching=True,
            use_frontier=False,
        )
        self.assertTrue(res["lossless_only"])
        self.assertGreaterEqual(len(res["plans"]), 6)
        for p in res["plans"]:
            self.assertTrue(p["lossless"], f"Non-lossless plan leaked into --lossless: {p['label']}")
            self.assertTrue(plan_is_lossless(p["settings"]))
            self.assertNotIn("quantization", p["settings"])
            self.assertNotIn("kv_cache_dtype", p["settings"])
            self.assertIn("--no-enable-prefix-caching", p["server_args"])
        # DFlash drafter auto-detected
        drafter_plan = next(p for p in res["plans"] if p["label"].endswith("+drafter"))
        self.assertEqual(drafter_plan["settings"]["speculative"]["method"], "dflash")

    def test_prequantized_checkpoint_and_dspark_and_thinking_detection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "config.json").write_text(
                json.dumps({
                    "model_type": "inkling2",
                    "architectures": ["Inkling2ForCausalLM"],
                    "quantization_config": {"quant_method": "nvfp4"},
                    "vision_config": {"hidden_size": 1024},
                    "num_dspark_layers": 1,
                }),
                encoding="utf-8",
            )
            (root / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": "{% if reasoning_effort == 'none' %}no think{% endif %}"}),
                encoding="utf-8",
            )
            profile = inspect_model_dir(str(root))
            self.assertTrue(profile.is_prequantized)
            self.assertEqual(profile.quant_method, "nvfp4")
            self.assertTrue(profile.has_multimodal_towers)
            self.assertEqual(profile.native_draft_method, "dspark")
            self.assertEqual(profile.thinking_disable_kwargs.get("reasoning_effort"), "none")

            res = build_optimization_plan(str(root), engine="vllm", use_frontier=False)
            # Must NOT emit --quantization fp8 on a pre-quantized NVFP4 checkpoint
            for p in res["plans"]:
                self.assertNotIn("--quantization", p["server_args"], f"Double-quantized: {p['label']}")
            labels = [p["label"] for p in res["plans"]]
            self.assertIn("vllm:native", labels)
            self.assertIn("vllm:native+dspark", labels)

    def test_decisive_first_ordering(self):
        res = build_optimization_plan(
            "Qwen/Qwen3.8-27B",
            engine="vllm",
            public_drafter="incoai/Qwen3.8-27B-DFlash2",
            decisive_first=True,
            use_frontier=False,
        )
        labels = [p["label"] for p in res["plans"]]
        self.assertEqual(labels[0], "vllm:bf16")
        self.assertEqual(labels[1], "vllm:bf16+drafter")

    def test_llamacpp_and_basalt_adapters(self):
        lc = build_optimization_plan("/tmp/model.gguf", engine="llamacpp", lossless_only=True, use_frontier=False)
        self.assertTrue(all(p["lossless"] for p in lc["plans"]))
        fa_plan = next(p for p in lc["plans"] if p["label"] == "llamacpp:fa")
        self.assertIn("-fa", fa_plan["server_args"])

        bs = build_optimization_plan("/tmp/model", engine="basalt", use_frontier=False)
        chat_plan = next(p for p in bs["plans"] if p["label"] == "basalt:chat")
        self.assertIn("--chat-sessions", chat_plan["server_args"])

    def test_streaming_sse_telemetry_unseen_loads_thinking_off_and_contamination_guard(self):
        prompts = [
            {"messages": [{"role": "user", "content": f"Prompt {i}"}], "think": False}
            for i in range(10)
        ]
        plan_entry = {"label": "vllm:bf16", "server_args": [], "env": {}, "lossless": True}

        # 1. Clean run (0 cached tokens) across loads=(1, 4)
        with _MockSSEServer(cached_tokens=0) as srv:
            res = asap._run_openai_server_plan(
                "vllm",
                plan_entry,
                prompts,
                [{"messages": [{"role": "user", "content": "What is 6*7?"}], "answer": "42"}],
                new_tokens=16,
                task_tokens=16,
                emit=lambda ev: None,
                loads=(1, 4),
                thinking_disable_kwargs={"enable_thinking": False, "reasoning_effort": "none"},
                server_base_override=srv.base,
            )
            self.assertNotIn("error", res)
            self.assertFalse(res["contaminated"])
            self.assertEqual(res["prefix_cache_hit_rate"], 0.0)
            self.assertGreater(res["prefill_tokens_per_second"], 0.0)
            self.assertGreater(res["decode_tokens_per_second"], 0.0)
            self.assertGreater(res["ttft_p50_s"], 0.0)
            self.assertIn("1", res["loads"])
            self.assertIn("4", res["loads"])
            self.assertEqual(res["accuracy"], 1.0)
            # Confirm thinking_disable_kwargs were attached to requests
            streamed_reqs = [p for p in srv.received_payloads if p.get("stream")]
            self.assertTrue(len(streamed_reqs) >= 8)
            for req in streamed_reqs:
                ctk = req.get("chat_template_kwargs") or {}
                self.assertIs(ctk.get("enable_thinking"), False)
                self.assertEqual(ctk.get("reasoning_effort"), "none")
            # Confirm load 1 and load 4 used disjoint prompt contents!
            load1_msgs = {p["messages"][0]["content"] for p in streamed_reqs[:4]}
            load4_msgs = {p["messages"][0]["content"] for p in streamed_reqs[4:8]}
            self.assertTrue(load1_msgs.isdisjoint(load4_msgs))

        # 2. Contaminated run (250/500 cached tokens = 50% hit rate -> MUST flag contaminated=True!)
        with _MockSSEServer(cached_tokens=250) as srv:
            res_bad = asap._run_openai_server_plan(
                "vllm",
                plan_entry,
                prompts[:4],
                [],
                new_tokens=16,
                task_tokens=16,
                emit=lambda ev: None,
                loads=(1,),
                server_base_override=srv.base,
            )
            self.assertTrue(res_bad["contaminated"])
            self.assertGreater(res_bad["prefix_cache_hit_rate"], 0.2)

    def test_cli_optimize_lossless_and_decisive_first_flags(self):
        rc = cli_main([
            "optimize",
            "--model", "Qwen/Qwen3-32B",
            "--engine", "vllm",
            "--lossless",
            "--decisive-first",
            "--no-prefix-cache",
            "--json",
        ])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
