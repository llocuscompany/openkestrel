"""Comprehensive tests for OpenKestrel v0.3.0 appliance DX, security, hardware, gateway & watchdog."""
from __future__ import annotations

import io
import json
import os
import signal
import ssl
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from openkestrel import __version__, cli
from openkestrel.gateway import (
    MetricsCollector,
    MultiGpuGateway,
    PASTree,
    PrefixAwareRouter,
    WorkerEndpoint,
    anthropic_to_openai_request,
    estimate_anthropic_input_tokens,
    openai_to_anthropic_response,
)
from openkestrel.hardware import (
    GpuDevice,
    classify_cuda_arch,
    discover_hardware,
    evaluate_driver_policy,
    plan_mixed_gpu_placement,
    recommend_checkpoints,
    select_backend,
)
from openkestrel.llm.adapters import sglang as sglang_adapter
from openkestrel.llm.adapters import vllm as vllm_adapter
from openkestrel.llm.optimize import build_optimization_plan
from openkestrel.security import (
    KeyStore,
    configure_exposure,
    detect_cloud_environment,
    generate_self_signed_tls,
)
from openkestrel.serve import (
    ModelSpec,
    MultiModelSupervisor,
    build_worker_command,
    generate_launchd_plist,
    generate_systemd_unit,
)


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible mock worker (optionally supports native /v1/messages)."""

    supports_native_anthropic = False
    last_received_oai_body: dict | None = None

    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path in ("/health", "/v1/models"):
            body = json.dumps({"status": "ok", "object": "list", "data": [{"id": "mock-model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}

        if self.path == "/v1/messages":
            if not self.supports_native_anthropic:
                self.send_response(404)
                self.end_headers()
                return
            resp = {
                "id": "msg_native_123",
                "type": "message",
                "role": "assistant",
                "model": body.get("model", "mock-model"),
                "content": [{"type": "text", "text": "native-anthropic-ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 12, "output_tokens": 4, "cache_read_input_tokens": 8},
            }
            raw = json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if self.path == "/v1/chat/completions":
            type(self).last_received_oai_body = body
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"reasoning_content": "step1"}, "finish_reason": None}]},
                    {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"content": "hello "}, "finish_reason": None}]},
                    {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"content": "world"}, "finish_reason": None}]},
                    {
                        "id": "chatcmpl-1",
                        "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'}}]}, "finish_reason": "tool_calls"}],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 6, "prompt_tokens_details": {"cached_tokens": 16}},
                    },
                ]
                for c in chunks:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            has_tools = bool(body.get("tools"))
            msg: dict = {"role": "assistant", "content": "<think>plan</think>answer-ok"}
            finish = "stop"
            if has_tools:
                msg = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_abc", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Boston"}'}}
                    ],
                }
                finish = "tool_calls"
            resp = {
                "id": "chatcmpl-999",
                "object": "chat.completion",
                "model": body.get("model", "mock-model"),
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": 32,
                    "completion_tokens": 9,
                    "prompt_tokens_details": {"cached_tokens": 24},
                },
            }
            raw = json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self.send_response(404)
        self.end_headers()


class TestZeroWeightMutationInvariant(unittest.TestCase):
    def test_optimizer_never_emits_weight_quantization(self):
        plans = build_optimization_plan("Qwen/Qwen3-32B", engine="vllm", lossless_only=False)["plans"]
        for p in plans:
            self.assertNotIn("quantization", p["settings"])
            self.assertNotIn("--quantization", p["server_args"])

    def test_adapters_reject_weight_mutation_keys(self):
        with self.assertRaises(ValueError):
            vllm_adapter.server_args(vllm_adapter.Plan(engine="vllm", artifact="Qwen/Qwen3-32B", artifact_id="bad", label="bad", settings={"quantization": "fp8"}), "Qwen/Qwen3-32B")
        with self.assertRaises(ValueError):
            sglang_adapter.server_args(vllm_adapter.Plan(engine="sglang", artifact="Qwen/Qwen3-32B", artifact_id="bad", label="bad", settings={"quantization": "awq"}), "Qwen/Qwen3-32B")

    def test_serve_rejects_forbidden_quantization_flag(self):
        hw = discover_hardware(gpus_override=[], backends_override={"vllm": None, "sglang": None, "llama-server": "/bin/echo"})
        spec = ModelSpec(checkpoint="Qwen/Qwen2.5-0.5B-Instruct", extra_args=["--quantization", "fp8"])
        sel = select_backend(spec.checkpoint, hw)
        with self.assertRaises(ValueError):
            build_worker_command(spec, sel, port=18080, gpu_ids=[], home=Path(tempfile.mkdtemp()), auto_bootstrap=False)


class TestHardwareAndFallbackMatrix(unittest.TestCase):
    def test_all_gpu_generations_classified(self):
        self.assertEqual(classify_cuda_arch((8, 0), "NVIDIA A100"), "Ampere")
        self.assertEqual(classify_cuda_arch((8, 6), "RTX 3090"), "Ampere")
        self.assertEqual(classify_cuda_arch((8, 9), "NVIDIA L4"), "Ada Lovelace")
        self.assertEqual(classify_cuda_arch((9, 0), "NVIDIA H100"), "Hopper")
        self.assertEqual(classify_cuda_arch((10, 0), "NVIDIA B200"), "Datacenter Blackwell")
        self.assertEqual(classify_cuda_arch((10, 3), "NVIDIA B300"), "Datacenter Blackwell")
        self.assertIn("Blackwell", classify_cuda_arch((12, 0), "RTX 5090"))
        self.assertIn("Spark", classify_cuda_arch((12, 1), "DGX Spark GB10"))

    def test_driver_policy_tiers(self):
        self.assertEqual(evaluate_driver_policy("620.70.10").tier, "cuda13")
        self.assertEqual(evaluate_driver_policy("550.90.07").tier, "cuda12_pin")
        self.assertEqual(evaluate_driver_policy("550.90.07").vllm_spec, "vllm==0.32.0")
        self.assertEqual(evaluate_driver_policy("525.60.11").tier, "unsupported")

    def test_mixed_gpu_isolation_and_unmodified_recommendations(self):
        g0 = GpuDevice(0, "RTX 5090", (12, 0), "Consumer/Pro Blackwell", 32768, "580.65.06")
        g1 = GpuDevice(1, "RTX 4090", (8, 9), "Ada Lovelace", 24576, "580.65.06")
        hw = discover_hardware(
            gpus_override=[g0, g1],
            os_override="Linux",
            arch_override="x86_64",
            backends_override={"vllm": "/usr/bin/vllm", "sglang": None, "llama-server": "/usr/bin/llama-server"},
        )
        self.assertTrue(hw.mixed_generation)
        placements = plan_mixed_gpu_placement(hw, [{"model": "mA", "estimated_vram_gib": 20}, {"model": "mB", "estimated_vram_gib": 14}])
        self.assertEqual(len(placements), 2)
        self.assertNotEqual(placements[0].gpu_indices, placements[1].gpu_indices)

        recs = recommend_checkpoints(hw)
        self.assertGreater(len(recs), 0)
        for r in recs:
            self.assertIn("none (unmodified", r["weight_mutation"])

        # 3-tier deterministic fallback ladder: GGUF always picks llama-server, safetensors picks vllm on Linux CUDA
        self.assertEqual(select_backend("org/model-Q4_K_M.gguf", hw).engine, "llamacpp")
        self.assertEqual(select_backend("Qwen/Qwen2.5-7B-Instruct", hw).engine, "vllm")

    def test_apple_silicon_and_wsl2_and_cpu_fallback(self):
        mac_hw = discover_hardware(gpus_override=[], os_override="Darwin", arch_override="arm64", ram_gib_override=64.0, backends_override={"vllm": None, "vllm-metal": None, "llama-server": "/opt/bin/llama-server"})
        self.assertTrue(mac_hw.is_apple_silicon)
        self.assertEqual(select_backend("Qwen/Qwen2.5-7B-Instruct", mac_hw).engine, "llamacpp")

        wsl_hw = discover_hardware(gpus_override=[], os_override="Linux", arch_override="x86_64", wsl2_override=True, ram_gib_override=16.0, backends_override={"vllm": None, "sglang": None, "llama-server": None})
        self.assertTrue(wsl_hw.is_wsl2)
        sel = select_backend("Qwen/Qwen2.5-0.5B-Instruct", wsl_hw)
        self.assertEqual(sel.engine, "llamacpp")
        self.assertIsNone(sel.binary)


class TestSecurityKeysAndExposure(unittest.TestCase):
    def test_salted_hashed_key_lifecycle_and_rate_limit(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            ks = KeyStore(path=(home / "keys.json"))
            secret, created = ks.create_key(name="ci", scope=["model-a"], rate_limit_rpm=2, expires_in_s=3600.0)
            key_id = created["id"]

            # Secret must NEVER appear in plaintext on disk
            raw_disk = (home / "keys.json").read_text(encoding="utf-8")
            self.assertNotIn(secret, raw_disk)
            self.assertIn("pbkdf2_hmac_sha256", raw_disk)

            # Verify valid + RPM limit
            self.assertTrue(ks.verify(secret, model="model-a").allowed)
            self.assertTrue(ks.verify(secret, model="model-a").allowed)
            over = ks.verify(secret, model="model-a")
            self.assertFalse(over.allowed)
            self.assertEqual(over.status_code, 429)

            # Scope check (inference cannot do admin)
            ks2 = KeyStore(path=(home / "keys.json"))
            self.assertFalse(ks2.verify(secret, model="model-b").allowed)

            # Renew invalidates old secret
            new_secret, renewed = ks2.renew_key(key_id, expires_in_s=7200.0)
            self.assertIsNotNone(renewed)
            self.assertFalse(ks2.verify(secret, model="model-a").allowed)
            self.assertTrue(ks2.verify(new_secret, model="model-a").allowed)

            # Revoke invalidates new secret
            self.assertTrue(ks2.revoke_key(key_id))
            self.assertFalse(ks2.verify(new_secret, model="model-a").allowed)

    def test_cloud_detection_and_self_signed_tls(self):
        rp = detect_cloud_environment(env={"RUNPOD_POD_ID": "abc123"}, port=8000)
        self.assertEqual(rp["provider"], "runpod")
        self.assertIn("abc123-8000.proxy.runpod.net", rp["reachable_url"])

        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            cfg = configure_exposure(mode="public", port=8443, self_signed=True, home=home)
            self.assertEqual(cfg["bind_host"], "0.0.0.0")
            self.assertTrue(cfg["tls"])
            self.assertTrue(Path(cfg["cert_path"]).exists())
            self.assertTrue(Path(cfg["key_path"]).exists())


class TestGatewayAnthropicAndPrefixOrdering(unittest.TestCase):
    def test_system_role_ordering_preserved_for_prefix_cache(self):
        anth = {
            "model": "mock-model",
            "system": [{"type": "text", "text": "TOP_SYS", "cache_control": {"type": "ephemeral"}}],
            "messages": [
                {"role": "user", "content": "turn 1"},
                {"role": "assistant", "content": "reply 1"},
                {"role": "system", "content": "MID_TURN_SYS"},
                {"role": "user", "content": "turn 2"},
            ],
            "max_tokens": 64,
        }
        oai = anthropic_to_openai_request(anth)
        roles = [m["role"] for m in oai["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "system", "user"])
        self.assertEqual(oai["messages"][0]["content"], "TOP_SYS")
        self.assertEqual(oai["messages"][3]["content"], "MID_TURN_SYS")
        self.assertGreater(estimate_anthropic_input_tokens(anth), 0)

    def test_pas_tree_prefix_affinity_and_overload_spill(self):
        tree = PASTree(chunk_chars=16)
        tree.record("a" * 64, "w1")
        w, depth = tree.match("a" * 64 + "suffix", {"w1", "w2"})
        self.assertEqual(w, "w1")
        self.assertGreaterEqual(depth, 4)

        w1 = WorkerEndpoint("w1", "m", "http://127.0.0.1:1", "vllm")
        w2 = WorkerEndpoint("w2", "m", "http://127.0.0.1:2", "vllm")
        router = PrefixAwareRouter([w1, w2], overload_delta=1)
        chosen1, _ = router.select_worker("m", "shared_prefix_" * 10)
        # Keep chosen1 busy beyond overload_delta
        chosen1.active_requests = 5
        chosen2, info2 = router.select_worker("m", "shared_prefix_" * 10)
        self.assertNotEqual(chosen1.worker_id, chosen2.worker_id)
        self.assertEqual(info2["reason"], "overload_spill")

    def test_gateway_e2e_openai_anthropic_auth_tls_and_streaming(self):
        mock_srv = HTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        mock_port = mock_srv.server_address[1]
        t_mock = threading.Thread(target=mock_srv.serve_forever, daemon=True)
        t_mock.start()

        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            ks = KeyStore(path=(home / "keys.json"))
            api_key, _ = ks.create_key(name="e2e")
            cert, key = generate_self_signed_tls(home / "tls")

            w = WorkerEndpoint(
                worker_id="w-0",
                model="mock-model",
                base_url=f"http://127.0.0.1:{mock_port}",
                engine="vllm",
                supports_anthropic_messages=True,  # Mock returns 404 -> tests automatic fallback!
            )
            router = PrefixAwareRouter([w])
            gw = MultiGpuGateway(
                router,
                host="127.0.0.1",
                port=0,
                key_store=ks,
                tls_cert=cert,
                tls_key=key,
                home=home,
            )
            gw.start()
            ctx = ssl._create_unverified_context()
            try:
                # 1. Unauthenticated request must fail with 401
                req_noauth = urllib.request.Request(
                    f"{gw.base_url}/v1/messages",
                    data=json.dumps({"model": "mock-model", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with self.assertRaises(urllib.error.HTTPError) as cm:
                    urllib.request.urlopen(req_noauth, context=ctx)
                self.assertEqual(cm.exception.code, 401)

                # 2. Authenticated OpenAI chat completion (Authorization: Bearer)
                req_oai = urllib.request.Request(
                    f"{gw.base_url}/v1/chat/completions",
                    data=json.dumps({"model": "mock-model", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                )
                with urllib.request.urlopen(req_oai, context=ctx) as resp:
                    oai_data = json.loads(resp.read().decode())
                self.assertEqual(oai_data["usage"]["prompt_tokens_details"]["cached_tokens"], 24)

                # 3. Authenticated Anthropic /v1/messages (x-api-key) with tool_use + fallback translation
                req_anth = urllib.request.Request(
                    f"{gw.base_url}/v1/messages",
                    data=json.dumps({
                        "model": "mock-model",
                        "system": "You are helpful.",
                        "messages": [{"role": "user", "content": "Weather in Boston?"}],
                        "tools": [{"name": "get_weather", "description": "weather", "input_schema": {"type": "object"}}],
                        "max_tokens": 64,
                    }).encode(),
                    headers={"Content-Type": "application/json", "x-api-key": api_key, "anthropic-version": "2023-06-01"},
                )
                with urllib.request.urlopen(req_anth, context=ctx) as resp:
                    anth_data = json.loads(resp.read().decode())
                self.assertEqual(anth_data["type"], "message")
                self.assertEqual(anth_data["stop_reason"], "tool_use")
                self.assertEqual(anth_data["content"][0]["type"], "tool_use")
                self.assertEqual(anth_data["content"][0]["name"], "get_weather")
                self.assertEqual(anth_data["usage"]["cache_read_input_tokens"], 24)

                # 4. Authenticated Anthropic streaming SSE (thinking + text + tool_use)
                req_stream = urllib.request.Request(
                    f"{gw.base_url}/v1/messages",
                    data=json.dumps({
                        "model": "mock-model",
                        "messages": [{"role": "user", "content": "stream please"}],
                        "stream": True,
                        "max_tokens": 64,
                    }).encode(),
                    headers={"Content-Type": "application/json", "x-api-key": api_key},
                )
                with urllib.request.urlopen(req_stream, context=ctx) as resp:
                    sse_text = resp.read().decode("utf-8")
                self.assertIn("event: message_start", sse_text)
                self.assertIn("thinking_delta", sse_text)
                self.assertIn("text_delta", sse_text)
                self.assertIn("input_json_delta", sse_text)
                self.assertIn("event: message_stop", sse_text)

                # 5. /v1/messages/count_tokens + /metrics Prometheus
                req_cnt = urllib.request.Request(
                    f"{gw.base_url}/v1/messages/count_tokens",
                    data=json.dumps({"model": "mock-model", "messages": [{"role": "user", "content": "count me"}]}).encode(),
                    headers={"Content-Type": "application/json", "x-api-key": api_key},
                )
                with urllib.request.urlopen(req_cnt, context=ctx) as resp:
                    cnt = json.loads(resp.read().decode())
                self.assertGreater(cnt["input_tokens"], 0)

                with urllib.request.urlopen(f"{gw.base_url}/metrics", context=ctx) as resp:
                    prom = resp.read().decode()
                self.assertIn("kestrel_requests_total 3", prom)
                self.assertIn("kestrel_cached_tokens_total", prom)
            finally:
                gw.stop()
                mock_srv.shutdown()
                mock_srv.server_close()


class TestSupervisorWatchdogCrashRecovery(unittest.TestCase):
    def test_watchdog_restarts_killed_worker_and_resumes_serving(self):
        worker_script = """
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[1])
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        b = json.dumps({"status": "ok"}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        b = json.dumps({"id": "c1", "choices": [{"index": 0, "message": {"role": "assistant", "content": "recovered-ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
HTTPServer(("127.0.0.1", port), H).serve_forever()
"""
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            script_path = home / "mock_worker.py"
            script_path.write_text(worker_script, encoding="utf-8")

            def _fake_builder(spec, selection, *, port, gpu_ids, home, auto_bootstrap):
                return [sys.executable, str(script_path), str(port)], dict(os.environ), "mock-1.0"

            hw = discover_hardware(gpus_override=[], backends_override={"llama-server": "/bin/echo"})
            sup = MultiModelSupervisor(
                [ModelSpec(checkpoint="mock/tiny-unmodified")],
                host="127.0.0.1",
                port=0,
                home=home,
                hw=hw,
                auto_bootstrap=False,
                watchdog_interval_s=0.3,
                ready_timeout_s=15.0,
                command_builder=_fake_builder,
            )
            status = sup.start()
            try:
                old_pid = status["workers"][0]["pid"]
                self.assertEqual(status["workers"][0]["weight_mutation"], "none (unmodified)")

                # Kill worker with SIGKILL (-9) and verify watchdog auto-recovers
                os.kill(old_pid, signal.SIGKILL)
                deadline = time.time() + 10.0
                recovered = False
                while time.time() < deadline:
                    if sup.workers[0].restart_count >= 1 and sup.workers[0].endpoint.healthy and sup.workers[0].proc.pid != old_pid:
                        recovered = True
                        break
                    time.sleep(0.2)
                self.assertTrue(recovered, "Watchdog did not restart killed worker in time")

                # Serve fresh request after crash recovery
                req = urllib.request.Request(
                    f"{sup.gateway.base_url}/v1/chat/completions",
                    data=json.dumps({"model": "mock/tiny-unmodified", "messages": [{"role": "user", "content": "ping"}]}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    out = json.loads(resp.read().decode())
                self.assertEqual(out["choices"][0]["message"]["content"], "recovered-ok")
                self.assertGreaterEqual(sup.metrics.worker_restarts, 1)
            finally:
                sup.stop()


class TestApplianceCLISubcommands(unittest.TestCase):
    def _run_cli(self, argv: list[str], home: Path) -> tuple[int, str]:
        old = os.environ.get("KESTREL_HOME")
        os.environ["KESTREL_HOME"] = str(home)
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                rc = cli.main(argv)
            return rc, buf.getvalue()
        finally:
            if old is None:
                os.environ.pop("KESTREL_HOME", None)
            else:
                os.environ["KESTREL_HOME"] = old

    def test_cli_doctor_recommend_key_api_serve_dryrun_metrics_packs(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            rc, out = self._run_cli(["doctor", "--json"], home)
            self.assertEqual(rc, 0)
            doc = json.loads(out)
            self.assertEqual(doc["openkestrel_version"], "0.3.1")
            self.assertIn("zero_weight_mutation", doc["weight_mutation_policy"])

            rc, out = self._run_cli(["recommend", "--json"], home)
            self.assertEqual(rc, 0)
            rec = json.loads(out)
            self.assertGreater(len(rec["recommendations"]), 0)

            rc, out = self._run_cli(["key", "--create", "--label", "test", "--json"], home)
            self.assertEqual(rc, 0)
            key_id = json.loads(out)["key_id"]

            rc, out = self._run_cli(["key", "--list", "--json"], home)
            self.assertEqual(rc, 0)
            self.assertEqual(len(json.loads(out)["keys"]), 1)

            rc, out = self._run_cli(["key", "--revoke", key_id, "--json"], home)
            self.assertEqual(rc, 0)

            rc, out = self._run_cli(["api", "expose", "--mode", "localhost", "--port", "8123", "--json"], home)
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["port"], 8123)

            rc, out = self._run_cli(["serve", "Qwen/Qwen2.5-0.5B-Instruct", "--dry-run", "--json"], home)
            self.assertEqual(rc, 0)
            plan = json.loads(out)
            self.assertEqual(plan["plan"][0]["weight_mutation"], "none (unmodified)")

            rc, out = self._run_cli(["packs", "--json"], home)
            self.assertEqual(rc, 0)
            self.assertGreater(len(json.loads(out)["packs"]), 0)

            rc, out = self._run_cli(["metrics", "--json"], home)
            self.assertEqual(rc, 0)

            unit = generate_systemd_unit(models=["Qwen/Qwen2.5-0.5B-Instruct"], port=8000)
            self.assertIn("ExecStart=", unit)
            plist = generate_launchd_plist(models=["Qwen/Qwen2.5-0.5B-Instruct"], port=8000, home=home)
            self.assertIn("cc.llocus.openkestrel", plist)


if __name__ == "__main__":
    unittest.main()
