"""Tests for unified `kestrel asap`, `kestrel llm`, and open HTML swap-control certificates."""
from __future__ import annotations

import io
import json
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from openkestrel import cli
from openkestrel.llm import asap, local
from openkestrel.llm.core import Plan
from openkestrel.plugins import FrontierPlugin, PluginStatus


class _FakeLicensedFrontierPlugin(FrontierPlugin):
    """Simulates a licensed Kestrel Frontier plugin registered via the plugin SPI."""

    name = "kestrel-frontier"
    version = "0.1.0"

    def status(self) -> PluginStatus:
        return PluginStatus(
            name=self.name,
            version=self.version,
            licensed=True,
            sub="test@example.com",
            tier="paid",
            features=("subq",),
        )

    def verify_token(self, token: str) -> PluginStatus:
        return self.status()

    def candidates(
        self,
        *,
        model: str,
        engine: str,
        context_length: int,
        prompt_tokens: int,
        base_plans: list[Plan],
    ) -> list[Plan]:
        return [
            Plan(
                engine=engine,
                artifact=model,
                artifact_id="fake-artifact",
                settings={"context_length": context_length, "frontier": {"mode": "fast"}},
                label="vllm:frontier-fast",
            )
        ]

    def server_args(self, plan: Plan, base_args: list[str]) -> list[str]:
        return [*base_args, "--attention-backend", "CUSTOM"]

    def plan_env(self, plan: Plan) -> dict[str, str]:
        return {"KESTREL_FRONTIER_MODE": "fast"}

    def serving_recipe(self, plan: Plan) -> dict[str, object]:
        return {"tier": "paid", "label": plan.label, "args": ["--attention-backend", "CUSTOM"], "env": self.plan_env(plan)}


class TestUnifiedKestrelAsap(unittest.TestCase):
    def test_asap_explain_ollama(self):
        fake_found = {
            "gpu": None,
            "engines": [],
            "server": None,
            "ollama": {
                "bin": "/usr/local/bin/ollama",
                "base": "http://127.0.0.1:11434",
                "models": ["qwen3-0.6b:latest"],
                "hardware": "12-core CPU, 16 GB RAM",
                "p_cores": 6,
                "vulkan": True,
                "yours": {},
            },
        }
        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "asap_work"
            buf = io.StringIO()
            with mock.patch.object(asap, "detect", return_value=fake_found), redirect_stdout(buf):
                rc = cli.main([
                    "asap",
                    "qwen3-0.6b",
                    "--explain",
                    "--traffic",
                    "standard",
                    "--quick",
                    "--work",
                    str(work),
                ])
            self.assertEqual(rc, 0)
            cfg = json.loads((work / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["engine"], "ollama")
            self.assertEqual(cfg["mode"], "public_only")
            self.assertEqual(cfg["model"], "qwen3-0.6b:latest")
            self.assertTrue((work / "prompts.json").exists())
            self.assertTrue((work / "task.jsonl").exists())
            self.assertTrue((work / "types.json").exists())
            self.assertIn(f"kestrel llm serve {work}", buf.getvalue())

    def test_asap_unifies_licensed_frontier_and_honors_no_frontier(self):
        fake_found = {
            "gpu": "NVIDIA H100 80GB HBM3",
            "engines": ["vllm"],
            "server": None,
            "ollama": None,
        }
        fake_plugin = _FakeLicensedFrontierPlugin()
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "fake-model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")

            # Default with licensed plugin: includes frontier + public under the same command
            work_frontier = Path(td) / "asap_frontier"
            buf = io.StringIO()
            with (
                mock.patch.object(asap, "detect", return_value=fake_found),
                mock.patch("openkestrel.llm.optimize.get_frontier_plugin", return_value=fake_plugin),
                redirect_stdout(buf),
            ):
                rc = cli.main([
                    "asap",
                    str(model_dir),
                    "--explain",
                    "--traffic",
                    "standard",
                    "--work",
                    str(work_frontier),
                ])
            self.assertEqual(rc, 0)
            cfg = json.loads((work_frontier / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["engine"], "vllm")
            self.assertEqual(cfg["mode"], "frontier+public")
            frontier_entries = [p for p in cfg["plans"] if p["frontier"]]
            self.assertEqual(len(frontier_entries), 1)
            self.assertEqual(frontier_entries[0]["label"], "vllm:frontier-fast")

            # With --no-frontier: strictly public settings only
            work_public = Path(td) / "asap_public"
            buf2 = io.StringIO()
            with (
                mock.patch.object(asap, "detect", return_value=fake_found),
                mock.patch("openkestrel.llm.optimize.get_frontier_plugin", return_value=fake_plugin),
                redirect_stdout(buf2),
            ):
                rc2 = cli.main([
                    "asap",
                    str(model_dir),
                    "--explain",
                    "--traffic",
                    "standard",
                    "--no-frontier",
                    "--work",
                    str(work_public),
                ])
            self.assertEqual(rc2, 0)
            cfg2 = json.loads((work_public / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg2["mode"], "public_only")
            self.assertGreaterEqual(len(cfg2["plans"]), 3)
            for entry in cfg2["plans"]:
                self.assertFalse(entry["frontier"], f"Frontier plan leaked with --no-frontier: {entry}")

    def test_asap_end_to_end_ollama_pass_and_fail(self):
        fake_found = {
            "gpu": None,
            "engines": [],
            "server": None,
            "ollama": {
                "bin": "/usr/local/bin/ollama",
                "base": "http://127.0.0.1:11434",
                "models": ["qwen3-0.6b:latest"],
                "hardware": "12-core CPU, 16 GB RAM",
                "p_cores": 6,
                "vulkan": True,
                "yours": {},
            },
        }
        all_ok = "1" * 200
        swap_ok = "0" + "1" * 199
        cand_fail = "0" * 10 + "1" * 190

        def _make_report(cand_correct: str) -> dict:
            return {
                "engine": "ollama",
                "mode": "public_only",
                "wall_hours": 0.05,
                "load": 1,
                "winner": "ollama+fa",
                "results": [
                    {
                        "name": "ollama",
                        "tokens_per_second": 40.0,
                        "prefill_tokens_per_second": 120.0,
                        "decode_tokens_per_second": 40.0,
                        "loads": {"1": {"prompts": {"seconds": [1.0, 1.0]}, "package_joules_per_token": 0.5}},
                        "correct": all_ok,
                    },
                    {
                        "name": "ollama+cpu",
                        "tokens_per_second": 35.0,
                        "prefill_tokens_per_second": 100.0,
                        "decode_tokens_per_second": 35.0,
                        "loads": {"1": {"prompts": {"seconds": [1.2, 1.2]}, "package_joules_per_token": 0.6}},
                        "correct": swap_ok,
                    },
                    {
                        "name": "ollama+fa",
                        "tokens_per_second": 52.0,
                        "prefill_tokens_per_second": 160.0,
                        "decode_tokens_per_second": 52.0,
                        "loads": {"1": {"prompts": {"seconds": [0.75, 0.75]}, "package_joules_per_token": 0.4}},
                        "correct": cand_correct,
                    },
                ],
                "noise": [{"kind": "same-weights-cross-engine", "plans": ["ollama", "ollama+cpu"]}],
                "against": {
                    "1": {
                        "best_public": "ollama",
                        "label": "Ollama defaults",
                        "plain_label": "Ollama defaults",
                        "vs_best_public": 1.30,
                        "vs_plain": 1.30,
                    }
                },
                "serve": {
                    "engine": "ollama",
                    "model": "qwen3-0.6b:latest",
                    "tag": "qwen3-0.6b-kestrel",
                    "env": {"OLLAMA_FLASH_ATTENTION": "1"},
                    "options": {},
                },
            }

        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "pass_run"
            buf = io.StringIO()
            with (
                mock.patch.object(asap, "detect", return_value=fake_found),
                mock.patch.object(local, "search", return_value=_make_report(all_ok)),
                mock.patch.object(asap.energy, "power_issues", return_value=[]),
                mock.patch.object(asap.sys.stdin, "isatty", return_value=False),
                redirect_stdout(buf),
            ):
                rc = cli.main(["asap", "qwen3-0.6b", "--traffic", "standard", "--quick", "--work", str(work)])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("Kestrel asap:", out)
            self.assertIn("PASS", out)
            self.assertIn("flash attention", out)
            cert_path = work / "certificate-lookup.html"
            self.assertTrue(cert_path.exists())
            html_text = cert_path.read_text(encoding="utf-8")
            self.assertIn("Kestrel by llocus", html_text)
            self.assertIn("PASS", html_text)

        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "fail_run"
            buf = io.StringIO()
            with (
                mock.patch.object(asap, "detect", return_value=fake_found),
                mock.patch.object(local, "search", return_value=_make_report(cand_fail)),
                mock.patch.object(asap.energy, "power_issues", return_value=[]),
                mock.patch.object(asap.sys.stdin, "isatty", return_value=False),
                redirect_stdout(buf),
            ):
                rc = cli.main(["asap", "qwen3-0.6b", "--traffic", "standard", "--quick", "--work", str(work)])
            self.assertEqual(rc, 1)
            self.assertIn("Not served: it did not pass every certificate", buf.getvalue())

    def test_llm_certificate_cli_and_render(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ref = base / "ref.jsonl"
            swp = base / "swap.jsonl"
            cand = base / "cand.jsonl"
            html_out = base / "cert.html"

            ref.write_text(
                "".join(json.dumps({"event": "task", "seed": i, "score": 1}) + "\n" for i in range(200)),
                encoding="utf-8",
            )
            swp.write_text(
                "".join(
                    json.dumps({"event": "task", "seed": i, "score": 0 if i < 2 else 1}) + "\n"
                    for i in range(200)
                ),
                encoding="utf-8",
            )
            cand.write_text(
                "".join(
                    json.dumps({"event": "task", "seed": i, "score": 0 if i == 0 else 1}) + "\n"
                    for i in range(200)
                ),
                encoding="utf-8",
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main([
                    "llm",
                    "certificate",
                    "--reference",
                    str(ref),
                    "--swap",
                    str(swp),
                    "--candidate",
                    str(cand),
                    "--setting",
                    "FP8 KV cache",
                    "--model",
                    "Llama-3.1-8B",
                    "--out",
                    str(html_out),
                    "--json",
                ])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertTrue(data["passed"])
            self.assertEqual(data["tasks"], 200)
            html_doc = html_out.read_text(encoding="utf-8")
            self.assertIn("Kestrel accuracy certificate", html_doc)
            self.assertIn("FP8 KV cache", html_doc)
            self.assertIn("PASS", html_doc)

    def test_llm_serve_dispatches_ollama(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            report = {
                "engine": "ollama",
                "serve": {
                    "engine": "ollama",
                    "model": "qwen3-0.6b:latest",
                    "tag": "qwen3-0.6b-kestrel",
                    "env": {"OLLAMA_FLASH_ATTENTION": "1"},
                    "options": {"num_batch": 1024},
                },
            }
            (work / "report.json").write_text(json.dumps(report), encoding="utf-8")
            with mock.patch.object(local, "serve", return_value=0) as m_serve:
                rc = cli.main(["llm", "serve", str(work)])
            self.assertEqual(rc, 0)
            m_serve.assert_called_once()

    def test_local_search_public_switches_and_combo(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            prompts = [{"messages": [{"role": "user", "content": "hi"}]}]
            tasks = [{"messages": [{"role": "user", "content": f"q{i}"}], "answer": "1"} for i in range(200)]
            (work / "prompts.json").write_text(json.dumps(prompts), encoding="utf-8")
            (work / "task.jsonl").write_text(
                "".join(json.dumps(t) + "\n" for t in tasks), encoding="utf-8"
            )
            cfg = {
                "engine": "ollama",
                "mode": "public_only",
                "model": "qwen3-0.6b:latest",
                "work_dir": str(work),
                "prompts": str(work / "prompts.json"),
                "task": str(work / "task.jsonl"),
                "new_tokens": 32,
                "task_tokens": 8,
                "ollama": {
                    "bin": "/usr/local/bin/ollama",
                    "base": "http://127.0.0.1:11434",
                    "models": ["qwen3-0.6b:latest"],
                    "hardware": "12-core CPU, 16 GB RAM",
                    "p_cores": 6,
                    "vulkan": True,
                    "yours": {},
                },
            }
            speeds = {
                "ollama": 40.0,
                "ollama+cpu": 30.0,
                "ollama+fa": 50.0,
                "ollama+batch1024": 48.0,
                "ollama+fa+batch1024": 58.0,
            }

            def _fake_run(o, model, name, env, options, timing, task, new_tokens, task_tokens, score=False):
                tps = speeds.get(name, 38.0)
                out = {
                    "name": name,
                    "env": dict(env),
                    "options": dict(options),
                    "tokens_per_second": tps,
                    "prefill_tokens_per_second": tps * 3.0,
                    "decode_tokens_per_second": tps,
                    "on_gpu": name != "ollama+cpu",
                    "mtp": False,
                    "loads": {"1": {"prompts": {"seconds": [10.0 / tps]}}},
                }
                if score:
                    out["correct"] = ("0" + "1" * 199) if name == "ollama+cpu" else ("1" * 200)
                return out

            with mock.patch.object(local, "run", side_effect=_fake_run):
                rep = local.search(cfg, lambda _ev: None)

            self.assertEqual(rep["winner"], "ollama+fa+batch1024")
            self.assertEqual(rep["noise"][0]["kind"], "same-weights-cross-engine")



class TestOllamaAsapUxAndPerformance(unittest.TestCase):
    def setUp(self):
        self._answers_td = tempfile.TemporaryDirectory()
        self.addCleanup(self._answers_td.cleanup)
        p = mock.patch.object(local, "ANSWERS", Path(self._answers_td.name) / "answers")
        p.start()
        self.addCleanup(p.stop)

    def _make_work_cfg(
        self,
        td: str,
        *,
        n_tasks: int = 16,
        quick: bool = False,
        max_minutes: float | None = None,
        yours: dict[str, str] | None = None,
        vulkan: bool = False,
        p_cores: int | None = 6,
        full_context: bool = False,
    ) -> tuple[Path, dict]:
        work = Path(td) / "work"
        work.mkdir(parents=True, exist_ok=True)
        prompts = [{"messages": [{"role": "user", "content": "hello world " * 40}]} for _ in range(2)]
        tasks = [
            {"messages": [{"role": "user", "content": f"Code {i} is 42. What is it?"}], "answer": "42", "prefix": "The answer is \\boxed{"}
            for i in range(n_tasks)
        ]
        (work / "prompts.json").write_text(json.dumps(prompts), encoding="utf-8")
        (work / "task.jsonl").write_text(
            "".join(json.dumps(t) + "\n" for t in tasks), encoding="utf-8"
        )
        cfg = {
            "engine": "ollama",
            "mode": "public_only",
            "model": "qwen3-0.6b:latest",
            "work_dir": str(work),
            "prompts": str(work / "prompts.json"),
            "task": str(work / "task.jsonl"),
            "new_tokens": 64,
            "task_tokens": 16,
            "quick": quick,
            "max_minutes": max_minutes,
            "full_context": full_context,
            "ollama": {
                "binary": "/usr/local/bin/ollama",
                "store": str(work / "models"),
                "models": ["qwen3-0.6b:latest"],
                "hardware": "12-core CPU, 16 GB RAM",
                "p_cores": p_cores,
                "vulkan": vulkan,
                "yours": yours or {},
            },
        }
        return work, cfg

    def test_live_progress_formatting_and_no_frozen_duplicate_lines(self):
        # Simulate non-TTY non---details progress across timing, head-to-head, and accuracy grading
        err = io.StringIO()
        now = [1000.0]

        def fake_monotonic():
            return now[0]

        with (
            mock.patch.object(asap.time, "monotonic", side_effect=fake_monotonic),
            mock.patch.object(asap.sys.stderr, "isatty", return_value=False),
            redirect_stderr(err),
        ):
            asap._reset_progress(details=False)
            now[0] = 1005.0
            asap._progress({
                "event": "status",
                "stage": "Ollama's defaults: timing",
                "phase": "timing settings",
                "step": 1,
                "total": 8,
                "detail": "Ollama's defaults",
            })
            asap._progress({"event": "measurement", "name": "ollama", "tokens_per_second": 10.0})
            now[0] = 1072.0
            asap._progress({"event": "measurement", "name": "ollama+fa", "tokens_per_second": 15.7})
            asap._progress({
                "event": "status",
                "stage": "Ollama on 6 fast cores: timing",
                "phase": "timing settings",
                "step": 3,
                "total": 8,
                "detail": "Ollama on 6 fast cores",
            })
            # Head-to-head multiple steps must NOT collapse to a single frozen duplicate line
            now[0] = 1130.0
            asap._progress({
                "event": "status",
                "stage": "Ollama's defaults: head-to-head (1/4)",
                "phase": "head-to-head",
                "step": 1,
                "total": 4,
                "detail": "Ollama's defaults",
            })
            now[0] = 1165.0
            asap._progress({
                "event": "status",
                "stage": "Ollama reading prompts in bigger batches: head-to-head (2/4)",
                "phase": "head-to-head",
                "step": 2,
                "total": 4,
                "detail": "Ollama reading prompts in bigger batches",
            })
            # Accuracy grading with ETA
            now[0] = 1190.0
            asap._progress({
                "event": "status",
                "stage": "Ollama's defaults: 12/40 tasks",
                "phase": "checking accuracy",
                "step": 12,
                "total": 40,
                "detail": "Ollama's defaults",
                "eta_s": 80.0,
            })
            now[0] = 1220.0
            asap._progress({
                "event": "status",
                "stage": "Ollama's defaults: 24/40 tasks",
                "phase": "checking accuracy",
                "step": 24,
                "total": 40,
                "detail": "Ollama's defaults",
                "eta_s": 40.0,
            })

        lines = [ln.strip() for ln in err.getvalue().splitlines() if ln.strip()]
        self.assertEqual(len(lines), 6)
        self.assertIn("timing settings [3/8: Ollama on 6 fast cores] · 1m12s · best 1.57x", lines[1])
        self.assertIn("head-to-head [1/4: Ollama's defaults] · 2m10s · best 1.57x", lines[2])
        self.assertIn(
            "head-to-head [2/4: Ollama reading prompts in bigger batches] · 2m45s · best 1.57x",
            lines[3],
        )
        self.assertIn("checking accuracy [12/40: Ollama's defaults] · 3m10s · ~1m20s left", lines[4])
        self.assertIn("checking accuracy [24/40: Ollama's defaults] · 3m40s · ~40s left", lines[5])
        # Every emitted line is distinct (no frozen duplicate)
        self.assertEqual(len(set(lines)), len(lines))

    def test_bench_num_ctx_calculation_and_injection_without_mutating_saved_options(self):
        # Floor at 2048 for short prompts/tasks
        short_prompts = [{"messages": [{"role": "user", "content": "x" * 1500}]}]
        short_tasks = [{"messages": [{"role": "user", "content": "y" * 300}]}]
        self.assertEqual(local.compute_bench_num_ctx(short_prompts, short_tasks, 64, 16), 2048)

        # Medium prompts round up to clean power of 2 (<= 8192)
        med_prompts = [{"messages": [{"role": "user", "content": "x" * 12000}]}]
        self.assertEqual(local.compute_bench_num_ctx(med_prompts, [], 64, 16), 8192)

        # Very long prompts exceed 8192 and round up cleanly
        long_prompts = [{"messages": [{"role": "user", "content": "x" * 30000}]}]
        self.assertEqual(local.compute_bench_num_ctx(long_prompts, [], 128, 16), 16384)

        # Verify local.run() injects num_ctx into Ollama /api/chat options for warmup, timing, and grading
        # WITHOUT mutating out["options"] or user's OLLAMA_CONTEXT_LENGTH env
        seen_chat_options: list[dict] = []

        class _FakeProc:
            def poll(self):
                return None

        def _fake_http(base, route, data=None, timeout=600, headers=None):
            if route == "/api/tags":
                return {"models": []}
            if route == "/api/show":
                return {"capabilities": [], "model_info": {}}
            if route == "/api/ps":
                return {"models": [{"size_vram": 0}]}
            if route == "/api/chat":
                seen_chat_options.append(dict(data["options"]))
                return {
                    "message": {"content": "42}"},
                    "eval_count": 10,
                    "eval_duration": 1_000_000_000,
                    "prompt_eval_count": 20,
                    "prompt_eval_duration": 500_000_000,
                }
            raise AssertionError(f"Unexpected route {route}")

        o = {"binary": "/usr/bin/ollama", "store": "/tmp/models"}
        user_env = {"OLLAMA_CONTEXT_LENGTH": "131072", "OLLAMA_FLASH_ATTENTION": "1"}
        user_opts = {"num_batch": 1024}
        progress_calls: list[tuple[int, int]] = []

        with (
            mock.patch.object(local, "start_server", return_value=(_FakeProc(), "http://127.0.0.1:19999")) as m_start,
            mock.patch.object(local, "stop_server") as m_stop,
            mock.patch.object(local, "http", side_effect=_fake_http),
            mock.patch.object(local.energy, "package_counters", return_value=None),
        ):
            res = local.run(
                o,
                "qwen3-0.6b:latest",
                "ollama+yours",
                user_env,
                user_opts,
                short_prompts,
                [{"messages": [{"role": "user", "content": "q"}], "answer": "42", "prefix": "The answer is \\boxed{"}],
                64,
                16,
                progress=lambda done, total, _el: progress_calls.append((done, total)),
            )

        m_start.assert_called_once()
        m_stop.assert_called_once()
        self.assertEqual(progress_calls, [(1, 1)])
        # Warmup + 1 timing prompt + 1 grading task all received num_ctx=2048
        self.assertEqual(len(seen_chat_options), 3)
        for opt in seen_chat_options:
            self.assertEqual(opt.get("num_ctx"), 2048)
            self.assertEqual(opt.get("num_batch"), 1024)
        # Saved config is NOT polluted with bench num_ctx, and user env is preserved intact
        self.assertNotIn("num_ctx", res["options"])
        self.assertEqual(res["options"], {"num_batch": 1024})
        self.assertEqual(res["env"], user_env)

    def test_ollama_cli_modes_quick_default_thorough_and_max_minutes(self):
        fake_found = {
            "gpu": None,
            "engines": [],
            "server": None,
            "ollama": {
                "binary": "/usr/local/bin/ollama",
                "store": "/tmp/models",
                "models": ["qwen3-0.6b:latest"],
                "hardware": "12-core CPU, 16 GB RAM",
                "p_cores": 6,
                "vulkan": True,
                "yours": {},
            },
        }
        cases = [
            (["--quick"], 2, 16, True, False, None),
            ([], 4, 40, False, False, None),
            (["--thorough"], 4, 200, False, True, None),
            (["--max-minutes", "3.5"], 4, 40, False, False, 3.5),
        ]
        for extra_flags, exp_prompts, exp_tasks, exp_quick, exp_thorough, exp_max_min in cases:
            with self.subTest(flags=extra_flags), tempfile.TemporaryDirectory() as td:
                work = Path(td) / "w"
                buf = io.StringIO()
                with (
                    mock.patch.object(asap, "detect", return_value=fake_found),
                    redirect_stdout(buf),
                ):
                    rc = cli.main([
                        "asap",
                        "qwen3-0.6b",
                        "--explain",
                        "--traffic",
                        "standard",
                        "--work",
                        str(work),
                        *extra_flags,
                    ])
                self.assertEqual(rc, 0)
                cfg = json.loads((work / "config.json").read_text(encoding="utf-8"))
                prompts = json.loads((work / "prompts.json").read_text(encoding="utf-8"))
                tasks = [ln for ln in (work / "task.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(prompts), exp_prompts)
                self.assertEqual(len(tasks), exp_tasks)
                self.assertEqual(cfg["quick"], exp_quick)
                self.assertEqual(cfg["thorough"], exp_thorough)
                self.assertEqual(cfg["max_minutes"], exp_max_min)

    def test_quick_skips_face_off_and_upfront_summary_printed(self):
        with tempfile.TemporaryDirectory() as td:
            work, cfg = self._make_work_cfg(td, n_tasks=16, quick=True, max_minutes=5.0)
            events: list[dict] = []

            def _fake_run(o, model, name, env, options, timing, task, new_tokens, task_tokens, **kwargs):
                tps = 60.0 if name == "ollama+fa" else 40.0
                out = {
                    "name": name,
                    "env": dict(env),
                    "options": dict(options),
                    "tokens_per_second": tps,
                    "prefill_tokens_per_second": tps * 3.0,
                    "decode_tokens_per_second": tps,
                    "on_gpu": True,
                    "mtp": False,
                    "loads": {"1": {"prompts": {"tokens": [64], "seconds": [64.0 / tps]}}},
                }
                if task:
                    out["accuracy"] = 1.0
                    out["correct"] = "1" * len(task)
                return out

            with mock.patch.object(local, "run", side_effect=_fake_run):
                rep = local.search(cfg, events.append)

            self.assertEqual(rep["head_to_head"], {})
            self.assertFalse(any(ev.get("phase") == "head-to-head" for ev in events))

            # Also check upfront summary printed by run_asap before local.search
            fake_found = {
                "gpu": None,
                "engines": [],
                "server": None,
                "ollama": cfg["ollama"],
            }
            buf = io.StringIO()
            with (
                mock.patch.object(asap, "detect", return_value=fake_found),
                mock.patch.object(local, "search", return_value=rep),
                mock.patch.object(asap.energy, "power_issues", return_value=[]),
                mock.patch.object(asap.sys.stdin, "isatty", return_value=False),
                redirect_stdout(buf),
            ):
                rc = cli.main([
                    "asap",
                    "qwen3-0.6b",
                    "--traffic",
                    "standard",
                    "--quick",
                    "--max-minutes",
                    "5",
                    "--work",
                    str(Path(td) / "cli_run"),
                ])
            self.assertEqual(rc, 0)
            self.assertIn(
                "Ollama search (quick): ~6 settings, 2 timing prompts, 16 accuracy tasks, no head-to-head, max 5 min.",
                buf.getvalue(),
            )

    def test_max_minutes_stops_local_search_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            _, cfg = self._make_work_cfg(td, n_tasks=16, quick=False, max_minutes=1.0)
            clock = [1000.0]
            calls: list[str] = []

            def _fake_time():
                return clock[0]

            def _fake_run(o, model, name, env, options, timing, task, new_tokens, task_tokens, **kwargs):
                calls.append(f"{name}:{'task' if task else 'time'}")
                # Advance clock past the 1-minute budget after 2 timing trials
                clock[0] += 40.0
                return {
                    "name": name,
                    "env": dict(env),
                    "options": dict(options),
                    "tokens_per_second": 45.0 if name != "ollama" else 40.0,
                    "prefill_tokens_per_second": 120.0,
                    "decode_tokens_per_second": 40.0,
                    "on_gpu": True,
                    "mtp": False,
                    "loads": {"1": {"prompts": {"tokens": [64], "seconds": [1.5]}}},
                }

            events: list[dict] = []
            with (
                mock.patch.object(local.time, "time", side_effect=_fake_time),
                mock.patch.object(local, "run", side_effect=_fake_run),
            ):
                rep = local.search(cfg, events.append)

            self.assertTrue(rep.get("budget_stopped"))
            # Stopped right after budget was crossed (plain + 1 candidate = 2 calls, no face-off or grading)
            self.assertEqual(len(calls), 2)
            self.assertTrue(any(ev.get("event") == "warning" and "budget cap" in ev.get("message", "") for ev in events))

    def test_face_off_steady_threshold_and_yours_pruning(self):
        self.assertAlmostEqual(local.STEADY, 0.06)
        with tempfile.TemporaryDirectory() as td:
            _, cfg = self._make_work_cfg(
                td,
                n_tasks=16,
                quick=False,
                yours={"OLLAMA_CONTEXT_LENGTH": "131072"},
            )
            face_off_calls: list[str] = []

            def _fake_run(o, model, name, env, options, timing, task, new_tokens, task_tokens, **kwargs):
                # ollama+yours is 50% slower than winner -> must be excluded from face_off
                base_tps = {"ollama": 40.0, "ollama+yours": 20.0, "ollama+fa": 60.0}.get(name, 38.0)
                if timing and name in ("ollama", "ollama+fa", "ollama+yours") and name in seen_once:
                    face_off_calls.append(name)
                    # Drift by 5% (<= STEADY=6%) -> steady machine, no reverse pass!
                    if name == "ollama":
                        base_tps = 42.0
                if timing:
                    seen_once.add(name)
                out = {
                    "name": name,
                    "env": dict(env),
                    "options": dict(options),
                    "tokens_per_second": base_tps,
                    "prefill_tokens_per_second": base_tps * 3.0,
                    "decode_tokens_per_second": base_tps,
                    "on_gpu": True,
                    "mtp": False,
                    "loads": {"1": {"prompts": {"tokens": [64], "seconds": [64.0 / base_tps]}}},
                }
                if task:
                    out["accuracy"] = 1.0
                    out["correct"] = "1" * len(task)
                return out

            seen_once: set[str] = set()
            with mock.patch.object(local, "run", side_effect=_fake_run):
                rep = local.search(cfg, lambda _ev: None)

            # Only [ollama, ollama+fa] ran once forward; ollama+yours pruned (>15% slower); no reverse pass (5% <= 6%)
            self.assertEqual(face_off_calls, ["ollama", "ollama+fa"])
            self.assertNotIn("ollama+yours", rep["head_to_head"])

    def test_sequential_grading_never_spawns_concurrent_servers(self):
        with tempfile.TemporaryDirectory() as td:
            _, cfg = self._make_work_cfg(td, n_tasks=8, quick=True)
            lock = threading.Lock()
            active = [0]
            max_active = [0]

            def _fake_run(o, model, name, env, options, timing, task, new_tokens, task_tokens, **kwargs):
                if task:
                    with lock:
                        active[0] += 1
                        max_active[0] = max(max_active[0], active[0])
                    try:
                        time.sleep(0.02)
                    finally:
                        with lock:
                            active[0] -= 1
                tps = 55.0 if name == "ollama+fa" else 40.0
                out = {
                    "name": name,
                    "env": dict(env),
                    "options": dict(options),
                    "tokens_per_second": tps,
                    "prefill_tokens_per_second": tps * 3.0,
                    "decode_tokens_per_second": tps,
                    "on_gpu": True,
                    "mtp": False,
                    "loads": {"1": {"prompts": {"tokens": [64], "seconds": [1.0]}}},
                }
                if task:
                    out["accuracy"] = 1.0
                    out["correct"] = "1" * len(task)
                return out

            with mock.patch.object(local, "run", side_effect=_fake_run):
                local.search(cfg, lambda _ev: None)

            self.assertEqual(max_active[0], 1)

    def test_server_reuse_across_identical_env_trials(self):
        with tempfile.TemporaryDirectory() as td:
            _, cfg = self._make_work_cfg(td, n_tasks=4, quick=True, vulkan=True, p_cores=6)
            started_envs: list[dict[str, str]] = []
            stopped_procs: list[object] = []
            perf_ticks = [0.0]

            class _FakeProc:
                def __init__(self, idx: int):
                    self.idx = idx
                    self.alive = True

                def poll(self):
                    return None if self.alive else 0

            def _fake_perf_counter():
                perf_ticks[0] += 0.5
                return perf_ticks[0]

            def _fake_start(binary, store, env):
                started_envs.append(dict(env))
                p = _FakeProc(len(started_envs))
                return p, f"http://127.0.0.1:{20000 + p.idx}"

            def _fake_stop(proc):
                proc.alive = False
                stopped_procs.append(proc)

            def _fake_http(base, route, data=None, timeout=600, headers=None):
                if route == "/api/tags":
                    return {"models": []}
                if route == "/api/show":
                    return {"capabilities": [], "model_info": {}}
                if route == "/api/ps":
                    # Report CPU-only on plain so ollama+vulkan and ollama+gpuprefill both run!
                    idx = int(base.rsplit(":", 1)[1]) - 20001
                    is_vulkan = "OLLAMA_VULKAN" in started_envs[idx]
                    return {"models": [{"size_vram": 1024 if is_vulkan else 0}]}
                if route == "/api/chat":
                    return {
                        "message": {"content": "42}"},
                        "eval_count": 32,
                        "eval_duration": 500_000_000,
                        "prompt_eval_count": 40,
                        "prompt_eval_duration": 200_000_000,
                    }
                raise AssertionError(f"Unexpected route {route}")

            with (
                mock.patch.object(local.time, "perf_counter", side_effect=_fake_perf_counter),
                mock.patch.object(local, "start_server", side_effect=_fake_start),
                mock.patch.object(local, "stop_server", side_effect=_fake_stop),
                mock.patch.object(local, "http", side_effect=_fake_http),
                mock.patch.object(local.energy, "package_counters", return_value=None),
            ):
                rep = local.search(cfg, lambda _ev: None)

            # All 3 env == {} timing trials (ollama, ollama+threads6, ollama+batch1024) share started_envs[0]!
            # Both VULKAN trials (ollama+vulkan, ollama+gpuprefill) share started_envs[1]!
            # Timing starts 4 daemons total ({}, VULKAN, ngram, fa) for 7 trials, then grading reuses/switches cleanly.
            self.assertEqual(started_envs[0], {"OLLAMA_NOPRUNE": "1"})
            self.assertEqual(
                started_envs[1],
                {"OLLAMA_VULKAN": "1", "OLLAMA_IGPU_ENABLE": "1", "OLLAMA_NOPRUNE": "1"},
            )
            vulkan_starts = [
                e for e in started_envs
                if e == {"OLLAMA_VULKAN": "1", "OLLAMA_IGPU_ENABLE": "1", "OLLAMA_NOPRUNE": "1"}
            ]
            # Once for timing (shared by vulkan + gpuprefill), at most once more for grading swap control
            self.assertLessEqual(len(vulkan_starts), 2)
            # 7 timing trials + 2 graded settings = 9 trials total, done in <= 6 daemon starts
            self.assertLessEqual(len(started_envs), 6)
            # Every started daemon was stopped cleanly in finally
            self.assertEqual(len(stopped_procs), len(started_envs))
            self.assertIn("winner", rep)

if __name__ == "__main__":
    unittest.main()
