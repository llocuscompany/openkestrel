"""Tests for `kestrel asap`, `kestrel llm`, and open HTML swap-control certificates."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from openkestrel import cli
from openkestrel.llm import asap, certificate, local
from openkestrel.llm.core import Plan
from openkestrel.plugins import FrontierPlugin, PluginStatus


class _FakeLicensedFrontierPlugin(FrontierPlugin):
    """Simulates a licensed frontier plugin to verify `kestrel asap` NEVER picks frontier plans."""

    name = "fake-frontier"
    version = "9.9.9"

    def status(self) -> PluginStatus:
        return PluginStatus(
            name=self.name,
            version=self.version,
            installed=True,
            licensed=True,
            sub="test@example.com",
            tier="pro",
            features=("subq",),
        )

    def verify_token(self, token: str) -> PluginStatus:
        return self.status()

    def build_frontier_plans(
        self,
        model: str,
        *,
        engine: str,
        context_length: int,
        prompt_tokens: int,
    ) -> list[Plan]:
        return [
            Plan(
                label="frontier-secret-plan",
                engine=engine,
                model=model,
                args={"max_model_len": context_length, "secret_mode": "on"},
                env={"KESTREL_SECRET": "1"},
                frontier=True,
                notes="Should never appear in kestrel asap",
            )
        ]


class TestAsapPublicOnly(unittest.TestCase):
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
                "p_cores": [0, 2, 4, 6],
                "vulkan": True,
                "env": {},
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

    def test_asap_never_selects_frontier_even_with_licensed_plugin(self):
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
            work = Path(td) / "asap_gpu"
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
                    str(work),
                ])
            self.assertEqual(rc, 0)
            cfg = json.loads((work / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["engine"], "vllm")
            self.assertEqual(cfg["mode"], "public_only")
            plans = cfg["plans"]
            self.assertGreaterEqual(len(plans), 3)
            for entry in plans:
                self.assertFalse(entry["frontier"], f"Frontier plan leaked into asap: {entry}")
                self.assertNotIn("secret_mode", entry["settings"])
                self.assertNotIn("prompt_filter", entry["label"])
                self.assertNotIn("sparse_decode", entry["label"])
                self.assertNotIn("frontier", entry["label"])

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
                "p_cores": [0, 2, 4, 6],
                "vulkan": True,
                "env": {},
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

        # PASS case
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
            self.assertIn("PASS", out)
            self.assertIn("flash attention", out)
            self.assertTrue((work / "report.json").exists())
            cert_path = work / "certificate-lookup.html"
            self.assertTrue(cert_path.exists())
            html_text = cert_path.read_text(encoding="utf-8")
            self.assertIn("OpenKestrel", html_text)
            self.assertIn("PASS", html_text)

        # FAIL case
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
            self.assertTrue(html_out.exists())
            html_doc = html_out.read_text(encoding="utf-8")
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
            seen_names = []
            speeds = {
                "ollama": 40.0,
                "ollama+cpu": 30.0,
                "ollama+fa": 50.0,
                "ollama+batch1024": 48.0,
                "ollama+fa+batch1024": 58.0,
            }

            def _fake_run(o, model, name, env, options, timing, task, new_tokens, task_tokens, score=False):
                seen_names.append(name)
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
            for n in seen_names:
                self.assertNotIn("frontier", n)
                self.assertNotIn("subq", n)
                self.assertNotIn("prompt_filter", n)
                self.assertNotIn("sparse_decode", n)


if __name__ == "__main__":
    unittest.main()
