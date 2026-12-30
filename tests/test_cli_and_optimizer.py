"""End-to-end tests for openkestrel CLI, public optimizer, certification, and security guards."""
from __future__ import annotations

import base64
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from openkestrel.cli import main
from openkestrel.licensing import license_path, machine_id, save_token
from openkestrel.llm.adapters.vllm import plan_env, server_args
from openkestrel.llm.core import Plan
from openkestrel.llm.harm_test import certify_swap_control, thresholds, verdict
from openkestrel.llm.optimize import build_optimization_plan, export_serving_recipe
from openkestrel.plugins import LicenseRequiredError


def _fake_syntax_token() -> str:
    payload = base64.urlsafe_b64encode(b'{"v":1,"sub":"demo","tier":"paid"}').rstrip(b"=").decode()
    sig = base64.urlsafe_b64encode(b"\x00" * 64).rstrip(b"=").decode()
    return f"kf1.{payload}.{sig}"


class TestOpenKestrel(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_public_optimizer_and_frontier_hint(self):
        short_res = build_optimization_plan(
            "meta-llama/Llama-3.1-8B-Instruct",
            context_length=8192,
            prompt_tokens=2048,
            include_int4=True,
            include_mtp=True,
            public_drafter="org/public-draft-1b",
            use_frontier=False,
        )
        labels = [p["label"] for p in short_res["plans"]]
        self.assertIn("vllm:bf16", labels)
        self.assertNotIn("vllm:fp8", labels)
        self.assertIn("vllm:bf16+fp8kv", labels)
        self.assertNotIn("vllm:fp8+fp8kv", labels)
        self.assertIn("vllm:bf16+flashinfer", labels)
        self.assertIn("vllm:bf16+triton", labels)
        self.assertIn("vllm:bf16+ngram", labels)
        self.assertNotIn("vllm:int4", labels)
        self.assertIn("vllm:bf16+mtp", labels)
        self.assertIn("vllm:bf16+drafter", labels)
        self.assertIsNone(short_res["frontier_hint"])

        long_res = build_optimization_plan(
            "meta-llama/Llama-3.1-8B-Instruct",
            context_length=65536,
            prompt_tokens=61440,
            use_frontier=False,
        )
        self.assertIsNotNone(long_res["frontier_hint"])
        self.assertEqual(long_res["frontier_hint"]["regime"], "long_context")
        self.assertFalse(long_res["frontier_hint"]["licensed"])

    def test_injected_frontier_settings_and_custom_backend_rejected(self):
        for bad_settings in (
            {"subq": {"budget": 1024}},
            {"prompt_filter": {"ratio": 0.4}},
            {"subq": {"budget": 1024}, "prompt_filter": {"ratio": 0.4}},
            {"frontier": {"mode": "fast"}},
        ):
            p = Plan(engine="vllm", artifact="m", artifact_id="id", settings=bad_settings)
            with self.assertRaises(LicenseRequiredError):
                server_args(p, plugin=None)
            with self.assertRaises(LicenseRequiredError):
                plan_env(p, plugin=None)
            with self.assertRaises(LicenseRequiredError):
                export_serving_recipe(p, plugin=None)

        # Sneaking CUSTOM backend via stock_backend must also fail
        p_custom = Plan(engine="vllm", artifact="m", artifact_id="id",
                        settings={"stock_backend": "CUSTOM"})
        with self.assertRaises(ValueError):
            server_args(p_custom, plugin=None)

    def test_cli_plan_json_injection_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            plan_file = Path(d) / "evil.json"
            plan_file.write_text(json.dumps({
                "engine": "vllm",
                "artifact": "meta-llama/Llama-3.1-8B-Instruct",
                "settings": {"subq": {"budget": 1024}, "prompt_filter": {"ratio": 0.4}},
            }), encoding="utf-8")
            rc, out, err = self._run_cli([
                "optimize", "--model", "meta-llama/Llama-3.1-8B-Instruct",
                "--no-frontier", "--plan-json", str(plan_file),
            ])
            self.assertNotEqual(rc, 0)
            self.assertIn("frontier", err.lower())

    def test_login_logout_permissions_and_symlink_protection(self):
        with patch("openkestrel.cli.get_frontier_plugin", return_value=None), tempfile.TemporaryDirectory() as d:
            old = os.environ.get("KESTREL_HOME")
            os.environ["KESTREL_HOME"] = d
            try:
                tok = _fake_syntax_token()
                rc, out, err = self._run_cli(["login", tok, "--json"])
                self.assertEqual(rc, 0, err)
                lp = license_path()
                self.assertTrue(lp.exists())
                mode = stat.S_IMODE(lp.stat().st_mode)
                self.assertEqual(mode, 0o600)

                rc, out, err = self._run_cli(["license", "--json"])
                self.assertEqual(rc, 0)
                data = json.loads(out)
                self.assertEqual(data["machine_id"], machine_id())
                self.assertTrue(data["token_present"])

                rc, out, err = self._run_cli(["logout", "--json"])
                self.assertEqual(rc, 0)
                self.assertFalse(lp.exists())

                # Symlink attack on license.json must be rejected
                target = Path(d) / "target.txt"
                target.write_text("do-not-overwrite", encoding="utf-8")
                os.symlink(target, lp)
                with self.assertRaises(PermissionError):
                    save_token(tok)
                self.assertEqual(target.read_text(encoding="utf-8"), "do-not-overwrite")
            finally:
                if old is None:
                    os.environ.pop("KESTREL_HOME", None)
                else:
                    os.environ["KESTREL_HOME"] = old

    def test_certify_swap_control_cli(self):
        self.assertEqual(thresholds((30, 60), 60, alpha=0.05, delta=0.05)[1], 0)
        self.assertTrue(verdict([0] * 60, 60))
        self.assertFalse(verdict([1] * 5, 60))

        res = certify_swap_control([True] * 60, [True] * 60, family="grasshopper")
        self.assertTrue(res.certified)
        self.assertEqual(res.harms, 0)

        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "outcomes.json"
            f.write_text(json.dumps({
                "baseline_pass": [True] * 60,
                "candidate_pass": [True] * 60,
            }), encoding="utf-8")
            rc, out, err = self._run_cli([
                "certify", "--family", "vole", "--n", "60",
                "--outcomes-json", str(f), "--json",
            ])
            self.assertEqual(rc, 0, err)
            self.assertTrue(json.loads(out)["certified"])


    def test_symlinked_config_dir_and_fifo_and_certify_invalid_args(self):
        with patch("openkestrel.cli.get_frontier_plugin", return_value=None), tempfile.TemporaryDirectory() as d:
            real_dir = Path(d) / "real"
            real_dir.mkdir()
            (real_dir / "license.json").write_text('{"token":"x"}', encoding="utf-8")
            sym_dir = Path(d) / "sym"
            os.symlink(real_dir, sym_dir)

            old = os.environ.get("KESTREL_HOME")
            os.environ["KESTREL_HOME"] = str(sym_dir)
            try:
                rc, out, err = self._run_cli(["logout"])
                self.assertNotEqual(rc, 0)
                self.assertTrue((real_dir / "license.json").exists(), "logout deleted file through symlinked KESTREL_HOME!")

                # FIFO at license.json must NOT hang
                fifo_dir = Path(d) / "fifo_home"
                fifo_dir.mkdir()
                os.mkfifo(fifo_dir / "license.json")
                os.environ["KESTREL_HOME"] = str(fifo_dir)
                rc2, out2, err2 = self._run_cli(["license", "--json"])
                self.assertEqual(rc2, 0)
                self.assertFalse(json.loads(out2)["token_present"])
            finally:
                if old is None:
                    os.environ.pop("KESTREL_HOME", None)
                else:
                    os.environ["KESTREL_HOME"] = old

        # Invalid certify args must return rc=2 cleanly without traceback
        for bad_args in (["certify", "--n", "0"], ["certify", "--alpha", "2.0"], ["certify", "--delta", "0"]):
            rc, out, err = self._run_cli(bad_args)
            self.assertEqual(rc, 2)
            self.assertIn("Error:", err)

if __name__ == "__main__":
    unittest.main()
