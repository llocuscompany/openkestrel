"""Hygiene audit: openkestrel must contain ZERO proprietary frontier code, cubins, or secrets."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_FILENAMES = (
    "page_select.py",
    "vllm_page_select.py",
    "page_kernels",
    "prompt_filter.py",
    "drafter.py",
    "combiner_runner.py",
    "mint.py",
    "kf_gate.h",
)

FORBIDDEN_EXTENSIONS = (".cubin", ".ptx", ".cu", ".so", ".pem", ".key")

FORBIDDEN_PATTERNS = [
    re.compile(r"\bvllm_page_select\b"),
    re.compile(r"\bPageSelectBackend\b"),
    re.compile(r"\bPageSelectImpl\b"),
    re.compile(r"\bKESTREL_PS_BUDGET\b"),
    re.compile(r"\bKESTREL_PS_SCORE\b"),
    re.compile(r"\bKESTREL_PS_GRAPHS\b"),
    re.compile(r"\bKESTREL_PS_ADAPTIVE\b"),
    re.compile(r"\bDEVELOPMENT\s*="),
    re.compile(r"BEGIN PRIVATE KEY"),
]


class TestOpenRepoHygiene(unittest.TestCase):
    def _iter_repo_files(self):
        for p in REPO_ROOT.rglob("*"):
            if ".git" in p.parts or "__pycache__" in p.parts or p.is_dir():
                continue
            yield p

    def test_no_forbidden_files_or_binaries(self):
        for p in self._iter_repo_files():
            for bad in FORBIDDEN_FILENAMES:
                self.assertNotIn(bad, p.name, f"Forbidden proprietary filename found: {p}")
            self.assertNotIn(p.suffix.lower(), FORBIDDEN_EXTENSIONS, f"Forbidden binary/secret file: {p}")

    def test_no_proprietary_symbols_in_source(self):
        for p in self._iter_repo_files():
            if p.name == "test_open_repo_hygiene.py":
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            for pat in FORBIDDEN_PATTERNS:
                self.assertIsNone(pat.search(text), f"Forbidden pattern {pat.pattern!r} found in {p}")


if __name__ == "__main__":
    unittest.main()
