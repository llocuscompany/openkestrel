#!/usr/bin/env python3
"""Generate a reproducible 5-turn SWE-agent coding session capture & prefix-breaker control.

Demonstrates how a single changing token at the start of a system prompt (e.g., an
ISO timestamp, request ID, or capitalization tweak) collapses KV prefix-cache reuse
from ~75% overall (~88% warm) down to 0%, and how ``kestrel diagnose`` catches it
offline in milliseconds with zero GPU calls.

Usage:
    python examples/prefix_reuse_case_study/generate_demo.py
    kestrel diagnose examples/prefix_reuse_case_study/session_stable.jsonl
    kestrel diagnose examples/prefix_reuse_case_study/session_broken_prefix.jsonl
"""
from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent

SYSTEM_CORE = (
    "You are an autonomous software engineering agent fixing a bug in pytest's "
    "symlinked directory collection logic. Always inspect the relevant test and "
    "source files before editing, keep patches minimal, preserve backwards "
    "compatibility on POSIX and Windows, and run the targeted pytest suite after "
    "every edit. Available tools: read_file, grep_search, apply_patch, run_shell. "
    "When citing code, include exact file paths and line numbers. "
) * 14  # ~1,200+ words so turn 1 is realistic SWE-agent length (~1,800 est. tokens)

TURNS: list[tuple[str, str]] = [
    (
        "Issue: pytest crashes with FileNotFoundError during collection when a test "
        "directory contains a broken symlink or a symlink pointing outside rootdir. "
        "Reproduce and locate the exact path traversal code in src/_pytest/pathlib.py.",
        "I will search for symlink handling in src/_pytest/pathlib.py using grep_search "
        "and inspect visit() / scandir() error handling.",
    ),
    (
        "Tool output (grep_search): src/_pytest/pathlib.py:722: def visit(path, recurse): "
        "calls os.scandir(path) and entry.is_dir() without catching OSError on dangling "
        "symlinks. Line 748 invokes recurse(entry) before checking entry.is_symlink().",
        "Let me read lines 715-770 of src/_pytest/pathlib.py and testing/test_pathlib.py "
        "to confirm how ELOOP and ENOENT are handled across platforms.",
    ),
    (
        "Tool output (read_file): Lines 722-765 show visit() iterates sorted(os.scandir(path)) "
        "and calls symlink_or_skip() only on recursive descent, missing top-level broken links "
        "when resolve_package_path() resolves parent directories.",
        "Root cause confirmed. I will apply a minimal patch in visit() to guard entry.is_dir() "
        "against OSError (ENOENT/ELOOP) and add a regression test in testing/test_pathlib.py.",
    ),
    (
        "Tool output (apply_patch): Applied cleanly to src/_pytest/pathlib.py (+8 -2) and "
        "testing/test_pathlib.py (+24 -0). Ready to run targeted tests.",
        "Running pytest testing/test_pathlib.py -k symlink to verify the fix and ensure no "
        "regressions on valid symlinked packages.",
    ),
    (
        "Tool output (run_shell): 14 passed, 0 failed in 0.42s. All symlink collection tests "
        "pass including broken symlinks, circular symlinks, and valid external symlinks.",
        "All tests pass. Summarizing the root cause, minimal diff, and verification output "
        "for the final pull request description.",
    ),
]


def _write_trace(path: Path, mutate_prefix: bool) -> None:
    messages: list[dict[str, str]] = []
    rows: list[str] = []
    for i, (user_msg, asst_msg) in enumerate(TURNS):
        sys_text = (
            f"[req_ts=2026-12-15T12:00:0{i}Z] {SYSTEM_CORE}"
            if mutate_prefix
            else SYSTEM_CORE
        )
        req_msgs = [{"role": "system", "content": sys_text}, *messages, {"role": "user", "content": user_msg}]
        record = {
            "model": "qwen3-coder-32b",
            "messages": req_msgs,
            "response": {"choices": [{"message": {"role": "assistant", "content": asst_msg}}]},
            "latency_ms": 420.0 + i * 35.0,
        }
        rows.append(json.dumps(record))
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": asst_msg})
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    stable = OUT_DIR / "session_stable.jsonl"
    broken = OUT_DIR / "session_broken_prefix.jsonl"
    _write_trace(stable, mutate_prefix=False)
    _write_trace(broken, mutate_prefix=True)
    print(f"Wrote {stable.name} and {broken.name}")


if __name__ == "__main__":
    main()
