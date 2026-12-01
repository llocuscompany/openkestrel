"""Public Ollama adapter & task-owned loopback Ollama server (stdlib-only HTTP)."""
from __future__ import annotations

import json
import os
import shlex
import signal
import socket
import ssl
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Sequence
from urllib.error import URLError
from urllib.request import HTTPSHandler, ProxyHandler, Request, build_opener

from openkestrel.llm.core import Plan
from openkestrel.llm.files import hash_file
from openkestrel.llm.metrics import proc_table, tree_pids
from openkestrel.llm.tokenization import decode, encode
from openkestrel.plugins import FrontierPlugin, plan_uses_frontier, require_frontier_authorization


def server_args(
    plan: Plan,
    host_args: Sequence[str] = (),
    plugin: FrontierPlugin | None = None,
) -> list[str]:
    if plan_uses_frontier(plan.settings):
        authorized = require_frontier_authorization(plan.settings, plugin)
        return list(authorized.server_args(plan, list(host_args)))
    return ["run", plan.artifact] + list(host_args)


def opener(base: str) -> Any:
    """Loopback HTTP opener with proxies disabled."""
    if not base.startswith("https://"):
        return build_opener(ProxyHandler({}))
    return build_opener(ProxyHandler({}), HTTPSHandler(context=ssl._create_unverified_context()))


def http(
    base: str,
    route: str,
    data: dict[str, Any] | None = None,
    timeout: float = 600,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    body = json.dumps(data).encode("utf-8") if data is not None else None
    request = Request(base + route, body, {"Content-Type": "application/json", **(headers or {})})
    with opener(base).open(request, timeout=timeout) as response:
        return dict(json.load(response))


def events(
    base: str,
    route: str,
    data: dict[str, Any],
    timeout: float = 600,
    require_done: bool = False,
    headers: dict[str, str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Streamed server-sent JSON events (`data:` lines) until `[DONE]`."""
    request = Request(
        base + route,
        json.dumps(data).encode("utf-8"),
        {"Content-Type": "application/json", **(headers or {})},
    )
    with opener(base).open(request, timeout=timeout) as response:
        for line in response:
            if line.startswith(b"data:"):
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    return
                yield json.loads(payload)
    if require_done:
        raise ValueError("Streaming response ended without [DONE]")


def start_server(binary: str, models_dir: str, env: dict[str, str]) -> tuple[Any, str]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    environment = {k: v for k, v in os.environ.items() if not k.startswith("OLLAMA_")}
    environment.update(env)
    environment.update(OLLAMA_HOST=f"127.0.0.1:{port}", OLLAMA_MODELS=models_dir)
    process = subprocess.Popen(
        [binary, "serve"],
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return process, f"http://127.0.0.1:{port}"


def stop_server(process: Any) -> None:
    table = proc_table()
    owned = tree_pids(table, [process.pid])
    for sig in (signal.SIGTERM, signal.SIGKILL):
        current = proc_table()
        for pid in owned:
            if pid in current and current[pid].start == table[pid].start:
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass


def check_artifact(base: str, tag: str, expected_hash: str) -> None:
    show = http(base, "/api/show", {"model": tag})
    lines = [
        shlex.split(line)
        for line in show["modelfile"].splitlines()
        if line.startswith(("FROM ", "ADAPTER "))
    ]
    if len(lines) != 1 or lines[0][0] != "FROM" or len(lines[0]) != 2:
        raise ValueError("Cannot identify a single GGUF backing artifact")
    if hash_file(Path(lines[0][1])) != expected_hash:
        raise ValueError("Ollama tag differs from its scored GGUF")


def request(
    base: str, tag: str, text: str, count: int, options: dict[str, Any]
) -> dict[str, Any]:
    greedy = {
        **options,
        "temperature": 0,
        "top_k": 1,
        "seed": 0,
        "num_predict": count,
        "stop": [],
    }
    return http(
        base,
        "/api/generate",
        {
            "model": tag,
            "prompt": text,
            "raw": True,
            "think": False,
            "stream": False,
            "keep_alive": -1,
            "options": greedy,
        },
    )


class OllamaSession:
    def __init__(
        self, plan: Plan, tokenizer: Any, options: dict[str, Any], expected_hash: str
    ):
        self.plan, self.tokenizer = plan, tokenizer
        self.diagnostics: list[dict[str, Any]] = []
        self.process, self.base = start_server(
            options.get("binary", "ollama"),
            options["models_dir"],
            plan.settings.get("env", {}),
        )
        try:
            deadline = time.monotonic() + options.get("startup_timeout_seconds", 60)
            while True:
                if self.process.poll() is not None:
                    raise RuntimeError("Ollama server exited")
                try:
                    http(self.base, "/api/tags", timeout=1)
                    break
                except (URLError, TimeoutError):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Ollama startup timed out") from None
                    time.sleep(0.1)
            check_artifact(self.base, plan.artifact, expected_hash)
        except BaseException:
            self.close()
            raise

    def generate(
        self, prompt_ids: list[int], new_tokens: int, stop: bool = False
    ) -> tuple[list[int], float]:
        start = time.perf_counter()
        text = decode(self.tokenizer, prompt_ids)
        if encode(self.tokenizer, text) != prompt_ids:
            self.diagnostics.append({"kind": "prompt_roundtrip_mismatch"})
        reply = request(
            self.base, self.plan.artifact, text, new_tokens, self.plan.settings.get("options", {})
        )
        if reply.get("thinking"):
            self.diagnostics.append({"kind": "separate_thinking_output"})
        if reply.get("prompt_eval_count") != len(prompt_ids):
            self.diagnostics.append(
                {
                    "kind": "prompt_count_mismatch",
                    "expected": len(prompt_ids),
                    "reported": reply.get("prompt_eval_count"),
                }
            )
        reported = reply.get("eval_count")
        if reported != new_tokens and not (
            stop and isinstance(reported, int) and 0 < reported < new_tokens
        ):
            self.diagnostics.append(
                {
                    "kind": "generated_count_mismatch",
                    "expected": new_tokens,
                    "reported": reply.get("eval_count"),
                }
            )
        ids = encode(self.tokenizer, reply["response"])
        return ids, time.perf_counter() - start

    def close(self) -> None:
        stop_server(self.process)
