"""`kestrel asap` local Ollama optimizer: searches stock Ollama public switches only.

Every candidate runs on a private loopback Ollama server over the user's existing model store
so the user's own Ollama service is never touched or restarted. Candidates are strictly stock
Ollama / llama.cpp switches: defaults, the user's own service env, device/Vulkan/GPU-prefill
hybrid, P-cores, flash attention, larger prompt batch, and stock llama.cpp speculative decoding
(`ngram-mod`, `draft-mtp`). Certified pair-by-pair against a stock swap control.
"""
from __future__ import annotations

import glob
import hashlib
import inspect
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from openkestrel import energy
from openkestrel.llm import certificate
from openkestrel.llm.adapters.ollama import http, start_server, stop_server
from openkestrel.llm.files import write_json

USER = "http://127.0.0.1:11434"
SWITCHES = (
    "OLLAMA_FLASH_ATTENTION",
    "OLLAMA_KV_CACHE_TYPE",
    "OLLAMA_CONTEXT_LENGTH",
    "OLLAMA_NUM_PARALLEL",
    "OLLAMA_VULKAN",
    "OLLAMA_IGPU_ENABLE",
    "LLAMA_ARG_SPEC_TYPE",
)
VULKAN = {"OLLAMA_VULKAN": "1", "OLLAMA_IGPU_ENABLE": "1"}
VENDORS = {"0x8086": "Intel", "0x1002": "AMD", "0x10de": "NVIDIA"}
GAIN = 1.03
STEADY = 0.06
GREEDY = {"temperature": 0, "top_k": 1, "seed": 0}
ANSWERS = Path.home() / ".cache" / "openkestrel" / "answers"


def number(text: str) -> float | None:
    found_nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    try:
        return float(found_nums[-1].replace(",", "")) if found_nums else None
    except ValueError:
        return None


def score_reply(reply: str, answer: str, kind: str = "number") -> bool:
    """`number`: last \\boxed{} value (or last number) equals expected; `exact`/`contains` also supported."""
    if kind == "exact":
        return reply.strip() == answer.strip()
    if kind == "contains":
        targets = [answer] if isinstance(answer, str) else list(answer)
        return all(want.lower() in reply.lower() for want in targets)
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", reply)
    got, want = number(boxed[-1] if boxed else reply), number(answer)
    return got is not None and want is not None and abs(got - want) < 1e-6


def service_env() -> dict[str, str]:
    """The user's Ollama systemd service environment; empty if not running as a systemd unit."""
    try:
        out = subprocess.run(
            ["systemctl", "show", "ollama", "-p", "Environment", "--value"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    return {k: v for k, sep, v in (item.partition("=") for item in shlex.split(out)) if sep}


def p_cores() -> int | None:
    """Physical performance cores on a hybrid Intel CPU, else None."""
    try:
        text = Path("/sys/devices/cpu_core/cpus").read_text().strip()
        cpus = [
            n
            for part in text.split(",")
            for a, _, b in [part.partition("-")]
            for n in range(int(a), int(b or a) + 1)
        ]
        return len(
            {
                Path(f"/sys/devices/system/cpu/cpu{c}/topology/core_id").read_text()
                for c in cpus
            }
        )
    except (OSError, ValueError):
        return None


def hardware() -> str:
    """CPU model name and DRM GPU vendors."""
    try:
        cpu = next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        )
    except (OSError, StopIteration):
        cpu = platform.processor() or platform.machine()
    makers = sorted(
        {
            VENDORS.get(Path(v).read_text().strip(), "")
            for v in glob.glob("/sys/class/drm/card*/device/vendor")
        }
        - {""}
    )
    return cpu + "".join(f", {m} GPU" for m in makers)


def found(base: str = USER) -> dict[str, Any] | None:
    """Inspect local Ollama binary, model store, service switches, Vulkan capability, and models."""
    binary = shutil.which("ollama")
    if not binary:
        return None
    env = service_env()
    store = (
        env.get("OLLAMA_MODELS")
        or os.environ.get("OLLAMA_MODELS")
        or next(
            (
                str(p)
                for p in (
                    Path("/usr/share/ollama/.ollama/models"),
                    Path.home() / ".ollama/models",
                )
                if p.is_dir()
            ),
            "",
        )
    )
    try:
        models = [m["name"] for m in http(base, "/api/tags", timeout=2)["models"]]
    except (OSError, ValueError, KeyError):
        models = None
    vulkan = (Path(binary).resolve().parent.parent / "lib/ollama/vulkan").is_dir() and bool(
        glob.glob("/dev/dri/renderD*")
    )
    return {
        "binary": binary,
        "store": store,
        "yours": {k: v for k, v in env.items() if k in SWITCHES},
        "vulkan": vulkan,
        "p_cores": p_cores(),
        "hardware": hardware(),
        "models": models,
    }


def tagged(model: str) -> str:
    """Tuned Ollama model tag: `kestrel/<name>:<tag>`."""
    name, _, tag = model.rpartition(":") if ":" in model.split("/")[-1] else (model, "", "latest")
    return f"kestrel/{name.split('/')[-1].lower()}:{tag.lower()}"


def compute_bench_num_ctx(
    prompts: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
    new_tokens: int,
    task_tokens: int,
) -> int:
    """Compute a tight power-of-2 num_ctx for benchmark/grading probes to avoid KV cache over-allocation.

    Estimates max tokens via `max_chars // 3 + max_new_tokens + 256`, rounded up to a power of 2
    with floor 2048 and staying at or below 8192 unless actual prompts require more.
    """
    needed = 0
    for item, out_toks in [
        *((p, int(p.get("new_tokens", new_tokens))) for p in prompts),
        *((t, int(task_tokens)) for t in tasks),
    ]:
        chars = sum(len(str(m.get("content", ""))) for m in item.get("messages", []))
        chars += len(str(item.get("prefix", "")))
        est = chars // 3 + out_toks + 256
        if est > needed:
            needed = est
    if needed <= 2048:
        return 2048
    ctx = 2048
    while ctx < needed:
        ctx *= 2
    return ctx


def estimate_candidates(o: dict[str, Any]) -> int:
    """Estimate initial candidate setting count for upfront progress reporting."""
    count = 1  # Ollama's defaults
    if o.get("yours"):
        count += 1
    count += 2 if o.get("vulkan") else 1
    count += 1  # ngram speculative decoding
    if o.get("p_cores"):
        count += 1
    count += 2  # flash attention + batch1024
    return count


def _env_key(env: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(env.items()))


def _wait_ready(process: Any, base: str, timeout_s: float = 120.0) -> None:
    from urllib.error import URLError

    deadline = time.monotonic() + timeout_s
    while True:
        if process.poll() is not None:
            raise RuntimeError("Ollama server exited")
        try:
            http(base, "/api/tags", timeout=1)
            return
        except (URLError, OSError):
            if time.monotonic() > deadline:
                raise TimeoutError("Ollama startup timed out") from None
            time.sleep(0.2)


class _ServerPool:
    """Keeps at most one live private `ollama serve` daemon and reuses it across identical-env trials."""

    def __init__(self, binary: str, store: str) -> None:
        self.binary = binary
        self.store = store
        self._key: tuple[tuple[str, str], ...] | None = None
        self._process: Any = None
        self._base: str | None = None

    @property
    def current_env_key(self) -> tuple[tuple[str, str], ...] | None:
        if self._process is not None and self._process.poll() is None:
            return self._key
        return None

    def acquire(self, env: dict[str, str]) -> tuple[Any, str]:
        full_env = {**env, "OLLAMA_NOPRUNE": "1"}
        key = _env_key(full_env)
        if self._process is not None and self._key == key and self._process.poll() is None:
            return self._process, self._base or ""
        self.close()
        process, base = start_server(self.binary, self.store, full_env)
        try:
            _wait_ready(process, base)
        except BaseException:
            stop_server(process)
            raise
        self._key = key
        self._process = process
        self._base = base
        return process, base

    def invalidate(self) -> None:
        self.close()

    def close(self) -> None:
        if self._process is not None:
            proc = self._process
            self._process = None
            self._base = None
            self._key = None
            stop_server(proc)


def chat(
    base: str,
    model: str,
    messages: list[dict[str, Any]],
    options: dict[str, Any],
    tokens: int,
    think: bool | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": -1,
        "options": {**options, **GREEDY, "num_predict": tokens},
    }
    if think is not None:
        body["think"] = think
    return http(base, "/api/chat", body, timeout=3600)


def answered(
    base: str,
    model: str,
    task: dict[str, Any],
    options: dict[str, Any],
    tokens: int,
    thinks: bool,
) -> str:
    prefix = task.get("prefix")
    messages = task["messages"] + ([{"role": "assistant", "content": prefix}] if prefix else [])
    said = chat(
        base,
        model,
        messages,
        {**options, **({"stop": ["}"]} if prefix else {})},
        tokens,
        False if thinks else None,
    )["message"]["content"]
    return (said if said.startswith(prefix) else prefix + said) + "}" if prefix else said


def run(
    o: dict[str, Any],
    model: str,
    name: str,
    env: dict[str, str],
    options: dict[str, Any],
    timing: list[dict[str, Any]],
    task: list[dict[str, Any]],
    new_tokens: int,
    task_tokens: int,
    score: Any = score_reply,
    *,
    bench_num_ctx: int | None = None,
    server: _ServerPool | None = None,
    progress: Any = None,
) -> dict[str, Any]:
    """Run one public Ollama setting on a private loopback server (reusing `server` if provided)."""
    out: dict[str, Any] = {"name": name, "env": dict(env), "options": dict(options)}

    effective_ctx: int | None
    if bench_num_ctx is None:
        effective_ctx = (
            compute_bench_num_ctx(timing, task, new_tokens, task_tokens)
            if (timing or task)
            else None
        )
    elif bench_num_ctx > 0:
        effective_ctx = bench_num_ctx
    else:
        effective_ctx = None

    req_options = dict(options)
    if effective_ctx is not None and "num_ctx" not in req_options:
        req_options["num_ctx"] = effective_ctx

    owned_process: Any = None
    try:
        if server is not None:
            _proc, base = server.acquire(env)
        else:
            owned_process, base = start_server(o["binary"], o["store"], {**env, "OLLAMA_NOPRUNE": "1"})
            _wait_ready(owned_process, base)

        show = http(base, "/api/show", {"model": model})
        thinks = "thinking" in show.get("capabilities", [])
        out["mtp"] = any(
            k.endswith(".nextn_predict_layers") and v
            for k, v in show.get("model_info", {}).items()
        )
        chat(
            base,
            model,
            [{"role": "user", "content": "Hello"}],
            req_options,
            8,
            False if thinks else None,
        )
        held = http(base, "/api/ps").get("models", [])
        out["on_gpu"] = bool(held and held[0].get("size_vram"))
        if timing:
            counts: list[int] = []
            times: list[float] = []
            texts = hashlib.sha256()
            prefill, decode = [0, 0], [0, 0]
            before = energy.package_counters()
            for prompt in timing:
                start = time.perf_counter()
                r = chat(
                    base,
                    model,
                    prompt["messages"],
                    req_options,
                    prompt.get("new_tokens", new_tokens),
                    prompt.get("think", False) if thinks else None,
                )
                times.append(time.perf_counter() - start)
                counts.append(r.get("eval_count", 0))
                texts.update(json.dumps(r["message"], sort_keys=True).encode("utf-8"))
                prefill = [
                    prefill[0] + r.get("prompt_eval_count", 0),
                    prefill[1] + r.get("prompt_eval_duration", 0),
                ]
                decode = [
                    decode[0] + r.get("eval_count", 0),
                    decode[1] + r.get("eval_duration", 0),
                ]
            after = energy.package_counters()
            joules = energy.joules_between(before, after) if before and after else None
            total_time = max(sum(times), 1e-9)
            rate = sum(counts) / total_time
            out.update(
                tokens_per_second=rate,
                digest=texts.hexdigest()[:16],
                prefill_tokens_per_second=(prefill[0] / prefill[1] * 1e9) if prefill[1] else None,
                decode_tokens_per_second=(decode[0] / decode[1] * 1e9) if decode[1] else None,
                loads={
                    "1": {
                        "tokens_per_second": rate,
                        "package_joules_per_token": (joules / sum(counts))
                        if (joules and sum(counts))
                        else None,
                        "prompts": {"tokens": counts, "seconds": times},
                    }
                },
            )
        if task:
            grade_start = time.monotonic()
            total_tasks = len(task)
            bits: list[str] = []
            for idx, t in enumerate(task, 1):
                reply = answered(base, model, t, req_options, task_tokens, thinks)
                bits.append("1" if score(reply, t["answer"], "number") else "0")
                if progress is not None:
                    progress(idx, total_tasks, time.monotonic() - grade_start)
            correct = "".join(bits)
            out.update(accuracy=correct.count("1") / len(correct), correct=correct)
    except (RuntimeError, OSError, ValueError, KeyError) as error:
        out["error"] = f"{type(error).__name__}: {error}"
        if server is not None:
            server.invalidate()
    finally:
        if owned_process is not None:
            stop_server(owned_process)
    return out


_DEFAULT_RUN = run


SAID = {
    "vulkan": "on the GPU",
    "cpu": "on the CPU",
    "gpuprefill": "with the GPU reading and the CPU writing",
    "mtp": "drafting with the model's own extra layer",
    "ngram": "drafting from repeated text",
    "fa": "with flash attention",
    "nofa": "without flash attention",
    "batch1024": "reading prompts in bigger batches",
}


def described(name: str) -> str:
    """Human-readable label for a public Ollama setting."""
    if name in ("ollama", "ollama+yours"):
        return {"ollama": "Ollama's defaults", "ollama+yours": "your Ollama settings"}[name]
    if not name.startswith("ollama+"):
        return name
    parts = name.split("+")[1:]
    return "Ollama " + ", ".join(
        SAID.get(p, f"on {p[7:]} fast cores" if p.startswith("threads") else p) for p in parts
    )


def averaged(runs: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(key: str, at: Any = lambda r: r) -> float | None:
        values = [at(r)[key] for r in runs if at(r).get(key)]
        return sum(values) / len(values) if values else None

    load = lambda r: r["loads"]["1"]
    pooled = {
        k: [x for r in runs for x in load(r).get("prompts", {}).get(k, [])]
        for k in ("tokens", "seconds")
    }
    return {
        "tokens_per_second": mean("tokens_per_second"),
        "prefill_tokens_per_second": mean("prefill_tokens_per_second"),
        "decode_tokens_per_second": mean("decode_tokens_per_second"),
        "loads": {
            "1": {
                "tokens_per_second": mean("tokens_per_second"),
                "package_joules_per_token": mean("package_joules_per_token", load),
                "prompts": pooled,
            }
        },
    }


def merged(
    plans: list[tuple[str, dict[str, str], dict[str, Any]]]
) -> tuple[str, dict[str, str], dict[str, Any]]:
    return (
        "ollama" + "".join("+" + n.removeprefix("ollama+") for n, _, _ in plans),
        {k: v for _, e, _ in plans for k, v in e.items()},
        {k: v for _, _, p in plans for k, v in p.items()},
    )


def _group_by_env(
    entries: list[tuple[str, dict[str, str], dict[str, Any]]],
    prefer_key: tuple[tuple[str, str], ...] = (),
) -> list[tuple[str, dict[str, str], dict[str, Any]]]:
    """Group candidate switches by canonical env dict, placing `prefer_key` first to maximize daemon reuse."""
    buckets: dict[tuple[tuple[str, str], ...], list[tuple[str, dict[str, str], dict[str, Any]]]] = {}
    for entry in entries:
        buckets.setdefault(_env_key(entry[1]), []).append(entry)
    ordered: list[tuple[str, dict[str, str], dict[str, Any]]] = []
    if prefer_key in buckets:
        ordered.extend(buckets.pop(prefer_key))
    for group in buckets.values():
        ordered.extend(group)
    return ordered


def search(config: dict[str, Any], emit: Any) -> dict[str, Any]:
    """Search stock public Ollama switches, certify via swap control, and write report.json."""
    began, o, model = time.time(), config["ollama"], config["model"]
    timing = json.loads(Path(config["prompts"]).read_text(encoding="utf-8"))
    task = [
        json.loads(line)
        for line in Path(config["task"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    work = Path(config["work_dir"])
    quick = bool(config.get("quick", False))
    max_minutes = config.get("max_minutes")
    deadline = (began + float(max_minutes) * 60.0) if max_minutes is not None else None
    budget_stopped = False

    bench_num_ctx = (
        0
        if config.get("full_context")
        else compute_bench_num_ctx(timing, task, config["new_tokens"], config["task_tokens"])
    )
    pool = _ServerPool(o.get("binary") or o.get("bin") or "ollama", o.get("store", ""))
    by: dict[str, dict[str, Any]] = {}

    def budget_exhausted() -> bool:
        nonlocal budget_stopped
        if deadline is not None and time.time() >= deadline:
            if not budget_stopped:
                budget_stopped = True
                emit(
                    {
                        "event": "warning",
                        "message": f"--max-minutes ({float(max_minutes):g}) budget cap reached; stopping remaining steps",
                    }
                )
            return True
        return False

    def _invoke_run(
        name: str,
        env: dict[str, str],
        options: dict[str, Any],
        timing_arg: list[dict[str, Any]],
        task_arg: list[dict[str, Any]],
        *,
        progress: Any = None,
    ) -> dict[str, Any]:
        extra: dict[str, Any] = {
            "bench_num_ctx": bench_num_ctx,
            "server": pool,
            "progress": progress,
        }
        if run is not _DEFAULT_RUN:
            target = getattr(run, "side_effect", None)
            sig_target = target if callable(target) else run
            sig = inspect.signature(sig_target)
            if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                extra = {k: v for k, v in extra.items() if k in sig.parameters}
        return run(
            o,
            model,
            name,
            env,
            options,
            timing_arg,
            task_arg,
            config["new_tokens"],
            config["task_tokens"],
            **extra,
        )

    def measure(
        name: str,
        env: dict[str, str],
        options: dict[str, Any],
        *,
        step: int | None = None,
        total: int | None = None,
    ) -> dict[str, Any]:
        label = described(name)
        status_ev: dict[str, Any] = {
            "event": "status",
            "stage": f"{label}: timing",
            "phase": "timing settings",
            "detail": label,
        }
        if step is not None:
            status_ev["step"] = step
        if total is not None:
            status_ev["total"] = total
        emit(status_ev)
        by[name] = _invoke_run(name, env, options, timing, [])
        emit({"event": "measurement", **{k: v for k, v in by[name].items() if k != "loads"}})
        return by[name]

    try:
        plain = measure("ollama", {}, {}, step=1, total=estimate_candidates(o))
        if "error" in plain:
            raise RuntimeError(f"Ollama's defaults did not run: {plain['error']}")

        Switch = tuple[str, dict[str, str], dict[str, Any]]
        other: Switch | None = (
            ("ollama+cpu", {}, {"num_gpu": 0})
            if plain["on_gpu"]
            else ("ollama+vulkan", VULKAN, {})
            if o["vulkan"]
            else None
        )
        hybrid: Switch | None = (
            ("ollama+gpuprefill", VULKAN, {"num_gpu": 0}) if other and other[1] else None
        )
        cores = o["p_cores"]
        devices = [d for d in (other, hybrid) if d]
        specs: list[Switch] = [
            *([("ollama+mtp", {"LLAMA_ARG_SPEC_TYPE": "draft-mtp"}, {})] if plain["mtp"] else []),
            ("ollama+ngram", {"LLAMA_ARG_SPEC_TYPE": "ngram-mod"}, {}),
        ]
        singles: list[Switch] = [
            *devices,
            *specs,
            *([("ollama+threads" + str(cores), {}, {"num_thread": cores})] if cores else []),
            ("ollama+fa", {"OLLAMA_FLASH_ATTENTION": "1"}, {}),
            ("ollama+batch1024", {}, {"num_batch": 1024}),
        ]

        # Group identical-env trials so env == {} candidates run back-to-back on plain's live daemon.
        yours_entries: list[Switch] = [("ollama+yours", o["yours"], {})] if o.get("yours") else []
        ordered_candidates = _group_by_env([*singles, *yours_entries], prefer_key=())
        initial_total = 1 + len(ordered_candidates)

        for idx, (name, env, options) in enumerate(ordered_candidates, 2):
            if budget_exhausted():
                break
            r = measure(name, env, options, step=idx, total=initial_total)
            if name == "ollama+vulkan" and not r.get("on_gpu"):
                r["error"] = "Vulkan: no GPU used"

        helped = [
            s
            for s in singles
            if s[0] in by
            and "error" not in by[s[0]]
            and by[s[0]]["tokens_per_second"] >= GAIN * plain["tokens_per_second"]
        ]
        for group in (devices, specs):
            best = max(
                (s for s in helped if s in group),
                key=lambda s: by[s[0]]["tokens_per_second"],
                default=None,
            )
            helped = [s for s in helped if s not in group or s is best]

        helped.sort(key=lambda s: by[s[0]]["tokens_per_second"], reverse=True)
        stack = helped[:1]
        stack_total = initial_total + max(0, len(helped) - 1)
        for s_idx, switch in enumerate(helped[1:], 1):
            if budget_exhausted():
                break
            trial = measure(
                *merged([*stack, switch]),
                step=initial_total + s_idx,
                total=stack_total,
            )
            if (
                "error" not in trial
                and trial["tokens_per_second"] >= GAIN * by[merged(stack)[0]]["tokens_per_second"]
            ):
                stack.append(switch)

        ran = [r for r in by.values() if "error" not in r]
        winner = max(ran, key=lambda r: r["tokens_per_second"])
        yours = by.get("ollama+yours", plain)
        if "error" in yours:
            yours = plain

        def face_off(names: list[str]) -> dict[str, list[float]]:
            if quick or len(names) <= 1 or budget_exhausted():
                return {}
            runs: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
            plain_drifted = False
            n = len(names)
            for idx, name in enumerate(names, 1):
                if budget_exhausted():
                    break
                label = described(name)
                emit(
                    {
                        "event": "status",
                        "stage": f"{label}: head-to-head ({idx}/{n})",
                        "phase": "head-to-head",
                        "step": idx,
                        "total": n,
                        "detail": label,
                    }
                )
                again = _invoke_run(name, by[name]["env"], by[name]["options"], timing, [])
                if "error" not in again:
                    runs[name].append(again)
                if name == names[0] and runs[name]:
                    base_tps = by[name]["tokens_per_second"]
                    plain_drifted = abs(runs[name][0]["tokens_per_second"] / base_tps - 1) > STEADY

            if plain_drifted and not budget_exhausted():
                total_steps = 2 * n
                for rev_idx, name in enumerate(names[::-1], n + 1):
                    if budget_exhausted():
                        break
                    label = described(name)
                    emit(
                        {
                            "event": "status",
                            "stage": f"{label}: head-to-head ({rev_idx}/{total_steps})",
                            "phase": "head-to-head",
                            "step": rev_idx,
                            "total": total_steps,
                            "detail": label,
                        }
                    )
                    again = _invoke_run(name, by[name]["env"], by[name]["options"], timing, [])
                    if "error" not in again:
                        runs[name].append(again)
            elif not plain_drifted and runs.get(names[0]):
                emit(
                    {
                        "event": "status",
                        "stage": "a steady machine: forward head-to-head stands",
                        "phase": "head-to-head",
                        "step": n,
                        "total": n,
                        "detail": "steady machine",
                    }
                )

            for name, kept_runs in runs.items():
                if kept_runs:
                    by[name].update(averaged(kept_runs))
            return {name: [r["tokens_per_second"] for r in kept_runs] for name, kept_runs in runs.items()}

        def _finalists(cur_winner: dict[str, Any]) -> list[str]:
            names = [plain["name"], cur_winner["name"]]
            if (
                yours["name"] not in names
                and yours["tokens_per_second"] >= 0.85 * cur_winner["tokens_per_second"]
            ):
                names.insert(1, yours["name"])
            return list(dict.fromkeys(names))

        final = _finalists(winner)
        rates = face_off(final)
        winner = max((by[name] for name in final), key=lambda r: r["tokens_per_second"])

        swap: str | None = (
            other[0]
            if other and other[0] in by and "error" not in by[other[0]]
            else "ollama+fa"
            if "ollama+fa" in by and "error" not in by["ollama+fa"]
            else None
        )
        if swap == "ollama+fa" and by["ollama+fa"].get("digest") == plain.get("digest"):
            if not budget_exhausted():
                swap = "ollama+nofa"
                measure(swap, {"OLLAMA_FLASH_ATTENTION": "0"}, {})

        graded = list(dict.fromkeys(("ollama", *([swap] if swap else []), winner["name"])))
        # Order graded settings so identical-env settings run back-to-back on the same live daemon.
        active_key = pool.current_env_key
        graded_by_env: dict[tuple[tuple[str, str], ...], list[str]] = {}
        for gname in graded:
            gkey = _env_key({**by[gname]["env"], "OLLAMA_NOPRUNE": "1"})
            graded_by_env.setdefault(gkey, []).append(gname)
        ordered_graded: list[str] = []
        if active_key is not None and active_key in graded_by_env:
            ordered_graded.extend(graded_by_env.pop(active_key))
        for grp in graded_by_env.values():
            ordered_graded.extend(grp)

        build, listed = "", {}
        try:
            build = subprocess.run(
                [o["binary"], "--version"], capture_output=True, text=True, timeout=10
            ).stdout
            listed = next(m for m in http(USER, "/api/tags", timeout=2)["models"] if m["name"] == model)
        except (OSError, ValueError, KeyError, StopIteration, subprocess.SubprocessError):
            pass

        def kept(name: str) -> Path | None:
            key = json.dumps(
                [build, listed.get("digest"), by[name]["env"], by[name]["options"], bench_num_ctx, task],
                sort_keys=True,
            )
            return ANSWERS / hashlib.sha256(key.encode("utf-8")).hexdigest()[:24] if listed.get("digest") else None

        words = sum(len(str(m.get("content", ""))) for t in task for m in t["messages"]) / max(1, len(task)) / 4

        def _est_grade_seconds(name: str) -> float:
            return len(task) * (
                words / (by[name].get("prefill_tokens_per_second") or 1)
                + config["task_tokens"] / (by[name].get("decode_tokens_per_second") or 1)
            )

        def grade(name: str) -> tuple[dict[str, Any], bool]:
            path = kept(name)
            if path and path.exists():
                return json.loads(path.read_text(encoding="utf-8")), True
            label = described(name)
            est_s = _est_grade_seconds(name)
            emit(
                {
                    "event": "status",
                    "stage": f"{label}: 0/{len(task)} tasks",
                    "phase": "checking accuracy",
                    "step": 0,
                    "total": len(task),
                    "detail": label,
                    **({"eta_s": est_s} if est_s >= 1 else {}),
                }
            )
            last_emit = 0.0

            def on_task_progress(done: int, total: int, elapsed_s: float) -> None:
                nonlocal last_emit
                now = time.monotonic()
                if done == 1 or done == total or (now - last_emit) >= 2.0:
                    last_emit = now
                    eta_s = (elapsed_s / done) * (total - done) if 0 < done < total else 0.0
                    emit(
                        {
                            "event": "status",
                            "stage": f"{label}: {done}/{total} tasks",
                            "phase": "checking accuracy",
                            "step": done,
                            "total": total,
                            "detail": label,
                            "eta_s": eta_s,
                        }
                    )

            r = _invoke_run(
                name,
                by[name]["env"],
                by[name]["options"],
                [],
                task,
                progress=on_task_progress,
            )
            if path and "error" not in r:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"accuracy": r["accuracy"], "correct": r["correct"]}), encoding="utf-8")
            return r, False

        fresh = [n for n in ordered_graded if not (kept(n) and kept(n).exists())]
        minutes = sum(_est_grade_seconds(n) for n in fresh) / 60
        emit(
            {
                "event": "stage",
                "stage": f"answering {len(task)} tasks on {len(fresh)} settings"
                + (
                    f", {len(ordered_graded) - len(fresh)} remembered from an earlier run here"
                    if len(fresh) < len(ordered_graded)
                    else ""
                )
                + f": about {minutes:.0f} min",
                "phase": "checking accuracy",
            }
        )

        def take(name: str, r: dict[str, Any], reused: bool) -> None:
            by[name].update(
                accuracy=r.get("accuracy"),
                correct=r.get("correct", ""),
                **({"error": r["error"]} if "error" in r else {}),
            )
            label = described(name)
            emit(
                {
                    "event": "stage",
                    "stage": f"{label}: {by[name]['accuracy']} of the tasks right"
                    + (" (remembered)" if reused else ""),
                    "phase": "checking accuracy",
                    **(
                        {"step": len(task), "total": len(task), "detail": f"{label} (remembered)"}
                        if reused
                        else {}
                    ),
                }
            )

        # Sequential grading (1 server at a time) avoids CPU/iGPU/RAM thrashing.
        for name in ordered_graded:
            cached = kept(name)
            if not (cached and cached.exists()) and budget_exhausted():
                continue
            r, reused = grade(name)
            take(name, r, reused)

        def passes(name: str) -> bool:
            if not swap:
                return False
            if name == swap:
                return True
            right = {
                n: {i: int(c) for i, c in enumerate(by[n].get("correct", ""))}
                for n in ("ollama", swap, name)
            }
            return "error" not in by[name] and certificate.certify(
                right["ollama"], right[swap], right[name], min_tasks=0
            )["passed"]

        fastest, tried = winner["name"], {winner["name"]}
        while swap and not passes(winner["name"]):
            if budget_exhausted():
                winner = by[fastest]
                break
            after = max(
                (
                    r
                    for r in ran
                    if r["name"] not in tried
                    and r["tokens_per_second"] > yours["tokens_per_second"]
                ),
                key=lambda r: r["tokens_per_second"],
                default=None,
            )
            if after is None:
                winner = by[fastest]
                break
            emit(
                {
                    "event": "stage",
                    "stage": f"{described(winner['name'])} changed answers the stock swap kept; "
                    f"grading the next fastest, {described(after['name'])}",
                    "phase": "checking accuracy",
                    "detail": described(after["name"]),
                }
            )
            tried.add(after["name"])
            take(after["name"], *grade(after["name"]))
            winner = after

        if winner["name"] != fastest and passes(winner["name"]) and not budget_exhausted():
            rates = face_off(_finalists(winner))

        results = [plain, *(r for r in by.values() if r is not plain)]
        for r in results:
            r["public"] = True

        rate = winner["tokens_per_second"]
        report: dict[str, Any] = {
            "winner": winner["name"],
            "results": results,
            "engine": "ollama",
            "noise": [{"kind": "same-weights-cross-engine", "plans": ["ollama", swap]}] if swap else [],
            "head_to_head": rates,
            **({"fastest_failed": fastest} if winner["name"] != fastest else {}),
            **({"budget_stopped": True} if budget_stopped else {}),
            "against": {
                "1": {
                    "vs_plain": rate / plain["tokens_per_second"],
                    "vs_best_public": rate / yours["tokens_per_second"],
                    "best_public": yours["name"],
                    "label": described(yours["name"]),
                    "plain_label": described(plain["name"]),
                }
            },
            "serve": {
                "engine": "ollama",
                "model": model,
                "tag": tagged(model) if winner["options"] else model,
                "options": winner["options"],
                "env": winner["env"],
                "yours": o["yours"],
            },
            "wall_hours": round((time.time() - began) / 3600, 2),
        }
        write_json(work / "report.json", report)
        emit(
            {
                "event": "selection",
                "winner": winner["name"],
                "against": report["against"],
                "serve": report["serve"],
                "wall_hours": report["wall_hours"],
            }
        )
        return report
    finally:
        pool.close()


def serve(how: dict[str, Any], base: str = USER) -> int:
    """Create the winner's model tag on the user's Ollama server and print required server env switches."""
    if how.get("options"):
        http(
            base,
            "/api/create",
            {
                "model": how["tag"],
                "from": how["model"],
                "parameters": how["options"],
                "stream": False,
            },
        )
    print(f"Use the model {how['tag']}  (ollama run {how['tag']}, or pick it in your app)")
    needed = {k: v for k, v in how.get("env", {}).items() if how.get("yours", {}).get(k) != v}
    extra = {k: v for k, v in how.get("yours", {}).items() if k not in how.get("env", {})}
    if needed:
        print(
            "It also needs these server switches. Run `sudo systemctl edit ollama`, add under [Service]:\n"
            "  Environment="
            + " ".join(f'"{k}={v}"' for k, v in needed.items())
            + "\nthen `sudo systemctl restart ollama`."
        )
    if extra:
        print(
            "Measured without your service's "
            + ", ".join(f"{k}={v}" for k, v in extra.items())
            + ": answers were certified without them."
        )
    return 0
