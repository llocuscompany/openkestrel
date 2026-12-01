"""`kestrel asap` local Ollama optimizer: searches stock Ollama public switches only.

Every candidate runs on a private loopback Ollama server over the user's existing model store
so the user's own Ollama service is never touched or restarted. Candidates are strictly stock
Ollama / llama.cpp switches: defaults, the user's own service env, device/Vulkan/GPU-prefill
hybrid, P-cores, flash attention, larger prompt batch, and stock llama.cpp speculative decoding
(`ngram-mod`, `draft-mtp`). Certified pair-by-pair against a stock swap control.
"""
from __future__ import annotations

import concurrent.futures as cf
import glob
import hashlib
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
STEADY = 0.03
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
) -> dict[str, Any]:
    """Run one public Ollama setting on its own private loopback server."""
    from urllib.error import URLError

    out: dict[str, Any] = {"name": name, "env": env, "options": options}
    process, base = start_server(o["binary"], o["store"], {**env, "OLLAMA_NOPRUNE": "1"})
    try:
        deadline = time.monotonic() + 120
        while True:
            if process.poll() is not None:
                raise RuntimeError("Ollama server exited")
            try:
                http(base, "/api/tags", timeout=1)
                break
            except (URLError, OSError):
                if time.monotonic() > deadline:
                    raise TimeoutError("Ollama startup timed out") from None
                time.sleep(0.2)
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
            options,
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
                    options,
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
            correct = "".join(
                "1"
                if score(answered(base, model, t, options, task_tokens, thinks), t["answer"], "number")
                else "0"
                for t in task
            )
            out.update(accuracy=correct.count("1") / len(correct), correct=correct)
    except (RuntimeError, OSError, ValueError, KeyError) as error:
        out["error"] = f"{type(error).__name__}: {error}"
    finally:
        stop_server(process)
    return out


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
    by: dict[str, dict[str, Any]] = {}

    def measure(name: str, env: dict[str, str], options: dict[str, Any]) -> dict[str, Any]:
        emit({"event": "status", "stage": f"{described(name)}: timing", "phase": "timing settings"})
        by[name] = run(
            o, model, name, env, options, timing, [], config["new_tokens"], config["task_tokens"]
        )
        emit({"event": "measurement", **{k: v for k, v in by[name].items() if k != "loads"}})
        return by[name]

    plain = measure("ollama", {}, {})
    if "error" in plain:
        raise RuntimeError(f"Ollama's defaults did not run: {plain['error']}")
    if o["yours"]:
        measure("ollama+yours", o["yours"], {})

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
    for name, env, options in singles:
        r = measure(name, env, options)
        if name == "ollama+vulkan" and not r.get("on_gpu"):
            r["error"] = "Vulkan: no GPU used"

    helped = [
        s
        for s in singles
        if "error" not in by[s[0]]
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
    for switch in helped[1:]:
        trial = measure(*merged([*stack, switch]))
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
        runs: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
        for name in names + names[::-1] if len(names) > 1 else []:
            emit(
                {
                    "event": "status",
                    "stage": f"{described(name)}: head-to-head",
                    "phase": "head-to-head, forward then back",
                }
            )
            again = run(
                o,
                model,
                name,
                by[name]["env"],
                by[name]["options"],
                timing,
                [],
                config["new_tokens"],
                config["task_tokens"],
            )
            if "error" not in again:
                runs[name].append(again)
            if (
                name == names[0]
                and runs[name] == [again]
                and abs(again["tokens_per_second"] / by[name]["tokens_per_second"] - 1) <= STEADY
            ):
                runs[name].insert(0, dict(by[name]))
                emit(
                    {
                        "event": "status",
                        "stage": "a steady machine: the first timings stand",
                        "phase": "a steady machine: the first timings stand",
                    }
                )
                break
        for name, kept in runs.items():
            if kept:
                by[name].update(averaged(kept))
        return {name: [r["tokens_per_second"] for r in kept] for name, kept in runs.items()}

    final = list(dict.fromkeys((plain["name"], yours["name"], winner["name"])))
    rates = face_off(final)
    winner = max((by[name] for name in final), key=lambda r: r["tokens_per_second"])

    swap = other[0] if other and "error" not in by[other[0]] else "ollama+fa"
    if swap == "ollama+fa" and by["ollama+fa"].get("digest") == plain["digest"]:
        swap = "ollama+nofa"
        measure(swap, {"OLLAMA_FLASH_ATTENTION": "0"}, {})

    graded = list(dict.fromkeys(("ollama", swap, winner["name"])))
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
            [build, listed.get("digest"), by[name]["env"], by[name]["options"], task],
            sort_keys=True,
        )
        return ANSWERS / hashlib.sha256(key.encode("utf-8")).hexdigest()[:24] if listed.get("digest") else None

    def grade(name: str) -> tuple[dict[str, Any], bool]:
        path = kept(name)
        if path and path.exists():
            return json.loads(path.read_text(encoding="utf-8")), True
        r = run(
            o,
            model,
            name,
            by[name]["env"],
            by[name]["options"],
            [],
            task,
            config["new_tokens"],
            config["task_tokens"],
        )
        if path and "error" not in r:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"accuracy": r["accuracy"], "correct": r["correct"]}), encoding="utf-8")
        return r, False

    fresh = [n for n in graded if not (kept(n) and kept(n).exists())]
    words = sum(len(str(m.get("content", ""))) for t in task for m in t["messages"]) / max(1, len(task)) / 4
    minutes = (
        sum(
            len(task)
            * (
                words / (by[n].get("prefill_tokens_per_second") or 1)
                + config["task_tokens"] / (by[n].get("decode_tokens_per_second") or 1)
            )
            for n in fresh
        )
        / 60
    )
    emit(
        {
            "event": "stage",
            "stage": f"answering {len(task)} tasks on {len(fresh)} settings"
            + (
                f", {len(graded) - len(fresh)} remembered from an earlier run here"
                if len(fresh) < len(graded)
                else ""
            )
            + f": about {minutes:.0f} min",
            "phase": f"checking accuracy, about {minutes:.0f} min",
        }
    )

    def take(name: str, r: dict[str, Any], reused: bool) -> None:
        by[name].update(
            accuracy=r.get("accuracy"),
            correct=r.get("correct", ""),
            **({"error": r["error"]} if "error" in r else {}),
        )
        emit(
            {
                "event": "stage",
                "stage": f"{described(name)}: {by[name]['accuracy']} of the tasks right"
                + (" (remembered)" if reused else ""),
                "phase": "checking accuracy",
            }
        )

    with cf.ThreadPoolExecutor(2 if listed.get("size", 8e9) < 8e9 else 1) as pool:
        for name, (r, reused) in zip(graded, pool.map(grade, graded)):
            take(name, r, reused)

    def passes(name: str) -> bool:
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
    while not passes(winner["name"]):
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
                "phase": "the fastest changed answers: checking the next fastest",
            }
        )
        tried.add(after["name"])
        take(after["name"], *grade(after["name"]))
        winner = after

    if winner["name"] != fastest and passes(winner["name"]):
        rates = face_off(list(dict.fromkeys((plain["name"], yours["name"], winner["name"]))))

    results = [plain, *(r for r in by.values() if r is not plain)]
    for r in results:
        r["public"] = True

    rate = winner["tokens_per_second"]
    report: dict[str, Any] = {
        "winner": winner["name"],
        "results": results,
        "engine": "ollama",
        "noise": [{"kind": "same-weights-cross-engine", "plans": ["ollama", swap]}],
        "head_to_head": rates,
        **({"fastest_failed": fastest} if winner["name"] != fastest else {}),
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
