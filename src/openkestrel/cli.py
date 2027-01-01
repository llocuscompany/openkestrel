"""Command-line interface for OpenKestrel (`kestrel` / `openkestrel`)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from openkestrel import __version__
from openkestrel.cli_appliance import register_appliance_subcommands
from openkestrel.licensing import (
    inspect_token_unverified,
    license_path,
    machine_id,
    read_stored_token,
    remove_token,
    save_token,
    validate_token_syntax,
)
from openkestrel.llm import asap as llm_asap
from openkestrel.llm import certificate as llm_certificate
from openkestrel.llm import diagnose as llm_diagnose
from openkestrel.llm.adapters import SUPPORTED_ENGINES
from openkestrel.llm.core import Plan, digest_json
from openkestrel.llm.harm_test import (
    DEFAULT_MIN_BASELINE_RATE,
    PUBLIC_CERT_FAMILIES,
    certify_swap_control,
    thresholds,
)
from openkestrel.llm.optimize import build_optimization_plan, export_serving_recipe
from openkestrel.plugins import (
    LicenseRequiredError,
    discover_plugins,
    get_frontier_plugin,
)


def _emit(payload: dict[str, Any], as_json: bool, lines: Sequence[str] = ()) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for line in lines:
            print(line)


def _cmd_status(args: argparse.Namespace) -> int:
    mid = machine_id()
    plugins = discover_plugins()
    plugin_dicts = [p.status().to_dict() for p in plugins]
    tok, src = read_stored_token()
    payload = {
        "openkestrel_version": __version__,
        "machine_id": mid,
        "supported_engines": list(SUPPORTED_ENGINES),
        "license_source": src,
        "token_present": tok is not None,
        "plugins": plugin_dicts,
    }
    lines = [
        f"Kestrel v{__version__} (openkestrel)",
        f"Machine ID: {mid}",
        f"Engines:    {', '.join(SUPPORTED_ENGINES)}",
        f"License:    {'present (' + src + ')' if tok else 'none'}",
        f"Plugins:    {len(plugin_dicts)} installed",
    ]
    for pd in plugin_dicts:
        state = f"licensed ({pd['tier']}, features={','.join(pd['features'])})" if pd["licensed"] else f"unlicensed ({pd['error']})"
        lines.append(f"  - {pd['name']} v{pd['version']}: {state}")
    _emit(payload, args.json, lines)
    return 0


def _cmd_plugins(args: argparse.Namespace) -> int:
    plugins = discover_plugins()
    items = [p.status().to_dict() for p in plugins]
    payload = {"plugins": items}
    if not items:
        lines = ["No OpenKestrel plugins installed."]
    else:
        lines = []
        for pd in items:
            state = f"licensed ({pd['tier']})" if pd["licensed"] else f"unlicensed: {pd['error']}"
            lines.append(f"{pd['name']} v{pd['version']} — {state}")
    _emit(payload, args.json, lines)
    return 0


def _cmd_login(args: argparse.Namespace) -> int:
    token = args.token
    if args.stdin:
        token = sys.stdin.read().strip()
    if not token:
        print("Error: provide a license token argument or --stdin.", file=sys.stderr)
        return 2
    try:
        tok = validate_token_syntax(token)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    plugin = get_frontier_plugin()
    verified_status: dict[str, Any] | None = None
    if plugin is not None:
        st = plugin.verify_token(tok)
        verified_status = st.to_dict()
        if not st.licensed:
            print(f"Error: license verification failed: {st.error}", file=sys.stderr)
            return 1

    try:
        dest = save_token(tok)
    except (OSError, PermissionError, ValueError) as exc:
        print(f"Error: failed to save license: {exc}", file=sys.stderr)
        return 1

    payload = {
        "saved": True,
        "path": str(dest),
        "verified": verified_status is not None and bool(verified_status.get("licensed")),
        "plugin_status": verified_status,
    }
    if verified_status is not None:
        lines = [
            f"License verified and saved to {dest} (mode 0600).",
            f"  Plugin:   {verified_status['name']} v{verified_status['version']}",
            f"  Subject:  {verified_status['sub']}",
            f"  Tier:     {verified_status['tier']}",
            f"  Features: {', '.join(verified_status['features'])}",
        ]
    else:
        lines = [
            f"License token saved to {dest} (mode 0600).",
            "Note: no frontier plugin is installed yet; token will be verified by the plugin when installed.",
        ]
    _emit(payload, args.json, lines)
    return 0


def _cmd_logout(args: argparse.Namespace) -> int:
    try:
        removed = remove_token()
    except PermissionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    payload = {"removed": removed, "path": str(license_path())}
    lines = [f"Removed license file {license_path()}." if removed else "No stored license file to remove."]
    _emit(payload, args.json, lines)
    return 0


def _cmd_license(args: argparse.Namespace) -> int:
    mid = machine_id()
    tok, src = read_stored_token()
    unverified: dict[str, Any] | None = None
    if tok:
        try:
            unverified = inspect_token_unverified(tok)
        except Exception:
            unverified = {"error": "malformed token"}

    plugin = get_frontier_plugin()
    plugin_st = plugin.status().to_dict() if plugin is not None else None

    payload = {
        "machine_id": mid,
        "source": src,
        "token_present": tok is not None,
        "unverified_claims": unverified,
        "plugin_verified": plugin_st,
    }
    lines = [
        f"Machine ID: {mid}",
        f"Source:     {src}",
    ]
    if plugin_st is not None:
        if plugin_st["licensed"]:
            lines.append(
                f"Verified:   YES ({plugin_st['name']} — tier={plugin_st['tier']}, "
                f"sub={plugin_st['sub']}, features={','.join(plugin_st['features'])})"
            )
        else:
            lines.append(f"Verified:   NO ({plugin_st['error']})")
    else:
        lines.append("Verified:   n/a (no frontier plugin installed)")
    _emit(payload, args.json, lines)
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    plugin = None if args.no_frontier else get_frontier_plugin()

    if args.plan_json:
        try:
            raw = json.loads(Path(args.plan_json).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Error reading --plan-json: {exc}", file=sys.stderr)
            return 2
        if not isinstance(raw, dict):
            print("Error: --plan-json must contain a JSON object.", file=sys.stderr)
            return 2
        engine = str(raw.get("engine", args.engine))
        artifact = str(raw.get("artifact", args.model))
        settings = raw.get("settings", {})
        if not isinstance(settings, dict):
            print("Error: plan.settings must be a JSON object.", file=sys.stderr)
            return 2
        plan = Plan(
            engine=engine,
            artifact=artifact,
            artifact_id=str(raw.get("artifact_id") or digest_json({"model": artifact})[:16]),
            settings=settings,
            baseline=bool(raw.get("baseline", False)),
            label=str(raw.get("label", "custom")),
        )
        try:
            recipe = export_serving_recipe(plan, plugin=plugin)
        except (LicenseRequiredError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        _emit(recipe, args.json, [
            f"Exported serving recipe for {recipe['label']} (tier={recipe.get('tier', 'unknown')}):",
            f"  args: {' '.join(recipe.get('args', []))}",
        ])
        return 0

    try:
        result = build_optimization_plan(
            args.model,
            engine=args.engine,
            context_length=args.context,
            prompt_tokens=args.prompt_tokens,
            include_int4=args.int4,
            include_mtp=args.mtp,
            public_drafter=args.drafter,
            use_frontier=not args.no_frontier,
            lossless_only=bool(getattr(args, "lossless", False)),
            decisive_first=bool(getattr(args, "decisive_first", False)),
            disable_prefix_caching=bool(getattr(args, "no_prefix_cache", False)),
            plugin=plugin,
        )
    except (LicenseRequiredError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.export_recipe:
        match = None
        for p in result["plans"]:
            if p["label"] == args.export_recipe or p["id"] == args.export_recipe:
                match = p
                break
        if match is None:
            print(f"Error: plan {args.export_recipe!r} not found in candidate list.", file=sys.stderr)
            return 2
        plan = Plan(
            engine=match["engine"],
            artifact=args.model,
            artifact_id=digest_json({"model": args.model})[:16],
            settings=match["settings"],
            baseline=match["baseline"],
            label=match["label"],
        )
        try:
            recipe = export_serving_recipe(plan, plugin=plugin)
        except (LicenseRequiredError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        _emit(recipe, args.json, [
            f"Serving recipe for {recipe['label']} (tier={recipe.get('tier', 'unknown')}):",
            f"  args: {' '.join(recipe.get('args', []))}",
        ])
        return 0

    lines = [
        f"OpenKestrel plan for {result['model']} (engine={result['engine']}, ctx={result['context_length']}, prompt={result['prompt_tokens']}):",
    ]
    for p in result["plans"]:
        tag = "frontier" if p["frontier"] else ("baseline" if p["baseline"] else "open")
        lines.append(f"  - [{tag}] {p['label']} ({p['id']})")
    if result["frontier_hint"]:
        lines.append(f"Hint: {result['frontier_hint']['message']}")
    _emit(result, args.json, lines)
    return 0


def _cmd_certify(args: argparse.Namespace) -> int:
    if args.outcomes_json:
        try:
            data = json.loads(Path(args.outcomes_json).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Error reading --outcomes-json: {exc}", file=sys.stderr)
            return 2
        try:
            res = certify_swap_control(
                data["baseline_pass"],
                data["candidate_pass"],
                family=args.family,
                n=args.n,
                alpha=args.alpha,
                delta=args.delta,
                min_baseline_rate=args.min_baseline_rate,
            )
        except (KeyError, TypeError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        d = res.to_dict()
        verdict_str = (
            "REJECTED (BASELINE FLOOR)"
            if res.floor_warning
            else "CERTIFIED"
            if res.certified is True
            else ("REJECTED" if res.certified is False else "INCONCLUSIVE")
        )
        ci_lo, ci_hi = res.conditional_harm_95ci
        d_lo, d_hi = res.net_delta_95ci
        lines = [
            f"Swap-control certification ({res.family}): {verdict_str}",
            f"  Evaluated:  {res.n_evaluated}/{res.n_planned}, base={res.baseline_passed}/{res.n_evaluated} ({res.baseline_rate * 100:.1f}%), cand={res.candidate_passed}/{res.n_evaluated} ({res.candidate_rate * 100:.1f}%)",
            f"  Paired:     helped=+{res.helped}, harms=-{res.harms}, delta={res.net_delta * 100:+.2f}pp (95% CI [{d_lo * 100:+.2f}, {d_hi * 100:+.2f}]pp), McNemar p={res.mcnemar_p:.4f}",
            f"  Cond. harm: {res.conditional_harm_rate * 100:.2f}% (95% Wilson CI [{ci_lo * 100:.2f}%, {ci_hi * 100:.2f}%]), looks={list(res.looks)}, cuts={list(res.cuts)}",
        ]
        if res.floor_warning:
            lines.append(
                f"  Warning:    baseline pass rate ({res.baseline_rate * 100:.1f}%) is below --min-baseline-rate ({res.min_baseline_rate * 100:.1f}%); floor-effect tasks cannot certify."
            )
        _emit(d, args.json, lines)
        return 0 if res.certified is True else 1

    at = (args.n // 2, args.n) if args.n >= 2 else (args.n,)
    try:
        cuts = thresholds(at, args.n, alpha=args.alpha, delta=args.delta)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    payload = {
        "family": args.family,
        "family_info": PUBLIC_CERT_FAMILIES[args.family],
        "n": args.n,
        "alpha": args.alpha,
        "delta": args.delta,
        "looks": list(at),
        "cuts": cuts,
    }
    _emit(payload, args.json, [
        f"Sequential harm-test thresholds ({args.family}): n={args.n}, alpha={args.alpha}, delta={args.delta}",
        f"  looks={list(at)}, max_harms_cuts={cuts}",
    ])
    return 0


def _cmd_diagnose(args: argparse.Namespace) -> int:
    try:
        report = llm_diagnose.diagnose_file(
            args.capture,
            block_size=args.block_size,
            cache_tokens=args.cache_tokens,
            long_threshold=args.long_threshold,
            tokenizer_path=args.tokenizer,
        )
    except (OSError, ValueError, ImportError) as exc:
        print(f"Error diagnosing {args.capture}: {exc}", file=sys.stderr)
        return 2

    pt = report["prompt_tokens"]
    ot = report["output_tokens"]
    pc = report["prefix_cache"]
    ss = report["sessions"]
    diag = report["diagnosis"]

    out_desc = (
        f"p50={ot['p50']:.0f}, p95={ot['p95']:.0f} (n={ot['count']}, sources={ot['sources']})"
        if ot.get("count", 0) > 0
        else "not logged in capture"
    )
    lines = [
        f"Kestrel traffic diagnosis: {report['source']} ({report['requests']} requests)",
        f"  Regime:       {diag['regime']} (prompt_pruning_fit={diag['prompt_pruning_fit']})",
        f"  Prompt toks:  p50={pt['p50']:.0f}, p95={pt['p95']:.0f}, max={pt['max']:.0f} (mean={pt['mean']:.0f}, >=16k: {pt['share_ge_16k'] * 100:.1f}%)",
        f"  Output toks:  {out_desc}",
        f"  Prefix cache: hit_rate={pc['hit_rate'] * 100:.1f}% (warm={pc['warm_hit_rate'] * 100:.1f}%, >=50% cached reqs={pc['share_requests_ge_50pct_cached'] * 100:.1f}%, block={report['simulation']['block_size']}t)",
    ]
    lines.extend(_diagnose_breaker_lines(report))
    lines.extend(
        [
            f"  Sessions:     mean_user_turns={ss['mean_user_turns']:.2f}, max_chain_depth={ss['max_prefix_chain_depth']}",
            f"  Summary:      {diag['summary']}",
            "  Recommendations:",
        ]
    )
    for rec in diag["recommendations"]:
        lines.append(f"    - {rec}")
    _emit(report, args.json, lines)
    return 0


def _diagnose_breaker_lines(report: dict[str, Any]) -> list[str]:
    """Render the near-miss prefix-breaker summary for `kestrel diagnose`."""
    pb = report.get("prefix_breakers")
    if not pb:
        return []
    events = int(pb["requests_with_recoverable_breaks"])
    if not events:
        return ["  Breakers:     none (no early volatile span resets a shared prefix)"]
    ranked_segments = sorted(pb["by_segment"].items(), key=lambda item: (-item[1], item[0]))
    segment_desc = ", ".join(f"{seg} x{count}" for seg, count in ranked_segments[:3])
    lines = [
        f"  Breakers:     {events}/{report['requests']} reqs lose reuse on an early volatile span ({segment_desc}); "
        f"recoverable {pb['recoverable_tokens']:,} tok ({pb['recoverable_share_of_prompt_tokens'] * 100:.1f}%), "
        f"projected hit_rate={pb['projected_hit_rate'] * 100:.1f}%"
    ]
    for event in pb["top"][:3]:
        change = event["change"]
        lines.append(
            f"    - req {event['request_index'] + 1}, token {event['token_index']}, {event['segment']}: "
            f"\"{change['before']}\" -> \"{change['after']}\" ({event['recoverable_tokens']:,} tok, {event['kind']})"
        )
    if pb.get("top"):
        lines.append(f"    Fix: {pb['top'][0]['hint']}")
    return lines


def _cmd_asap(args: argparse.Namespace) -> int:
    return int(llm_asap.run_asap(args))


def _cmd_llm_serve(args: argparse.Namespace) -> int:
    return int(llm_asap.serve(args.work, args.port, host=args.host))


def _cmd_llm_capture(args: argparse.Namespace) -> int:
    llm_asap.capture(args.upstream, args.port, args.out, args.minutes)
    return 0


def _cmd_llm_certificate(args: argparse.Namespace) -> int:
    def _load(path: Path) -> dict[Any, Any]:
        with path.open(encoding="utf-8") as fh:
            return llm_certificate.scores(fh)

    cert = llm_certificate.certify(
        _load(args.reference),
        _load(args.swap),
        _load(args.candidate),
        min_tasks=args.min_tasks,
        min_baseline_mean=args.min_baseline_mean,
    )
    if args.out is not None:
        html_doc = llm_certificate.render(
            cert,
            setting=args.setting,
            model=args.model,
            hardware=args.hardware,
            tasks=args.tasks,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(html_doc, encoding="utf-8")
    verdict = "PASS" if cert["passed"] else "FAIL"
    c = cert["candidate"]
    c_ci = c["harm_rate_95ci"]
    lines = [
        f"Accuracy certificate ({args.setting}): {verdict}",
        f"  Paired tasks: {cert['tasks']}, reference mean={cert['reference_mean']:.3f}",
        f"  Swap noise floor: harmed={cert['swap']['harmed']}, helped={cert['swap']['helped']}, mean={cert['swap']['mean']:.3f}",
        f"  Candidate:        harmed={c['harmed']} ({c['harm_rate'] * 100:.2f}%, 95% CI [{c_ci[0] * 100:.2f}%, {c_ci[1] * 100:.2f}%]), helped={c['helped']}, McNemar p={c['mcnemar_p']:.4f}, mean={c['mean']:.3f}",
    ]
    if cert.get("floor_warning"):
        lines.append(
            f"  Floor warning:    reference mean ({cert['reference_mean']:.3f}) is below {cert['min_baseline_mean']:.2f}"
        )
    if args.out is not None:
        lines.append(f"  HTML written: {args.out}")
    _emit(cert, args.json, lines)
    return 0 if cert["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="kestrel", description="Kestrel by llocus — AI optimization lab serving tuner & accuracy certifier")
    ap.add_argument("--version", action="version", version=f"openkestrel {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p_st = sub.add_parser("status", help="Show OpenKestrel, machine ID, and plugin status")
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=_cmd_status)

    p_pl = sub.add_parser("plugins", help="List installed OpenKestrel plugins")
    p_pl.add_argument("--json", action="store_true")
    p_pl.set_defaults(func=_cmd_plugins)

    p_li = sub.add_parser("login", help="Install a Kestrel Frontier license token")
    p_li.add_argument("token", nargs="?", default="")
    p_li.add_argument("--stdin", action="store_true", help="Read token from stdin")
    p_li.add_argument("--json", action="store_true")
    p_li.set_defaults(func=_cmd_login)

    p_lo = sub.add_parser("logout", help="Remove stored license token")
    p_lo.add_argument("--json", action="store_true")
    p_lo.set_defaults(func=_cmd_logout)

    p_lic = sub.add_parser("license", help="Inspect machine ID and license status")
    p_lic.add_argument("--json", action="store_true")
    p_lic.set_defaults(func=_cmd_license)

    p_opt = sub.add_parser("optimize", help="Generate optimization plans or export serving recipes")
    p_opt.add_argument("--model", required=True, help="Model ID or local artifact path")
    p_opt.add_argument("--engine", choices=SUPPORTED_ENGINES, default="vllm")
    p_opt.add_argument("--context", type=int, default=8192)
    p_opt.add_argument("--prompt-tokens", type=int, default=2048)
    p_opt.add_argument("--int4", action="store_true")
    p_opt.add_argument("--mtp", action="store_true")
    p_opt.add_argument("--drafter", default=None)
    p_opt.add_argument("--no-frontier", action="store_true")
    p_opt.add_argument("--lossless", action="store_true", help="Restrict candidates strictly to mathematically lossless optimizations")
    p_opt.add_argument("--decisive-first", action="store_true", help="Order baseline + strongest candidate + swap-control first")
    p_opt.add_argument("--no-prefix-cache", action="store_true", help="Disable engine prefix caching for uncontaminated cold timing")
    p_opt.add_argument("--export-recipe", default=None, help="Export serving recipe for a candidate label/id")
    p_opt.add_argument("--plan-json", default=None, help="Export serving recipe from a custom plan JSON file")
    p_opt.add_argument("--json", action="store_true")
    p_opt.set_defaults(func=_cmd_optimize)

    p_cert = sub.add_parser("certify", help="Run exact sequential swap-control harm-rate certification")
    p_cert.add_argument("--family", choices=sorted(PUBLIC_CERT_FAMILIES), default="grasshopper")
    p_cert.add_argument("--n", type=int, default=40)
    p_cert.add_argument("--alpha", type=float, default=0.05)
    p_cert.add_argument("--delta", type=float, default=0.05)
    p_cert.add_argument(
        "--min-baseline-rate",
        type=float,
        default=DEFAULT_MIN_BASELINE_RATE,
        help="Reject certification when baseline pass rate falls below this floor (default: 0.20)",
    )
    p_cert.add_argument("--outcomes-json", default=None)
    p_cert.add_argument("--json", action="store_true")
    p_cert.set_defaults(func=_cmd_certify)

    p_diag = sub.add_parser(
        "diagnose",
        help="Profile captured JSONL traffic for prefix-cache hit rate, prompt/output lengths, and serving regime",
    )
    p_diag.add_argument("capture", type=Path, help="Path to OpenAI-compatible JSONL traffic capture")
    p_diag.add_argument(
        "--block-size",
        type=int,
        default=llm_diagnose.DEFAULT_BLOCK_SIZE,
        help="Simulated prefix-cache block size in tokens (default: 16)",
    )
    p_diag.add_argument(
        "--cache-tokens",
        type=int,
        default=llm_diagnose.DEFAULT_CACHE_TOKENS,
        help="Simulated LRU prefix-cache capacity in tokens; 0 for unlimited (default: 262144)",
    )
    p_diag.add_argument(
        "--long-threshold",
        type=int,
        default=llm_diagnose.DEFAULT_LONG_THRESHOLD,
        help="Prompt token threshold for long-context regime classification (default: 16384)",
    )
    p_diag.add_argument(
        "--tokenizer",
        default=None,
        help="Optional local tokenizer.json path for exact BPE token counts (requires tokenizers package)",
    )
    p_diag.add_argument("--json", action="store_true")
    p_diag.set_defaults(func=_cmd_diagnose)

    p_asap = sub.add_parser(
        "asap",
        help="Auto-benchmark serving settings (and licensed Kestrel Frontier kernels) and certify accuracy",
    )
    p_asap.add_argument("model", nargs="?", default=None, help="Ollama model name or local model folder")
    p_asap.add_argument(
        "--traffic",
        default=None,
        help="Traffic source: 'standard', 'record' (15 min proxy), or path to a JSONL capture",
    )
    p_asap.add_argument("--quick", action="store_true", help="Fast check (2 timing prompts, 16 accuracy tasks, skips head-to-head)")
    p_asap.add_argument("--thorough", action="store_true", help="Full 200-task statistical accuracy certification (default Ollama mode uses 40 tasks)")
    p_asap.add_argument("--explain", action="store_true", help="Print the planned public search without running")
    p_asap.add_argument("--details", action="store_true", help="Stream detailed benchmark progress")
    p_asap.add_argument("--work", type=Path, default=Path(".kestrel/asap"), help="Working directory for artifacts")
    p_asap.add_argument("--loads", default="1,16", help="Comma-separated concurrency levels for GPU servers")
    p_asap.add_argument("--server-args", default="", help="Extra stock server flags to preserve")
    p_asap.add_argument("--no-frontier", action="store_true", help="Benchmark public serving settings only")
    p_asap.add_argument("--lossless", action="store_true", help="Restrict search strictly to mathematically lossless optimizations")
    p_asap.add_argument("--decisive-first", action="store_true", help="Run baseline and decisive candidate first before secondary plans")
    p_asap.add_argument("--no-prefix-cache", action="store_true", help="Disable engine prefix caching to prevent cold-benchmark contamination")
    p_asap.add_argument("--max-minutes", type=float, default=None, help="Hard wall-clock budget cap in minutes before stopping new plans")
    p_asap.set_defaults(func=_cmd_asap)

    p_llm = sub.add_parser("llm", help="LLM serving utilities (serve, capture, certificate)")
    llm_sub = p_llm.add_subparsers(dest="llm_command", required=True)

    p_llm_serve = llm_sub.add_parser("serve", help="Serve or install the winning setting from a kestrel asap run")
    p_llm_serve.add_argument("work", type=Path, help="Working directory produced by `kestrel asap`")
    p_llm_serve.add_argument("--port", type=int, default=8000, help="Port for vLLM/SGLang server")
    p_llm_serve.add_argument("--host", default="127.0.0.1", help="Bind host for vLLM/SGLang server")
    p_llm_serve.set_defaults(func=_cmd_llm_serve)

    p_llm_cap = llm_sub.add_parser("capture", help="Record real request traffic via a transparent loopback proxy")
    p_llm_cap.add_argument("upstream", help="Upstream server URL (e.g. http://127.0.0.1:11434)")
    p_llm_cap.add_argument("--port", type=int, default=8001, help="Local proxy listen port")
    p_llm_cap.add_argument("--out", type=Path, default=Path("traffic.jsonl"), help="Output JSONL file")
    p_llm_cap.add_argument("--minutes", type=float, default=15.0, help="Recording duration in minutes")
    p_llm_cap.set_defaults(func=_cmd_llm_capture)

    p_llm_cert = llm_sub.add_parser("certificate", help="Generate a swap-control accuracy certificate from task JSONLs")
    p_llm_cert.add_argument("--reference", type=Path, required=True, help="Reference task JSONL")
    p_llm_cert.add_argument("--swap", type=Path, required=True, help="Stock kernel-swap task JSONL")
    p_llm_cert.add_argument("--candidate", type=Path, required=True, help="Candidate task JSONL")
    p_llm_cert.add_argument("--setting", required=True, help="Candidate setting label")
    p_llm_cert.add_argument("--model", default="", help="Model name for HTML certificate")
    p_llm_cert.add_argument("--hardware", default="", help="Hardware description for HTML certificate")
    p_llm_cert.add_argument("--tasks", default="", help="Task suite description for HTML certificate")
    p_llm_cert.add_argument("--min-tasks", type=int, default=llm_certificate.MIN_TASKS)
    p_llm_cert.add_argument(
        "--min-baseline-mean",
        type=float,
        default=DEFAULT_MIN_BASELINE_RATE,
        help="Reject certificate when reference mean falls below this floor (default: 0.20)",
    )
    p_llm_cert.add_argument("--out", type=Path, default=None, help="Optional HTML output path")
    p_llm_cert.add_argument("--json", action="store_true")
    p_llm_cert.set_defaults(func=_cmd_llm_certificate)

    register_appliance_subcommands(sub)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
