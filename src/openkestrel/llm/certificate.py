"""Self-contained HTML accuracy certificate against a stock kernel swap."""
from __future__ import annotations

import html
import json
from typing import Any, Iterable

MIN_TASKS = 200


def scores(lines: Iterable[str]) -> dict[Any, Any]:
    """Task scores by seed from JSONL output (`{"event": "task", "seed": ..., "score": ...}`)."""
    rows = (json.loads(line) for line in lines if line.startswith("{"))
    return {r["seed"]: r["score"] for r in rows if r.get("event") == "task"}


def certify(
    reference: dict[Any, int | float],
    swap: dict[Any, int | float],
    candidate: dict[Any, int | float],
    min_tasks: int = MIN_TASKS,
) -> dict[str, Any]:
    """Paired counts on the tasks all three ran, and the swap-control verdict."""
    seeds = sorted(set(reference) & set(swap) & set(candidate))
    n = len(seeds)

    def arm(x: dict[Any, int | float]) -> dict[str, Any]:
        return {
            "harmed": sum(x[k] < reference[k] for k in seeds),
            "helped": sum(x[k] > reference[k] for k in seeds),
            "mean": sum(x[k] for k in seeds) / max(1, n),
        }

    s, c = arm(swap), arm(candidate)
    passed = n >= min_tasks and c["harmed"] <= s["harmed"] and c["mean"] >= s["mean"]
    return {
        "tasks": n,
        "reference_mean": sum(reference[k] for k in seeds) / max(1, n),
        "swap": s,
        "candidate": c,
        "passed": passed,
        "enough": n >= min_tasks,
    }


def render(
    cert: dict[str, Any],
    setting: str,
    model: str = "",
    hardware: str = "",
    tasks: str = "",
    speed: list[list[str]] | None = None,
) -> str:
    """Render an open self-contained HTML accuracy certificate."""
    e = html.escape
    s, c = cert["swap"], cert["candidate"]
    verdict = "PASS" if cert["passed"] else "FAIL"
    why = (
        "harms no more tasks than a stock kernel swap and scores no lower"
        if cert["passed"]
        else f"needs at least {MIN_TASKS} paired tasks"
        if not cert["enough"]
        else "harms more tasks than a stock kernel swap, or scores lower"
    )
    row = lambda name, x: "<tr><td>%s</td><td>%d</td><td>%d</td><td>%.3f</td></tr>" % (
        e(name),
        x["harmed"],
        x["helped"],
        x["mean"],
    )
    facts = "".join(
        "<div><dt>%s</dt><dd>%s</dd></div>" % (e(k), e(v))
        for k, v in (
            ("Setting", setting),
            ("Model", model),
            ("Hardware", hardware),
            ("Tasks", tasks),
        )
        if v
    )
    extra = "".join("<tr><td>%s</td><td>%s</td></tr>" % (e(k), e(v)) for k, v in (speed or []))
    return (
        """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kestrel accuracy certificate</title><style>
:root{--bg:#fbfaf7;--ink:#1d1c1a;--muted:#6b6862;--line:#e3e0d9;--pass:#1f7a4d;--fail:#b3261e}
@media (prefers-color-scheme:dark){:root{--bg:#161614;--ink:#ecebe7;--muted:#a19e97;--line:#33322e;--pass:#5cc290;--fail:#f2867d}}
body{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;margin:0;padding:32px 16px}
main{max-width:720px;margin:auto}h1{font-size:22px;margin:0 0 4px}p{margin:6px 0}.muted{color:var(--muted)}
.verdict{font-size:28px;font-weight:700;margin:16px 0 4px;color:var(--%s)}
dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px 24px;margin:16px 0}dt{color:var(--muted);font-size:13px}dd{margin:0}
table{border-collapse:collapse;width:100%%;margin:12px 0}td,th{border-bottom:1px solid var(--line);padding:6px 8px;text-align:right}
td:first-child,th:first-child{text-align:left}th{font-weight:600;color:var(--muted);font-size:13px}
</style></head><body><main>
<h1>Accuracy certificate</h1><p class="muted">Kestrel by llocus (Apache-2.0)</p>
<div class="verdict">%s</div><p>This setting %s, on %d paired tasks.</p>
<dl>%s</dl>
<table><tr><th>Against stock defaults</th><th>Tasks harmed</th><th>Tasks helped</th><th>Mean score</th></tr>
<tr><td>Stock defaults (reference)</td><td>&ndash;</td><td>&ndash;</td><td>%.3f</td></tr>%s%s</table>
%s
<p class="muted">Every arm answers the same tasks with the same inputs. A task is harmed when its score falls below the
reference's and helped when it rises above. The kernel swap is the noise floor: the same model on another stock device or
attention backend, which changes answers without any optimization. A setting passes when it harms no more tasks than that
swap and its mean score is not lower.</p></main></body></html>
"""
        % (
            "pass" if cert["passed"] else "fail",
            verdict,
            e(why),
            cert["tasks"],
            facts,
            cert["reference_mean"],
            row("Stock kernel swap (noise floor)", s),
            row(setting, c),
            ("<table><tr><th>Speed and energy</th><th></th></tr>%s</table>" % extra)
            if extra
            else "",
        )
    )
