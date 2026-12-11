"""Exact two-look sequential harm-rate certification and paired confidence intervals.

A candidate configuration is certified when its harm rate against a reference baseline
is below ``alpha`` with confidence ``1 - delta``. Its ``n`` paired tasks are checked at
planned looks ``n // 2`` and ``n``; each look certifies at most ``cuts[i]`` harms,
chosen exactly so that ``P(certify by look t | harm rate >= alpha) <= delta * (t / n) ** 2``.

Also provides pure-stdlib Wilson 95% confidence intervals for conditional/unconditional
harm rates, exact two-sided McNemar p-values, paired accuracy-delta 95% CIs, and a
baseline floor-effect guard to prevent vacuous passes when baseline accuracy is near zero.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from math import comb
from typing import Iterable, Sequence

Z_95 = 1.959963984540054
DEFAULT_MIN_BASELINE_RATE = 0.20

PUBLIC_CERT_FAMILIES: dict[str, dict[str, str]] = {
    "grasshopper": {
        "description": "Paired swap-control exact-answer fidelity check (retrieval / extraction).",
        "metric": "exact_match_harm",
    },
    "vole": {
        "description": "Paired swap-control structured-output / tool-call fidelity check.",
        "metric": "schema_and_tool_harm",
    },
    "lizard": {
        "description": "Paired swap-control multi-hop reasoning fidelity check.",
        "metric": "reasoning_harm",
    },
    "retrieval": {
        "description": "Long-context single-key, multi-key, and multi-value needle retrieval.",
        "metric": "exact_match_harm",
    },
    "aggregation": {
        "description": "Global document counting, frequency ranking, and distributed numeric aggregation.",
        "metric": "global_aggregation_harm",
    },
    "summarization": {
        "description": "Multi-section structured summarization requiring distributed fact coverage.",
        "metric": "fact_coverage_harm",
    },
    "multidoc": {
        "description": "Cross-document synthesis and multi-hop policy reasoning.",
        "metric": "cross_doc_reasoning_harm",
    },
}


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Exact Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return (0.0, 1.0)
    if k < 0 or k > n:
        raise ValueError(f"k={k} must lie in [0, n={n}]")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return (round(max(0.0, center - half), 5), round(min(1.0, center + half), 5))


def _log_binom_pmf_half(n: int, i: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2.0)


def mcnemar_exact_p(helped: int, harmed: int) -> float:
    """Exact two-sided McNemar binomial p-value (overflow-safe for large discordant counts)."""
    if helped < 0 or harmed < 0:
        raise ValueError("helped and harmed must be non-negative")
    n = helped + harmed
    if n == 0:
        return 1.0
    k = min(helped, harmed)
    if n <= 1000:
        tail = sum(comb(n, i) for i in range(k + 1)) * (0.5**n)
    else:
        log_terms = [_log_binom_pmf_half(n, i) for i in range(k + 1)]
        m = max(log_terms)
        tail = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return round(min(1.0, max(0.0, 2.0 * tail)), 6)


def paired_delta_ci(n: int, helped: int, harmed: int, z: float = Z_95) -> tuple[float, float]:
    """95% Wald CI for paired accuracy difference (helped - harmed) / n."""
    if n <= 0:
        return (0.0, 0.0)
    d = (helped - harmed) / n
    var = max(0.0, ((helped + harmed) / n - d * d) / n)
    se = math.sqrt(var)
    return (round(d - z * se, 5), round(d + z * se, 5))


def thresholds(
    at: Sequence[int], n: int, alpha: float = 0.05, delta: float = 0.05
) -> list[int]:
    """Maximum harms each planned look certifies with exact alpha-spending bound."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
        raise ValueError("alpha and delta must lie in (0, 1)")
    alive, spent, cuts, last = [1.0], 0.0, [], 0
    for t in at:
        step = [
            comb(t - last, j) * (alpha**j) * ((1.0 - alpha) ** (t - last - j))
            for j in range(t - last + 1)
        ]
        alive = [
            sum(
                alive[i] * step[k - i]
                for i in range(len(alive))
                if 0 <= k - i < len(step)
            )
            for k in range(len(alive) + len(step) - 1)
        ]
        c = -1
        while c + 1 < len(alive) and spent + sum(alive[: c + 2]) <= delta * (t / n) ** 2:
            c += 1
        spent += sum(alive[: c + 1])
        alive[: c + 1] = [0.0] * (c + 1)
        cuts.append(c)
        last = t
    return cuts


def verdict(
    harms: Sequence[int | bool], n: int, alpha: float = 0.05, delta: float = 0.05
) -> bool | None:
    """Return True (certified), False (rejected), or None (need more tasks)."""
    at = (n // 2, n) if n >= 2 else (n,)
    cuts = thresholds(at, n, alpha, delta)
    k = 0
    for t, harmed in enumerate(harms[:n], 1):
        k += int(bool(harmed))
        if k > cuts[-1]:
            return False
        if (t in at and k <= cuts[at.index(t)]) or k + n - t <= cuts[-1]:
            return True
    return None


@dataclass(frozen=True)
class CertificationResult:
    family: str
    certified: bool | None
    n_planned: int
    n_evaluated: int
    harms: int
    looks: tuple[int, ...]
    cuts: tuple[int, ...]
    alpha: float
    delta: float
    baseline_passed: int = 0
    candidate_passed: int = 0
    baseline_rate: float = 0.0
    candidate_rate: float = 0.0
    helped: int = 0
    net_delta: float = 0.0
    net_delta_95ci: tuple[float, float] = (0.0, 0.0)
    conditional_harm_rate: float = 0.0
    conditional_harm_95ci: tuple[float, float] = (0.0, 1.0)
    unconditional_harm_rate: float = 0.0
    unconditional_harm_95ci: tuple[float, float] = (0.0, 1.0)
    mcnemar_p: float = 1.0
    floor_warning: bool = False
    min_baseline_rate: float = DEFAULT_MIN_BASELINE_RATE

    def to_dict(self) -> dict[str, object]:
        return {
            "family": self.family,
            "certified": self.certified,
            "n_planned": self.n_planned,
            "n_evaluated": self.n_evaluated,
            "harms": self.harms,
            "helped": self.helped,
            "looks": list(self.looks),
            "cuts": list(self.cuts),
            "alpha": self.alpha,
            "delta": self.delta,
            "baseline_passed": self.baseline_passed,
            "candidate_passed": self.candidate_passed,
            "baseline_rate": self.baseline_rate,
            "candidate_rate": self.candidate_rate,
            "net_delta": self.net_delta,
            "net_delta_95ci": list(self.net_delta_95ci),
            "conditional_harm_rate": self.conditional_harm_rate,
            "conditional_harm_95ci": list(self.conditional_harm_95ci),
            "unconditional_harm_rate": self.unconditional_harm_rate,
            "unconditional_harm_95ci": list(self.unconditional_harm_95ci),
            "mcnemar_p": self.mcnemar_p,
            "floor_warning": self.floor_warning,
            "min_baseline_rate": self.min_baseline_rate,
        }


def certify_swap_control(
    baseline_pass: Iterable[bool],
    candidate_pass: Iterable[bool],
    *,
    family: str = "grasshopper",
    n: int | None = None,
    alpha: float = 0.05,
    delta: float = 0.05,
    min_baseline_rate: float = DEFAULT_MIN_BASELINE_RATE,
) -> CertificationResult:
    """Compute paired swap-control harms, Wilson 95% CIs, McNemar p-value, and certify."""
    if family not in PUBLIC_CERT_FAMILIES:
        raise ValueError(
            f"Unknown certification family {family!r}; expected one of {sorted(PUBLIC_CERT_FAMILIES)}"
        )
    if not (0.0 <= min_baseline_rate <= 1.0):
        raise ValueError("min_baseline_rate must lie in [0, 1]")
    base_list = [bool(x) for x in baseline_pass]
    cand_list = [bool(x) for x in candidate_pass]
    if len(base_list) != len(cand_list):
        raise ValueError("baseline_pass and candidate_pass must have the same length")
    planned = n if n is not None else len(base_list)
    if planned <= 0:
        raise ValueError("At least 1 paired task is required for certification")

    eval_n = min(len(base_list), planned)
    base_slice = base_list[:eval_n]
    cand_slice = cand_list[:eval_n]

    at = (planned // 2, planned) if planned >= 2 else (planned,)
    cuts = thresholds(at, planned, alpha=alpha, delta=delta)
    harms_seq = [int(b and not c) for b, c in zip(base_slice, cand_slice)]
    helped_seq = [int((not b) and c) for b, c in zip(base_slice, cand_slice)]

    harms = sum(harms_seq)
    helped = sum(helped_seq)
    base_ok = sum(1 for b in base_slice if b)
    cand_ok = sum(1 for c in cand_slice if c)

    base_rate = round(base_ok / eval_n, 5) if eval_n > 0 else 0.0
    cand_rate = round(cand_ok / eval_n, 5) if eval_n > 0 else 0.0
    net_delta = round((cand_ok - base_ok) / eval_n, 5) if eval_n > 0 else 0.0
    cond_harm = round(harms / base_ok, 5) if base_ok > 0 else 0.0
    uncond_harm = round(harms / eval_n, 5) if eval_n > 0 else 0.0

    floor_warning = eval_n > 0 and base_rate < min_baseline_rate
    v = verdict(harms_seq, planned, alpha=alpha, delta=delta)
    if floor_warning:
        v = False

    return CertificationResult(
        family=family,
        certified=v,
        n_planned=planned,
        n_evaluated=eval_n,
        harms=harms,
        looks=tuple(at),
        cuts=tuple(cuts),
        alpha=alpha,
        delta=delta,
        baseline_passed=base_ok,
        candidate_passed=cand_ok,
        baseline_rate=base_rate,
        candidate_rate=cand_rate,
        helped=helped,
        net_delta=net_delta,
        net_delta_95ci=paired_delta_ci(eval_n, helped, harms),
        conditional_harm_rate=cond_harm,
        conditional_harm_95ci=wilson_ci(harms, base_ok),
        unconditional_harm_rate=uncond_harm,
        unconditional_harm_95ci=wilson_ci(harms, eval_n),
        mcnemar_p=mcnemar_exact_p(helped, harms),
        floor_warning=floor_warning,
        min_baseline_rate=min_baseline_rate,
    )
