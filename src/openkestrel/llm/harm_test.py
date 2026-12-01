"""Exact two-look sequential harm-rate certification test against a dense baseline.

A candidate configuration is certified when its harm rate against dense is below
``alpha`` with confidence ``1 - delta``. Its ``n`` paired tasks (e.g., Grasshopper,
Vole, or Lizard swap-control families) are checked at planned looks ``n // 2`` and
``n``; each look certifies at most ``cuts[i]`` harms, chosen exactly so that
``P(certify by look t | harm rate >= alpha) <= delta * (t / n) ** 2``.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Iterable, Sequence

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
}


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

    def to_dict(self) -> dict[str, object]:
        return {
            "family": self.family,
            "certified": self.certified,
            "n_planned": self.n_planned,
            "n_evaluated": self.n_evaluated,
            "harms": self.harms,
            "looks": list(self.looks),
            "cuts": list(self.cuts),
            "alpha": self.alpha,
            "delta": self.delta,
        }


def certify_swap_control(
    baseline_pass: Iterable[bool],
    candidate_pass: Iterable[bool],
    *,
    family: str = "grasshopper",
    n: int | None = None,
    alpha: float = 0.05,
    delta: float = 0.05,
) -> CertificationResult:
    """Compute paired swap-control harms (baseline passed & candidate failed) and certify."""
    if family not in PUBLIC_CERT_FAMILIES:
        raise ValueError(
            f"Unknown certification family {family!r}; expected one of {sorted(PUBLIC_CERT_FAMILIES)}"
        )
    base_list = [bool(x) for x in baseline_pass]
    cand_list = [bool(x) for x in candidate_pass]
    if len(base_list) != len(cand_list):
        raise ValueError("baseline_pass and candidate_pass must have the same length")
    planned = n if n is not None else len(base_list)
    if planned <= 0:
        raise ValueError("At least 1 paired task is required for certification")
    at = (planned // 2, planned) if planned >= 2 else (planned,)
    cuts = thresholds(at, planned, alpha=alpha, delta=delta)
    harms_seq = [int(b and not c) for b, c in zip(base_list, cand_list)]
    v = verdict(harms_seq, planned, alpha=alpha, delta=delta)
    return CertificationResult(
        family=family,
        certified=v,
        n_planned=planned,
        n_evaluated=min(len(harms_seq), planned),
        harms=sum(harms_seq[:planned]),
        looks=tuple(at),
        cuts=tuple(cuts),
        alpha=alpha,
        delta=delta,
    )
