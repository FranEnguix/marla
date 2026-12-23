"""Paired, replicate-aware statistics for the IJCAI comparisons.

Unit of independent replication: the *training replicate* (one independently
pretrained parent with its independent and assisted continuations). Episodes
are nested within replicates; decisions are nested within episodes and are
never treated as independent replicates.

Data layout: ``scores[condition][replicate][seed] = value`` (an episode-level
outcome, e.g. 1.0/0.0 success, or episode length) on *paired* evaluation
seeds -- every condition of a replicate is evaluated on the same seeds.

* :func:`replicate_means` -- per-replicate means (equal weight per episode
  within a replicate, equal weight per replicate across replicates);
* :func:`paired_difference` -- the comparison ``b - a``: mean over replicates
  of the per-replicate paired mean difference, its SD across replicates,
  percentage points (x100 for rates), relative difference (None when the
  reference mean is 0), effect size ``d_z = mean / sd`` of the replicate-level
  differences (None for fewer than two replicates or zero SD), a two-level
  paired bootstrap CI (replicates resampled, then the *same* seed indices
  resampled for both conditions inside each replicate -- pairing preserved,
  both variance sources included), and an exact sign-flip permutation p-value
  over replicate-level differences;
* :func:`holm` -- Holm-Bonferroni adjustment of a family of p-values;
* :func:`equal_difficulty_weight` -- the mean over difficulty families, each
  weighted equally regardless of its episode count.

Limits (exact sign-flip test, two-sided): the smallest attainable p-value is
``2 / 2**R`` for R replicates -- 0.25 for R=3, 0.0625 for R=5, 0.00195 for
R=10. With 3 or 5 replicates no replicate-level test can reach p < 0.05;
claims then rest on effect sizes and intervals, and the bootstrap CI's
replicate component is coarse (R distinct resamples per draw).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np


def replicate_means(scores_by_replicate: dict) -> dict:
    return {r: float(np.mean(list(seeds.values()))) for r, seeds in scores_by_replicate.items() if seeds}


def _paired_arrays(a: dict, b: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    pairs = []
    for r in sorted(set(a) & set(b)):
        seeds = sorted(set(a[r]) & set(b[r]))
        if set(a[r]) != set(b[r]):
            raise ValueError(f"replicate {r}: conditions were not evaluated on the same seeds")
        pairs.append((np.array([a[r][s] for s in seeds], float), np.array([b[r][s] for s in seeds], float)))
    if set(a) != set(b):
        raise ValueError("conditions do not share the same replicates")
    return pairs


EXACT_SIGN_FLIP_MAX_UNITS = 16


def sign_flip_p_value(differences: list[float], *, n_resamples: int = 100_000, seed: int = 0,
                      method: str = "auto") -> float | None:
    """Two-sided sign-flip permutation p-value of the mean difference.

    ``method="exact"`` enumerates all 2^n sign patterns (n <= 16);
    ``"monte_carlo"`` draws ``n_resamples`` random sign patterns from a seeded
    PCG64 stream and returns ``(count + 1) / (n_resamples + 1)`` (a valid,
    slightly conservative p-value); ``"auto"`` is exact up to 16 units and
    Monte Carlo above (e.g. pooled difficulty x replicate units)."""
    d = np.asarray(differences, float)
    if d.size == 0:
        return None
    if method == "auto":
        method = "exact" if d.size <= EXACT_SIGN_FLIP_MAX_UNITS else "monte_carlo"
    observed = abs(d.mean())
    if method == "exact":
        if d.size > EXACT_SIGN_FLIP_MAX_UNITS:
            raise ValueError("exact sign-flip enumeration supports at most 16 units; use method='monte_carlo'")
        count = 0
        total = 0
        for signs in itertools.product((1.0, -1.0), repeat=d.size):
            total += 1
            if abs((d * np.asarray(signs)).mean()) >= observed - 1e-12:
                count += 1
        return count / total
    if method != "monte_carlo":
        raise ValueError(f"unknown method {method!r}")
    rng = np.random.default_rng(seed)
    count = 0
    remaining = int(n_resamples)
    while remaining > 0:
        batch = min(remaining, 10_000)
        signs = rng.choice((-1.0, 1.0), size=(batch, d.size))
        count += int(np.sum(np.abs((signs * d).mean(axis=1)) >= observed - 1e-12))
        remaining -= batch
    return (count + 1) / (n_resamples + 1)


def pooled_sign_flip(differences_by_unit: dict, **kwargs) -> dict:
    """Sign-flip test over pooled units (e.g. ``(difficulty, replicate)`` keys).

    Assumes the sign of the effect is shared across the pooled strata; report
    it next to the per-difficulty estimates, never instead of them."""
    keys = sorted(differences_by_unit, key=str)
    diffs = [float(differences_by_unit[k]) for k in keys]
    method = "exact" if len(diffs) <= EXACT_SIGN_FLIP_MAX_UNITS else "monte_carlo"
    return {"units": len(diffs), "mean_difference": float(np.mean(diffs)) if diffs else None,
            "method": method, "p_value": sign_flip_p_value(diffs, method=method, **kwargs),
            "minimum_attainable_p": minimum_attainable_p(len(diffs)) if diffs else None}


def minimum_attainable_p(replicates: int) -> float:
    return 2.0 / 2 ** replicates


@dataclass(frozen=True)
class PairedDifference:
    a: str
    b: str
    replicates: int
    mean_a: float
    mean_b: float
    difference: float
    difference_sd: float | None
    percentage_points: float
    relative_difference: float | None
    effect_size_dz: float | None
    ci_low: float
    ci_high: float
    p_value: float | None
    minimum_attainable_p: float

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def paired_difference(scores: dict, a: str, b: str, n_boot: int = 2000, seed: int = 0,
                      confidence: float = 0.95) -> PairedDifference:
    pairs = _paired_arrays(scores[a], scores[b])
    r = len(pairs)
    per_rep = np.array([(y - x).mean() for x, y in pairs])
    mean_a = float(np.mean([x.mean() for x, _ in pairs]))
    mean_b = float(np.mean([y.mean() for _, y in pairs]))
    diff = float(per_rep.mean())
    sd = float(per_rep.std(ddof=1)) if r > 1 else None
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        reps = rng.integers(0, r, size=r)
        vals = []
        for k in reps:
            x, y = pairs[k]
            idx = rng.integers(0, len(x), size=len(x))
            vals.append((y[idx] - x[idx]).mean())
        boots[i] = np.mean(vals)
    alpha = (1 - confidence) / 2
    return PairedDifference(
        a=a, b=b, replicates=r, mean_a=mean_a, mean_b=mean_b, difference=diff, difference_sd=sd,
        percentage_points=100.0 * diff,
        relative_difference=None if mean_a == 0 else diff / mean_a,
        effect_size_dz=None if sd in (None, 0.0) else diff / sd,
        ci_low=float(np.quantile(boots, alpha)), ci_high=float(np.quantile(boots, 1 - alpha)),
        p_value=sign_flip_p_value(list(per_rep), seed=seed),
        minimum_attainable_p=minimum_attainable_p(r),
    )


def holm(p_values: dict) -> dict:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1); None stays None."""
    items = sorted(((k, p) for k, p in p_values.items() if p is not None), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[k] = running
    for k, p in p_values.items():
        if p is None:
            adjusted[k] = None
    return adjusted


def equal_difficulty_weight(values_by_difficulty: dict) -> float | None:
    vals = [v for v in values_by_difficulty.values() if v is not None]
    return float(np.mean(vals)) if vals else None


def replicate_summary(scores_by_replicate: dict) -> dict:
    means = list(replicate_means(scores_by_replicate).values())
    return {
        "replicates": len(means),
        "mean": float(np.mean(means)) if means else None,
        "sd_across_replicates": float(np.std(means, ddof=1)) if len(means) > 1 else None,
        "min": min(means) if means else None,
        "max": max(means) if means else None,
    }


def difficulty_interaction(scores_by_difficulty: dict, a: str, b: str, **kwargs) -> dict:
    """The paired difference b - a per difficulty, plus its equal-weight mean
    and the spread across difficulties (a descriptive interaction measure,
    not a test)."""
    per = {d: paired_difference(s, a, b, **kwargs) for d, s in scores_by_difficulty.items()}
    diffs = {d: p.difference for d, p in per.items()}
    return {
        "per_difficulty": {d: p.as_dict() for d, p in per.items()},
        "equal_weight_difference": equal_difficulty_weight(diffs),
        "difference_range": (min(diffs.values()) if diffs else None, max(diffs.values()) if diffs else None),
    }


def required_replicates_for_sign_flip(alpha: float = 0.05) -> int:
    return int(math.ceil(math.log2(2.0 / alpha)))
