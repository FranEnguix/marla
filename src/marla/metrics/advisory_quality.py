"""Offline quality metrics for Plan Maker advice.

Scores a Plan Maker response (one confidence score per candidate action of the
consulted subnet) against evaluation-only ground truth that is never part of
the request: which actions are *productive now* (they would change the
observable state or advance the objective), which ones the agent already tried
without visible progress, and how many targets remain in each subnet. These are
the measures of the controlled advisory-interface and model benchmarks:

* :func:`tie_averaged_top1` -- probability that the top-scored action is
  productive when ties are broken uniformly at random;
* :func:`pairwise_auc` -- P(score(productive) > score(unproductive)), ties 1/2;
* :func:`kendall_tau_b` -- rank agreement of two interfaces' scores;
* :func:`classify_discouragement_case` -- whether a subnet discouragement is
  *warranted* (no target remains in the consulted subnet while another subnet
  still has one) and whether it is *inert* (the consulted subnet holds every
  ordinary action, so a uniform logit shift cannot move probability and the
  policy skips it);
* :func:`discouragement_mass_shift` -- probability mass the policy's
  discouragement term (:func:`marla.learning.advice.subnet_discouragement_shift`)
  moves out of the consulted subnet for given logits;
  :func:`uniform_base_mass_shift` is its closed form over a uniform base;
* :func:`score_advice` -- all per-response measures at once;
* :func:`cluster_bootstrap_mean` -- mean and 95% interval resampling whole
  clusters (the consultation states of one episode are not independent).
"""

from __future__ import annotations

import math
import random
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from itertools import combinations, product

import torch

from marla.learning.advice import subnet_discouragement_shift


def tie_averaged_top1(scores: Mapping[str, float], positive: Iterable[str]) -> float:
    """Fraction of the top-scored actions that are positive (uniform tie-break)."""
    if not scores:
        raise ValueError("scores must not be empty")
    positive = set(positive)
    best = max(scores.values())
    tops = [action for action, score in scores.items() if score == best]
    return sum(action in positive for action in tops) / len(tops)


def pairwise_auc(positives: Sequence[float], negatives: Sequence[float]) -> float | None:
    """P(positive > negative) over all pairs, ties counted 1/2; None if a side is empty."""
    if not positives or not negatives:
        return None
    wins = sum((x > y) + 0.5 * (x == y) for x, y in product(positives, negatives))
    return wins / (len(positives) * len(negatives))


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Kendall's tau-b (tie-corrected); None when either ranking is constant."""
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    concordant = discordant = ties_x = ties_y = 0
    for i, j in combinations(range(len(x)), 2):
        dx, dy = x[i] - x[j], y[i] - y[j]
        if dx == 0 and dy == 0:
            continue
        if dx == 0:
            ties_x += 1
        elif dy == 0:
            ties_y += 1
        elif dx * dy > 0:
            concordant += 1
        else:
            discordant += 1
    denominator = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return (concordant - discordant) / denominator if denominator else None


@dataclass(frozen=True)
class DiscouragementCase:
    warranted: bool
    inert: bool


def classify_discouragement_case(
    remaining_targets_by_subnet: Mapping[str | int, int], consulted_subnet: str | int,
    consulted_action_count: int, ordinary_action_count: int,
) -> DiscouragementCase:
    """Warranted: the consulted subnet has no remaining target while another has one.
    Inert: every ordinary action is in the consulted subnet (no shift is applied)."""
    remaining = {str(k): int(v) for k, v in remaining_targets_by_subnet.items()}
    warranted = remaining.get(str(consulted_subnet), 0) == 0 and sum(remaining.values()) > 0
    return DiscouragementCase(warranted=warranted, inert=consulted_action_count >= ordinary_action_count)


def discouragement_mass_shift(
    logits: Sequence[float] | torch.Tensor, consulted_indices: Sequence[int], discouragement: float | None,
    strength: float, beta: float = 1.0,
) -> float:
    """Probability mass moved out of the consulted subnet by ``beta * lambda * d``.

    Uses the policy's own shift (:func:`~marla.learning.advice.subnet_discouragement_shift`)
    on the ordinary-action logits; 0 when no shift is applied (missing d, zero
    strength, or every ordinary action in the consulted subnet)."""
    logits = torch.as_tensor(logits, dtype=torch.float64)
    index = torch.as_tensor(list(consulted_indices), dtype=torch.long)
    d = None if discouragement is None else torch.tensor(float(discouragement), dtype=torch.float64)
    shift = subnet_discouragement_shift(logits.shape[0], index, d, strength)
    if shift is None:
        return 0.0
    before = torch.softmax(logits, 0)[index].sum()
    after = torch.softmax(logits - beta * shift, 0)[index].sum()
    return float(before - after)


def uniform_base_mass_shift(
    consulted_action_count: int, ordinary_action_count: int, discouragement: float | None,
    strength: float, beta: float = 1.0,
) -> float:
    """:func:`discouragement_mass_shift` over equal logits, in closed form."""
    if discouragement is None or strength == 0.0 or consulted_action_count >= ordinary_action_count:
        return 0.0
    m = consulted_action_count / ordinary_action_count
    kept = m * math.exp(-beta * strength * discouragement)
    return m - kept / (kept + 1 - m)


@dataclass
class AdviceQuality:
    """Per-response measures; None where undefined for this state."""

    top1_productive: float
    score_auc_productive: float | None
    top1_repeats_failed: float | None
    failed_action_score_gap: float | None
    top1_redundant_scan: float | None
    top1_type: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def score_advice(
    scores: Mapping[str, float], productive: Iterable[str], action_types: Mapping[str, str],
    failed_before: Iterable[str] = (),
) -> AdviceQuality:
    """Measures of one accepted response.

    ``productive``: actions of the consulted subnet that are productive now;
    ``action_types``: action id -> action type (``*_scan`` types are scans);
    ``failed_before``: actions the agent already executed in this subnet without
    visible progress (from the observable action history).

    * ``top1_repeats_failed`` -- top-1 is an already-failed action (None if none failed);
    * ``failed_action_score_gap`` -- mean score of failed actions minus the others'
      (negative: the outcome was used to demote them);
    * ``top1_redundant_scan`` -- among top-1 scans, the share that would reveal nothing new.
    """
    productive, failed = set(productive), set(failed_before)
    best = max(scores.values())
    tops = [action for action, score in scores.items() if score == best]
    scans = [action for action in tops if action_types[action].endswith("_scan")]
    failed_scores = [score for action, score in scores.items() if action in failed]
    other_scores = [score for action, score in scores.items() if action not in failed]
    top1_type: dict[str, float] = {}
    for action in tops:
        top1_type[action_types[action]] = top1_type.get(action_types[action], 0.0) + 1 / len(tops)
    return AdviceQuality(
        top1_productive=tie_averaged_top1(scores, productive),
        score_auc_productive=pairwise_auc([s for a, s in scores.items() if a in productive],
                                          [s for a, s in scores.items() if a not in productive]),
        top1_repeats_failed=sum(a in failed for a in tops) / len(tops) if failed else None,
        failed_action_score_gap=(sum(failed_scores) / len(failed_scores) - sum(other_scores) / len(other_scores)
                                 if failed_scores and other_scores else None),
        top1_redundant_scan=sum(a not in productive for a in scans) / len(scans) if scans else None,
        top1_type=top1_type,
    )


def cluster_bootstrap_mean(
    values: Mapping[Hashable, Sequence[float]], resamples: int = 2000, seed: int = 0,
) -> dict | None:
    """Mean of all values and a 95% percentile interval resampling whole clusters.

    ``values`` maps a cluster (e.g. an episode) to its observations (e.g.
    per-state paired differences). Each resample draws as many clusters as
    there are, with replacement, and averages all their observations."""
    groups = [list(group) for group in values.values() if len(group)]
    if not groups:
        return None
    rng = random.Random(seed)
    estimates = []
    for _ in range(resamples):
        sample = [v for _ in groups for v in rng.choice(groups)]
        estimates.append(sum(sample) / len(sample))
    estimates.sort()
    flat = [v for group in groups for v in group]
    return {"mean": sum(flat) / len(flat),
            "ci95": [estimates[int(0.025 * resamples)], estimates[int(0.975 * resamples) - 1]],
            "observations": len(flat), "clusters": len(groups),
            "positive": sum(v > 1e-9 for v in flat), "negative": sum(v < -1e-9 for v in flat)}
