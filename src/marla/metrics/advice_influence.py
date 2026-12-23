"""Tie-aware recommendation adoption and pre/post-advice distribution influence.

Pure functions of one recorded decision (no simulator, no model). All
distributions are MARLA's *conditional ordinary-action* distributions given
CONTINUE (FINISH excluded):

    p^0 = softmax(base_logits)       (pre-advice)
    p^1 = softmax(final_logits)      (post-advice; == p^0 when not advised)

Recommendation sets are defined on the consulted subset S (the
``consulted_action_indices`` of the decision, in legal-action order) with the
Plan Maker's validated scores ``s_j`` (local order, ``j`` indexes S):

* top set ``T = {S[j] : s_j >= max_k s_k - tie_tolerance}`` -- *every*
  action sharing the highest score, never the first index of an argmax;
* ``distinct_scores`` = number of distinct values among ``s`` (after rounding
  to ``tie_tolerance``); ``top_tie_count = |T|``.

Three concepts are kept separate:

* **adoption** -- the executed action belongs to T (``adopted_top_set``);
  the historical first-index metric is reported separately
  (``adopted_first_index_top``) for compatibility only;
* **influence** -- how far advice moved the distribution: top-set mass
  ``m0 = sum_{a in T} p^0_a``, ``m1`` likewise and ``delta = m1 - m0``;
  total variation ``TV = 0.5 * sum_a |p^1_a - p^0_a|``;
  ``KL(p^1 || p^0) = sum_a p^1_a (ln p^1_a - ln p^0_a)`` (nats);
  entropy change ``H(p^1) - H(p^0)``; whether ``argmax p`` changed;
* **usefulness** -- whether following the advice helped; NOT computable from
  one decision and deliberately absent here (it needs outcome comparisons
  across paired conditions).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

DEFAULT_TIE_TOLERANCE = 1e-9


def _softmax(logits) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("logits must be a non-empty 1-D vector")
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def entropy(p) -> float:
    """Shannon entropy in nats; 0 * ln 0 = 0."""
    p = np.asarray(p, dtype=np.float64)
    nz = p[p > 0]
    return float(-(nz * np.log(nz)).sum())


def normalized_entropy(p) -> float | None:
    """``H(p) / ln N`` for ``N = len(p)``; 0.0 when N == 1 (one ordinary action,
    no uncertainty by convention); None for an empty vector."""
    n = len(p)
    if n == 0:
        return None
    if n == 1:
        return 0.0
    return entropy(p) / math.log(n)


def top_set(local_scores, tie_tolerance: float = DEFAULT_TIE_TOLERANCE) -> list[int]:
    """Local indices of every score within ``tie_tolerance`` of the maximum."""
    s = np.asarray(local_scores, dtype=np.float64)
    if s.size == 0:
        return []
    best = s.max()
    return [int(j) for j in np.flatnonzero(s >= best - tie_tolerance)]


def distinct_score_count(local_scores, tie_tolerance: float = DEFAULT_TIE_TOLERANCE) -> int:
    s = np.sort(np.asarray(local_scores, dtype=np.float64))
    if s.size == 0:
        return 0
    return int(1 + np.count_nonzero(np.diff(s) > tie_tolerance))


@dataclass(frozen=True)
class AdviceInfluence:
    ordinary_action_count: int
    base_entropy: float
    base_normalized_entropy: float | None
    final_entropy: float
    final_normalized_entropy: float | None
    entropy_change: float
    total_variation: float
    kl_final_base: float
    top_action_changed: bool
    consulted_count: int | None = None
    distinct_scores: int | None = None
    top_tie_count: int | None = None
    top_set_base_mass: float | None = None
    top_set_final_mass: float | None = None
    top_set_mass_change: float | None = None
    adopted_top_set: bool | None = None
    adopted_first_index_top: bool | None = None

    def as_row(self, prefix: str = "") -> dict:
        return {f"{prefix}{k}": v for k, v in asdict(self).items()}


def advice_influence(
    base_logits, final_logits, consulted_indices: list[int] | None = None, local_scores=None,
    selected_index: int | None = None, tie_tolerance: float = DEFAULT_TIE_TOLERANCE,
) -> AdviceInfluence:
    """All adoption/influence measurements of one CONTINUE decision.

    ``base_logits``/``final_logits``: ordinary-action logits (same length N).
    ``consulted_indices``/``local_scores``: the consulted subset (legal-action
    indices) and the Plan Maker's scores for it, both None when the decision
    received no accepted advice (then only the entropy fields are filled and
    the distributions are compared as-is). ``selected_index``: executed
    ordinary action (None for FINISH)."""
    p0 = _softmax(base_logits)
    p1 = _softmax(final_logits)
    if p0.shape != p1.shape:
        raise ValueError("base_logits and final_logits must have the same length")
    with np.errstate(divide="ignore", invalid="ignore"):
        mask = p1 > 0
        kl = float((p1[mask] * (np.log(p1[mask]) - np.log(np.maximum(p0[mask], 1e-300)))).sum())
    h0, h1 = entropy(p0), entropy(p1)
    out = dict(
        ordinary_action_count=int(p0.size),
        base_entropy=h0, base_normalized_entropy=normalized_entropy(p0),
        final_entropy=h1, final_normalized_entropy=normalized_entropy(p1),
        entropy_change=h1 - h0,
        total_variation=float(0.5 * np.abs(p1 - p0).sum()),
        kl_final_base=max(kl, 0.0),
        top_action_changed=bool(int(np.argmax(p0)) != int(np.argmax(p1))),
    )
    if consulted_indices is not None and local_scores is not None:
        if len(consulted_indices) != len(local_scores):
            raise ValueError("consulted_indices and local_scores must align")
        local_top = top_set(local_scores, tie_tolerance)
        global_top = [consulted_indices[j] for j in local_top]
        m0 = float(p0[global_top].sum())
        m1 = float(p1[global_top].sum())
        first = consulted_indices[int(np.argmax(np.asarray(local_scores, dtype=np.float64)))]
        out.update(
            consulted_count=len(consulted_indices),
            distinct_scores=distinct_score_count(local_scores, tie_tolerance),
            top_tie_count=len(local_top),
            top_set_base_mass=m0, top_set_final_mass=m1, top_set_mass_change=m1 - m0,
            adopted_top_set=None if selected_index is None else bool(selected_index in global_top),
            adopted_first_index_top=None if selected_index is None else bool(selected_index == first),
        )
    return AdviceInfluence(**out)
