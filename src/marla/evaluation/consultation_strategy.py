"""Predefined (non-learned) consultation strategies and the consultation
resource budget, for evaluation-only experimental controls.

A strategy decides, on a CONTINUE decision of an assisted evaluation,
whether to consult the Plan Maker, *instead of* the learned Query Gate. It
never trains, never reads simulator ground truth and never looks at the
Plan Maker's answer before deciding.

Strategies (every numerical parameter is required -- there are no defaults
for unresolved scientific parameters):

``random``      consult with fixed probability ``probability``
                (``q ~ Bernoulli(p)``); a budget-matched reference sets ``p``
                from a reference rate measured on *validation* data and records
                where it came from (``probability_source``).
``early``       consult on the first ``first_decisions`` CONTINUE decisions of
                each episode (temporal-allocation reference).
``entropy``     uncertainty reference on the pre-advice conditional
                ordinary-action entropy ``H0`` (the Query Gate's own input) with
                ``Hn = H0 / ln N`` (``N`` ordinary actions; ``Hn = 0`` when
                ``N == 1``): ``rule: direct`` consults with probability ``Hn``;
                ``rule: threshold`` consults iff ``Hn >= threshold``.

Randomness: a strategy's draws come from its own stream, separate from the
stop/query/action streams of :mod:`marla.evaluation.sampling`::

    key = "marla-consultation|{sampling_seed}|{eval_seed}|consultation"
    seed = first 8 bytes (little endian) of sha256(key)  ->  numpy PCG64

so paired conditions that share ``sampling_seed`` and the evaluation seed see
the same uniform sequence (common random numbers), and the predefined
strategy draws even in GREEDY evaluation (a greedy policy with a randomized
reference strategy is still reproducible). ``early``/``entropy threshold``
consume no draws.

Budget (:class:`ConsultationBudget`): an optional per-episode allowance in
*GPU-seconds* charged with each consultation's recorded latency (see the
accounting rules in :mod:`marla.metrics.resource_accounting`). A consultation
is admitted only while ``remaining > 0``; the last admitted request may
overshoot and the overshoot is recorded. No pacing, no forced spending, no
dependence on test outcomes.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

CONSULTATION_RNG_SCHEME = "marla-consultation-rng-v1:sha256(sampling_seed|eval_seed|consultation)->pcg64"
StrategyKind = Literal["random", "early", "entropy"]


def consultation_stream_seed(sampling_seed: int, eval_seed: int) -> int:
    key = f"marla-consultation|{int(sampling_seed)}|{int(eval_seed)}|consultation"
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")


@dataclass(frozen=True)
class StrategySpec:
    kind: StrategyKind
    probability: float | None = None
    probability_source: str | None = None
    first_decisions: int | None = None
    rule: Literal["direct", "threshold"] | None = None
    threshold: float | None = None

    def __post_init__(self) -> None:
        if self.kind == "random":
            if self.probability is None or not 0.0 <= self.probability <= 1.0:
                raise ValueError("random strategy needs probability in [0, 1] (no default)")
        elif self.kind == "early":
            if self.first_decisions is None or self.first_decisions < 0:
                raise ValueError("early strategy needs first_decisions >= 0 (no default)")
        elif self.kind == "entropy":
            if self.rule not in ("direct", "threshold"):
                raise ValueError("entropy strategy needs rule: direct | threshold")
            if self.rule == "threshold" and (self.threshold is None or not 0.0 <= self.threshold <= 1.0):
                raise ValueError("entropy threshold rule needs threshold in [0, 1] (no default)")
        else:
            raise ValueError(f"unknown consultation strategy {self.kind!r}")

    def describe(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class ConsultationStrategy:
    spec: StrategySpec
    sampling_seed: int
    draws: int = 0
    _rng: np.random.Generator | None = field(default=None, repr=False)
    _continue_decisions: int = 0

    def start_episode(self, eval_seed: int) -> None:
        self._rng = np.random.default_rng(consultation_stream_seed(self.sampling_seed, eval_seed))
        self._continue_decisions = 0

    def _uniform(self) -> float:
        if self._rng is None:
            raise RuntimeError("ConsultationStrategy used before start_episode()")
        self.draws += 1
        return float(self._rng.random())

    def probability(self, base_entropy: float, ordinary_action_count: int) -> float:
        """The strategy's consultation probability for this decision (1/0 for
        deterministic rules), recorded next to the decision."""
        spec = self.spec
        if spec.kind == "random":
            return float(spec.probability)
        if spec.kind == "early":
            return 1.0 if self._continue_decisions < spec.first_decisions else 0.0
        hn = 0.0 if ordinary_action_count <= 1 else base_entropy / math.log(ordinary_action_count)
        hn = min(max(hn, 0.0), 1.0)
        if spec.rule == "direct":
            return hn
        return 1.0 if hn >= spec.threshold else 0.0

    def decide(self, base_entropy: float, ordinary_action_count: int) -> tuple[bool, float]:
        """``(consult, probability)`` for one CONTINUE decision. Exactly one
        uniform draw for stochastic rules (random, entropy direct), none
        otherwise -- independent of the outcome, so draw counts are
        identical across conditions sharing the stream."""
        p = self.probability(base_entropy, ordinary_action_count)
        self._continue_decisions += 1
        if self.spec.kind == "random" or (self.spec.kind == "entropy" and self.spec.rule == "direct"):
            return self._uniform() < p, p
        return p >= 1.0, p


@dataclass
class ConsultationBudget:
    """Per-episode consultation allowance in GPU-seconds (see module docstring).

    ``allowance_gpu_seconds=None`` is the unrestricted regime (nothing is
    refused; consumption is still recorded)."""

    allowance_gpu_seconds: float | None
    consumed: float = 0.0
    exhausted_at_step: int | None = None
    refused: int = 0
    admitted: int = 0

    def __post_init__(self) -> None:
        if self.allowance_gpu_seconds is not None and self.allowance_gpu_seconds < 0:
            raise ValueError("allowance_gpu_seconds must be >= 0")

    def reset(self) -> None:
        self.consumed = 0.0
        self.exhausted_at_step = None
        self.refused = 0
        self.admitted = 0

    @property
    def remaining(self) -> float | None:
        if self.allowance_gpu_seconds is None:
            return None
        return self.allowance_gpu_seconds - self.consumed

    def admits(self, step: int) -> bool:
        if self.allowance_gpu_seconds is None or self.remaining > 0:
            return True
        self.refused += 1
        if self.exhausted_at_step is None:
            self.exhausted_at_step = step
        return False

    def charge(self, gpu_seconds: float, step: int) -> None:
        self.admitted += 1
        self.consumed += max(0.0, float(gpu_seconds))
        if self.allowance_gpu_seconds is not None and self.remaining <= 0 and self.exhausted_at_step is None:
            self.exhausted_at_step = step

    @property
    def overshoot(self) -> float:
        if self.allowance_gpu_seconds is None:
            return 0.0
        return max(0.0, self.consumed - self.allowance_gpu_seconds)

    def summary(self) -> dict:
        return {
            "budget_allowance_gpu_seconds": self.allowance_gpu_seconds,
            "budget_consumed_gpu_seconds": self.consumed,
            "budget_remaining_gpu_seconds": self.remaining,
            "budget_exhausted": self.exhausted_at_step is not None,
            "budget_exhausted_at_step": self.exhausted_at_step,
            "budget_refused_consultations": self.refused,
            "budget_overshoot_gpu_seconds": self.overshoot,
        }
