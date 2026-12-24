"""Evaluation-time overrides consumed by ``RolloutCollector._decide()``.

Every field defaults to exactly today's behavior. ``RolloutCollector`` only
looks at this dataclass when explicitly given one (``overrides=...``);
``marla.learning.trainer`` never constructs or passes one, so the training
path is unaffected by this module's existence. See
``research/aamas2027/AUDIT.md`` section 4 and the plan's "Architecture"
section for the reasoning behind each field.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from marla.evaluation.consultation_strategy import StrategySpec

QueryMode = Literal["learned", "never", "always", "predefined"]
AdviceApplication = Literal["apply", "ignore"]
ActionSelection = Literal["policy", "plan_maker_argmax"]
AdviceTransformation = Literal["identity", "shuffled", "reversed"]


@dataclass(frozen=True)
class EvaluationOverrides:
    """One evaluation condition's deviation from MARLA_FULL's learned behavior.

    Every override acts on CONTINUE decisions only: the stop head's
    FINISH-vs-CONTINUE decision always stays the policy's own, and a FINISH
    decision never queries or consults (see
    ``marla.learning.rollout.RolloutCollector._decide``).

    ``query_mode``:
      - ``"learned"`` -- unchanged: threshold the query gate's own output at
        >= 0.5 (deterministic eval already does this with no overrides at
        all; spelled out here so every ablation's ``query_mode`` is
        self-documenting).
      - ``"never"`` -- force ``sampled_query = False``; ``consult_fn`` is
        never called. (NO_QUERY.)
      - ``"always"`` -- force ``sampled_query = True``; ``consult_fn`` is
        called on every CONTINUE decision. (ALWAYS_QUERY, and
        PLAN_MAKER_ONLY via ``action_selection``.)
      In every case the gate's own ``query_probability`` is still computed
      and recorded, for comparison -- only the *sampling* decision is
      overridden.

    ``beta_override``:
      When not ``None`` and a query happened and Plan Maker advice was
      accepted (``normalized_advice is not None``), replaces the trust
      head's learned ``beta`` with this fixed value before recomputing
      ``final_logits``. A no-op whenever advice wasn't obtained -- you
      cannot force trust in advice that doesn't exist, and that is the
      scientifically correct behavior for this override, not a gap.
      (BETA_ZERO: 0.0. BETA_ONE: 1.0.)

    ``action_selection``:
      - ``"policy"`` -- unchanged: sample/argmax over ``final_logits``.
      - ``"plan_maker_argmax"`` -- ignore the policy's ordinary-action
        distribution; select ``argmax`` over the (validated) Plan Maker score
        vector. On ``schema_rejected``, falls back to a fixed, seeded
        uniform-random ordinary-action choice (``fallback_rng_seed``) --
        documented as exactly that, a fallback rule, never a re-use of any
        learned policy output, which would contradict "no learned RL
        action choice." (PLAN_MAKER_ONLY.)

    ``advice_transformation``:
      ``"identity"`` is the only mode implemented in this phase.
      ``"shuffled"``/``"reversed"`` are reserved for the postponed
      SHUFFLED_ADVICE/REVERSED_ADVICE ablations (see AUDIT.md) and raise
      ``NotImplementedError`` if selected, so the surface exists without
      pretending the behavior does.
    """

    query_mode: QueryMode = "learned"
    beta_override: float | None = None
    action_selection: ActionSelection = "policy"
    advice_transformation: AdviceTransformation = "identity"
    fallback_rng_seed: int = 0
    # --- IJCAI experimental controls (all default to the behavior above) ---
    # query_mode "predefined": consult according to this non-learned strategy
    # (marla.evaluation.consultation_strategy) instead of the Query Gate.
    query_strategy: StrategySpec | None = None
    # False: the Query Gate is never evaluated (inference-only assistance of a
    # checkpoint that has no trained gate); query_probability is recorded as
    # None. Requires a forced or predefined query_mode.
    gate_available: bool = True
    # Fixed trust beta used INSTEAD of the trust head (which is then never
    # evaluated) -- unlike beta_override, which recombines after the head ran.
    fixed_trust: float | None = None
    # "ignore": consult (cost, latency, budget, recorded advice) but leave the
    # action distribution at the base policy -- a consultation side-effect
    # diagnostic.
    advice_application: AdviceApplication = "apply"
    # Per-episode consultation allowance in GPU-seconds (None = unrestricted).
    consultation_allowance_gpu_seconds: float | None = None
    # Seed of the predefined strategy's consultation stream (common random
    # numbers across paired conditions); None = the run's experiment.seed.
    consultation_sampling_seed: int | None = None

    def __post_init__(self) -> None:
        if (self.query_mode == "predefined") != (self.query_strategy is not None):
            raise ValueError("query_mode 'predefined' and query_strategy must be given together")
        if not self.gate_available and self.query_mode == "learned":
            raise ValueError("gate_available=False needs query_mode never/always/predefined")
        if self.fixed_trust is not None:
            if self.beta_override is not None:
                raise ValueError("fixed_trust and beta_override are mutually exclusive")
            if not 0.0 <= self.fixed_trust <= 1.0:
                raise ValueError("fixed_trust must be in [0, 1]")
        if self.consultation_allowance_gpu_seconds is not None and self.consultation_allowance_gpu_seconds < 0:
            raise ValueError("consultation_allowance_gpu_seconds must be >= 0")
        if (self.query_strategy is not None and self.query_strategy.until_budget_exhausted
                and self.consultation_allowance_gpu_seconds is None):
            raise ValueError("an early strategy that runs until budget exhaustion needs a consultation allowance")
        if self.advice_transformation != "identity":
            raise NotImplementedError(
                f"advice_transformation={self.advice_transformation!r} is not implemented in this "
                "phase (see research/aamas2027/AUDIT.md) -- only 'identity' is supported."
            )


# The five Phase-4-equivalent ablations actually implemented in this phase,
# named to match research/aamas2027/manifest.yaml's `condition` values.
NORMAL = EvaluationOverrides()
NO_QUERY = EvaluationOverrides(query_mode="never")
ALWAYS_QUERY = EvaluationOverrides(query_mode="always")
BETA_ZERO = EvaluationOverrides(beta_override=0.0)
BETA_ONE = EvaluationOverrides(beta_override=1.0)
PLAN_MAKER_ONLY = EvaluationOverrides(query_mode="always", action_selection="plan_maker_argmax")
