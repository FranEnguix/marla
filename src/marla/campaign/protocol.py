"""The frozen IJCAI experimental protocol (version ``IJCAI_RESEARCH_CONFIG_VERSION``).

Research questions, the four principal conditions and their checkpoint
relationships, the five scientific comparisons, the frozen architecture
decisions, the experimental controls and the registry of numerical
parameters that are still undecided. Nothing here runs anything; the
campaign planner and the analysis read it.

Conditions (descriptive identifier, concise label):

=====================  ===  ===================  ==========  ==============  ===========  ==============
identifier             id   additional training  LLM (eval)  consultation    trust        advice scale
=====================  ===  ===================  ==========  ==============  ===========  ==============
baseline               A    independent          no          disabled        --           --
inference_assistance   B    independent          yes         predefined      fixed 0.5    fixed ln 2
assisted_autonomous    C    assisted             no          disabled        --           --
assisted_full          D    assisted             yes         learned         learned      fixed ln 2
=====================  ===  ===================  ==========  ==============  ===========  ==============

A and B evaluate the *same* independent continuation checkpoint; C and D
the *same* assisted continuation checkpoint; both continuations of a
replicate start from the same independently pretrained parent; different
replicates have different parents. Evaluation never updates parameters and
never writes the source checkpoint.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Literal

from marla.evaluation.consultation_strategy import StrategySpec
from marla.evaluation.overrides import EvaluationOverrides

IJCAI_RESEARCH_CONFIG_VERSION = "ijcai-v1"
LN2 = math.log(2.0)
CONDITION_B_TRUST = 0.5

RESEARCH_QUESTIONS = {
    "RQ1": "How does LLM assistance during training and inference affect the performance and autonomy of "
           "reinforcement learning agents in partially observable environments?",
    "RQ2": "Can reinforcement learning agents learn when to request LLM assistance and how much to rely on its "
           "recommendations?",
    "RQ3": "How does environmental complexity influence the effectiveness and computational cost of LLM-assisted "
           "reinforcement learning?",
}

DIFFICULTIES = ("easy", "medium", "hard", "very_hard")


@dataclass(frozen=True)
class Condition:
    identifier: str
    label: str
    training: Literal["independent", "assisted"]
    llm_at_evaluation: bool
    consultation: Literal["disabled", "predefined", "learned"]
    trust: str
    advice_scale: str
    research_questions: tuple[str, ...]


CONDITIONS = {
    c.identifier: c for c in (
        Condition("baseline", "A", "independent", False, "disabled", "-", "-", ("RQ1", "RQ3")),
        Condition("inference_assistance", "B", "independent", True, "predefined", "fixed 0.5", "fixed ln 2",
                  ("RQ1", "RQ2", "RQ3")),
        Condition("assisted_autonomous", "C", "assisted", False, "disabled", "-", "-", ("RQ1", "RQ3")),
        Condition("assisted_full", "D", "assisted", True, "learned", "learned", "fixed ln 2", ("RQ1", "RQ2", "RQ3")),
    )
}

COMPARISONS = (
    ("baseline", "inference_assistance", "Immediate effectiveness of inference-time assistance", ("RQ1", "RQ3")),
    ("baseline", "assisted_autonomous", "Persistent effects of assisted training on autonomous performance", ("RQ1",)),
    ("assisted_autonomous", "assisted_full", "Continued benefit of external assistance", ("RQ1", "RQ2")),
    ("inference_assistance", "assisted_full",
     "Predefined versus learned collaboration (complete strategies; does NOT isolate the Query Gate: checkpoint, "
     "query rule and trust all differ)", ("RQ2",)),
    ("baseline", "assisted_full", "Overall effectiveness and computational justification", ("RQ1", "RQ3")),
)

# Frozen architecture decisions for every IJCAI configuration (checked by
# check_research_config against a loaded Config).
DESIGN_DECISIONS = {
    "recurrent_ppo": True,
    "dedicated_finish_head": True,
    "completion_predictor": True,
    "exploration_aware_stopping_features": True,
    "rl_host_action_history": True,
    "plan_maker_chronological_history": False,
    "plan_maker_subnet_scan_status": True,
    "subnet_discouragement": False,
    "hierarchical_subnet_selection": False,
    "privileged_stop_supervision": False,
    "learned_trust_assisted_training_and_D": True,
    "advice_scale": "fixed ln 2",
    "condition_B_trust": CONDITION_B_TRUST,
    "previous_consultation_indicator_in_gru": False,
    "finish_reward": "+5 / -2 - 3 M/N",
    "consultation_cost": 0.10,
}


def check_research_config(config) -> list[str]:
    """Deviations of a loaded :class:`marla.config.models.Config` from the frozen decisions (empty = compliant)."""
    problems = []
    p = config.policy
    if p.algorithm != "recurrent_ppo":
        problems.append("policy.algorithm must be recurrent_ppo")
    if not p.completion_predictor.enabled:
        problems.append("completion predictor must be enabled")
    if not p.stop_head.exploration_features.enabled:
        problems.append("exploration-aware stop features must be enabled")
    if p.stop_head.supervision.enabled:
        problems.append("privileged stop supervision must be disabled")
    if not p.action_history.enabled:
        problems.append("RL host-action history must be enabled")
    if p.recurrent.previous_query_input:
        problems.append("policy.recurrent.previous_query_input must be false")
    if p.advice_scale.mode != "fixed" or not math.isclose(p.advice_scale.value or 0.0, LN2, rel_tol=0, abs_tol=1e-12):
        problems.append("policy.advice_scale must be fixed at ln 2")
    o = config.objective
    if (o.successful_finish_reward, o.premature_finish_base_reward,
            o.premature_finish_missing_fraction_coefficient) != (5.0, -2.0, -3.0):
        problems.append("FINISH reward must be +5 / -2 - 3 M/N")
    if config.environment.seed_collection is None:
        problems.append("environment.seed_collection must name a frozen benchmark collection")
    if config.metrics.eval_episodes != 0:
        problems.append("periodic in-training evaluation must be off (metrics.eval_episodes: 0)")
    if config.consultation.mode == "learned":
        c = config.consultation
        if c.action_history.enabled:
            problems.append("Plan Maker chronological history must be disabled")
        if not c.subnet_scan_status.enabled:
            problems.append("Plan Maker subnet scan status must be enabled")
        if c.subnet_discouragement.enabled:
            problems.append("subnet discouragement must be disabled")
        if not math.isclose(c.cost, 0.10):
            problems.append("consultation cost must stay 0.10")
    return problems


# ---------------------------------------------------------------------------
# Experimental controls and unresolved parameters
# ---------------------------------------------------------------------------

PENDING = "pending"


class PendingDecisionError(RuntimeError):
    """A plan uses a numerical parameter that has not been decided yet."""


@dataclass
class DecisionRegistry:
    """Numerical experimental parameters. ``PENDING`` until decided; the
    planner can lay out jobs that depend on pending values, but
    :func:`resolve` refuses to hand one out (so no job can be built from an
    arbitrary default)."""

    values: dict = field(default_factory=lambda: {
        # Condition B's primary predefined reference: Bernoulli(p) consultation.
        "condition_b_random_probability": PENDING,
        "condition_b_random_probability_source": PENDING,   # e.g. "D validation consultation rate"
        "early_reference_first_decisions": PENDING,
        "entropy_reference_rule": PENDING,                  # direct | threshold
        "entropy_reference_threshold": PENDING,
        "resource_allowance_gpu_seconds_per_episode": PENDING,  # 90 = illustrative planning value only
        "resource_sensitivity_levels_gpu_seconds": PENDING,
        "safety_ceiling_hours_per_evaluation_job": PENDING,
        "pretraining_steps": PENDING,
        "continuation_steps": PENDING,
        "replicates": PENDING,
        "test_episodes": PENDING,
        "validation_episodes": PENDING,
        "greedy_threshold_grid": PENDING,
        # Training seed pools hold 200 certified realizations per stream; budgets
        # above that need either extension (new certification run) or an
        # explicit decision to cycle (on_exhaustion: cycle).
        "training_seed_exhaustion_policy": PENDING,
        "static_kv_cache_max_len": PENDING,  # 8192 overflows for large consulted subnets (Hard/Very Hard)
    })

    def resolve(self, name: str):
        value = self.values[name]
        if value == PENDING:
            raise PendingDecisionError(f"experimental parameter {name!r} has not been decided")
        return value

    def pending(self) -> list[str]:
        return sorted(k for k, v in self.values.items() if v == PENDING)


ILLUSTRATIVE_ALLOWANCE_GPU_SECONDS = 90.0  # planning illustration only, never a frozen parameter


def evaluation_overrides(condition: str, *, b_strategy: StrategySpec | None = None,
                         allowance_gpu_seconds: float | None = None,
                         consultation_sampling_seed: int | None = None) -> EvaluationOverrides | None:
    """The :class:`EvaluationOverrides` of a principal condition.

    ``b_strategy``: condition B's predefined strategy (required for B; no
    default -- its parameters are pending decisions). ``allowance_gpu_seconds``
    applies to B and D only (identical for both in the constrained regime)."""
    if condition == "baseline":
        return None
    if condition == "assisted_autonomous":
        return EvaluationOverrides(query_mode="never")
    if condition == "inference_assistance":
        if b_strategy is None:
            raise PendingDecisionError("condition B needs its predefined consultation strategy")
        return EvaluationOverrides(
            query_mode="predefined", query_strategy=b_strategy, gate_available=False,
            fixed_trust=CONDITION_B_TRUST, consultation_allowance_gpu_seconds=allowance_gpu_seconds,
            consultation_sampling_seed=consultation_sampling_seed,
        )
    if condition == "assisted_full":
        if allowance_gpu_seconds is None:
            return None
        return EvaluationOverrides(consultation_allowance_gpu_seconds=allowance_gpu_seconds)
    raise ValueError(f"unknown condition {condition!r}")


# Secondary controls (assisted checkpoints unless stated); principal=False.
CONTROLS = {
    "no_consultation": {"query_mode": "never", "experiment": "EXP2-adaptive", "rq": ("RQ2",)},
    "learned_consultation": {"query_mode": "learned", "experiment": "EXP2-adaptive", "rq": ("RQ2",)},
    "random_reference": {"query_mode": "predefined", "strategy": "random", "experiment": "EXP2-adaptive",
                         "rq": ("RQ2",)},
    "early_reference": {"query_mode": "predefined", "strategy": "early", "experiment": "EXP2-adaptive",
                        "rq": ("RQ2",)},
    "entropy_reference": {"query_mode": "predefined", "strategy": "entropy", "experiment": "EXP2-adaptive",
                          "rq": ("RQ2",)},
    "fixed_trust_0.5": {"query_mode": "learned", "fixed_trust": 0.5, "experiment": "EXP2-trust", "rq": ("RQ2",)},
    "advice_ignored": {"query_mode": "learned", "advice_application": "ignore", "experiment": "diagnostic",
                       "rq": ("RQ2", "RQ3")},
    "B-Low": {"condition": "inference_assistance", "fixed_trust": 0.25, "experiment": "EXP4-trust-sensitivity",
              "rq": ("RQ2",)},
    "B-Mid": {"condition": "inference_assistance", "fixed_trust": 0.50, "experiment": "EXP4-trust-sensitivity",
              "rq": ("RQ2",)},
    "B-High": {"condition": "inference_assistance", "fixed_trust": 0.75, "experiment": "EXP4-trust-sensitivity",
               "rq": ("RQ2",)},
}


def protocol_summary() -> dict:
    return {
        "version": IJCAI_RESEARCH_CONFIG_VERSION,
        "research_questions": RESEARCH_QUESTIONS,
        "conditions": {k: asdict(v) for k, v in CONDITIONS.items()},
        "comparisons": [
            {"a": a, "b": b, "interpretation": text, "research_questions": list(rq)} for a, b, text, rq in COMPARISONS
        ],
        "design_decisions": DESIGN_DECISIONS,
        "controls": CONTROLS,
        "principal_evaluation_mode": "STOCHASTIC_POLICY",
        "secondary_evaluation_modes": ["GREEDY@0.5", "GREEDY@validation-calibrated threshold"],
    }
