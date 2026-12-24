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

from marla.evaluation.overrides import EvaluationOverrides

# v2 (2026-12-23): r_{t-1} is the environment reward in every condition
# (policy.recurrent.previous_reward_input: environment); condition B is
# calibrated as p_B,d = min(1, B / C_hat_d) on independent baseline validation
# trajectories (marla.campaign.calibration); the Plan Maker is Qwen3.5-9B.
# v3 (2026-12-24, final preparation): 12,288-token static KV cache, matched
# constant-rate continuation PPO schedule (B1/F1), frozen 90 GPU-s allowance,
# request-size-latency calibration of B, early control = until budget exhausted.
# v4 (2026-12-24, protocol amendment, Reduced 3): the scientific campaign is
# restricted to Medium, Hard and Very Hard (ACTIVE_DIFFICULTIES) with 40 test
# episodes per cell, for computational and deadline reasons only (no campaign
# outcome existed). Everything else -- conditions, comparisons, controls,
# architecture, model, cache, PPO schedule, allowance, calibration -- is the v3
# protocol unchanged. The v3 campaigns stay reproducible under their own
# version (marla.campaign.planner.campaign_protocol_version).
IJCAI_RESEARCH_CONFIG_VERSION = "ijcai-v4"
PREVIOUS_RESEARCH_CONFIG_VERSIONS = ("ijcai-v2", "ijcai-v3")
LN2 = math.log(2.0)
CONDITION_B_TRUST = 0.5
# Principal Plan Maker of the IJCAI campaign (2026-12-23 decision; departs from
# the historical offline eligibility rule, which selected Qwen3.8-27B -- see
# docs/ijcai_protocol.rst). Qwen3.8-27B is kept as a historical reference only.
PLAN_MAKER_MODEL = "Qwen/Qwen3.5-9B"
PLAN_MAKER_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
# Static KV-cache capacity of the IJCAI Plan Maker (2026-12-24 decision, verified
# by research/ijcai/cache_and_ppo_optimization_audit: the largest benchmark
# request needs 11,812 tokens of input + reserved output; at 8,192 requests of
# about 85+ candidates fell back to the ~5x slower dynamic cache). IJCAI
# configurations only -- the general StaticKVCacheConfig default stays 8,192.
PLAN_MAKER_STATIC_KV_CACHE_LEN = 12288

# Training seed streams are finite and certified; a stream running out stops the
# job with an error (no silent recycling, no fallback to unrestricted seeds).
TRAINING_SEED_EXHAUSTION_POLICY = "error"

# Matched PPO schedule of BOTH continuations (independent and assisted) of every
# replicate (2026-12-24 decision B1/F1, research/ijcai/cache_and_ppo_optimization_audit):
# 4,096 transitions in 4 rollouts of 1,024 (4 envs x 256 steps), 4 epochs over
# each rollout in minibatches of 4 sequences x 64 steps -> 4 minibatches per
# epoch, 16 optimizer steps per update, 64 in total, at the constant learning
# rate 3e-4 (sample reuse 4). Pretraining keeps the template's own schedule
# (minibatch_sequences 8, linear decay to 0). No per-component learning rates,
# no new losses, gradient clipping unchanged.
CONTINUATION_PPO_SCHEDULE = {
    "total_environment_steps": 4096,
    "steps_per_env": 256,
    "num_envs": 4,
    "transitions_per_rollout": 1024,
    "updates": 4,
    "epochs": 4,
    "sequence_length": 64,
    "minibatch_sequences": 4,
    "minibatches_per_epoch": 4,
    "optimizer_steps_per_update": 16,
    "optimizer_steps": 64,
    "learning_rate": 3e-4,
    "scheduler": "constant",
    "sample_reuse": 4,
}

# Consultation allowance per episode, GPU-seconds (2026-12-24 decision): the same
# B in every consultation-enabled evaluation condition and control and at every
# difficulty; a soft ceiling (a consultation that started while budget
# remained completes, none starts after exhaustion, overruns are recorded);
# cache replays are charged their logical uncached cost. No pacing for D; the
# allowance never applies to assisted training.
RESOURCE_ALLOWANCE_GPU_SECONDS_PER_EPISODE = 90.0

RESEARCH_QUESTIONS = {
    "RQ1": "How does LLM assistance during training and inference affect the performance and autonomy of "
           "reinforcement learning agents in partially observable environments?",
    "RQ2": "Can reinforcement learning agents learn when to request LLM assistance and how much to rely on its "
           "recommendations?",
    "RQ3": "How does environmental complexity influence the effectiveness and computational cost of LLM-assisted "
           "reinforcement learning?",
}

# The four certified benchmark families (src/marla/scenarios/benchmark). Their
# order also derives the per-difficulty experiment seeds of the planner, so it
# never changes.
DIFFICULTIES = ("easy", "medium", "hard", "very_hard")
# Families of each protocol's scientific campaign. ijcai-v4 drops Easy for
# computational reasons; Easy stays a certified historical/diagnostic family.
PROTOCOL_DIFFICULTIES = {
    "ijcai-v3": DIFFICULTIES,
    "ijcai-v4": ("medium", "hard", "very_hard"),
}
ACTIVE_DIFFICULTIES = PROTOCOL_DIFFICULTIES[IJCAI_RESEARCH_CONFIG_VERSION]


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
    # r_{t-1} fed to the GRU: the environment (NASimEmu + FINISH) reward, never
    # the consultation cost; the PPO objective still subtracts the cost.
    "previous_reward_observation": "environment reward",
    "plan_maker_model": f"{PLAN_MAKER_MODEL}@{PLAN_MAKER_REVISION}",
    "plan_maker_static_kv_cache_tokens": PLAN_MAKER_STATIC_KV_CACHE_LEN,
    "condition_B_probability": "p_B,d = min(1, B / C_hat_d), C_hat_d on independent baseline validation trajectories",
    "condition_B_calibration_method": "request_size_latency_model: C_hat_d = (1/E_d) sum_e sum_t L_hat(K_e,t)",
    "consultation_allowance_gpu_seconds_per_episode": RESOURCE_ALLOWANCE_GPU_SECONDS_PER_EPISODE,
    "finish_reward": "+5 / -2 - 3 M/N",
    "consultation_cost": 0.10,
    "continuation_ppo_schedule": "B1/F1: 4 updates x 4 epochs x 4 minibatches = 64 optimizer steps, constant LR 3e-4",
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
    if p.recurrent.previous_reward_input != "environment":
        problems.append("policy.recurrent.previous_reward_input must be environment")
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
        models = [a.model for a in config.agents if a.role == "plan_maker"]
        if not models:
            problems.append("an assisted IJCAI configuration needs a Plan Maker agent")
        for m in models:
            if m.name != PLAN_MAKER_MODEL or m.revision != PLAN_MAKER_REVISION:
                problems.append(f"Plan Maker must be {PLAN_MAKER_MODEL}@{PLAN_MAKER_REVISION} (got {m.name}@{m.revision})")
            if not m.static_kv_cache.enabled or m.static_kv_cache.max_cache_len != PLAN_MAKER_STATIC_KV_CACHE_LEN:
                problems.append(
                    f"Plan Maker static KV cache must be enabled with max_cache_len {PLAN_MAKER_STATIC_KV_CACHE_LEN} "
                    f"(got enabled={m.static_kv_cache.enabled}, max_cache_len={m.static_kv_cache.max_cache_len})"
                )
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
        # Condition B: Bernoulli(p_B,d), p_B,d = min(1, B / C_hat_d). The formula is
        # frozen; the per-difficulty records (marla.campaign.calibration) are
        # pending until independent baseline validation measurements exist.
        # Never D's consultation rate, never the Stage-7 rate.
        "condition_b_calibration_records": PENDING,
        "condition_b_calibration_method": "request_size_latency_model",  # decided 2026-12-24
        # Decided 2026-12-24: no cutoff -- the early control consults on every
        # eligible decision until the allowance is exhausted.
        "early_reference_first_decisions": "none (until budget exhausted)",
        "entropy_reference_rule": PENDING,                  # direct | threshold
        "entropy_reference_threshold": PENDING,
        "resource_allowance_gpu_seconds_per_episode": RESOURCE_ALLOWANCE_GPU_SECONDS_PER_EPISODE,  # decided 2026-12-24
        "resource_sensitivity_levels_gpu_seconds": PENDING,
        "safety_ceiling_hours_per_evaluation_job": PENDING,
        "pretraining_steps": PENDING,
        "continuation_steps": CONTINUATION_PPO_SCHEDULE["total_environment_steps"],  # decided 2026-12-24
        "replicates": PENDING,
        "test_episodes": PENDING,
        "validation_episodes": PENDING,
        "greedy_threshold_grid": PENDING,
        # Decided 2026-12-24: training streams 0-2 of every family were extended
        # to the conservative P1+ requirement (marla scenario benchmark-seeds
        # --extend-train), so exhaustion is an error -- never silent recycling.
        "training_seed_exhaustion_policy": TRAINING_SEED_EXHAUSTION_POLICY,
        # Decided 2026-12-24 (8,192 overflowed for large consulted subnets).
        "static_kv_cache_max_len": PLAN_MAKER_STATIC_KV_CACHE_LEN,
    })

    def resolve(self, name: str):
        value = self.values[name]
        if value == PENDING:
            raise PendingDecisionError(f"experimental parameter {name!r} has not been decided")
        return value

    def pending(self) -> list[str]:
        return sorted(k for k, v in self.values.items() if v == PENDING)


# Kept for the historical planning tools; equal to the frozen allowance since 2026-12-24.
ILLUSTRATIVE_ALLOWANCE_GPU_SECONDS = RESOURCE_ALLOWANCE_GPU_SECONDS_PER_EPISODE


def evaluation_overrides(condition: str, *, b_calibration=None, regime: str = "constrained",
                         allowance_gpu_seconds: float | None = RESOURCE_ALLOWANCE_GPU_SECONDS_PER_EPISODE,
                         consultation_sampling_seed: int | None = None) -> EvaluationOverrides | None:
    """The :class:`EvaluationOverrides` of a principal condition.

    ``b_calibration``: condition B's validated
    :class:`marla.campaign.calibration.CalibrationRecord` for the difficulty
    (required for B; there is no default probability -- a missing record raises
    :class:`PendingDecisionError`). In the constrained regime B and D both get
    the frozen allowance (``allowance_gpu_seconds``, default 90 GPU-s per
    episode; B's record must have been calibrated for the same value);
    ``regime="unrestricted"`` removes the ceiling (B keeps its calibrated
    probability). D is never paced: its learned gate decides, the allowance
    only refuses requests once exhausted."""
    if regime not in ("constrained", "unrestricted"):
        raise ValueError(f"unknown regime {regime!r}")
    if condition == "baseline":
        return None
    if condition == "assisted_autonomous":
        return EvaluationOverrides(query_mode="never")
    if condition == "inference_assistance":
        from marla.campaign.calibration import condition_b_overrides

        if b_calibration is None:
            raise PendingDecisionError("condition B needs its calibration record (p_B,d = min(1, B / C_hat_d))")
        if regime == "constrained" and (allowance_gpu_seconds is None or not math.isclose(
                allowance_gpu_seconds, b_calibration.allowance_gpu_seconds)):
            raise ValueError("condition B's allowance must be the one its probability was calibrated for")
        return condition_b_overrides(b_calibration, regime=regime,
                                     consultation_sampling_seed=consultation_sampling_seed)
    if condition == "assisted_full":
        if regime == "unrestricted":
            return EvaluationOverrides()
        if allowance_gpu_seconds is None:
            raise ValueError("condition D in the constrained regime needs the consultation allowance")
        return EvaluationOverrides(consultation_allowance_gpu_seconds=allowance_gpu_seconds)
    raise ValueError(f"unknown condition {condition!r}")


# Secondary controls (assisted checkpoints unless stated); principal=False.
CONTROLS = {
    "no_consultation": {"query_mode": "never", "experiment": "EXP2-adaptive", "rq": ("RQ2",)},
    "learned_consultation": {"query_mode": "learned", "experiment": "EXP2-adaptive", "rq": ("RQ2",)},
    "random_reference": {"query_mode": "predefined", "strategy": "random", "experiment": "EXP2-adaptive",
                         "rq": ("RQ2",)},
    # Consult on every eligible decision until the allowance is exhausted (no
    # probability, threshold or cutoff of its own).
    "early_reference": {"query_mode": "predefined", "strategy": "early", "until": "budget_exhausted",
                        "experiment": "EXP2-adaptive", "rq": ("RQ2",)},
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
        "previous_versions": list(PREVIOUS_RESEARCH_CONFIG_VERSIONS),
        "difficulties": list(ACTIVE_DIFFICULTIES),
        "benchmark_families": list(DIFFICULTIES),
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
