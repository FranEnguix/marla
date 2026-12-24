"""P1+ controls on Medium and Hard: random consultation (B's calibrated p, learned trust),
early consultation (every eligible decision until the allowance is exhausted, learned
trust) and fixed trust 0.5 (learned gate) -- all on D's assisted checkpoint with the same
allowance, candidates, seeds and stream, each changing only its intended factor."""

from __future__ import annotations

import pytest

from marla.campaign.job_configs import evaluation_spec, overrides_from_spec, resolve_condition_b
from marla.campaign.planner import build_plan, package_spec
from marla.campaign.protocol import RESOURCE_ALLOWANCE_GPU_SECONDS_PER_EPISODE, evaluation_overrides
from marla.evaluation.consultation_strategy import ConsultationBudget, ConsultationStrategy, StrategySpec
from marla.evaluation.overrides import EvaluationOverrides
from tests.support.ijcai_synthetic import synthetic_calibration_record

CONTROLS = ("random_reference", "early_reference", "fixed_trust_0.5")


def _specs():
    spec = package_spec("P1+", name="t", replicates=1, test_episodes=50, validation_episodes=20,
                        pretraining_steps=65536, continuation_steps=4096)
    jobs = build_plan(spec)
    by_id = {j.job_id: j for j in jobs}
    return jobs, {j.job_id: evaluation_spec(j, "t", by_id) for j in jobs if j.kind == "evaluation"}


def test_controls_exist_only_on_medium_and_hard_on_the_assisted_checkpoint():
    jobs, specs = _specs()
    controls = [j for j in jobs if j.kind == "evaluation" and j.experiment.startswith("EXP2")]
    assert {j.difficulty for j in controls} == {"medium", "hard"}
    assert len(controls) == 2 * len(CONTROLS)
    d = {j.difficulty: specs[f"eval_assisted_full_stochastic_test_{j.difficulty}_r0"] for j in controls}
    for j in controls:
        s = specs[j.job_id]
        assert s["checkpoint_job"] == d[j.difficulty]["checkpoint_job"] == f"assisted_{j.difficulty}_r0"
        assert s["seed_collection"] == d[j.difficulty]["seed_collection"]
        assert s["sampling_seed"] == d[j.difficulty]["sampling_seed"]
        assert s["overrides"]["consultation_allowance_gpu_seconds"] == RESOURCE_ALLOWANCE_GPU_SECONDS_PER_EPISODE
        assert s["overrides"]["consultation_sampling_seed"] == d[j.difficulty]["sampling_seed"]


def _by_control(specs, difficulty):
    out = {}
    for s in specs.values():
        if s["difficulty"] != difficulty or not s["experiment"].startswith("EXP2"):
            continue
        o = s["overrides"]
        if o.get("fixed_trust") == 0.5:
            out["fixed_trust_0.5"] = s
        elif o.get("query_strategy", {}).get("kind") == "early":
            out["early_reference"] = s
        else:
            out["random_reference"] = s
    return out


def test_each_control_changes_only_its_intended_factor():
    _, specs = _specs()
    records = {"hard": synthetic_calibration_record("hard", allowance=90.0, costs=(200.0, 250.0))}
    c = _by_control(specs, "hard")
    d = overrides_from_spec(specs["eval_assisted_full_stochastic_test_hard_r0"])
    random_ = overrides_from_spec(resolve_condition_b(c["random_reference"], records))
    early = overrides_from_spec(c["early_reference"])
    trust = overrides_from_spec(c["fixed_trust_0.5"])
    shared = ("consultation_allowance_gpu_seconds", "consultation_sampling_seed", "advice_application",
              "action_selection", "beta_override")
    for o in (random_, early, trust):
        assert all(getattr(o, f) == getattr(d, f) for f in shared)
    # random: query timing only (B's calibrated probability), learned trust, gate present but not deciding
    assert random_.query_mode == "predefined" and random_.query_strategy.kind == "random"
    assert random_.query_strategy.probability == pytest.approx(90.0 / 225.0)
    assert random_.fixed_trust is None and random_.gate_available
    # early: every eligible decision until exhaustion, no probability/threshold/cutoff of its own
    assert early.query_strategy == StrategySpec("early", until_budget_exhausted=True)
    assert early.fixed_trust is None
    # fixed trust: learned gate, trust 0.5
    assert trust.query_mode == "learned" and trust.query_strategy is None and trust.fixed_trust == 0.5
    assert d.query_mode == "learned" and d.fixed_trust is None


def test_early_strategy_consults_until_the_budget_refuses():
    strategy = ConsultationStrategy(StrategySpec("early", until_budget_exhausted=True), sampling_seed=0)
    strategy.start_episode(3)
    budget = ConsultationBudget(90.0)
    consulted = []
    for step in range(10):
        want, p = strategy.decide(1.0, 10)
        assert want and p == 1.0
        if budget.admits(step):
            budget.charge(25.0, step)
            consulted.append(step)
    assert consulted == [0, 1, 2, 3]  # 4th admitted at 15 s remaining (soft ceiling), then refused
    assert strategy.draws == 0
    summary = budget.summary()
    assert summary["budget_exhausted"] and summary["budget_overshoot_gpu_seconds"] == pytest.approx(10.0)


def test_early_strategy_definition_is_validated():
    with pytest.raises(ValueError, match="needs a consultation allowance"):
        EvaluationOverrides(query_mode="predefined", query_strategy=StrategySpec("early", until_budget_exhausted=True))
    with pytest.raises(ValueError, match="exclusive"):
        StrategySpec("early", first_decisions=3, until_budget_exhausted=True)
    with pytest.raises(ValueError, match="early strategy only"):
        StrategySpec("random", probability=0.5, until_budget_exhausted=True)


def test_b_and_d_share_the_allowance_and_d_is_never_paced():
    record = synthetic_calibration_record("medium", allowance=90.0, costs=(100.0, 80.0))
    b = evaluation_overrides("inference_assistance", b_calibration=record)
    d = evaluation_overrides("assisted_full")
    assert b.consultation_allowance_gpu_seconds == d.consultation_allowance_gpu_seconds == 90.0
    assert d.query_mode == "learned" and d.query_strategy is None
    assert evaluation_overrides("assisted_full", regime="unrestricted").consultation_allowance_gpu_seconds is None


def test_a_b_calibration_for_a_different_allowance_is_refused():
    from marla.campaign.protocol import PendingDecisionError

    _, specs = _specs()
    b = specs["eval_inference_assistance_stochastic_test_medium_r0"]
    with pytest.raises(PendingDecisionError, match="calibrated for"):
        resolve_condition_b(b, {"medium": synthetic_calibration_record("medium", allowance=45.0, costs=(100.0,))})


def test_pending_specs_cannot_be_turned_into_overrides():
    _, specs = _specs()
    with pytest.raises(ValueError, match="pending"):
        overrides_from_spec(specs["eval_inference_assistance_stochastic_test_medium_r0"])
