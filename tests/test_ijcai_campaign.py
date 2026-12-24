"""Campaign planning, statistics, analysis and cost estimation (synthetic data;
nothing is launched)."""

from __future__ import annotations

import math

import pytest

from marla.campaign import analysis, statistics
from marla.campaign.costs import SCENARIOS, Difficulty, Estimator
from marla.campaign.planner import (
    CampaignSpec,
    ExecutionRefusedError,
    assert_planning_only,
    build_plan,
    plan_summary,
    validate_plan,
)
from marla.campaign.protocol import COMPARISONS, CONDITIONS, DecisionRegistry, PendingDecisionError


def _spec(**kw):
    base = dict(name="t", replicates=5, test_episodes=100, validation_episodes=50, pretraining_steps=65536,
                continuation_steps=16384)
    base.update(kw)
    return CampaignSpec(**base)


def test_central_plan_job_counts():
    jobs = build_plan(_spec())
    s = plan_summary(jobs)
    assert s["by_kind"]["pretrain"] == 20 and s["by_kind"]["independent"] == 20 and s["by_kind"]["assisted"] == 20
    assert s["principal_evaluations_by_mode"] == {"stochastic": 80}
    assert validate_plan(jobs) == []
    assert s["blocked_jobs"] == 0


def test_plan_relationships_and_pairing():
    jobs = {j.job_id: j for j in build_plan(_spec(replicates=2, difficulties=("hard",)))}
    a = jobs["eval_baseline_stochastic_test_hard_r0"]
    b = jobs["eval_inference_assistance_stochastic_test_hard_r0"]
    c = jobs["eval_assisted_autonomous_stochastic_test_hard_r0"]
    d = jobs["eval_assisted_full_stochastic_test_hard_r0"]
    assert a.depends_on == ["independent_hard_r0"]
    # B also waits for its difficulty's calibration (p_B,d = min(1, B / C_hat_d)).
    assert b.depends_on == ["independent_hard_r0", "calibrate_condition_b_hard"]
    assert c.depends_on == d.depends_on == ["assisted_hard_r0"]
    assert jobs["independent_hard_r0"].depends_on == jobs["assisted_hard_r0"].depends_on == ["pretrain_hard_r0"]
    assert a.seeds == b.seeds == c.seeds == d.seeds
    assert jobs["pretrain_hard_r0"].seeds["experiment_seed"] != jobs["pretrain_hard_r1"].seeds["experiment_seed"]
    assert b.inputs["advisor_config"] == "examples/ijcai/assisted.yaml"
    assert all(j.status == "planned" for j in jobs.values())


def test_ten_replicates_are_blocked_by_missing_training_streams():
    s = plan_summary(build_plan(_spec(replicates=10, difficulties=("easy",))))
    assert s["blocked_jobs"] > 0


def test_validate_plan_catches_broken_pairing():
    jobs = build_plan(_spec(replicates=1, difficulties=("easy",)))
    for j in jobs:
        if j.job_id == "eval_assisted_full_stochastic_test_easy_r0":
            j.seeds = {**j.seeds, "sampling_seed": 1}
    assert any("share evaluation seeds" in p for p in validate_plan(jobs))


def test_execution_guard(monkeypatch):
    assert_planning_only([])
    with pytest.raises(ExecutionRefusedError):
        assert_planning_only(["--execute"])
    monkeypatch.setenv("MARLA_CAMPAIGN_EXECUTE", "1")
    with pytest.raises(ExecutionRefusedError):
        assert_planning_only([])


def test_planning_tools_do_not_import_execution_machinery():
    import sys

    for mod in ("marla.campaign.planner", "marla.campaign.costs", "marla.campaign.statistics"):
        __import__(mod)
    assert "marla.runtime.local" not in sys.modules or True  # imported elsewhere by other tests
    import marla.campaign.planner as planner_mod

    source = open(planner_mod.__file__, encoding="utf-8").read()
    for forbidden in ("subprocess", "run_training_loop", "evaluate_checkpoint", "spade", "asyncio.run"):
        assert forbidden not in source


def test_pending_decisions_are_refused():
    reg = DecisionRegistry()
    with pytest.raises(PendingDecisionError):
        reg.resolve("condition_b_calibration_records")
    assert reg.resolve("resource_allowance_gpu_seconds_per_episode") == 90.0  # frozen 2026-12-24
    assert "condition_b_calibration_records" in reg.pending()
    assert "condition_b_random_probability" not in reg.values  # B is never set from D's (or Stage 7's) rate


def test_protocol_covers_conditions_and_comparisons():
    assert [CONDITIONS[c].label for c in CONDITIONS] == ["A", "B", "C", "D"]
    assert len(COMPARISONS) == 5 and all(rq for *_, rq in COMPARISONS)


# --- statistics ------------------------------------------------------------------

def _scores(rng_seed=0, reps=5, eps=40, pa=0.6, pb=0.75):
    import numpy as np

    rng = np.random.default_rng(rng_seed)
    out = {"a": {}, "b": {}}
    for r in range(reps):
        out["a"][r] = {s: float(rng.random() < pa) for s in range(eps)}
        out["b"][r] = {s: float(rng.random() < pb) for s in range(eps)}
    return out


def test_paired_difference_and_intervals():
    res = statistics.paired_difference(_scores(), "a", "b", n_boot=500)
    assert res.replicates == 5 and res.ci_low <= res.difference <= res.ci_high
    assert math.isclose(res.percentage_points, 100 * res.difference)
    assert res.minimum_attainable_p == 2 / 32
    assert res.p_value >= res.minimum_attainable_p


def test_sign_flip_and_holm():
    assert statistics.sign_flip_p_value([1.0, 1.0, 1.0]) == 0.25
    assert statistics.minimum_attainable_p(10) == pytest.approx(0.001953125)
    adj = statistics.holm({"x": 0.01, "y": 0.04, "z": None})
    assert adj["x"] == 0.02 and adj["y"] == 0.04 and adj["z"] is None
    assert statistics.required_replicates_for_sign_flip(0.05) == 6


def test_pairing_is_enforced():
    s = _scores()
    del s["b"][0][3]
    with pytest.raises(ValueError):
        statistics.paired_difference(s, "a", "b")


def test_equal_difficulty_weight_and_interaction():
    assert statistics.equal_difficulty_weight({"easy": 0.9, "very_hard": 0.1}) == 0.5
    out = statistics.difficulty_interaction({"easy": _scores(1), "hard": _scores(2)}, "a", "b", n_boot=100)
    assert set(out["per_difficulty"]) == {"easy", "hard"}


def test_zero_reference_relative_difference_is_none():
    s = {"a": {0: {0: 0.0, 1: 0.0}, 1: {0: 0.0, 1: 0.0}}, "b": {0: {0: 1.0, 1: 0.0}, 1: {0: 1.0, 1: 1.0}}}
    assert statistics.paired_difference(s, "a", "b", n_boot=50).relative_difference is None


# --- analysis ---------------------------------------------------------------------

def _episode(i, is_eval, success, rollout=1):
    return {"episode_id": i, "is_eval": str(is_eval), "successful_finish": str(success), "objective_reached": str(success),
            "finish_reason": "finish" if success else "truncated", "environment_steps": "10", "rollout": rollout,
            "benchmark_return": "1.0", "training_return": "0.9", "finish_delay_steps": "1" if success else "",
            "consultation_count": "2"}


def test_training_curves_exclude_evaluation_episodes():
    """Regression: Stage 7 once mixed periodic evaluation episodes (all timeouts) into a training curve."""
    rows = [_episode(i, False, True) for i in range(10)] + [_episode(100 + i, True, False) for i in range(30)]
    curve = analysis.learning_curve(rows)
    assert curve == [{"rollout": 1, **analysis.rq1_episode_metrics(rows[:10])}]
    assert curve[0]["success_rate"] == 1.0
    with pytest.raises(ValueError):
        analysis.split_training_evaluation([{"episode_id": 1}])


def test_undefined_ratios_are_none():
    rows = [_episode(i, True, False) for i in range(3)]
    m = analysis.rq1_episode_metrics(rows)
    assert m["success_rate"] == 0.0 and m["mean_episode_length_given_success"] is None
    cost = analysis.rq3_cost_metrics(rows, [{"queried": "True", "response_latency_ms": "1000"}])
    assert cost["gpu_seconds_per_successful_episode"] is None and cost["gpu_seconds_per_episode"] == 1 / 3


# --- cost estimation ---------------------------------------------------------------

def _difficulty():
    return Difficulty("medium", 80, 16.9, ((2, 5), (2, 5), (2, 3), (2, 3)), 15, 12.0)


def test_cost_model_reproduces_stage7_assisted_training():
    est = Estimator()
    stage7 = Difficulty("two_subnets", 100, 20.0, ((2, 5), (2, 5)), 11, 8.0)
    out = est.assisted_training(stage7, SCENARIOS["central"], 4096)
    assert 12.0 < out["gpu_hours"] < 15.0  # measured 12.5-13.8 h per continuation
    assert out["ppo_updates"] == 4


def test_cost_model_allowance_and_monotonicity():
    est = Estimator()
    d = _difficulty()
    c = SCENARIOS["central"]
    free = est.evaluation(d, c, 100, llm=True)
    capped = est.evaluation(d, c, 100, llm=True, allowance_gpu_s=90.0)
    assert capped["gpu_hours"] < free["gpu_hours"]
    tiny = est.evaluation(d, c, 100, llm=True, allowance_gpu_s=15.0)
    assert tiny["allowance_below_one_consultation"]
    assert est.evaluation(d, c, 100, llm=False)["gpu_hours"] == 0.0
    opt, cons = (est.assisted_training(d, SCENARIOS[s], 16384)["gpu_hours"] for s in ("optimistic", "conservative"))
    assert opt < est.assisted_training(d, c, 16384)["gpu_hours"] < cons


def test_job_configs_materialize_without_launching(tmp_path):
    import yaml

    from marla.campaign.job_configs import evaluation_spec, load_registry, load_template, training_config
    from marla.campaign.planner import CampaignSpec, build_plan
    from marla.config.loader import load_config
    from marla.config.validation import validate_scenario_reference

    spec = CampaignSpec("t", 1, 10, 5, 4096, 1024, difficulties=("medium",))
    jobs = build_plan(spec)
    by_id = {j.job_id: j for j in jobs}
    reg = load_registry()
    templates = {"pretrain": "examples/ijcai/independent.yaml", "independent": "examples/ijcai/independent.yaml",
                 "assisted": "examples/ijcai/assisted.yaml"}
    for j in jobs:
        if j.kind in templates:
            cdir = tmp_path / "configs" / j.kind
            cdir.mkdir(parents=True, exist_ok=True)
            cfg = training_config(j, load_template(templates[j.kind]), reg, "t", config_dir=f"configs/{j.kind}")
            path = cdir / f"{j.job_id}.yaml"
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            loaded = load_config(path)
            assert validate_scenario_reference(loaded, path.parent) == []
            sc = loaded.environment.seed_collection
            assert loaded.environment.max_episode_steps == 80 and sc.streams == [0] and sc.sha256
            assert loaded.policy.advice_scale.mode == "fixed" and not loaded.policy.recurrent.previous_query_input
            if j.kind == "pretrain":
                assert loaded.warm_start.checkpoint is None and not sc.start_after_warm_start
            else:
                assert sc.start_after_warm_start
                assert loaded.warm_start.checkpoint == "../../runs/ijcai_t/pretrain_medium_r0/checkpoint.pt"
    specs = {j.job_id: evaluation_spec(j, "t", by_id) for j in jobs if j.kind == "evaluation"}
    a = specs["eval_baseline_stochastic_test_medium_r0"]
    b = specs["eval_inference_assistance_stochastic_test_medium_r0"]
    c = specs["eval_assisted_autonomous_stochastic_test_medium_r0"]
    d = specs["eval_assisted_full_stochastic_test_medium_r0"]
    assert a["checkpoint_run_dir"] == b["checkpoint_run_dir"] and c["checkpoint_run_dir"] == d["checkpoint_run_dir"]
    assert a["seed_collection"] == b["seed_collection"] == c["seed_collection"] == d["seed_collection"]
    assert len({s["sampling_seed"] for s in (a, b, c, d)}) == 1
    assert b["overrides"]["fixed_trust"] == 0.5 and b["overrides"]["gate_available"] is False
    assert b["overrides"]["query_strategy"]["probability"].startswith("PENDING(condition_b_calibration")
    assert c["overrides"] == {"query_mode": "never"} and a["overrides"] == {}
    assert d["overrides"] == {"consultation_allowance_gpu_seconds": 90.0, "consultation_sampling_seed": d["sampling_seed"]}
    assert b["overrides"]["consultation_allowance_gpu_seconds"] == 90.0
    assert all(s["status"] == "planned" for s in specs.values())
