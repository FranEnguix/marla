"""IJCAI research configuration v2: condition B calibration, previous-reward
semantics, budget/cache accounting, the P1+ package, seed capacity and
pooled statistics. Synthetic only (no simulator, no model, no network)."""

from __future__ import annotations

import inspect
import json
import math

import numpy as np
import pytest
import torch

from marla.campaign import calibration as cal
from marla.campaign.job_configs import evaluation_spec, resolve_condition_b, spec_is_executable
from marla.campaign.planner import (
    PACKAGES,
    CampaignSpec,
    ExecutionRefusedError,
    assert_planning_only,
    build_plan,
    calibration_job_id,
    package_spec,
    plan_summary,
    validate_plan,
)
from marla.campaign.protocol import (
    IJCAI_RESEARCH_CONFIG_VERSION,
    PLAN_MAKER_MODEL,
    PLAN_MAKER_REVISION,
    PendingDecisionError,
    check_research_config,
    evaluation_overrides,
)
from marla.campaign.seed_capacity import StreamInventory, cross_split_overlap, inventory, requirement
from marla.campaign.statistics import paired_difference, pooled_sign_flip, sign_flip_p_value
from marla.config.loader import config_hash, load_config
from marla.evaluation.checkpoint_eval import InferenceAssistanceError, build_inference_assistance_policy
from marla.evaluation.consultation_strategy import ConsultationBudget
from marla.learning import ppo
from marla.learning.checkpoint import RecurrentInputMismatchError, load_checkpoint, save_checkpoint
from marla.learning.recurrent_policy import RecurrentPolicy
from marla.scenarios import benchmark_dir
from tests.support import ijcai_synthetic as syn

SEEDS = benchmark_dir() / "seeds"


def _spec(package="P1+", replicates=2, difficulties=("easy", "medium", "hard", "very_hard")):
    return package_spec(package, name="t", replicates=replicates, test_episodes=20, validation_episodes=10,
                        pretraining_steps=65_536, continuation_steps=4_096, difficulties=difficulties)


# --- condition B calibration ------------------------------------------------------

def test_condition_b_probability_formula():
    assert cal.consultation_probability(90.0, 300.0) == pytest.approx(0.3)
    assert cal.consultation_probability(90.0, 60.0) == 1.0  # min(1, .)
    assert cal.consultation_probability(0.0, 60.0) == 0.0
    with pytest.raises(ValueError):
        cal.consultation_probability(90.0, 0.0)
    rec = syn.synthetic_calibration_record("medium", allowance=90.0, costs=(100.0, 200.0, 300.0))
    assert rec.c_hat_gpu_seconds == pytest.approx(200.0)
    assert rec.probability == pytest.approx(0.45)
    assert cal.validate_calibration_record(rec) == []


@pytest.mark.parametrize("override,match", [
    ({"condition": "assisted_full"}, "source.condition"),
    ({"checkpoint_kind": "assisted"}, "checkpoint_kind"),
    ({"split": "test"}, "source.split"),
    ({"seed_collection": "marla-benchmark://medium_test.csv"}, "validation list"),
    ({"checkpoint_jobs": ["assisted_medium_r0"]}, "independent continuation"),
    ({"consultation_rate": 0.57}, "forbidden field"),
    ({"stats": {"success": 0.9}}, "forbidden field"),
    ({"trust": 0.5}, "forbidden field"),
    ({"note": "stage7 rate"}, "stage7"),
])
def test_calibration_rejects_every_other_data_source(override, match):
    rec = syn.synthetic_calibration_record("medium", allowance=90.0, **override)
    problems = cal.validate_calibration_record(rec)
    assert any(match in p for p in problems), problems
    with pytest.raises(PendingDecisionError):
        cal.require_calibration({"medium": rec}, "medium")


def test_missing_calibration_blocks_condition_b():
    with pytest.raises(PendingDecisionError, match="missing"):
        cal.require_calibration({}, "hard")
    with pytest.raises(PendingDecisionError):
        evaluation_overrides("inference_assistance")
    rec = syn.synthetic_calibration_record("hard", allowance=90.0)
    with pytest.raises(PendingDecisionError, match="measured with"):
        cal.require_calibration({"hard": rec}, "hard", plan_maker_model="Qwen/Qwen3.8-27B")


def test_calibration_round_trip_and_unrestricted_regime(tmp_path):
    rec = syn.synthetic_calibration_record("easy", allowance=90.0, costs=(120.0, 240.0))
    path = tmp_path / "cal.json"
    cal.save_calibration_record(rec, path)
    loaded = cal.load_calibration_record(path)
    assert loaded.probability == rec.probability == pytest.approx(0.5)
    con = cal.condition_b_overrides(loaded)
    unr = cal.condition_b_overrides(loaded, regime="unrestricted")
    assert con.consultation_allowance_gpu_seconds == 90.0 and unr.consultation_allowance_gpu_seconds is None
    assert con.query_strategy.probability == unr.query_strategy.probability  # only the ceiling is removed
    assert con.fixed_trust == unr.fixed_trust == 0.5 and con.gate_available is False
    bad = syn.synthetic_calibration_record("easy", allowance=90.0, split="test")
    with pytest.raises(ValueError):
        cal.save_calibration_record(bad, tmp_path / "bad.json")


def test_planned_condition_b_specs_are_not_executable_until_calibrated():
    jobs = build_plan(_spec(difficulties=("hard",)))
    by_id = {j.job_id: j for j in jobs}
    specs = {j.job_id: evaluation_spec(j, "t", by_id) for j in jobs if j.kind == "evaluation"}
    b = specs["eval_inference_assistance_stochastic_test_hard_r0"]
    rnd = specs["exp2-adaptive_random_reference_hard_r0"]
    assert not spec_is_executable(b) and not spec_is_executable(rnd)
    with pytest.raises(PendingDecisionError):
        resolve_condition_b(b, {})
    rec = syn.synthetic_calibration_record("hard", allowance=90.0, costs=(300.0, 300.0))
    resolved = resolve_condition_b(b, {"hard": rec})
    assert resolved["overrides"]["query_strategy"]["probability"] == pytest.approx(0.3)
    assert resolved["overrides"]["consultation_allowance_gpu_seconds"] == 90.0
    assert "condition_b_calibration_records" not in resolved["pending_parameters"]
    # random timing on the assisted checkpoint uses the same calibrated p_B,d
    assert resolve_condition_b(rnd, {"hard": rec})["overrides"]["query_strategy"]["probability"] == pytest.approx(0.3)


def test_calibration_job_reads_only_baseline_validation_runs():
    jobs = build_plan(_spec(difficulties=("medium",), replicates=3))
    by_id = {j.job_id: j for j in jobs}
    c = by_id[calibration_job_id("medium")]
    assert len(c.depends_on) == 3
    assert all(by_id[d].condition == "baseline" and by_id[d].split == "validation" for d in c.depends_on)
    order = [j.job_id for j in jobs]
    for j in jobs:
        if j.condition == "inference_assistance":
            assert c.job_id in j.depends_on and order.index(c.job_id) < order.index(j.job_id)
    assert validate_plan(jobs) == []


# --- P1+ ------------------------------------------------------------------------------

def test_p1plus_package_contents_and_counts():
    assert PACKAGES["P1+"] == ("random_reference", "early_reference", "fixed_trust_0.5")
    jobs = build_plan(_spec(replicates=3))
    assert validate_plan(jobs) == []
    s = plan_summary(jobs)
    assert s["by_kind"] == {"pretrain": 12, "independent": 12, "assisted": 12, "evaluation": 3 * 4 * 6 + 3 * 2 * 3,
                            "calibration": 4}
    controls = [j for j in jobs if j.experiment not in ("principal", "validation", "training",
                                                        "condition-b-calibration")]
    assert {j.difficulty for j in controls} == {"medium", "hard"}
    assert {j.experiment for j in controls} == {"EXP2-adaptive", "EXP2-trust"}
    assert all(j.depends_on[0].startswith("assisted_") for j in controls)  # reuse the assisted checkpoints
    assert not [j for j in jobs if j.kind in ("pretrain", "independent", "assisted") and j.experiment != "training"]
    # no duplicates of principal conditions: no B-Mid, no NO_QUERY or learned-consultation copies
    names = " ".join(j.job_id for j in controls)
    assert "B-Mid" not in names and "no_consultation" not in names and "learned_consultation" not in names
    assert s["evaluation_episodes"] == 3 * 4 * (4 * 20 + 2 * 10) + 3 * 2 * 3 * 20


def test_stochastic_validation_runs_only_the_llm_free_conditions():
    """B and D need no stochastic validation run (no threshold to calibrate; B's
    calibration reads the baseline's), matching the cost model, which charges none."""
    jobs = build_plan(_spec("P1", replicates=2))
    val = [j for j in jobs if j.experiment == "validation"]
    assert {j.condition for j in val} == {"baseline", "assisted_autonomous"}
    assert not any(j.llm for j in val)
    assert validate_plan(jobs) == []
    # greedy threshold sweeps on validation are still planned for every condition
    greedy = build_plan(package_spec("P1", name="t", replicates=1, test_episodes=20, validation_episodes=10,
                                     pretraining_steps=65_536, continuation_steps=4_096, difficulties=("medium",),
                                     evaluation_modes=("stochastic", "greedy")))
    sweeps = {j.condition for j in greedy if j.mode == "greedy_threshold_sweep"}
    assert sweeps == {"baseline", "inference_assistance", "assisted_autonomous", "assisted_full"}
    assert validate_plan(greedy) == []


def test_resource_sensitivity_never_duplicates_the_principal_allowance():
    jobs = build_plan(_spec("P2", replicates=1, difficulties=("hard",)))
    levels = sorted({j.controls["allowance_level"] for j in jobs if "allowance_level" in j.controls})
    assert levels == [1, 2] and validate_plan(jobs) == []


def test_duplicate_jobs_are_detected():
    jobs = build_plan(_spec(replicates=1, difficulties=("hard",)))
    import copy

    dup = copy.deepcopy(next(j for j in jobs if j.job_id.startswith("exp2-trust")))
    dup.job_id = "copy"
    assert any("duplicates" in p for p in validate_plan(jobs + [dup]))


def test_dry_run_guard(monkeypatch):
    with pytest.raises(ExecutionRefusedError):
        assert_planning_only(["--execute"])
    monkeypatch.setenv("MARLA_CAMPAIGN_EXECUTE", "1")
    with pytest.raises(ExecutionRefusedError):
        assert_planning_only([])
    assert all(j.status == "planned" for j in build_plan(_spec(replicates=1)))


# --- previous-reward semantics ----------------------------------------------------------

def _policy(previous_reward_input: str, consultation: bool = True):
    config = load_config(syn.ASSISTED if consultation else syn.INDEPENDENT)
    rc = config.policy.recurrent.model_copy(update={"previous_reward_input": previous_reward_input})
    torch.manual_seed(0)
    return RecurrentPolicy(config.policy.model_copy(update={"recurrent": rc}), consultation_enabled=consultation)


def test_environment_reward_semantics_make_recurrent_inputs_independent_of_consultation():
    policy = _policy("environment")
    out = syn.step(policy)
    env_reward, cost = 0.0, 0.1
    consulted = policy.advance_recurrent_state(out, 0, policy.recurrent_reward_input(env_reward, env_reward - cost), True)
    not_consulted = policy.advance_recurrent_state(out, 0, policy.recurrent_reward_input(env_reward, env_reward), False)
    assert consulted.previous_reward == not_consulted.previous_reward == env_reward
    a, b = syn.step(policy, consulted), syn.step(policy, not_consulted)
    for field in ("z", "base_logits", "stop_logit", "value"):
        assert torch.equal(getattr(a, field), getattr(b, field)), field
    # the historical semantics leak the cost into r_{t-1}
    hist = _policy("training")
    c = hist.advance_recurrent_state(out, 0, hist.recurrent_reward_input(env_reward, env_reward - cost), True)
    assert c.previous_reward == pytest.approx(-cost)
    assert not torch.equal(syn.step(hist, c).z, syn.step(hist, hist.advance_recurrent_state(out, 0, 0.0, False)).z)


def test_every_ppo_replay_path_uses_the_recurrent_reward_rule():
    source = inspect.getsource(ppo)
    assert "previous_reward = record.training_reward" not in source
    assert source.count("policy.recurrent_reward_input(record.nasimemu_reward, record.training_reward)") == 3


def test_reward_semantics_checkpoint_compatibility(tmp_path):
    assisted_training = _policy("training")
    path = tmp_path / "a.pt"
    save_checkpoint(path, assisted_training, torch.optim.Adam(assisted_training.parameters()), 1, 1, "x")
    with pytest.raises(RecurrentInputMismatchError, match="previous_reward_input"):
        load_checkpoint(path, _policy("environment"))
    load_checkpoint(path, _policy("training"))
    # an independent (never-consulting) checkpoint is equivalent under both semantics
    ind = _policy("training", consultation=False)
    ipath = tmp_path / "i.pt"
    save_checkpoint(ipath, ind, torch.optim.Adam(ind.parameters()), 1, 1, "x")
    load_checkpoint(ipath, _policy("environment", consultation=False))
    # historical checkpoints (no field) are read as "training", never reinterpreted
    data = torch.load(path, weights_only=False)
    data["recurrent_input_semantics"] = {"previous_query_input": False}
    torch.save(data, path)
    with pytest.raises(RecurrentInputMismatchError):
        load_checkpoint(path, _policy("environment"))


def test_config_hash_keeps_historical_configs_stable():
    config = load_config(syn.INDEPENDENT)
    rc_t = config.policy.recurrent.model_copy(update={"previous_reward_input": "training"})
    hist = config.model_copy(update={"policy": config.policy.model_copy(update={"recurrent": rc_t})})
    dumped = json.dumps(hist.model_dump(mode="json"))
    assert '"previous_reward_input": "training"' in dumped
    rc_e = config.policy.recurrent.model_copy(update={"previous_reward_input": "environment"})
    env = config.model_copy(update={"policy": config.policy.model_copy(update={"recurrent": rc_e})})
    assert config_hash(hist) != config_hash(env)
    assert config.policy.recurrent.previous_reward_input == "environment"  # the IJCAI template


def test_condition_b_requires_environment_reward_semantics(tmp_path):
    config = load_config(syn.INDEPENDENT)
    policy = RecurrentPolicy(config.policy)
    path = tmp_path / "c.pt"
    save_checkpoint(path, policy, torch.optim.Adam(policy.parameters()), 1, 1, config_hash(config))
    rc = config.policy.recurrent.model_copy(update={"previous_reward_input": "training"})
    hist = config.model_copy(update={"policy": config.policy.model_copy(update={"recurrent": rc})})
    with pytest.raises(InferenceAssistanceError, match="previous_reward_input"):
        build_inference_assistance_policy(hist, load_config(syn.ASSISTED), torch.device("cpu"), path)


# --- configuration ------------------------------------------------------------------------

def test_ijcai_templates_select_the_pinned_9b_plan_maker():
    assert IJCAI_RESEARCH_CONFIG_VERSION == "ijcai-v3"
    assisted = load_config(syn.ASSISTED)
    assert check_research_config(assisted) == [] and check_research_config(load_config(syn.INDEPENDENT)) == []
    model = next(a.model for a in assisted.agents if a.role == "plan_maker")
    assert (model.name, model.revision) == (PLAN_MAKER_MODEL, PLAN_MAKER_REVISION) == (
        "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a")
    other = model.model_copy(update={"name": "Qwen/Qwen3.8-27B"})
    agents = [a.model_copy(update={"model": other}) if a.role == "plan_maker" else a for a in assisted.agents]
    assert any("Plan Maker must be" in p for p in check_research_config(assisted.model_copy(update={"agents": agents})))


# --- budget and cache accounting ----------------------------------------------------------------

def test_budget_is_a_soft_ceiling_with_recorded_overrun():
    b = ConsultationBudget(90.0)
    assert b.admits(1)
    b.charge(60.0, 1)
    assert b.admits(2)
    b.charge(45.0, 2)            # admitted with 30 s left; completes in full
    assert not b.admits(3)        # nothing more once the allowance is spent
    s = b.summary()
    assert s["budget_ceiling_semantics"] == "soft"
    assert s["budget_consumed_gpu_seconds"] == 105.0 and s["budget_overshoot_gpu_seconds"] == 15.0
    assert s["budget_overshoot_gpu_seconds"] <= s["budget_largest_single_charge_gpu_seconds"]
    assert s["budget_refused_consultations"] == 1 and s["budget_unused_gpu_seconds"] == 0.0


def test_cache_replays_are_charged_their_equivalent_uncached_cost():
    cold, warm = ConsultationBudget(90.0), ConsultationBudget(90.0)
    latencies = [20.0, 30.0, 25.0, 40.0]
    for i, lat in enumerate(latencies):
        if cold.admits(i):
            cold.charge(lat, i, cache_hit=False)
        if warm.admits(i):
            warm.charge(lat, i, cache_hit=True)  # replayed: same recorded latency, no physical inference
    sc, sw = cold.summary(), warm.summary()
    for key in ("budget_consumed_gpu_seconds", "budget_logical_consultations", "budget_exhausted_at_step",
                "budget_overshoot_gpu_seconds"):
        assert sc[key] == sw[key], key  # the cache gives no budget advantage
    assert sc["budget_physical_inference_gpu_seconds"] == sc["budget_equivalent_inference_gpu_seconds"]
    assert sw["budget_physical_inference_gpu_seconds"] == 0.0 and sw["budget_cache_replays"] == 4
    unrestricted = ConsultationBudget(None)
    assert all(unrestricted.admits(i) for i in range(100)) and unrestricted.summary()["budget_unused_gpu_seconds"] is None


def test_episode_writer_accepts_the_budget_summary(tmp_path):
    from marla.metrics import writer

    fields = set(writer._EPISODES_FIELDS)
    assert set(ConsultationBudget(90.0).summary()) <= fields


# --- seed capacity ----------------------------------------------------------------------------

def test_seed_requirement_arithmetic():
    inv = StreamInventory("x", {0: 200, 1: 200}, witness_mean=10.0, horizon=40, requested_seed_overlap=0,
                          fingerprint_duplicates=0)
    r = requirement(inv, 3, pretraining_steps=4_000, continuation_steps=1_000, assumption="optimistic", num_envs=4)
    assert (r.episode_length, r.pretraining_episodes, r.continuation_episodes) == (40.0, 104, 29)
    assert r.per_stream_required == 133 and r.missing_streams == 1
    assert r.additional_seeds_required == 133 and not r.sufficient  # stream 2 does not exist
    c = requirement(inv, 2, 4_000, 1_000, "conservative")
    assert c.episode_length == 5.0 and c.per_stream_required == 800 + 4 + 200 + 4



def test_seed_availability_counts_only_the_streams_the_campaign_consumes():
    inv = StreamInventory("x", {0: 9000, 1: 9500, 2: 9000, 3: 200, 4: 200}, witness_mean=10.0, horizon=40,
                          requested_seed_overlap=0, fingerprint_duplicates=0)
    r = requirement(inv, 3, pretraining_steps=4_000, continuation_steps=1_000, assumption="optimistic")
    assert r.per_stream_available == 9000 and r.sufficient
    assert requirement(inv, 5, 4_000, 1_000, "optimistic").per_stream_available == 200
    assert requirement(inv, 6, 4_000, 1_000, "optimistic").per_stream_available == 0  # stream 5 missing

EXTENDED_TRAIN_STREAM_ROWS = {"easy": 19000, "medium": 9000, "hard": 7000, "very_hard": 6000}


def test_frozen_seed_lists_have_no_collisions_or_overlap():
    for family in ("easy", "medium", "hard", "very_hard"):
        inv = inventory(SEEDS, family, 40)
        assert inv.requested_seed_overlap == 0
        # streams 0-2 (the P1+ replicates) extended on 2026-12-24; streams 3-4 keep the initial 200
        assert set(inv.streams) == {0, 1, 2, 3, 4}
        assert [inv.streams[s] for s in range(5)] == [EXTENDED_TRAIN_STREAM_ROWS[family]] * 3 + [200, 200]
        for pair, counts in cross_split_overlap(SEEDS, family).items():
            assert counts == {"requested_seeds": 0, "exact_fingerprints": 0}, (family, pair)


# --- statistics ---------------------------------------------------------------------------------

def test_monte_carlo_sign_flip_matches_exact_and_scales_past_16_units():
    rng = np.random.default_rng(1)
    d = list(rng.normal(0.02, 0.05, size=12))
    exact = sign_flip_p_value(d, method="exact")
    mc = sign_flip_p_value(d, method="monte_carlo", n_resamples=50_000, seed=3)
    assert abs(exact - mc) < 0.01
    big = list(rng.normal(0.05, 0.05, size=40))
    assert sign_flip_p_value(big) < 0.01  # auto -> Monte Carlo above 16 units
    assert sign_flip_p_value(big, seed=7) == sign_flip_p_value(big, seed=7)
    with pytest.raises(ValueError):
        sign_flip_p_value(big, method="exact")
    pooled = pooled_sign_flip({(d_, r): v for (d_, r), v in zip([(i // 10, i % 10) for i in range(40)], big)})
    assert pooled["units"] == 40 and pooled["method"] == "monte_carlo" and pooled["p_value"] < 0.01
    scores = {c: {r: {s: 0.5 + (0.1 if c == "b" else 0.0) + float(rng.normal(0, 0.01)) for s in range(5)}
                  for r in range(20)} for c in ("a", "b")}
    assert paired_difference(scores, "a", "b", n_boot=200).p_value is not None
