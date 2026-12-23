"""Experimental condition controls: condition B loading, predefined strategies,
budgets, overrides, tie-aware/influence metrics and resource accounting.
Synthetic only (no simulator, no model, no network)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from marla.campaign.protocol import CONDITION_B_TRUST, PendingDecisionError, evaluation_overrides
from marla.config.loader import config_hash, load_config
from marla.evaluation.checkpoint_eval import InferenceAssistanceError, build_inference_assistance_policy
from marla.evaluation.consultation_strategy import (
    ConsultationBudget,
    ConsultationStrategy,
    StrategySpec,
    consultation_stream_seed,
)
from marla.evaluation.overrides import EvaluationOverrides
from marla.learning.checkpoint import checkpoint_has_consultation_parameters, save_checkpoint
from marla.learning.recurrent_policy import RecurrentPolicy
from marla.metrics.advice_influence import advice_influence, distinct_score_count, normalized_entropy, top_set
from marla.metrics.resource_accounting import RequestRecord, ResourceLedger, ledger_from_decision_rows
from tests.support import ijcai_synthetic as syn


def _independent_checkpoint(tmp_path):
    config = load_config(syn.INDEPENDENT)
    torch.manual_seed(3)
    policy = RecurrentPolicy(config.policy)
    with torch.no_grad():
        for p in policy.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, policy, torch.optim.Adam(policy.parameters()), 4, 4096, config_hash(config))
    return config, policy, path


# --- condition B ---------------------------------------------------------------

def test_condition_b_loads_the_independent_parameters_unchanged(tmp_path):
    config, original, path = _independent_checkpoint(tmp_path)
    before = path.read_bytes()
    rng_before = torch.get_rng_state()
    policy, info = build_inference_assistance_policy(config, load_config(syn.ASSISTED), torch.device("cpu"), path)
    assert torch.equal(torch.get_rng_state(), rng_before)  # loading does not advance the caller's RNG
    assert path.read_bytes() == before  # the source checkpoint is never written
    for name, value in original.state_dict().items():
        assert torch.equal(policy.state_dict()[name], value)
    fresh = info["unevaluated_consultation_parameters"]
    assert fresh and all(k.startswith(("query_gate.", "trust_head.", "advice_scale.fixed_alpha")) for k in fresh)
    assert info["advice_scale"]["mode"] == "fixed"
    assert info["advice_scale"]["value"] == pytest.approx(math.log(2), abs=1e-7)
    # identical pre-advice forward pass (base logits, stop logit, value, recurrent state)
    original.eval()
    a, b = syn.step(original), syn.step(policy)
    for field in ("base_logits", "stop_logit", "value", "z"):
        assert torch.equal(getattr(a, field), getattr(b, field)), field


def test_condition_b_with_fixed_trust_never_evaluates_the_trust_head(tmp_path):
    config, _, path = _independent_checkpoint(tmp_path)
    policy, _ = build_inference_assistance_policy(config, load_config(syn.ASSISTED), torch.device("cpu"), path)
    out = syn.step(policy)
    called = []
    policy.trust_head.register_forward_hook(lambda *a: called.append(1))
    policy.query_gate.register_forward_hook(lambda *a: called.append(1))
    k = out.base_logits.numel()
    scores = torch.linspace(0.1, 0.9, k)
    advised = policy.apply_advice(out.z, out.base_logits, scores, torch.arange(k), fixed_trust=CONDITION_B_TRUST)
    assert called == []
    assert float(advised.beta) == CONDITION_B_TRUST
    expected = out.base_logits + CONDITION_B_TRUST * math.log(2) * advised.normalized_advice
    assert torch.allclose(advised.final_logits, expected)


def test_condition_b_refuses_unsafe_inputs(tmp_path):
    config, _, path = _independent_checkpoint(tmp_path)
    advisor = load_config(syn.ASSISTED)
    learned_advisor = advisor.model_copy(update={"policy": advisor.policy.model_copy(
        update={"advice_scale": advisor.policy.advice_scale.model_copy(update={"mode": "learned", "value": None})})})
    with pytest.raises(InferenceAssistanceError, match="fixed advice scale"):
        build_inference_assistance_policy(config, learned_advisor, torch.device("cpu"), path)
    hist = config.model_copy(update={"policy": config.policy.model_copy(update={
        "recurrent": config.policy.recurrent.model_copy(update={"previous_query_input": True})})})
    with pytest.raises(InferenceAssistanceError, match="previous_query_input"):
        build_inference_assistance_policy(hist, advisor, torch.device("cpu"), path)
    assisted = RecurrentPolicy(advisor.policy, consultation_enabled=True)
    apath = tmp_path / "assisted.pt"
    save_checkpoint(apath, assisted, torch.optim.Adam(assisted.parameters()), 1, 1, "x")
    assert checkpoint_has_consultation_parameters(torch.load(apath, weights_only=False)["policy_state_dict"])
    with pytest.raises(InferenceAssistanceError, match="already holds consultation"):
        build_inference_assistance_policy(config, advisor, torch.device("cpu"), apath)


def test_condition_overrides():
    assert evaluation_overrides("baseline") is None
    c = evaluation_overrides("assisted_autonomous")
    assert c.query_mode == "never"
    with pytest.raises(PendingDecisionError):
        evaluation_overrides("inference_assistance")
    from tests.support.ijcai_synthetic import synthetic_calibration_record

    record = synthetic_calibration_record("hard", allowance=90.0, costs=(200.0, 250.0))  # C_hat = 225
    b = evaluation_overrides("inference_assistance", b_calibration=record, allowance_gpu_seconds=90.0)
    assert (b.query_mode, b.gate_available, b.fixed_trust, b.consultation_allowance_gpu_seconds) == (
        "predefined", False, 0.5, 90.0)
    assert b.query_strategy.probability == pytest.approx(0.4)
    with pytest.raises(ValueError, match="calibrated for"):
        evaluation_overrides("inference_assistance", b_calibration=record, allowance_gpu_seconds=45.0)
    d = evaluation_overrides("assisted_full", allowance_gpu_seconds=90.0)
    assert d.query_mode == "learned" and d.consultation_allowance_gpu_seconds == 90.0


def test_override_validation():
    with pytest.raises(ValueError):
        EvaluationOverrides(query_mode="predefined")
    with pytest.raises(ValueError):
        EvaluationOverrides(gate_available=False)
    with pytest.raises(ValueError):
        EvaluationOverrides(fixed_trust=0.5, beta_override=1.0)
    with pytest.raises(ValueError):
        EvaluationOverrides(fixed_trust=1.5)


# --- strategies and budget -------------------------------------------------------

def test_strategy_parameters_have_no_defaults():
    for kwargs in ({"kind": "random"}, {"kind": "early"}, {"kind": "entropy"},
                   {"kind": "entropy", "rule": "threshold"}):
        with pytest.raises(ValueError):
            StrategySpec(**kwargs)


def test_random_strategy_is_reproducible_and_paired():
    spec = StrategySpec("random", probability=0.3)
    runs = []
    for _ in range(2):
        s = ConsultationStrategy(spec, sampling_seed=11)
        s.start_episode(5)
        runs.append([s.decide(1.0, 10)[0] for _ in range(200)])
    assert runs[0] == runs[1]
    assert 0.2 < np.mean(runs[0]) < 0.4
    other = ConsultationStrategy(spec, sampling_seed=12)
    other.start_episode(5)
    assert [other.decide(1.0, 10)[0] for _ in range(200)] != runs[0]
    assert consultation_stream_seed(11, 5) != consultation_stream_seed(11, 6)


def test_early_and_entropy_strategies():
    early = ConsultationStrategy(StrategySpec("early", first_decisions=2), sampling_seed=0)
    early.start_episode(1)
    assert [early.decide(0.0, 5)[0] for _ in range(4)] == [True, True, False, False]
    assert early.draws == 0
    thr = ConsultationStrategy(StrategySpec("entropy", rule="threshold", threshold=0.5), sampling_seed=0)
    thr.start_episode(1)
    assert thr.decide(math.log(10), 10) == (True, 1.0)
    assert thr.decide(0.1, 10)[0] is False
    assert thr.decide(0.0, 1) == (False, 0.0)  # single ordinary action -> normalized entropy 0
    direct = ConsultationStrategy(StrategySpec("entropy", rule="direct"), sampling_seed=0)
    direct.start_episode(1)
    _, p = direct.decide(0.5 * math.log(8), 8)
    assert math.isclose(p, 0.5)


def test_budget_admission_exhaustion_and_overshoot():
    b = ConsultationBudget(90.0)
    assert b.admits(0)
    b.charge(60.0, 0)
    assert b.admits(1)
    b.charge(40.0, 1)
    assert b.exhausted_at_step == 1 and math.isclose(b.overshoot, 10.0)
    assert not b.admits(2) and b.refused == 1
    s = b.summary()
    assert s["budget_exhausted"] and s["budget_remaining_gpu_seconds"] == -10.0
    unrestricted = ConsultationBudget(None)
    unrestricted.charge(1e6, 0)
    assert unrestricted.admits(1) and unrestricted.overshoot == 0.0
    early = ConsultationBudget(1000.0)
    early.charge(5.0, 0)
    assert early.summary()["budget_exhausted"] is False  # unused allowance is allowed and recorded


# --- tie-aware adoption and influence ----------------------------------------------

def test_tie_aware_top_set_and_first_index_difference():
    scores = [0.9, 0.2, 0.9, 0.9]
    assert top_set(scores) == [0, 2, 3]
    assert distinct_score_count(scores) == 2
    base = np.zeros(6)
    infl = advice_influence(base, base, consulted_indices=[1, 2, 3, 4], local_scores=scores, selected_index=4)
    assert infl.adopted_top_set is True and infl.adopted_first_index_top is False
    assert infl.top_tie_count == 3 and math.isclose(infl.top_set_base_mass, 0.5)


def test_influence_measures_on_synthetic_distributions():
    base = np.log(np.array([0.7, 0.1, 0.1, 0.1]))
    same = advice_influence(base, base)
    assert same.total_variation == 0 and same.kl_final_base == 0 and not same.top_action_changed
    final = np.log(np.array([0.1, 0.7, 0.1, 0.1]))
    moved = advice_influence(base, final, consulted_indices=[0, 1, 2, 3], local_scores=[0, 1, 0, 0], selected_index=1)
    assert math.isclose(moved.total_variation, 0.6)
    expected_kl = 0.1 * math.log(0.1 / 0.7) + 0.7 * math.log(0.7 / 0.1)
    assert math.isclose(moved.kl_final_base, expected_kl, rel_tol=1e-9)
    assert moved.top_action_changed and math.isclose(moved.top_set_mass_change, 0.6)
    assert math.isclose(moved.entropy_change, 0.0, abs_tol=1e-12)
    uniform = advice_influence(np.zeros(8), np.zeros(8))
    assert math.isclose(uniform.base_normalized_entropy, 1.0)
    assert normalized_entropy([1.0]) == 0.0


# --- resource accounting -----------------------------------------------------------

class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_resource_ledger_rules_with_a_fake_clock():
    clock, cpu = FakeClock(), FakeClock()
    ledger = ResourceLedger(clock=clock, cpu_clock=cpu)
    ledger.start()
    ledger.acquire_gpu()
    ledger.add_overhead("load", 86.0)
    clock.t = 100.0
    ledger.record(RequestRecord(20.0, "accepted", input_tokens=4000, output_tokens=900))
    ledger.record(RequestRecord(25.0, "accepted", cache_hit=True))
    ledger.record(RequestRecord(30.0, "rejected", corrections=3))
    ledger.record(RequestRecord(5.0, "failed", retries=1))
    clock.t, cpu.t = 200.0, 150.0
    ledger.stop()
    s = ledger.summary()
    assert (s["requests"], s["accepted"], s["rejected"], s["failed"]) == (4, 2, 1, 1)
    assert s["cache_hits"] == 1 and s["actual_inference_calls"] == 3
    assert s["actual_inference_seconds"] == 55.0 and s["equivalent_inference_seconds"] == 80.0
    assert s["corrections"] == 3 and s["retries"] == 1
    assert s["wall_clock_seconds"] == 200.0 and s["cpu_seconds"] == 150.0 and s["gpu_allocation_seconds"] == 200.0
    assert s["overhead_seconds"]["load"] == 86.0
    assert s["gpu_utilization_mean"] is None  # never inferred from latency


def test_ledger_from_decision_rows_counts_cached_and_rejected():
    rows = [
        {"queried": "True", "response_latency_ms": "20000", "response_status": "accepted", "plan_maker_cache_hit": "False"},
        {"queried": "True", "response_latency_ms": "10000", "response_status": "schema_rejected", "plan_maker_cache_hit": "True"},
        {"queried": "False"},
    ]
    s = ledger_from_decision_rows(rows).summary()
    assert s["requests"] == 2 and s["rejected"] == 1 and s["cache_hits"] == 1
    assert s["actual_inference_seconds"] == 20.0 and s["equivalent_inference_seconds"] == 30.0
