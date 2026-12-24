"""Validation-only condition B calibration with the request-size latency model:
p_B,d = min(1, B / C_hat_d), C_hat_d = (1/E_d) sum_e sum_t L_hat(K_e,t) -- synthetic fixtures only."""

from __future__ import annotations

import pytest
import torch

from marla.campaign.calibration import (
    CalibrationRecord,
    LatencyModel,
    build_request_size_calibration,
    condition_b_overrides,
    episode_costs_from_decision_rows,
    fit_latency_model,
    load_calibration_record,
    require_calibration,
    save_calibration_record,
    validate_calibration_record,
)
from marla.campaign.protocol import PLAN_MAKER_MODEL, PLAN_MAKER_REVISION, PendingDecisionError

PM = {"name": PLAN_MAKER_MODEL, "revision": PLAN_MAKER_REVISION}
PROV = {"source": "cache_pilot_requests.csv", "sha256": "ab" * 32, "measured_utc": "2026-12-24T00:00:00Z"}
MULT = {"source": "e2e_verification.json", "sha256": "cd" * 32}


def _model(extrapolation="error", multiplier=1.0) -> LatencyModel:
    # exact line latency = 0.25 K + 0.1 over K in [20, 120]
    obs = [(k, 0.25 * k + 0.1) for k in (20, 45, 60, 90, 120)]
    return fit_latency_model(obs, end_to_end_multiplier=multiplier, extrapolation=extrapolation, plan_maker_model=PM,
                             kv_cache_capacity_tokens=12288, provenance=PROV, multiplier_provenance=MULT)


def _run(job="independent_easy_r0", replicate=0, ks_by_episode=None, split="validation", queried=False):
    ks_by_episode = ks_by_episode or {"1": [20, 40, None], "2": [100]}
    episodes = [{"episode_id": e, "realization_seed": str(1000 + int(e)), "seed_collection_split": split,
                 "is_eval": "True"} for e in ks_by_episode]
    decisions = []
    for e, ks in ks_by_episode.items():
        for t, k in enumerate(ks):
            decisions.append({"episode_id": e, "environment_step": t, "queried": str(queried),
                              "stop_selected": str(k is None), "routing_candidate_action_count": "" if k is None else k})
    return {"job_id": job, "replicate": replicate, "run_dir": f"runs/x/{job}", "decision_rows": decisions,
            "episode_rows": episodes}


def _record(**kw):
    runs = kw.pop("runs", [_run()])
    return build_request_size_calibration("easy", 90.0, runs, kw.pop("model", _model()),
                                          seed_collection="marla-benchmark://easy_validation.csv",
                                          seed_collection_sha256="ef" * 32, **kw)


def test_latency_fit_recovers_the_line_and_records_provenance():
    m = _model(multiplier=1.2)
    assert m.slope_seconds_per_candidate == pytest.approx(0.25) and m.intercept_seconds == pytest.approx(0.1)
    assert m.measured_candidate_range == (20, 120) and m.provenance["requests"] == 5
    assert m.predict(60) == (pytest.approx(1.2 * 15.1), False)


def test_extrapolation_policy_is_explicit():
    with pytest.raises(ValueError, match="outside the measured candidate range"):
        _model("error").predict(150)
    seconds, extrapolated = _model("linear").predict(150)
    assert extrapolated and seconds == pytest.approx(0.25 * 150 + 0.1)


def test_c_hat_is_the_mean_per_episode_sum_of_predicted_costs_and_p_is_min_one_b_over_c():
    record = _record()
    costs = sorted(e.always_consult_gpu_seconds for e in record.episodes)
    assert costs == [pytest.approx(0.25 * 60 + 0.2), pytest.approx(25.1)]  # ep1: K 20+40 (FINISH free); ep2: K 100
    assert [e.eligible_decisions for e in sorted(record.episodes, key=lambda e: e.eval_seed)] == [2, 1]
    c_hat = (15.2 + 25.1) / 2
    assert record.c_hat_gpu_seconds == pytest.approx(c_hat)
    assert record.probability == 1.0  # B = 90 exceeds C_hat
    tight = build_request_size_calibration("easy", 10.0, [_run()], _model(),
                                           seed_collection="marla-benchmark://easy_validation.csv",
                                           seed_collection_sha256="ef" * 32)
    assert tight.probability == pytest.approx(10.0 / c_hat)
    assert validate_calibration_record(tight) == []


def test_record_round_trip_and_condition_b_overrides(tmp_path):
    record = _record()
    path = tmp_path / "condition_b_calibration.json"
    save_calibration_record(record, path)
    loaded = load_calibration_record(path)
    assert loaded.c_hat_gpu_seconds == pytest.approx(record.c_hat_gpu_seconds)
    o = condition_b_overrides(loaded, consultation_sampling_seed=7)
    assert o.fixed_trust == 0.5 and o.gate_available is False and o.consultation_allowance_gpu_seconds == 90.0
    assert "request_size_latency_model" in o.query_strategy.probability_source
    assert require_calibration({"easy": loaded}, "easy", PLAN_MAKER_MODEL) is loaded


@pytest.mark.parametrize("run, match", [
    (_run(queried=True), "queried decision"),
    (_run(split="test"), "not from the validation split"),
    (_run(ks_by_episode={"1": [20, ""]}), "routing_candidate_action_count"),
    (_run(ks_by_episode={"1": [500]}), "outside the measured candidate range"),
])
def test_non_baseline_validation_inputs_are_refused(run, match):
    with pytest.raises(ValueError, match=match):
        _record(runs=[run])


def test_only_independent_checkpoints_and_the_validation_list_are_admissible():
    with pytest.raises(ValueError, match="independent continuation"):
        _record(runs=[_run(job="assisted_easy_r0")])
    record = _record()
    record.source["seed_collection"] = "marla-benchmark://easy_test.csv"
    assert any("validation list" in p or "_test" in p for p in validate_calibration_record(record))


def test_latency_model_must_match_the_records_plan_maker_and_carry_provenance():
    record = _record()
    record.latency_sample = dict(record.latency_sample, plan_maker_model={"name": "Qwen/Qwen3.8-27B", "revision": "x"})
    assert any("different Plan Maker" in p for p in validate_calibration_record(record))
    with pytest.raises(ValueError, match="provenance.sha256"):
        fit_latency_model([(20, 5.0), (40, 10.0)], end_to_end_multiplier=1.0, extrapolation="error",
                          plan_maker_model=PM, kv_cache_capacity_tokens=12288,
                          provenance={"source": "x", "measured_utc": "t"}, multiplier_provenance=MULT)


def test_missing_calibration_still_blocks_condition_b():
    with pytest.raises(PendingDecisionError):
        require_calibration({}, "hard", PLAN_MAKER_MODEL)


def test_routing_candidate_count_matches_the_consultation_routing():
    from marla.environment.actions import ActionDescriptor
    from marla.metrics.writer import _routing_candidate_action_count

    def act(target, i):
        return ActionDescriptor(action_id=f"scan:{target}:{i}", action_type="service_scan", target_key=target,
                                parameters={}, is_finish=False)

    legal = [act("host-1-0", 0), act("host-1-1", 1), act("host-2-0", 2)]
    legal.append(ActionDescriptor(action_id="finish", action_type="finish", target_key=None, parameters={},
                                  is_finish=True))

    class R:
        stop_selected = False
        consulted_action_indices = None
        legal_action_descriptors = legal

    r = R()
    r.base_logits = torch.tensor([0.1, 0.2, 3.0])  # subnet 2 wins the routing -> 1 candidate
    assert _routing_candidate_action_count(r) == 1
    r.base_logits = torch.tensor([2.0, 0.2, 1.0])  # subnet 1 -> 2 candidates
    assert _routing_candidate_action_count(r) == 2
    r.stop_selected = True
    assert _routing_candidate_action_count(r) is None
