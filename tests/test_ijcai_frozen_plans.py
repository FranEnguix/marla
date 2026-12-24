"""Frozen campaigns -- ijcai-v3 P1+-03 / P1+-02 / P1+-01 (historical) and ijcai-v4 Reduced-3 / -4 / -5: structure, budgets, cells,
calibration dependencies, LLM-free validation, nested test prefixes -- planning only."""

from __future__ import annotations

import pytest

from marla.campaign.job_configs import evaluation_spec, load_registry, load_template, ppo_optimization_schedule, training_config
from marla.campaign.planner import (
    EVALUATION_CELLS_PER_REPLICATE,
    FROZEN_CAMPAIGNS,
    build_plan,
    frozen_campaign_spec,
    validate_fallback_nesting,
    validate_frozen_plan,
)
from marla.campaign.protocol import CONTINUATION_PPO_SCHEDULE, PLAN_MAKER_STATIC_KV_CACHE_LEN

PLANS = {name: build_plan(frozen_campaign_spec(name)) for name in FROZEN_CAMPAIGNS}


@pytest.mark.parametrize("name", sorted(FROZEN_CAMPAIGNS))
def test_frozen_plans_validate(name):
    assert validate_frozen_plan(PLANS[name], name) == []


def test_frozen_campaign_parameters():
    from marla.campaign.planner import V3_CAMPAIGNS, campaign_protocol_version

    for name, test in FROZEN_CAMPAIGNS.items():
        s = frozen_campaign_spec(name)
        assert (s.replicates, s.continuation_steps, s.test_episodes, s.package) == (3, 4096, test, "P1+")
        assert s.pretraining_steps == 65536 and s.validation_episodes == 50
        if name in V3_CAMPAIGNS:  # historical ijcai-v3 campaigns keep all four families
            assert campaign_protocol_version(name) == "ijcai-v3"
            assert s.difficulties == ("easy", "medium", "hard", "very_hard")
        else:
            assert campaign_protocol_version(name) == "ijcai-v4"
            assert s.difficulties == ("medium", "hard", "very_hard")


def test_primary_plan_job_counts_and_cells():
    jobs = PLANS["P1+-03"]
    kinds = {k: sum(j.kind == k for j in jobs) for k in ("pretrain", "independent", "assisted", "calibration")}
    assert kinds == {"pretrain": 12, "independent": 12, "assisted": 12, "calibration": 4}
    test = [j for j in jobs if j.kind == "evaluation" and j.split == "test"]
    assert len(test) == 3 * EVALUATION_CELLS_PER_REPLICATE == 66
    validation = [j for j in jobs if j.kind == "evaluation" and j.split == "validation"]
    assert len(validation) == 24 and not any(j.llm for j in validation)  # A and C only, LLM-free
    assert not any(j.llm for j in jobs if j.kind == "calibration")


def test_fallbacks_are_nested_prefixes_with_identical_pairing():
    assert validate_fallback_nesting(PLANS["P1+-03"], PLANS["P1+-02"]) == []
    assert validate_fallback_nesting(PLANS["P1+-03"], PLANS["P1+-01"]) == []
    assert validate_fallback_nesting(PLANS["P1+-02"], PLANS["P1+-01"]) == []
    assert validate_fallback_nesting(PLANS["P1+-01"], PLANS["P1+-03"])  # the reverse is no prefix


def test_materialised_jobs_carry_the_frozen_model_cache_schedule_and_allowance(tmp_path):
    jobs = PLANS["P1+-03"]
    by_id = {j.job_id: j for j in jobs}
    reg = load_registry()
    templates = {"pretrain": "examples/ijcai/independent.yaml", "independent": "examples/ijcai/independent.yaml",
                 "assisted": "examples/ijcai/assisted.yaml"}
    for j in jobs:
        if j.kind in ("independent", "assisted"):
            cfg = training_config(j, load_template(templates[j.kind]), reg, "P1+-03", config_dir="configs")
            assert ppo_optimization_schedule(cfg) == CONTINUATION_PPO_SCHEDULE
            if j.kind == "assisted":
                (pm,) = [a for a in cfg["agents"] if a["role"] == "plan_maker"]
                assert pm["model"]["static_kv_cache"] == {"enabled": True,
                                                          "max_cache_len": PLAN_MAKER_STATIC_KV_CACHE_LEN}
        elif j.kind == "evaluation":
            spec = evaluation_spec(j, "P1+-03", by_id)
            consults = j.llm
            allowance = spec["overrides"].get("consultation_allowance_gpu_seconds")
            assert allowance == (90.0 if consults else None), j.job_id


# --- training seed capacity (section 10) -----------------------------------------------------------

def test_training_seed_exhaustion_policy_is_resolved_to_error_and_no_job_leaves_it_pending():
    from marla.campaign.protocol import TRAINING_SEED_EXHAUSTION_POLICY, DecisionRegistry

    assert TRAINING_SEED_EXHAUSTION_POLICY == "error"
    assert DecisionRegistry().resolve("training_seed_exhaustion_policy") == "error"
    for name in FROZEN_CAMPAIGNS:
        for job in build_plan(frozen_campaign_spec(name)):
            assert "training_seed_exhaustion_policy" not in job.pending_parameters


@pytest.mark.parametrize("name", sorted(FROZEN_CAMPAIGNS))
def test_frozen_campaign_training_streams_hold_the_conservative_requirement(name):
    from marla.campaign.planner import validate_seed_capacity

    assert validate_seed_capacity(name) == []


def test_seed_capacity_check_reports_an_insufficient_stream(tmp_path):
    import shutil

    from marla.campaign.planner import validate_seed_capacity
    from marla.scenarios import benchmark_dir

    seeds = tmp_path / "seeds"
    shutil.copytree(benchmark_dir() / "seeds", seeds)
    path = seeds / "hard_train.csv"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [lines[0]] + [ln for ln in lines[1:] if ln.split(",")[2] != "1"] + \
        [ln for ln in lines[1:] if ln.split(",")[2] == "1"][:200]
    path.write_text("".join(kept), encoding="utf-8")
    problems = validate_seed_capacity("P1+-03", seeds_dir=seeds)
    assert len(problems) == 1 and problems[0].startswith("hard stream 1: 200 certified seeds <")


def test_planned_checkpoint_paths_are_the_run_directories_training_writes():
    from marla.campaign.job_configs import run_directory

    for name, jobs in PLANS.items():
        by_id = {j.job_id: j for j in jobs}
        for j in jobs:
            if j.kind in ("pretrain", "independent", "assisted"):
                assert j.outputs == [f"{run_directory('runs', name, j)}/checkpoint.pt"]
            if j.kind in ("independent", "assisted"):
                assert j.inputs["warm_start"] == by_id[j.depends_on[0]].outputs[0]
