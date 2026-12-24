"""ijcai-v4 protocol amendment (Reduced 3): version identity, Easy excluded from the active
campaigns, the v3 campaigns preserved, job / cell / episode counts, matched checkpoints,
nested fallback test prefixes, paired test subsets, LLM-free calibration on validation data
only, serialization and the execution guards. Planning only: no simulator, no LLM, no GPU."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from marla.campaign.planner import (
    ACTIVE_CAMPAIGNS,
    CELLS_PER_REPLICATE,
    FROZEN_CAMPAIGNS,
    HISTORICAL_CAMPAIGNS,
    PRIMARY_CAMPAIGN,
    V3_CAMPAIGNS,
    V4_CAMPAIGNS,
    ExecutionRefusedError,
    Job,
    assert_planning_only,
    build_plan,
    campaign_protocol_version,
    evaluation_cells_per_replicate,
    frozen_campaign_spec,
    plan_hash,
    protocol_identity,
    validate_fallback_nesting,
    validate_frozen_plan,
)
from marla.campaign.protocol import (
    ACTIVE_DIFFICULTIES,
    CONDITIONS,
    DIFFICULTIES,
    IJCAI_RESEARCH_CONFIG_VERSION,
    PREVIOUS_RESEARCH_CONFIG_VERSIONS,
    PROTOCOL_DIFFICULTIES,
    protocol_summary,
)

PLANS = {name: build_plan(frozen_campaign_spec(name)) for name in V4_CAMPAIGNS}
R3 = PLANS["Reduced-3"]
RETAINED = ("medium", "hard", "very_hard")


def _test_cells(jobs):
    return [j for j in jobs if j.kind == "evaluation" and j.split == "test"]


# --- version identity -----------------------------------------------------------------------------

def test_protocol_version_is_v4_and_v3_is_recorded_as_previous():
    assert IJCAI_RESEARCH_CONFIG_VERSION == "ijcai-v4"
    assert PREVIOUS_RESEARCH_CONFIG_VERSIONS == ("ijcai-v2", "ijcai-v3")
    summary = protocol_summary()
    assert summary["version"] == "ijcai-v4" and summary["difficulties"] == list(RETAINED)
    assert summary["benchmark_families"] == list(DIFFICULTIES)


def test_each_frozen_campaign_carries_its_own_protocol_version():
    assert PRIMARY_CAMPAIGN == "Reduced-3" and ACTIVE_CAMPAIGNS == ("Reduced-3", "Reduced-4", "Reduced-5")
    assert HISTORICAL_CAMPAIGNS == ("P1+-03", "P1+-02", "P1+-01")
    for name in V4_CAMPAIGNS:
        assert campaign_protocol_version(name) == "ijcai-v4" == protocol_identity(name)["research_config_version"]
    for name in V3_CAMPAIGNS:
        assert campaign_protocol_version(name) == "ijcai-v3" == protocol_identity(name)["research_config_version"]
    assert campaign_protocol_version(None) == IJCAI_RESEARCH_CONFIG_VERSION


def test_provenance_records_the_campaign_protocol_version():
    from marla.campaign.provenance import research_config_version

    assert research_config_version("Reduced-3") == "ijcai-v4"
    assert research_config_version("P1+-03") == "ijcai-v3"


# --- Easy excluded; v3 preserved -----------------------------------------------------------------

def test_easy_is_a_benchmark_family_but_not_an_active_difficulty():
    assert DIFFICULTIES == ("easy", "medium", "hard", "very_hard")  # seed derivation order unchanged
    assert ACTIVE_DIFFICULTIES == RETAINED == PROTOCOL_DIFFICULTIES["ijcai-v4"]
    for name, jobs in PLANS.items():
        assert {j.difficulty for j in jobs} == set(RETAINED), name
        assert not any("easy" in j.job_id for j in jobs), name


def test_v3_campaigns_keep_all_four_families_and_their_historical_plan_hashes():
    # plan hashes of research/ijcai/final_preparation/plans (generated before the amendment)
    expected = {
        "P1+-03": "1dd8251ce1a7f657d10b5077ddead3d98513984eae79cf4530a334610c2badc1",
        "P1+-02": "4b8110f9450bb34096c6218ff94c395c3d3fdcd13966013ee77487dd7983aed7",
        "P1+-01": "98bcbd8a866484e46d8cb05594548a3723f2b090203f59c54aa41c437591b1cb",
    }
    for name, h in expected.items():
        jobs = build_plan(frozen_campaign_spec(name))
        assert plan_hash(jobs) == h
        assert {j.difficulty for j in jobs} == set(DIFFICULTIES)
        assert validate_frozen_plan(jobs, name) == []
        assert len(_test_cells(jobs)) == 3 * CELLS_PER_REPLICATE["ijcai-v3"] == 66


def test_retained_families_keep_their_v3_seeds_and_jobs():
    """Removing Easy changes nothing on Medium/Hard/Very Hard except the test-episode count."""
    v3 = {j.job_id: j for j in build_plan(frozen_campaign_spec("P1+-02"))}  # 40 test episodes, like Reduced-3
    for j in R3:
        if j.kind == "calibration":
            continue
        a = json.loads(json.dumps(j.as_dict()).replace("ijcai_Reduced-3", "ijcai_X"))
        b = json.loads(json.dumps(v3[j.job_id].as_dict()).replace("ijcai_P1+-02", "ijcai_X"))
        assert a == b, j.job_id


# --- counts ------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(V4_CAMPAIGNS))
def test_v4_plans_validate(name):
    assert validate_frozen_plan(PLANS[name], name) == []


def test_reduced3_training_jobs():
    kinds = Counter(j.kind for j in R3)
    assert (kinds["pretrain"], kinds["independent"], kinds["assisted"]) == (9, 9, 9)
    assert sum(kinds[k] for k in ("pretrain", "independent", "assisted")) == 27
    assert kinds["calibration"] == 3
    assert all(j.steps == 65536 for j in R3 if j.kind == "pretrain")
    assert all(j.steps == 4096 for j in R3 if j.kind in ("independent", "assisted"))


@pytest.mark.parametrize("name,per_cell", sorted(V4_CAMPAIGNS.items()))
def test_v4_evaluation_cells_and_episode_distribution(name, per_cell):
    cells = _test_cells(PLANS[name])
    assert evaluation_cells_per_replicate(name) == 18
    assert len(cells) == 54
    assert sum(j.experiment == "principal" for j in cells) == 36
    assert sum(j.experiment != "principal" for j in cells) == 18
    assert all(j.episodes == per_cell for j in cells)
    assert sum(j.episodes for j in cells) == 54 * per_cell  # 2,160 / 1,620 / 1,080
    by = Counter()
    for j in cells:
        key = CONDITIONS[j.condition].label if j.experiment == "principal" else "controls"
        by[(j.difficulty, key)] += j.episodes
    n = 3 * per_cell
    for d in RETAINED:
        for label in "ABCD":
            assert by[(d, label)] == n
    assert by[("medium", "controls")] == by[("hard", "controls")] == 3 * n
    assert by[("very_hard", "controls")] == 0


def test_reduced3_scientific_test_episodes_are_2160():
    assert sum(j.episodes for j in _test_cells(R3)) == 2160
    validation = [j for j in R3 if j.kind == "evaluation" and j.split == "validation"]
    assert len(validation) == 18 and all(j.episodes == 50 and not j.llm for j in validation)


def test_no_duplicate_jobs():
    for jobs in PLANS.values():
        ids = [j.job_id for j in jobs]
        assert len(ids) == len(set(ids))
        keys = [(j.kind, j.difficulty, j.replicate, j.condition, j.mode, j.split, j.experiment,
                 json.dumps(j.controls, sort_keys=True)) for j in jobs]
        assert len(keys) == len(set(keys))


# --- checkpoints, pairing, calibration ---------------------------------------------------------

def test_matched_checkpoint_dependencies():
    by_id = {j.job_id: j for j in R3}
    for d in RETAINED:
        parents = set()
        for r in range(3):
            ind, ass = by_id[f"independent_{d}_r{r}"], by_id[f"assisted_{d}_r{r}"]
            assert ind.depends_on == ass.depends_on == [f"pretrain_{d}_r{r}"]
            assert ind.seeds == ass.seeds and ind.steps == ass.steps
            parents.add(ind.depends_on[0])
        assert len(parents) == 3  # independent parents across replicates
    for j in _test_cells(R3):
        src = by_id[j.depends_on[0]]
        if j.experiment == "principal":
            expected = "independent" if CONDITIONS[j.condition].training == "independent" else "assisted"
        else:
            expected = "assisted"  # every mechanism control reuses D's checkpoint
        assert src.kind == expected, j.job_id
        assert src.replicate == j.replicate and src.difficulty == j.difficulty


def test_controls_reuse_d_checkpoint_and_add_no_training():
    controls = [j for j in _test_cells(R3) if j.experiment != "principal"]
    assert {j.difficulty for j in controls} == {"medium", "hard"}
    assert Counter(j.experiment for j in controls) == {"EXP2-adaptive": 12, "EXP2-trust": 6}
    by_id = {j.job_id: j for j in R3}
    for j in controls:
        d_cell = by_id[f"eval_assisted_full_stochastic_test_{j.difficulty}_r{j.replicate}"]
        assert j.depends_on[0] == d_cell.depends_on[0]  # the assisted checkpoint
        if j.controls.get("probability") == "condition_b_calibration":  # random control: B's calibrated rate
            assert j.depends_on[1:] == [f"calibrate_condition_b_{j.difficulty}"]
        else:
            assert len(j.depends_on) == 1


def test_all_conditions_share_identical_paired_test_subsets():
    for jobs in PLANS.values():
        for d in RETAINED:
            for r in range(3):
                cells = [j for j in _test_cells(jobs) if j.difficulty == d and j.replicate == r]
                assert len({json.dumps(j.seeds, sort_keys=True) for j in cells}) == 1
            seeds = {(j.seeds["collection"], j.seeds["first_rows"]) for j in _test_cells(jobs) if j.difficulty == d}
            assert seeds == {(f"marla-benchmark://{d}_test.csv", _test_cells(jobs)[0].episodes)}


def test_pairing_violation_is_detected():
    bad = [Job(**{**j.as_dict(), "seeds": {**j.seeds, "first_rows": 39}}) if (
        j.job_id == "eval_baseline_stochastic_test_hard_r1") else j for j in R3]
    problems = validate_frozen_plan(bad, "Reduced-3")
    assert any("paired test subset" in p for p in problems)


def test_an_easy_job_in_a_v4_plan_is_rejected():
    v3 = build_plan(frozen_campaign_spec("P1+-02"))
    stray = [j for j in v3 if j.difficulty == "easy"]
    problems = validate_frozen_plan(R3 + stray, "Reduced-3")
    assert any("outside the ijcai-v4 campaign" in p for p in problems)


def test_calibration_uses_only_llm_free_baseline_validation_runs():
    by_id = {j.job_id: j for j in R3}
    cal = [j for j in R3 if j.kind == "calibration"]
    assert {j.difficulty for j in cal} == set(RETAINED)
    for c in cal:
        assert not c.llm
        sources = [by_id[s] for s in c.depends_on]
        assert len(sources) == 3
        assert all(s.kind == "evaluation" and s.split == "validation" and s.condition == "baseline" and not s.llm
                   for s in sources)
        dependents = [j for j in R3 if c.job_id in j.depends_on]
        assert dependents and all(j.split == "test" for j in dependents)
        assert {j.condition for j in dependents if j.experiment == "principal"} == {"inference_assistance"}
        assert all(j.experiment == "principal" or j.controls.get("probability") == "condition_b_calibration"
                   for j in dependents)


# --- fallbacks -----------------------------------------------------------------------------------

def test_fallbacks_are_nested_prefixes():
    assert validate_fallback_nesting(PLANS["Reduced-3"], PLANS["Reduced-4"]) == []
    assert validate_fallback_nesting(PLANS["Reduced-3"], PLANS["Reduced-5"]) == []
    assert validate_fallback_nesting(PLANS["Reduced-4"], PLANS["Reduced-5"]) == []
    assert validate_fallback_nesting(PLANS["Reduced-5"], PLANS["Reduced-3"])  # not the reverse
    assert validate_fallback_nesting(PLANS["Reduced-3"], build_plan(frozen_campaign_spec("P1+-02")))


def test_fallback_test_episode_counts():
    assert [V4_CAMPAIGNS[n] for n in ACTIVE_CAMPAIGNS] == [40, 30, 20]
    assert [sum(j.episodes for j in _test_cells(PLANS[n])) for n in ACTIVE_CAMPAIGNS] == [2160, 1620, 1080]


# --- serialization and guards ------------------------------------------------------------------

def test_plans_serialize_round_trip_and_hash_stably():
    for name, jobs in PLANS.items():
        text = json.dumps([j.as_dict() for j in jobs], sort_keys=True)
        again = [Job(**d) for d in json.loads(text)]
        assert plan_hash(again) == plan_hash(jobs) == plan_hash(build_plan(frozen_campaign_spec(name)))
        assert all(j.status == "planned" for j in jobs)


def test_unknown_campaign_is_refused():
    with pytest.raises(ValueError):
        frozen_campaign_spec("Reduced 3")
    assert set(FROZEN_CAMPAIGNS) == set(V3_CAMPAIGNS) | set(V4_CAMPAIGNS)


def test_planning_refuses_execution_requests(monkeypatch):
    monkeypatch.delenv("MARLA_CAMPAIGN_EXECUTE", raising=False)
    assert_planning_only([])
    with pytest.raises(ExecutionRefusedError):
        assert_planning_only(["--launch"])
    monkeypatch.setenv("MARLA_CAMPAIGN_EXECUTE", "1")
    with pytest.raises(ExecutionRefusedError):
        assert_planning_only([])


def test_campaign_commands_refuse_an_unauthorized_reduced_campaign(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from marla.campaign.executor import AUTHORIZATION_ENV_VAR
    from marla.cli import app

    monkeypatch.delenv(AUTHORIZATION_ENV_VAR, raising=False)
    result = CliRunner().invoke(app, ["campaign", "calibrate", "Reduced-3", "medium", "--launch-dir", str(tmp_path)])
    assert result.exit_code == 3
    monkeypatch.setenv(AUTHORIZATION_ENV_VAR, "P1+-03")  # authorizing a v3 campaign does not authorize v4
    result = CliRunner().invoke(app, ["campaign", "calibrate", "Reduced-3", "medium", "--launch-dir", str(tmp_path)])
    assert result.exit_code == 3
    assert not (tmp_path / "calibration").exists()
