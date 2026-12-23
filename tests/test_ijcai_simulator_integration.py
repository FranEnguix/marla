"""Collector-level checks of the IJCAI evaluation controls on a real (tiny)
NASimEmu scenario with a scripted Plan Maker (no model, no network).

These need simulator rollouts, so the offline guard used while experiments
were prohibited defers them; run them with plain ``pytest -m integration``
once simulator execution is allowed."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import torch

import marla.evaluation.checkpoint_eval as checkpoint_eval
from marla.config.loader import load_config
from marla.evaluation.consultation_strategy import StrategySpec
from marla.evaluation.overrides import EvaluationOverrides
from marla.evaluation.sampling import EvaluationPolicyMode
from marla.scenarios.seed_collection import SeedCollection, SeedEntry
from tests.support import eval_trajectory as et

pytestmark = pytest.mark.integration
REPO = Path(__file__).resolve().parents[1]
SCENARIO = str((REPO / "tests/data/scenarios/sm_entry_dmz_one_target.v2.yaml").resolve())


def _run(coro):
    return asyncio.run(coro)


def _patch_consultant(monkeypatch):
    consultant = et.ScriptedConsultant()
    monkeypatch.setattr(checkpoint_eval, "_build_consult_fn", lambda *a, **k: consultant)
    return consultant


def test_episode_cap_runs_exactly_n_episodes(tmp_path):
    run = et.make_run_dir(tmp_path, REPO, SCENARIO, consultation=False)
    res = _run(checkpoint_eval.evaluate_checkpoint(run, 801, 3, episode_cap=True))
    assert len(res.summaries) == 3 and not res.incomplete
    assert {r.episode_id for r in res.records} == {s.episode_id for s in res.summaries}


def test_no_query_condition_never_consults_or_loads_a_plan_maker(tmp_path, monkeypatch):
    run = et.make_run_dir(tmp_path, REPO, SCENARIO, consultation=True)
    monkeypatch.setattr(checkpoint_eval, "_build_consult_fn", lambda *a, **k: pytest.fail("Plan Maker built"))
    res = _run(checkpoint_eval.evaluate_checkpoint(run, 801, 2, overrides=EvaluationOverrides(query_mode="never"),
                                                   episode_cap=True))
    assert not any(r.sampled_query for r in res.records)
    assert all(r.consultation_cost == 0.0 for r in res.records)


def test_predefined_random_strategy_and_budget_on_assisted_checkpoint(tmp_path, monkeypatch):
    run = et.make_run_dir(tmp_path, REPO, SCENARIO, consultation=True)
    _patch_consultant(monkeypatch)
    ov = EvaluationOverrides(query_mode="predefined", query_strategy=StrategySpec("random", probability=1.0),
                             consultation_allowance_gpu_seconds=0.0)
    res = _run(checkpoint_eval.evaluate_checkpoint(run, 801, 2, overrides=ov, episode_cap=True,
                                                   policy_mode=EvaluationPolicyMode.STOCHASTIC_POLICY))
    # an allowance of 0 GPU-seconds refuses every consultation
    assert not any(r.sampled_query for r in res.records)
    assert any(r.budget_refused for r in res.records if not r.stop_selected)
    assert res.controls["query_strategy"] == {"kind": "random", "probability": 1.0}


def test_condition_b_end_to_end_with_scripted_advisor(tmp_path, monkeypatch):
    run = et.make_run_dir(tmp_path, REPO, SCENARIO, consultation=False)
    config = load_config(run / "config.yaml")
    # make the run comply with the B requirements (no previous-query input)
    import yaml

    raw = yaml.safe_load((run / "config.yaml").read_text())
    raw["policy"]["recurrent"]["previous_query_input"] = False
    raw["policy"]["recurrent"]["previous_reward_input"] = "environment"
    (run / "config.yaml").write_text(yaml.safe_dump(raw))
    advisor = load_config(REPO / "examples/ijcai/assisted.yaml")
    _patch_consultant(monkeypatch)
    ov = EvaluationOverrides(query_mode="predefined", query_strategy=StrategySpec("random", probability=0.5),
                             gate_available=False, fixed_trust=0.5)
    res = _run(checkpoint_eval.evaluate_checkpoint(run, 801, 2, overrides=ov, advisor_config=advisor,
                                                   episode_cap=True, condition="inference_assistance"))
    queried = [r for r in res.records if r.sampled_query]
    assert queried and all(r.beta == 0.5 for r in queried if r.plan_maker_validation_status == "accepted")
    assert all(r.old_query_probability is None for r in res.records)
    assert res.inference_assistance["advice_scale"]["mode"] == "fixed"
    del config


def test_seed_collection_reproduces_realization_seeds(tmp_path):
    run = et.make_run_dir(tmp_path, REPO, SCENARIO, consultation=False)
    from marla.environment.nasimemu_adapter import NasimEmuAdapter

    adapter = NasimEmuAdapter(scenario=SCENARIO, max_episode_steps=et.MAX_EPISODE_STEPS)
    entries = []
    for i, seed in enumerate((801, 802)):
        adapter.reset(seed=seed)
        entries.append(SeedEntry(i, "test", 0, seed, int(adapter.realization_seed), 0, f"x{i}", f"y{i}"))
    collection = SeedCollection("synthetic", "0" * 64, "test", tuple(entries))
    res = _run(checkpoint_eval.evaluate_checkpoint(run, 0, 2, seed_collection=collection, episode_cap=True))
    assert [s.seed for s in res.summaries] == [801, 802]
    assert [s.seed_collection_index for s in res.summaries] == [0, 1]
    bad = SeedCollection("synthetic", "0" * 64, "test", (SeedEntry(0, "test", 0, 801, -1, 0, "x", "y"),))
    with pytest.raises(RuntimeError, match="not reproduced"):
        _run(checkpoint_eval.evaluate_checkpoint(run, 0, 1, seed_collection=bad, episode_cap=True))


def test_advice_ignored_keeps_the_base_distribution(tmp_path, monkeypatch):
    run = et.make_run_dir(tmp_path, REPO, SCENARIO, consultation=True)
    _patch_consultant(monkeypatch)
    ov = EvaluationOverrides(query_mode="always", advice_application="ignore")
    res = _run(checkpoint_eval.evaluate_checkpoint(run, 801, 1, overrides=ov, episode_cap=True))
    for r in res.records:
        if r.sampled_query and not r.stop_selected:
            assert torch.equal(r.final_logits, r.base_logits)
