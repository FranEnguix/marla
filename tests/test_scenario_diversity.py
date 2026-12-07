"""Scenario diversity and randomization audit (marla.scenario.diversity)."""

from __future__ import annotations

import json
import math
from collections import Counter

import pytest
from typer.testing import CliRunner

from marla.cli import app
from marla.environment.scenario_realization import ScenarioRealizer
from marla.learning.rollout import EVAL_SEED_OFFSET
from marla.scenario.diversity import (
    _majority_accuracy,
    _top_exploit_accuracy,
    audit_realizations,
    check_reproducibility,
    entropy_bits,
    growth_grid,
    host_configuration,
    realization_overlap,
    realize_all,
    seed_stream_overlap,
    training_episode_seeds,
)
from marla.scenarios import diagnostic_scenario_path

MULTI = diagnostic_scenario_path("evidence_c_multi_target.v2.yaml")
MICRO_D = diagnostic_scenario_path("micro_d_exploration_frontier.v2.yaml")


def test_entropy_and_majority_predictor():
    assert entropy_bits([1, 1]) == pytest.approx(1.0)
    assert entropy_bits([5]) == 0.0 and entropy_bits([]) == 0.0
    train = [("a", 1), ("a", 1), ("b", 0), ("b", 0), ("b", 0)]
    test = [("a", 1), ("b", 0), ("c", 0)]  # unseen key -> global majority (0)
    assert _majority_accuracy(train, test) == (1.0, pytest.approx(2 / 3))
    exploit_train = [("a", ("e1",)), ("a", ("e1", "e2")), ("b", ("e2",)), ("b", ("e2",)), ("b", ())]
    exploit_test = [("a", ("e1",)), ("b", ("e1",)), ("b", ("e2", "e1"))]
    assert _top_exploit_accuracy(exploit_train, exploit_test) == (pytest.approx(2 / 3), pytest.approx(1 / 3))
    assert growth_grid(1000)[0] == 1 and growth_grid(1000)[-1] == 1000
    assert growth_grid(1000) == sorted(set(growth_grid(1000)))


def test_audit_matches_a_direct_count_of_the_realizations():
    realizations = realize_all(MULTI, range(60))
    report = audit_realizations(realizations)
    assert report["realizations"] == 60
    assert report["distinct_realizations"] == len({r.realization_fingerprint for r in realizations})
    targets = Counter(len(r.sensitive_hosts) for r in realizations)
    assert report["target_count_distribution"] == {str(k): v / 60 for k, v in sorted(targets.items())}
    growth = report["growth"]
    assert growth[-1]["seeds"] == 60 and growth[-1]["distinct_realizations"] == report["distinct_realizations"]
    assert all(a["distinct_realizations"] <= b["distinct_realizations"] for a, b in zip(growth, growth[1:]))
    # every address statistic is a probability over the realizations containing it
    host_1_0 = [h for r in realizations for h in r.hosts if h.key == "host-1-0"]
    stats = report["positions"]["host-1-0"]
    assert stats["presence_rate"] == len(host_1_0) / 60
    assert stats["p_sensitive"] == sum(h.sensitive for h in host_1_0) / len(host_1_0)
    assert math.isclose(sum(stats["p_os"].values()), 1.0)
    configurations = Counter(host_configuration(h) for h in host_1_0)
    assert stats["configuration_entropy_bits"] == pytest.approx(entropy_bits(configurations.values()))
    # roles: multi's internal subnet (source 2) is always sensitive, wherever it is permuted to
    assert report["roles"]["role-2-0"]["p_sensitive"] == 1.0
    assert set(report["subnet_permutation_distribution"]) == {"0,1,2", "0,2,1"}
    assert report["subnet_size_distribution_by_role"] == {"1": {"2": 1.0}, "2": {"2": 1.0}}
    # exploitability is service presence plus a matching OS, never presence alone
    applicable = sum("e_drupal" in {a.name for a in h.applicable_exploits} for h in host_1_0) / len(host_1_0)
    assert stats["p_exploit_applicable"]["e_drupal"] == applicable <= stats["p_service"]["80_linux_drupal"]
    no_exploit = sum(not h.applicable_exploits for h in host_1_0) / len(host_1_0)
    assert stats["p_no_exploit"] == no_exploit
    regeneration = report["target_count_by_regeneration"]
    assert regeneration["first_attempt"]["realizations"] + regeneration["regenerated"]["realizations"] == 60
    predictors = report["identity_predictors"]["sensitive"]
    assert 0.0 <= predictors["accuracy_from_role"] <= 1.0
    assert predictors["test_hosts"] == sum(len(r.hosts) for r in realizations if r.requested_seed % 2 == 1)


def test_reproducibility_checks_pass_for_the_real_pipeline():
    result = check_reproducibility(MICRO_D, [0, 1, 2], hash_seeds=("7",))
    assert result["all_passed"], result["checks"]
    assert set(result["checks"]) >= {"repeat_same_realizer", "fresh_realizer_per_seed", "interleaved_streams",
                                     "after_steps_of_another_episode", "pythonhashseed_7"}


def test_training_seed_streams_and_split_overlap():
    seeds = training_episode_seeds(11, num_envs=2, episodes_per_env=3)
    assert seeds == [11, 12, 13, 10_000_011, 10_000_012, 10_000_013]
    overlap = seed_stream_overlap([11, 12], num_envs=4, episodes_per_env=100,
                                  splits={"test": (3_000_000_000, 200)}, periodic_eval_episodes=30)
    matrix = overlap["overlap_fraction_of_row"]
    # adjacent training seeds share all but one episode seed per stream
    assert matrix["train_seed_11"]["train_seed_12"] == pytest.approx(99 / 100)
    assert matrix["train_seed_11"]["test"] == 0 and matrix["train_seed_11"]["periodic_eval"] == 0
    assert overlap["sizes"]["periodic_eval"] == 30 and min(range(EVAL_SEED_OFFSET, EVAL_SEED_OFFSET + 30)) > 0


def test_realization_overlap_counts_identical_networks():
    fingerprint = ScenarioRealizer(MICRO_D).realize(3).realization_fingerprint
    result = realization_overlap(MICRO_D, {"a": [3, 3], "b": [3, 4]})
    assert result["fraction_of_row_episodes_seen_in_column"]["a"]["b"] == 1.0
    assert result["distinct"]["a"] == 1 and fingerprint


def test_cli_writes_one_report_per_scenario(tmp_path):
    result = CliRunner().invoke(app, ["scenario", "audit", str(MICRO_D), "--seeds", "0-9", "-o", str(tmp_path),
                                      "--reproducibility-seeds", "2"])
    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path / "micro_d_exploration_frontier.v2.json").read_text())
    assert report["realizations"] == 10 and report["reproducibility"]["all_passed"]
