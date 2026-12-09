"""The recommended research configuration (examples/recommended_{assisted,baseline}.yaml)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from marla.config.loader import load_config
from marla.config.models import DEFAULT_PLAN_MAKER_MODEL
from marla.learning.recurrent_policy import RecurrentPolicy
from marla.learning.rollout import ConsultationOptions

REPO = Path(__file__).resolve().parents[1]
ASSISTED = REPO / "examples/recommended_assisted.yaml"
BASELINE = REPO / "examples/recommended_baseline.yaml"


@pytest.mark.parametrize("path", [ASSISTED, BASELINE])
def test_recommended_rl_architecture(path):
    policy = load_config(path).policy
    assert policy.completion_predictor.enabled
    assert policy.action_history.enabled  # host-specific RL action memory stays on
    assert policy.stop_head.exploration_features.enabled
    assert not policy.stop_head.supervision.enabled  # no privileged stop supervision
    assert policy.ppo.stop_entropy_coefficient is None  # original entropy configuration
    assert not policy.action_evidence.enabled and not policy.information_gain.enabled
    assert not policy.query_gate.context_features


@pytest.mark.parametrize("path", [ASSISTED, BASELINE])
def test_recommended_finish_reward_is_the_target_dependent_one(path):
    objective = load_config(path).objective
    assert (objective.successful_finish_reward, objective.premature_finish_base_reward,
            objective.premature_finish_missing_fraction_coefficient) == (5.0, -2.0, -3.0)


def test_recommended_advisory_interface():
    config = load_config(ASSISTED)
    consultation = config.consultation
    assert consultation.mode == "learned"
    assert consultation.subnet_scan_status.enabled
    assert not consultation.action_history.enabled  # chronological Plan Maker history off
    assert not consultation.subnet_discouragement.enabled
    options = ConsultationOptions.from_config(consultation)
    assert options.subnet_scan_status and options.history_max_actions is None and not options.subnet_discouragement
    model = config.agents[0].model
    assert model.name == DEFAULT_PLAN_MAKER_MODEL  # default Plan Maker unchanged


def test_baseline_and_assisted_differ_only_in_consultation():
    assisted, baseline = (yaml.safe_load(p.read_text()) for p in (ASSISTED, BASELINE))
    assert baseline["consultation"] == {"mode": "disabled"}
    assert "gatekeeper" not in baseline and "agents" not in baseline
    for block in ("policy", "environment", "objective", "execution", "metrics", "reproducibility", "device"):
        assert assisted[block] == baseline[block], block
    assert assisted["experiment"]["seed"] == baseline["experiment"]["seed"]


def test_no_stop_threshold_is_hardcoded():
    # The deterministic stop threshold is selected per checkpoint on validation realizations.
    for path in (ASSISTED, BASELINE):
        assert "stop_threshold" not in path.read_text().split("#")[0]
        assert "threshold" not in yaml.safe_dump(yaml.safe_load(path.read_text()))


@pytest.mark.parametrize("path, consultation", [(BASELINE, False), (ASSISTED, True)])
def test_recommended_policies_build(path, consultation):
    policy = RecurrentPolicy(load_config(path).policy, consultation_enabled=consultation)
    assert policy.stop_exploration_enabled
    assert (getattr(policy, "query_gate", None) is not None) == consultation
