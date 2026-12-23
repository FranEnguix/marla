"""IJCAI research configuration: fixed advice scale, recurrent-input consistency,
checkpoint metadata and compatibility (synthetic; no simulator, no model)."""

from __future__ import annotations

import math

import pytest
import torch
import yaml

from marla.campaign.protocol import LN2, check_research_config
from marla.config.loader import config_hash, load_config, parse_config, redacted_config_dict
from marla.config.models import AdviceScaleConfig
from marla.learning.advice import AdviceScale
from marla.learning.checkpoint import (
    AdviceScaleMismatchError,
    RecurrentInputMismatchError,
    load_checkpoint,
    peek_checkpoint_metadata,
    recurrent_inputs_compatible,
    save_checkpoint,
)
from marla.learning.recurrent_policy import RecurrentPolicy, RecurrentState
from marla.learning.warm_start import warm_start_policy
from tests.support import ijcai_synthetic as syn

REPO = syn.REPO


def _assisted(**update):
    config = load_config(syn.ASSISTED)
    return config.model_copy(update=update) if update else config


@pytest.mark.parametrize("path", [syn.INDEPENDENT, syn.ASSISTED])
def test_ijcai_templates_comply_with_the_frozen_design(path):
    assert check_research_config(load_config(path)) == []


def test_fixed_advice_scale_is_ln2_deterministic_and_seed_independent():
    values = []
    for seed in (0, 1, 12345):
        torch.manual_seed(seed)
        policy = RecurrentPolicy(_assisted().policy, consultation_enabled=True)
        values.append(float(policy.advice_scale()))
    assert values == [LN2, LN2, LN2] or all(math.isclose(v, LN2, rel_tol=0, abs_tol=1e-7) for v in values)
    assert policy.advice_scale.is_fixed


def test_fixed_advice_scale_is_excluded_from_parameters_and_optimizer():
    policy = RecurrentPolicy(_assisted().policy, consultation_enabled=True)
    names = [n for n, _ in policy.named_parameters()]
    assert not any(n.startswith("advice_scale.") for n in names)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1.0)
    before = float(policy.advice_scale())
    loss = sum(p.sum() for p in policy.parameters()) + policy.advice_scale()
    loss.backward()
    optimizer.step()
    assert float(policy.advice_scale()) == before


def test_learned_advice_scale_keeps_its_historical_parameter():
    scale = AdviceScale()
    assert not scale.is_fixed and "alpha_bar" in dict(scale.named_parameters())
    assert math.isclose(float(scale()), LN2, rel_tol=1e-6)
    assert scale.semantics() == {"mode": "learned"}


def test_advice_scale_config_validation_and_round_trip():
    with pytest.raises(ValueError):
        AdviceScaleConfig(mode="fixed")
    with pytest.raises(ValueError):
        AdviceScaleConfig(mode="fixed", value=0.0)
    with pytest.raises(ValueError):
        AdviceScaleConfig(mode="learned", value=1.0)
    config = load_config(syn.ASSISTED)
    reparsed = parse_config(yaml.safe_load(yaml.safe_dump(redacted_config_dict(config))))
    assert reparsed.policy.advice_scale == config.policy.advice_scale
    assert reparsed.policy.recurrent.previous_query_input is False
    assert config_hash(reparsed) == config_hash(config)


def test_default_fields_keep_historical_config_hashes():
    base = load_config(REPO / "examples/assisted.yaml")
    dumped = base.model_dump(mode="json")
    assert dumped["policy"]["advice_scale"] == {"mode": "learned", "value": None}
    explicit = parse_config({**redacted_config_dict(base)})
    assert config_hash(explicit) == config_hash(base)


def test_checkpoint_round_trip_records_fixed_scale_and_recurrent_semantics(tmp_path):
    config = _assisted()
    policy = RecurrentPolicy(config.policy, consultation_enabled=True)
    opt = torch.optim.Adam(policy.parameters())
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, policy, opt, 1, 10, config_hash(config))
    meta = peek_checkpoint_metadata(path)
    assert meta.advice_scale_semantics["mode"] == "fixed"
    # the buffer holds ln 2 in float32 (0.69314718...), the value actually applied
    assert meta.advice_scale_semantics["value"] == pytest.approx(LN2, abs=1e-7)
    assert meta.recurrent_input_semantics == {"previous_query_input": False, "previous_reward_input": "environment"}
    fresh = RecurrentPolicy(config.policy, consultation_enabled=True)
    load_checkpoint(path, fresh)
    assert float(fresh.advice_scale()) == float(policy.advice_scale())


def test_learned_scale_checkpoint_refuses_a_fixed_scale_policy(tmp_path):
    learned = load_config(REPO / "examples/assisted.yaml")
    policy = RecurrentPolicy(learned.policy, consultation_enabled=True)
    path = tmp_path / "learned.pt"
    save_checkpoint(path, policy, torch.optim.Adam(policy.parameters()), 1, 10, "x")
    meta = peek_checkpoint_metadata(path)
    assert meta.advice_scale_semantics["mode"] == "learned"
    fixed_cfg = learned.policy.model_copy(update={"advice_scale": AdviceScaleConfig(mode="fixed", value=LN2)})
    with pytest.raises(AdviceScaleMismatchError):
        load_checkpoint(path, RecurrentPolicy(fixed_cfg, consultation_enabled=True))


def test_previous_query_input_is_zeroed_for_the_gru():
    config = _assisted()
    policy = RecurrentPolicy(config.policy, consultation_enabled=True)
    policy.eval()
    assert policy.recurrent_query_input(True) == 0.0
    rstate = policy.initial_recurrent_state()
    with_q = RecurrentState(z=rstate.z, previous_action_embedding=rstate.previous_action_embedding,
                            previous_reward=0.3, previous_query=1.0)
    without_q = RecurrentState(z=rstate.z, previous_action_embedding=rstate.previous_action_embedding,
                               previous_reward=0.3, previous_query=0.0)
    a, b = syn.step(policy, with_q), syn.step(policy, without_q)
    assert torch.equal(a.z, b.z) and torch.equal(a.base_logits, b.base_logits)


def test_historical_policy_still_feeds_the_query_indicator():
    hist = load_config(REPO / "examples/assisted.yaml")
    policy = RecurrentPolicy(hist.policy, consultation_enabled=True)
    assert policy.recurrent_query_input(True) == 1.0


def test_recurrent_input_compatibility_rule():
    assert recurrent_inputs_compatible({"previous_query_input": False}, True, False)
    # a never-consulting checkpoint always saw q = 0, so it may be used either way
    assert recurrent_inputs_compatible({"previous_query_input": True}, False, False)
    assert not recurrent_inputs_compatible({"previous_query_input": True}, True, False)


def test_assisted_checkpoint_with_query_input_refuses_a_no_query_input_policy(tmp_path):
    hist = load_config(REPO / "examples/assisted.yaml")
    hist_policy_cfg = hist.policy.model_copy(update={"advice_scale": AdviceScaleConfig(mode="fixed", value=LN2)})
    policy = RecurrentPolicy(hist_policy_cfg, consultation_enabled=True)
    path = tmp_path / "q.pt"
    save_checkpoint(path, policy, torch.optim.Adam(policy.parameters()), 1, 1, "x")
    target_cfg = hist_policy_cfg.model_copy(
        update={"recurrent": hist_policy_cfg.recurrent.model_copy(update={"previous_query_input": False})})
    with pytest.raises(RecurrentInputMismatchError):
        load_checkpoint(path, RecurrentPolicy(target_cfg, consultation_enabled=True))


def test_warm_start_from_independent_parent_into_fixed_scale_assisted_policy(tmp_path):
    independent = load_config(syn.INDEPENDENT)
    parent = RecurrentPolicy(independent.policy)
    path = tmp_path / "parent.pt"
    save_checkpoint(path, parent, torch.optim.Adam(parent.parameters()), 4, 4096, config_hash(independent))
    target = RecurrentPolicy(_assisted().policy, consultation_enabled=True)
    report = warm_start_policy(path, target)
    assert report.target_advice_scale["mode"] == "fixed"
    assert report.target_advice_scale["value"] == pytest.approx(LN2, abs=1e-7)
    # the only advice-scale entry is the deterministic ln 2 buffer, never a learnable parameter
    assert [k for k in report.newly_initialized if k.startswith("advice_scale.")] in ([], ["advice_scale.fixed_alpha"])
    assert float(target.advice_scale()) == pytest.approx(LN2, abs=1e-7)
    for name, value in parent.state_dict().items():
        assert torch.equal(target.state_dict()[name], value)
