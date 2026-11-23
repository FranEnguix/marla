"""Reconnaissance support (policy.information_gain): information-gap features
u_t(a), the auxiliary information-gain predictor, its supervision on observed
transitions, and the unchanged stop/FINISH architecture."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import torch
from nasimemu.nasim.envs.utils import AccessLevel

from marla.config.loader import ConfigError, config_hash, load_config, parse_config
from marla.environment.action_context import (
    INFORMATION_GAP_FEATURE_DIM,
    EpisodeActionMemory,
    FailureCategory,
    ObservedActionOutcome,
)
from marla.environment.actions import ActionDescriptor
from marla.environment.nasimemu_adapter import NasimEmuAdapter
from marla.environment.visible_facts import VisibleHostFacts
from marla.learning.checkpoint import PolicyRepresentationMismatchError, load_checkpoint, save_checkpoint
from marla.learning.information_gain import information_gain_loss
from marla.learning.ppo import SequenceChunk, _replay_chunk, optimize
from marla.learning.recurrent_policy import RecurrentPolicy
from marla.learning.rollout import RolloutCollector

REPO = Path(__file__).resolve().parents[1]
RECON = str(REPO / "src/marla/scenarios/diagnostic/recon_scan_beneficial.v2.yaml")


def facts(key, services=(), os_=(), access=AccessLevel.NONE):
    return VisibleHostFacts(target_key=key, reachable=True, compromised=False, access=access,
                            known_os=frozenset(os_), known_services=frozenset(services), known_processes=frozenset())


def exploit(host, name, service, os_="linux"):
    return ActionDescriptor(action_id=f"exploit:{host}:{name}", action_type="exploit", target_key=host,
                            parameters={"service": service, "os": os_})


SCAN = ActionDescriptor(action_id="service-scan:host-1-0", action_type="service_scan", target_key="host-1-0")
EXPLOITS = [exploit("host-1-0", "e_a", "svc_a"), exploit("host-1-0", "e_b", "svc_b"),
            exploit("host-1-0", "e_c", "svc_c", "windows")]


# --- information-gap features ------------------------------------------------------------------------


def test_gap_features_count_unknown_and_untried_prerequisites():
    memory = EpisodeActionMemory()
    gap = memory.information_gap_matrix([SCAN, *EXPLOITS], {"host-1-0": facts("host-1-0")})
    assert gap.shape == (4, INFORMATION_GAP_FEATURE_DIM)
    assert torch.allclose(gap, torch.tensor([[3 / 8, 3 / 8, 0.0]] * 4))  # host-level, same row for every action


def test_gap_features_after_a_scan_and_an_attempt():
    memory = EpisodeActionMemory()
    host = {"host-1-0": facts("host-1-0")}
    failed = ObservedActionOutcome(False, False, FailureCategory.UNSPECIFIED)
    memory.record(EXPLOITS[0], 0, host, failed)
    gap = memory.information_gap_matrix(EXPLOITS, host)
    assert gap[0].tolist() == [3 / 8, 2 / 8, 0.0]  # e_a tried: no longer "untried"
    scanned = {"host-1-0": facts("host-1-0", services=("svc_b",), os_=("linux",))}
    memory.record(SCAN, 1, scanned, ObservedActionOutcome(True, True, FailureCategory.NONE))
    gap = memory.information_gap_matrix(EXPLOITS, scanned)
    assert gap[0].tolist() == [0.0, 0.0, 1.0]  # nothing unknown; e_b fully confirmed and untried


def test_targetless_actions_have_zero_gap():
    finish = ActionDescriptor(action_id="finish", action_type="finish", target_key=None, is_finish=True)
    gap = EpisodeActionMemory().information_gap_matrix([finish], {})
    assert gap.tolist() == [[0.0] * INFORMATION_GAP_FEATURE_DIM]


# --- configuration -----------------------------------------------------------------------------------


def _config(enabled=True, evidence=True, history=True, coefficient=0.1):
    raw = load_config(REPO / "examples/baseline.yaml").model_dump(mode="json")
    raw["environment"]["scenario"] = RECON
    raw["environment"]["max_episode_steps"] = 30
    raw["policy"]["action_evidence"] = {"enabled": evidence}
    raw["policy"]["action_history"] = {"enabled": history}
    raw["policy"]["information_gain"] = {"enabled": enabled, "loss_coefficient": coefficient}
    return parse_config(raw)


def test_information_gain_requires_evidence_features_and_keeps_the_disabled_hash():
    with pytest.raises(ConfigError, match="action_evidence"):
        _config(evidence=False)
    with pytest.raises(ConfigError):
        _config(coefficient=-1.0)
    base = load_config(REPO / "examples/baseline.yaml").model_dump(mode="json")
    explicit = {**base, "policy": {**base["policy"], "information_gain": {"enabled": False, "loss_coefficient": 0.1}}}
    assert config_hash(parse_config(base)) == config_hash(parse_config(explicit))


# --- the predictor inside the policy -----------------------------------------------------------------


def _policies(seed=5):
    torch.manual_seed(seed)
    without = RecurrentPolicy(_config(enabled=False).policy)
    rng_after_without = torch.get_rng_state()
    torch.manual_seed(seed)
    with_gain = RecurrentPolicy(_config().policy)
    rng_after_with = torch.get_rng_state()
    return without, with_gain, rng_after_without, rng_after_with


def test_enabling_the_predictor_keeps_every_other_weight_and_the_rng_stream():
    without, with_gain, rng_without, rng_with = _policies()
    assert torch.equal(rng_without, rng_with)
    with_state = with_gain.state_dict()
    for name, tensor in without.state_dict().items():
        if name == "base_scorer.w_x":
            assert torch.equal(with_state[name][:, : tensor.shape[1]], tensor)
            assert torch.count_nonzero(with_state[name]) == 0
        else:
            assert torch.equal(with_state[name], tensor), name
    assert any(name.startswith("information_gain_head.") for name in with_state)


def _collect(policy, seed=3, steps=60):
    torch.manual_seed(seed)
    collector = RolloutCollector(NasimEmuAdapter(RECON, 30), policy, run_id="r", base_seed=seed)
    records, _ = asyncio.run(collector.collect(steps))
    return records


def test_initial_trajectory_is_identical_with_and_without_the_predictor():
    without, with_gain, _, _ = _policies()
    a = _collect(without)
    b = _collect(with_gain)
    assert [r.selected_action_index for r in a] == [r.selected_action_index for r in b]
    assert [r.old_joint_log_probability for r in a] == pytest.approx([r.old_joint_log_probability for r in b], abs=1e-6)
    assert all(r.information_gap_features is not None for r in b if not r.stop_selected)
    assert all(r.predicted_information_gain is not None for r in b if not r.stop_selected)


def test_predictor_does_not_touch_the_stop_head_or_value():
    _, policy, _, _ = _policies()
    records = _collect(policy, steps=20)
    record = next(r for r in records if not r.stop_selected)
    from marla.environment.graph import GraphObservation
    from marla.learning.ppo import stored_action_context
    from marla.learning.recurrent_policy import RecurrentState

    rstate = RecurrentState(z=record.initial_gru_hidden_state, previous_action_embedding=record.previous_action_embedding,
                            previous_reward=record.previous_training_reward, previous_query=float(record.previous_query))
    graph = GraphObservation(data=record.graph_data, node_key_to_index=record.node_key_to_index)
    out = policy.step(graph, record.legal_action_descriptors, rstate, record.compatibility_features,
                      record.visible_progress, action_context=stored_action_context(policy, record, policy.device))
    with torch.no_grad():
        for p in policy.information_gain_head.parameters():
            p.add_(1.0)
    perturbed = policy.step(graph, record.legal_action_descriptors, rstate, record.compatibility_features,
                            record.visible_progress, action_context=stored_action_context(policy, record, policy.device))
    assert torch.equal(out.stop_logit, perturbed.stop_logit) and torch.equal(out.value, perturbed.value)
    assert not torch.equal(out.information_gain_logits, perturbed.information_gain_logits)
    # with W_x's predictor column still zero, the action logits do not change either
    assert torch.equal(out.base_logits, perturbed.base_logits)


def test_labels_are_the_observed_outcome_of_the_executed_action():
    _, policy, _, _ = _policies()
    for record in _collect(policy, steps=60):
        if record.stop_selected:
            assert record.observed_outcome is None
        else:
            assert record.observed_outcome.productive in (True, False)


def test_replay_reproduces_collection_and_supervises_only_executed_actions():
    _, policy, _, _ = _policies()
    records = _collect(policy, steps=40)
    episode = [r for r in records if r.episode_id == records[0].episode_id]
    chunk = SequenceChunk(records=episode, advantages=[0.0] * len(episode), returns=[0.0] * len(episode))
    with torch.no_grad():
        replay = _replay_chunk(policy, chunk, policy.device, 0.0)
    old = torch.tensor([r.old_joint_log_probability for r in episode])
    assert torch.allclose(replay.new_joint_log_probs, old, atol=1e-5)
    executed = [r for r in episode if not r.stop_selected]
    assert replay.information_gain_logits.shape == (len(executed),)
    assert replay.information_gain_labels.tolist() == [float(r.observed_outcome.productive) for r in executed]


def test_auxiliary_loss_trains_the_head_and_updates_are_finite():
    _, policy, _, _ = _policies()
    config = _config()
    records = _collect(policy, steps=64)
    head_before = [p.detach().clone() for p in policy.information_gain_head.parameters()]
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    import random

    metrics = optimize(policy, optimizer, records, [0.1] * len(records), [0.0] * len(records), config.policy.ppo,
                       8, 2, policy.device, random.Random(0))
    assert all(m["information_gain_loss"] is not None and m["information_gain_loss"] >= 0 for m in metrics)
    assert any(not torch.equal(a, b) for a, b in zip(head_before, policy.information_gain_head.parameters()))
    assert information_gain_loss(torch.zeros(0), torch.zeros(0)).item() == 0.0


def test_checkpoint_records_the_predictor_and_refuses_a_mismatch(tmp_path):
    without, with_gain, _, _ = _policies()
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, with_gain, torch.optim.Adam(with_gain.parameters()), 0, 0, config_hash(_config()))
    load_checkpoint(path, RecurrentPolicy(_config().policy), None)
    with pytest.raises(PolicyRepresentationMismatchError, match="information_gain"):
        load_checkpoint(path, without, None)
