"""Stop-head learning and calibration: the separate stop-entropy coefficient,
optional completion-aware stopping supervision (training label only), and the
evaluation-only deterministic FINISH threshold."""

from __future__ import annotations

import asyncio
import random
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from marla.config.loader import ConfigError, config_hash, load_config, parse_config
from marla.environment.nasimemu_adapter import NasimEmuAdapter
from marla.learning.decision import compute_hierarchical_entropy
from marla.learning.ppo import SequenceChunk, _replay_chunk, optimize, ppo_update, stop_supervision_loss
from marla.learning.recurrent_policy import RecurrentPolicy
from marla.learning.rollout import RolloutCollector

REPO = Path(__file__).resolve().parents[1]
ONE_TARGET = str(REPO / "tests/data/scenarios/sm_entry_dmz_one_target.v2.yaml")


def _config(stop_entropy=None, supervision=None, max_grad_norm=None):
    raw = load_config(REPO / "examples/baseline.yaml").model_dump(mode="json")
    raw["environment"]["scenario"] = ONE_TARGET
    raw["environment"]["max_episode_steps"] = 20
    if max_grad_norm is not None:  # gradient clipping rescales every parameter's update
        raw["policy"]["ppo"]["max_grad_norm"] = max_grad_norm
    if stop_entropy is not None:
        raw["policy"]["ppo"]["stop_entropy_coefficient"] = stop_entropy
    if supervision is not None:
        raw["policy"]["stop_head"]["supervision"] = supervision
    return parse_config(raw)


def _records(config, seed=2, steps=120):
    torch.manual_seed(seed)
    policy = RecurrentPolicy(config.policy)
    records, _ = asyncio.run(RolloutCollector(NasimEmuAdapter(ONE_TARGET, 20), policy, run_id="r",
                                              base_seed=seed).collect(steps))
    return policy, records


# --- configuration -----------------------------------------------------------------------------------


def test_defaults_keep_the_current_objective_and_hash():
    config = _config()
    assert config.policy.ppo.stop_entropy_coefficient is None
    assert config.policy.stop_head.supervision.enabled is False
    base = load_config(REPO / "examples/baseline.yaml").model_dump(mode="json")
    explicit = {**base, "policy": {**base["policy"], "stop_head": {
        **base["policy"]["stop_head"], "supervision": {"enabled": False, "loss_coefficient": 0.1}}}}
    assert config_hash(parse_config(base)) == config_hash(parse_config(explicit))
    with pytest.raises(ConfigError):
        _config(stop_entropy=-0.1)
    with pytest.raises(ConfigError):
        _config(supervision={"enabled": True, "loss_coefficient": -1.0})


# --- entropy decomposition ---------------------------------------------------------------------------


def _minibatch(config, records):
    episode = [r for r in records if r.episode_id == records[0].episode_id][:16]
    return [SequenceChunk(records=episode, advantages=[0.0] * len(episode), returns=[0.0] * len(episode))]


def _loss_with(config, policy, chunks):
    """ppo_update's total loss at theta (reconstructed from its own metrics would be
    circular; instead compare gradients of two otherwise identical updates)."""
    clone = RecurrentPolicy(config.policy)
    clone.load_state_dict(policy.state_dict())
    optimizer = torch.optim.SGD(clone.parameters(), lr=1.0)
    metrics = ppo_update(clone, optimizer, chunks, config.policy.ppo, clone.device)
    return clone, metrics


def test_unset_stop_entropy_coefficient_is_exactly_the_previous_objective():
    config = _config()
    policy, records = _records(config)
    chunks = _minibatch(config, records)
    same = _config(stop_entropy=config.policy.ppo.action_entropy_coefficient)
    a, _ = _loss_with(config, policy, chunks)
    b, _ = _loss_with(same, policy, chunks)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.allclose(pa, pb, atol=1e-7)


def test_separate_stop_entropy_only_changes_the_stop_part():
    config = _config(max_grad_norm=1e9)
    policy, records = _records(config)
    chunks = _minibatch(config, records)
    default, _ = _loss_with(config, policy, chunks)
    no_stop_entropy, metrics = _loss_with(_config(stop_entropy=0.0, max_grad_norm=1e9), policy, chunks)
    changed = {n for (n, pa), (_, pb) in zip(default.named_parameters(), no_stop_entropy.named_parameters())
               if not torch.allclose(pa, pb, atol=1e-8)}
    assert any(n.startswith("stop_head.") for n in changed)
    assert not any(n.startswith(("base_scorer.", "critic.", "completion_head.")) for n in changed)
    assert metrics["stop_entropy_coefficient"] == 0.0


def test_hierarchical_entropy_still_decomposes():
    logits = torch.tensor([0.2, -1.0, 0.7])
    stop = torch.tensor(-0.4)
    entropy = compute_hierarchical_entropy(stop, logits)
    full = torch.cat([(1 - torch.sigmoid(stop)) * torch.softmax(logits, -1), torch.sigmoid(stop).reshape(1)])
    assert torch.isclose(entropy.action_entropy, -(full * full.log()).sum(), atol=1e-6)


# --- completion-aware supervision --------------------------------------------------------------------


def test_supervision_loss_uses_completed_decision_states_only():
    logits = torch.tensor([0.0, 2.0, -1.0, 0.5], requires_grad=True)
    completed = torch.tensor([True, False, True, False])
    forced = torch.tensor([False, False, False, True])
    loss, count = stop_supervision_loss(logits, completed, forced)
    expected = -(F.logsigmoid(torch.tensor(0.0)) + F.logsigmoid(torch.tensor(-1.0))) / 2
    assert count == 2 and torch.isclose(loss, expected)
    loss.backward()
    assert logits.grad[1] == 0 and logits.grad[3] == 0  # incomplete states are never "never FINISH" examples
    assert logits.grad[0] < 0 and logits.grad[2] < 0  # descent raises the FINISH logit where complete
    empty, n = stop_supervision_loss(logits.detach(), torch.zeros(4, dtype=torch.bool), forced)
    assert n == 0 and empty.item() == 0.0


def test_supervision_is_off_by_default_and_reported_when_on():
    config = _config()
    policy, records = _records(config)
    assert any(r.objective_satisfied_before_action for r in records)
    metrics = optimize(policy, torch.optim.Adam(policy.parameters(), lr=1e-3), records, [0.0] * len(records),
                       [0.0] * len(records), config.policy.ppo, 8, 4, policy.device, random.Random(0))
    assert all(m["stop_supervision_loss"] is None for m in metrics)
    supervised = _config(supervision={"enabled": True, "loss_coefficient": 0.5})
    policy, records = _records(supervised)
    metrics = optimize(policy, torch.optim.Adam(policy.parameters(), lr=1e-3), records, [0.0] * len(records),
                       [0.0] * len(records), supervised.policy.ppo, 8, 4, policy.device, random.Random(0))
    reported = [m for m in metrics if m["stop_supervision_states"]]
    assert reported and all(m["stop_supervision_loss"] > 0 for m in reported)


def test_supervision_raises_p_stop_on_completed_states_relative_to_no_supervision():
    supervised = _config(supervision={"enabled": True, "loss_coefficient": 5.0})
    plain = _config()
    policy, records = _records(supervised, steps=200)
    assert any(r.objective_satisfied_before_action and not r.stop_selected for r in records)
    zeros = [0.0] * len(records)
    trained = {}
    for name, config in (("supervised", supervised), ("plain", plain)):
        copy = RecurrentPolicy(config.policy)
        copy.load_state_dict(policy.state_dict())
        optimizer = torch.optim.Adam(copy.parameters(), lr=3e-3)
        for _ in range(3):
            optimize(copy, optimizer, records, zeros, zeros, config.policy.ppo, 8, 4, copy.device, random.Random(0))
        trained[name] = _stop_probabilities(copy, records)
    complete = torch.tensor([r.objective_satisfied_before_action for r in records])
    gain_complete = (trained["supervised"] - trained["plain"])[complete].mean()
    gain_incomplete = (trained["supervised"] - trained["plain"])[~complete].mean()
    assert gain_complete > 0.05 and gain_complete > gain_incomplete


def _stop_probabilities(policy, records):
    probs = []
    for episode_id in dict.fromkeys(r.episode_id for r in records):
        episode = [r for r in records if r.episode_id == episode_id]
        chunk = SequenceChunk(records=episode, advantages=[0.0] * len(episode), returns=[0.0] * len(episode))
        with torch.no_grad():
            probs.append(_replay_chunk(policy, chunk, policy.device, 0.0).stop_probabilities)
    return torch.cat(probs)


# --- deterministic threshold -------------------------------------------------------------------------


def test_threshold_changes_only_the_greedy_finish_rule():
    config = _config()
    torch.manual_seed(1)
    policy = RecurrentPolicy(config.policy)
    with torch.no_grad():
        policy.stop_head[-1].bias.fill_(0.0)  # p_stop around 0.5
    outcomes = {}
    for threshold in (0.05, 0.5, 0.95):
        collector = RolloutCollector(NasimEmuAdapter(ONE_TARGET, 20), policy, run_id="r", base_seed=9,
                                     deterministic=True, deterministic_stop_threshold=threshold)
        with torch.no_grad():
            records, _ = asyncio.run(collector.collect(20))
        outcomes[threshold] = records
        for r in records:
            if r.legal_action_descriptors[:-1]:
                assert r.stop_selected == (r.old_stop_probability >= threshold)
    assert outcomes[0.05][0].stop_selected and not outcomes[0.95][0].stop_selected
    with pytest.raises(ValueError):
        RolloutCollector(NasimEmuAdapter(ONE_TARGET, 20), policy, run_id="r", base_seed=9,
                         deterministic_stop_threshold=0.3)  # a threshold without greedy evaluation


def test_supervision_can_be_restricted_to_observably_complete_states():
    logits = torch.tensor([0.0, 0.0, 0.0], requires_grad=True)
    completed = torch.tensor([True, True, False])
    forced = torch.zeros(3, dtype=torch.bool)
    eligible = torch.tensor([True, False, True])  # every visible host compromised
    loss, count = stop_supervision_loss(logits, completed, forced, eligible)
    assert count == 1 and torch.isclose(loss, -F.logsigmoid(torch.tensor(0.0)))
    loss.backward()
    assert logits.grad[1] == 0 and logits.grad[2] == 0


def test_records_mark_whether_every_visible_host_is_compromised():
    config = _config(supervision={"enabled": True, "loss_coefficient": 0.1,
                                  "require_all_visible_hosts_compromised": True})
    policy, records = _records(config, steps=200)
    assert any(r.all_visible_hosts_compromised_before_action for r in records)
    assert not records[0].all_visible_hosts_compromised_before_action  # nothing compromised at the start
    metrics = optimize(policy, torch.optim.Adam(policy.parameters(), lr=1e-3), records, [0.0] * len(records),
                       [0.0] * len(records), config.policy.ppo, 8, 4, policy.device, random.Random(0))
    eligible = sum(r.objective_satisfied_before_action and r.all_visible_hosts_compromised_before_action
                   and not r.stop_selected for r in records)
    assert sum(m["stop_supervision_states"] or 0 for m in metrics) <= 4 * eligible + 4 * sum(
        r.objective_satisfied_before_action for r in records)
