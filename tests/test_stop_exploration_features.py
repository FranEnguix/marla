"""Exploration-aware stop head (policy.stop_head.exploration_features).

u_t = [log1p(subnets_unscanned_total), log1p(subnets_unscanned_accessible)]
enters only the stop head: p_stop = sigma(f(z, c_hat, u_t)). Covers the
counts on synthetic and real NASimEmu states (discovery, USER vs ROOT,
failed / zero-discovery scans, new subnets, episode resets, parallel
isolation), the zero-initialized weights, PPO replay, checkpoints and the
config hash, for baseline and assisted policies.
"""

from __future__ import annotations

import asyncio
import math
import random
from pathlib import Path

import pytest
import torch
from nasimemu.nasim.envs.utils import AccessLevel

from marla.config.loader import config_hash, load_config, parse_config
from marla.environment.nasimemu_adapter import NasimEmuAdapter
from marla.environment.visible_facts import (
    STOP_EXPLORATION_FEATURE_DIM,
    SubnetExplorationCounts,
    VisibleHostFacts,
    VisibleNetworkExploration,
    compute_stop_exploration_features,
    extract_visible_host_facts,
    extract_visible_network_exploration,
    subnet_exploration_counts,
)
from marla.learning.checkpoint import PolicyRepresentationMismatchError, load_checkpoint, save_checkpoint
from marla.learning.ppo import SequenceChunk, _replay_chunk, optimize
from marla.learning.recurrent_policy import RecurrentPolicy
from marla.learning.rollout import ConsultationResult, RolloutCollector
from marla.scenarios import diagnostic_scenario_path

REPO = Path(__file__).resolve().parents[1]
MICRO_D = str(diagnostic_scenario_path("micro_d_exploration_frontier.v2.yaml"))
PIVOT = str(diagnostic_scenario_path("evidence_b_pivot_one_target.v2.yaml"))
MULTI = str(diagnostic_scenario_path("evidence_c_multi_target.v2.yaml"))


# --- counts on synthetic visible facts ---------------------------------------------------------------


def _host(subnet, host, reachable=True, compromised=False, access=AccessLevel.NONE):
    return VisibleHostFacts(target_key=f"host-{subnet}-{host}", reachable=reachable, compromised=compromised,
                            access=access, known_os=frozenset(), known_services=frozenset(),
                            known_processes=frozenset())


def _counts(hosts, scanned=()):
    facts = {h.target_key: h for h in hosts}
    exploration = VisibleNetworkExploration(
        known_subnets=frozenset(int(k.split("-")[1]) for k in facts),
        successfully_scanned_subnets=frozenset(scanned),
    )
    return subnet_exploration_counts(facts, exploration)


USER, ROOT = AccessLevel.USER, AccessLevel.ROOT


@pytest.mark.parametrize(
    ("hosts", "scanned", "expected"),
    [
        # one known subnet, nothing compromised: unscanned but no scan source
        ([_host(1, 0)], (), (1, 0)),
        # USER access suffices to scan
        ([_host(1, 0, compromised=True, access=USER)], (), (1, 1)),
        # ROOT too
        ([_host(1, 0, compromised=True, access=ROOT)], (), (1, 1)),
        # the scanned subnet leaves both counts; a newly discovered subnet enters unscanned
        ([_host(1, 0, compromised=True, access=USER), _host(2, 0)], (1,), (1, 0)),
        # a foothold in the new subnet makes it accessible
        ([_host(1, 0, compromised=True, access=USER), _host(2, 0), _host(2, 1, compromised=True, access=USER)],
         (1,), (1, 1)),
        # everything scanned
        ([_host(1, 0, compromised=True, access=ROOT), _host(2, 0, compromised=True, access=USER)], (1, 2), (0, 0)),
    ],
)
def test_counts(hosts, scanned, expected):
    counts = _counts(hosts, scanned)
    assert (counts.unscanned_total, counts.unscanned_accessible) == expected


def test_an_unreachable_or_uncompromised_host_is_no_scan_source():
    assert _counts([_host(1, 0, reachable=False, compromised=True, access=USER)]).unscanned_accessible == 0
    assert _counts([_host(1, 0, compromised=False, access=USER)]).unscanned_accessible == 0
    assert _counts([_host(1, 0, compromised=True, access=AccessLevel.NONE)]).unscanned_accessible == 0


def test_accessible_counts_subnets_not_hosts():
    hosts = [_host(1, h, compromised=True, access=USER) for h in range(4)]
    assert _counts(hosts) == SubnetExplorationCounts(unscanned_total=1, unscanned_accessible=1)


def test_features_are_log1p_of_the_raw_counts():
    features = compute_stop_exploration_features(SubnetExplorationCounts(3, 1))
    assert features.shape == (STOP_EXPLORATION_FEATURE_DIM,)
    assert features.tolist() == pytest.approx([math.log(4), math.log(2)])
    assert compute_stop_exploration_features(SubnetExplorationCounts(0, 0)).tolist() == [0.0, 0.0]


# --- counts on real NASimEmu transitions --------------------------------------------------------------


def _real_counts(state):
    return subnet_exploration_counts(extract_visible_host_facts(state), extract_visible_network_exploration(state))


def _entry(adapter):
    state = adapter.reset(seed=1)
    return state, f"host-{state.host_addresses[0][0]}-{state.host_addresses[0][1]}"


def _act(adapter, state, action_type, target_key, suffix=""):
    action = next(a for a in adapter.legal_actions(state)
                  if a.action_type == action_type and a.target_key == target_key and a.action_id.endswith(suffix))
    return adapter.step(action)


def test_real_scan_sequence_failed_user_successful_zero_discovery_and_reset():
    adapter = NasimEmuAdapter(scenario=MICRO_D, max_episode_steps=30)
    state, entry = _entry(adapter)
    assert _real_counts(state) == SubnetExplorationCounts(1, 0)  # entry subnet known, no foothold

    failed = _act(adapter, state, "subnet_scan", entry)
    assert failed.info.get("success") is False
    assert _real_counts(failed.state) == SubnetExplorationCounts(1, 0)  # a failed scan changes nothing

    user = _act(adapter, failed.state, "exploit", entry, ":e_linux_user").state
    facts = extract_visible_host_facts(user)
    assert facts[entry].access == AccessLevel.USER  # USER, not ROOT
    assert _real_counts(user) == SubnetExplorationCounts(1, 1)

    scanned = _act(adapter, user, "subnet_scan", entry)
    assert scanned.info.get("success") is True
    after = _real_counts(scanned.state)
    new_subnets = extract_visible_network_exploration(scanned.state).known_subnets - {int(entry.split("-")[1])}
    assert new_subnets  # the scan discovered another subnet, which enters unscanned and inaccessible
    assert after == SubnetExplorationCounts(len(new_subnets), 0)

    again = _act(adapter, scanned.state, "subnet_scan", entry)  # succeeds, discovers nothing new
    assert again.info.get("success") is True
    assert _real_counts(again.state) == after

    assert _real_counts(adapter.reset(seed=1)) == SubnetExplorationCounts(1, 0)


def test_parallel_adapters_are_isolated():
    a = NasimEmuAdapter(scenario=MICRO_D, max_episode_steps=30)
    b = NasimEmuAdapter(scenario=MICRO_D, max_episode_steps=30)
    state_a, entry_a = _entry(a)
    state_b, _ = _entry(b)
    state_a = _act(a, state_a, "exploit", entry_a, ":e_linux_user").state
    state_a = _act(a, state_a, "subnet_scan", entry_a).state
    assert _real_counts(state_a).unscanned_total >= 1 and state_a.successfully_scanned_subnets
    assert b.legal_actions(state_b) and _real_counts(state_b) == SubnetExplorationCounts(1, 0)


# --- the policy ----------------------------------------------------------------------------------------


def _config(enabled=True, assisted=False):
    raw = load_config(REPO / f"examples/{'assisted' if assisted else 'baseline'}.yaml").model_dump(mode="json")
    raw["policy"]["stop_head"]["exploration_features"] = {"enabled": enabled}
    return parse_config(raw)


def _policies(seed=5, assisted=False):
    torch.manual_seed(seed)
    without = RecurrentPolicy(_config(False, assisted).policy, consultation_enabled=assisted)
    rng_without = torch.get_rng_state()
    torch.manual_seed(seed)
    with_features = RecurrentPolicy(_config(True, assisted).policy, consultation_enabled=assisted)
    rng_with = torch.get_rng_state()
    return without, with_features, rng_without, rng_with


@pytest.mark.parametrize("assisted", [False, True])
def test_enabling_keeps_every_other_weight_and_the_rng_stream(assisted):
    without, with_features, rng_without, rng_with = _policies(assisted=assisted)
    assert torch.equal(rng_without, rng_with)
    state = with_features.state_dict()
    assert set(state) - set(without.state_dict()) == {"stop_exploration_weight"}
    assert torch.count_nonzero(state["stop_exploration_weight"]) == 0
    for name, tensor in without.state_dict().items():
        assert torch.equal(state[name], tensor), name


def test_initial_stop_logit_ignores_the_features_and_errors_on_mismatch():
    without, with_features, _, _ = _policies()
    z = torch.randn(with_features.stop_head[0].in_features - 1)
    _, base = without.stop_logits(z)
    for counts in [(0, 0), (3, 1), (40, 40)]:
        _, logit = with_features.stop_logits(z, compute_stop_exploration_features(SubnetExplorationCounts(*counts)))
        assert torch.equal(logit, base)
    with pytest.raises(ValueError):
        with_features.stop_logits(z)
    with pytest.raises(ValueError):
        without.stop_logits(z, torch.zeros(STOP_EXPLORATION_FEATURE_DIM))


def test_the_features_move_the_stop_logit_once_the_weight_is_trained():
    _, policy, _, _ = _policies()
    z = torch.randn(policy.stop_head[0].in_features - 1)
    features = compute_stop_exploration_features(SubnetExplorationCounts(2, 1))
    _, logit = policy.stop_logits(z, features)
    logit.backward()
    assert torch.count_nonzero(policy.stop_exploration_weight.grad) > 0
    with torch.no_grad():
        policy.stop_exploration_weight.add_(1.0)
    _, moved = policy.stop_logits(z, features)
    _, zero = policy.stop_logits(z, torch.zeros(STOP_EXPLORATION_FEATURE_DIM))
    assert not torch.equal(moved, zero)


def _collect(policy, scenario=PIVOT, seed=3, steps=60, assisted=False):
    torch.manual_seed(seed)
    kwargs = {}
    if assisted:
        async def consult_fn(legal_actions, *args, **kw):
            n = len(legal_actions)
            return ConsultationResult(status="accepted", request_id="q",
                                      scores={a.action_id: (i + 1) / (n + 1) for i, a in enumerate(legal_actions)})
        kwargs = dict(consultation_enabled=True, consultation_cost=0.1, consult_fn=consult_fn)
    collector = RolloutCollector(NasimEmuAdapter(scenario, 30), policy, run_id="r", base_seed=seed, **kwargs)
    records, _ = asyncio.run(collector.collect(steps))
    return records


@pytest.mark.parametrize("assisted", [False, True])
def test_initial_trajectory_is_identical_and_features_are_recorded(assisted):
    without, with_features, _, _ = _policies(assisted=assisted)
    a = _collect(without, assisted=assisted)
    b = _collect(with_features, assisted=assisted)
    assert [r.selected_action_index for r in a] == [r.selected_action_index for r in b]
    assert [r.old_joint_log_probability for r in a] == pytest.approx(
        [r.old_joint_log_probability for r in b], abs=1e-6)
    assert all(r.stop_exploration_features is None for r in a)
    assert all(r.stop_exploration_features is not None for r in b)
    # the metric column is recorded whether or not the stop head uses it
    assert [r.known_subnets_unscanned_accessible_before_action for r in a] == \
        [r.known_subnets_unscanned_accessible_before_action for r in b]
    for record in b:
        total, accessible = torch.expm1(record.stop_exploration_features).round().tolist()
        assert accessible == record.known_subnets_unscanned_accessible_before_action <= total


@pytest.mark.parametrize("assisted", [False, True])
@pytest.mark.parametrize("scenario", [PIVOT, MULTI])
def test_replay_reproduces_collection_after_the_weight_moves(assisted, scenario):
    _, policy, _, _ = _policies(assisted=assisted)
    with torch.no_grad():
        policy.stop_exploration_weight.normal_(0.0, 0.5)  # make u_t matter
    records = _collect(policy, scenario=scenario, steps=60, assisted=assisted)
    for episode_id in {r.episode_id for r in records}:
        episode = [r for r in records if r.episode_id == episode_id]
        chunk = SequenceChunk(records=episode, advantages=[0.0] * len(episode), returns=[0.0] * len(episode))
        with torch.no_grad():
            replay = _replay_chunk(policy, chunk, policy.device, 0.1 if assisted else 0.0)
        old = torch.tensor([r.old_joint_log_probability for r in episode])
        assert torch.allclose(replay.new_joint_log_probs, old, atol=1e-5)


def test_ppo_trains_the_exploration_weight_and_stays_finite():
    _, policy, _, _ = _policies()
    records = _collect(policy, steps=64)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-2)
    metrics = optimize(policy, optimizer, records, [1.0 if r.stop_selected else -0.5 for r in records],
                       [0.0] * len(records), _config().policy.ppo, 8, 2, policy.device, random.Random(0))
    assert all(math.isfinite(m["policy_loss"]) for m in metrics)
    assert torch.count_nonzero(policy.stop_exploration_weight) > 0


# --- configuration and checkpoints --------------------------------------------------------------------


def test_the_disabled_block_keeps_the_config_hash():
    base = load_config(REPO / "examples/baseline.yaml").model_dump(mode="json")
    stripped = {**base, "policy": {**base["policy"], "stop_head": {
        k: v for k, v in base["policy"]["stop_head"].items() if k != "exploration_features"}}}
    assert config_hash(parse_config(stripped)) == config_hash(_config(False))
    assert config_hash(_config(True)) != config_hash(_config(False))


def test_checkpoint_records_the_feature_and_refuses_a_mismatch(tmp_path):
    without, with_features, _, _ = _policies()
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, with_features, torch.optim.Adam(with_features.parameters()), 0, 0,
                    config_hash(_config()))
    load_checkpoint(path, RecurrentPolicy(_config().policy), None)
    with pytest.raises(PolicyRepresentationMismatchError, match="stop_exploration_features"):
        load_checkpoint(path, without, None)
    old_path = tmp_path / "old.pt"  # a checkpoint written without the feature still loads into a disabled policy
    save_checkpoint(old_path, without, torch.optim.Adam(without.parameters()), 0, 0, config_hash(_config(False)))
    load_checkpoint(old_path, RecurrentPolicy(_config(False).policy), None)
    with pytest.raises(PolicyRepresentationMismatchError):
        load_checkpoint(old_path, RecurrentPolicy(_config().policy), None)
