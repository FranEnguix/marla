"""Query Gate progress/uncertainty context (policy.query_gate.context_features):
the observable context c_t, its zero-initialized entry into the gate, PPO
replay, gradients, cost accounting, FINISH bypass and checkpoints."""

from __future__ import annotations

import asyncio
import random
from pathlib import Path

import pytest
import torch
from nasimemu.nasim.envs.utils import AccessLevel

from marla.config.loader import ConfigError, config_hash, load_config, parse_config
from marla.environment.action_context import (
    QUERY_CONTEXT_DIM,
    EpisodeActionMemory,
    FailureCategory,
    ObservedActionOutcome,
)
from marla.environment.actions import ActionDescriptor
from marla.environment.nasimemu_adapter import EnvironmentState, NasimEmuAdapter
from marla.environment.visible_facts import VisibleHostFacts
from marla.evaluation.overrides import ALWAYS_QUERY
from marla.learning.checkpoint import PolicyRepresentationMismatchError, load_checkpoint, save_checkpoint
from marla.learning.ppo import SequenceChunk, _replay_chunk, optimize
from marla.learning.query_gate import QueryGate
from marla.learning.recurrent_policy import RecurrentPolicy
from marla.learning.rollout import ConsultationResult, RolloutCollector

REPO = Path(__file__).resolve().parents[1]
ONE_TARGET = str(REPO / "tests/data/scenarios/sm_entry_dmz_one_target.v2.yaml")
MULTI_SUBNET = str(REPO / "src/marla/scenarios/diagnostic/evidence_c_multi_target.v2.yaml")


def facts(key, access=AccessLevel.NONE, services=()):
    return VisibleHostFacts(target_key=key, reachable=True, compromised=access != AccessLevel.NONE, access=access,
                            known_os=frozenset(), known_services=frozenset(services), known_processes=frozenset())


def state():
    return EnvironmentState(raw_observation=None, host_rows=None, host_addresses=[])


def act(host, name="e_x"):
    return ActionDescriptor(action_id=f"exploit:{host}:{name}", action_type="exploit", target_key=host,
                            parameters={"service": "svc"})


FAILED = ObservedActionOutcome(False, False, FailureCategory.UNSPECIFIED)
PROGRESS = ObservedActionOutcome(True, True, FailureCategory.NONE)


def log(memory, descriptor, step, outcome, hosts, **flags):
    memory.record(descriptor, step, hosts, outcome)
    memory.log_executed(descriptor, step, hosts, hosts, state(), state(), outcome, **flags)


# --- the context -------------------------------------------------------------------------------------


def test_context_of_a_fresh_episode():
    context = EpisodeActionMemory().query_context(0, {"host-1-0": facts("host-1-0")})
    assert context.shape == (QUERY_CONTEXT_DIM,)
    names = EpisodeActionMemory.QUERY_CONTEXT_FEATURES
    values = dict(zip(names, context.tolist()))
    assert values["steps_since_progress"] == 0.0
    assert values["recent_unproductive_fraction"] == 0.0
    assert values["unknown_service_fraction"] == 1.0
    assert values["has_previous_advice"] == 0.0
    assert values["steps_since_consultation"] == 1.0


def test_context_tracks_stalls_repeats_and_advice_outcomes():
    memory = EpisodeActionMemory()
    hosts = {"host-1-0": facts("host-1-0")}
    log(memory, act("host-1-0"), 0, FAILED, hosts, consulted=True, advice_accepted=True)
    memory.record_consultation(0, accepted=True)
    log(memory, act("host-1-0"), 1, FAILED, hosts)
    log(memory, act("host-1-0", "e_y"), 2, FAILED, hosts)
    memory.record_consultation(3, accepted=False)
    values = dict(zip(EpisodeActionMemory.QUERY_CONTEXT_FEATURES, memory.query_context(3, hosts).tolist()))
    assert values["steps_since_progress"] == pytest.approx(3 / 10)
    assert values["recent_unproductive_fraction"] == 1.0
    assert values["consecutive_failures"] == pytest.approx(3 / 5)
    assert values["repeated_attempt_fraction"] == pytest.approx(1 / 3)
    assert values["recent_rejected_consultations"] == pytest.approx(1 / 2)
    assert values["has_previous_advice"] == 1.0 and values["last_advice_productive"] == 0.0
    assert values["steps_since_consultation"] == 0.0
    assert values["current_subnet_unproductive"] == 1.0
    log(memory, act("host-1-0", "e_z"), 4, PROGRESS, {"host-1-0": facts("host-1-0", AccessLevel.ROOT)})
    values = dict(zip(EpisodeActionMemory.QUERY_CONTEXT_FEATURES,
                      memory.query_context(5, {"host-1-0": facts("host-1-0", AccessLevel.ROOT)}).tolist()))
    assert values["steps_since_progress"] == pytest.approx(1 / 10)
    assert values["consecutive_failures"] == 0.0
    assert values["unknown_service_fraction"] == 0.0  # no uncompromised host left


def test_context_is_reset_per_episode():
    memory = EpisodeActionMemory()
    log(memory, act("host-1-0"), 0, FAILED, {"host-1-0": facts("host-1-0")})
    memory.reset()
    assert torch.equal(memory.query_context(0, {"host-1-0": facts("host-1-0")}),
                       EpisodeActionMemory().query_context(0, {"host-1-0": facts("host-1-0")}))


# --- the gate ----------------------------------------------------------------------------------------


def test_context_block_starts_at_zero_and_keeps_the_original_gate():
    torch.manual_seed(0)
    plain = QueryGate(16)
    torch.manual_seed(0)
    with_context = QueryGate(16, context_size=QUERY_CONTEXT_DIM)
    assert torch.equal(plain.mlp[0].weight, with_context.mlp[0].weight)
    z = torch.randn(16)
    args = [torch.tensor(0.5), torch.tensor(0.2), torch.tensor(5.0), torch.tensor(0.1)]
    assert torch.equal(plain(z, *args), with_context(z, *args, context=torch.rand(QUERY_CONTEXT_DIM)))
    with pytest.raises(ValueError):
        with_context(z, *args)
    with pytest.raises(ValueError):
        plain(z, *args, context=torch.rand(QUERY_CONTEXT_DIM))


def test_context_gradient_reaches_the_context_block():
    gate = QueryGate(8, context_size=QUERY_CONTEXT_DIM)
    z = torch.randn(8)
    args = [torch.tensor(0.5), torch.tensor(0.2), torch.tensor(5.0), torch.tensor(0.1)]
    p = gate(z, *args, context=torch.ones(QUERY_CONTEXT_DIM))
    torch.log(p).backward()
    assert gate.context_weight.grad is not None and torch.count_nonzero(gate.context_weight.grad) > 0


# --- collection, replay, accounting ------------------------------------------------------------------


def _config(context=True):
    raw = load_config(REPO / "examples/assisted.yaml").model_dump(mode="json")
    raw["policy"]["query_gate"] = {"context_features": context}
    return parse_config(raw)


def _collector(context=True, seed=4, scenario=MULTI_SUBNET, accept=True, overrides=None):
    torch.manual_seed(seed)
    policy = RecurrentPolicy(_config(context).policy, consultation_enabled=True)

    async def consult_fn(legal_actions, *args, **kwargs):
        if not accept:
            return ConsultationResult(status="schema_rejected", scores=None, request_id="q")
        n = len(legal_actions)
        return ConsultationResult(status="accepted", scores={a.action_id: (i + 1) / (n + 1)
                                                              for i, a in enumerate(legal_actions)}, request_id="q")

    collector = RolloutCollector(NasimEmuAdapter(scenario, 30), policy, run_id="r", base_seed=seed,
                                 consultation_enabled=True, consultation_cost=0.1, consult_fn=consult_fn,
                                 overrides=overrides)
    return collector, policy


def test_initial_query_probabilities_match_the_original_gate():
    a, _ = _collector(context=False)
    b, _ = _collector(context=True)
    torch.manual_seed(99)  # both collections draw from the same global RNG stream
    ra, _ = asyncio.run(a.collect(40))
    torch.manual_seed(99)
    rb, _ = asyncio.run(b.collect(40))
    assert [r.sampled_query for r in ra] == [r.sampled_query for r in rb]
    assert [r.old_query_probability for r in ra] == pytest.approx([r.old_query_probability for r in rb], abs=1e-7)
    assert all(r.query_context is None for r in ra)
    assert all(r.query_context is not None for r in rb if not r.stop_selected)


@pytest.mark.parametrize("accept", [True, False])
def test_replay_matches_collection_cost_is_charged_once_and_finish_never_queries(accept):
    collector, policy = _collector(accept=accept)
    records, _ = asyncio.run(collector.collect(60))
    for record in records:
        if record.stop_selected:
            assert not record.sampled_query and record.consultation_cost == 0.0
            assert record.old_query_probability is None
        else:
            assert record.consultation_cost == (0.1 if record.sampled_query else 0.0)
    episode = [r for r in records if r.episode_id == records[0].episode_id]
    chunk = SequenceChunk(records=episode, advantages=[0.0] * len(episode), returns=[0.0] * len(episode))
    with torch.no_grad():
        replay = _replay_chunk(policy, chunk, policy.device, 0.1)
    assert torch.allclose(replay.new_joint_log_probs, torch.tensor([r.old_joint_log_probability for r in episode]),
                          atol=1e-5)


def test_ppo_trains_the_context_block_and_stays_finite():
    collector, policy = _collector()
    records, _ = asyncio.run(collector.collect(64))
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-2)
    metrics = optimize(policy, optimizer, records, [1.0 if r.sampled_query else -1.0 for r in records],
                       [0.0] * len(records), _config().policy.ppo, 8, 2, policy.device, random.Random(0),
                       consultation_cost=0.1)
    assert all(torch.isfinite(torch.tensor(m["policy_loss"])) for m in metrics)
    assert torch.count_nonzero(policy.query_gate.context_weight) > 0


def test_streams_are_isolated():
    """Greedy collectors (no shared RNG draws): a stream's contexts are the same
    whether or not another stream is collected in between."""

    def greedy(seed):
        collector, _ = _collector(seed=seed, overrides=ALWAYS_QUERY)
        collector._deterministic = True
        return collector

    alone, _ = asyncio.run(greedy(7).collect(30))
    interleaved, a, b = [], greedy(7), greedy(8)
    for _ in range(3):
        part, _ = asyncio.run(a.collect(10))
        interleaved += part
        asyncio.run(b.collect(10))

    def contexts(records):
        return [r.query_context.tolist() if r.query_context is not None else None for r in records]

    assert contexts(interleaved) == contexts(alone)


# --- configuration and checkpoints -------------------------------------------------------------------


def test_config_requires_consultation_and_keeps_the_disabled_hash():
    raw = load_config(REPO / "examples/baseline.yaml").model_dump(mode="json")
    raw["policy"]["query_gate"] = {"context_features": True}
    with pytest.raises(ConfigError, match="query_gate"):
        parse_config(raw)
    base = load_config(REPO / "examples/assisted.yaml").model_dump(mode="json")
    explicit = {**base, "policy": {**base["policy"], "query_gate": {"context_features": False}}}
    assert config_hash(parse_config(base)) == config_hash(parse_config(explicit))


def test_checkpoint_refuses_a_gate_with_different_inputs(tmp_path):
    _, with_context = _collector(context=True)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, with_context, torch.optim.Adam(with_context.parameters()), 0, 0, "h")
    load_checkpoint(path, RecurrentPolicy(_config(True).policy, consultation_enabled=True), None)
    with pytest.raises(PolicyRepresentationMismatchError, match="query_gate"):
        load_checkpoint(path, RecurrentPolicy(_config(False).policy, consultation_enabled=True), None)
