"""Baseline-to-assisted warm start (warm_start.checkpoint, marla.learning.warm_start):
shared-parameter transfer, fresh consultation modules, incompatibility errors,
genuine assisted collection/replay/gradients after the transfer, cost
accounting, checkpoints and the config hash."""

from __future__ import annotations

import asyncio
import random
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from marla.config.loader import config_hash, load_config, parse_config
from marla.environment.nasimemu_adapter import NasimEmuAdapter
from marla.learning.checkpoint import load_checkpoint, save_checkpoint
from marla.learning.ppo import SequenceChunk, _replay_chunk, optimize
from marla.learning.rollout import ConsultationResult, RolloutCollector
from marla.learning.trainer import build_policy_and_optimizer
from marla.learning.warm_start import CONSULTATION_MODULES, WarmStartError, warm_start_policy

REPO = Path(__file__).resolve().parents[1]
MULTI_SUBNET = str(REPO / "src/marla/scenarios/diagnostic/evidence_c_multi_target.v2.yaml")
CPU = torch.device("cpu")


def _config(assisted: bool, exploration=False, history=True, hidden=None, finish_reward=None, checkpoint=None):
    raw = load_config(REPO / "examples/assisted.yaml").model_dump(mode="json")
    raw["environment"].update(scenario=MULTI_SUBNET, max_episode_steps=30)
    raw["policy"]["stop_head"]["exploration_features"] = {"enabled": exploration}
    raw["policy"]["action_history"] = {"enabled": history}
    if hidden is not None:
        raw["policy"]["recurrent"]["hidden_size"] = hidden
    if finish_reward is not None:
        raw["objective"]["successful_finish_reward"] = finish_reward
    if not assisted:
        raw["consultation"] = {"mode": "disabled"}
        raw["gatekeeper"] = None
        raw["agents"] = []
        raw["policy"].pop("query_gate", None)
    raw["warm_start"] = {"checkpoint": checkpoint}
    return parse_config(raw)


def _build(config, seed):
    torch.manual_seed(seed)
    return build_policy_and_optimizer(config, CPU, consultation_enabled=config.consultation.mode == "learned")


def _source_checkpoint(tmp_path, seed=1, **kwargs) -> tuple[Path, dict]:
    """A PPO-only checkpoint whose weights differ from any fresh init (one PPO update)."""
    config = _config(False, **kwargs)
    policy, optimizer = _build(config, seed)
    collector = RolloutCollector(NasimEmuAdapter(MULTI_SUBNET, 30), policy, run_id="src", base_seed=seed)
    records, _ = asyncio.run(collector.collect(32))
    optimize(policy, optimizer, records, [1.0] * len(records), [0.0] * len(records), config.policy.ppo, 8, 2, CPU,
             random.Random(0))
    path = tmp_path / "source.pt"
    save_checkpoint(path, policy, optimizer, update_count=7, environment_steps=32, config_hash=config_hash(config),
                    finish_reward_semantics=config.objective.effective_finish_reward())
    return path, {k: v.clone() for k, v in policy.state_dict().items()}


def _stub_consult(accept=True):
    async def consult_fn(legal_actions, *args, **kwargs):
        if not accept:
            return ConsultationResult(status="schema_rejected", scores=None, request_id="q")
        n = len(legal_actions)
        return ConsultationResult(status="accepted", request_id="q",
                                  scores={a.action_id: (i + 1) / (n + 1) for i, a in enumerate(legal_actions)})
    return consult_fn


def _warm_assisted(tmp_path, seed=2, **kwargs):
    source, source_state = _source_checkpoint(tmp_path, **kwargs)
    config = _config(True, **kwargs)
    policy, optimizer = _build(config, seed)
    report = warm_start_policy(source, policy, expected_finish_reward=config.objective.effective_finish_reward())
    return config, policy, optimizer, report, source_state


def test_transfers_every_shared_parameter_and_freshly_initializes_consultation_modules(tmp_path):
    config, policy, _, report, source_state = _warm_assisted(tmp_path, exploration=True)
    fresh, _ = _build(config, 2)  # same seed, no warm start: the expected consultation-module init
    state, fresh_state = policy.state_dict(), fresh.state_dict()
    consultation = [n for n in state if n.split(".")[0] in CONSULTATION_MODULES]
    assert consultation and sorted(report.newly_initialized) == sorted(consultation)
    assert sorted(report.transferred) == sorted(n for n in state if n not in consultation)
    assert "stop_exploration_weight" in report.transferred and any(n.startswith("completion_head") for n in report.transferred)
    for name in report.transferred:
        assert torch.equal(state[name], source_state[name]), name
    for name in consultation:
        assert torch.equal(state[name], fresh_state[name]), name
    # the source differs from a fresh init, so the copy is real
    assert any(not torch.equal(source_state[n], fresh_state[n]) for n in report.transferred)
    assert report.source_environment_steps == 32 and report.source_update_count == 7 and not report.source_consultation
    assert report.target_architecture["consultation_enabled"] is True
    assert report.transferred_parameters + report.newly_initialized_parameters == sum(p.numel() for p in policy.parameters())
    assert len(report.source_sha256) == 64


def test_optimizer_starts_fresh_and_tracks_the_transferred_parameters(tmp_path):
    _, policy, optimizer, _, _ = _warm_assisted(tmp_path)
    assert optimizer.state_dict()["state"] == {}
    tracked = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert tracked == {id(p) for p in policy.parameters()}


@pytest.mark.parametrize("change", ["exploration", "history", "hidden", "finish_reward"])
def test_incompatible_sources_raise_and_leave_the_target_untouched(tmp_path, change):
    source, _ = _source_checkpoint(tmp_path)
    kwargs = {"exploration": {"exploration": True}, "history": {"history": False}, "hidden": {"hidden": 32},
              "finish_reward": {"finish_reward": 7.0}}[change]
    config = _config(True, **kwargs)
    policy, _ = _build(config, 2)
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    with pytest.raises(WarmStartError):
        warm_start_policy(source, policy, expected_finish_reward=config.objective.effective_finish_reward())
    assert all(torch.equal(before[k], v) for k, v in policy.state_dict().items())


def test_missing_checkpoint_raises(tmp_path):
    policy, _ = _build(_config(True), 2)
    with pytest.raises(WarmStartError, match="not found"):
        warm_start_policy(tmp_path / "nope.pt", policy)


def test_an_assisted_source_also_transfers_its_consultation_modules(tmp_path):
    config = _config(True)
    source_policy, optimizer = _build(config, 5)
    path = tmp_path / "assisted.pt"
    save_checkpoint(path, source_policy, optimizer, update_count=1, environment_steps=8, config_hash="x",
                    finish_reward_semantics=config.objective.effective_finish_reward())
    target, _ = _build(config, 6)
    report = warm_start_policy(path, target)
    assert report.newly_initialized == [] and report.source_consultation
    assert all(torch.equal(a, b) for a, b in zip(source_policy.state_dict().values(), target.state_dict().values()))


@pytest.mark.parametrize("accept", [True, False])
def test_warm_started_assisted_collection_replay_and_costs(tmp_path, accept):
    _, policy, _, _, _ = _warm_assisted(tmp_path)
    collector = RolloutCollector(NasimEmuAdapter(MULTI_SUBNET, 30), policy, run_id="r", base_seed=3,
                                 consultation_enabled=True, consultation_cost=0.1, consult_fn=_stub_consult(accept))
    torch.manual_seed(0)
    records, _ = asyncio.run(collector.collect(80))
    assert any(r.sampled_query for r in records)
    for r in records:
        if r.stop_selected:
            assert not r.sampled_query and r.consultation_cost == 0.0 and r.old_query_probability is None
        else:
            assert r.consultation_cost == (0.1 if r.sampled_query else 0.0)
            assert r.training_reward == pytest.approx(r.nasimemu_reward - r.consultation_cost)
        if r.sampled_query and accept:
            # the advice actually used at collection is stored with the transition (no re-query in PPO)
            assert r.plan_maker_scores_in_action_order is not None and r.beta is not None
    episode = [r for r in records if r.episode_id == records[0].episode_id]
    chunk = SequenceChunk(records=episode, advantages=[0.0] * len(episode), returns=[0.0] * len(episode))
    with torch.no_grad():
        replay = _replay_chunk(policy, chunk, CPU, 0.1)
    assert torch.allclose(replay.new_joint_log_probs, torch.tensor([r.old_joint_log_probability for r in episode]),
                          atol=1e-5)


def test_ppo_trains_query_gate_and_trust_after_a_warm_start(tmp_path):
    config, policy, optimizer, _, _ = _warm_assisted(tmp_path)
    calls = []
    consult = _stub_consult()

    async def counting(*args, **kwargs):
        calls.append(1)
        return await consult(*args, **kwargs)

    collector = RolloutCollector(NasimEmuAdapter(MULTI_SUBNET, 30), policy, run_id="r", base_seed=3,
                                 consultation_enabled=True, consultation_cost=0.1, consult_fn=counting)
    torch.manual_seed(0)
    records, _ = asyncio.run(collector.collect(96))
    collected_calls = len(calls)
    assert collected_calls == sum(r.sampled_query for r in records) > 0
    gate = {n: p.detach().clone() for n, p in policy.named_parameters() if n.startswith(("query_gate", "trust_head"))}
    metrics = optimize(policy, optimizer, records, [1.0 if r.sampled_query else -1.0 for r in records],
                       [0.0] * len(records), config.policy.ppo, 8, 2, CPU, random.Random(0), consultation_cost=0.1)
    assert all(torch.isfinite(torch.tensor(m["policy_loss"])) for m in metrics)
    assert len(calls) == collected_calls  # PPO never re-queries the Plan Maker
    changed = {n for n, p in policy.named_parameters() if n in gate and not torch.equal(p.detach(), gate[n])}
    assert any(n.startswith("query_gate") for n in changed) and any(n.startswith("trust_head") for n in changed)


def test_query_gate_and_trust_receive_gradients(tmp_path):
    config, policy, _, _, _ = _warm_assisted(tmp_path)
    collector = RolloutCollector(NasimEmuAdapter(MULTI_SUBNET, 30), policy, run_id="r", base_seed=3,
                                 consultation_enabled=True, consultation_cost=0.1, consult_fn=_stub_consult())
    torch.manual_seed(0)
    records, _ = asyncio.run(collector.collect(96))
    queried = [r for r in records if r.sampled_query and r.beta is not None]
    assert queried
    episode_ids = {r.episode_id for r in queried}
    episode = [r for r in records if r.episode_id in episode_ids][:30]
    chunk = SequenceChunk(records=episode, advantages=[1.0] * len(episode), returns=[0.0] * len(episode))
    replay = _replay_chunk(policy, chunk, CPU, 0.1)
    replay.new_joint_log_probs.sum().backward()
    for prefix in ("query_gate", "trust_head"):
        grads = [p.grad for n, p in policy.named_parameters() if n.startswith(prefix)]
        assert any(g is not None and torch.count_nonzero(g) > 0 for g in grads), prefix


def test_checkpoint_of_a_warm_started_run_round_trips(tmp_path):
    config, policy, optimizer, _, _ = _warm_assisted(tmp_path)
    path = tmp_path / "assisted_ckpt.pt"
    save_checkpoint(path, policy, optimizer, update_count=0, environment_steps=0, config_hash=config_hash(config),
                    finish_reward_semantics=config.objective.effective_finish_reward())
    other, _ = _build(config, 9)
    load_checkpoint(path, other, None)
    assert all(torch.equal(a, b) for a, b in zip(policy.state_dict().values(), other.state_dict().values()))


def test_config_hash_ignores_an_unset_warm_start_and_includes_a_set_one():
    plain = _config(True)
    raw = plain.model_dump(mode="json")
    del raw["warm_start"]  # a config written before the block existed
    assert config_hash(parse_config(raw)) == config_hash(plain)
    assert config_hash(plain) != config_hash(_config(True, checkpoint="a.pt"))
    assert config_hash(_config(True, checkpoint="a.pt")) != config_hash(_config(True, checkpoint="b.pt"))


def test_cli_refuses_a_missing_warm_start_checkpoint(tmp_path):
    import yaml

    from marla.cli import app

    raw = _config(False, checkpoint=str(tmp_path / "missing.pt")).model_dump(mode="json")
    raw["metrics"]["output_directory"] = str(tmp_path / "runs")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    result = CliRunner().invoke(app, ["run", str(path)])
    assert result.exit_code == 1
    assert "warm_start.checkpoint not found" in result.output


@pytest.mark.integration
def test_marla_run_applies_a_warm_start_and_records_it(tmp_path):
    """End to end through `marla run` (embedded XMPP): a tiny baseline run, then a
    second run warm-started from its checkpoint via a path relative to the config."""
    import os
    import subprocess
    import sys
    import json

    import yaml

    def tiny(run_id, warm_start=None):
        data = yaml.safe_load((REPO / "examples/baseline.yaml").read_text())
        data["experiment"]["run_id"] = run_id
        data["environment"].update(scenario=str(REPO / "tests/data/scenarios/sm_entry_dmz_one_target.v2.yaml"),
                                   max_episode_steps=5)
        data["policy"]["ppo"].update(total_environment_steps=12, steps_per_env=12, epochs=1, minibatch_sequences=2)
        data["policy"]["recurrent"]["sequence_length"] = 4
        data["metrics"]["output_directory"] = str(tmp_path / "runs")
        if warm_start:
            data["warm_start"] = {"checkpoint": warm_start}
        path = tmp_path / f"{run_id}.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return path

    env = {**os.environ, "MARLA_RL_ORCHESTRATOR_PASSWORD": "testpass"}

    def run(path):
        result = subprocess.run([sys.executable, "-m", "marla", "run", str(path)], cwd=REPO, env=env,
                                capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        return result

    run(tiny("ws-source"))
    source = next((tmp_path / "runs").rglob("ws-source/checkpoint.pt"))
    result = run(tiny("ws-target", warm_start=os.path.relpath(source, tmp_path)))
    assert "Warm start from" in result.stdout
    target_dir = next((tmp_path / "runs").rglob("ws-target/warm_start.json")).parent
    report = json.loads((target_dir / "warm_start.json").read_text())
    assert report["newly_initialized"] == [] and report["source_environment_steps"] == 12
    assert report["source_checkpoint"] == str(source.resolve())
    assert "12 environment steps" in result.stdout  # the target's own budget, not 12 + 12
