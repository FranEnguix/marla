"""Architecture cost profiling of a MARLA policy configuration (``marla profile``).

Builds the policy a config describes, collects real decisions on the
config's scenario with :class:`marla.learning.rollout.RolloutCollector`, and
measures (see :mod:`marla.metrics.profiling` for the measurement rules):

* parameters per module, checkpoint size;
* per-decision wall-clock time of collection, split into environment
  simulation, observation/feature construction, the policy network and its
  modules, the Query Gate, advice integration and consultation (a stub
  Plan Maker that answers instantly -- LLM, Gatekeeper and messaging costs
  are measured separately); FINISH and CONTINUE decisions are counted;
* steady-state inference latency of ``policy.step`` replayed on the
  recorded inputs, and its counted matmul FLOPs;
* PPO update time on the collected batch and the training-time memory it
  allocates (gradients, Adam state; CUDA peaks on GPU);
* episode-dependent memory: recurrent state, rollout-buffer bytes per
  transition, and the host-action memory.

Only APIs shared with older checkouts are used (collector, ``policy.step``,
``ppo.optimize``, ``save_checkpoint``), so the module can be loaded by path
to profile e.g. the flat-FINISH policy of commit d34a069 on equal inputs.
Stage timings are inclusive (a policy step contains its encoder); never sum
nested stages.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import random
import sys
import tempfile
import time
from pathlib import Path

import torch

if __package__:
    from marla.metrics import profiling as prof
else:  # run by path inside another checkout: load the sibling profiling.py
    _spec = importlib.util.spec_from_file_location("marla_profiling", Path(__file__).with_name("profiling.py"))
    prof = importlib.util.module_from_spec(_spec)
    sys.modules["marla_profiling"] = prof  # dataclasses resolve their module through sys.modules
    _spec.loader.exec_module(prof)

# Collection stages: (dotted target within the run, attribute, label). Targets
# are resolved at run time; missing ones (older checkouts, disabled features)
# are skipped.
ENV_STAGES = (("adapter", "reset", "env.reset"), ("adapter", "step", "env.step"),
              ("adapter", "legal_actions", "env.legal_actions"), ("adapter", "to_pyg_data", "features.graph_observation"))
FEATURE_FUNCTIONS = (
    ("compute_compatibility_matrix", "features.compatibility"),
    ("extract_visible_host_facts", "features.visible_host_facts"),
    ("extract_visible_network_exploration", "features.network_exploration"),
    ("subnet_exploration_counts", "features.stop_exploration_counts"),
    ("compute_stop_exploration_features", "features.stop_exploration_tensor"),
    ("assemble_visible_progress", "features.visible_progress"),
    ("compute_state_delta", "features.state_delta"),
    ("compute_query_probability", "policy.query_gate"),
    ("build_observation_summary", "consultation.observation_summary"),
    ("build_scoped_observation", "consultation.scoped_observation"),
)
MEMORY_METHODS = (("evidence_matrix", "features.action_evidence"), ("history_matrix", "features.action_history"),
                  ("information_gap_matrix", "features.information_gap"), ("query_context", "features.query_context"),
                  ("record", "memory.record"), ("selected_action_context", "memory.selected_action_context"))
POLICY_MODULES = (("graph_encoder", "forward", "policy.graph_encoder"),
                  ("action_encoder", "encode_descriptors", "policy.action_encoder"),
                  ("recurrent_core", "forward", "policy.recurrent_core"), ("base_scorer", "forward", "policy.base_scorer"),
                  ("critic", "forward", "policy.critic"), ("completion_head", "forward", "policy.completion_head"),
                  ("information_gain_head", "forward", "policy.information_gain_head"),
                  ("trust_head", "forward", "policy.trust_head"))
POLICY_METHODS = (("step", "policy.step"), ("stop_logits", "policy.stop_logits"), ("apply_advice", "policy.apply_advice"),
                  ("advance_recurrent_state", "policy.advance_recurrent_state"))


def is_finish(record) -> bool:
    stop = getattr(record, "stop_selected", None)
    if stop is not None:
        return bool(stop)
    return bool(record.legal_action_descriptors[record.selected_action_index].is_finish)


def build_policy(config, device: torch.device):
    from marla.learning.recurrent_policy import RecurrentPolicy

    consultation = getattr(config.consultation, "mode", None) == "learned"
    kwargs = {"consultation_enabled": consultation}
    strength = getattr(getattr(config, "consultation", None), "effective_subnet_discouragement_strength", None)
    if consultation and callable(strength):
        kwargs["subnet_discouragement_strength"] = strength()
    return RecurrentPolicy(config.policy, **kwargs).to(device), consultation


async def _stub_consult(legal_actions, *args, **kwargs):
    from marla.learning.rollout import ConsultationResult

    n = len(legal_actions)
    return ConsultationResult(status="accepted", request_id="profile",
                              scores={a.action_id: (i + 1) / (n + 1) for i, a in enumerate(legal_actions)})


def make_collector(config, policy, consultation: bool, seed: int):
    from marla.environment.nasimemu_adapter import NasimEmuAdapter
    from marla.learning.rollout import RolloutCollector

    adapter = NasimEmuAdapter(config.environment.scenario, config.environment.max_episode_steps)
    kwargs = {}
    if consultation:
        kwargs = {"consultation_enabled": True, "consultation_cost": float(getattr(config.consultation, "cost", 0.0) or 0.0),
                  "consult_fn": _stub_consult}
    return RolloutCollector(adapter=adapter, policy=policy, run_id="profile", base_seed=seed, **kwargs), adapter


def _stage_timer(collector, adapter, policy, device) -> prof.StageTimer:
    import marla.learning.rollout as rollout_module

    timer = prof.StageTimer(device)
    for _, attribute, label in ENV_STAGES:
        timer.wrap(adapter, attribute, label)
    for name, label in FEATURE_FUNCTIONS:
        timer.wrap(rollout_module, name, label)
    memory = getattr(collector, "_action_memory", None)
    for name, label in MEMORY_METHODS:
        timer.wrap(memory, name, label)
    for child, attribute, label in POLICY_MODULES:
        timer.wrap(getattr(policy, child, None), attribute, label)
    for name, label in POLICY_METHODS:
        timer.wrap(policy, name, label)
    timer.wrap(collector, "_consult_fn", "consultation.plan_maker_stub")
    return timer


def _step_kwargs(policy, record, device) -> dict:
    kwargs = {}
    if getattr(policy, "action_context_dim", 0):
        from marla.learning.ppo import stored_action_context

        kwargs["action_context"] = stored_action_context(policy, record, device)
    if getattr(policy, "stop_exploration_enabled", False):
        kwargs["stop_features"] = record.stop_exploration_features
    return kwargs


def replay_step_fn(policy, records, device):
    """A zero-argument callable that runs ``policy.step`` on the next recorded
    decision's inputs (cycling), without gradients."""
    from marla.environment.graph import GraphObservation
    from marla.learning.recurrent_policy import RecurrentState

    prepared = []
    for r in records:
        state = RecurrentState(z=r.initial_gru_hidden_state, previous_action_embedding=r.previous_action_embedding,
                               previous_reward=r.previous_training_reward, previous_query=float(r.previous_query))
        graph = GraphObservation(data=r.graph_data, node_key_to_index=r.node_key_to_index)
        prepared.append((graph, r.legal_action_descriptors, state, r.compatibility_features, r.visible_progress,
                         _step_kwargs(policy, r, device)))
    index = {"i": 0}

    def run():
        graph, legal, state, compat, progress, kwargs = prepared[index["i"] % len(prepared)]
        index["i"] += 1
        with torch.no_grad():
            return policy.step(graph, legal, state, compat, progress, **kwargs)

    return run


def _stats(timer: prof.StageTimer) -> dict:
    return {k: v.to_dict() for k, v in sorted(timer.stats().items()) if v is not None}


def profile_config(config, *, collect_steps: int = 1024, warmup: int = 20, repeats: int = 200,
                   device: str = "cpu", seed: int | None = None, update: bool = True) -> dict:
    """Profile one configuration. ``collect_steps`` decisions are collected
    (one environment stream) and reused for replay and the PPO update."""
    from marla.learning.checkpoint import save_checkpoint
    from marla.learning.ppo import optimize

    dev = torch.device(device)
    seed = int(config.experiment.seed if seed is None else seed)
    torch.manual_seed(seed)
    policy, consultation = build_policy(config, dev)
    result: dict = {"environment": prof.environment_info(), "device": str(dev), "consultation_stubbed": consultation,
                    "collect_steps": collect_steps, "warmup": warmup, "repeats": repeats, "seed": seed}

    breakdown = prof.parameter_breakdown(policy)
    result["parameters"] = {"modules": breakdown, "total": sum(r["parameters"] for r in breakdown),
                            "trainable": sum(r["trainable"] for r in breakdown),
                            "bytes": sum(r["bytes"] for r in breakdown)}
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.policy.ppo.optimizer.learning_rate)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "checkpoint.pt"
        save_checkpoint(path, policy, optimizer, 0, 0, "profile")
        fresh_checkpoint = path.stat().st_size

    # --- collection: real decisions, staged timing ------------------------------------------------
    collector, adapter = make_collector(config, policy, consultation, seed)
    timer = _stage_timer(collector, adapter, policy, dev)
    rss_before = prof.process_memory()
    with timer:
        start = time.perf_counter()
        records, summaries = asyncio.run(collector.collect(collect_steps))
        collect_seconds = time.perf_counter() - start
    finishes = sum(is_finish(r) for r in records)
    queried = sum(bool(getattr(r, "sampled_query", False)) for r in records)
    result["collection"] = {
        "decisions": len(records), "episodes_finished": len(summaries), "finish_decisions": finishes,
        "continue_decisions": len(records) - finishes, "queried_decisions": queried,
        "wall_seconds": collect_seconds, "decisions_per_second": len(records) / collect_seconds,
        "stages": _stats(timer),
    }

    # --- inference: steady-state policy.step on recorded inputs -------------------------------------
    run = replay_step_fn(policy, records, dev)
    policy.eval()
    result["inference"] = {"policy_step": prof.time_repeated(run, warmup, repeats, dev).to_dict()}
    stage_timer = prof.StageTimer(dev)
    for child, attribute, label in POLICY_MODULES:
        stage_timer.wrap(getattr(policy, child, None), attribute, label)
    stage_timer.wrap(policy, "stop_logits", "policy.stop_logits")
    with stage_timer:
        for _ in range(repeats):
            run()
    result["inference"]["stages"] = _stats(stage_timer)
    result["inference"]["counted_flops_one_step"] = prof.counted_matmul_flops(run)
    candidates = [len(r.legal_action_descriptors) for r in records]
    nodes = [int(r.graph_data.num_nodes) for r in records]
    result["inference"]["workload"] = {"mean_candidates": sum(candidates) / len(candidates),
                                       "max_candidates": max(candidates), "mean_graph_nodes": sum(nodes) / len(nodes)}
    if dev.type == "cuda":
        result["inference"]["cuda_memory_one_step"] = prof.cuda_peak_memory(run, dev)
    policy.train()

    # --- memory of episode-dependent state ----------------------------------------------------------
    recurrent = policy.initial_recurrent_state()
    memory = getattr(collector, "_action_memory", None)
    buffer = prof.deep_tensor_bytes(records)
    result["memory"] = {
        "parameter_bytes": result["parameters"]["bytes"],
        "checkpoint_bytes_fresh": fresh_checkpoint,
        "recurrent_state_bytes": prof.tensor_bytes([recurrent.z, recurrent.previous_action_embedding]),
        "rollout_buffer": {**buffer, "transitions": len(records),
                           "bytes_per_transition": (buffer["tensor_bytes"] + buffer["python_bytes"]) / len(records)},
        "action_memory_end_of_collection": prof.deep_tensor_bytes(memory) if memory is not None else None,
        "process_before_collection": rss_before, "process_after_collection": prof.process_memory(),
    }

    # --- training: one PPO update on the collected batch --------------------------------------------
    if update:
        ppo = config.policy.ppo
        rng = random.Random(seed)
        advantages = [rng.gauss(0.0, 1.0) for _ in records]
        returns = [0.0] * len(records)
        sequence_length = config.policy.recurrent.sequence_length

        def do_update():
            optimize(policy, optimizer, records, advantages, returns, ppo, sequence_length, ppo.minibatch_sequences,
                     dev, random.Random(seed), consultation_cost=float(getattr(getattr(config, "consultation", None),
                                                                                 "cost", 0.0) or 0.0))

        if dev.type == "cuda":
            cuda = prof.cuda_peak_memory(do_update, dev)
        else:
            cuda = None
        start = time.perf_counter()
        do_update()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        update_seconds = time.perf_counter() - start
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            save_checkpoint(path, policy, optimizer, 1, len(records), "profile")
            trained_checkpoint = path.stat().st_size
        result["training"] = {
            "ppo_update_seconds": update_seconds, "transitions": len(records), "epochs": ppo.epochs,
            "sequence_length": sequence_length, "minibatch_sequences": ppo.minibatch_sequences,
            "gradient_bytes": prof.gradient_bytes(policy), "adam_state_bytes": prof.optimizer_state_bytes(optimizer),
            "checkpoint_bytes_with_optimizer_state": trained_checkpoint, "cuda_memory_update": cuda,
            "process_after_update": prof.process_memory(),
            "note": "advantages are N(0,1) draws and returns 0: timing/memory only, not a learning update",
        }
    return result


def main(argv: list[str] | None = None) -> None:
    """``python architecture_cost.py CONFIG OUT.json [steps] [repeats] [device]`` -- used to profile
    another checkout (``PYTHONPATH`` selects it); ``marla profile`` is the CLI in this one."""
    import json

    from marla.config.loader import load_config

    args = sys.argv[1:] if argv is None else argv
    config = load_config(args[0])
    out = profile_config(config, collect_steps=int(args[2]) if len(args) > 2 else 1024,
                         repeats=int(args[3]) if len(args) > 3 else 200, device=args[4] if len(args) > 4 else "cpu")
    Path(args[1]).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
