"""Synthetic fixtures for the IJCAI infrastructure tests: tiny graph
observations and action lists (no simulator, no model, no network)."""

from __future__ import annotations

from pathlib import Path

import torch
from torch_geometric.data import Data

from marla.environment.action_compatibility import compute_compatibility_matrix
from marla.environment.actions import ActionDescriptor, finish_descriptor
from marla.environment.graph import NODE_FEATURE_DIM, GraphObservation
from marla.environment.visible_facts import compute_visible_progress

REPO = Path(__file__).resolve().parents[2]
INDEPENDENT = REPO / "examples/ijcai/independent.yaml"
ASSISTED = REPO / "examples/ijcai/assisted.yaml"
TARGETS = ("host-1-0", "host-1-1", "host-2-0")


def graph() -> GraphObservation:
    x = torch.zeros((len(TARGETS), NODE_FEATURE_DIM), dtype=torch.float32)
    x[:, 0] = 0.0
    x[1, 3] = 1.0
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    return GraphObservation(data=Data(x=x, edge_index=edge_index), node_key_to_index={k: i for i, k in enumerate(TARGETS)})


def actions() -> list[ActionDescriptor]:
    out = []
    for t in TARGETS:
        out.append(ActionDescriptor(f"service-scan:{t}", "service_scan", t, {}))
        out.append(ActionDescriptor(f"exploit:{t}:e_ssh", "exploit", t, {"service": "22_linux_ssh", "os": "linux"}))
    return [*out, finish_descriptor()]


def step(policy, recurrent_state=None):
    legal = actions()
    compat = compute_compatibility_matrix(legal, {})
    visible = compute_visible_progress({})
    kwargs = {}
    if policy.action_context_dim:
        kwargs["action_context"] = torch.zeros((len(legal), policy.action_context_dim))
    if policy.stop_exploration_enabled:
        from marla.environment.visible_facts import STOP_EXPLORATION_FEATURE_DIM

        kwargs["stop_features"] = torch.zeros(STOP_EXPLORATION_FEATURE_DIM)
    rstate = recurrent_state if recurrent_state is not None else policy.initial_recurrent_state()
    with torch.no_grad():
        return policy.step(graph(), legal, rstate, compat, visible, **kwargs)


def synthetic_calibration_record(difficulty: str, allowance: float, costs=(100.0, 300.0), method="always_consult_replay",
                                 **source_overrides):
    """A synthetic condition B calibration record (numbers are fixtures, not measurements)."""
    from marla.campaign.calibration import CalibrationRecord, EpisodeCost

    source = {"condition": "baseline", "checkpoint_kind": "independent", "split": "validation",
              "seed_collection": f"marla-benchmark://{difficulty}_validation.csv",
              "checkpoint_jobs": [f"independent_{difficulty}_r0", f"independent_{difficulty}_r1"]}
    source.update(source_overrides)
    return CalibrationRecord(
        difficulty=difficulty, allowance_gpu_seconds=allowance, method=method, source=source,
        episodes=[EpisodeCost(replicate=i % 2, eval_seed=2_000_000_000 + i, eligible_decisions=10 + i,
                              always_consult_gpu_seconds=float(c)) for i, c in enumerate(costs)],
        plan_maker_model={"name": "Qwen/Qwen3.5-9B", "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a"},
        latency_sample={"requests": 0} if method == "length_times_latency" else None,
    )
