"""Baseline-to-assisted PPO warm start (``warm_start.checkpoint``).

A warm start initializes a NEW training run from the policy weights of a
previously trained run -- typically a PPO-only (``consultation.mode:
disabled``) baseline -- and then trains it under its own configuration,
typically with the Plan Maker enabled. It is not a resume:

* only policy weights are taken from the source checkpoint; the optimizer
  (Adam moments), LR scheduler, RNG state, environment-step and update
  counters all start fresh, exactly as for a run from random
  initialization. The new run's step budget counts only its own steps; the
  source's budget is recorded in ``warm_start.json``.
* every parameter the target policy shares with the source (graph encoder,
  recurrent core, action encoder and scorer, critic, completion head, stop
  head, exploration-aware stop weights, information-gain head, ...) is
  copied and must match in name and shape; a shared parameter that is
  missing from the source or has a different shape raises
  :class:`WarmStartError` -- nothing is silently skipped.
* consultation-specific parameters (Query Gate, trust head, advice scale)
  keep the target's own initialization (seeded by ``experiment.seed``)
  when the source has none; when the source has them too (an assisted
  source) they are copied like every other shared parameter.
* the optional architecture components that change shared parameter
  shapes (``RecurrentPolicy.architecture_features()`` other than the
  consultation-specific ``query_gate_context``, plus the ablation and
  scorer-input flags) must be identical; the FINISH-reward semantics the
  source trained under must equal the target's.

Nothing here touches PPO, the rollout, consultation or the reward: the
warm-started run is an ordinary run whose initial weights differ.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from marla.learning.checkpoint import (
    POLICY_REPRESENTATION_VERSION,
    AdviceScaleMismatchError,
    RecurrentInputMismatchError,
    check_architecture_semantics,
    saved_advice_scale_semantics,
)
from marla.learning.recurrent_policy import RecurrentPolicy

# Top-level modules that exist only for consultation (MARLA_FULL).
CONSULTATION_MODULES = ("query_gate", "trust_head", "advice_scale")
# architecture_features() entries that only change consultation-specific modules.
CONSULTATION_FEATURES = ("query_gate_context",)


class WarmStartError(Exception):
    """The source checkpoint cannot initialize the target policy."""


def is_consultation_parameter(name: str) -> bool:
    return name.split(".", 1)[0] in CONSULTATION_MODULES


@dataclass
class WarmStartReport:
    source_checkpoint: str
    source_sha256: str
    source_environment_steps: int
    source_update_count: int
    source_config_hash: str
    source_consultation: bool
    source_architecture: dict[str, Any]
    target_architecture: dict[str, Any]
    finish_reward_semantics: dict[str, Any] | None
    transferred: list[str] = field(default_factory=list)
    newly_initialized: list[str] = field(default_factory=list)
    transferred_parameters: int = 0
    newly_initialized_parameters: int = 0
    # Consultation parameters of an assisted source with no place in the
    # target (e.g. a learned advice_scale.alpha_bar when the target uses a
    # fixed scale): listed, never silently dropped.
    discarded_source_consultation: list[str] = field(default_factory=list)
    source_advice_scale: dict | None = None
    target_advice_scale: dict | None = None
    optimizer_policy: str = "fresh Adam (no optimizer state transferred); fresh LR scheduler; counters start at 0"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _architecture(data_or_policy: Any) -> dict[str, Any]:
    if isinstance(data_or_policy, RecurrentPolicy):
        policy = data_or_policy
        return {
            "policy_representation_version": POLICY_REPRESENTATION_VERSION,
            "visible_target_progress_enabled": policy.visible_target_progress_enabled,
            "visible_subnet_exploration_enabled": policy.visible_subnet_exploration_enabled,
            "completion_predictor_enabled": policy.completion_predictor_enabled,
            "action_evidence_enabled": policy.action_evidence_enabled,
            "action_history_enabled": policy.action_history_enabled,
            "architecture_features": policy.architecture_features(),
            "consultation_enabled": policy.consultation_enabled,
        }
    data = data_or_policy
    return {
        "policy_representation_version": data.get("policy_representation_version"),
        "visible_target_progress_enabled": data.get("visible_target_progress_enabled"),
        "visible_subnet_exploration_enabled": data.get("visible_subnet_exploration_enabled"),
        "completion_predictor_enabled": data.get("completion_predictor_enabled"),
        "action_evidence_enabled": bool(data.get("action_evidence_enabled", False)),
        "action_history_enabled": bool(data.get("action_history_enabled", False)),
        "architecture_features": dict(data.get("architecture_features") or {}),
        "consultation_enabled": any(is_consultation_parameter(k) for k in data["policy_state_dict"]),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def warm_start_policy(
    path: str | Path,
    policy: RecurrentPolicy,
    expected_finish_reward: dict[str, Any] | None = None,
) -> WarmStartReport:
    """Copy every shared parameter of the checkpoint at ``path`` into
    ``policy`` in place (see the module docstring) and report what was done.
    Raises :class:`WarmStartError` before touching ``policy`` when anything
    is incompatible."""
    path = Path(path)
    if not path.is_file():
        raise WarmStartError(f"warm_start.checkpoint not found: {path}")
    data = torch.load(path, map_location="cpu", weights_only=False)
    source, target = _architecture(data), _architecture(policy)

    problems = []
    for key in ("policy_representation_version", "visible_target_progress_enabled",
                "visible_subnet_exploration_enabled", "completion_predictor_enabled",
                "action_evidence_enabled", "action_history_enabled"):
        if source[key] != target[key]:
            problems.append(f"{key}: checkpoint {source[key]!r}, target {target[key]!r}")
    names = (set(source["architecture_features"]) | set(target["architecture_features"])) - set(CONSULTATION_FEATURES)
    for name in sorted(names):
        s = bool(source["architecture_features"].get(name, False))
        t = bool(target["architecture_features"].get(name, False))
        if s != t:
            problems.append(f"architecture feature {name}: checkpoint {s}, target {t}")
    try:
        check_architecture_semantics(data, policy, path)
    except (AdviceScaleMismatchError, RecurrentInputMismatchError) as exc:
        problems.append(str(exc))
    saved_reward = data.get("finish_reward_semantics")
    if expected_finish_reward is not None and saved_reward != expected_finish_reward:
        problems.append(f"FINISH-reward semantics: checkpoint {saved_reward!r}, target {expected_finish_reward!r}")

    source_state = data["policy_state_dict"]
    target_state = policy.state_dict()
    transferred, fresh = [], []
    for name, tensor in target_state.items():
        if name in source_state:
            if tuple(source_state[name].shape) != tuple(tensor.shape):
                problems.append(f"shape of {name}: checkpoint {tuple(source_state[name].shape)}, "
                                f"target {tuple(tensor.shape)}")
            else:
                transferred.append(name)
        elif is_consultation_parameter(name):
            fresh.append(name)
        else:
            problems.append(f"shared parameter {name} is missing from the checkpoint")
    unused = sorted(n for n in source_state if n not in target_state and not is_consultation_parameter(n))
    if unused:
        problems.append("checkpoint parameters with no place in the target policy: " + ", ".join(unused))
    if problems:
        raise WarmStartError(
            f"Cannot warm-start from {path}: " + "; ".join(problems)
            + ". A warm start copies every shared parameter; configure the target policy with the source's "
            "architecture (only consultation-specific components may differ)."
        )

    with torch.no_grad():
        for name in transferred:
            target_state[name].copy_(source_state[name].to(target_state[name].device, target_state[name].dtype))
    numel = {name: tensor.numel() for name, tensor in target_state.items()}
    return WarmStartReport(
        source_checkpoint=str(path.resolve()),
        source_sha256=_sha256(path),
        source_environment_steps=int(data["environment_steps"]),
        source_update_count=int(data["update_count"]),
        source_config_hash=data["config_hash"],
        source_consultation=source["consultation_enabled"],
        source_architecture=source,
        target_architecture=target,
        finish_reward_semantics=saved_reward,
        transferred=transferred,
        newly_initialized=fresh,
        transferred_parameters=sum(numel[n] for n in transferred),
        newly_initialized_parameters=sum(numel[n] for n in fresh),
        discarded_source_consultation=sorted(
            n for n in source_state if n not in target_state and is_consultation_parameter(n)
        ),
        source_advice_scale=saved_advice_scale_semantics(data),
        target_advice_scale=policy.advice_scale_semantics(),
    )
