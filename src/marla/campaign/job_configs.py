"""Materialize planned IJCAI campaign jobs into concrete run inputs (no execution).

* Training jobs (``pretrain``, ``independent``, ``assisted``) become full MARLA
  configs derived from ``examples/ijcai/{independent,assisted}.yaml``: the
  benchmark family's scenario and horizon, the frozen training seed list
  (pinned by SHA-256, restricted to the replicate's stream), the step budget,
  the replicate's seed, and -- for continuations -- the parent checkpoint as
  ``warm_start`` with ``start_after_warm_start`` so both continuations start
  on the same unused seed region after their parent.
* Continuation jobs (``independent`` and ``assisted``) additionally get the
  frozen matched PPO schedule (:data:`marla.campaign.protocol.CONTINUATION_PPO_SCHEDULE`:
  minibatch_sequences 4 and a constant learning rate, i.e. 64 optimizer
  steps over 4,096 transitions); pretraining keeps the template's schedule.
  The effective schedule is recorded in ``experiment.labels``.
* Evaluation jobs become JSON evaluation specs: the checkpoint run directory,
  the condition's :class:`~marla.evaluation.overrides.EvaluationOverrides`
  fields (or the names of the pending decisions that still block them), the
  frozen validation/test list and row count, the shared sampling seed, the
  policy mode, and the advisor config for inference-only assistance.

Paths inside generated files are relative: run outputs live under
``metrics.output_directory`` (relative to the directory a launcher runs in),
and ``warm_start.checkpoint`` is written relative to the generated config's
directory. Nothing here starts a run.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path, PurePosixPath

import yaml

from marla.campaign.planner import Job
from marla.campaign.protocol import (
    CONDITION_B_TRUST,
    CONDITIONS,
    CONTINUATION_PPO_SCHEDULE,
    RESOURCE_ALLOWANCE_GPU_SECONDS_PER_EPISODE,
    TRAINING_SEED_EXHAUSTION_POLICY,
)

# v3 (2026-12-24): continuation PPO schedule B1/F1, PPO schedule labels.
JOB_CONFIG_VERSION = "ijcai-job-config-v3"
PENDING_B_PROBABILITY = "PENDING(condition_b_calibration: p_B,d = min(1, B / C_hat_d))"


def calibration_record_path(difficulty: str) -> str:
    """Where a campaign keeps the condition B calibration record of a difficulty (relative to the launch dir)."""
    return f"calibration/{difficulty}/condition_b_calibration.json"


def _b_strategy_placeholder(difficulty: str) -> dict:
    return {"kind": "random", "probability": PENDING_B_PROBABILITY,
            "calibration_record": calibration_record_path(difficulty)}
POLICY_MODES = {
    "stochastic": "STOCHASTIC_POLICY",
    "greedy@0.5": "GREEDY",
    "greedy@calibrated": "GREEDY",
    "greedy_threshold_sweep": "GREEDY",
}


def load_registry() -> dict:
    from marla.scenarios import benchmark_dir

    return yaml.safe_load((benchmark_dir() / "benchmark.yaml").read_text(encoding="utf-8"))


def load_template(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _seed_list_sha256(family: str, split: str) -> str:
    from marla.scenarios import benchmark_resource_path
    from marla.scenarios.seed_collection import file_sha256

    return file_sha256(benchmark_resource_path(f"{family}_{split}.csv"))


def ppo_optimization_schedule(cfg: dict) -> dict:
    """Updates / minibatches / optimizer steps a training config performs
    (complete rollouts only: ``total_environment_steps`` must be a multiple of
    the rollout size, and each rollout a multiple of one minibatch, exactly as
    :func:`marla.learning.ppo.partition_minibatches` groups real transitions)."""
    ppo = cfg["policy"]["ppo"]
    sequence_length = int(cfg["policy"]["recurrent"]["sequence_length"])
    rollout = int(ppo["steps_per_env"]) * int(ppo["num_envs"])
    total = int(ppo["total_environment_steps"])
    minibatch = int(ppo["minibatch_sequences"]) * sequence_length
    if total % rollout or rollout % minibatch:
        raise ValueError(f"{total} steps / rollout {rollout} / minibatch {minibatch} transitions do not divide evenly")
    updates, per_epoch, epochs = total // rollout, rollout // minibatch, int(ppo["epochs"])
    scheduler = ppo.get("optimizer", {}).get("scheduler", {}) or {}
    return {
        "total_environment_steps": total, "steps_per_env": int(ppo["steps_per_env"]), "num_envs": int(ppo["num_envs"]),
        "transitions_per_rollout": rollout, "updates": updates, "epochs": epochs,
        "sequence_length": sequence_length, "minibatch_sequences": int(ppo["minibatch_sequences"]),
        "minibatches_per_epoch": per_epoch, "optimizer_steps_per_update": per_epoch * epochs,
        "optimizer_steps": updates * per_epoch * epochs,
        "learning_rate": float(ppo["optimizer"]["learning_rate"]), "scheduler": scheduler.get("type", "constant"),
        "sample_reuse": epochs,
    }


_BUDGET_DEPENDENT_KEYS = frozenset({"total_environment_steps", "updates", "optimizer_steps"})


def apply_continuation_ppo_schedule(cfg: dict) -> None:
    """Set the frozen continuation PPO schedule on a continuation config in place
    and verify the result (raises if the template's other PPO settings drifted)."""
    ppo = cfg["policy"]["ppo"]
    ppo["minibatch_sequences"] = CONTINUATION_PPO_SCHEDULE["minibatch_sequences"]
    ppo["optimizer"]["scheduler"] = {"type": CONTINUATION_PPO_SCHEDULE["scheduler"]}
    effective = ppo_optimization_schedule(cfg)
    # The per-rollout structure is frozen for any budget; the totals (updates,
    # optimizer steps) follow total_environment_steps, whose frozen value
    # (4,096) the campaign validation checks (marla.campaign.planner).
    diff = {k: (effective.get(k), v) for k, v in CONTINUATION_PPO_SCHEDULE.items()
            if k not in _BUDGET_DEPENDENT_KEYS and effective.get(k) != v}
    if diff:
        raise ValueError(f"continuation PPO schedule differs from the frozen B1/F1 schedule (effective, frozen): {diff}")


def run_directory(output_directory: str, campaign: str, job: Job) -> str:
    """``<output_directory>/<experiment name>/<run id>`` of a training job."""
    return str(PurePosixPath(output_directory) / f"ijcai_{campaign}" / job.job_id)


def training_config(job: Job, template: dict, registry: dict, campaign: str, config_dir: str | Path,
                    output_directory: str = "runs") -> dict:
    """The full MARLA config of a planned training job."""
    if job.kind not in ("pretrain", "independent", "assisted"):
        raise ValueError(f"{job.job_id} is not a training job")
    family = registry["families"][job.difficulty]
    cfg = copy.deepcopy(template)
    cfg["experiment"]["name"] = f"ijcai_{campaign}"
    cfg["experiment"]["run_id"] = job.job_id
    cfg["experiment"]["seed"] = int(job.seeds["experiment_seed"])
    cfg["experiment"]["labels"] = {
        **cfg["experiment"].get("labels", {}),
        "campaign": campaign, "job_id": job.job_id, "job_kind": job.kind, "difficulty": job.difficulty,
        "replicate": str(job.replicate), "job_config_version": JOB_CONFIG_VERSION,
    }
    env = cfg["environment"]
    env["scenario"] = f"marla-benchmark://{family['scenario']}"
    env["max_episode_steps"] = int(family["horizon"])
    env["seed_collection"] = {
        "path": f"marla-benchmark://{job.difficulty}_train.csv",
        "sha256": _seed_list_sha256(job.difficulty, "train"),
        "split": "train",
        "streams": [int(job.seeds["train_stream"])],
        "start_index": 0,
        "assignment": "interleaved",
        "on_exhaustion": TRAINING_SEED_EXHAUSTION_POLICY,
        "start_after_warm_start": job.kind != "pretrain",
    }
    cfg["policy"]["ppo"]["total_environment_steps"] = int(job.steps)
    if job.kind != "pretrain":
        apply_continuation_ppo_schedule(cfg)
    schedule = ppo_optimization_schedule(cfg)
    cfg["experiment"]["labels"].update({
        "ppo_schedule": "continuation_b1f1" if job.kind != "pretrain" else "template",
        "ppo_optimizer_steps": str(schedule["optimizer_steps"]),
        "ppo_minibatch_sequences": str(schedule["minibatch_sequences"]),
        "ppo_scheduler": schedule["scheduler"],
    })
    cfg.setdefault("metrics", {})["output_directory"] = output_directory
    cfg["metrics"]["eval_episodes"] = 0
    if job.kind == "pretrain":
        cfg.pop("warm_start", None)
    else:
        parent = job.depends_on[0]
        parent_ckpt = PurePosixPath(run_directory(output_directory, campaign, Job(parent, "pretrain", job.difficulty,
                                                                                  job.replicate))) / "checkpoint.pt"
        rel = _relative(parent_ckpt, config_dir)
        cfg["warm_start"] = {"checkpoint": rel}
    return cfg


def _relative(target: PurePosixPath, config_dir: str | Path) -> str:
    """``target`` (relative to the launch directory) as seen from ``config_dir``
    (also relative to the launch directory)."""
    depth = len(PurePosixPath(str(config_dir)).parts)
    return str(PurePosixPath(*([".."] * depth)) / target) if depth else str(target)


def evaluation_spec(job: Job, campaign: str, by_id: dict[str, Job], output_directory: str = "runs",
                    advisor_config: str | None = None) -> dict:
    """The evaluation spec of a planned evaluation job (inputs to
    :func:`marla.evaluation.checkpoint_eval.evaluate_checkpoint`)."""
    if job.kind != "evaluation":
        raise ValueError(f"{job.job_id} is not an evaluation job")
    source = by_id[job.depends_on[0]]
    condition = CONDITIONS[job.condition]
    overrides: dict = {}
    pending = list(job.pending_parameters)
    c = job.controls
    if job.experiment in ("principal", "validation", "calibration", "secondary-greedy"):
        if job.condition == "assisted_autonomous":
            overrides = {"query_mode": "never"}
        elif job.condition == "inference_assistance":
            overrides = {"query_mode": "predefined", "query_strategy": _b_strategy_placeholder(job.difficulty),
                         "gate_available": False, "fixed_trust": CONDITION_B_TRUST,
                         "consultation_allowance_gpu_seconds": RESOURCE_ALLOWANCE_GPU_SECONDS_PER_EPISODE,
                         "consultation_sampling_seed": job.seeds["sampling_seed"]}
        elif job.condition == "assisted_full":
            # D: learned gate and trust, the same allowance as B, never paced.
            overrides = {"consultation_allowance_gpu_seconds": RESOURCE_ALLOWANCE_GPU_SECONDS_PER_EPISODE,
                         "consultation_sampling_seed": job.seeds["sampling_seed"]}
    else:
        if c.get("query_mode") == "never":
            overrides = {"query_mode": "never"}
        elif c.get("query_mode") == "predefined":
            if c.get("probability") == "condition_b_calibration":
                strategy = _b_strategy_placeholder(job.difficulty)
            elif c.get("strategy") == "early" and c.get("until") == "budget_exhausted":
                strategy = {"kind": "early", "until_budget_exhausted": True}
            else:
                strategy = {"kind": c["strategy"], "parameters": "PENDING"}
            overrides = {"query_mode": "predefined", "query_strategy": strategy}
            if c.get("gate_available") is False:
                overrides["gate_available"] = False
        if c.get("query_mode") != "never":
            # Every consultation-enabled control: the same allowance and the
            # same consultation stream as the principal conditions.
            overrides["consultation_allowance_gpu_seconds"] = RESOURCE_ALLOWANCE_GPU_SECONDS_PER_EPISODE
            overrides["consultation_sampling_seed"] = job.seeds["sampling_seed"]
        if "fixed_trust" in c:
            overrides["fixed_trust"] = c["fixed_trust"]
        if c.get("advice_application") == "ignore":
            overrides["advice_application"] = "ignore"
        if "allowance_level" in c:
            overrides["consultation_allowance_gpu_seconds"] = f"PENDING(level {c['allowance_level']})"
        if c.get("allowance") == "unrestricted":
            overrides["consultation_allowance_gpu_seconds"] = None
            if job.condition == "inference_assistance":
                # Unrestricted B keeps the constrained regime's calibrated probability.
                overrides.update({"query_mode": "predefined", "query_strategy": _b_strategy_placeholder(job.difficulty),
                                  "gate_available": False, "fixed_trust": CONDITION_B_TRUST,
                                  "consultation_sampling_seed": job.seeds["sampling_seed"]})
    mode = job.mode
    return {
        "job_config_version": JOB_CONFIG_VERSION,
        "campaign": campaign,
        "job_id": job.job_id,
        "experiment": job.experiment,
        "condition": job.condition,
        "condition_label": condition.label,
        "research_questions": job.research_questions,
        "difficulty": job.difficulty,
        "replicate": job.replicate,
        "checkpoint_run_dir": run_directory(output_directory, campaign, source),
        "checkpoint_job": source.job_id,
        "advisor_config": advisor_config if (job.condition == "inference_assistance"
                                             or c.get("gate_available") is False) else None,
        "seed_collection": {"path": f"marla-benchmark://{job.difficulty}_{job.split}.csv",
                            "sha256": _seed_list_sha256(job.difficulty, job.split),
                            "split": job.split, "first_rows": job.episodes},
        "num_episodes": job.episodes,
        "episode_cap": True,
        "sampling_seed": job.seeds["sampling_seed"],
        "policy_mode": POLICY_MODES[mode],
        "mode": mode,
        "stop_threshold": 0.5 if mode == "greedy@0.5" else ("validation-calibrated" if mode == "greedy@calibrated"
                                                            else None),
        "overrides": overrides,
        "llm": job.llm,
        "pending_parameters": pending,
        "blockers": job.blockers,
        "status": "planned",
    }


def resolve_condition_b(spec: dict, records: dict) -> dict:
    """Fill a materialised evaluation spec's calibrated probability (and B's
    allowance) from validated :class:`marla.campaign.calibration.CalibrationRecord`
    objects keyed by difficulty. Raises
    :class:`marla.campaign.protocol.PendingDecisionError` when the record is
    missing or invalid -- a spec whose probability is still pending can never
    reach a launcher."""
    from marla.campaign.calibration import condition_b_strategy, require_calibration
    from marla.campaign.protocol import PLAN_MAKER_MODEL, PendingDecisionError

    out = copy.deepcopy(spec)
    strategy = out.get("overrides", {}).get("query_strategy") or {}
    if strategy.get("probability") != PENDING_B_PROBABILITY:
        return out
    record = require_calibration(records, out["difficulty"], plan_maker_model=PLAN_MAKER_MODEL)
    resolved = condition_b_strategy(record)
    out["overrides"]["query_strategy"] = {"kind": "random", "probability": resolved.probability,
                                          "probability_source": resolved.probability_source}
    allowance = out["overrides"].get("consultation_allowance_gpu_seconds")
    if allowance is not None and not math.isclose(float(allowance), record.allowance_gpu_seconds):
        raise PendingDecisionError(
            f"{out['job_id']}: allowance {allowance} differs from the {record.allowance_gpu_seconds} GPU-s the "
            f"condition B probability of {out['difficulty']!r} was calibrated for"
        )
    out["pending_parameters"] = [p for p in out.get("pending_parameters", []) if p != "condition_b_calibration_records"]
    return out


def spec_is_executable(spec: dict) -> bool:
    """False while any field of a materialised spec is still a pending placeholder."""
    import json as _json

    return "PENDING" not in _json.dumps(spec) and not spec.get("pending_parameters") and not spec.get("blockers")


_STRATEGY_FIELDS = ("kind", "probability", "probability_source", "first_decisions", "rule", "threshold",
                    "until_budget_exhausted")
_OVERRIDE_FIELDS = ("query_mode", "gate_available", "fixed_trust", "advice_application",
                    "consultation_allowance_gpu_seconds", "consultation_sampling_seed")


def overrides_from_spec(spec: dict):
    """The :class:`~marla.evaluation.overrides.EvaluationOverrides` of an
    executable evaluation spec (``None`` for the baseline). Refuses a spec with
    any pending field, and any field it does not know (so nothing in a spec is
    silently dropped)."""
    from marla.evaluation.consultation_strategy import StrategySpec
    from marla.evaluation.overrides import EvaluationOverrides

    if not spec_is_executable(spec):
        raise ValueError(f"{spec.get('job_id')}: evaluation spec still has pending parameters or blockers")
    raw = dict(spec.get("overrides") or {})
    if not raw:
        return None
    strategy = raw.pop("query_strategy", None)
    unknown = set(raw) - set(_OVERRIDE_FIELDS)
    if unknown:
        raise ValueError(f"{spec.get('job_id')}: unknown override fields {sorted(unknown)}")
    if strategy is not None:
        extra = set(strategy) - set(_STRATEGY_FIELDS)
        if extra:
            raise ValueError(f"{spec.get('job_id')}: unknown strategy fields {sorted(extra)}")
        strategy = StrategySpec(**strategy)
    return EvaluationOverrides(query_strategy=strategy, **raw)
