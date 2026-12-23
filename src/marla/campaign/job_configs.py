"""Materialize planned IJCAI campaign jobs into concrete run inputs (no execution).

* Training jobs (``pretrain``, ``independent``, ``assisted``) become full MARLA
  configs derived from ``examples/ijcai/{independent,assisted}.yaml``: the
  benchmark family's scenario and horizon, the frozen training seed list
  (pinned by SHA-256, restricted to the replicate's stream), the step budget,
  the replicate's seed, and -- for continuations -- the parent checkpoint as
  ``warm_start`` with ``start_after_warm_start`` so both continuations start
  on the same unused seed region after their parent.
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
from pathlib import Path, PurePosixPath

import yaml

from marla.campaign.planner import Job
from marla.campaign.protocol import CONDITION_B_TRUST, CONDITIONS

JOB_CONFIG_VERSION = "ijcai-job-config-v2"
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
        "on_exhaustion": "error",
        "start_after_warm_start": job.kind != "pretrain",
    }
    cfg["policy"]["ppo"]["total_environment_steps"] = int(job.steps)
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
                         "consultation_allowance_gpu_seconds": "PENDING(B = calibration record allowance)",
                         "consultation_sampling_seed": job.seeds["sampling_seed"]}
    else:
        if c.get("query_mode") == "never":
            overrides = {"query_mode": "never"}
        elif c.get("query_mode") == "predefined":
            strategy = (_b_strategy_placeholder(job.difficulty) if c.get("probability") == "condition_b_calibration"
                        else {"kind": c["strategy"], "parameters": "PENDING"})
            overrides = {"query_mode": "predefined", "query_strategy": strategy,
                         "consultation_sampling_seed": job.seeds["sampling_seed"]}
            if c.get("gate_available") is False:
                overrides["gate_available"] = False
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
    from marla.campaign.protocol import PLAN_MAKER_MODEL

    out = copy.deepcopy(spec)
    strategy = out.get("overrides", {}).get("query_strategy") or {}
    if strategy.get("probability") != PENDING_B_PROBABILITY:
        return out
    record = require_calibration(records, out["difficulty"], plan_maker_model=PLAN_MAKER_MODEL)
    resolved = condition_b_strategy(record)
    out["overrides"]["query_strategy"] = {"kind": "random", "probability": resolved.probability,
                                          "probability_source": resolved.probability_source}
    allowance = out["overrides"].get("consultation_allowance_gpu_seconds")
    if isinstance(allowance, str) and allowance.startswith("PENDING(B"):
        out["overrides"]["consultation_allowance_gpu_seconds"] = record.allowance_gpu_seconds
    out["pending_parameters"] = [p for p in out.get("pending_parameters", []) if p != "condition_b_calibration_records"]
    return out


def spec_is_executable(spec: dict) -> bool:
    """False while any field of a materialised spec is still a pending placeholder."""
    import json as _json

    return "PENDING" not in _json.dumps(spec) and not spec.get("pending_parameters") and not spec.get("blockers")
