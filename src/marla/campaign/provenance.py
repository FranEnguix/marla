"""Execution provenance of IJCAI campaign runs (training and evaluation).

:func:`training_provenance` is written into every training run's
``metadata.json`` (``ijcai_provenance``) when the config carries IJCAI job
labels; :func:`evaluation_provenance` is written by the evaluation-spec
executor (:mod:`marla.campaign.executor`). Both record:

* the executing code (commit of the checkout the imported ``marla`` comes
  from -- not the launch directory's --, branch, worktree, dirty flag);
* the research protocol version, campaign, job, kind, difficulty, replicate;
* the config hash, the benchmark identity (SHA-256 of ``benchmark.yaml``,
  the family's scenario file and every seed list, plus one digest over all),
  and the seed collection actually configured;
* the Plan Maker model and tokenizer revision and the static KV-cache
  capacity (configured; the effective per-request path is in decisions.csv);
* training: the effective PPO optimization schedule and the parent
  checkpoint (path and SHA-256);
* evaluation: the source checkpoint (SHA-256), the overrides, the allowance,
  the condition B calibration artifact (path, SHA-256, C_hat, probability).

Physical and logical inference costs and CPU/GPU resources are recorded by
:mod:`marla.metrics.resource_accounting` (episodes.csv budget columns,
``ResourceLedger.summary``) and the resource monitor.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from marla.utils.versions import code_provenance

PROVENANCE_VERSION = "ijcai-provenance-v1"
JOB_LABELS = ("campaign", "job_id", "job_kind", "difficulty", "replicate", "job_config_version")


def research_config_version(campaign: str | None) -> str:
    """The protocol version of the campaign a job belongs to (``ijcai-v3`` for P1+-0X,
    ``ijcai-v4`` for Reduced-X, the current version otherwise)."""
    from marla.campaign.planner import campaign_protocol_version

    return campaign_protocol_version(campaign)


def file_sha256(path: str | Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def benchmark_identity(difficulty: str | None = None) -> dict:
    """SHA-256 of the frozen benchmark registry, scenario files and seed lists."""
    from marla.scenarios import benchmark_dir

    root = benchmark_dir()
    files = sorted([root / "benchmark.yaml", *root.glob("*.v2.yaml"), *(root / "seeds").glob("*.csv")])
    hashes = {str(f.relative_to(root)): file_sha256(f) for f in files}
    combined = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(hashes.items())).encode()).hexdigest()
    out = {"benchmark_yaml_sha256": hashes.get("benchmark.yaml"), "combined_sha256": combined, "files": hashes}
    if difficulty is not None:
        out["family"] = difficulty
        out["family_files"] = {k: v for k, v in hashes.items() if Path(k).name.startswith(f"{difficulty}")}
    return out


def plan_maker_identity(config) -> dict | None:
    models = [a.model for a in config.agents if a.role == "plan_maker"]
    if not models:
        return None
    m = models[0]
    return {
        "name": m.name, "revision": m.revision,
        # The tokenizer is loaded from the same repository and revision as the weights.
        "tokenizer_revision": m.revision,
        "dtype": m.dtype, "quantization": m.quantization, "mode": m.mode,
        "static_kv_cache_enabled": m.static_kv_cache.enabled,
        "static_kv_cache_capacity_tokens": m.static_kv_cache.max_cache_len if m.static_kv_cache.enabled else None,
        "inference_identity": m.inference_identity(),
    }


def ppo_schedule_of(config) -> dict:
    ppo = config.policy.ppo
    sequence_length = config.policy.recurrent.sequence_length
    rollout = ppo.steps_per_env * ppo.num_envs
    minibatch = ppo.minibatch_sequences * sequence_length
    updates = ppo.total_environment_steps // rollout
    per_epoch = rollout // minibatch if minibatch else None
    return {
        "total_environment_steps": ppo.total_environment_steps, "transitions_per_rollout": rollout,
        "updates": updates, "epochs": ppo.epochs, "sequence_length": sequence_length,
        "minibatch_sequences": ppo.minibatch_sequences, "minibatches_per_epoch": per_epoch,
        "optimizer_steps": updates * ppo.epochs * per_epoch if per_epoch is not None else None,
        "learning_rate": ppo.optimizer.learning_rate, "scheduler": ppo.optimizer.scheduler.type,
        "max_grad_norm": ppo.max_grad_norm,
    }


def _job(config) -> dict:
    labels = dict(config.experiment.labels or {})
    return {k: labels.get(k) for k in JOB_LABELS}


def is_campaign_config(config) -> bool:
    labels = config.experiment.labels or {}
    return bool(labels.get("campaign")) and bool(labels.get("job_id"))


def training_provenance(config, config_dir: str | Path | None = None) -> dict:
    from marla.config.loader import config_hash

    job = _job(config)
    warm = config.warm_start.checkpoint
    parent = None
    if warm is not None:
        path = Path(warm)
        if not path.is_absolute() and config_dir is not None:
            path = Path(config_dir) / path
        parent = {"checkpoint": warm, "resolved_path": str(path), "sha256": file_sha256(path)}
    sc = config.environment.seed_collection
    return {
        "version": PROVENANCE_VERSION,
        "research_config_version": research_config_version(job.get("campaign")),
        "job": job,
        "code": code_provenance(),
        "config_hash": config_hash(config),
        "benchmark": benchmark_identity(job.get("difficulty")),
        "seed_collection": sc.model_dump(mode="json") if sc is not None else None,
        "plan_maker": plan_maker_identity(config),
        "ppo_schedule": ppo_schedule_of(config),
        "ppo_schedule_label": (config.experiment.labels or {}).get("ppo_schedule"),
        "parent_checkpoint": parent,
        "consultation_allowance_gpu_seconds": None,  # never applied to training
    }


def evaluation_provenance(spec: dict, *, checkpoint_path: str | Path, source_config=None,
                          advisor_config=None, calibration_path: str | Path | None = None,
                          calibration_record=None) -> dict:
    from marla.config.loader import config_hash

    overrides = spec.get("overrides") or {}
    calibration = None
    if calibration_path is not None or calibration_record is not None:
        calibration = {
            "path": str(calibration_path) if calibration_path is not None else None,
            "sha256": file_sha256(calibration_path) if calibration_path is not None else None,
            "method": getattr(calibration_record, "method", None),
            "c_hat_gpu_seconds": getattr(calibration_record, "c_hat_gpu_seconds", None),
            "consultation_probability": getattr(calibration_record, "probability", None),
            "allowance_gpu_seconds": getattr(calibration_record, "allowance_gpu_seconds", None),
        }
    pm_source = advisor_config if advisor_config is not None else source_config
    return {
        "version": PROVENANCE_VERSION,
        "research_config_version": research_config_version(spec.get("campaign")),
        "job": {"campaign": spec.get("campaign"), "job_id": spec.get("job_id"), "job_kind": "evaluation",
                "experiment": spec.get("experiment"), "condition": spec.get("condition"),
                "difficulty": spec.get("difficulty"), "replicate": spec.get("replicate"),
                "mode": spec.get("mode"), "job_config_version": spec.get("job_config_version")},
        "code": code_provenance(),
        "spec_sha256": hashlib.sha256(repr(sorted(spec.items())).encode()).hexdigest(),
        "source_checkpoint": {"job": spec.get("checkpoint_job"), "path": str(checkpoint_path),
                              "sha256": file_sha256(checkpoint_path)},
        "source_config_hash": config_hash(source_config) if source_config is not None else None,
        "advisor_config_hash": config_hash(advisor_config) if advisor_config is not None else None,
        "benchmark": benchmark_identity(spec.get("difficulty")),
        "seed_collection": spec.get("seed_collection"),
        "sampling_seed": spec.get("sampling_seed"),
        "plan_maker": plan_maker_identity(pm_source) if pm_source is not None else None,
        "overrides": overrides,
        "consultation_allowance_gpu_seconds": overrides.get("consultation_allowance_gpu_seconds"),
        "condition_b_calibration": calibration,
    }
