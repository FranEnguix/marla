"""Evaluation-spec executor of the IJCAI campaign (disabled unless authorized).

Turns one materialised, executable evaluation spec
(:func:`marla.campaign.job_configs.evaluation_spec`, condition B resolved by
:func:`~marla.campaign.job_configs.resolve_condition_b`) into a call of
:func:`marla.evaluation.checkpoint_eval.evaluate_checkpoint` and writes the
run's ``episodes.csv``, ``decisions.csv`` and ``eval_meta.json`` (evaluation
metadata, :mod:`marla.campaign.provenance` record and the
:class:`~marla.metrics.resource_accounting.ResourceLedger` summary of the
consultations: physical vs logical cost, cache path, fallback rate).

Nothing in MARLA calls :func:`run_evaluation_job`. It refuses to run unless
the environment variable ``MARLA_CAMPAIGN_EXECUTION_AUTHORIZED`` holds the
campaign name of the spec (an explicit, per-campaign authorization), and the
planning tools' own guard (:func:`marla.campaign.planner.assert_planning_only`)
is unaffected. :func:`write_evaluation_run` (pure file writing) is usable and
tested without any execution.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from marla.campaign.planner import ExecutionRefusedError

AUTHORIZATION_ENV_VAR = "MARLA_CAMPAIGN_EXECUTION_AUTHORIZED"


def assert_execution_authorized(campaign: str) -> None:
    if os.environ.get(AUTHORIZATION_ENV_VAR) != campaign:
        raise ExecutionRefusedError(
            f"executing campaign {campaign!r} needs explicit authorization ({AUTHORIZATION_ENV_VAR}={campaign})"
        )


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_evaluation_run(out_dir: str | Path, spec: dict, *, episode_rows: list[dict], decision_rows: list[dict],
                         evaluation_metadata: dict, provenance: dict) -> Path:
    """Write one evaluation run directory (refuses to overwrite an existing one)."""
    from marla.metrics.resource_accounting import ledger_from_decision_rows

    out = Path(out_dir)
    if (out / "eval_meta.json").exists():
        raise FileExistsError(f"{out} already holds an evaluation run; evaluation outputs are never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    labels = {"job_id": spec["job_id"], "condition": spec["condition"], "difficulty": spec["difficulty"],
              "replicate": spec["replicate"], "mode": spec["mode"]}
    _write_csv(out / "episodes.csv", [row | labels for row in episode_rows])
    _write_csv(out / "decisions.csv", [row | labels for row in decision_rows])
    meta = {"spec": spec, "evaluation": evaluation_metadata, "provenance": provenance,
            "consultation_resources": ledger_from_decision_rows(decision_rows).summary()}
    (out / "eval_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return out


def verify_checkpoint_unchanged(before: str | None, after: str | None, job_id: str) -> None:
    """Evaluation never updates parameters: the source checkpoint file must hash identically before and
    after the run (a missing file or any difference stops the job before its results are written)."""
    if before is None or after is None or before != after:
        raise RuntimeError(f"{job_id}: source checkpoint changed or missing during evaluation "
                           f"(sha256 before {before}, after {after}); results not written")


async def run_evaluation_job(spec: dict, *, launch_dir: str | Path, out_dir: str | Path,
                             calibration_records: dict | None = None, advisor_config_path: str | Path | None = None,
                             device: str = "auto", safety_ceiling_seconds: float | None = None) -> Path:
    """Execute one evaluation spec (authorized campaigns only) and write its outputs."""
    from marla.campaign.calibration import require_calibration
    from marla.campaign.job_configs import calibration_record_path, overrides_from_spec, resolve_condition_b
    from marla.campaign.protocol import PLAN_MAKER_MODEL
    from marla.campaign.provenance import evaluation_provenance, file_sha256
    from marla.config.loader import load_config
    from marla.evaluation.checkpoint_eval import evaluate_checkpoint, load_run_config
    from marla.metrics.writer import build_decision_rows, build_episode_rows
    from marla.scenarios import benchmark_resource_path
    from marla.scenarios.seed_collection import load_seed_collection

    assert_execution_authorized(spec["campaign"])
    launch_dir = Path(launch_dir)
    calibration = None
    if calibration_records is not None and spec["difficulty"] in calibration_records:
        spec = resolve_condition_b(spec, calibration_records)
        if spec["overrides"].get("query_strategy", {}).get("kind") == "random":
            calibration = require_calibration(calibration_records, spec["difficulty"], PLAN_MAKER_MODEL)
    overrides = overrides_from_spec(spec)
    sc = spec["seed_collection"]
    name = sc["path"].removeprefix("marla-benchmark://")
    collection = load_seed_collection(benchmark_resource_path(name), expected_split=sc["split"],
                                      expected_sha256=sc["sha256"], family=spec["difficulty"])
    run_dir = launch_dir / spec["checkpoint_run_dir"]
    checkpoint_sha256_before = file_sha256(run_dir / "checkpoint.pt")
    advisor = load_config(Path(advisor_config_path)) if spec.get("advisor_config") else None
    result = await evaluate_checkpoint(
        run_dir, seed_start=collection.entries[0].requested_seed, num_episodes=int(spec["num_episodes"]),
        overrides=overrides, device=device, run_id=spec["job_id"], policy_mode=spec["policy_mode"],
        stop_threshold=spec["stop_threshold"] if isinstance(spec["stop_threshold"], float) else None,
        seed_collection=collection, episode_cap=bool(spec["episode_cap"]), sampling_seed=spec["sampling_seed"],
        advisor_config=advisor, safety_ceiling_seconds=safety_ceiling_seconds, condition=spec["condition"],
    )
    config = load_run_config(run_dir)
    zeros = [0.0] * len(result.records)
    provenance = evaluation_provenance(
        spec, checkpoint_path=run_dir / "checkpoint.pt", source_config=config, advisor_config=advisor,
        calibration_path=(launch_dir / calibration_record_path(spec["difficulty"])) if calibration else None,
        calibration_record=calibration,
    )
    verify_checkpoint_unchanged(checkpoint_sha256_before, provenance["source_checkpoint"]["sha256"], spec["job_id"])
    provenance["source_checkpoint"]["sha256_before_evaluation"] = checkpoint_sha256_before
    return write_evaluation_run(out_dir, spec, episode_rows=build_episode_rows(config, result.summaries),
                                decision_rows=build_decision_rows(result.records, zeros, zeros),
                                evaluation_metadata=result.evaluation_metadata(), provenance=provenance)
