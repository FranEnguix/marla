"""``marla campaign``: execute single planned IJCAI campaign jobs (authorized campaigns only).

Training jobs run through ``marla run <materialised config>``. Two job kinds
have no config file and are executed here:

* ``marla campaign evaluate SPEC.json --launch-dir DIR`` -- one evaluation
  cell (:func:`marla.campaign.executor.run_evaluation_job`). Output goes to
  ``DIR/evaluations/<difficulty>/r<replicate>/<job_id>/`` (the planned job
  outputs) and is never overwritten. A spec whose consultation probability is
  still the condition B placeholder loads its difficulty's calibration record
  from ``DIR/calibration/<difficulty>/condition_b_calibration.json``; a missing
  or invalid record stops the job (no fallback probability).
* ``marla campaign calibrate CAMPAIGN DIFFICULTY --launch-dir DIR`` -- the
  condition B calibration of one difficulty (CPU, no LLM): ``C_hat_d`` from
  the baseline validation ``decisions.csv`` files the calibration job depends
  on and the frozen request-size latency model ``DIR/calibration/latency_model.json``.

Both commands refuse to run unless ``MARLA_CAMPAIGN_EXECUTION_AUTHORIZED``
names the campaign, and neither schedules anything else.
"""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path, PurePosixPath

import typer

campaign_app = typer.Typer(help="Execute single planned IJCAI campaign jobs (authorized campaigns only).",
                           no_args_is_help=True)


def evaluation_output_dir(spec: dict) -> str:
    """``evaluations/<difficulty>/r<replicate>/<job_id>`` -- the directory of the planned job outputs."""
    return str(PurePosixPath("evaluations") / spec["difficulty"] / f"r{int(spec['replicate'])}" / spec["job_id"])


def _calibration_records_for(spec: dict, launch_dir: Path) -> dict | None:
    from marla.campaign.calibration import load_calibration_record
    from marla.campaign.job_configs import PENDING_B_PROBABILITY

    strategy = (spec.get("overrides") or {}).get("query_strategy") or {}
    if strategy.get("probability") != PENDING_B_PROBABILITY:
        return None
    path = launch_dir / strategy["calibration_record"]
    if not path.is_file():
        raise typer.BadParameter(f"{spec['job_id']} needs the condition B calibration record {path} "
                                 f"(run `marla campaign calibrate {spec['campaign']} {spec['difficulty']}` first)")
    return {spec["difficulty"]: load_calibration_record(path)}


def _authorize(campaign: str) -> None:
    from marla.campaign.executor import assert_execution_authorized
    from marla.campaign.planner import ExecutionRefusedError

    try:
        assert_execution_authorized(campaign)
    except ExecutionRefusedError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=3) from exc


@campaign_app.command("evaluate")
def evaluate(
    spec_path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Materialised evaluation spec (JSON)."),
    launch_dir: Path = typer.Option(..., "--launch-dir", exists=True, file_okay=False,
                                    help="Directory the plan's relative paths resolve against."),
    device: str = typer.Option("auto", help="Policy device (auto|cpu|gpu)."),
    safety_ceiling_seconds: float = typer.Option(None, help="Optional wall-clock safety ceiling per job."),
) -> None:
    """Run one evaluation cell of an authorized campaign."""
    from marla.campaign.executor import run_evaluation_job

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    _authorize(spec["campaign"])
    out_dir = launch_dir / evaluation_output_dir(spec)
    if out_dir.exists() and any(out_dir.iterdir()):
        typer.secho(f"{out_dir} already holds results; refusing to overwrite", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    records = _calibration_records_for(spec, launch_dir)
    advisor = launch_dir / spec["advisor_config"] if spec.get("advisor_config") else None
    path = asyncio.run(run_evaluation_job(spec, launch_dir=launch_dir, out_dir=out_dir, calibration_records=records,
                                          advisor_config_path=advisor, device=device,
                                          safety_ceiling_seconds=safety_ceiling_seconds))
    typer.echo(f"{spec['job_id']}: wrote {path}")


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@campaign_app.command("calibrate")
def calibrate(
    campaign: str = typer.Argument(..., help="Frozen campaign name (Reduced-3, Reduced-4, Reduced-5; historical v3: P1+-03, P1+-02, P1+-01)."),
    difficulty: str = typer.Argument(...),
    launch_dir: Path = typer.Option(..., "--launch-dir", exists=True, file_okay=False),
) -> None:
    """Condition B calibration of one difficulty from the baseline validation runs (no LLM)."""
    from marla.campaign.calibration import LatencyModel, build_request_size_calibration, save_calibration_record
    from marla.campaign.job_configs import _seed_list_sha256, calibration_record_path, run_directory
    from marla.campaign.planner import build_plan, calibration_job_id, frozen_campaign_spec

    _authorize(campaign)
    jobs = build_plan(frozen_campaign_spec(campaign))
    by_id = {j.job_id: j for j in jobs}
    job = by_id.get(calibration_job_id(difficulty))
    if job is None:
        raise typer.BadParameter(f"{campaign} has no calibration job for {difficulty!r}")
    target = launch_dir / calibration_record_path(difficulty)
    if target.exists():
        typer.secho(f"{target} exists; calibration records are frozen once written", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    model = LatencyModel.from_dict(json.loads((launch_dir / job.inputs["latency_model"]).read_text(encoding="utf-8")))
    runs = []
    for source_id in job.depends_on:
        source = by_id[source_id]
        checkpoint_job = by_id[source.depends_on[0]]
        out = launch_dir / PurePosixPath(source.outputs[1]).parent
        missing = [n for n in ("decisions.csv", "episodes.csv") if not (out / n).is_file()]
        if missing:
            raise typer.BadParameter(f"{source_id} has not produced {missing} in {out}")
        runs.append({"job_id": checkpoint_job.job_id, "replicate": source.replicate,
                     "run_dir": run_directory("runs", campaign, checkpoint_job),
                     "decision_rows": _read_csv(out / "decisions.csv"), "episode_rows": _read_csv(out / "episodes.csv")})
    record = build_request_size_calibration(
        difficulty, float(job.inputs["allowance_gpu_seconds"]), runs, model,
        seed_collection=job.inputs["seed_collection"],
        seed_collection_sha256=_seed_list_sha256(difficulty, "validation"))
    target.parent.mkdir(parents=True, exist_ok=True)
    save_calibration_record(record, target)
    typer.echo(f"{difficulty}: C_hat = {record.c_hat_gpu_seconds:.2f} GPU-s/episode over {len(record.episodes)} "
               f"episodes, p_B = {record.probability:.4f} -> {target}")
