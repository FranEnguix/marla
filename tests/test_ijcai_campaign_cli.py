"""``marla campaign evaluate|calibrate``: authorization gate, planned output paths, condition B
calibration from (synthetic) baseline validation records, no overwrite. No simulator, no LLM."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from marla.campaign.cli import evaluation_output_dir
from marla.campaign.executor import AUTHORIZATION_ENV_VAR
from marla.campaign.job_configs import calibration_record_path, evaluation_spec
from marla.campaign.planner import build_plan, calibration_job_id, frozen_campaign_spec
from marla.cli import app

CAMPAIGN = "P1+-01"
JOBS = build_plan(frozen_campaign_spec(CAMPAIGN))
BY_ID = {j.job_id: j for j in JOBS}
runner = CliRunner()


def _spec(tmp_path: Path, condition: str, split: str = "test") -> Path:
    job = next(j for j in JOBS if j.kind == "evaluation" and j.condition == condition and j.split == split
               and j.difficulty == "easy" and j.replicate == 0 and j.experiment in ("principal", "validation"))
    spec = evaluation_spec(job, CAMPAIGN, BY_ID, advisor_config="configs/assisted/advisor.yaml")
    path = tmp_path / f"{job.job_id}.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def test_evaluation_output_dir_is_the_planned_output_directory():
    for j in JOBS:
        if j.kind == "evaluation":
            spec = {"difficulty": j.difficulty, "replicate": j.replicate, "job_id": j.job_id}
            assert all(o.startswith(evaluation_output_dir(spec) + "/") for o in j.outputs)


@pytest.mark.parametrize("command", ["evaluate", "calibrate"])
def test_commands_refuse_without_authorization(tmp_path, monkeypatch, command):
    monkeypatch.delenv(AUTHORIZATION_ENV_VAR, raising=False)
    if command == "evaluate":
        args = ["campaign", "evaluate", str(_spec(tmp_path, "baseline")), "--launch-dir", str(tmp_path)]
    else:
        args = ["campaign", "calibrate", CAMPAIGN, "easy", "--launch-dir", str(tmp_path)]
    result = runner.invoke(app, args)
    assert result.exit_code == 3
    assert not (tmp_path / "evaluations").exists() and not (tmp_path / "calibration").exists()


def test_authorization_must_name_the_campaign(tmp_path, monkeypatch):
    monkeypatch.setenv(AUTHORIZATION_ENV_VAR, "P1+-03")
    result = runner.invoke(app, ["campaign", "evaluate", str(_spec(tmp_path, "baseline")), "--launch-dir", str(tmp_path)])
    assert result.exit_code == 3


def test_condition_b_without_a_calibration_record_never_reaches_the_executor(tmp_path, monkeypatch):
    import marla.campaign.executor as executor

    monkeypatch.setenv(AUTHORIZATION_ENV_VAR, CAMPAIGN)
    called = []

    async def fake(*a, **k):
        called.append(1)

    monkeypatch.setattr(executor, "run_evaluation_job", fake)
    result = runner.invoke(app, ["campaign", "evaluate", str(_spec(tmp_path, "inference_assistance")),
                                 "--launch-dir", str(tmp_path)])
    assert result.exit_code != 0 and not called
    assert "calibration record" in result.output


def test_evaluate_writes_to_the_planned_directory_and_refuses_to_overwrite(tmp_path, monkeypatch):
    import marla.campaign.executor as executor

    monkeypatch.setenv(AUTHORIZATION_ENV_VAR, CAMPAIGN)
    seen = {}

    async def fake(spec, *, launch_dir, out_dir, calibration_records, advisor_config_path, device,
                   safety_ceiling_seconds):
        seen.update(out_dir=Path(out_dir), records=calibration_records, advisor=advisor_config_path)
        Path(out_dir).mkdir(parents=True)
        (Path(out_dir) / "episodes.csv").write_text("x\n", encoding="utf-8")
        return Path(out_dir)

    monkeypatch.setattr(executor, "run_evaluation_job", fake)
    spec_path = _spec(tmp_path, "assisted_full")
    args = ["campaign", "evaluate", str(spec_path), "--launch-dir", str(tmp_path)]
    assert runner.invoke(app, args).exit_code == 0
    spec = json.loads(spec_path.read_text())
    assert seen["out_dir"] == tmp_path / evaluation_output_dir(spec) and seen["records"] is None
    # D's advisor comes from its assisted checkpoint's own config; only B names a separate one
    assert seen["advisor"] == (tmp_path / spec["advisor_config"] if spec.get("advisor_config") else None)
    assert runner.invoke(app, args).exit_code == 1  # results exist: never overwritten


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _latency_model(path: Path) -> None:
    from marla.campaign.calibration import fit_latency_model
    from marla.campaign.protocol import PLAN_MAKER_MODEL

    model = fit_latency_model(
        [(22, 5.4), (60, 14.8), (120, 29.5)], end_to_end_multiplier=1.0, extrapolation="error",
        plan_maker_model={"name": PLAN_MAKER_MODEL, "revision": "c202236"}, kv_cache_capacity_tokens=12288,
        provenance={"source": "synthetic", "sha256": "0" * 64, "measured_utc": "synthetic", "fit": "ols",
                    "requests": 3},
        multiplier_provenance={"source": "synthetic", "sha256": "0" * 64})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.as_dict()), encoding="utf-8")


def test_calibrate_builds_the_record_from_baseline_validation_runs_only(tmp_path, monkeypatch):
    from marla.campaign.calibration import load_calibration_record

    monkeypatch.setenv(AUTHORIZATION_ENV_VAR, CAMPAIGN)
    job = BY_ID[calibration_job_id("easy")]
    _latency_model(tmp_path / job.inputs["latency_model"])
    args = ["campaign", "calibrate", CAMPAIGN, "easy", "--launch-dir", str(tmp_path)]
    assert runner.invoke(app, args).exit_code != 0  # validation runs missing
    for source_id in job.depends_on:
        out = tmp_path / Path(BY_ID[source_id].outputs[1]).parent
        _write_rows(out / "episodes.csv", [{"episode_id": e, "seed_collection_split": "validation", "is_eval": "True",
                                            "realization_seed": 2_000_000_000 + e} for e in (1, 2)])
        _write_rows(out / "decisions.csv", [
            {"episode_id": e, "environment_step": t, "queried": "False", "stop_selected": str(t == 3),
             "routing_candidate_action_count": 60} for e in (1, 2) for t in (1, 2, 3)])
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    record = load_calibration_record(tmp_path / calibration_record_path("easy"))
    assert record.source["condition"] == "baseline" and record.source["split"] == "validation"
    assert all(j.startswith("independent_easy_r") for j in record.source["checkpoint_jobs"])
    assert len(record.episodes) == 2 * len(job.depends_on)
    assert all(e.eligible_decisions == 2 for e in record.episodes)
    from marla.campaign.calibration import LatencyModel

    per_decision = LatencyModel.from_dict(record.latency_sample).predict(60)[0]
    assert record.c_hat_gpu_seconds == pytest.approx(2 * per_decision)
    assert runner.invoke(app, args).exit_code == 1  # frozen once written


def test_calibrate_refuses_consulted_trajectories(tmp_path, monkeypatch):
    monkeypatch.setenv(AUTHORIZATION_ENV_VAR, CAMPAIGN)
    job = BY_ID[calibration_job_id("easy")]
    _latency_model(tmp_path / job.inputs["latency_model"])
    for source_id in job.depends_on:
        out = tmp_path / Path(BY_ID[source_id].outputs[1]).parent
        _write_rows(out / "episodes.csv", [{"episode_id": 1, "seed_collection_split": "validation", "is_eval": "True",
                                            "realization_seed": 2_000_000_000}])
        _write_rows(out / "decisions.csv", [{"episode_id": 1, "environment_step": 1, "queried": "True",
                                             "stop_selected": "False", "routing_candidate_action_count": 60}])
    result = runner.invoke(app, ["campaign", "calibrate", CAMPAIGN, "easy", "--launch-dir", str(tmp_path)])
    assert result.exit_code != 0 and not (tmp_path / calibration_record_path("easy")).exists()
