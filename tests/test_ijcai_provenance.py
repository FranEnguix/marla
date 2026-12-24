"""IJCAI execution provenance and the (authorization-gated) evaluation executor -- no execution."""

from __future__ import annotations

import asyncio
import json

import pytest
import yaml

from marla.campaign.executor import AUTHORIZATION_ENV_VAR, run_evaluation_job, write_evaluation_run
from marla.campaign.job_configs import evaluation_spec, load_registry, load_template, training_config
from marla.campaign.planner import ExecutionRefusedError, build_plan, package_spec
from marla.campaign.provenance import benchmark_identity, evaluation_provenance, training_provenance
from marla.config.loader import load_config
from marla.utils.versions import code_provenance


def _plan():
    spec = package_spec("P1+", name="t", replicates=1, test_episodes=50, validation_episodes=20,
                        pretraining_steps=65536, continuation_steps=4096)
    jobs = build_plan(spec)
    return jobs, {j.job_id: j for j in jobs}


def test_code_provenance_names_the_executing_checkout_branch_and_worktree(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # launched from elsewhere: the commit is still the imported package's
    code = code_provenance()
    assert code["git_commit"] and len(code["git_commit"]) == 40
    assert code["git_branch"] and code["git_linked_worktree"] in (True, False)
    assert code["launch_directory_git_commit"] is None  # tmp_path is no checkout


def test_training_provenance_of_a_continuation(tmp_path):
    jobs, by_id = _plan()
    job = by_id["assisted_hard_r0"]
    cfg = training_config(job, load_template("examples/ijcai/assisted.yaml"), load_registry(), "t",
                          config_dir="configs")
    path = tmp_path / "configs" / "assisted_hard_r0.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(cfg))
    prov = training_provenance(load_config(path), config_dir=path.parent)
    assert prov["job"]["job_id"] == "assisted_hard_r0" and prov["job"]["difficulty"] == "hard"
    assert prov["job"]["replicate"] == "0" and prov["job"]["job_kind"] == "assisted"
    assert prov["plan_maker"]["revision"] == prov["plan_maker"]["tokenizer_revision"]
    assert prov["plan_maker"]["static_kv_cache_capacity_tokens"] == 12288
    assert prov["ppo_schedule"]["optimizer_steps"] == 64 and prov["ppo_schedule"]["scheduler"] == "constant"
    assert prov["parent_checkpoint"]["checkpoint"].endswith("pretrain_hard_r0/checkpoint.pt")
    assert prov["parent_checkpoint"]["sha256"] is None  # not trained (nothing was launched)
    assert prov["seed_collection"]["split"] == "train" and prov["seed_collection"]["streams"] == [0]
    assert prov["benchmark"]["family_files"] and prov["benchmark"]["combined_sha256"]
    assert prov["consultation_allowance_gpu_seconds"] is None


def test_benchmark_identity_covers_registry_scenarios_and_seed_lists():
    ident = benchmark_identity("medium")
    assert "benchmark.yaml" in ident["files"] and "medium.v2.yaml" in ident["files"]
    assert "seeds/medium_test.csv" in ident["files"] and all(ident["files"].values())


def test_evaluation_run_writer_records_provenance_and_costs(tmp_path):
    jobs, by_id = _plan()
    spec = evaluation_spec(by_id["eval_assisted_full_stochastic_test_hard_r0"], "t", by_id)
    ckpt = tmp_path / "checkpoint.pt"
    ckpt.write_bytes(b"synthetic")
    prov = evaluation_provenance(spec, checkpoint_path=ckpt)
    assert prov["source_checkpoint"]["sha256"] and prov["consultation_allowance_gpu_seconds"] == 90.0
    decisions = [{"episode_id": 1, "queried": "True", "response_latency_ms": 20000, "response_status": "accepted",
                  "plan_maker_cache_hit": "False", "plan_maker_kv_cache_path": "static",
                  "plan_maker_kv_cache_capacity_tokens": 12288, "plan_maker_context_required_tokens": 9000},
                 {"episode_id": 1, "queried": "True", "response_latency_ms": 20000, "response_status": "accepted",
                  "plan_maker_cache_hit": "True"}]
    out = write_evaluation_run(tmp_path / "eval", spec, episode_rows=[{"episode_id": 1}], decision_rows=decisions,
                               evaluation_metadata={"condition": "assisted_full"}, provenance=prov)
    meta = json.loads((out / "eval_meta.json").read_text())
    res = meta["consultation_resources"]
    assert res["actual_inference_seconds"] == 20.0 and res["equivalent_inference_seconds"] == 40.0
    assert res["kv_cache"]["static_path_requests"] == 1 and res["kv_cache"]["min_headroom_tokens"] == 3288
    with pytest.raises(FileExistsError):
        write_evaluation_run(out, spec, episode_rows=[], decision_rows=[], evaluation_metadata={}, provenance=prov)


def test_executor_refuses_without_campaign_specific_authorization(monkeypatch, tmp_path):
    jobs, by_id = _plan()
    spec = evaluation_spec(by_id["eval_baseline_stochastic_test_hard_r0"], "t", by_id)
    monkeypatch.delenv(AUTHORIZATION_ENV_VAR, raising=False)
    with pytest.raises(ExecutionRefusedError):
        asyncio.run(run_evaluation_job(spec, launch_dir=tmp_path, out_dir=tmp_path / "o"))
    monkeypatch.setenv(AUTHORIZATION_ENV_VAR, "another-campaign")
    with pytest.raises(ExecutionRefusedError):
        asyncio.run(run_evaluation_job(spec, launch_dir=tmp_path, out_dir=tmp_path / "o"))
    assert not (tmp_path / "o").exists()


def test_evaluation_refuses_a_checkpoint_that_changed_or_vanished():
    from marla.campaign.executor import verify_checkpoint_unchanged

    verify_checkpoint_unchanged("a" * 64, "a" * 64, "job")
    for before, after in (("a" * 64, "b" * 64), (None, "a" * 64), ("a" * 64, None)):
        with pytest.raises(RuntimeError, match="results not written"):
            verify_checkpoint_unchanged(before, after, "job")
