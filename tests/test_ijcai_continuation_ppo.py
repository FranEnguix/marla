"""Frozen matched continuation PPO schedule (B1/F1): 4,096 transitions -> 4 updates x
4 epochs x 4 minibatches = 64 optimizer steps at a constant learning rate, identical
for the independent and assisted continuations; pretraining keeps its own schedule."""

from __future__ import annotations

import pytest
import yaml

from marla.campaign.job_configs import (
    apply_continuation_ppo_schedule,
    load_registry,
    load_template,
    ppo_optimization_schedule,
    training_config,
)
from marla.campaign.planner import CampaignSpec, build_plan
from marla.campaign.protocol import CONTINUATION_PPO_SCHEDULE, DecisionRegistry
from marla.config.loader import load_config
from marla.learning.lr_scheduler import build_scheduler, compute_num_rollouts

TEMPLATES = {"pretrain": "examples/ijcai/independent.yaml", "independent": "examples/ijcai/independent.yaml",
             "assisted": "examples/ijcai/assisted.yaml"}


def _training_configs(tmp_path, continuation_steps=4096):
    spec = CampaignSpec("t", 1, 10, 5, 65536, continuation_steps, difficulties=("hard",))
    reg = load_registry()
    out = {}
    for job in build_plan(spec):
        if job.kind in TEMPLATES:
            cfg = training_config(job, load_template(TEMPLATES[job.kind]), reg, "t", config_dir="configs")
            path = tmp_path / f"{job.job_id}.yaml"
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            out[job.kind] = (cfg, load_config(path))
    return out


def test_frozen_schedule_arithmetic():
    s = CONTINUATION_PPO_SCHEDULE
    assert s["transitions_per_rollout"] == s["steps_per_env"] * s["num_envs"] == 1024
    assert s["updates"] == s["total_environment_steps"] // s["transitions_per_rollout"] == 4
    assert s["minibatches_per_epoch"] == 1024 // (s["minibatch_sequences"] * s["sequence_length"]) == 4
    assert s["optimizer_steps_per_update"] == 16 and s["optimizer_steps"] == 64
    assert s["scheduler"] == "constant" and s["learning_rate"] == 3e-4 and s["sample_reuse"] == 4
    assert DecisionRegistry().resolve("continuation_steps") == 4096


def test_both_continuations_get_the_identical_frozen_schedule_and_pretraining_is_unchanged(tmp_path):
    cfgs = _training_configs(tmp_path)
    ind, ass = ppo_optimization_schedule(cfgs["independent"][0]), ppo_optimization_schedule(cfgs["assisted"][0])
    assert ind == ass == CONTINUATION_PPO_SCHEDULE
    for kind in ("independent", "assisted"):
        loaded = cfgs[kind][1]
        assert loaded.policy.ppo.minibatch_sequences == 4
        assert loaded.policy.ppo.optimizer.scheduler.type == "constant"
        assert loaded.experiment.labels["ppo_schedule"] == "continuation_b1f1"
        assert loaded.experiment.labels["ppo_optimizer_steps"] == "64"
    # the PPO blocks of the two continuations differ in nothing
    assert cfgs["independent"][0]["policy"]["ppo"] == cfgs["assisted"][0]["policy"]["ppo"]
    # pretraining: the template's own schedule, untouched
    pre_cfg, pre = cfgs["pretrain"]
    template_ppo = load_template(TEMPLATES["pretrain"])["policy"]["ppo"]
    assert {k: v for k, v in pre_cfg["policy"]["ppo"].items() if k != "total_environment_steps"} == {
        k: v for k, v in template_ppo.items() if k != "total_environment_steps"}
    assert pre.policy.ppo.minibatch_sequences == 8 and pre.policy.ppo.optimizer.scheduler.type == "linear"
    assert pre.experiment.labels["ppo_schedule"] == "template"
    assert ppo_optimization_schedule(pre_cfg)["optimizer_steps"] == 64 * 2 * 4  # 64 updates x 8 steps


def test_constant_learning_rate_is_nonzero_on_the_last_continuation_update(tmp_path):
    import torch

    cfg = _training_configs(tmp_path)["assisted"][1]
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.policy.ppo.optimizer.learning_rate)
    scheduler = build_scheduler(optimizer, cfg.policy.ppo)
    assert compute_num_rollouts(cfg.policy.ppo) == 4
    rates = []
    for _ in range(4):
        rates.append(optimizer.param_groups[0]["lr"])
        scheduler.step()
    assert rates == [pytest.approx(3e-4)] * 4


def test_continuation_override_refuses_a_drifted_template():
    cfg = load_template(TEMPLATES["assisted"])
    cfg["policy"]["ppo"]["total_environment_steps"] = 4096
    cfg["policy"]["ppo"]["epochs"] = 8
    with pytest.raises(ValueError, match="B1/F1"):
        apply_continuation_ppo_schedule(cfg)
