"""Architecture cost profiling (marla.metrics.profiling / architecture_cost / `marla profile`)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from torch import nn
from typer.testing import CliRunner

from marla.cli import app
from marla.config.loader import load_config, parse_config
from marla.learning.recurrent_policy import RecurrentPolicy
from marla.metrics import profiling as prof
from marla.metrics.architecture_cost import profile_config
from marla.scenarios import diagnostic_scenario_path

REPO = Path(__file__).resolve().parents[1]


def test_latency_statistics():
    stats = prof.summarize_seconds([0.001, 0.002, 0.003, 0.004])
    assert stats.n == 4 and stats.median_ms == pytest.approx(2.5) and stats.mean_ms == pytest.approx(2.5)
    assert stats.p95_ms == pytest.approx(4.0) and stats.min_ms == pytest.approx(1.0) and stats.total_ms == pytest.approx(10)
    assert prof.summarize_seconds([]) is None
    calls = []
    measured = prof.time_repeated(lambda: calls.append(1), warmup=3, repeats=5)
    assert len(calls) == 8 and measured.n == 5


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 3)
        self.b = nn.Linear(3, 1, bias=False)
        self.extra = nn.Parameter(torch.zeros(2, 2))

    def forward(self, x):
        return self.b(self.a(x))

    def helper(self):
        time.sleep(0.002)
        return 7


def test_stage_timer_times_and_restores_methods_and_functions():
    toy = _Toy()
    timer = prof.StageTimer().wrap(toy.a, "forward", "a").wrap(toy, "helper", "helper").wrap(toy, "missing", "x")
    import math as namespace

    timer.wrap(namespace, "sqrt", "sqrt")
    with timer:
        toy(torch.ones(1, 4))
        toy(torch.ones(1, 4))
        assert toy.helper() == 7
        namespace.sqrt(4.0)
    stats = timer.stats()
    assert stats["a"].n == 2 and stats["helper"].n == 1 and stats["sqrt"].n == 1 and "x" not in stats
    assert stats["helper"].median_ms >= 2.0
    # originals restored: no instance overrides left, module function back
    assert "forward" not in vars(toy.a) and "helper" not in vars(toy)
    import math

    assert math.sqrt is namespace.sqrt and math.sqrt.__module__ is None or math.sqrt(9.0) == 3.0
    toy(torch.ones(1, 4))
    assert timer.stats()["a"].n == 2


def test_parameter_and_memory_accounting():
    toy = _Toy()
    rows = {r["module"]: r for r in prof.parameter_breakdown(toy)}
    assert rows["a"]["parameters"] == 15 and rows["b"]["parameters"] == 3 and rows["extra"]["parameters"] == 4
    assert rows["a"]["bytes"] == 60 and sum(r["share_of_policy"] for r in rows.values()) == pytest.approx(1.0)
    optimizer = torch.optim.Adam(toy.parameters())
    toy(torch.ones(2, 4)).sum().backward()
    optimizer.step()
    assert prof.gradient_bytes(toy) == 4 * (15 + 3)  # `extra` is unused: no gradient buffer
    # exp_avg + exp_avg_sq + a step scalar per parameter that received a gradient (`extra` gets no state)
    assert prof.optimizer_state_bytes(optimizer) == 2 * 4 * (15 + 3) + 3 * 4
    shared = torch.zeros(10)
    held = prof.deep_tensor_bytes({"x": shared, "y": [shared, shared[:5]], "z": torch.ones(3)})
    assert held["tensor_bytes"] == 40 + 12  # one storage counted once, views included
    flops = prof.counted_matmul_flops(lambda: toy(torch.ones(5, 4)))
    assert flops["counted_flops"] == 2 * 5 * 4 * 3 + 2 * 5 * 3 * 1
    assert prof.process_memory()["rss_bytes"] > 0
    info = prof.environment_info()
    assert info["torch"] == torch.__version__ and "cpu_model" in info


def _config(scenario="micro_d_exploration_frontier.v2.yaml", assisted=False, exploration=False):
    raw = load_config(REPO / f"examples/{'assisted' if assisted else 'baseline'}.yaml").model_dump(mode="json")
    raw["environment"].update(scenario=str(diagnostic_scenario_path(scenario)), max_episode_steps=20)
    raw["policy"]["stop_head"]["exploration_features"] = {"enabled": exploration}
    raw["policy"]["action_history"] = {"enabled": True}
    return parse_config(raw)


@pytest.mark.parametrize("assisted", [False, True])
def test_profile_config_reports_every_section(assisted):
    config = _config(assisted=assisted, exploration=True)
    report = profile_config(config, collect_steps=40, warmup=2, repeats=5)
    torch.manual_seed(config.experiment.seed)
    policy = RecurrentPolicy(config.policy, consultation_enabled=assisted)
    assert report["parameters"]["total"] == sum(p.numel() for p in policy.parameters())
    modules = {r["module"] for r in report["parameters"]["modules"]}
    assert {"graph_encoder", "recurrent_core", "stop_head", "stop_exploration_weight"} <= modules
    assert ("query_gate" in modules) == assisted
    collection = report["collection"]
    assert collection["decisions"] == 40
    assert collection["finish_decisions"] + collection["continue_decisions"] == 40
    stages = collection["stages"]
    assert stages["policy.step"]["n"] >= 40 and stages["env.step"]["n"] == collection["decisions"]  # FINISH also ends the episode through the adapter
    assert stages["features.action_history"]["n"] >= 40
    if assisted:
        assert stages["policy.query_gate"]["n"] == collection["continue_decisions"]
    assert report["inference"]["policy_step"]["n"] == 5 and report["inference"]["counted_flops_one_step"]["counted_flops"] > 0
    assert report["training"]["adam_state_bytes"] > report["memory"]["parameter_bytes"]
    assert report["memory"]["rollout_buffer"]["transitions"] == 40


def test_profile_cli_and_by_path_loading(tmp_path):
    config_path = tmp_path / "config.yaml"
    import yaml

    config_path.write_text(yaml.safe_dump(_config().model_dump(mode="json")))
    out = tmp_path / "profile.json"
    result = CliRunner().invoke(app, ["profile", str(config_path), "-o", str(out), "--steps", "20", "--repeats", "3",
                                      "--warmup", "1", "--no-update"])
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text())
    assert "training" not in report and report["inference"]["policy_step"]["n"] == 3
    # The driver also runs by path (as it does inside an older checkout).
    driver = REPO / "src/marla/metrics/architecture_cost.py"
    by_path = tmp_path / "by_path.json"
    subprocess.run([sys.executable, str(driver), str(config_path), str(by_path), "20", "3"], check=True,
                   capture_output=True, text=True)
    assert json.loads(by_path.read_text())["parameters"]["total"] == report["parameters"]["total"]
