import copy
import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"

# ---------------------------------------------------------------------------
# Historical-artifact guard (2026-12-23 isolation defect: two preflight tests
# and one CLI test ran from the repository root and overwrote config.yaml and
# metadata.json of historical smoke runs under runs/). Every file under the
# repository's runs/ and research/ is fingerprinted (mtime_ns, size) when the
# session starts and checked when it ends; any created, modified or deleted
# file fails the session. Directories that a deliberately running background
# job writes to can be excluded with MARLA_TEST_ARTIFACT_GUARD_IGNORE
# (os.pathsep-separated, relative to the repository root).
# ---------------------------------------------------------------------------
GUARDED_ARTIFACT_DIRS = ("runs", "research")


def _artifact_snapshot(root: Path = REPO_ROOT) -> dict[str, tuple[int, int]]:
    ignore = [p.strip("/") for p in os.environ.get("MARLA_TEST_ARTIFACT_GUARD_IGNORE", "").split(os.pathsep) if p]
    out: dict[str, tuple[int, int]] = {}
    for top in GUARDED_ARTIFACT_DIRS:
        base = root / top
        if not base.is_dir():
            continue
        for dirpath, _dirnames, filenames in os.walk(base):
            for name in filenames:
                path = Path(dirpath) / name
                rel = path.relative_to(root).as_posix()
                if any(rel == p or rel.startswith(p + "/") for p in ignore):
                    continue
                try:
                    st = path.stat()
                except FileNotFoundError:
                    continue
                out[rel] = (st.st_mtime_ns, st.st_size)
    return out


def artifact_changes(before: dict, after: dict) -> list[str]:
    changes = [f"created {p}" for p in sorted(after.keys() - before.keys())]
    changes += [f"deleted {p}" for p in sorted(before.keys() - after.keys())]
    changes += [f"modified {p}" for p in sorted(before.keys() & after.keys()) if before[p] != after[p]]
    return changes


def pytest_sessionstart(session):
    session.config._marla_artifact_snapshot = _artifact_snapshot()


def pytest_sessionfinish(session, exitstatus):
    before = getattr(session.config, "_marla_artifact_snapshot", None)
    if before is None or hasattr(session.config, "workerinput"):
        return
    changes = artifact_changes(before, _artifact_snapshot())
    if changes:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        lines = ["", "HISTORICAL ARTIFACT GUARD: the test session changed files under runs/ or research/:",
                 *[f"  {c}" for c in changes[:50]]]
        if reporter is not None:
            reporter.write_line("\n".join(lines), red=True)
        else:  # pragma: no cover
            print("\n".join(lines))
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture
def baseline_config_path() -> Path:
    return EXAMPLES_DIR / "baseline.yaml"


@pytest.fixture
def assisted_config_path() -> Path:
    return EXAMPLES_DIR / "assisted.yaml"


def write_yaml(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def minimal_config_dict(scenario_path: str) -> dict:
    """A minimal, valid baseline config dict, deep-copyable for mutation in tests."""
    return copy.deepcopy(
        {
            "schema_version": "1.0",
            "experiment": {"name": "unit-test", "seed": 1},
            "execution": {"mode": "local"},
            "device": "cpu",
            "xmpp": {"server": "localhost"},
            "environment": {
                "mode": "simulation",
                "scenario": scenario_path,
                "max_episode_steps": 50,
            },
            "objective": {"type": "capture_target", "description": "test objective"},
            "policy": {
                "algorithm": "recurrent_ppo",
                "graph_encoder": {"type": "graphsage", "hidden_size": 32, "layers": 2},
                "action_encoder": {"hidden_size": 32, "action_type_embedding_size": 8},
                "recurrent": {"hidden_size": 32, "sequence_length": 8},
                "ppo": {
                    "total_environment_steps": 1000,
                    "steps_per_env": 64,
                    "epochs": 2,
                    "minibatch_sequences": 2,
                    "gamma": 0.99,
                    "gae_lambda": 0.95,
                    "clip_epsilon": 0.2,
                    "value_coefficient": 0.5,
                    "query_entropy_coefficient": 0.01,
                    "action_entropy_coefficient": 0.01,
                    "max_grad_norm": 0.5,
                    "optimizer": {
                        "type": "adam",
                        "learning_rate": 0.0003,
                        "scheduler": {"type": "constant"},
                    },
                },
            },
            "consultation": {"mode": "disabled"},
            "rl_orchestrator": {"alias": "rl_orchestrator", "jid": "rl-orchestrator@localhost"},
        }
    )
