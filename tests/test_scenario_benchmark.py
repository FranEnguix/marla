"""IJCAI scenario benchmark: the four randomized families, per-realization
certification and the frozen seed lists (marla.scenario.benchmark)."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest
import yaml

from marla.environment.scenario_realization import ScenarioRealizer
from marla.scenario.benchmark import (
    FINGERPRINT_PREFIX, Certifier, FamilyRules, canonical_fingerprint, load_benchmark_registry, plan_witness,
    read_seed_list, replay_witness, verify_seed_list,
)
from marla.scenario.models import SolvabilityStatus
from marla.scenario.solvability import check_solvability
from marla.scenario.spec import load_scenario_spec

BENCH = Path(__file__).resolve().parents[1] / "src/marla/scenarios/benchmark"
REGISTRY = BENCH / "benchmark.yaml"
FAMILIES = ("easy", "medium", "hard", "very_hard")
# (subnets excl. internet, target-bearing subnets, host range per subnet envelope, total-host envelope, targets)
EXPECTED = {
    "easy": (2, 1, (2, 4), (4, 8), (1, 2)),
    "medium": (4, 2, (2, 5), (8, 20), (2, 4)),
    "hard": (6, 2, (3, 6), (18, 36), (2, 4)),
    "very_hard": (12, 2, (3, 8), (36, 96), (2, 4)),
}


@pytest.fixture(scope="module")
def registry():
    return load_benchmark_registry(REGISTRY)


def _raw(name: str) -> dict:
    return yaml.safe_load((BENCH / f"{name}.v2.yaml").read_text())


def _sizes(raw: dict) -> list[tuple[int, int]]:
    return [tuple(int(x) for x in str(s).split("-")) if "-" in str(s) else (int(s), int(s)) for s in raw["subnets"]]


@pytest.mark.parametrize("name", FAMILIES)
def test_definition_shape_matches_the_design(name, registry):
    raw = _raw(name)
    n_subnets, n_target_bearing, (lo, hi), (tot_lo, tot_hi), targets = EXPECTED[name]
    sizes = _sizes(raw)
    assert len(sizes) == n_subnets
    assert len(raw["topology"]) == n_subnets + 1  # NASimEmu inserts the internet as subnet 0
    assert all(lo <= a <= b <= hi for a, b in sizes)
    assert tot_lo <= sum(a for a, _ in sizes) and sum(b for _, b in sizes) <= tot_hi
    sensitive = {int(k): float(v) for k, v in raw["sensitive_hosts"].items()}
    bearing = [s for s, p in sensitive.items() if p > 0]
    assert len(bearing) == n_target_bearing
    labels = {raw["subnet_labels"][s] for s in bearing}
    assert labels == set(registry[name].rules.target_bearing_labels)
    assert registry[name].rules.target_count == targets
    assert registry[name].rules.scenario == (BENCH / f"{name}.v2.yaml").resolve()


@pytest.mark.parametrize("name", FAMILIES)
def test_every_family_is_universally_solvable(name):
    result = check_solvability(load_scenario_spec(BENCH / f"{name}.v2.yaml"))
    assert result.status == SolvabilityStatus.PROVEN_SOLVABLE


@pytest.mark.parametrize("name", FAMILIES)
def test_firewall_is_explicit_directional_and_complete(name):
    raw = _raw(name)
    topo = raw["topology"]
    rules = {tuple(int(x) for x in re.findall(r"\d+", k)): v for k, v in raw["firewall"].items()}
    for a, row in enumerate(topo):
        for b, linked in enumerate(row):
            if a != b and linked:
                assert (a, b) in rules and (b, a) in rules, (a, b)
    assert set(rules) == {(a, b) for a, row in enumerate(topo) for b, c in enumerate(row) if a != b and c}
    services = set(raw["services"])
    for allowed in rules.values():
        assert allowed == ["_all"] or set(allowed) <= services
    restricted = [e for e, v in rules.items() if v != ["_all"]]
    assert restricted, "every family restricts at least one direction"
    if name != "easy":  # Easy is the light-firewall reference; the others restrict inbound links too
        inbound = [(a, b) for (a, b) in restricted if a < b and a != 0]
        assert len(inbound) >= 2


def test_firewall_restrictions_are_load_bearing(tmp_path):
    """Narrowing one link of a complementary pair must break universal solvability
    (the firewall really constrains which realizations are solvable)."""
    text = (BENCH / "medium.v2.yaml").read_text()
    broken = text.replace("'(2, 3)': [21_linux_proftpd, 445_windows_smb, 9200_windows_elasticsearch]",
                          "'(2, 3)': [21_linux_proftpd]")
    assert broken != text
    path = tmp_path / "medium_broken.v2.yaml"
    path.write_text(broken)
    assert check_solvability(load_scenario_spec(path)).status == SolvabilityStatus.PROVEN_UNSOLVABLE


@pytest.mark.parametrize("name", FAMILIES)
def test_permissive_variant_differs_only_in_the_firewall(name):
    strict, permissive = _raw(name), yaml.safe_load((BENCH / "permissive" / f"{name}_permissive.v2.yaml").read_text())
    assert permissive["firewall"] == "_subnets"
    assert {k: v for k, v in strict.items() if k != "firewall"} == {k: v for k, v in permissive.items() if k != "firewall"}
    # same seed -> same hosts (firewall parsing draws no random numbers)
    a = ScenarioRealizer(BENCH / f"{name}.v2.yaml").realize(7)
    b = ScenarioRealizer(BENCH / "permissive" / f"{name}_permissive.v2.yaml").realize(7)
    assert a.hosts_dict() == b.hosts_dict()


@pytest.mark.parametrize("name", FAMILIES)
def test_generation_is_deterministic_and_varies_between_seeds(name):
    realizer = ScenarioRealizer(BENCH / f"{name}.v2.yaml")
    first = [realizer.realize(s).realization_fingerprint for s in range(6)]
    again = [ScenarioRealizer(BENCH / f"{name}.v2.yaml").realize(s).realization_fingerprint for s in range(6)]
    assert first == again
    assert len(set(first)) == len(first)
    lo, hi = EXPECTED[name][3]
    for s in range(6):
        z = realizer.realize(s)
        assert lo <= len(z.hosts) <= hi
        assert len(z.subnets) == EXPECTED[name][0]


@pytest.mark.parametrize("name", FAMILIES)
def test_certified_realization_has_a_replayed_witness_within_the_horizon(name, registry):
    fam = registry[name]
    certifier = Certifier(fam.rules)
    cert = next(c for c in (certifier.certify(s, keep_witness=True) for s in range(fam.seeds.validation_base,
                                                                                   fam.seeds.validation_base + 30))
                if c.accepted)
    assert cert.static_status == "proven_solvable" and cert.witness_replayed
    assert cert.metrics["witness_informed_length"] + 1 <= fam.rules.horizon
    assert cert.witness and all(":" in a for a in cert.witness)


def test_replay_rejects_a_broken_witness(registry):
    fam = registry["medium"]
    certifier = Certifier(fam.rules)
    seed = next(s for s in range(fam.seeds.validation_base, fam.seeds.validation_base + 30) if certifier.certify(s).accepted)
    z = certifier.realizer.realize(seed)
    witness = plan_witness(z, certifier.exploit_service)
    assert replay_witness(certifier.replay_adapter, seed, witness, fam.rules.horizon, z.realization_seed).ok
    # without the first subnet scan the next subnet's hosts are never discovered
    i = witness.kinds.index("subnet_scan")
    broken = dataclasses.replace(witness, actions=witness.actions[:i] + witness.actions[i + 1:],
                                 kinds=witness.kinds[:i] + witness.kinds[i + 1:])
    result = replay_witness(certifier.replay_adapter, seed, broken, fam.rules.horizon, z.realization_seed)
    assert not result.ok and "not legal" in result.reason
    # a horizon shorter than the witness fails
    assert not replay_witness(certifier.replay_adapter, seed, witness, 3, z.realization_seed).ok


def test_family_rules_reject_out_of_range_target_counts(registry):
    fam = registry["hard"]
    strict = dataclasses.replace(fam.rules, target_count=(9, 9))
    cert = Certifier(strict).certify(fam.seeds.validation_base)
    assert not cert.accepted and any(r.startswith("target_count=") for r in cert.reasons)
    tiny = dataclasses.replace(fam.rules, horizon=3)
    assert any(r.startswith("witness_length=") for r in Certifier(tiny).certify(fam.seeds.validation_base).reasons)


def _relabel(z, a: int, b: int):
    """The same network with realized subnet IDs a and b swapped (an agent-irrelevant renaming)."""
    swap = {a: b, b: a}
    f = lambda s: swap.get(s, s)  # noqa: E731
    subnets = tuple(dataclasses.replace(s, subnet_id=f(s.subnet_id)) for s in z.subnets)
    conns = []
    for c in z.connections:
        x, y = f(c.a), f(c.b)
        if x < y:
            conns.append(dataclasses.replace(c, a=x, b=y))
        else:
            conns.append(dataclasses.replace(c, a=y, b=x, a_to_b=c.b_to_a, b_to_a=c.a_to_b,
                                             services_a_to_b=c.services_b_to_a, services_b_to_a=c.services_a_to_b))
    hosts = tuple(sorted((dataclasses.replace(h, address=(f(h.address[0]), h.address[1])) for h in z.hosts),
                         key=lambda h: h.address))
    return dataclasses.replace(z, subnets=subnets, connections=tuple(conns), hosts=hosts)


def test_canonical_fingerprint_ignores_subnet_and_host_relabeling():
    z = ScenarioRealizer(BENCH / "hard.v2.yaml").realize(11)
    relabeled = _relabel(z, z.subnets[1].subnet_id, z.subnets[4].subnet_id)
    assert relabeled.realization_fingerprint != z.realization_fingerprint
    assert canonical_fingerprint(relabeled) == canonical_fingerprint(z)
    shuffled = dataclasses.replace(z, hosts=tuple(reversed(z.hosts)))
    assert canonical_fingerprint(shuffled) == canonical_fingerprint(z)
    other = ScenarioRealizer(BENCH / "hard.v2.yaml").realize(12)
    assert canonical_fingerprint(other) != canonical_fingerprint(z)


SEEDS = BENCH / "seeds"
pytestmark_seeds = pytest.mark.skipif(not SEEDS.is_dir(), reason="seed lists not generated")


@pytestmark_seeds
@pytest.mark.parametrize("name", FAMILIES)
def test_seed_lists_are_complete_disjoint_and_within_their_ranges(name, registry):
    fam = registry[name]
    lists = {split: read_seed_list(SEEDS / f"{name}_{split}.csv") for split in ("train", "validation", "test")}
    assert len(lists["validation"]) == fam.pool_sizes["validation"]
    assert len(lists["test"]) == fam.pool_sizes["test"]
    assert len(lists["train"]) >= fam.pool_sizes["train"]
    canon = {s: {r["canonical_fingerprint"] for r in rows} for s, rows in lists.items()}
    exact = {s: {r["exact_fingerprint"] for r in rows} for s, rows in lists.items()}
    seeds = {s: {int(r["requested_seed"]) for r in rows} for s, rows in lists.items()}
    for s, rows in lists.items():
        assert len(canon[s]) == len(rows) and len(seeds[s]) == len(rows)
        assert all(len(r["canonical_fingerprint"]) == FINGERPRINT_PREFIX for r in rows)
        assert [int(r["index"]) for r in rows] == list(range(len(rows)))
    for x, y in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not canon[x] & canon[y] and not exact[x] & exact[y] and not seeds[x] & seeds[y]
    for split in ("validation", "test"):
        start = fam.seeds.start(split)
        assert all(start <= s < start + 10_000_000 for s in seeds[split])
    for r in lists["train"]:
        k = int(r["stream"])
        start = fam.seeds.start("train", k)
        assert start <= int(r["requested_seed"]) < start + fam.seeds.train_stream_stride
    lo, hi = fam.rules.target_count
    assert all(lo <= int(r["targets"]) <= hi for rows in lists.values() for r in rows)


@pytestmark_seeds
@pytest.mark.parametrize("name", FAMILIES)
def test_listed_seeds_reproduce_their_realizations(name, registry):
    fam = registry[name]
    for split in ("train", "validation", "test"):
        rows = read_seed_list(SEEDS / f"{name}_{split}.csv")
        sample = rows[:2] + rows[-1:]
        assert verify_seed_list(fam, sample, recertify=(split == "test")) == []


def test_scenario_plots_render_definition_and_realization(tmp_path):
    from typer.testing import CliRunner

    from marla.scenario_cli import scenario_app

    runner = CliRunner()
    result = runner.invoke(scenario_app, ["plot", str(BENCH / "very_hard.v2.yaml"), "-o", str(tmp_path), "--format", "png"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "very_hard.png").is_file() and (tmp_path / "very_hard_verbose.png").is_file()
    result = runner.invoke(scenario_app, ["plot", str(BENCH / "easy.v2.yaml"), "--seed", "3000000000", "-o", str(tmp_path),
                                          "--format", "png"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "easy_seed_3000000000.png").is_file()


def test_family_rules_dataclass_is_hashable_and_typed():
    rules = FamilyRules("x", BENCH / "easy.v2.yaml", 40, (1, 2), ("internal",))
    assert hash(rules) and rules.target_count == (1, 2)


# --- training-stream extension (2026-12-24 fix: rows go to the end of their stream's block) --------

def _row(i, stream, seed):
    return {"index": i, "split": "train", "stream": stream, "requested_seed": seed, "realization_seed": seed,
            "regeneration_attempt": 0, "exact_fingerprint": f"e{seed}", "canonical_fingerprint": f"c{seed}",
            "subnets": 2, "hosts": 4, "targets": 1, "witness_informed_length": 5}


def test_merge_train_rows_keeps_streams_contiguous_and_positions_within_streams():
    from marla.scenario.benchmark import merge_train_rows

    rows = [_row(0, 0, 10), _row(1, 0, 11), _row(2, 1, 20), _row(3, 1, 21), _row(4, 2, 30)]
    merged = merge_train_rows(rows, [{**_row(-1, 1, 25)}, {**_row(-1, 1, 26)}], 1)
    assert [r["index"] for r in merged] == list(range(7))
    assert [int(r["stream"]) for r in merged] == [0, 0, 1, 1, 1, 1, 2]
    for s in (0, 1, 2):
        before = [r["requested_seed"] for r in rows if r["stream"] == s]
        after = [r["requested_seed"] for r in merged if int(r["stream"]) == s]
        assert after[: len(before)] == before  # no consumed position moves
    assert [r["requested_seed"] for r in merged if int(r["stream"]) == 1][2:] == [25, 26]


def test_merge_train_rows_refuses_foreign_or_non_increasing_rows():
    from marla.scenario.benchmark import merge_train_rows

    rows = [_row(0, 0, 10), _row(1, 1, 20)]
    with pytest.raises(ValueError):
        merge_train_rows(rows, [_row(-1, 0, 30)], 1)
    with pytest.raises(ValueError):
        merge_train_rows(rows, [_row(-1, 1, 20)], 1)


def test_extended_training_lists_load_and_validate_with_validation_and_test():
    from marla.scenarios import benchmark_resource_path
    from marla.scenarios.seed_collection import load_seed_collection, validate_collections

    for family in ("easy", "medium", "hard", "very_hard"):
        colls = [load_seed_collection(benchmark_resource_path(f"{family}_{s}.csv"), expected_split=s)
                 for s in ("train", "validation", "test")]
        assert validate_collections(colls) == []
        streams = [e.stream for e in colls[0].entries]
        assert streams == sorted(streams)
