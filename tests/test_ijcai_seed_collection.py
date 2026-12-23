"""Explicit seed collections: parsing, checksums, split separation, schedules,
exhaustion, resume and the frozen benchmark lists (synthetic; no simulator)."""

from __future__ import annotations

import csv

import pytest

from marla.config.loader import config_hash, load_config
from marla.scenarios.seed_collection import (
    SeedCollectionError,
    SeedCollectionExhaustedError,
    build_schedules,
    episodes_supported,
    file_sha256,
    load_from_config,
    load_seed_collection,
    next_unused_index,
    resolve_collection_path,
    validate_collections,
)
from tests.support import ijcai_synthetic as syn

FIELDS = ["index", "split", "stream", "requested_seed", "realization_seed", "regeneration_attempt",
          "exact_fingerprint", "canonical_fingerprint", "subnets", "hosts", "targets", "witness_informed_length"]


def _write(path, split, seeds, stream=0, fp_prefix="f"):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for i, s in enumerate(seeds):
            w.writerow({"index": i, "split": split, "stream": stream, "requested_seed": s, "realization_seed": s,
                        "regeneration_attempt": 0, "exact_fingerprint": f"{fp_prefix}{s:x}",
                        "canonical_fingerprint": f"c{fp_prefix}{s:x}", "subnets": 2, "hosts": 5, "targets": 1,
                        "witness_informed_length": 7})
    return path


def test_load_validates_order_split_and_checksum(tmp_path):
    p = _write(tmp_path / "t.csv", "train", [10, 11, 12])
    c = load_seed_collection(p, expected_split="train", expected_sha256=file_sha256(p))
    assert c.requested_seeds == [10, 11, 12]
    with pytest.raises(SeedCollectionError):
        load_seed_collection(p, expected_split="test")
    with pytest.raises(SeedCollectionError):
        load_seed_collection(p, expected_sha256="0" * 64)


def test_duplicates_are_detected(tmp_path):
    from dataclasses import replace

    c = load_seed_collection(_write(tmp_path / "t.csv", "train", [10, 11, 12]))
    entries = list(c.entries)
    entries[2] = replace(entries[2], exact_fingerprint=entries[0].exact_fingerprint)
    problems = validate_collections([replace(c, entries=tuple(entries))])
    assert any("duplicate exact_fingerprint" in p for p in problems)
    entries[2] = replace(c.entries[2], requested_seed=10)
    problems = validate_collections([replace(c, entries=tuple(entries))])
    assert any("duplicate requested_seed" in p for p in problems)


def test_cross_split_overlap_is_detected(tmp_path):
    a = load_seed_collection(_write(tmp_path / "a.csv", "train", [1, 2, 3]))
    b = load_seed_collection(_write(tmp_path / "b.csv", "test", [3, 4], fp_prefix="g"))
    problems = validate_collections([a, b])
    assert any("requested_seed" in p for p in problems)
    c = load_seed_collection(_write(tmp_path / "c.csv", "test", [7, 8], fp_prefix="f"))
    d = load_seed_collection(_write(tmp_path / "d.csv", "validation", [7, 8], fp_prefix="f"))
    assert any("exact_fingerprint" in p for p in validate_collections([c, d]))


def test_schedules_interleave_deterministically_and_never_overlap(tmp_path):
    c = load_seed_collection(_write(tmp_path / "t.csv", "train", list(range(100, 112))))
    schedules = build_schedules(c, 3)
    drawn = [[s.next_entry().requested_seed for _ in range(4)] for s in schedules]
    assert drawn == [[100, 103, 106, 109], [101, 104, 107, 110], [102, 105, 108, 111]]
    again = [[s.next_entry().requested_seed for _ in range(4)] for s in build_schedules(c, 3)]
    assert again == drawn
    assert len({x for row in drawn for x in row}) == 12


def test_exhaustion_errors_unless_cycling_is_explicit(tmp_path):
    c = load_seed_collection(_write(tmp_path / "t.csv", "train", [1, 2, 3, 4]))
    s = build_schedules(c, 2)[0]
    s.next_entry(), s.next_entry()
    with pytest.raises(SeedCollectionExhaustedError):
        s.next_entry()
    cyc = build_schedules(c, 2, on_exhaustion="cycle")[0]
    assert [cyc.next_entry().requested_seed for _ in range(3)] == [1, 3, 1]
    assert cyc.passes == 1
    assert episodes_supported(4, 0, 2) == 4 and episodes_supported(5, 0, 2) == 4


def test_resume_restores_positions_and_next_unused_index(tmp_path):
    c = load_seed_collection(_write(tmp_path / "t.csv", "train", list(range(20))))
    run = build_schedules(c, 4, start_index=2)
    for s, n in zip(run, (3, 2, 2, 1)):
        for _ in range(n):
            s.next_entry()
    state = {"num_streams": 4, "streams": [s.state() for s in run]}
    resumed = build_schedules(c, 4, start_index=2, states=state["streams"])
    assert [s.next_entry().requested_seed for s in resumed] == [r.next_entry().requested_seed for r in run]
    # consumed positions: 2,6,10 | 3,7 | 4,8 | 5  -> next unused index 11
    assert next_unused_index(state, start_index=2) == 11
    with pytest.raises(SeedCollectionError):
        build_schedules(c, 3, states=state["streams"])


def test_frozen_benchmark_lists_are_disjoint_and_resolvable():
    for family in ("easy", "medium", "hard", "very_hard"):
        lists = [load_seed_collection(resolve_collection_path(f"marla-benchmark://{family}_{s}.csv"), expected_split=s)
                 for s in ("train", "validation", "test")]
        assert validate_collections(lists) == []
        train = lists[0]
        assert sorted({e.stream for e in train.entries}) == [0, 1, 2, 3, 4]
        assert len(train.restrict_to_streams([3]).entries) == 200


def test_config_seed_collection_loads_and_is_hashed():
    config = load_config(syn.ASSISTED)
    c = load_from_config(config.environment.seed_collection)
    assert {e.stream for e in c.entries} == {0}
    other = config.model_copy(update={"environment": config.environment.model_copy(update={
        "seed_collection": config.environment.seed_collection.model_copy(update={"streams": [1]})})})
    assert config_hash(other) != config_hash(config)


def test_invalid_benchmark_reference_is_rejected():
    from marla.scenarios.uri import ScenarioReferenceError

    with pytest.raises(ScenarioReferenceError):
        resolve_collection_path("marla-benchmark://../benchmark.yaml")


def _sc_config(path, **kw):
    from marla.config.models import SeedCollectionConfig

    return SeedCollectionConfig(path=str(path), split="train", **kw)


def _cfg_with(config, sc, warm=None):
    env = config.environment.model_copy(update={"seed_collection": sc})
    update = {"environment": env}
    if warm is not None:
        update["warm_start"] = config.warm_start.model_copy(update={"checkpoint": warm})
    return config.model_copy(update=update)


def test_continuation_starts_after_parent_and_resumes_at_same_start(tmp_path):
    from marla.learning.trainer import _build_seed_schedules, _seed_collection_state

    path = _write(tmp_path / "t.csv", "train", list(range(40)))
    base = load_config(syn.ASSISTED)
    parent_cfg = _cfg_with(base, _sc_config(path))
    parent = _build_seed_schedules(parent_cfg, 4, None)
    for s, n in zip(parent, (3, 3, 2, 2)):
        for _ in range(n):
            s.next_entry()

    class _C:  # collector stand-in
        def __init__(self, s):
            self.seed_schedule = s

    parent_state = _seed_collection_state(parent_cfg, [_C(s) for s in parent])
    assert parent_state["start_index"] == 0
    consumed = {e for s in parent for e in s.positions[: s.cursor]}
    child_cfg = _cfg_with(base, _sc_config(path, start_after_warm_start=True), warm="parent.pt")
    # Both continuations of a replicate get the same region, after every parent position.
    a = _build_seed_schedules(child_cfg, 4, {"warm_start_parent": parent_state})
    b = _build_seed_schedules(child_cfg, 4, {"warm_start_parent": parent_state})
    assert a[0].start_index == b[0].start_index == max(consumed) + 1 == 10
    assert not consumed & {p for s in a for p in s.positions}
    a[1].next_entry()
    child_state = _seed_collection_state(child_cfg, [_C(s) for s in a])
    resumed = _build_seed_schedules(child_cfg, 4, child_state)
    assert resumed[0].start_index == 10 and resumed[1].cursor == 1
    # Without the parent state, or with a different collection, the run refuses to start.
    with pytest.raises(SeedCollectionError):
        _build_seed_schedules(child_cfg, 4, None)
    other = _write(tmp_path / "o.csv", "train", list(range(100, 140)))
    with pytest.raises(SeedCollectionError):
        _build_seed_schedules(_cfg_with(base, _sc_config(other, start_after_warm_start=True), warm="p.pt"), 4,
                              {"warm_start_parent": parent_state})
    with pytest.raises(SeedCollectionError):
        _build_seed_schedules(child_cfg, 4, {"warm_start_parent": None})


def test_start_after_warm_start_requires_a_warm_start(tmp_path):
    from marla.config.validation import validate_scenario_reference

    path = _write(tmp_path / "t.csv", "train", list(range(10)))
    base = load_config(syn.ASSISTED)
    problems = validate_scenario_reference(_cfg_with(base, _sc_config(path, start_after_warm_start=True)), tmp_path)
    assert any("requires warm_start.checkpoint" in p for p in problems)
