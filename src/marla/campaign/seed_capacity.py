"""Training seed-capacity accounting for planned IJCAI campaigns (no simulator).

Each benchmark family has ``train_streams`` certified training streams of
``rows / train_streams`` seeds (stream ``r`` <-> replicate ``r``). A
replicate's pretraining consumes positions ``0..E_pre-1`` of its stream
(interleaved over ``num_envs`` environments); both continuations start at the
first unused index after the parent and run *in parallel* over the same
region (they share episode seeds), so they need ``max(E_ind, E_ass)``
further seeds, not the sum. Episodes consumed = steps / mean episode
length, which is unknown for learned policies on the new families: the
requirement is reported under explicit episode-length assumptions
(``optimistic`` = horizon-length episodes, the fewest; ``central`` and
``conservative`` shorter episodes, e.g. premature FINISH while learning).

Nothing is generated here: extending a stream needs a certification run
(``marla scenario benchmark-seeds <family> --extend-train <stream> --count N``,
which executes the simulator) and is a separate, authorised operation.
Seeds are never recycled silently: the planned configs use
``on_exhaustion: error``.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

LENGTH_ASSUMPTIONS = {
    # mean training episode length as a function of (witness mean W, horizon H)
    "optimistic": lambda w, h: float(h),              # every episode runs to the horizon
    "central": lambda w, h: min(float(h), 2.5 * w),   # feasibility-study central episode length
    "conservative": lambda w, h: max(1.0, 0.5 * w),   # short (premature FINISH) episodes while learning
}


@dataclass(frozen=True)
class StreamInventory:
    family: str
    streams: dict[int, int]     # stream -> certified rows
    witness_mean: float
    horizon: int
    requested_seed_overlap: int  # requested seeds shared by two rows (must be 0)
    fingerprint_duplicates: int  # exact fingerprints occurring more than once within the list


def inventory(seeds_dir: str | Path, family: str, horizon: int) -> StreamInventory:
    rows = list(csv.DictReader(open(Path(seeds_dir) / f"{family}_train.csv", encoding="utf-8")))
    streams = Counter(int(r["stream"]) for r in rows)
    witness = [float(r["witness_informed_length"]) for r in rows if r.get("witness_informed_length")]
    req = Counter(r["requested_seed"] for r in rows)
    fp = Counter(r["exact_fingerprint"] for r in rows)
    return StreamInventory(family, dict(sorted(streams.items())), sum(witness) / len(witness), int(horizon),
                           sum(c - 1 for c in req.values() if c > 1), sum(c - 1 for c in fp.values() if c > 1))


def cross_split_overlap(seeds_dir: str | Path, family: str) -> dict:
    """Requested-seed and exact-fingerprint overlap between train, validation and test (must be empty)."""
    sets = {}
    for split in ("train", "validation", "test"):
        rows = list(csv.DictReader(open(Path(seeds_dir) / f"{family}_{split}.csv", encoding="utf-8")))
        sets[split] = ({r["requested_seed"] for r in rows}, {r["exact_fingerprint"] for r in rows})
    out = {}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        out[f"{a}/{b}"] = {"requested_seeds": len(sets[a][0] & sets[b][0]),
                           "exact_fingerprints": len(sets[a][1] & sets[b][1])}
    return out


@dataclass(frozen=True)
class SeedRequirement:
    family: str
    replicates: int
    assumption: str
    episode_length: float
    pretraining_episodes: int
    continuation_episodes: int
    per_stream_required: int
    per_stream_available: int
    existing_streams: int
    missing_streams: int
    additional_seeds_required: int   # across all streams, incl. new streams
    sufficient: bool

    def as_dict(self) -> dict:
        return asdict(self)


def requirement(inv: StreamInventory, replicates: int, pretraining_steps: int, continuation_steps: int,
                assumption: str, num_envs: int = 4, already_consumed: int = 0) -> SeedRequirement:
    length = LENGTH_ASSUMPTIONS[assumption](inv.witness_mean, inv.horizon)
    # Each environment of a run starts a new episode from its interleaved sub-stream;
    # +num_envs: the episodes in flight at the end of a run also consumed a seed.
    pre = math.ceil(pretraining_steps / length) + num_envs
    cont = math.ceil(continuation_steps / length) + num_envs
    need = already_consumed + pre + cont
    # the streams this campaign consumes (one per replicate); a missing stream counts as 0
    available = min(inv.streams.get(r, 0) for r in range(replicates)) if replicates else 0
    existing = len(inv.streams)
    missing = max(0, replicates - existing)
    extra = sum(max(0, need - inv.streams.get(r, 0)) for r in range(replicates))
    return SeedRequirement(inv.family, replicates, assumption, length, pre, cont, need, available, existing, missing,
                           extra, extra == 0)


def requirements_table(seeds_dir: str | Path, registry: dict, replicates: tuple[int, ...],
                       pretraining_steps: int, continuation_steps: int, num_envs: int = 4) -> list[dict]:
    rows = []
    for family, info in registry["families"].items():
        inv = inventory(seeds_dir, family, int(info["horizon"]))
        for r in replicates:
            for assumption in LENGTH_ASSUMPTIONS:
                rows.append(requirement(inv, r, pretraining_steps, continuation_steps, assumption,
                                        num_envs=num_envs).as_dict())
    return rows
