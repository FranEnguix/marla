"""Explicit scenario seed collections (frozen benchmark seed lists) and the
schedules that hand their seeds to training and evaluation episodes.

A *seed collection* is one certified seed list of the IJCAI scenario benchmark
(``src/marla/scenarios/benchmark/seeds/<family>_<split>.csv``, written by
:func:`marla.scenario.benchmark.write_seed_list`): an ordered list of rows with
the requested seed, the effective realization seed (after MARLA's
deterministic zero-target regeneration), the regeneration attempt and the
realization's exact and canonical fingerprints.

A *seed schedule* turns a collection into the sequence of episode seeds one
environment stream uses:

* the order is the list order, never re-sorted or shuffled;
* several environment streams of one run receive disjoint, interleaved
  sub-sequences (stream ``i`` of ``n`` takes positions ``i, i+n, i+2n, ...``);
* a run may start at an explicit ``start_index`` (an index into the
  collection), and its current position is saved in checkpoints so a resumed
  run continues exactly where it stopped;
* exhaustion is explicit: ``on_exhaustion: error`` (default) raises
  :class:`SeedCollectionExhaustedError`; ``cycle`` restarts the stream's own
  sub-sequence from the beginning and counts completed passes -- never a
  silent fallback to generated sequential seeds, never replacement seeds.

Nothing here runs the simulator: a collection is validated from its own
columns (see :func:`validate_collections`); re-certifying realizations is the
job of ``marla scenario benchmark-seeds --verify --recertify``.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal

SPLITS = ("train", "validation", "test")
Assignment = Literal["interleaved"]
OnExhaustion = Literal["error", "cycle"]


class SeedCollectionError(ValueError):
    """A seed collection is malformed, inconsistent or does not match its checksum."""


class SeedCollectionExhaustedError(RuntimeError):
    """A schedule configured with ``on_exhaustion: error`` has no seed left."""


@dataclass(frozen=True)
class SeedEntry:
    index: int
    split: str
    stream: int
    requested_seed: int
    realization_seed: int
    regeneration_attempt: int
    exact_fingerprint: str
    canonical_fingerprint: str
    hosts: int | None = None
    targets: int | None = None


@dataclass(frozen=True)
class SeedCollection:
    path: str
    sha256: str
    split: str
    entries: tuple[SeedEntry, ...]
    family: str | None = None

    @property
    def requested_seeds(self) -> list[int]:
        return [e.requested_seed for e in self.entries]

    def by_requested_seed(self) -> dict[int, SeedEntry]:
        return {e.requested_seed: e for e in self.entries}

    def restrict_to_streams(self, streams: Iterable[int]) -> "SeedCollection":
        wanted = set(int(s) for s in streams)
        entries = tuple(e for e in self.entries if e.stream in wanted)
        if not entries:
            raise SeedCollectionError(f"{self.path}: no entries in stream(s) {sorted(wanted)}")
        return SeedCollection(self.path, self.sha256, self.split, entries, self.family)

    def provenance(self) -> dict:
        return {
            "path": self.path, "sha256": self.sha256, "split": self.split, "family": self.family,
            "entries": len(self.entries),
            "streams": sorted({e.stream for e in self.entries}),
            "first_requested_seed": self.entries[0].requested_seed if self.entries else None,
            "last_requested_seed": self.entries[-1].requested_seed if self.entries else None,
        }


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _int_or_none(value: str | None) -> int | None:
    return None if value in (None, "") else int(value)


def load_seed_collection(
    path: str | Path, expected_split: str | None = None, expected_sha256: str | None = None,
    family: str | None = None,
) -> SeedCollection:
    """Read and structurally validate one seed-list CSV (raises :class:`SeedCollectionError`)."""
    path = Path(path)
    if not path.is_file():
        raise SeedCollectionError(f"seed collection not found: {path}")
    sha = file_sha256(path)
    if expected_sha256 is not None and sha != expected_sha256:
        raise SeedCollectionError(f"{path}: sha256 {sha} does not match the expected {expected_sha256}")
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SeedCollectionError(f"{path}: empty seed collection")
    required = {"index", "split", "requested_seed", "realization_seed", "exact_fingerprint", "canonical_fingerprint"}
    missing = required - set(rows[0])
    if missing:
        raise SeedCollectionError(f"{path}: missing column(s) {sorted(missing)}")
    entries = []
    for position, row in enumerate(rows):
        entry = SeedEntry(
            index=int(row["index"]), split=row["split"], stream=int(row.get("stream") or 0),
            requested_seed=int(row["requested_seed"]), realization_seed=int(row["realization_seed"]),
            regeneration_attempt=int(row.get("regeneration_attempt") or 0),
            exact_fingerprint=row["exact_fingerprint"], canonical_fingerprint=row["canonical_fingerprint"],
            hosts=_int_or_none(row.get("hosts")), targets=_int_or_none(row.get("targets")),
        )
        if entry.index != position:
            raise SeedCollectionError(f"{path}: row {position} has index {entry.index} (indices must be 0..n-1 in order)")
        entries.append(entry)
    splits = {e.split for e in entries}
    if len(splits) != 1:
        raise SeedCollectionError(f"{path}: mixed splits {sorted(splits)}")
    split = splits.pop()
    if split not in SPLITS:
        raise SeedCollectionError(f"{path}: unknown split {split!r}")
    if expected_split is not None and split != expected_split:
        raise SeedCollectionError(f"{path}: holds split {split!r}, expected {expected_split!r}")
    problems = validate_collections([SeedCollection(str(path), sha, split, tuple(entries), family)])
    if problems:
        raise SeedCollectionError("; ".join(problems))
    return SeedCollection(str(path), sha, split, tuple(entries), family)


def validate_collections(collections: list[SeedCollection]) -> list[str]:
    """Problems found in, and across, the given collections (empty = valid).

    Checks: duplicate requested seeds and duplicate exact/canonical
    fingerprints inside a collection; deterministic ordering (train streams
    contiguous and ascending, seeds ascending inside each stream); and, across
    collections of different splits, any shared requested seed, realization
    seed, exact fingerprint or canonical fingerprint (split leakage).
    Fingerprints are the benchmark's truncated 16-hex digests, so equality is
    an exact-realization check (canonical: up to subnet/host-ID permutation),
    not a semantic-equivalence proof."""
    problems: list[str] = []
    for c in collections:
        for attr in ("requested_seed", "exact_fingerprint", "canonical_fingerprint"):
            seen: dict = {}
            for e in c.entries:
                value = getattr(e, attr)
                if value in seen:
                    problems.append(f"{c.path}: duplicate {attr} {value} (indices {seen[value]} and {e.index})")
                else:
                    seen[value] = e.index
        last_stream, last_seed = None, None
        for e in c.entries:
            if last_stream is not None and e.stream < last_stream:
                problems.append(f"{c.path}: stream order not ascending at index {e.index}")
                break
            if e.stream == last_stream and last_seed is not None and e.requested_seed <= last_seed:
                problems.append(f"{c.path}: requested seeds not ascending inside stream {e.stream} at index {e.index}")
                break
            last_stream, last_seed = e.stream, e.requested_seed
    for i, a in enumerate(collections):
        for b in collections[i + 1:]:
            if a.split == b.split and a.path == b.path:
                continue
            for attr in ("requested_seed", "realization_seed", "exact_fingerprint", "canonical_fingerprint"):
                shared = {getattr(e, attr) for e in a.entries} & {getattr(e, attr) for e in b.entries}
                if shared:
                    problems.append(
                        f"{a.path} ({a.split}) and {b.path} ({b.split}) share {len(shared)} {attr} value(s), "
                        f"e.g. {sorted(shared)[:3]}"
                    )
    return problems


@dataclass
class SeedSchedule:
    """The episode-seed sequence of one environment stream (see module docstring).

    ``positions`` are indices into ``collection.entries``; ``cursor`` is how
    many seeds this schedule has handed out (``passes`` complete passes when
    cycling)."""

    collection: SeedCollection
    positions: tuple[int, ...]
    on_exhaustion: OnExhaustion = "error"
    cursor: int = 0
    passes: int = 0
    stream_label: str = ""
    start_index: int = 0
    issued: list[int] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if not self.positions:
            raise SeedCollectionError(f"{self.collection.path}: schedule {self.stream_label!r} has no seeds")

    def remaining(self) -> int | None:
        """Seeds left before exhaustion; ``None`` when cycling (unbounded)."""
        return None if self.on_exhaustion == "cycle" else len(self.positions) - self.cursor

    def next_entry(self) -> SeedEntry:
        if self.cursor >= len(self.positions):
            if self.on_exhaustion != "cycle":
                raise SeedCollectionExhaustedError(
                    f"seed collection {self.collection.path} ({self.collection.split}) exhausted for stream "
                    f"{self.stream_label!r} after {self.cursor} episode(s); extend the collection "
                    "(marla scenario benchmark-seeds --extend-train) or configure on_exhaustion: cycle explicitly"
                )
            self.cursor = 0
            self.passes += 1
        entry = self.collection.entries[self.positions[self.cursor]]
        self.cursor += 1
        return entry

    def state(self) -> dict:
        return {"cursor": self.cursor, "passes": self.passes}


def start_index_after_parent(collection: SeedCollection, streams: list[int] | None, parent_state: dict | None) -> int:
    """First unused index for a continuation of a parent run (see
    ``SeedCollectionConfig.start_after_warm_start``). The parent must have
    used the same collection file (sha256), split and stream restriction;
    otherwise positions are not comparable and the run stops with an error."""
    if not parent_state:
        raise SeedCollectionError(
            "start_after_warm_start: the warm-start checkpoint records no seed_collection_state "
            "(the parent was not trained from a seed collection)"
        )
    if parent_state.get("sha256") != collection.sha256 or parent_state.get("split") != collection.split:
        raise SeedCollectionError(
            "start_after_warm_start: the parent used a different seed collection "
            f"(sha256 {parent_state.get('sha256')}, split {parent_state.get('split')})"
        )
    if "collection_streams" in parent_state and parent_state["collection_streams"] != streams:
        raise SeedCollectionError(
            f"start_after_warm_start: parent streams {parent_state['collection_streams']} != configured {streams}"
        )
    start = next_unused_index(parent_state, int(parent_state.get("start_index", 0)))
    if start >= len(collection.entries):
        raise SeedCollectionExhaustedError(
            f"{collection.path}: the parent consumed every seed of the configured streams; nothing is left "
            "for the continuation (extend the collection)"
        )
    return start


def build_schedules(
    collection: SeedCollection, num_streams: int, start_index: int = 0,
    on_exhaustion: OnExhaustion = "error", assignment: Assignment = "interleaved",
    states: list[dict] | None = None,
) -> list[SeedSchedule]:
    """``num_streams`` disjoint schedules over ``collection`` starting at ``start_index``.

    ``states`` (from :meth:`SeedSchedule.state`, saved in a checkpoint)
    restores each stream's cursor for a resumed run; its length must equal
    ``num_streams``."""
    if assignment != "interleaved":
        raise SeedCollectionError(f"unsupported seed assignment {assignment!r}")
    if num_streams < 1:
        raise SeedCollectionError("num_streams must be >= 1")
    n = len(collection.entries)
    if not 0 <= start_index < n:
        raise SeedCollectionError(f"start_index {start_index} outside the collection (0..{n - 1})")
    usable = list(range(start_index, n))
    if len(usable) < num_streams:
        raise SeedCollectionError(f"{len(usable)} seed(s) from start_index {start_index} cannot feed {num_streams} streams")
    if states is not None and len(states) != num_streams:
        raise SeedCollectionError(f"resume state has {len(states)} stream(s), the run has {num_streams}")
    schedules = []
    for i in range(num_streams):
        schedule = SeedSchedule(
            collection=collection, positions=tuple(usable[i::num_streams]), on_exhaustion=on_exhaustion,
            stream_label=f"env{i}", start_index=start_index,
        )
        if states is not None:
            schedule.cursor = int(states[i]["cursor"])
            schedule.passes = int(states[i].get("passes", 0))
            if not 0 <= schedule.cursor <= len(schedule.positions):
                raise SeedCollectionError(f"resume cursor {schedule.cursor} invalid for stream env{i}")
        schedules.append(schedule)
    return schedules


def resolve_collection_path(reference: str, config_dir: str | Path | None = None) -> Path:
    """``marla-benchmark://<family>_<split>.csv`` or a filesystem path
    (relative paths are resolved against ``config_dir``)."""
    from marla.scenarios.uri import MARLA_BENCHMARK_URI_PREFIX, resolve_benchmark_reference

    if reference.startswith(MARLA_BENCHMARK_URI_PREFIX):
        return resolve_benchmark_reference(reference)
    path = Path(reference)
    if not path.is_absolute() and config_dir is not None:
        path = (Path(config_dir) / path).resolve()
    return path


def load_from_config(config, config_dir: str | Path | None = None) -> SeedCollection:
    """Load and validate the collection a :class:`marla.config.models.SeedCollectionConfig`
    names, restricted to its ``streams``."""
    path = resolve_collection_path(config.path, config_dir)
    collection = load_seed_collection(path, expected_split=config.split, expected_sha256=config.sha256)
    if config.streams is not None:
        collection = collection.restrict_to_streams(config.streams)
    if config.start_index >= len(collection.entries):
        raise SeedCollectionError(
            f"{config.path}: start_index {config.start_index} >= {len(collection.entries)} usable seeds"
        )
    return collection


def episodes_supported(collection_size: int, start_index: int, num_streams: int) -> int:
    """How many episodes the streams can start before an ``error`` schedule is exhausted
    (the first stream to run out stops the run, so it is ``num_streams`` times the
    shortest stream)."""
    usable = max(0, collection_size - start_index)
    return (usable // num_streams) * num_streams


def next_unused_index(state: dict, start_index: int = 0) -> int:
    """First collection index after every position a run has consumed, from a
    checkpoint's ``seed_collection_state`` (interleaved assignment): stream
    ``i`` of ``n`` with cursor ``c`` consumed positions ``start + i + n*j`` for
    ``j < c``. Used to start both continuations of a replicate exactly where
    their shared parent's pretraining stopped. Cycling runs (passes > 0) have
    consumed their whole region and are rejected."""
    n = int(state["num_streams"])
    last = start_index - 1
    for i, stream in enumerate(state["streams"]):
        if int(stream.get("passes", 0)) > 0:
            raise SeedCollectionError("the parent run cycled through its seeds; no unused index follows it")
        cursor = int(stream["cursor"])
        if cursor > 0:
            last = max(last, start_index + i + n * (cursor - 1))
    return last + 1
