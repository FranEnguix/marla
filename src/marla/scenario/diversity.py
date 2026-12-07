"""Scenario diversity and randomization audit (``marla scenario audit``).

How much does a randomized NASimEmu scenario actually vary across seeds, and
can an agent learn host identities from addresses instead of from what it
observes? Every number here comes from real resets through
:class:`marla.environment.scenario_realization.ScenarioRealizer` -- the
generator MARLA trains and evaluates on, including the zero-target
regeneration -- never from re-sampling the YAML ourselves.

Per scenario and seed range this reports:

* **diversity** -- distinct realizations (full ground truth, and structure
  only: subnets, connectivity and target positions) and how their number grows with the number of seeds; host-count,
  target-count, OS and regeneration distributions.
* **per host position** (address ``host-<subnet>-<index>`` as the agent sees
  it, and the YAML *role* ``(source subnet, index)`` the address was drawn
  from): presence rate, P(OS), P(service), P(sensitive), and the entropy of
  the host's full configuration (OS, services, processes, sensitivity).
* **host-identity predictors** -- held-out accuracy of predicting a host's
  sensitivity / OS / full configuration from its address alone (per-address
  majority fitted on the even seeds, scored on the odd ones) against the
  same predictor without the address (global majority). A large lift means
  addresses identify hosts and a policy could memorize them. The same
  predictor keyed by YAML role shows how much the role itself determines
  (roles are hidden, but partly inferable from the visible topology).
* **reproducibility** -- the same seed realizes the same network when
  repeated, from a fresh realizer, after other seeds, after steps of another
  episode, and under a different ``PYTHONHASHSEED``.
* **seed streams** (:func:`seed_stream_overlap`) -- overlap of the episode-
  seed ranges MARLA derives for training runs, periodic evaluation and the
  held-out splits.

Ground truth is hidden simulator state used for offline analysis only; it is
never an observation.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from marla.environment.scenario_realization import ScenarioRealization, ScenarioRealizer
from marla.learning.rollout import ENV_SEED_STRIDE, EVAL_SEED_OFFSET, env_base_seed


def entropy_bits(counts: Iterable[int]) -> float:
    counts = [c for c in counts if c > 0]
    total = sum(counts)
    return -sum(c / total * math.log2(c / total) for c in counts) if total else 0.0


def host_configuration(host) -> tuple:
    """Everything sampled per host: OS, services, processes, sensitivity."""
    return (host.os, tuple(sorted(host.services)), tuple(sorted(host.processes)), bool(host.sensitive))


def role_of(realization: ScenarioRealization, host) -> tuple[int, int]:
    """The YAML subnet (source index) and in-subnet index a host was drawn as."""
    return realization.subnet(host.subnet_id).source_index, host.address[1]


@dataclass
class _PositionStats:
    present: int = 0
    os: Counter = None
    services: Counter = None
    processes: Counter = None
    exploits: Counter = None
    sensitive: int = 0
    configurations: Counter = None
    service_sets: Counter = None
    exploit_sets: Counter = None

    def __post_init__(self):
        for name in ("os", "services", "processes", "exploits", "configurations", "service_sets", "exploit_sets"):
            setattr(self, name, Counter())

    def add(self, host) -> None:
        self.present += 1
        self.os[host.os] += 1
        self.services.update(host.services)
        self.processes.update(host.processes)
        exploits = tuple(sorted(a.name for a in host.applicable_exploits))
        self.exploits.update(exploits)
        self.sensitive += bool(host.sensitive)
        self.configurations[host_configuration(host)] += 1
        self.service_sets[tuple(sorted(host.services))] += 1
        self.exploit_sets[exploits] += 1

    def to_dict(self, n_realizations: int, service_names: Sequence[str], os_names: Sequence[str],
                process_names: Sequence[str], exploit_names: Sequence[str]) -> dict:
        p = self.present
        top_service, top_count = self.services.most_common(1)[0] if self.services else (None, 0)
        return {
            "presence_rate": p / n_realizations,
            "p_sensitive": self.sensitive / p,
            "p_os": {o: self.os[o] / p for o in os_names},
            "p_service": {s: self.services[s] / p for s in service_names},
            "p_process": {x: self.processes[x] / p for x in process_names},
            # exploitability: the service is present AND the exploit's OS matches
            # (reachability, firewalls and access prerequisites are not included)
            "p_exploit_applicable": {e: self.exploits[e] / p for e in exploit_names},
            "most_frequent_service": top_service,
            "most_frequent_service_rate": top_count / p,
            "distinct_service_sets": len(self.service_sets),
            "service_set_entropy_bits": entropy_bits(self.service_sets.values()),
            "distinct_exploit_sets": len(self.exploit_sets),
            "exploit_set_entropy_bits": entropy_bits(self.exploit_sets.values()),
            "p_multiple_exploits": sum(c for k, c in self.exploit_sets.items() if len(k) >= 2) / p,
            "p_no_exploit": self.exploit_sets.get((), 0) / p,
            "configuration_entropy_bits": entropy_bits(self.configurations.values()),
            "distinct_configurations": len(self.configurations),
        }


def _majority_accuracy(train: list[tuple], test: list[tuple]) -> tuple[float, float]:
    """(accuracy with the key, accuracy without) of a majority-vote predictor.
    Items are (key, label); unseen keys fall back to the global majority."""
    if not test:
        return float("nan"), float("nan")
    by_key: dict = defaultdict(Counter)
    overall = Counter()
    for key, label in train:
        by_key[key][label] += 1
        overall[label] += 1
    global_label = overall.most_common(1)[0][0] if overall else None
    keyed = sum((by_key[k].most_common(1)[0][0] if by_key.get(k) else global_label) == y for k, y in test)
    unkeyed = sum(global_label == y for _, y in test)
    return keyed / len(test), unkeyed / len(test)


def _top_exploit_accuracy(train: list[tuple], test: list[tuple]) -> tuple[float, float]:
    """The evaluation-only memorization diagnostic: per key, always pick the
    exploit most often applicable in training; score the share of held-out
    hosts on which it is applicable. Items are (key, applicable exploit
    names). Returns (with key, without key)."""
    if not test:
        return float("nan"), float("nan")
    by_key: dict = defaultdict(Counter)
    overall = Counter()
    for key, names in train:
        by_key[key].update(names)
        overall.update(names)
    global_pick = overall.most_common(1)[0][0] if overall else None
    keyed = sum((by_key[k].most_common(1)[0][0] if by_key.get(k) else global_pick) in names for k, names in test)
    unkeyed = sum(global_pick in names for _, names in test)
    return keyed / len(test), unkeyed / len(test)


def growth_grid(n: int) -> list[int]:
    grid = sorted({min(n, round(10 ** (i / 8))) for i in range(0, int(8 * math.log10(max(n, 1))) + 1)} | {n})
    return [g for g in grid if g >= 1]


def audit_realizations(realizations: Sequence[ScenarioRealization]) -> dict:
    """Diversity, per-position statistics and identity predictors of a list of
    realizations of one scenario (in seed order)."""
    n = len(realizations)
    first = realizations[0]
    services, os_names = list(first.services), list(first.os_names)
    by_address: dict[str, _PositionStats] = defaultdict(_PositionStats)
    by_role: dict[str, _PositionStats] = defaultdict(_PositionStats)
    full, topology = [], []
    host_counts, target_counts, attempts, os_counts = Counter(), Counter(), Counter(), Counter()
    predictor_items: dict[str, list[tuple]] = {"sensitive": [], "os": [], "configuration": []}
    exploit_items: list[tuple] = []
    permutations = Counter()
    subnet_sizes: dict[int, Counter] = defaultdict(Counter)
    targets_by_regeneration = {"first_attempt": Counter(), "regenerated": Counter()}
    process_names, exploit_names = set(), set()
    for r in realizations:
        full.append(r.realization_fingerprint)
        topology.append(r.topology_fingerprint)
        host_counts[len(r.hosts)] += 1
        target_counts[len(r.sensitive_hosts)] += 1
        attempts[r.regeneration_attempt] += 1
        permutations[tuple(r.subnet_permutation)] += 1
        for subnet in r.subnets:
            subnet_sizes[subnet.source_index][subnet.size] += 1
        targets_by_regeneration["regenerated" if r.regeneration_attempt else "first_attempt"][len(r.sensitive_hosts)] += 1
        for h in r.hosts:
            process_names.update(h.processes)
            exploit_names.update(a.name for a in h.applicable_exploits)
            by_address[h.key].add(h)
            role = role_of(r, h)
            by_role[f"role-{role[0]}-{role[1]}"].add(h)
            os_counts[h.os] += 1
            for name, label in (("sensitive", bool(h.sensitive)), ("os", h.os),
                                ("configuration", host_configuration(h))):
                predictor_items[name].append((r.requested_seed, h.key, role, label))
            exploit_items.append((r.requested_seed, h.key, role, tuple(a.name for a in h.applicable_exploits)))
    growth = []
    seen_full, seen_topology = set(), set()
    grid = set(growth_grid(n))
    for i, (f, t) in enumerate(zip(full, topology), start=1):
        seen_full.add(f)
        seen_topology.add(t)
        if i in grid:
            growth.append({"seeds": i, "distinct_realizations": len(seen_full), "distinct_topologies": len(seen_topology)})
    predictors = {}
    for name, items in predictor_items.items():
        def split(index, parity):
            return [(item[index], item[3]) for item in items if item[0] % 2 == parity]
        with_address, without = _majority_accuracy(split(1, 0), split(1, 1))
        with_role, _ = _majority_accuracy(split(2, 0), split(2, 1))
        predictors[name] = {"accuracy_from_address": with_address, "accuracy_without_address": without,
                            "lift": with_address - without, "accuracy_from_role": with_role,
                            "test_hosts": len(split(1, 1))}
    train = [(i[1], i[3]) for i in exploit_items if i[0] % 2 == 0]
    test = [(i[1], i[3]) for i in exploit_items if i[0] % 2 == 1]
    with_address, without = _top_exploit_accuracy(train, test)
    with_role, _ = _top_exploit_accuracy([(i[2], i[3]) for i in exploit_items if i[0] % 2 == 0],
                                         [(i[2], i[3]) for i in exploit_items if i[0] % 2 == 1])
    predictors["most_common_exploit"] = {
        "accuracy_from_address": with_address, "accuracy_without_address": without, "lift": with_address - without,
        "accuracy_from_role": with_role, "test_hosts": len(test),
        "scoring": "share of held-out hosts on which the predicted exploit is applicable"}
    full_counts = Counter(full)
    return {
        "realizations": n,
        "seeds": [realizations[0].requested_seed, realizations[-1].requested_seed],
        "distinct_realizations": len(full_counts),
        "distinct_topologies": len(set(topology)),
        "max_realization_share": max(full_counts.values()) / n,
        "realization_entropy_bits": entropy_bits(full_counts.values()),
        "growth": growth,
        "host_count_distribution": {str(k): v / n for k, v in sorted(host_counts.items())},
        "target_count_distribution": {str(k): v / n for k, v in sorted(target_counts.items())},
        "regeneration_attempt_distribution": {str(k): v / n for k, v in sorted(attempts.items())},
        "subnet_permutation_distribution": {",".join(map(str, k)): v / n for k, v in sorted(permutations.items())},
        "os_share": {o: os_counts[o] / max(sum(os_counts.values()), 1) for o in os_names},
        "services": services,
        "os_names": os_names,
        "processes": sorted(process_names, key=str),
        "applicable_exploit_names": sorted(exploit_names),
        "subnet_size_distribution_by_role": {
            str(k): {str(size): c / n for size, c in sorted(v.items())} for k, v in sorted(subnet_sizes.items())},
        "target_count_by_regeneration": {
            k: {"realizations": sum(v.values()), **{str(t): c / max(sum(v.values()), 1) for t, c in sorted(v.items())}}
            for k, v in targets_by_regeneration.items()},
        "positions": {k: v.to_dict(n, services, os_names, sorted(process_names, key=str), sorted(exploit_names))
                      for k, v in sorted(by_address.items())},
        "roles": {k: v.to_dict(n, services, os_names, sorted(process_names, key=str), sorted(exploit_names))
                  for k, v in sorted(by_role.items())},
        "identity_predictors": predictors,
    }


def realize_all(path: str | Path, seeds: Iterable[int]) -> list[ScenarioRealization]:
    realizer = ScenarioRealizer(path)
    return [realizer.realize(s) for s in seeds]


def _fingerprints_subprocess(path: str | Path, seeds: Sequence[int], hash_seed: str) -> list[str]:
    code = ("import json,sys;from marla.scenario.diversity import realize_all;"
            "print(json.dumps([r.realization_fingerprint for r in realize_all(sys.argv[1], json.loads(sys.argv[2]))]))")
    env = {**os.environ, "PYTHONHASHSEED": hash_seed}
    out = subprocess.run([sys.executable, "-c", code, str(path), json.dumps(list(seeds))], env=env,
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def check_reproducibility(path: str | Path, seeds: Sequence[int], steps_between: int = 5,
                          hash_seeds: Sequence[str] = ("0", "12345")) -> dict:
    """Each check compares realization fingerprints of ``seeds`` with a
    reference pass (one realizer, seeds in order)."""
    reference = [r.realization_fingerprint for r in realize_all(path, seeds)]
    checks: dict[str, bool] = {}
    checks["repeat_same_realizer"] = [r.realization_fingerprint for r in realize_all(path, list(seeds))] == reference
    fresh = [ScenarioRealizer(path).realize(s).realization_fingerprint for s in seeds]
    checks["fresh_realizer_per_seed"] = fresh == reference
    reverse = [r.realization_fingerprint for r in realize_all(path, list(reversed(seeds)))]
    checks["reverse_order"] = list(reversed(reverse)) == reference
    a, b = ScenarioRealizer(path), ScenarioRealizer(path)
    interleaved = []
    for s in seeds:  # another stream resets in between
        b.realize(s + 1)
        interleaved.append(a.realize(s).realization_fingerprint)
    checks["interleaved_streams"] = interleaved == reference
    # Reset after playing part of another episode: the realizer resets its own
    # adapter, so step that adapter between realizations.
    stepped, rng = ScenarioRealizer(path), random.Random(0)
    after_steps = []
    for s in seeds:
        adapter = stepped._adapter
        state = adapter.reset(seed=s + 7)
        for _ in range(steps_between):
            legal = [x for x in adapter.legal_actions(state) if not x.is_finish]
            result = adapter.step(rng.choice(legal))
            if result.terminated or result.truncated:
                break
            state = result.state
        after_steps.append(stepped.realize(s).realization_fingerprint)
    checks["after_steps_of_another_episode"] = after_steps == reference
    # Python's string hashing must not influence generation.
    for hash_seed in hash_seeds:
        checks[f"pythonhashseed_{hash_seed}"] = _fingerprints_subprocess(path, seeds, hash_seed) == reference
    return {"seeds": list(seeds), "checks": checks, "all_passed": all(checks.values())}


def training_episode_seeds(training_seed: int, num_envs: int, episodes_per_env: int) -> list[int]:
    """The environment seeds a ``marla run`` with this seed draws, assuming
    ``episodes_per_env`` episodes per stream (see
    :func:`marla.learning.rollout.env_base_seed`)."""
    return [env_base_seed(training_seed, i) + k for i in range(num_envs) for k in range(episodes_per_env)]


def seed_stream_overlap(training_seeds: Sequence[int], num_envs: int, episodes_per_env: int,
                        splits: dict[str, tuple[int, int]], periodic_eval_episodes: int) -> dict:
    """Seed-level overlap between training runs and evaluation splits.

    ``splits``: name -> (first seed, count). Periodic evaluation uses
    ``EVAL_SEED_OFFSET + [0, periodic_eval_episodes)`` in every run.
    """
    streams = {f"train_seed_{s}": set(training_episode_seeds(s, num_envs, episodes_per_env)) for s in training_seeds}
    streams["periodic_eval"] = set(range(EVAL_SEED_OFFSET, EVAL_SEED_OFFSET + periodic_eval_episodes))
    for name, (start, count) in splits.items():
        streams[name] = set(range(start, start + count))
    names = list(streams)
    matrix = {a: {b: len(streams[a] & streams[b]) / len(streams[a]) for b in names} for a in names}
    return {"episodes_per_env": episodes_per_env, "num_envs": num_envs, "env_seed_stride": ENV_SEED_STRIDE,
            "sizes": {k: len(v) for k, v in streams.items()}, "overlap_fraction_of_row": matrix}


def realization_overlap(path: str | Path, seed_sets: dict[str, Sequence[int]]) -> dict:
    """Fraction of each set's realizations (by full fingerprint) that also
    occur in each other set -- overlap that disjoint seeds cannot rule out
    when a scenario has few distinct realizations."""
    realizer = ScenarioRealizer(path)
    cache: dict[int, str] = {}

    def fingerprint(seed: int) -> str:
        if seed not in cache:
            cache[seed] = realizer.realize(seed).realization_fingerprint
        return cache[seed]

    sets = {name: [fingerprint(s) for s in seeds] for name, seeds in seed_sets.items()}
    unique = {name: set(v) for name, v in sets.items()}
    return {
        "distinct": {name: len(v) for name, v in unique.items()},
        "fraction_of_row_episodes_seen_in_column": {
            a: {b: sum(f in unique[b] for f in sets[a]) / len(sets[a]) for b in sets if b != a} for a in sets
        },
    }
