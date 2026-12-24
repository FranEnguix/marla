"""Per-realization certification and seed pools for scenario benchmarks.

A randomized scenario family (``host_configurations: _random``) is a
distribution. :mod:`marla.scenario.solvability` proves properties of *every*
realization a file can produce; this module certifies *one* realization --
the exact network MARLA plays for a requested seed -- and builds frozen,
disjoint seed pools from certified realizations.

What a certificate establishes (:func:`certify_realization`)
-------------------------------------------------------------
For a requested seed, the realization is rebuilt with
:class:`marla.environment.scenario_realization.ScenarioRealizer` (MARLA's own
``NasimEmuAdapter.reset``, including the zero-target regeneration and the
per-episode subnet permutation). It is accepted only if all of these hold:

1. **Family rules**: the number of sensitive targets lies in the family's
   range and every designated target-bearing subnet (by YAML label) holds at
   least one target.
2. **Static solvability** of the realized network: the existing checker's
   concrete path (:func:`marla.scenario.solvability.check_solvability` on
   :func:`marla.scenario.spec.spec_from_nasim_scenario` of the realized
   NASimEmu scenario) returns ``PROVEN_SOLVABLE`` -- every target's subnet
   is reachable through firewall-permitted exploits and every target is
   rootable.
3. **A completion witness replays successfully**: an action sequence built
   from ground truth (:func:`plan_witness`) is executed, action by action,
   through a fresh ``NasimEmuAdapter`` reset with the same seed, using
   MARLA's own legal-action IDs. Every action must be legal when taken and
   report success, and afterwards every target must have ROOT access.
4. **Horizon**: the witness plus FINISH fits in the family's episode limit.

(2) and (3) are independent: (2) is a reachability argument over the static
network, (3) executes real simulator transitions (discovery, reachability,
firewall checks, privilege escalation). A disagreement is reported, never
resolved silently.

What it does *not* establish: that a learning agent, which must discover
the network through scans, will succeed -- the witness knows which hosts to
attack. Two witness lengths are reported: ``oracle_length`` (exploits,
privilege escalations and the subnet scans that discovery requires) and
``informed_length`` (additionally a service scan before every exploit and a
process scan before every privilege escalation -- what an agent needs that
already knows *which* host to attack). The horizon check uses
``informed_length``. Exploit/privesc success is stochastic in NASimEmu in
general; the replay draws from NASimEmu's own RNG, so for a family with
probabilities below 1.0 the certificate would only show one successful
trajectory -- the IJCAI families use 1.0 everywhere, so the replay is exact.

Ground truth is used offline only; nothing here is ever given to a policy
or to the Plan Maker.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from marla.environment.actions import host_target_key
from marla.environment.nasimemu_adapter import NasimEmuAdapter
from marla.environment.scenario_realization import ScenarioRealization, ScenarioRealizer
from marla.scenario.models import SolvabilityStatus
from marla.scenario.solvability import check_solvability
from marla.scenario.spec import spec_from_nasim_scenario

CERTIFICATE_VERSION = 1
_SCAN_ACTIONS = 4  # service, OS, subnet and process scan per host (marla.environment.actions)


@dataclass(frozen=True)
class FamilyRules:
    """Acceptance rules of one scenario family (see the registry YAML)."""

    name: str
    scenario: Path
    horizon: int
    target_count: tuple[int, int]
    target_bearing_labels: tuple[str, ...]


@dataclass(frozen=True)
class SeedLayout:
    """Where each split draws its candidate (requested) seeds from."""

    train_base: int
    train_stream_stride: int
    train_streams: int
    validation_base: int
    test_base: int

    def start(self, split: str, stream: int = 0) -> int:
        if split == "train":
            if not 0 <= stream < self.train_streams:
                raise ValueError(f"training stream must be in [0, {self.train_streams}), got {stream}")
            return self.train_base + stream * self.train_stream_stride
        if stream != 0:
            raise ValueError(f"only the training split has streams (got {split} stream {stream})")
        if split == "validation":
            return self.validation_base
        if split == "test":
            return self.test_base
        raise ValueError(f"unknown split {split!r}")


@dataclass(frozen=True)
class BenchmarkFamily:
    rules: FamilyRules
    seeds: SeedLayout
    pool_sizes: dict[str, int]


def load_benchmark_registry(path: str | Path) -> dict[str, BenchmarkFamily]:
    """Read a benchmark registry YAML (e.g. ``marla/scenarios/benchmark/benchmark.yaml``).
    Scenario paths are resolved relative to the registry file."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    families = {}
    for name, fam in raw["families"].items():
        lo, hi = fam["target_count"]
        rules = FamilyRules(
            name=name,
            scenario=(path.parent / fam["scenario"]).resolve(),
            horizon=int(fam["horizon"]),
            target_count=(int(lo), int(hi)),
            target_bearing_labels=tuple(fam["target_bearing_subnets"]),
        )
        s = fam["seeds"]
        layout = SeedLayout(
            train_base=int(s["train_base"]), train_stream_stride=int(s["train_stream_stride"]),
            train_streams=int(s["train_streams"]), validation_base=int(s["validation_base"]),
            test_base=int(s["test_base"]),
        )
        families[name] = BenchmarkFamily(rules, layout, {k: int(v) for k, v in raw["pool_sizes"].items()})
    return families


# --- fingerprints -------------------------------------------------------------


def canonical_fingerprint(realization: ScenarioRealization) -> str:
    """Hash of a realization up to relabeling: subnets are keyed by their
    YAML index (so the per-episode subnet-ID permutation is factored out)
    and hosts within a subnet are an unordered multiset of configurations
    (so host-index permutations are factored out). Two realizations with
    the same canonical fingerprint are the same network for an agent up to
    renaming. It does not detect equivalences under automorphisms of the
    YAML topology itself (e.g. two structurally symmetric branches swapped)."""
    to_source = {s.subnet_id: s.source_index for s in realization.subnets}
    to_source[0] = 0
    subnets = [{"source": s.source_index, "size": s.size} for s in realization.subnets]
    links = sorted(
        (min(to_source[c.a], to_source[c.b]), max(to_source[c.a], to_source[c.b]),
         tuple(c.services_a_to_b) if to_source[c.a] < to_source[c.b] else tuple(c.services_b_to_a),
         tuple(c.services_b_to_a) if to_source[c.a] < to_source[c.b] else tuple(c.services_a_to_b))
        for c in realization.connections
    )
    hosts: dict[int, list] = {}
    for h in realization.hosts:
        hosts.setdefault(to_source[h.subnet_id], []).append(
            [h.os, list(h.services), list(h.processes), h.sensitive, h.value]
        )
    payload = {"subnets": subnets, "links": [list(x) for x in links],
               "hosts": {str(k): sorted(v, key=json.dumps) for k, v in sorted(hosts.items())}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


# --- witness ------------------------------------------------------------------


@dataclass
class Witness:
    actions: list[str]
    kinds: list[str]  # "exploit" | "privesc" | "subnet_scan" | "service_scan" | "process_scan"
    pivot_parent: dict[int, int]  # realized subnet -> realized parent subnet (0 = entry from the internet)
    pivot_depth: dict[int, int]  # realized subnet -> firewall-aware pivot depth along the witness tree

    @property
    def informed_length(self) -> int:
        return len(self.actions)

    @property
    def oracle_length(self) -> int:
        return sum(1 for k in self.kinds if k in ("exploit", "privesc", "subnet_scan"))


def _permitted(realization: ScenarioRealization) -> dict[tuple[int, int], frozenset[str]]:
    out = {}
    for c in realization.connections:
        if c.a_to_b:
            out[(c.a, c.b)] = frozenset(c.services_a_to_b)
        if c.b_to_a:
            out[(c.b, c.a)] = frozenset(c.services_b_to_a)
    return out


def _exploit_options(host, exploit_service: dict[str, str]) -> list[tuple[str, str, str]]:
    """(exploit, service, access) applicable to the host, ROOT-granting first, then by name."""
    opts = [(a.name, exploit_service[a.name], a.access) for a in host.applicable_exploits]
    return sorted(opts, key=lambda o: (o[2] != "root", o[0]))


def feasible_pivot_graph(realization: ScenarioRealization, exploit_service: dict[str, str]) -> dict[tuple[int, int], list]:
    """Directed subnet edges ``p -> q`` (realized IDs) along which some host of
    ``q`` can be exploited from ``p`` with a firewall-permitted service, with the
    candidate (host, exploit) pairs; ``0 -> q`` for internet-facing subnets."""
    permitted = _permitted(realization)
    by_subnet: dict[int, list] = {}
    for h in realization.hosts:
        by_subnet.setdefault(h.subnet_id, []).append(h)
    edges: dict[tuple[int, int], list] = {}
    for s in realization.subnets:
        q = s.subnet_id
        sources = [0] if s.internet_facing else []
        sources += [p for (p, d) in permitted if d == q and p != 0]
        for p in sources:
            options = []
            for h in sorted(by_subnet.get(q, []), key=lambda h: (not h.sensitive, h.address)):
                for name, service, access in _exploit_options(h, exploit_service):
                    if p == 0 or service in permitted[(p, q)]:
                        options.append((h, name, access))
            if options:
                edges[(p, q)] = options
    return edges


def plan_witness(realization: ScenarioRealization, exploit_service: dict[str, str]) -> Witness | None:
    """Build a completion witness from ground truth, or ``None`` if some target
    subnet cannot be reached through firewall-permitted exploits.

    Pivot tree: breadth-first over subnets from the internet along
    :func:`feasible_pivot_graph` (ties broken by realized subnet ID); only the
    subnets on tree paths to target subnets are entered. Per entered subnet:
    exploit one pivot host (a sensitive host when one is exploitable from the
    parent, ROOT-granting exploits first), then -- if a child on the tree
    needs its hosts discovered -- a subnet scan from it. In a target subnet
    every remaining target is exploited (traffic inside a subnet is never
    firewalled once a host there is compromised) and escalated to ROOT with
    an applicable privilege escalation when the exploit gave USER."""
    edges = feasible_pivot_graph(realization, exploit_service)
    parent: dict[int, int] = {}
    choice: dict[int, tuple] = {}
    depth: dict[int, int] = {0: 0}
    queue = deque([0])
    while queue:
        p = queue.popleft()
        for (src, q), options in sorted(edges.items(), key=lambda kv: kv[0][1]):
            if src != p or q in depth:
                continue
            depth[q] = depth[p] + 1
            parent[q] = p
            choice[q] = options[0]
            queue.append(q)

    target_subnets = sorted({h.subnet_id for h in realization.sensitive_hosts})
    if any(t not in depth for t in target_subnets):
        return None
    needed: set[int] = set()
    for t in target_subnets:
        cur = t
        while cur != 0:
            needed.add(cur)
            cur = parent[cur]
    children = {q: [c for c in needed if parent[c] == q] for q in needed}

    actions: list[str] = []
    kinds: list[str] = []

    def add(action_id: str, kind: str) -> None:
        actions.append(action_id)
        kinds.append(kind)

    root: set[tuple[int, int]] = set()
    for q in sorted(needed, key=lambda s: (depth[s], s)):
        host, exploit, access = choice[q]
        key = host_target_key(*host.address)
        add(f"service-scan:{key}", "service_scan")
        add(f"exploit:{key}:{exploit}", "exploit")
        if access == "root":
            root.add(host.address)
        if children[q]:
            add(f"subnet-scan:{key}", "subnet_scan")
    for t in realization.sensitive_hosts:
        if t.address in root:
            continue
        pivot = choice[t.subnet_id][0]
        key = host_target_key(*t.address)
        if t.address != pivot.address:
            name, _service, access = _exploit_options(t, exploit_service)[0]
            add(f"service-scan:{key}", "service_scan")
            add(f"exploit:{key}:{name}", "exploit")
        else:
            access = choice[t.subnet_id][2]
        if access != "root":
            privescs = sorted(a.name for a in t.applicable_privescs if a.access == "root")
            if not privescs:
                return None
            add(f"process-scan:{key}", "process_scan")
            add(f"privilege-escalation:{key}:{privescs[0]}", "privesc")
    return Witness(actions, kinds, {q: parent[q] for q in needed}, {q: depth[q] for q in needed})


@dataclass
class ReplayResult:
    ok: bool
    steps: int
    reason: str | None
    finish_successful: bool
    initial_legal_actions: int
    realization_seed: int


def replay_witness(adapter: NasimEmuAdapter, seed: int, witness: Witness, horizon: int,
                   expected_realization_seed: int) -> ReplayResult:
    """Execute ``witness`` through ``adapter`` (a :class:`NasimEmuAdapter` of
    the same scenario, independent of the one that realized it) reset with
    ``seed``; every action must be legal and succeed, the episode must not be
    truncated at ``horizon``, and FINISH must then be a successful termination."""
    state = adapter.reset(seed=seed)
    initial = len(adapter.legal_actions(state))
    if adapter.realization_seed != expected_realization_seed:
        return ReplayResult(False, 0, f"realization seed {adapter.realization_seed} != {expected_realization_seed}",
                            False, initial, int(adapter.realization_seed))
    for i, action_id in enumerate(witness.actions):
        legal = {a.action_id: a for a in adapter.legal_actions(state)}
        if action_id not in legal:
            return ReplayResult(False, i, f"step {i}: {action_id} not legal", False, initial, adapter.realization_seed)
        result = adapter.step(legal[action_id])
        if not result.info.get("success", False):
            return ReplayResult(False, i + 1, f"step {i}: {action_id} did not succeed ({result.info})", False,
                                initial, adapter.realization_seed)
        if result.truncated or i + 1 >= horizon:
            return ReplayResult(False, i + 1, f"truncated at step {i + 1} (horizon {horizon})", False, initial,
                                adapter.realization_seed)
        state = result.state
    if not adapter.objective_satisfied():
        return ReplayResult(False, len(witness.actions), "objective not satisfied after the witness", False, initial,
                            adapter.realization_seed)
    finish = next(a for a in adapter.legal_actions(state) if a.is_finish)
    done = adapter.step(finish)
    ok = bool(done.terminated and done.info.get("objective_satisfied"))
    return ReplayResult(ok, len(witness.actions) + 1, None if ok else f"FINISH not successful ({done.info})", ok,
                        initial, adapter.realization_seed)


# --- structural metrics -------------------------------------------------------


def _hops_from_internet(realization: ScenarioRealization) -> dict[int, int]:
    adj: dict[int, set[int]] = {}
    for c in realization.connections:
        if c.a_to_b:
            adj.setdefault(c.a, set()).add(c.b)
        if c.b_to_a:
            adj.setdefault(c.b, set()).add(c.a)
    dist = {0: 0}
    queue = deque([0])
    while queue:
        u = queue.popleft()
        for v in sorted(adj.get(u, ())):
            if v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def _reachable_targets(edges: dict, removed: int | None, targets: set[int]) -> bool:
    seen = {0}
    queue = deque([0])
    while queue:
        u = queue.popleft()
        for (p, q) in edges:
            if p == u and q not in seen and q != removed:
                seen.add(q)
                queue.append(q)
    return targets <= seen


def structural_metrics(realization: ScenarioRealization, exploit_service: dict[str, str],
                       witness: Witness | None, n_exploits: int, n_privescs: int) -> dict:
    """Structural complexity of one realization (offline ground truth)."""
    subnets = realization.subnets
    hosts = realization.hosts
    targets = realization.sensitive_hosts
    target_subnets = {h.subnet_id for h in targets}
    hops = _hops_from_internet(realization)
    degree: dict[int, int] = {}
    for c in realization.connections:
        if 0 in (c.a, c.b):
            continue
        degree[c.a] = degree.get(c.a, 0) + 1
        degree[c.b] = degree.get(c.b, 0) + 1
    exploitable = set(exploit_service.values())
    permitted = _permitted(realization)
    inner = [(p, q) for (p, q) in permitted if p != 0 and q != 0]
    blocked = sum(len(exploitable - set(permitted[e])) for e in inner)
    edges = feasible_pivot_graph(realization, exploit_service)
    necessary = [
        s.subnet_id for s in subnets
        if s.subnet_id not in target_subnets and not _reachable_targets(edges, s.subnet_id, target_subnets)
    ]
    # hosts of non-public subnets that cannot be pivoted into from every topological upstream neighbour
    blocked_hosts = 0
    restricted_hosts = 0
    for h in hosts:
        sub = realization.subnet(h.subnet_id)
        if sub.internet_facing:
            continue
        services = {exploit_service[a.name] for a in h.applicable_exploits}
        sources = [p for (p, q) in inner if q == h.subnet_id]
        ok_from = [p for p in sources if services & set(permitted[(p, h.subnet_id)])]
        restricted_hosts += len(ok_from) < len(sources)
        blocked_hosts += not ok_from
    per_host_actions = _SCAN_ACTIONS + n_exploits + n_privescs
    return {
        "subnets": len(subnets),
        "hosts": len(hosts),
        "targets": len(targets),
        "target_bearing_subnets": len(target_subnets),
        "non_target_subnets": len(subnets) - len(target_subnets),
        "internet_facing_subnets": sum(1 for s in subnets if s.internet_facing),
        "hidden_subnets_initially": sum(1 for s in subnets if not s.internet_facing),
        "hidden_hosts_initially": sum(1 for h in hosts if not realization.subnet(h.subnet_id).internet_facing),
        "max_target_depth": max(hops[t] for t in target_subnets),
        "max_subnet_depth": max(hops[s.subnet_id] for s in subnets),
        "max_target_pivot_depth": max(witness.pivot_depth[t] for t in target_subnets) if witness else None,
        "subnet_links": sum(1 for c in realization.connections if 0 not in (c.a, c.b)),
        "mean_subnet_degree": sum(degree.values()) / len(subnets),
        "dead_end_subnets": sum(1 for s in subnets if degree.get(s.subnet_id, 0) == 1 and s.subnet_id not in target_subnets
                                and not s.internet_facing),
        "restricted_directed_links": sum(1 for e in inner if exploitable - set(permitted[e])),
        "directed_links": len(inner),
        "blocked_link_service_fraction": blocked / (len(inner) * len(exploitable)) if inner else 0.0,
        "hosts_restricted_from_some_upstream": restricted_hosts,
        "hosts_unexploitable_from_any_upstream": blocked_hosts,
        "necessary_transit_subnets": len(necessary),
        "candidate_actions_initial": None,  # filled by certify_realization from the real adapter
        "candidate_actions_all_discovered": len(hosts) * per_host_actions + 1,
        "witness_oracle_length": witness.oracle_length if witness else None,
        "witness_informed_length": witness.informed_length if witness else None,
    }


# --- certification ------------------------------------------------------------


@dataclass
class RealizationCertificate:
    family: str
    requested_seed: int
    realization_seed: int
    regeneration_attempt: int
    accepted: bool
    reasons: list[str]
    static_status: str | None
    witness_replayed: bool
    exact_fingerprint: str
    canonical_fingerprint: str
    metrics: dict
    witness: list[str] = field(default_factory=list)
    certificate_version: int = CERTIFICATE_VERSION

    def row(self) -> dict:
        m = self.metrics
        return {
            "family": self.family, "requested_seed": self.requested_seed, "realization_seed": self.realization_seed,
            "regeneration_attempt": self.regeneration_attempt, "accepted": self.accepted,
            "reasons": ";".join(self.reasons), "static_status": self.static_status,
            "witness_replayed": self.witness_replayed, "exact_fingerprint": self.exact_fingerprint,
            "canonical_fingerprint": self.canonical_fingerprint, **m,
        }


class Certifier:
    """Certifies realizations of one family; reuses one realizer."""

    def __init__(self, rules: FamilyRules) -> None:
        self.rules = rules
        self.realizer = ScenarioRealizer(rules.scenario)
        raw = yaml.safe_load(Path(rules.scenario).read_text(encoding="utf-8"))
        self.raw_content = Path(rules.scenario).read_text(encoding="utf-8")
        self.exploit_service = {name: e["service"] for name, e in raw["exploits"].items()}
        self.n_exploits = len(raw["exploits"])
        self.n_privescs = len(raw["privilege_escalation"])
        # Separate adapter for replays; its own episode limit is irrelevant (replay_witness enforces the horizon).
        self.replay_adapter = NasimEmuAdapter(str(rules.scenario), max_episode_steps=10 * rules.horizon + 100)
        labels = set((raw.get("subnet_labels") or {}).values())
        missing = set(rules.target_bearing_labels) - labels
        if missing:
            raise ValueError(f"{rules.name}: target-bearing subnet labels {sorted(missing)} not in the scenario")

    def certify(self, seed: int, keep_witness: bool = False) -> RealizationCertificate:
        z = self.realizer.realize(seed)
        reasons: list[str] = []
        lo, hi = self.rules.target_count
        n_targets = len(z.sensitive_hosts)
        if not lo <= n_targets <= hi:
            reasons.append(f"target_count={n_targets} not in [{lo},{hi}]")
        per_label = {s.label: sum(1 for h in z.hosts_in(s.subnet_id) if h.sensitive) for s in z.subnets}
        empty = [label for label in self.rules.target_bearing_labels if per_label.get(label, 0) == 0]
        if empty:
            reasons.append("no_target_in=" + ",".join(empty))

        env = self.realizer._adapter._env.env  # the network just realized (offline ground truth)
        spec = spec_from_nasim_scenario(env.scenario, Path(self.rules.scenario), self.raw_content, format="v2")
        static = check_solvability(spec)
        if static.status != SolvabilityStatus.PROVEN_SOLVABLE:
            reasons.append(f"static_check={static.status.value}")

        witness = plan_witness(z, self.exploit_service)
        replayed = False
        initial_actions = None
        if witness is None:
            reasons.append("no_witness")
        else:
            if witness.informed_length + 1 > self.rules.horizon:
                reasons.append(f"witness_length={witness.informed_length + 1} > horizon={self.rules.horizon}")
            # replayed even when over the horizon (diagnostic); the horizon itself is checked above
            replay = replay_witness(self.replay_adapter, seed, witness, max(self.rules.horizon, witness.informed_length + 2),
                                    z.realization_seed)
            replayed = replay.ok
            initial_actions = replay.initial_legal_actions
            if not replay.ok:
                reasons.append(f"replay_failed: {replay.reason}")
        if (static.status == SolvabilityStatus.PROVEN_SOLVABLE) != (witness is not None and replayed):
            reasons.append("static_check_and_witness_disagree")
        metrics = structural_metrics(z, self.exploit_service, witness, self.n_exploits, self.n_privescs)
        metrics["candidate_actions_initial"] = initial_actions
        return RealizationCertificate(
            family=self.rules.name, requested_seed=z.requested_seed, realization_seed=z.realization_seed,
            regeneration_attempt=z.regeneration_attempt, accepted=not reasons, reasons=reasons,
            static_status=static.status.value, witness_replayed=replayed,
            exact_fingerprint=z.realization_fingerprint, canonical_fingerprint=canonical_fingerprint(z),
            metrics=metrics, witness=list(witness.actions) if (witness and keep_witness) else [],
        )


def scan_pool(certifier: Certifier, start_seed: int, count: int, max_candidates: int,
              exclude_canonical: Iterable[str] = ()) -> Iterator[tuple[RealizationCertificate, bool]]:
    """Certify consecutive candidate seeds from ``start_seed`` and yield every
    certificate with a flag: whether it is admitted to the pool. A seed is
    admitted iff it is accepted and its canonical fingerprint is neither in
    ``exclude_canonical`` (e.g. realizations of the frozen evaluation splits)
    nor already admitted. Stops after ``count`` admissions or
    ``max_candidates`` candidates."""
    excluded = {f[:FINGERPRINT_PREFIX] for f in exclude_canonical}  # committed lists keep only a prefix
    admitted = 0
    for seed in range(start_seed, start_seed + max_candidates):
        cert = certifier.certify(seed)
        key = cert.canonical_fingerprint[:FINGERPRINT_PREFIX]
        ok = cert.accepted and key not in excluded
        if cert.accepted and not ok:
            cert.reasons.append("duplicate_canonical_realization")
        if ok:
            excluded.add(key)
            admitted += 1
        yield cert, ok
        if admitted >= count:
            return


SEED_LIST_FIELDS = ("index", "split", "stream", "requested_seed", "realization_seed", "regeneration_attempt",
                    "exact_fingerprint", "canonical_fingerprint", "subnets", "hosts", "targets",
                    "witness_informed_length")
FINGERPRINT_PREFIX = 16  # hex digits kept in committed seed lists (64 bits; full hashes live in the study directory)


def build_pool(family: BenchmarkFamily, split: str, count: int, stream: int = 0, start_seed: int | None = None,
               exclude_canonical: Iterable[str] = (), max_candidates: int | None = None,
               progress=None) -> tuple[list[RealizationCertificate], list[RealizationCertificate]]:
    """Admit ``count`` certified realizations for one split (and training
    stream), scanning consecutive candidate seeds from ``start_seed`` (default:
    the split's base in the registry). Returns ``(admitted, every certificate
    scanned)``. Deterministic: the same arguments always give the same pool."""
    certifier = Certifier(family.rules)
    start = family.seeds.start(split, stream) if start_seed is None else start_seed
    limit = max_candidates if max_candidates is not None else 50 * count + 1000
    admitted, scanned = [], []
    for cert, ok in scan_pool(certifier, start, count, limit, exclude_canonical):
        scanned.append(cert)
        if ok:
            admitted.append(cert)
        if progress is not None and len(scanned) % 200 == 0:
            progress(f"{family.rules.name} {split}/{stream}: {len(admitted)}/{count} admitted, {len(scanned)} scanned")
    if len(admitted) < count:
        raise RuntimeError(f"{family.rules.name} {split}/{stream}: only {len(admitted)}/{count} admitted "
                           f"in {limit} candidates from {start}")
    return admitted, scanned


def write_seed_list(path: str | Path, certificates: list[RealizationCertificate], split: str,
                    streams: list[int] | None = None, full_fingerprints: bool = False, first_index: int = 0,
                    append: bool = False) -> None:
    """Seed list: one admitted realization per row, in pool order. Committed
    lists keep :data:`FINGERPRINT_PREFIX` hex digits of each fingerprint."""
    path = Path(path)
    cut = None if full_fingerprints else FINGERPRINT_PREFIX
    with path.open("a" if append else "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SEED_LIST_FIELDS)
        if not append:
            writer.writeheader()
        for i, c in enumerate(certificates):
            row = c.row()
            writer.writerow({
                "index": first_index + i, "split": split, "stream": streams[i] if streams else 0,
                **{k: row[k] for k in SEED_LIST_FIELDS if k not in ("index", "split", "stream")},
                "exact_fingerprint": row["exact_fingerprint"][:cut], "canonical_fingerprint": row["canonical_fingerprint"][:cut],
            })


def certificate_rows(certificates: list[RealizationCertificate], split: str, stream: int,
                     full_fingerprints: bool = False) -> list[dict]:
    """Seed-list rows (without a meaningful ``index``) of ``certificates`` on one stream."""
    cut = None if full_fingerprints else FINGERPRINT_PREFIX
    out = []
    for c in certificates:
        row = c.row()
        out.append({
            "index": -1, "split": split, "stream": stream,
            **{k: row[k] for k in SEED_LIST_FIELDS if k not in ("index", "split", "stream")},
            "exact_fingerprint": row["exact_fingerprint"][:cut], "canonical_fingerprint": row["canonical_fingerprint"][:cut],
        })
    return out


def merge_train_rows(rows: list[dict], new_rows: list[dict], stream: int) -> list[dict]:
    """The training list with ``new_rows`` appended at the END of ``stream``'s block.

    Streams stay contiguous and ascending (what
    :func:`marla.scenarios.seed_collection.validate_collections` requires) and
    the ``index`` column is renumbered ``0..n-1``. Every existing row keeps its
    position *inside its stream* -- the only position a run uses, since
    training configs restrict the collection to one stream -- so no seed a run
    has consumed, and no continuation offset, moves. Appending to the end of the
    file instead (the pre-2026-12-24 behaviour) produced a list the loader
    rejects (stream order not ascending)."""
    if any(int(r["stream"]) != stream for r in new_rows):
        raise ValueError("every new row must belong to the extended stream")
    old_stream = [r for r in rows if int(r["stream"]) == stream]
    if old_stream and new_rows and int(new_rows[0]["requested_seed"]) <= max(int(r["requested_seed"]) for r in old_stream):
        raise ValueError("new requested seeds must continue the stream after its last listed seed")
    streams = sorted({int(r["stream"]) for r in rows} | {stream})
    merged = []
    for s in streams:
        merged.extend(r for r in rows if int(r["stream"]) == s)
        if s == stream:
            merged.extend(new_rows)
    out = []
    for i, r in enumerate(merged):
        r = dict(r)
        r["index"] = i
        out.append(r)
    return out


def write_seed_rows(path: str | Path, rows: list[dict]) -> None:
    """Write already-formed seed-list rows (header + rows, :data:`SEED_LIST_FIELDS` order)."""
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SEED_LIST_FIELDS)
        writer.writeheader()
        writer.writerows({k: r[k] for k in SEED_LIST_FIELDS} for r in rows)


def read_seed_list(path: str | Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def verify_seed_list(family: BenchmarkFamily, rows: list[dict], recertify: bool = False) -> list[str]:
    """Reproduce every listed realization through MARLA's reset pipeline and
    compare its fingerprints (prefix match) and seeds with the list; with
    ``recertify`` also re-run the full certificate. Returns problems (empty = OK)."""
    certifier = Certifier(family.rules)
    problems = []
    for row in rows:
        seed = int(row["requested_seed"])
        if recertify:
            cert = certifier.certify(seed)
            exact, canonical, rseed = cert.exact_fingerprint, cert.canonical_fingerprint, cert.realization_seed
            if not cert.accepted:
                problems.append(f"seed {seed}: no longer accepted: {cert.reasons}")
        else:
            z = certifier.realizer.realize(seed)
            exact, canonical, rseed = z.realization_fingerprint, canonical_fingerprint(z), z.realization_seed
        if not exact.startswith(row["exact_fingerprint"]) or not canonical.startswith(row["canonical_fingerprint"]):
            problems.append(f"seed {seed}: fingerprint mismatch")
        if rseed != int(row["realization_seed"]):
            problems.append(f"seed {seed}: realization seed {rseed} != {row['realization_seed']}")
    return problems
