"""Computational cost estimator for the IJCAI campaign (planning only).

Every estimate is an explicit formula of *historical measurements* (passed
in as :class:`Measurements`, extracted from existing records by the study
scripts) and *planning assumptions* (:class:`Scenario`: optimistic, central,
conservative). Nothing is benchmarked here. Each output row carries a
``basis`` label: ``measured`` (a recorded value used as-is), ``interpolated``
(inside the measured range), ``extrapolated`` (outside it) or ``unknown``.

Units: CPU-hours = single-core process hours (MARLA training is one process,
~100 % of one core); GPU-hours = *allocation* hours of one GPU held by a job
(not utilization); wall-clock hours = elapsed time of a job.

Core formulas (per job, difficulty ``d``, scenario ``s``):

* episode length ``L = clip(f_s * W_d, W_d, H_d)`` with ``W_d`` the mean
  certified witness length and ``H_d`` the horizon (unknown for learned
  policies on the new benchmark -- an assumption, not a measurement);
* consulted candidates ``K = A * h_s`` with ``A`` actions per host (scans +
  exploits + privilege escalations) and ``h_s`` hosts in the consulted subnet;
* consultation latency ``lat(K) = a + b K`` seconds (static KV cache; fitted
  on Stage-7 uncached consultations, ``K <= 55``) times a dynamic-cache factor
  when ``tokens(K) > max_cache_len`` and the scenario assumes no cache
  increase; ``tokens(K) = in0 + in1 K + out1 K``;
* CPU time per environment step ``c * scale_d`` with the Stage-7 measured
  ``c`` and a size scale ``scale_d`` (hosts and actions per host relative to
  the Stage-7 scenario; exponent per scenario);
* assisted training: ``GPU-h = steps * q * lat / 3600 + steps * c * scale / 3600``
  (the GPU is held for the whole job), validated against Stage 7;
* LLM evaluation: unrestricted ``episodes * L * q * lat``; constrained
  ``episodes * min(L q lat, allowance + lat / 2)`` (admission while the
  allowance remains, the last admitted request may overshoot);
* model loading ``load_s`` per GPU job; failure contingency as a fraction.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Measurements:
    # Stage-7 (two-subnet scenario, Qwen3.8-27B FP8, static KV cache 8192)
    latency_intercept_s: float = 0.566
    latency_per_candidate_s: float = 0.574
    latency_measured_max_k: int = 55
    input_tokens_base: float = 1746.0
    input_tokens_per_candidate: float = 60.3
    output_tokens_per_candidate: float = 20.5
    static_cache_tokens: int = 8192
    dynamic_over_static_latency: float = 4.5     # model benchmark, 27B FP8: 59.8 s / 13.3 s
    model_load_s: float = 86.0
    cpu_seconds_per_step: float = 0.039          # independent PPO, 65,536-step pretraining (eval excluded)
    collection_seconds_per_step: float = 0.008
    stage7_hosts_mean: float = 8.0
    stage7_actions_per_host: int = 11
    stage7_learned_query_rate_stochastic: float = 0.57
    stage7_query_rate_greedy: float = 1.0
    bytes_per_decision_row: float = 940.0
    bytes_per_training_decision_row: float = 715.0
    bytes_per_checkpoint: float = 3.4e6
    bytes_per_cache_entry: float = 1750.0
    run_overhead_bytes: float = 2.0e6


@dataclass(frozen=True)
class Scenario:
    name: str
    episode_length_factor: float     # L = factor * witness (clipped to [witness, horizon]); inf -> horizon
    hosts_in_consulted_subnet: str   # "min" | "mean" | "max"
    query_rate_stochastic: float
    query_rate_greedy: float
    cpu_scale_exponent: float
    cpu_scale_multiplier: float
    assume_cache_increase: bool      # max_cache_len raised so long requests stay on the static cache
    load_s: float
    contingency: float


SCENARIOS = {
    "optimistic": Scenario("optimistic", 1.25, "min", 0.50, 1.0, 0.5, 1.0, True, 60.0, 0.10),
    "central": Scenario("central", 2.0, "mean", 0.57, 1.0, 1.0, 1.0, True, 86.0, 0.15),
    "conservative": Scenario("conservative", 3.0, "max", 0.65, 1.0, 1.0, 1.5, True, 293.0, 0.25),
}
# Separate risk, not folded into "conservative": max_cache_len stays 8192, so
# requests above it fall back to the dynamic KV cache (x4.5 latency, offline benchmark).
CACHE_OVERFLOW_RISK = Scenario("conservative_cache_overflow", 3.0, "max", 0.65, 1.0, 1.0, 1.5, False, 293.0, 0.25)
TIMEOUT_WORST_CASE = Scenario("timeout_worst_case", math.inf, "max", 0.65, 1.0, 1.0, 1.5, False, 293.0, 0.25)


@dataclass(frozen=True)
class Difficulty:
    name: str
    horizon: int
    witness_mean: float
    subnet_host_ranges: tuple[tuple[int, int], ...]
    actions_per_host: int
    hosts_mean: float

    def consulted_hosts(self, which: str) -> float:
        if which == "min":
            return float(min(lo for lo, _ in self.subnet_host_ranges))
        if which == "max":
            return float(max(hi for _, hi in self.subnet_host_ranges))
        return sum((lo + hi) / 2 for lo, hi in self.subnet_host_ranges) / len(self.subnet_host_ranges)


@dataclass
class Estimator:
    measurements: Measurements = field(default_factory=Measurements)

    # -- primitives -------------------------------------------------------
    def episode_length(self, d: Difficulty, s: Scenario) -> float:
        return float(min(max(s.episode_length_factor * d.witness_mean, d.witness_mean), d.horizon))

    def candidates(self, d: Difficulty, s: Scenario) -> float:
        return d.actions_per_host * d.consulted_hosts(s.hosts_in_consulted_subnet)

    def request_tokens(self, k: float) -> float:
        m = self.measurements
        return m.input_tokens_base + (m.input_tokens_per_candidate + m.output_tokens_per_candidate) * k

    def latency(self, k: float, s: Scenario) -> tuple[float, str]:
        m = self.measurements
        lat = m.latency_intercept_s + m.latency_per_candidate_s * k
        basis = "interpolated" if k <= m.latency_measured_max_k else "extrapolated"
        if self.request_tokens(k) > m.static_cache_tokens and not s.assume_cache_increase:
            lat *= m.dynamic_over_static_latency
        return lat, basis

    def cpu_scale(self, d: Difficulty, s: Scenario) -> float:
        m = self.measurements
        ratio = (d.hosts_mean / m.stage7_hosts_mean) * (d.actions_per_host / m.stage7_actions_per_host)
        return max(1.0, ratio ** s.cpu_scale_exponent) * s.cpu_scale_multiplier

    # -- jobs ---------------------------------------------------------------
    def independent_training(self, d: Difficulty, s: Scenario, steps: int) -> dict:
        m = self.measurements
        cpu_h = steps * m.cpu_seconds_per_step * self.cpu_scale(d, s) / 3600
        decisions = steps
        return {"cpu_hours": cpu_h, "gpu_hours": 0.0, "wall_hours": cpu_h, "ppo_updates": steps // 1024,
                "disk_bytes": decisions * m.bytes_per_training_decision_row + 3 * m.bytes_per_checkpoint
                + m.run_overhead_bytes, "peak_host_memory_gib": 1.7, "peak_gpu_memory_gib": 0.0,
                "basis": "extrapolated (CPU time scaled from the Stage-7 scenario by network size)"}

    def assisted_training(self, d: Difficulty, s: Scenario, steps: int) -> dict:
        m = self.measurements
        k = self.candidates(d, s)
        lat, basis = self.latency(k, s)
        cpu_h = steps * m.cpu_seconds_per_step * self.cpu_scale(d, s) / 3600
        llm_h = steps * s.query_rate_stochastic * lat / 3600
        wall = llm_h + cpu_h + s.load_s / 3600
        return {"cpu_hours": wall, "gpu_hours": wall, "wall_hours": wall, "ppo_updates": steps // 1024,
                "consultations": steps * s.query_rate_stochastic, "latency_s": lat, "candidates": k,
                "disk_bytes": steps * m.bytes_per_training_decision_row + 2 * m.bytes_per_checkpoint
                + m.run_overhead_bytes, "peak_host_memory_gib": 5.5, "peak_gpu_memory_gib": 66.2,
                "basis": f"latency {basis}; query rate assumed from Stage 7"}

    def evaluation(self, d: Difficulty, s: Scenario, episodes: int, llm: bool, greedy: bool = False,
                   allowance_gpu_s: float | None = None) -> dict:
        m = self.measurements
        length = self.episode_length(d, s)
        decisions = episodes * length
        cpu_h = decisions * m.collection_seconds_per_step * self.cpu_scale(d, s) / 3600
        out = {"cpu_hours": cpu_h, "gpu_hours": 0.0, "wall_hours": cpu_h, "episodes": episodes,
               "decisions": decisions, "episode_length": length, "consultations": 0.0,
               "disk_bytes": decisions * m.bytes_per_decision_row + m.run_overhead_bytes,
               "allowance_below_one_consultation": False, "basis": "episode length assumed"}
        if not llm:
            return out
        k = self.candidates(d, s)
        lat, basis = self.latency(k, s)
        q = s.query_rate_greedy if greedy else s.query_rate_stochastic
        natural = length * q * lat
        per_episode = natural if allowance_gpu_s is None else min(natural, allowance_gpu_s + lat / 2)
        llm_h = episodes * per_episode / 3600
        wall = llm_h + cpu_h + s.load_s / 3600
        out.update({"cpu_hours": wall, "gpu_hours": wall, "wall_hours": wall,
                    "consultations": episodes * per_episode / lat, "latency_s": lat, "candidates": k,
                    "natural_gpu_seconds_per_episode": natural, "gpu_seconds_per_episode": per_episode,
                    "allowance_below_one_consultation": allowance_gpu_s is not None and allowance_gpu_s < lat,
                    "disk_bytes": out["disk_bytes"] + episodes * per_episode / lat * m.bytes_per_cache_entry,
                    "basis": f"latency {basis}; episode length and query rate assumed"})
        return out


def benchmark_difficulties(registry_rows: dict, witness_means: dict, hosts_means: dict,
                           actions_per_host: dict) -> dict:
    """Build :class:`Difficulty` objects from the benchmark registry and seed lists."""
    return {
        name: Difficulty(name, int(info["horizon"]), float(witness_means[name]),
                         tuple(tuple(int(x) for x in r.split("-")) for r in info["subnets"]),
                         int(actions_per_host[name]), float(hosts_means[name]))
        for name, info in registry_rows.items()
    }


def as_dict(obj) -> dict:
    return asdict(obj)
