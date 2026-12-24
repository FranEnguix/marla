"""Research resource accounting for LLM consultation (independent of the run's
own timing metrics; testable with an injected clock).

Quantities kept apart (never substituted for one another):

``wall_clock_seconds``
    elapsed time of the accounted interval (injected ``clock``).
``cpu_seconds``
    process CPU time over the same interval (injected ``cpu_clock``).
``gpu_allocation_seconds``
    time the Plan Maker held its GPU (from model load to release, or to the
    end of the interval) -- what an allocation is billed for, whether or not
    the GPU computes.
``gpu_utilization``
    *measured* utilization samples (e.g. from the existing ResourceMonitor);
    only summarised here when supplied, never inferred from latency.
``actual_inference_seconds``
    latency of requests that really ran inference (cache misses), including
    rejected responses and correction rounds.
``equivalent_inference_seconds``
    the same plus the *recorded original latency* of cache replays -- the
    cost the evaluation would have had without the cache; this is what a
    consultation budget is charged with, so cached and uncached replays of a
    condition consume identical budgets.

Accounting rules:

* cache hit: 0 actual seconds; its recorded latency counts as equivalent seconds;
* rejected (schema-invalid after all correction rounds): charged in full --
  the inference happened; corrections are counted (``corrections``);
* retry of a failed transport/backend call: every attempt's elapsed time is
  charged, ``retries`` counts the extra attempts;
* failed request (exception, no response): elapsed time until failure is
  charged; ``failed`` counts it; no advice is applied;
* interrupted run (safety ceiling): an in-flight request is not pre-empted;
  it completes, is charged, and the run is labelled incomplete by the caller;
* overhead (``load``, ``compile``, ``warmup``, ``communication``) is
  recorded separately and never mixed into per-request latency.

Budget semantics (per-episode consultation allowance, see
:class:`marla.evaluation.consultation_strategy.ConsultationBudget`):

* the nominal allowance ``B`` is a **soft ceiling**: consultations are
  admitted while the equivalent seconds spent are below ``B``; an admitted
  request completes (with its correction rounds) and is charged in full, so
  per-episode expenditure can exceed ``B`` by at most one request -- the
  *overrun*, recorded as ``budget_overshoot_gpu_seconds``;
* budgets are charged with **equivalent uncached** seconds in every
  condition (B and D alike), so execution order and cache state cannot
  change what a condition may spend; ``budget_physical_inference_gpu_seconds``
  (cache misses), ``budget_cache_replays`` and
  ``budget_logical_consultations`` are recorded next to it;
* the latency charged is the Plan Maker's measured generation time summed over
  attempts (``DirectConsultant`` in evaluation); in SPADE training runs the
  orchestrator's request round trip, which also contains messaging time --
  a ``communication`` overhead that offline evaluation does not have;
* model loading, compilation and warm-up are job overhead (GPU allocation
  time), never charged to an episode allowance;
* total GPU allocation of a job = load + compile + warm-up + physical
  inference + idle time while the policy and simulator run between requests.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Literal

RequestStatus = Literal["accepted", "rejected", "failed"]
OverheadKind = Literal["load", "compile", "warmup", "communication"]


@dataclass(frozen=True)
class RequestRecord:
    latency_seconds: float
    status: RequestStatus
    cache_hit: bool = False
    corrections: int = 0
    retries: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    candidate_count: int | None = None
    # Plan Maker KV-cache path ("static" | "dynamic_fallback" | "dynamic"),
    # configured static capacity and required context (input + reserved
    # output tokens); None for cache replays and backends without them.
    kv_cache_path: str | None = None
    kv_cache_capacity_tokens: int | None = None
    context_required_tokens: int | None = None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


@dataclass
class ResourceLedger:
    clock: Callable[[], float] = time.monotonic
    cpu_clock: Callable[[], float] = time.process_time
    requests: list[RequestRecord] = field(default_factory=list)
    overhead_seconds: dict = field(default_factory=lambda: {"load": 0.0, "compile": 0.0, "warmup": 0.0,
                                                            "communication": 0.0})
    peak_gpu_memory_bytes: int | None = None
    peak_host_memory_bytes: int | None = None
    gpu_utilization_samples: list[float] = field(default_factory=list)
    _start: float | None = None
    _cpu_start: float | None = None
    _end: float | None = None
    _cpu_end: float | None = None
    _gpu_acquired: float | None = None
    _gpu_seconds: float = 0.0

    def start(self) -> None:
        self._start, self._cpu_start = self.clock(), self.cpu_clock()

    def stop(self) -> None:
        self._end, self._cpu_end = self.clock(), self.cpu_clock()
        self.release_gpu()

    def acquire_gpu(self) -> None:
        if self._gpu_acquired is None:
            self._gpu_acquired = self.clock()

    def release_gpu(self) -> None:
        if self._gpu_acquired is not None:
            self._gpu_seconds += self.clock() - self._gpu_acquired
            self._gpu_acquired = None

    def add_overhead(self, kind: OverheadKind, seconds: float) -> None:
        if kind not in self.overhead_seconds:
            raise ValueError(f"unknown overhead kind {kind!r}")
        self.overhead_seconds[kind] += max(0.0, float(seconds))

    def record(self, request: RequestRecord) -> None:
        if request.latency_seconds < 0:
            raise ValueError("latency must be >= 0")
        self.requests.append(request)

    def observe_memory(self, gpu_bytes: int | None = None, host_bytes: int | None = None) -> None:
        if gpu_bytes is not None:
            self.peak_gpu_memory_bytes = max(self.peak_gpu_memory_bytes or 0, int(gpu_bytes))
        if host_bytes is not None:
            self.peak_host_memory_bytes = max(self.peak_host_memory_bytes or 0, int(host_bytes))

    def summary(self) -> dict:
        now = self.clock()
        end = self._end if self._end is not None else now
        cpu_end = self._cpu_end if self._cpu_end is not None else self.cpu_clock()
        gpu = self._gpu_seconds + ((now - self._gpu_acquired) if self._gpu_acquired is not None else 0.0)
        uncached = [r for r in self.requests if not r.cache_hit]
        latencies = [r.latency_seconds for r in self.requests]
        actual = sum(r.latency_seconds for r in uncached)
        tokens_in = [r.input_tokens for r in self.requests if r.input_tokens is not None]
        tokens_out = [r.output_tokens for r in self.requests if r.output_tokens is not None]
        paths = [r.kv_cache_path for r in uncached if r.kv_cache_path is not None]
        capacities = sorted({r.kv_cache_capacity_tokens for r in uncached if r.kv_cache_capacity_tokens is not None})
        required = [r.context_required_tokens for r in uncached if r.context_required_tokens is not None]
        headroom = [r.kv_cache_capacity_tokens - r.context_required_tokens for r in uncached
                    if r.kv_cache_capacity_tokens is not None and r.context_required_tokens is not None]
        return {
            "requests": len(self.requests),
            "accepted": sum(r.status == "accepted" for r in self.requests),
            "rejected": sum(r.status == "rejected" for r in self.requests),
            "failed": sum(r.status == "failed" for r in self.requests),
            "corrections": sum(r.corrections for r in self.requests),
            "retries": sum(r.retries for r in self.requests),
            "cache_hits": sum(r.cache_hit for r in self.requests),
            "cache_misses": len(uncached),
            "actual_inference_calls": len(uncached),
            "latency_mean_seconds": (sum(latencies) / len(latencies)) if latencies else None,
            "latency_p50_seconds": _percentile(latencies, 0.5),
            "latency_p90_seconds": _percentile(latencies, 0.9),
            "latency_p95_seconds": _percentile(latencies, 0.95),
            "actual_inference_seconds": actual,
            "equivalent_inference_seconds": sum(latencies),
            "input_tokens": sum(tokens_in) if tokens_in else None,
            "output_tokens": sum(tokens_out) if tokens_out else None,
            "total_tokens": (sum(tokens_in) + sum(tokens_out)) if tokens_in and tokens_out else None,
            "wall_clock_seconds": (end - self._start) if self._start is not None else None,
            "cpu_seconds": (cpu_end - self._cpu_start) if self._cpu_start is not None else None,
            "gpu_allocation_seconds": gpu,
            "gpu_utilization_mean": (
                sum(self.gpu_utilization_samples) / len(self.gpu_utilization_samples)
                if self.gpu_utilization_samples else None
            ),
            "overhead_seconds": dict(self.overhead_seconds),
            "peak_gpu_memory_bytes": self.peak_gpu_memory_bytes,
            "peak_host_memory_bytes": self.peak_host_memory_bytes,
            "kv_cache": {
                "configured_capacity_tokens": capacities,
                "requests_with_path": len(paths),
                "static_path_requests": paths.count("static"),
                "dynamic_fallback_requests": paths.count("dynamic_fallback"),
                "dynamic_requests": paths.count("dynamic"),
                "fallback_rate": (paths.count("dynamic_fallback") / len(paths)) if paths else None,
                "max_context_required_tokens": max(required) if required else None,
                "min_headroom_tokens": min(headroom) if headroom else None,
            },
        }


def _optional_int(value) -> int | None:
    if value is None or value == "" or (isinstance(value, float) and math.isnan(value)):
        return None
    return int(float(value))


def ledger_from_decision_rows(rows: list[dict]) -> ResourceLedger:
    """A ledger rebuilt offline from decisions.csv rows (queried decisions only)."""
    ledger = ResourceLedger(clock=lambda: 0.0, cpu_clock=lambda: 0.0)
    for row in rows:
        if str(row.get("queried")).lower() not in ("true", "1"):
            continue
        latency = row.get("response_latency_ms")
        status = row.get("response_status") or "failed"
        ledger.record(RequestRecord(
            latency_seconds=float(latency) / 1000.0 if latency not in (None, "") else 0.0,
            status="accepted" if status == "accepted" else ("rejected" if "reject" in status else "failed"),
            cache_hit=str(row.get("plan_maker_cache_hit")).lower() in ("true", "1"),
            input_tokens=int(float(row["plan_maker_input_tokens"])) if row.get("plan_maker_input_tokens") not in (None, "") else None,
            output_tokens=int(float(row["plan_maker_output_tokens"])) if row.get("plan_maker_output_tokens") not in (None, "") else None,
            kv_cache_path=row.get("plan_maker_kv_cache_path") or None,
            kv_cache_capacity_tokens=_optional_int(row.get("plan_maker_kv_cache_capacity_tokens")),
            context_required_tokens=_optional_int(row.get("plan_maker_context_required_tokens")),
        ))
    return ledger


def as_dict(record: RequestRecord) -> dict:
    return asdict(record)
