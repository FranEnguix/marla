"""Measurement utilities for architecture cost profiling.

Deliberately generic (``torch`` and the standard library only, no MARLA
imports) so the same file can profile other checkouts of the policy -- e.g.
the flat-FINISH policy of an older commit -- by loading it from its path.

What is measured, and what is not:

* **Latency** -- wall-clock time of real calls (``time.perf_counter``), with
  ``torch.cuda.synchronize()`` before and after every timed call on CUDA,
  so asynchronous kernel launches are never reported as finished work.
  Statistics are median, mean, standard deviation, p95, min and max over
  repetitions after warm-up.
* **Stage timing** -- :class:`StageTimer` wraps methods or functions for the
  duration of a ``with`` block and records the inclusive duration of every
  call. Nested stages overlap (a policy step includes its encoder), so stage
  totals must never be summed with their parents.
* **Parameters and bytes** -- exact, from the tensors themselves.
* **Memory** -- each measurement is its own quantity: parameter/gradient/
  optimizer-state bytes (exact), CUDA peak allocated/reserved during one
  measured call (``torch.cuda.max_memory_*`` after a reset), process RSS and
  its high-water mark (``/proc/self/status``), and the deep size of Python
  object graphs holding tensors (rollout buffers, episode memories). Peaks
  of different measurements must not be added together.
* **FLOPs** -- only what ``torch.utils.flop_counter.FlopCounterMode``
  counts (matrix multiplications and convolutions). Scatter/gather message
  passing, elementwise activations, GRU gate nonlinearities and the
  data-dependent action-set construction are *not* counted, so the number
  is a lower bound on arithmetic work and is reported with that label.
"""

from __future__ import annotations

import functools
import math
import os
import platform
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, fields, is_dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class LatencyStats:
    n: int
    mean_ms: float
    median_ms: float
    std_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    total_ms: float

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def summarize_seconds(samples: Iterable[float]) -> LatencyStats | None:
    values = sorted(1000.0 * s for s in samples)
    if not values:
        return None
    n = len(values)
    p95 = values[min(n - 1, math.ceil(0.95 * n) - 1)]
    return LatencyStats(n=n, mean_ms=statistics.fmean(values), median_ms=statistics.median(values),
                        std_ms=statistics.stdev(values) if n > 1 else 0.0, p95_ms=p95, min_ms=values[0],
                        max_ms=values[-1], total_ms=sum(values))


def _sync(device: torch.device | str | None) -> None:
    if device is not None and torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def time_repeated(fn: Callable[[], object], warmup: int, repeats: int,
                  device: torch.device | str | None = None) -> LatencyStats:
    """Latency of ``fn()`` over ``repeats`` calls after ``warmup`` calls."""
    for _ in range(warmup):
        fn()
    _sync(device)
    samples = []
    for _ in range(repeats):
        _sync(device)
        start = time.perf_counter()
        fn()
        _sync(device)
        samples.append(time.perf_counter() - start)
    return summarize_seconds(samples)


class StageTimer:
    """Records the inclusive wall-clock duration of every call to the wrapped
    callables while active::

        timer = StageTimer(device)
        timer.wrap(policy.graph_encoder, "forward", "graph_encoder")
        timer.wrap(rollout_module, "compute_compatibility_matrix", "compatibility")
        with timer:
            run()
        timer.stats()["graph_encoder"].median_ms

    Wrapping an ``nn.Module``'s ``forward`` replaces the attribute on the
    instance, so ``module(...)`` (which looks up ``forward`` on the instance)
    is timed too; module-level functions are timed where they are looked up
    (wrap them in the namespace of the caller). Originals are restored on
    exit. Async callables are timed until their result is awaited.
    """

    def __init__(self, device: torch.device | str | None = None) -> None:
        self.device = device
        self._targets: list[tuple[object, str, str]] = []
        self._originals: list[tuple[object, str, object, bool]] = []
        self.samples: dict[str, list[float]] = defaultdict(list)

    def wrap(self, target: object, attribute: str, label: str | None = None) -> "StageTimer":
        if target is not None and hasattr(target, attribute):
            self._targets.append((target, attribute, label or attribute))
        return self

    def _wrapped(self, original, label):
        device, samples = self.device, self.samples
        if _is_coroutine_function(original):
            @functools.wraps(original)
            async def timed_async(*args, **kwargs):
                _sync(device)
                start = time.perf_counter()
                try:
                    return await original(*args, **kwargs)
                finally:
                    _sync(device)
                    samples[label].append(time.perf_counter() - start)
            return timed_async

        @functools.wraps(original)
        def timed(*args, **kwargs):
            _sync(device)
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                _sync(device)
                samples[label].append(time.perf_counter() - start)
        return timed

    def __enter__(self) -> "StageTimer":
        for target, attribute, label in self._targets:
            had_instance_attr = attribute in getattr(target, "__dict__", {})
            original = getattr(target, attribute)
            self._originals.append((target, attribute, original, had_instance_attr))
            setattr(target, attribute, self._wrapped(original, label))
        return self

    def __exit__(self, *exc) -> None:
        for target, attribute, original, had_instance_attr in reversed(self._originals):
            if had_instance_attr:
                setattr(target, attribute, original)
            else:  # the attribute lives on the class: drop the instance override
                delattr(target, attribute)
        self._originals.clear()

    def stats(self) -> dict[str, LatencyStats]:
        return {label: summarize_seconds(values) for label, values in self.samples.items()}

    def reset(self) -> None:
        self.samples.clear()


def _is_coroutine_function(fn) -> bool:
    import inspect

    return inspect.iscoroutinefunction(fn)


def parameter_breakdown(model: nn.Module) -> list[dict]:
    """Parameters per top-level child module, plus parameters registered
    directly on ``model`` (each under its own name)."""
    rows = []
    for name, child in model.named_children():
        params = list(child.parameters())
        if params:
            rows.append(_param_row(name, params))
    for name, param in model.named_parameters(recurse=False):
        rows.append(_param_row(name, [param]))
    total = sum(r["parameters"] for r in rows)
    for r in rows:
        r["share_of_policy"] = r["parameters"] / total if total else 0.0
    return rows


def _param_row(name: str, params: list[torch.Tensor]) -> dict:
    return {"module": name, "parameters": sum(p.numel() for p in params),
            "trainable": sum(p.numel() for p in params if p.requires_grad),
            "bytes": sum(p.numel() * p.element_size() for p in params)}


def tensor_bytes(tensors: Iterable[torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


def gradient_bytes(model: nn.Module) -> int:
    """Bytes of the gradient buffers currently allocated."""
    return tensor_bytes(p.grad for p in model.parameters() if p.grad is not None)


def optimizer_state_bytes(optimizer: torch.optim.Optimizer) -> int:
    return tensor_bytes(v for state in optimizer.state.values() for v in state.values() if torch.is_tensor(v))


def deep_tensor_bytes(obj, _seen: set[int] | None = None) -> dict[str, int]:
    """Bytes held by an object graph: tensor storage (each storage counted
    once) and ``sys.getsizeof`` of the Python containers and scalars around
    it. An estimate of Python-side memory, exact for tensor storage."""
    seen = _seen if _seen is not None else set()
    out = {"tensor_bytes": 0, "python_bytes": 0}

    def visit(o):
        if id(o) in seen:
            return
        seen.add(id(o))
        if torch.is_tensor(o):
            key = ("storage", o.untyped_storage().data_ptr()) if o.numel() else None
            if key is None or key not in seen:
                if key is not None:
                    seen.add(key)
                    out["tensor_bytes"] += o.untyped_storage().nbytes()
            out["python_bytes"] += sys.getsizeof(o)
            return
        out["python_bytes"] += sys.getsizeof(o)
        if isinstance(o, dict):
            for k, v in o.items():
                visit(k)
                visit(v)
        elif isinstance(o, (list, tuple, set, frozenset)):
            for v in o:
                visit(v)
        elif is_dataclass(o) and not isinstance(o, type):
            for f in fields(o):
                visit(getattr(o, f.name, None))
        elif hasattr(o, "__dict__") and not isinstance(o, (type, nn.Module)) and not callable(o):
            visit(vars(o))
        elif hasattr(o, "__slots__"):
            for slot in o.__slots__:
                if hasattr(o, slot):
                    visit(getattr(o, slot))

    visit(obj)
    return out


def cuda_peak_memory(fn: Callable[[], object], device: torch.device | str) -> dict[str, int]:
    """Peak CUDA bytes allocated/reserved by the caching allocator while
    ``fn()`` runs, and the bytes already allocated when it started."""
    device = torch.device(device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    fn()
    torch.cuda.synchronize(device)
    return {"allocated_before_bytes": before,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "peak_allocated_above_start_bytes": torch.cuda.max_memory_allocated(device) - before}


def process_memory() -> dict[str, int | None]:
    """Current resident set size and its high-water mark (Linux)."""
    values: dict[str, int | None] = {"rss_bytes": None, "rss_peak_bytes": None}
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    values["rss_bytes"] = int(line.split()[1]) * 1024
                elif line.startswith("VmHWM:"):
                    values["rss_peak_bytes"] = int(line.split()[1]) * 1024
    except OSError:
        pass
    return values


def counted_matmul_flops(fn: Callable[[], object]) -> dict:
    """FLOPs that ``FlopCounterMode`` attributes to ``fn()`` (matrix
    multiplications/convolutions only -- see the module docstring)."""
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as counter:
        fn()
    by_op = {str(op): int(n) for op, n in counter.get_flop_counts().get("Global", {}).items()}
    return {"counted_flops": int(counter.get_total_flops()), "by_operator": by_op,
            "scope": "matmul/conv operators counted by torch.utils.flop_counter; scatter/gather, "
                     "elementwise and recurrent-gate nonlinearities are not counted (lower bound)"}


def environment_info() -> dict:
    cpu_model = None
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            cpu_model = next((line.split(":", 1)[1].strip() for line in fh if line.startswith("model name")), None)
    except OSError:
        pass
    info = {
        "python": platform.python_version(), "platform": platform.platform(), "cpu_model": cpu_model,
        "cpu_logical_count": os.cpu_count(), "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(), "cuda_available": torch.cuda.is_available(),
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_total_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
    return info
