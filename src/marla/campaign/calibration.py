"""Condition B consultation-probability calibration (frozen IJCAI definition).

Condition B (inference assistance) consults with a predefined, constant
probability per difficulty and resource regime::

    p_B,d = min(1, B / C_hat_d)

* ``B`` -- the nominal consultation allowance per episode, in GPU-seconds
  (identical for B and D in the constrained regime);
* ``C_hat_d`` -- the estimated mean cost, in GPU-seconds per episode, of
  *always consulting* along **independent baseline validation
  trajectories** of difficulty ``d``: the independently trained
  continuation checkpoints (condition A's checkpoints) evaluated on the
  frozen *validation* seed list.

The calibration is independent, by construction and by validation, of
condition D, the test split, assisted training outcomes, learned trust
values and policy success: a :class:`CalibrationRecord` stores only cost
observations (eligible CONTINUE decisions and their always-consult cost)
together with their provenance, and :func:`validate_calibration_record`
rejects any other source. There are no default or fallback values: until a
valid record exists for a difficulty, :func:`condition_b_strategy` raises
:class:`~marla.campaign.protocol.PendingDecisionError`, so no condition B
job can be materialised or executed (in particular, the historical Stage-7
consultation frequency is never substituted).

Two measurement methods are representable (which one the campaign uses is
an open decision; both are cost-only):

``always_consult_replay``
    every eligible decision of each validation episode was actually sent to
    the Plan Maker (offline, advice not applied); per-episode cost = sum of
    the recorded equivalent uncached latencies.
``length_times_latency``
    per-episode cost = (eligible CONTINUE decisions of the recorded
    baseline validation trajectory) x (mean equivalent uncached latency of a
    latency sample of requests built from those trajectories' states).

Unrestricted regime: B keeps the probability calibrated for the
corresponding constrained regime and only the expenditure ceiling is
removed (:func:`condition_b_overrides` with ``regime="unrestricted"``).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from marla.campaign.protocol import CONDITION_B_TRUST, DIFFICULTIES, PendingDecisionError
from marla.evaluation.consultation_strategy import StrategySpec
from marla.evaluation.overrides import EvaluationOverrides

CALIBRATION_RECORD_VERSION = "ijcai-condition-b-calibration-v1"
CalibrationMethod = Literal["always_consult_replay", "length_times_latency"]
METHODS = ("always_consult_replay", "length_times_latency")

# The only admissible data source.
REQUIRED_SOURCE = {"condition": "baseline", "checkpoint_kind": "independent", "split": "validation"}
# Fields that would make the calibration depend on something it must not.
FORBIDDEN_KEYS = ("success", "goal_success", "return", "reward", "trust", "beta", "query_probability",
                  "consultation_rate", "probability")


@dataclass(frozen=True)
class EpisodeCost:
    """Always-consult cost of one baseline validation episode (cost only, no outcome)."""

    replicate: int
    eval_seed: int
    eligible_decisions: int            # CONTINUE decisions (FINISH never consults)
    always_consult_gpu_seconds: float  # equivalent uncached GPU-seconds


@dataclass
class CalibrationRecord:
    difficulty: str
    allowance_gpu_seconds: float
    method: CalibrationMethod
    source: dict
    episodes: list[EpisodeCost]
    plan_maker_model: dict
    latency_sample: dict | None = None
    created_utc: str | None = None
    notes: str = ""
    version: str = CALIBRATION_RECORD_VERSION
    extra: dict = field(default_factory=dict)

    @property
    def c_hat_gpu_seconds(self) -> float:
        costs = [e.always_consult_gpu_seconds for e in self.episodes]
        return sum(costs) / len(costs)

    @property
    def probability(self) -> float:
        return consultation_probability(self.allowance_gpu_seconds, self.c_hat_gpu_seconds)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["derived"] = {"c_hat_gpu_seconds": self.c_hat_gpu_seconds, "probability": self.probability,
                        "formula": "p = min(1, B / C_hat_d)"}
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "CalibrationRecord":
        data = {k: v for k, v in data.items() if k != "derived"}
        data["episodes"] = [EpisodeCost(**e) for e in data["episodes"]]
        return cls(**data)


def consultation_probability(allowance_gpu_seconds: float, c_hat_gpu_seconds: float) -> float:
    """``min(1, B / C_hat)`` -- the frozen condition B formula."""
    if not (allowance_gpu_seconds >= 0 and math.isfinite(allowance_gpu_seconds)):
        raise ValueError("allowance must be a finite value >= 0")
    if not (c_hat_gpu_seconds > 0 and math.isfinite(c_hat_gpu_seconds)):
        raise ValueError("C_hat must be a finite value > 0")
    return min(1.0, allowance_gpu_seconds / c_hat_gpu_seconds)


def _walk_keys(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield f"{prefix}{k}"
            yield from _walk_keys(v, f"{prefix}{k}.")
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_keys(v, prefix)


def validate_calibration_record(record: CalibrationRecord) -> list[str]:
    """Problems with a record (empty = valid). Enforces the data-source isolation."""
    problems = []
    if record.version != CALIBRATION_RECORD_VERSION:
        problems.append(f"unknown record version {record.version!r}")
    if record.difficulty not in DIFFICULTIES:
        problems.append(f"unknown difficulty {record.difficulty!r}")
    if record.method not in METHODS:
        problems.append(f"unknown method {record.method!r}")
    if not (record.allowance_gpu_seconds > 0 and math.isfinite(record.allowance_gpu_seconds)):
        problems.append("the constrained-regime allowance B must be a finite value > 0")
    for key, want in REQUIRED_SOURCE.items():
        if record.source.get(key) != want:
            problems.append(f"source.{key} must be {want!r} (got {record.source.get(key)!r})")
    text = json.dumps(record.source, sort_keys=True).lower()
    for marker in ("assisted", "_test", "test.csv", "stage7", "stage_7"):
        if marker in text:
            problems.append(f"source mentions {marker!r}: calibration must use independent baseline validation data only")
    collection = str(record.source.get("seed_collection", ""))
    if not collection.endswith(f"{record.difficulty}_validation.csv"):
        problems.append("source.seed_collection must be the difficulty's frozen validation list")
    if not record.source.get("checkpoint_jobs"):
        problems.append("source.checkpoint_jobs must list the independent continuation checkpoints used")
    elif any(not str(j).startswith("independent_") for j in record.source["checkpoint_jobs"]):
        problems.append("every calibration checkpoint must be an independent continuation")
    for key in set(_walk_keys({"source": record.source, "extra": record.extra,
                               "latency_sample": record.latency_sample or {}})):
        leaf = key.rsplit(".", 1)[-1].lower()
        if leaf in FORBIDDEN_KEYS:
            problems.append(f"forbidden field {key!r}: the calibration may only use cost observations")
    if not record.episodes:
        problems.append("no episode cost observations")
    for e in record.episodes:
        if e.eligible_decisions < 0 or not (e.always_consult_gpu_seconds >= 0
                                            and math.isfinite(e.always_consult_gpu_seconds)):
            problems.append(f"invalid episode cost observation {e}")
            break
    if record.episodes and not problems and record.c_hat_gpu_seconds <= 0:
        problems.append("C_hat is zero: always consulting costs nothing on these trajectories")
    if record.method == "length_times_latency" and not record.latency_sample:
        problems.append("length_times_latency needs the latency sample it used")
    if not record.plan_maker_model.get("name"):
        problems.append("plan_maker_model.name is required (calibration is model-specific)")
    return problems


def save_calibration_record(record: CalibrationRecord, path: str | Path) -> None:
    problems = validate_calibration_record(record)
    if problems:
        raise ValueError("invalid calibration record: " + "; ".join(problems))
    Path(path).write_text(json.dumps(record.as_dict(), indent=2, sort_keys=True), encoding="utf-8")


def load_calibration_record(path: str | Path) -> CalibrationRecord:
    record = CalibrationRecord.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
    problems = validate_calibration_record(record)
    if problems:
        raise ValueError(f"{path}: invalid calibration record: " + "; ".join(problems))
    return record


def require_calibration(records: dict[str, CalibrationRecord] | None, difficulty: str,
                        plan_maker_model: str | None = None) -> CalibrationRecord:
    """The validated record of ``difficulty`` or :class:`PendingDecisionError`
    (incomplete calibration blocks condition B -- there is no fallback)."""
    record = (records or {}).get(difficulty)
    if record is None:
        raise PendingDecisionError(
            f"condition B calibration for {difficulty!r} is missing: p_B,d = min(1, B / C_hat_d) needs C_hat_d "
            "measured on independent baseline validation trajectories"
        )
    problems = validate_calibration_record(record)
    if problems:
        raise PendingDecisionError(f"condition B calibration for {difficulty!r} is invalid: " + "; ".join(problems))
    if plan_maker_model is not None and record.plan_maker_model.get("name") != plan_maker_model:
        raise PendingDecisionError(
            f"condition B calibration for {difficulty!r} was measured with {record.plan_maker_model.get('name')!r}, "
            f"not {plan_maker_model!r}"
        )
    return record


def condition_b_strategy(record: CalibrationRecord) -> StrategySpec:
    problems = validate_calibration_record(record)
    if problems:
        raise PendingDecisionError("invalid condition B calibration: " + "; ".join(problems))
    return StrategySpec(
        kind="random", probability=record.probability,
        probability_source=(f"{CALIBRATION_RECORD_VERSION}: min(1, B={record.allowance_gpu_seconds:g} / "
                            f"C_hat_{record.difficulty}={record.c_hat_gpu_seconds:.6g}) [{record.method}]"),
    )


def condition_b_overrides(record: CalibrationRecord, *, regime: Literal["constrained", "unrestricted"] = "constrained",
                          consultation_sampling_seed: int | None = None) -> EvaluationOverrides:
    """Condition B's evaluation overrides. ``unrestricted`` keeps the constrained
    regime's calibrated probability and removes only the expenditure ceiling."""
    if regime not in ("constrained", "unrestricted"):
        raise ValueError(f"unknown regime {regime!r}")
    return EvaluationOverrides(
        query_mode="predefined", query_strategy=condition_b_strategy(record), gate_available=False,
        fixed_trust=CONDITION_B_TRUST,
        consultation_allowance_gpu_seconds=record.allowance_gpu_seconds if regime == "constrained" else None,
        consultation_sampling_seed=consultation_sampling_seed,
    )
