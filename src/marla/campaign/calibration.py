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

Three measurement methods are representable (all cost-only). The IJCAI
campaign uses ``request_size_latency_model`` (decided 2026-12-24):

``always_consult_replay``
    every eligible decision of each validation episode was actually sent to
    the Plan Maker (offline, advice not applied); per-episode cost = sum of
    the recorded equivalent uncached latencies.
``length_times_latency``
    per-episode cost = (eligible CONTINUE decisions of the recorded
    baseline validation trajectory) x (mean equivalent uncached latency of a
    latency sample of requests built from those trajectories' states).
``request_size_latency_model``
    per-episode cost = sum over the episode's eligible CONTINUE decisions of
    ``L_hat(K_e,t)``, the predicted equivalent uncached GPU-seconds of a
    consultation with ``K_e,t`` candidates (``routing_candidate_action_count``
    in decisions.csv: the size of the subnet the deterministic routing would
    consult), from a :class:`LatencyModel` with recorded provenance::

        C_hat_d = (1 / E_d) * sum_e sum_t L_hat(K_e,t)
        L_hat(K) = m * (a * K + b)

    ``a``, ``b``: least-squares fit to measured fast-path latencies of the
    pinned Plan Maker; ``m``: the measured end-to-end (messaging, validation,
    accounting) multiplier. Interpolation inside the measured candidate range
    is linear; outside it the model's ``extrapolation`` policy applies --
    ``error`` (refuse) or ``linear`` (the same line, every extrapolated
    decision counted in the record). No LLM call is needed.

The calibration's own randomness is none: it is a deterministic function of
the recorded validation trajectories and the latency model. Condition B's
Bernoulli draws at evaluation use their own stream
(:mod:`marla.evaluation.consultation_strategy`), independent of the policy's.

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
CalibrationMethod = Literal["always_consult_replay", "length_times_latency", "request_size_latency_model"]
METHODS = ("always_consult_replay", "length_times_latency", "request_size_latency_model")
LATENCY_MODEL_VERSION = "ijcai-request-size-latency-model-v1"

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
    extrapolated_decisions: int = 0    # request_size_latency_model: decisions outside the measured K range


@dataclass(frozen=True)
class LatencyModel:
    """``L_hat(K) = end_to_end_multiplier * (slope * K + intercept)`` equivalent
    uncached GPU-seconds of one consultation with ``K`` candidates.

    ``provenance`` must name the measurement artifact (``source``,
    ``sha256``), when and how it was measured, and how many requests the fit
    used; ``multiplier_provenance`` the same for the end-to-end multiplier."""

    slope_seconds_per_candidate: float
    intercept_seconds: float
    end_to_end_multiplier: float
    measured_candidate_range: tuple[int, int]
    extrapolation: Literal["error", "linear"]
    plan_maker_model: dict              # {"name", "revision"}
    kv_cache_capacity_tokens: int
    provenance: dict
    multiplier_provenance: dict
    version: str = LATENCY_MODEL_VERSION

    def predict(self, candidates: int) -> tuple[float, bool]:
        """``(L_hat(K), extrapolated)``; raises outside the measured range under ``extrapolation: error``."""
        k = int(candidates)
        if k < 1:
            raise ValueError(f"a consultation needs at least one candidate (got K={k})")
        lo, hi = self.measured_candidate_range
        extrapolated = not lo <= k <= hi
        if extrapolated and self.extrapolation == "error":
            raise ValueError(f"K={k} is outside the measured candidate range [{lo}, {hi}] and the latency "
                             "model's extrapolation policy is 'error'")
        seconds = self.end_to_end_multiplier * (self.slope_seconds_per_candidate * k + self.intercept_seconds)
        if not seconds > 0:
            raise ValueError(f"latency model predicts a non-positive cost {seconds} for K={k}")
        return seconds, extrapolated

    def as_dict(self) -> dict:
        d = asdict(self)
        d["measured_candidate_range"] = list(self.measured_candidate_range)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "LatencyModel":
        data = dict(data)
        data["measured_candidate_range"] = tuple(data["measured_candidate_range"])
        return cls(**data)


def validate_latency_model(model: LatencyModel) -> list[str]:
    problems = []
    if model.version != LATENCY_MODEL_VERSION:
        problems.append(f"unknown latency model version {model.version!r}")
    lo, hi = model.measured_candidate_range
    if not 1 <= lo <= hi:
        problems.append(f"invalid measured candidate range {model.measured_candidate_range}")
    if model.extrapolation not in ("error", "linear"):
        problems.append(f"unknown extrapolation policy {model.extrapolation!r}")
    for name in ("slope_seconds_per_candidate", "intercept_seconds", "end_to_end_multiplier"):
        if not math.isfinite(getattr(model, name)):
            problems.append(f"{name} must be finite")
    if not model.end_to_end_multiplier >= 1.0:
        problems.append("end_to_end_multiplier must be >= 1 (end-to-end cost includes inference)")
    if model.slope_seconds_per_candidate * lo + model.intercept_seconds <= 0:
        problems.append("latency model predicts a non-positive cost inside its measured range")
    for key in ("source", "sha256", "measured_utc", "fit", "requests"):
        if not model.provenance.get(key):
            problems.append(f"latency model provenance.{key} is required")
    for key in ("source", "sha256"):
        if not model.multiplier_provenance.get(key):
            problems.append(f"latency model multiplier_provenance.{key} is required")
    if not model.plan_maker_model.get("name") or not model.plan_maker_model.get("revision"):
        problems.append("latency model plan_maker_model needs name and revision")
    if not model.kv_cache_capacity_tokens > 0:
        problems.append("latency model kv_cache_capacity_tokens is required")
    return problems


def fit_latency_model(observations: list[tuple[int, float]], *, end_to_end_multiplier: float,
                      extrapolation: Literal["error", "linear"], plan_maker_model: dict,
                      kv_cache_capacity_tokens: int, provenance: dict, multiplier_provenance: dict) -> LatencyModel:
    """Least-squares ``latency = a * K + b`` over ``(K, seconds)`` fast-path observations."""
    if len({k for k, _ in observations}) < 2:
        raise ValueError("a latency fit needs observations at two or more candidate counts")
    n = len(observations)
    mk = sum(k for k, _ in observations) / n
    my = sum(y for _, y in observations) / n
    sxx = sum((k - mk) ** 2 for k, _ in observations)
    slope = sum((k - mk) * (y - my) for k, y in observations) / sxx
    intercept = my - slope * mk
    model = LatencyModel(
        slope_seconds_per_candidate=slope, intercept_seconds=intercept, end_to_end_multiplier=end_to_end_multiplier,
        measured_candidate_range=(min(k for k, _ in observations), max(k for k, _ in observations)),
        extrapolation=extrapolation, plan_maker_model=dict(plan_maker_model),
        kv_cache_capacity_tokens=int(kv_cache_capacity_tokens),
        provenance={"fit": "ordinary least squares latency_s ~ K", "requests": n, **provenance},
        multiplier_provenance=dict(multiplier_provenance),
    )
    problems = validate_latency_model(model)
    if problems:
        raise ValueError("invalid latency model: " + "; ".join(problems))
    return model


def _truthy(value) -> bool:
    return str(value).strip().lower() in ("true", "1", "1.0")


def episode_costs_from_decision_rows(decision_rows: list[dict], episode_rows: list[dict], model: LatencyModel,
                                     *, replicate: int) -> list[EpisodeCost]:
    """Always-consult cost of every episode of ONE baseline validation run.

    ``decision_rows``/``episode_rows``: that run's decisions.csv/episodes.csv.
    Refuses (ValueError) anything that is not an independent-baseline
    validation run: a queried decision, a training or non-validation episode,
    a CONTINUE decision without ``routing_candidate_action_count``, or a K
    outside the latency model's range under ``extrapolation: error``.
    """
    problems = validate_latency_model(model)
    if problems:
        raise ValueError("invalid latency model: " + "; ".join(problems))
    seeds: dict[str, int] = {}
    for row in episode_rows:
        if row.get("seed_collection_split") != "validation":
            raise ValueError(f"episode {row.get('episode_id')} is not from the validation split "
                             f"(seed_collection_split={row.get('seed_collection_split')!r})")
        if "is_eval" in row and not _truthy(row["is_eval"]):
            raise ValueError(f"episode {row.get('episode_id')} is a training episode")
        seeds[str(row["episode_id"])] = int(float(row["realization_seed"]))
    per_episode: dict[str, list[float | int]] = {eid: [0, 0.0, 0] for eid in seeds}
    for row in decision_rows:
        eid = str(row["episode_id"])
        if eid not in per_episode:
            raise ValueError(f"decision of episode {eid} has no validation episode row")
        if _truthy(row.get("queried")):
            raise ValueError(f"episode {eid} step {row.get('environment_step')}: a queried decision -- the "
                             "calibration must use independent baseline trajectories (no consultation)")
        if _truthy(row.get("stop_selected")):
            continue
        k = row.get("routing_candidate_action_count")
        if k in (None, "") or (isinstance(k, float) and math.isnan(k)):
            raise ValueError(f"episode {eid} step {row.get('environment_step')}: CONTINUE decision without "
                             "routing_candidate_action_count (decisions.csv predates it?)")
        seconds, extrapolated = model.predict(int(float(k)))
        acc = per_episode[eid]
        acc[0] += 1
        acc[1] += seconds
        acc[2] += int(extrapolated)
    return [EpisodeCost(replicate=replicate, eval_seed=seeds[eid], eligible_decisions=int(n),
                        always_consult_gpu_seconds=float(c), extrapolated_decisions=int(x))
            for eid, (n, c, x) in per_episode.items()]


def build_request_size_calibration(difficulty: str, allowance_gpu_seconds: float, runs: list[dict],
                                   model: LatencyModel, *, seed_collection: str, seed_collection_sha256: str,
                                   created_utc: str | None = None) -> CalibrationRecord:
    """The condition B record of ``difficulty`` from baseline validation runs.

    ``runs``: one dict per independent continuation checkpoint with
    ``job_id`` (``independent_*``), ``replicate``, ``run_dir``,
    ``decision_rows`` and ``episode_rows``. The record is validated before it
    is returned."""
    episodes: list[EpisodeCost] = []
    for run in runs:
        episodes += episode_costs_from_decision_rows(run["decision_rows"], run["episode_rows"], model,
                                                     replicate=int(run["replicate"]))
    record = CalibrationRecord(
        difficulty=difficulty, allowance_gpu_seconds=float(allowance_gpu_seconds),
        method="request_size_latency_model",
        source={"condition": "baseline", "checkpoint_kind": "independent", "split": "validation",
                "seed_collection": seed_collection, "seed_collection_sha256": seed_collection_sha256,
                "checkpoint_jobs": [r["job_id"] for r in runs], "run_dirs": [str(r["run_dir"]) for r in runs]},
        episodes=episodes, plan_maker_model=dict(model.plan_maker_model), latency_sample=model.as_dict(),
        created_utc=created_utc,
        notes=f"C_hat_d = mean over episodes of sum_t L_hat(K_e,t); extrapolated decisions: "
              f"{sum(e.extrapolated_decisions for e in episodes)}",
    )
    problems = validate_calibration_record(record)
    if problems:
        raise ValueError("invalid calibration record: " + "; ".join(problems))
    return record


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
    if record.method == "request_size_latency_model":
        if not record.latency_sample:
            problems.append("request_size_latency_model needs the latency model it used")
        else:
            try:
                model = LatencyModel.from_dict(record.latency_sample)
            except (TypeError, KeyError) as exc:
                problems.append(f"latency model is malformed: {exc}")
            else:
                problems += validate_latency_model(model)
                if model.plan_maker_model.get("name") != record.plan_maker_model.get("name") or (
                        model.plan_maker_model.get("revision") != record.plan_maker_model.get("revision")):
                    problems.append("the latency model was measured with a different Plan Maker than the record names")
                if model.extrapolation == "error" and any(e.extrapolated_decisions for e in record.episodes):
                    problems.append("extrapolated decisions recorded under extrapolation policy 'error'")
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
