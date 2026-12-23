"""Per-run research metrics (RQ1/RQ2/RQ3) from episodes.csv / decisions.csv rows.

Rows are plain dicts as read by :class:`csv.DictReader` (strings) or as
written by :mod:`marla.metrics.writer` (typed); both are accepted.

Training and evaluation episodes are always separated by the ``is_eval``
column (:func:`split_training_evaluation`): learning curves use training
episodes only, evaluation metrics use evaluation episodes only. (The Stage-7
study once mixed periodic evaluation episodes into a training curve.)

Undefined ratios are ``None``, never 0 (e.g. cost per successful episode
with no successful episode, episode length given success without success).
"""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import mean, pvariance


def _bool(value) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes")


def _float(value) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def _ratio(num: float, den: float) -> float | None:
    return None if den == 0 else num / den


def split_training_evaluation(episode_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """``(training, evaluation)`` episodes by the ``is_eval`` flag. A row
    without the flag is an error -- guessing would reintroduce contamination."""
    training, evaluation = [], []
    for row in episode_rows:
        flag = _bool(row.get("is_eval"))
        if flag is None:
            raise ValueError(f"episode row without is_eval: {row.get('episode_id')}")
        (evaluation if flag else training).append(row)
    return training, evaluation


def rq1_episode_metrics(episodes: list[dict]) -> dict:
    """Performance and autonomy over one set of episodes (one run, one mode)."""
    n = len(episodes)
    success = [_bool(e.get("successful_finish")) or False for e in episodes]
    objective = [_bool(e.get("objective_reached")) or False for e in episodes]
    finished = [e.get("finish_reason") == "finish" for e in episodes]
    lengths = [_float(e.get("environment_steps")) for e in episodes]
    successes = sum(success)
    return {
        "episodes": n,
        "success_rate": _ratio(successes, n),
        "objective_reached_rate": _ratio(sum(objective), n),
        "premature_finish_rate": _ratio(sum(f and not s for f, s in zip(finished, success)), n),
        "timeout_rate": _ratio(sum(not f for f in finished), n),
        "mean_episode_length": _mean(lengths),
        "mean_episode_length_given_success": _mean([l for l, s in zip(lengths, success) if s]),
        "mean_benchmark_return": _mean(_float(e.get("benchmark_return", e.get("nasimemu_return"))) for e in episodes),
        "mean_training_return": _mean(_float(e.get("training_return")) for e in episodes),
        "mean_finish_delay": _mean(_float(e.get("finish_delay_steps")) for e, s in zip(episodes, success) if s),
        "consultations_per_episode": _mean(_float(e.get("consultation_count")) for e in episodes),
    }


def learning_curve(episode_rows: list[dict], key: str = "rollout") -> list[dict]:
    """Per-rollout training metrics from TRAINING episodes only."""
    training, _ = split_training_evaluation(episode_rows)
    groups: dict = defaultdict(list)
    for e in training:
        groups[int(float(e[key]))].append(e)
    return [{"rollout": r, **rq1_episode_metrics(groups[r])} for r in sorted(groups)]


def _relative_progress_bin(step: float, length: float, bins: int) -> int:
    if length <= 1:
        return 0
    return min(bins - 1, int(bins * step / length))


def rq2_decision_metrics(decisions: list[dict], episode_lengths: dict | None = None, bins: int = 10) -> dict:
    """Consultation, trust, entropy, adoption and influence over CONTINUE decisions."""
    cont = [d for d in decisions if not _bool(d.get("stop_selected"))]
    queried = [d for d in cont if _bool(d.get("queried"))]
    accepted = [d for d in queried if d.get("response_status") == "accepted"]
    betas = [_float(d.get("beta")) for d in accepted if _float(d.get("beta")) is not None]
    progress = [0] * bins
    if episode_lengths:
        for d in queried:
            length = episode_lengths.get(d.get("episode_id"))
            if length:
                progress[_relative_progress_bin(_float(d["environment_step"]), float(length), bins)] += 1
    return {
        "continue_decisions": len(cont),
        "consultations": len(queried),
        "consultation_rate": _ratio(len(queried), len(cont)),
        "mean_query_probability": _mean(_float(d.get("query_probability")) for d in cont),
        "mean_strategy_query_probability": _mean(_float(d.get("strategy_query_probability")) for d in cont),
        "trust_mean": _mean(betas),
        "trust_variance": pvariance(betas) if len(betas) > 1 else None,
        "advice_scale_values": sorted({round(_float(d["alpha"]), 12) for d in accepted if _float(d.get("alpha")) is not None}),
        "effective_advice_weight_mean": _mean(_float(d.get("effective_advice_weight")) for d in accepted),
        "conditional_base_entropy_mean": _mean(_float(d.get("conditional_base_entropy")) for d in cont),
        "conditional_final_entropy_mean": _mean(_float(d.get("conditional_final_entropy")) for d in cont),
        "conditional_base_normalized_entropy_mean": _mean(_float(d.get("conditional_base_normalized_entropy")) for d in cont),
        "ordinary_action_count_mean": _mean(_float(d.get("ordinary_action_count")) for d in cont),
        "consulted_subset_size_mean": _mean(_float(d.get("consulted_candidate_action_count")) for d in queried),
        "distinct_scores_mean": _mean(_float(d.get("plan_maker_distinct_scores")) for d in accepted),
        "top_tie_count_mean": _mean(_float(d.get("plan_maker_top_tie_count")) for d in accepted),
        "rejection_rate": _ratio(sum(d.get("response_status") != "accepted" for d in queried), len(queried)),
        "adoption_rate_top_set": _ratio(sum(bool(_bool(d.get("adopted_top_set"))) for d in accepted), len(accepted)),
        "adoption_rate_first_index_historical": _ratio(
            sum(bool(_bool(d.get("adopted_first_index_top"))) for d in accepted), len(accepted)),
        "mean_total_variation": _mean(_float(d.get("advice_total_variation")) for d in accepted),
        "mean_kl_final_base": _mean(_float(d.get("advice_kl_final_base")) for d in accepted),
        "mean_top_set_probability_change": _mean(_float(d.get("top_set_probability_change")) for d in accepted),
        "top_action_changed_rate": _ratio(
            sum(bool(_bool(d.get("conditional_top_action_changed"))) for d in accepted), len(accepted)),
        "consultations_by_relative_progress": progress if episode_lengths else None,
    }


def rq3_cost_metrics(episodes: list[dict], decisions: list[dict], training_gpu_hours: float | None = None,
                     training_cpu_hours: float | None = None) -> dict:
    """Computational expenditure; undefined ratios are None."""
    queried = [d for d in decisions if _bool(d.get("queried"))]
    latencies = sorted(_float(d.get("response_latency_ms")) / 1000.0 for d in queried
                       if _float(d.get("response_latency_ms")) is not None)
    actual = sum(_float(d.get("response_latency_ms")) / 1000.0 for d in queried
                 if _float(d.get("response_latency_ms")) is not None and not _bool(d.get("plan_maker_cache_hit")))
    equivalent = sum(latencies)
    successes = sum(bool(_bool(e.get("successful_finish"))) for e in episodes)
    n = len(episodes)

    def pct(q):
        if not latencies:
            return None
        pos = (len(latencies) - 1) * q
        lo, hi = math.floor(pos), math.ceil(pos)
        return latencies[lo] + (latencies[hi] - latencies[lo]) * (pos - lo)

    exhausted = [_bool(e.get("budget_exhausted")) for e in episodes if _bool(e.get("budget_exhausted")) is not None]
    allowance = [_float(e.get("budget_allowance_gpu_seconds")) for e in episodes
                 if _float(e.get("budget_allowance_gpu_seconds")) is not None]
    consumed = [_float(e.get("budget_consumed_gpu_seconds")) for e in episodes
                if _float(e.get("budget_consumed_gpu_seconds")) is not None]
    tokens = [_float(d.get("plan_maker_total_tokens")) for d in queried if _float(d.get("plan_maker_total_tokens")) is not None]
    return {
        "evaluation_equivalent_gpu_seconds": equivalent,
        "evaluation_actual_inference_gpu_seconds": actual,
        "gpu_seconds_per_episode": _ratio(equivalent, n),
        "gpu_seconds_per_successful_episode": _ratio(equivalent, successes),
        "latency_mean_seconds": _mean(latencies),
        "latency_p50_seconds": pct(0.5), "latency_p90_seconds": pct(0.9), "latency_p95_seconds": pct(0.95),
        "total_tokens": sum(tokens) if tokens else None,
        "budget_utilization": _ratio(sum(consumed), sum(allowance)) if allowance else None,
        "budget_exhaustion_rate": _ratio(sum(exhausted), len(exhausted)) if exhausted else None,
        "training_gpu_hours": training_gpu_hours,
        "training_cpu_hours": training_cpu_hours,
        "amortized_gpu_hours_per_evaluation_episode": (
            _ratio((training_gpu_hours or 0.0) + equivalent / 3600.0, n) if training_gpu_hours is not None else None
        ),
    }
