import math

import pytest
import torch

from marla.learning.advice import subnet_discouragement_shift
from marla.metrics.advisory_quality import (
    classify_discouragement_case,
    cluster_bootstrap_mean,
    discouragement_mass_shift,
    kendall_tau_b,
    pairwise_auc,
    score_advice,
    tie_averaged_top1,
    uniform_base_mass_shift,
)


def test_top1_breaks_ties_uniformly():
    assert tie_averaged_top1({"a": 0.9, "b": 0.1}, {"a"}) == 1.0
    assert tie_averaged_top1({"a": 0.9, "b": 0.9, "c": 0.1}, {"a"}) == 0.5
    assert tie_averaged_top1({"a": 0.5, "b": 0.5, "c": 0.5}, {"c"}) == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        tie_averaged_top1({}, set())


def test_pairwise_auc_counts_ties_as_half():
    assert pairwise_auc([0.9, 0.8], [0.1]) == 1.0
    assert pairwise_auc([0.1], [0.9]) == 0.0
    assert pairwise_auc([0.5], [0.5, 0.1]) == 0.75
    assert pairwise_auc([], [0.1]) is None and pairwise_auc([0.1], []) is None


def test_kendall_tau_b_matches_known_values():
    assert kendall_tau_b([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert kendall_tau_b([1, 1, 1], [1, 2, 3]) is None
    # one tie in y: C=2, D=0, ties_y=1 -> 2 / sqrt(3 * 2)
    assert kendall_tau_b([1, 2, 3], [1, 2, 2]) == pytest.approx(2 / math.sqrt(6))
    scipy_stats = pytest.importorskip("scipy.stats")
    x, y = [0.1, 0.4, 0.4, 0.9, 0.2, 0.7], [0.2, 0.5, 0.1, 0.9, 0.2, 0.6]
    assert kendall_tau_b(x, y) == pytest.approx(scipy_stats.kendalltau(x, y).statistic)
    with pytest.raises(ValueError):
        kendall_tau_b([1, 2], [1])


def test_discouragement_case_definitions():
    case = classify_discouragement_case({"1": 0, "2": 1}, 1, consulted_action_count=3, ordinary_action_count=8)
    assert case.warranted and not case.inert
    case = classify_discouragement_case({"1": 1, "2": 0}, "1", 3, 8)
    assert not case.warranted
    # nothing left anywhere: discouraging the subnet is not warranted (FINISH is the stop head's job)
    assert not classify_discouragement_case({"1": 0, "2": 0}, 1, 3, 8).warranted
    assert classify_discouragement_case({"1": 0, "2": 1}, 1, 8, 8).inert


def test_mass_shift_uses_the_policy_shift_and_matches_the_closed_form():
    consulted = [0, 1, 2]
    for d, strength, beta in ((0.0, 2.0, 1.0), (0.5, 2.0, 1.0), (1.0, 2.0, 0.3), (1.0, 4.0, 1.0)):
        assert discouragement_mass_shift([0.0] * 8, consulted, d, strength, beta) == pytest.approx(
            uniform_base_mass_shift(3, 8, d, strength, beta), abs=1e-12)
    # equals the mass the policy's own shifted logits move
    logits = torch.tensor([1.0, -0.5, 0.2, 0.3, 2.0, -1.0], dtype=torch.float64)
    index = torch.tensor([1, 2])
    shift = subnet_discouragement_shift(6, index, torch.tensor(0.7, dtype=torch.float64), 2.0)
    expected = torch.softmax(logits, 0)[index].sum() - torch.softmax(logits - 0.5 * shift, 0)[index].sum()
    assert discouragement_mass_shift(logits, [1, 2], 0.7, 2.0, beta=0.5) == pytest.approx(float(expected))
    assert discouragement_mass_shift(logits, [1, 2], 0.7, 2.0) > 0


def test_mass_shift_is_zero_when_no_shift_is_applied():
    assert discouragement_mass_shift([0.0, 1.0], [0, 1], 1.0, 2.0) == 0.0  # inert
    assert uniform_base_mass_shift(2, 2, 1.0, 2.0) == 0.0
    assert discouragement_mass_shift([0.0, 1.0], [0], None, 2.0) == 0.0
    assert uniform_base_mass_shift(1, 2, None, 2.0) == 0.0
    assert discouragement_mass_shift([0.0, 1.0], [0], 1.0, 0.0) == 0.0


def test_score_advice_measures():
    scores = {"scan_a": 0.9, "exploit_b": 0.9, "exploit_c": 0.2, "privesc_d": 0.1}
    types = {"scan_a": "subnet_scan", "exploit_b": "exploit", "exploit_c": "exploit", "privesc_d": "privilege_escalation"}
    quality = score_advice(scores, productive={"exploit_b", "privesc_d"}, action_types=types, failed_before={"exploit_c"})
    assert quality.top1_productive == 0.5
    # productive (0.9, 0.1) vs unproductive (0.9, 0.2): 0.5 + 1 + 0 + 0 over 4 pairs
    assert quality.score_auc_productive == pytest.approx(1.5 / 4)
    assert quality.top1_repeats_failed == 0.0
    assert quality.failed_action_score_gap == pytest.approx(0.2 - (0.9 + 0.9 + 0.1) / 3)
    assert quality.top1_redundant_scan == 1.0
    assert quality.top1_type == {"subnet_scan": 0.5, "exploit": 0.5}
    plain = score_advice({"x": 0.3, "y": 0.6}, {"y"}, {"x": "exploit", "y": "exploit"})
    assert plain.top1_repeats_failed is None and plain.failed_action_score_gap is None
    assert plain.top1_redundant_scan is None and plain.to_dict()["top1_productive"] == 1.0


def test_cluster_bootstrap_resamples_whole_clusters():
    values = {"e1": [1.0, 1.0, 1.0], "e2": [0.0], "e3": [-1.0, 0.0]}
    result = cluster_bootstrap_mean(values, resamples=500, seed=3)
    assert result["mean"] == pytest.approx(2 / 6)
    assert result["observations"] == 6 and result["clusters"] == 3
    assert result["positive"] == 3 and result["negative"] == 1
    low, high = result["ci95"]
    assert -1.0 <= low <= result["mean"] <= high <= 1.0
    assert cluster_bootstrap_mean(values, resamples=500, seed=3) == result
    # a constant difference has a degenerate interval
    assert cluster_bootstrap_mean({"a": [0.2], "b": [0.2, 0.2]})["ci95"] == pytest.approx([0.2, 0.2])
    assert cluster_bootstrap_mean({}) is None and cluster_bootstrap_mean({"a": []}) is None
