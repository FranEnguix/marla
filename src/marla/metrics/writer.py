"""Writes the run directory (spec section 21): metadata.json, episodes.csv,
decisions.csv, rollouts.csv, updates.csv, summary.json, config.yaml,
checkpoint_last.pt / checkpoint_best.pt.

Two write paths:

- **Incremental** (used by the real ``marla run`` path, via
  ``learning.trainer.run_training_loop``): :func:`initialize_run_directory`
  runs once at the very start of a run (config.yaml, a provisional
  metadata.json with ``status: "running"``, and every CSV's header row);
  :func:`append_rollout_metrics` runs once after every completed rollout,
  appending that rollout's episodes/decisions/rollout/update rows;
  :func:`finalize_run_directory` runs once at shutdown (final metadata.json,
  summary.json, checkpoint). This is what makes an interrupted long run's
  results resilient (spec section 2): everything up to the last completed
  rollout is already safely on disk no matter how the process ends.
- **Single-shot** (:func:`write_run_artifacts`): writes every artifact at
  once from a fully in-memory :class:`~marla.learning.trainer.TrainingResult`
  -- used directly by tests and any caller that never wired up incremental
  writing (e.g. ``run_training_loop`` called without a ``run_dir``).

Some spec-listed decisions.csv columns are never populated in this release
and are intentionally omitted rather than always-empty: ``schema_revision_count``
(the Gatekeeper's per-request revision count is never reported back to the
RL Orchestrator -- doing so would need a wire-protocol change to the
ADVISORY_RESPONSE artifact), ``action_success`` (NASimEmu's reward doesn't
expose a distinct success/failure signal separate from the reward value
itself, and inventing a generic boolean was explicitly rejected), and
``artifact_path`` (spec's ``artifacts/plan_maker/<request-id>.json`` full
request/response dump isn't implemented -- ``marla run --debug`` writes
comparable query/response text files to ``debug/<run_id>/`` instead).
``updates.csv``'s old ``checkpoint_id`` column is dropped for the same
reason: this module no longer checkpoints per-update at all (see
:mod:`marla.learning.checkpoint`'s ``checkpoint_last.pt``/``checkpoint_best.pt``).
"""

from __future__ import annotations

import csv
import dataclasses
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml

from marla.config.loader import config_hash, redacted_config_dict
from marla.config.models import Config
from marla.environment.action_compatibility import CompatibilityStatus, compatibility_status_from_vector
from marla.environment.consultation_scope import (
    extract_action_subnet,
    select_consulted_actions,
    select_consulted_subnet,
)
from marla.learning.checkpoint import save_checkpoint
from marla.learning.decision import hierarchical_action_probabilities
from marla.learning.masking import masked_entropy
from marla.learning.ppo import completion_prediction_metrics, stop_probability_metrics
from marla.learning.query_gate import compute_top_two_margin
from marla.learning.rollout import EpisodeSummary, StepRecord
from marla.learning.trainer import TrainingResult
from marla.monitoring.carbon import write_carbon_summary
from marla.messaging.telemetry import MessageEvent, MessageEventLog
from marla.monitoring.resources import ResourceMonitor, ResourceSample, machine_report
from marla.metrics.accumulators import ConsultationStats
from marla.runtime.device import ResolvedDevice
from marla.utils.versions import code_provenance, collect_dependency_versions, git_commit, python_version

_EPISODES_FIELDS = [
    "run_id", "variant", "episode_id", "seed", "scenario", "goal_success", "nasimemu_return",
    "training_return", "benchmark_return", "environment_steps", "rl_decisions", "steps_to_goal",
    "finish_step", "finish_delay_steps", "episode_seconds", "consultation_count", "consultation_cost",
    "schema_rejection_count", "finish_reason", "rollout", "is_eval",
    # objective_reached is independent of FINISH (spec: "objective_reached
    # no longer requires FINISH"); successful_finish/episode_success both
    # require an explicit FINISH while the objective holds (identical to
    # each other and to the deprecated goal_success above -- see
    # EpisodeSummary's own docstring for why goal_success is kept, not
    # removed). sensitive_targets_*_final are the simulator's real state at
    # episode end (whichever way it ended), not a running/cached value.
    "objective_reached", "successful_finish", "episode_success",
    "sensitive_targets_total", "sensitive_targets_with_root_final", "sensitive_targets_remaining_final",
    # Reward decomposition: nasimemu_return/benchmark_return = native_return
    # (NASimEmu's own per-action rewards) + finish_reward (MARLA's synthetic
    # FINISH reward); training_return additionally subtracts consultation costs.
    "finish_reward", "native_return", "target_completion_fraction",
    # Scenario provenance (realization seed after regeneration, explicit seed
    # collection row) and consultation resource bookkeeping.
    "realization_seed", "regeneration_attempt", "seed_collection_index", "seed_collection_split",
    "scenario_fingerprint", "plan_maker_cache_hits",
    "budget_allowance_gpu_seconds", "budget_consumed_gpu_seconds", "budget_remaining_gpu_seconds",
    "budget_exhausted", "budget_exhausted_at_step", "budget_refused_consultations", "budget_overshoot_gpu_seconds",
    "budget_ceiling_semantics", "budget_logical_consultations", "budget_cache_replays",
    "budget_physical_inference_gpu_seconds", "budget_equivalent_inference_gpu_seconds", "budget_largest_single_charge_gpu_seconds", "budget_unused_gpu_seconds",
]

_DECISIONS_FIELDS = [
    "run_id", "global_environment_step", "rollout", "episode_id", "environment_step", "observation_id",
    # Multi-environment PPO collection (spec: the 2048-transition, 4-
    # independent-environment-stream ablation) -- which of N independent
    # environment streams this decision came from, spec section 41's
    # per-environment diagnostics. None for every single-environment run
    # (the default, unchanged) -- see StepRecord.env_index's own docstring.
    "env_index",
    "legal_action_count", "selected_action_id", "selected_action_type",
    # Probabilities/ranks/entropies below are over the COMPLETE hierarchical
    # distribution (FINISH = p_stop, ordinary a = (1 - p_stop) * pi_action(a));
    # base_top_two_margin is over the ordinary-action logits only.
    "base_policy_entropy", "base_top_two_margin", "selected_action_base_probability",
    "selected_action_final_probability", "selected_action_base_rank", "selected_action_final_rank",
    # Hierarchical stop decision and completion predictor (collection time).
    # completion_label is the decision-time simulator truth
    # (== objective_satisfied_before_action), used only as the predictor's
    # training target; completion_probability is None when it is disabled.
    "stop_probability", "stop_selected", "completion_probability", "completion_label",
    "final_policy_entropy", "base_top_action_id", "final_top_action_id",
    "critic_value", "gae_advantage", "return_target",
    "nasimemu_reward", "training_reward", "consultation_cost",
    "objective_satisfied", "objective_became_satisfied", "terminated", "truncated",
    "new_hosts_discovered", "new_subnets_discovered", "new_services_confirmed", "new_processes_confirmed",
    "access_gain",
    "sensitive_targets_total", "sensitive_targets_with_root", "sensitive_targets_remaining",
    "query_probability", "queried", "request_id", "response_status", "response_latency_ms",
    "plan_maker_top_action_id", "selected_action_plan_maker_rank", "beta", "alpha",
    "advice_changed_top_action",
    "plan_maker_input_tokens", "plan_maker_output_tokens", "plan_maker_total_tokens", "plan_maker_reasoning_tokens",
    # Plan Maker KV-cache path/capacity/required context and the headroom
    # (capacity - required; negative = the request fell back to the slow
    # dynamic cache). Empty when not queried or for cache replays.
    "plan_maker_kv_cache_path", "plan_maker_kv_cache_capacity_tokens", "plan_maker_context_required_tokens",
    "plan_maker_kv_cache_headroom_tokens",
    "plan_maker_history_length", "predicted_information_gain", "steps_since_progress",
    "plan_maker_subnet_discouragement", "subnet_discouragement_applied",
    "consulted_subnet_probability", "consulted_subnet_probability_before_discouragement",
    # Subnet-scoped consultation (spec sections 2-23): consultation_scope/
    # consulted_subnet/consulted_candidate_action_count/
    # consultation_action_reduction_ratio are None on a non-queried
    # decision -- nothing was consulted, not a missing measurement.
    # global_candidate_action_count is None on a non-queried decision too
    # (equal to legal_action_count above whenever it IS populated; not
    # duplicated there to avoid two columns carrying the same value).
    "consultation_scope", "consulted_subnet", "global_candidate_action_count",
    "consulted_candidate_action_count", "consultation_action_reduction_ratio",
    # Size of the subnet a consultation WOULD send on this decision (the
    # deterministic routing of marla.environment.consultation_scope applied to
    # the base logits), on every CONTINUE decision whether or not it was
    # queried; None for FINISH. Cost diagnostic for the condition B
    # calibration (marla.campaign.calibration, request_size_latency_model);
    # equals consulted_candidate_action_count on queried decisions.
    "routing_candidate_action_count",
    "selected_action_in_consulted_subnet", "base_top_action_subnet", "final_top_action_subnet",
    # Action/target compatibility (spec sections 14-15) -- all driven by the
    # single authoritative marla.environment.action_compatibility helper, so
    # these can never drift from the encoder's own input features or the
    # probability-mass diagnostics below. service/process/os match/mismatch
    # fields are None (never a misleading False) whenever the selected
    # action has no such requirement at all -- e.g. a scan or FINISH, or an
    # exploit's os field when the action requires no OS.
    "selected_action_known_service_match", "selected_action_known_process_match",
    "selected_action_known_os_match", "selected_action_known_os_mismatch",
    "selected_action_visible_preconditions_status",
    "base_compatible_action_probability_mass", "final_compatible_action_probability_mass",
    # FINISH diagnostics (does the policy assign high FINISH probability
    # once the objective is already satisfied?). objective_satisfied_before_action
    # / sensitive_targets_*_before_action are DIAGNOSTIC SIMULATOR TRUTH,
    # queried at decision time (before this step's action was applied) --
    # never fed to the policy as input; see marla.environment.visible_facts
    # for what it is actually allowed to see. This is a different question
    # from objective_satisfied/objective_became_satisfied above, which
    # describe the state AFTER this step's action.
    "objective_satisfied_before_action",
    "sensitive_targets_remaining_before_action", "sensitive_targets_with_root_before_action",
    # base_/final_finish_* mirror the existing selected_action_base/final_*
    # fields but for the one FINISH action specifically, regardless of
    # whether FINISH was selected. Ranks: 1 = highest probability/logit.
    # base_finish_probability == final_finish_probability == stop_probability
    # always: advice reshapes only the conditional ordinary-action
    # distribution, never p_stop.
    "base_finish_probability", "final_finish_probability",
    "base_finish_rank", "final_finish_rank",
    "base_finish_is_argmax", "final_finish_is_argmax",
    "finish_selected",
    # Observable subnet-exploration progress (spec sections 3-24) --
    # decision-time, visible-only (marla.environment.visible_facts
    # .VisibleNetworkExploration): known_subnets_total is the size of the
    # currently-KNOWN subnet set, never the true scenario subnet count.
    "known_subnets_total_before_action", "known_subnets_scanned_before_action",
    "known_subnets_unscanned_before_action", "fraction_known_subnets_scanned_before_action",
    "known_exploration_frontier_remaining_before_action",
    # ...of which a visible host could launch a subnet scan now (reachable,
    # compromised, >= USER) -- the exploration-aware stop head's u_accessible.
    "known_subnets_unscanned_accessible_before_action",
    # Visible-only target-completion evidence (None when no sensitive
    # target is visible yet -- see all_visible_sensitive_targets_rooted's
    # own docstring) paired with has_visible_sensitive_target so a reader
    # can tell "nothing visible yet" apart from "everything visible is
    # rooted" without guessing from a bare boolean.
    "has_visible_sensitive_target_before_action", "all_visible_sensitive_targets_rooted_before_action",
    # Evidence and host-action history of the selected action, decision-time
    # and observation-derived (marla.environment.action_context) -- recorded
    # for every run whether or not the policy receives these features. None
    # where undefined: FINISH (no target, no action run), a non-scan's
    # scan_information_available, an action without a service requirement's
    # required_service_status, never-attempted actions' since-last-attempt
    # fields, and failed_on_other_host for anything but exploit/privesc.
    # evidence_status/required_service_status: confirmed | unknown |
    # contradicted (observed absent or different) | not_applicable.
    "selected_action_evidence_status", "selected_action_required_service_status",
    "selected_action_service_information_available", "selected_action_scan_information_available",
    "selected_action_prior_attempts", "selected_action_prior_unproductive_attempts",
    "selected_action_target_changed_since_last_attempt", "selected_action_unproductive_repeat",
    "selected_action_failed_on_other_host",
    # Observable outcome of the selected action: the auxiliary observation
    # row's success flag, whether the visible observation changed, and the
    # failure category (none | connection_error | permission_error |
    # stochastic | unspecified).
    "selected_action_succeeded", "selected_action_productive", "selected_action_failure_category",
    # IJCAI research measurements (marla.metrics.advice_influence), over the
    # CONDITIONAL ordinary-action distributions given CONTINUE -- unlike
    # base_policy_entropy/final_policy_entropy above, which are hierarchical
    # (FINISH included). None on FINISH decisions. Adoption is tie-aware:
    # adopted_top_set is True when the executed action is ANY action sharing
    # the highest Plan Maker score; plan_maker_top_action_id /
    # selected_action_plan_maker_rank above keep the historical first-index
    # convention for compatibility only.
    "ordinary_action_count", "conditional_base_entropy", "conditional_base_normalized_entropy",
    "conditional_final_entropy", "conditional_final_normalized_entropy", "conditional_entropy_change",
    "advice_total_variation", "advice_kl_final_base", "conditional_top_action_changed",
    "plan_maker_distinct_scores", "plan_maker_top_tie_count",
    "top_set_base_probability", "top_set_final_probability", "top_set_probability_change",
    "adopted_top_set", "adopted_first_index_top",
    "effective_advice_weight",
    # Experimental-control bookkeeping (None outside such evaluations).
    "query_source", "strategy_query_probability", "budget_refused", "budget_remaining_gpu_seconds",
    "plan_maker_cache_hit",
]

_PROBE_DIAGNOSTIC_FIELDS = [
    "action_entropy_before_update", "action_entropy_after_update", "action_entropy_change",
    "mean_finish_probability_before_update", "mean_finish_probability_after_update", "finish_probability_change",
    "max_finish_probability_before_update", "max_finish_probability_after_update",
    "mean_finish_probability_objective_reached_before_update", "mean_finish_probability_objective_reached_after_update",
    "mean_finish_probability_objective_not_reached_before_update", "mean_finish_probability_objective_not_reached_after_update",
    "mean_max_action_probability_before_update", "mean_max_action_probability_after_update",
    "max_max_action_probability_before_update", "max_max_action_probability_after_update",
    "mean_abs_logit_before_update", "mean_abs_logit_after_update",
    "max_abs_logit_before_update", "max_abs_logit_after_update",
    "value_prediction_mean_before_update", "value_prediction_mean_after_update",
    "value_prediction_std_before_update", "value_prediction_std_after_update",
    "value_prediction_min_before_update", "value_prediction_min_after_update",
    "value_prediction_max_before_update", "value_prediction_max_after_update",
    "mean_finish_probability_state_N_before_update", "mean_finish_probability_state_N_after_update",
    "finish_probability_state_N_change",
    "mean_finish_probability_state_I_before_update", "mean_finish_probability_state_I_after_update",
    "finish_probability_state_I_change",
    "mean_finish_probability_state_C_before_update", "mean_finish_probability_state_C_after_update",
    "finish_probability_state_C_change",
    "finish_probability_count_state_N_before_update", "finish_probability_count_state_N_after_update",
    "finish_probability_count_state_I_before_update", "finish_probability_count_state_I_after_update",
    "finish_probability_count_state_C_before_update", "finish_probability_count_state_C_after_update",
    "mean_max_action_probability_state_N_before_update", "mean_max_action_probability_state_N_after_update",
    "mean_max_action_probability_state_I_before_update", "mean_max_action_probability_state_I_after_update",
    "mean_max_action_probability_state_C_before_update", "mean_max_action_probability_state_C_after_update",
    "mean_entropy_state_N_before_update", "mean_entropy_state_N_after_update",
    "mean_entropy_state_I_before_update", "mean_entropy_state_I_after_update",
    "mean_entropy_state_C_before_update", "mean_entropy_state_C_after_update",
    "mean_value_state_N_before_update", "mean_value_state_N_after_update",
    "mean_value_state_I_before_update", "mean_value_state_I_after_update",
    "mean_value_state_C_before_update", "mean_value_state_C_after_update",
    "mean_abs_logit_state_N_before_update", "mean_abs_logit_state_N_after_update",
    "mean_abs_logit_state_I_before_update", "mean_abs_logit_state_I_after_update",
    "mean_abs_logit_state_C_before_update", "mean_abs_logit_state_C_after_update",
    "decision_count_state_N_before_update", "decision_count_state_N_after_update",
    "decision_count_state_I_before_update", "decision_count_state_I_after_update",
    "decision_count_state_C_before_update", "decision_count_state_C_after_update",
]
# Field names produced by learning.trainer._diff_policy_probe -- the one
# before/after-a-PPO-update probe schema, shared verbatim by BOTH the
# actor-update probe (used unprefixed in _ROLLOUTS_FIELDS below) and the
# critic-refinement-phase probe (used with a "refinement_" prefix, spec
# section 26 -- kept distinct so the two comparisons, "did the actor
# update change this" vs. "did critic-only refinement change this", can
# never be confused in one CSV row).

_ROLLOUTS_FIELDS = [
    "run_id", "rollout", "environment_steps_total", "steps_collected", "episodes_finished",
    "mean_nasimemu_reward", "std_nasimemu_reward", "mean_training_reward", "std_training_reward",
    "mean_critic_value", "mean_return_target", "mean_advantage", "std_advantage", "mean_abs_advantage",
    "mean_query_probability", "actual_query_rate", "mean_beta",
    "collection_seconds", "optimization_seconds", "evaluation_seconds",
    # Rollout-level aggregates of the per-decision compatibility fields
    # above (spec section 19) -- mean_*_compatible_action_probability_mass
    # average that decision's scalar mass over every step in the rollout;
    # the three selected_*_rate fields share one denominator, "every step
    # in the rollout whose selected action's status is defined" (i.e. every
    # step -- FINISH/scans get NOT_APPLICABLE, which is its own rate, not
    # excluded from the denominator), so the four rates
    # (confirmed_compatible/contradicted/unknown/not_applicable) always sum
    # to 1.0 over the rollout.
    "mean_base_compatible_action_probability_mass", "mean_final_compatible_action_probability_mass",
    "selected_confirmed_compatible_rate", "selected_contradicted_rate", "selected_unknown_rate",
    "selected_not_applicable_rate",
    # Applicable-actions-only versions of the three rates above: same
    # numerators, but the denominator is restricted to decisions where the
    # selected action's compatibility status is actually meaningful (i.e.
    # NOT_APPLICABLE selections -- scans, FINISH -- are excluded from the
    # denominator entirely, not folded into it). These three sum to 1.0
    # over "applicable" decisions only; the un-suffixed rates above are
    # unchanged and still sum to 1.0 over EVERY decision (including
    # not_applicable ones) -- both denominators are kept, documented, and
    # neither silently replaces the other.
    "selected_confirmed_compatible_rate_applicable_actions",
    "selected_contradicted_rate_applicable_actions",
    "selected_unknown_rate_applicable_actions",
    # FINISH diagnostics (spec: "does the policy assign high FINISH
    # probability once the objective is already satisfied?"), partitioned
    # by objective_satisfied_before_action -- the DECISION-TIME truth, not
    # the post-action objective_satisfied field -- since the question is
    # about the state the policy actually saw when it made this decision.
    # Each _objective_reached/_objective_not_reached pair shares that
    # split's own denominator (the count of decisions in that partition);
    # null (never 0.0) when a partition has zero decisions this rollout.
    "mean_base_finish_probability_objective_not_reached", "mean_base_finish_probability_objective_reached",
    "mean_final_finish_probability_objective_not_reached", "mean_final_finish_probability_objective_reached",
    "base_finish_argmax_rate_objective_not_reached", "base_finish_argmax_rate_objective_reached",
    "final_finish_argmax_rate_objective_not_reached", "final_finish_argmax_rate_objective_reached",
    "finish_selected_rate_objective_not_reached", "finish_selected_rate_objective_reached",
    # Completion predictor and stop head at collection time (decisions of
    # this rollout, labels = decision-time objective_satisfied_before_action).
    # Precision/recall are for the completed class; null when undefined.
    "completion_probability", "completion_prediction_accuracy", "completion_prediction_precision",
    "completion_prediction_recall", "completion_prediction_brier",
    "completion_label_positive_count", "completion_label_negative_count",
    "stop_probability", "stop_probability_when_complete", "stop_probability_when_incomplete",
    # Observable subnet-exploration progress aggregates (spec section 22).
    "mean_fraction_known_subnets_scanned", "mean_known_subnets_unscanned", "known_frontier_remaining_rate",
    # Simple frontier-only FINISH split (not conditioned on target
    # completion) -- a coarser companion to the visible-completion-
    # conditioned pair below.
    "mean_finish_probability_frontier_remaining", "mean_finish_probability_no_frontier",
    # The main new diagnostic (spec section 23): P(FINISH | visible
    # targets complete, frontier=...), using VISIBLE target-completion
    # evidence (all_visible_sensitive_targets_rooted_before_action),
    # never the true objective -- a deliberately different question from
    # the true-objective split above. Restricted to decisions where
    # has_visible_sensitive_target_before_action is True (see that
    # field's own docstring for why "no visible target" must not silently
    # count as "complete"); null when a partition has zero such decisions
    # this rollout. Delta_frontier = the "reached" minus the
    # "not_reached"... i.e. no_frontier minus frontier_remaining value --
    # see research/diagnostics/ppo_learnability for where this is computed.
    "mean_finish_probability_visible_complete_frontier_remaining",
    "mean_finish_probability_visible_complete_no_frontier",
    # Reconnaissance and evidence-based exploitation aggregates of the
    # selected_action_* evidence/history/outcome columns above. Denominators:
    # *_scan_rate / exploit_rate / unproductive_repeat_rate -- every decision;
    # useful/redundant_scan_rate -- scans (productive = the scan changed the
    # visible observation); reconnaissance_before_exploit_rate and the three
    # exploit_with_*_service_rate -- exploits with a service requirement
    # (reconnaissance = the target's services were already revealed);
    # exploit_success_rate -- exploits; host_specific_exploit_accuracy --
    # exploits whose target's services were revealed (share whose required
    # service was confirmed present); different_host_retry_rate --
    # exploit/privesc decisions (share whose same-named action had failed
    # without effect on another host this episode). Null when a denominator
    # is zero.
    "service_scan_rate", "scan_rate", "exploit_rate", "useful_scan_rate", "redundant_scan_rate",
    "reconnaissance_before_exploit_rate", "exploit_with_confirmed_service_rate",
    "exploit_with_unknown_service_rate", "exploit_with_contradicted_service_rate", "exploit_success_rate",
    "host_specific_exploit_accuracy", "unproductive_repeat_rate", "different_host_retry_rate",
    # Rollout-level pre/post-PPO-update policy probe (spec sections 11-14
    # of the seq32-vs-64 collapse investigation, extended with State N/I/C
    # conditioning per sections 9/23 of the no-visible-target-FINISH
    # investigation) -- only populated when a run opts into
    # `collapse_diagnostics=True` (learning.trainer.run_training_loop),
    # None otherwise. Computed by marla.learning.ppo.compute_policy_probe
    # on the exact same stored rollout observations, once before
    # optimize() and once after, so any difference is attributable to
    # that one PPO update alone -- never a fresh environment/simulator
    # query. See learning.trainer._diff_policy_probe and
    # _PROBE_DIAGNOSTIC_FIELDS above.
    *_PROBE_DIAGNOSTIC_FIELDS,
    # The SAME probe schema, applied to the critic-only refinement phase
    # instead (spec section 26 of the critic-refinement investigation):
    # "before" = immediately after the normal actor+critic PPO update,
    # "after" = immediately after critic_refinement_epochs extra
    # value-only passes -- isolates what critic-only refinement itself
    # changes, distinct from what the actor update above changed. Only
    # populated when BOTH `collapse_diagnostics=True` AND
    # `ppo_config.critic_refinement_epochs > 0`; None for every existing
    # run (critic_refinement_epochs defaults to 0).
    *[f"refinement_{field}" for field in _PROBE_DIAGNOSTIC_FIELDS],
]

_UPDATES_FIELDS = [
    "run_id", "update", "rollout", "epoch", "minibatch", "environment_steps",
    "policy_loss", "value_loss", "query_entropy", "action_entropy", "approximate_kl", "clip_fraction",
    "explained_variance", "gradient_norm", "learning_rate",
    # LR-scheduler resume/audit fields (research-readiness alpha: replaces
    # the old ad-hoc linear-only schedule -- see learning/lr_scheduler.py).
    # scheduler_step is the scheduler's own step counter (torch's
    # last_epoch) at the time THIS update ran, i.e. it is 0 for the first
    # PPO update of a fresh run and increments by 1 per completed update.
    "scheduler_type", "scheduler_step",
    # Collapse-autopsy diagnostics (spec sections 15-25 of the seq32-vs-64
    # PPO collapse investigation) -- all read-only summaries of tensors
    # ppo.ppo_update() already computes; none of them change the update
    # itself. "gradient_norm" above is kept unchanged for backward
    # compatibility; grad_norm_before_clip is the same value under its
    # more precise name (torch.nn.utils.clip_grad_norm_'s return value IS
    # the pre-clip total norm), and grad_norm_after_clip is exactly
    # min(grad_norm_before_clip, max_grad_norm) -- see ppo.py's docstring.
    "grad_norm_before_clip", "grad_norm_after_clip",
    "ratio_mean", "ratio_std", "ratio_min", "ratio_max",
    "fraction_ratio_below_clip", "fraction_ratio_above_clip",
    "advantage_mean_raw", "advantage_std_raw", "advantage_min_raw", "advantage_max_raw", "advantage_abs_max_raw",
    "advantage_mean_normalized", "advantage_std_normalized", "advantage_min_normalized", "advantage_max_normalized",
    "return_mean", "return_std", "return_min", "return_max",
    "finish_selected_count", "successful_finish_count", "premature_finish_count",
    "mean_raw_advantage_finish", "max_raw_advantage_finish", "min_raw_advantage_finish",
    "mean_raw_advantage_non_finish", "max_raw_advantage_non_finish",
    "mean_raw_advantage_successful_finish", "mean_raw_advantage_premature_finish",
    "finish_advantage_z_max",
    # Hierarchical policy / completion predictor (current parameters, this
    # minibatch). action_entropy above = stop_entropy + continuation-weighted
    # conditional_action_entropy. completion_prediction_loss is the
    # auxiliary BCE before its loss_coefficient; null when disabled.
    "stop_entropy", "conditional_action_entropy",
    "stop_probability", "stop_probability_when_complete", "stop_probability_when_incomplete",
    "completion_prediction_loss", "completion_positive_class_weight",
    "completion_label_positive_count", "completion_label_negative_count", "completion_label_positive_fraction",
    "completion_probability", "completion_prediction_accuracy", "completion_prediction_precision",
    "completion_prediction_recall", "completion_prediction_brier",
    # policy.information_gain: auxiliary predictor of whether the executed
    # action changed the visible observation (null when disabled).
    "information_gain_loss", "information_gain_samples", "information_gain_accuracy", "information_gain_brier",
    "information_gain_label_rate", "information_gain_mean_prediction",
    # Stop-head training: the stop-entropy weight in force and the optional
    # completion-aware stopping supervision (null when disabled).
    "stop_entropy_coefficient", "stop_supervision_loss", "stop_supervision_states",
    # State-N-conditioned per-minibatch diagnostics (no-visible-target-
    # FINISH collapse investigation, spec sections 26-28). "real_sample_count"
    # names this exactly (this minibatch's true timestep count -- no
    # padding exists anywhere in PPO replay, see ppo.py's module
    # docstring, so this equals the sum of its chunks' real lengths).
    "real_sample_count", "state_N_count", "state_N_finish_count",
    "mean_raw_advantage_state_N_finish", "max_raw_advantage_state_N_finish",
    "mean_normalized_advantage_state_N_finish", "max_normalized_advantage_state_N_finish",
    # Critic-only refinement rows (spec: critic_refinement_epochs > 0 --
    # the State-N critic-calibration collapse investigation). These rows
    # share this same updates.csv (run_id/rollout/environment_steps/
    # learning_rate) but leave every actor-update-only field above blank
    # (epoch/minibatch/policy_loss/approximate_kl/... -- a critic-only
    # step has no actor loss/ratio/KL at all) -- distinguished by having
    # critic_refinement_epoch/minibatch populated instead of epoch/minibatch.
    # Absent entirely (not zero) for any run with critic_refinement_epochs=0.
    "critic_refinement_epoch", "critic_refinement_minibatch",
    "critic_loss_before_refinement", "critic_loss_after_refinement",
    "critic_refinement_grad_norm_before_clip", "critic_refinement_grad_norm_after_clip",
    # Route-switch diagnostics (subnet-scoped consultation routing-semantics
    # audit -- PIECEWISE_EXACT_SEMIGRADIENT, see learning/decision.py's
    # module docstring): how often this update's CURRENT parameters would
    # now route a previously-queried transition to a different subnet than
    # the one actually consulted at collection time. Diagnostic-only --
    # never affects the loss or gradients. route_switch_fraction/
    # mean_routing_margin are blank (not 0) whenever queried_replay_transitions
    # is 0 (nothing queried this minibatch) or the policy is PPO_ONLY
    # (never populated at all).
    "queried_replay_transitions", "route_switch_count", "route_switch_fraction", "mean_routing_margin",
]


def _variant(config: Config) -> str:
    return "assisted" if config.consultation.mode == "learned" else "baseline"


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _ensure_csv_header(path: Path, fieldnames: list[str]) -> None:
    """Creates ``path`` with just a header row, if it doesn't already exist.

    Called once at run start (spec section 2) so even a run that fails
    before completing a single rollout leaves a well-formed (if empty)
    CSV, and so :func:`_append_csv` below never has to re-decide whether a
    header is needed.
    """
    if path.exists():
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fieldnames=fieldnames).writeheader()


def _append_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Appends ``rows`` to an existing (header-only or partially written) CSV."""
    if not rows:
        return
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        for row in rows:
            writer.writerow(row)


def _rank_descending(scores: list[float], index: int) -> int:
    """1-based rank of ``scores[index]`` among ``scores``, ties broken by index order."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order.index(index) + 1


def _extract_action_subnet_defensively(action) -> int | None:
    """``extract_action_subnet`` read defensively for a reporting-only CSV
    column -- a malformed ``target_key`` (never produced by
    ``environment.actions.build_legal_actions`` in production) degrades
    this one field to ``None`` rather than crashing the whole decisions.csv
    write, matching this function's own FINISH-diagnostics fields above.
    """
    try:
        return extract_action_subnet(action)
    except ValueError:
        return None


def _routing_candidate_action_count(record: StepRecord) -> int | None:
    """Candidates a consultation would send on this CONTINUE decision (None for FINISH)."""
    if record.stop_selected or record.base_logits is None or record.base_logits.numel() == 0:
        return None
    if record.consulted_action_indices is not None:
        return len(record.consulted_action_indices)
    try:
        subnet = select_consulted_subnet(record.legal_action_descriptors, record.base_logits.detach().cpu())
        return len(select_consulted_actions(record.legal_action_descriptors, subnet).consulted_actions)
    except ValueError:
        return None


def _decision_row(record: StepRecord, advantage: float, return_target: float) -> dict[str, Any]:
    """Builds one decisions.csv row from a still-live ``StepRecord``.

    Must run before the record's tensors (``base_logits``/``final_logits``/
    ``graph_data``, ...) are discarded -- this is the one place those
    tensors are read at all after collection, and nothing here retains a
    full probability vector: every value extracted is a single scalar
    (entropy, a rank, one indexed probability), computed once while the
    logits are available, per spec section 3.
    """
    action_ids = [a.action_id for a in record.legal_action_descriptors]
    # Complete hierarchical distributions over legal_action_descriptors
    # (FINISH last, probability p_stop; ordinary actions (1 - p_stop) *
    # softmax(logits)) -- "base" without advice, "final" as actually sampled
    # from. Ranks/argmax/entropy/probabilities below are all over these.
    stop_logit = torch.tensor(record.stop_logit, device=record.base_logits.device)
    base_probs = hierarchical_action_probabilities(stop_logit, record.base_logits)
    final_probs = hierarchical_action_probabilities(stop_logit, record.final_logits)
    base_scores = base_probs.tolist()
    final_scores = final_probs.tolist()
    mask = base_probs.new_ones(base_probs.shape)

    base_top_index = max(range(len(base_scores)), key=lambda i: base_scores[i])
    final_top_index = max(range(len(final_scores)), key=lambda i: final_scores[i])
    selected_id = action_ids[record.selected_action_index]
    base_rank = _rank_descending(base_scores, record.selected_action_index)
    final_rank = _rank_descending(final_scores, record.selected_action_index)

    # FINISH diagnostics (spec: "measure P(FINISH) directly, don't infer it
    # from successful_finish_rate"). FINISH is always the last legal action
    # (see marla.environment.actions.count_ordinary_actions); its
    # probability is the stop head's p_stop, identical for base and final
    # (advice reshapes only the conditional ordinary-action distribution).
    finish_index = len(action_ids) - 1
    base_finish_probability = float(base_probs[finish_index])
    final_finish_probability = float(final_probs[finish_index])
    base_finish_rank = _rank_descending(base_scores, finish_index)
    final_finish_rank = _rank_descending(final_scores, finish_index)
    base_finish_is_argmax = finish_index == base_top_index
    final_finish_is_argmax = finish_index == final_top_index
    finish_selected = record.stop_selected

    plan_maker_top_id = None
    plan_maker_rank = None
    selected_action_in_consulted_subnet = None
    consulted_candidate_action_count = None
    consultation_action_reduction_ratio = None
    base_top_action_subnet = _extract_action_subnet_defensively(record.legal_action_descriptors[base_top_index])
    final_top_action_subnet = _extract_action_subnet_defensively(record.legal_action_descriptors[final_top_index])
    if record.plan_maker_scores_in_action_order is not None:
        # Subnet-scoped consultation (spec sections 10/23): pm_scores and
        # record.consulted_action_indices are BOTH in consulted order/scope
        # (length K <= legal_action_count) -- never global-index-aligned,
        # so a local index found within pm_scores must be mapped back
        # through consulted_action_indices before indexing the GLOBAL
        # action_ids list.
        pm_scores = record.plan_maker_scores_in_action_order
        assert record.consulted_action_indices is not None
        assert len(record.consulted_action_indices) == len(pm_scores)
        consulted_candidate_action_count = len(record.consulted_action_indices)
        if record.global_candidate_action_count:
            consultation_action_reduction_ratio = (
                consulted_candidate_action_count / record.global_candidate_action_count
            )
        pm_local_top_index = max(range(len(pm_scores)), key=lambda i: pm_scores[i])
        plan_maker_top_id = action_ids[record.consulted_action_indices[pm_local_top_index]]
        # The PPO-selected action is not guaranteed to be one the Plan
        # Maker actually scored -- sparse advice supplies local evidence,
        # never a hard mask, so the global argmax/sample can still land on
        # an unconsulted action (spec section 16). selected_action_plan_maker_rank
        # is only meaningful (non-None) when it was.
        if record.selected_action_index in record.consulted_action_indices:
            local_selected_index = record.consulted_action_indices.index(record.selected_action_index)
            plan_maker_rank = _rank_descending(pm_scores, local_selected_index)
            selected_action_in_consulted_subnet = True
        else:
            selected_action_in_consulted_subnet = False

    statuses = [
        compatibility_status_from_vector(descriptor.action_type, row)
        for descriptor, row in zip(record.legal_action_descriptors, record.compatibility_features.tolist())
    ]
    selected_status = statuses[record.selected_action_index]
    selected_vec = record.compatibility_features[record.selected_action_index]
    selected_descriptor = record.legal_action_descriptors[record.selected_action_index]
    has_service = selected_descriptor.action_type == "exploit" and bool(selected_vec[0])
    has_process = selected_descriptor.action_type == "privilege_escalation" and bool(selected_vec[0])
    has_os = bool(selected_vec[1])
    base_compatible_mass = float(sum(
        p for p, s in zip(base_probs.tolist(), statuses) if s == CompatibilityStatus.CONFIRMED_COMPATIBLE
    ))
    final_compatible_mass = float(sum(
        p for p, s in zip(final_probs.tolist(), statuses) if s == CompatibilityStatus.CONFIRMED_COMPATIBLE
    ))

    return {
        "run_id": record.run_id,
        "global_environment_step": record.global_environment_step,
        "rollout": record.rollout,
        "episode_id": record.episode_id,
        "environment_step": record.environment_step,
        "observation_id": record.observation_id,
        "env_index": record.env_index,
        "legal_action_count": len(action_ids),
        "selected_action_id": selected_id,
        "selected_action_type": record.selected_action_type,
        "base_policy_entropy": float(masked_entropy(base_probs.clamp_min(1e-12).log(), mask)),
        # Margin of the ordinary-action logits (the query gate's input).
        "base_top_two_margin": float(compute_top_two_margin(record.base_logits)),
        "stop_probability": record.old_stop_probability,
        "stop_selected": record.stop_selected,
        "completion_probability": record.completion_probability,
        # Decision-time simulator truth, the completion predictor's label.
        "completion_label": record.objective_satisfied_before_action,
        "selected_action_base_probability": float(base_probs[record.selected_action_index]),
        "selected_action_final_probability": float(final_probs[record.selected_action_index]),
        "selected_action_base_rank": base_rank,
        "selected_action_final_rank": final_rank,
        "final_policy_entropy": float(masked_entropy(final_probs.clamp_min(1e-12).log(), mask)),
        "base_top_action_id": action_ids[base_top_index],
        "final_top_action_id": action_ids[final_top_index],
        "critic_value": record.critic_value,
        "gae_advantage": advantage,
        "return_target": return_target,
        "nasimemu_reward": record.nasimemu_reward,
        "training_reward": record.training_reward,
        "consultation_cost": record.consultation_cost,
        "objective_satisfied": record.objective_satisfied,
        "objective_became_satisfied": record.objective_became_satisfied,
        "terminated": record.terminated,
        "truncated": record.truncated,
        "new_hosts_discovered": record.state_delta.new_hosts_discovered,
        "new_subnets_discovered": record.state_delta.new_subnets_discovered,
        "new_services_confirmed": record.state_delta.new_services_confirmed,
        "new_processes_confirmed": record.state_delta.new_processes_confirmed,
        "access_gain": int(record.state_delta.access_gain),
        "sensitive_targets_total": record.sensitive_targets_total,
        "sensitive_targets_with_root": record.sensitive_targets_with_root,
        "sensitive_targets_remaining": record.sensitive_targets_remaining,
        "query_probability": record.old_query_probability,
        "queried": record.sampled_query,
        "request_id": record.plan_maker_request_id,
        "response_status": record.plan_maker_response_status,
        "response_latency_ms": record.plan_maker_latency_ms,
        "plan_maker_top_action_id": plan_maker_top_id,
        "selected_action_plan_maker_rank": plan_maker_rank,
        "beta": record.beta,
        "alpha": record.alpha,
        "advice_changed_top_action": (
            action_ids[base_top_index] != action_ids[final_top_index] if record.sampled_query else None
        ),
        "plan_maker_input_tokens": record.plan_maker_input_tokens,
        "plan_maker_output_tokens": record.plan_maker_output_tokens,
        "plan_maker_total_tokens": record.plan_maker_total_tokens,
        "plan_maker_reasoning_tokens": record.plan_maker_reasoning_tokens,
        "plan_maker_kv_cache_path": record.plan_maker_kv_cache_path,
        "plan_maker_kv_cache_capacity_tokens": record.plan_maker_kv_cache_capacity_tokens,
        "plan_maker_context_required_tokens": record.plan_maker_context_required_tokens,
        "plan_maker_kv_cache_headroom_tokens": (
            record.plan_maker_kv_cache_capacity_tokens - record.plan_maker_context_required_tokens
            if record.plan_maker_kv_cache_capacity_tokens is not None
            and record.plan_maker_context_required_tokens is not None
            else None
        ),
        "plan_maker_history_length": record.plan_maker_history_length,
        "predicted_information_gain": record.predicted_information_gain,
        "steps_since_progress": record.steps_since_progress,
        "plan_maker_subnet_discouragement": record.plan_maker_subnet_discouragement,
        "subnet_discouragement_applied": record.subnet_discouragement_applied,
        "consulted_subnet_probability": record.consulted_subnet_probability,
        "consulted_subnet_probability_before_discouragement": record.consulted_subnet_probability_before_discouragement,
        # Subnet-scoped consultation (spec section 23) -- consultation_scope
        # is a fixed literal ("subnet_scoped") rather than a boolean/enum
        # column of its own values, kept for forward-compatible filtering
        # if a future non-subnet scoping mode is ever added; consulted_subnet
        # /consulted_candidate_action_count/consultation_action_reduction_ratio
        # are all None on a non-queried decision (nothing was consulted).
        "consultation_scope": "subnet_scoped" if record.sampled_query else None,
        "consulted_subnet": record.consulted_subnet,
        "global_candidate_action_count": record.global_candidate_action_count,
        "routing_candidate_action_count": _routing_candidate_action_count(record),
        "consulted_candidate_action_count": consulted_candidate_action_count,
        "consultation_action_reduction_ratio": consultation_action_reduction_ratio,
        "selected_action_in_consulted_subnet": selected_action_in_consulted_subnet,
        "base_top_action_subnet": base_top_action_subnet,
        "final_top_action_subnet": final_top_action_subnet,
        "selected_action_known_service_match": bool(selected_vec[2]) if has_service else None,
        "selected_action_known_process_match": bool(selected_vec[3]) if has_process else None,
        "selected_action_known_os_match": bool(selected_vec[4]) if has_os else None,
        "selected_action_known_os_mismatch": bool(selected_vec[5]) if has_os else None,
        "selected_action_visible_preconditions_status": selected_status.value,
        "base_compatible_action_probability_mass": base_compatible_mass,
        "final_compatible_action_probability_mass": final_compatible_mass,
        "objective_satisfied_before_action": record.objective_satisfied_before_action,
        "sensitive_targets_remaining_before_action": record.sensitive_targets_remaining_before_action,
        "sensitive_targets_with_root_before_action": record.sensitive_targets_with_root_before_action,
        "base_finish_probability": base_finish_probability,
        "final_finish_probability": final_finish_probability,
        "base_finish_rank": base_finish_rank,
        "final_finish_rank": final_finish_rank,
        "base_finish_is_argmax": base_finish_is_argmax,
        "final_finish_is_argmax": final_finish_is_argmax,
        "finish_selected": finish_selected,
        "known_subnets_total_before_action": record.known_subnets_total_before_action,
        "known_subnets_scanned_before_action": record.known_subnets_scanned_before_action,
        "known_subnets_unscanned_before_action": (
            record.known_subnets_total_before_action - record.known_subnets_scanned_before_action
        ),
        "fraction_known_subnets_scanned_before_action": (
            record.known_subnets_scanned_before_action / record.known_subnets_total_before_action
            if record.known_subnets_total_before_action > 0
            else 0.0
        ),
        "known_exploration_frontier_remaining_before_action": record.known_exploration_frontier_remaining_before_action,
        "known_subnets_unscanned_accessible_before_action": record.known_subnets_unscanned_accessible_before_action,
        "has_visible_sensitive_target_before_action": record.has_visible_sensitive_target_before_action,
        "all_visible_sensitive_targets_rooted_before_action": record.all_visible_sensitive_targets_rooted_before_action,
        **_action_context_fields(record),
        **_advice_influence_fields(record),
    }


_ADVICE_INFLUENCE_EMPTY = {
    "ordinary_action_count": None, "conditional_base_entropy": None, "conditional_base_normalized_entropy": None,
    "conditional_final_entropy": None, "conditional_final_normalized_entropy": None,
    "conditional_entropy_change": None, "advice_total_variation": None, "advice_kl_final_base": None,
    "conditional_top_action_changed": None, "plan_maker_distinct_scores": None, "plan_maker_top_tie_count": None,
    "top_set_base_probability": None, "top_set_final_probability": None, "top_set_probability_change": None,
    "adopted_top_set": None, "adopted_first_index_top": None,
}


def _advice_influence_fields(record: StepRecord) -> dict[str, Any]:
    from marla.metrics.advice_influence import advice_influence

    fields = dict(_ADVICE_INFLUENCE_EMPTY)
    fields.update({
        "effective_advice_weight": (
            record.beta * record.alpha if record.beta is not None and record.alpha is not None else None
        ),
        "query_source": record.query_source,
        "strategy_query_probability": record.strategy_query_probability,
        "budget_refused": record.budget_refused,
        "budget_remaining_gpu_seconds": record.budget_remaining_gpu_seconds,
        "plan_maker_cache_hit": record.plan_maker_cache_hit,
    })
    if record.stop_selected or record.base_logits.numel() == 0:
        return fields
    advised = record.plan_maker_scores_in_action_order is not None and record.consulted_action_indices is not None
    influence = advice_influence(
        record.base_logits.detach().cpu().double().numpy(),
        record.final_logits.detach().cpu().double().numpy(),
        consulted_indices=list(record.consulted_action_indices) if advised else None,
        local_scores=list(record.plan_maker_scores_in_action_order) if advised else None,
        selected_index=record.selected_action_index,
    )
    fields.update({
        "ordinary_action_count": influence.ordinary_action_count,
        "conditional_base_entropy": influence.base_entropy,
        "conditional_base_normalized_entropy": influence.base_normalized_entropy,
        "conditional_final_entropy": influence.final_entropy,
        "conditional_final_normalized_entropy": influence.final_normalized_entropy,
        "conditional_entropy_change": influence.entropy_change,
        "advice_total_variation": influence.total_variation,
        "advice_kl_final_base": influence.kl_final_base,
        "conditional_top_action_changed": influence.top_action_changed,
        "plan_maker_distinct_scores": influence.distinct_scores,
        "plan_maker_top_tie_count": influence.top_tie_count,
        "top_set_base_probability": influence.top_set_base_mass,
        "top_set_final_probability": influence.top_set_final_mass,
        "top_set_probability_change": influence.top_set_mass_change,
        "adopted_top_set": influence.adopted_top_set,
        "adopted_first_index_top": influence.adopted_first_index_top,
    })
    return fields


def _action_context_fields(record: StepRecord) -> dict[str, Any]:
    """decisions.csv evidence/history/outcome columns (see _DECISIONS_FIELDS)."""
    context = record.selected_action_context
    outcome = record.observed_outcome
    targeted = context is not None and context.service_information_available is not None
    return {
        "selected_action_evidence_status": context.evidence_status if context is not None else None,
        "selected_action_required_service_status": context.required_service_status if context is not None else None,
        "selected_action_service_information_available": (
            context.service_information_available if context is not None else None
        ),
        "selected_action_scan_information_available": (
            context.scan_information_available if context is not None else None
        ),
        "selected_action_prior_attempts": context.prior_attempts if targeted else None,
        "selected_action_prior_unproductive_attempts": context.prior_unproductive_attempts if targeted else None,
        "selected_action_target_changed_since_last_attempt": (
            context.target_changed_since_last_attempt if context is not None else None
        ),
        "selected_action_unproductive_repeat": context.unproductive_repeat if targeted else None,
        "selected_action_failed_on_other_host": context.failed_on_other_host if context is not None else None,
        "selected_action_succeeded": outcome.succeeded if outcome is not None else None,
        "selected_action_productive": outcome.productive if outcome is not None else None,
        "selected_action_failure_category": outcome.failure_category.value if outcome is not None else None,
    }


def reconnaissance_aggregates(decision_rows: list[dict[str, Any]]) -> dict[str, float | None]:
    """The rollouts.csv reconnaissance/evidence rates (see _ROLLOUTS_FIELDS
    for each denominator) over a list of decisions.csv rows -- also used by
    offline evaluation analysis, so training and evaluation share one
    definition. Missing columns count as "not this kind of decision"."""

    def _rate(rows: list[dict[str, Any]], predicate) -> float | None:
        return sum(1 for row in rows if predicate(row)) / len(rows) if rows else None

    scans = [r for r in decision_rows if str(r.get("selected_action_type") or "").endswith("_scan")]
    exploits = [r for r in decision_rows if r.get("selected_action_type") == "exploit"]
    service_exploits = [r for r in exploits if r.get("selected_action_required_service_status") is not None]
    informed_exploits = [r for r in service_exploits if r.get("selected_action_service_information_available")]
    named = [r for r in decision_rows if r.get("selected_action_type") in ("exploit", "privilege_escalation")]
    return {
        "service_scan_rate": _rate(decision_rows, lambda r: r.get("selected_action_type") == "service_scan"),
        "scan_rate": _rate(decision_rows, lambda r: str(r.get("selected_action_type") or "").endswith("_scan")),
        "exploit_rate": _rate(decision_rows, lambda r: r.get("selected_action_type") == "exploit"),
        "useful_scan_rate": _rate(scans, lambda r: r.get("selected_action_productive") is True),
        "redundant_scan_rate": _rate(scans, lambda r: r.get("selected_action_productive") is False),
        "reconnaissance_before_exploit_rate": _rate(
            service_exploits, lambda r: bool(r.get("selected_action_service_information_available"))
        ),
        "exploit_with_confirmed_service_rate": _rate(
            service_exploits, lambda r: r.get("selected_action_required_service_status") == "confirmed"
        ),
        "exploit_with_unknown_service_rate": _rate(
            service_exploits, lambda r: r.get("selected_action_required_service_status") == "unknown"
        ),
        "exploit_with_contradicted_service_rate": _rate(
            service_exploits, lambda r: r.get("selected_action_required_service_status") == "contradicted"
        ),
        "exploit_success_rate": _rate(exploits, lambda r: r.get("selected_action_succeeded") is True),
        "host_specific_exploit_accuracy": _rate(
            informed_exploits, lambda r: r.get("selected_action_required_service_status") == "confirmed"
        ),
        "unproductive_repeat_rate": _rate(decision_rows, lambda r: r.get("selected_action_unproductive_repeat") is True),
        "different_host_retry_rate": _rate(named, lambda r: r.get("selected_action_failed_on_other_host") is True),
    }


def build_decision_rows(records: list[StepRecord], advantages: list[float], returns: list[float]) -> list[dict[str, Any]]:
    """One decisions.csv row per record -- the single point where a rollout's
    ``StepRecord`` list is turned into compact, storable metrics (spec
    section 1/3). Called exactly once per rollout, right after GAE and the
    PPO update, before ``records`` goes out of scope.
    """
    return [_decision_row(record, advantage, return_target) for record, advantage, return_target in zip(records, advantages, returns)]


def _episode_row(config: Config, summary: EpisodeSummary) -> dict[str, Any]:
    return {
        "run_id": summary.run_id,
        "variant": _variant(config),
        "episode_id": summary.episode_id,
        "seed": summary.seed,
        "scenario": config.environment.scenario,
        "goal_success": summary.goal_success,
        "nasimemu_return": summary.nasimemu_return,
        "training_return": summary.training_return,
        # NASimEmu's own reward, unaffected by consultation-cost deductions
        # -- the one comparable figure across baseline and assisted
        # variants (spec doesn't define this field further; see module
        # docstring for other interpreted gaps).
        "benchmark_return": summary.nasimemu_return,
        "environment_steps": summary.environment_steps,
        "rl_decisions": summary.environment_steps - summary.consultation_count,
        "steps_to_goal": summary.steps_to_goal,
        "finish_step": summary.finish_step,
        "finish_delay_steps": summary.finish_delay_steps,
        "episode_seconds": summary.episode_seconds,
        "consultation_count": summary.consultation_count,
        "consultation_cost": summary.consultation_cost,
        "schema_rejection_count": summary.schema_rejection_count,
        "finish_reason": summary.finish_reason,
        "rollout": summary.rollout,
        "is_eval": summary.is_eval,
        "objective_reached": summary.objective_reached,
        "successful_finish": summary.successful_finish,
        "episode_success": summary.episode_success,
        "sensitive_targets_total": summary.sensitive_targets_total,
        "sensitive_targets_with_root_final": summary.sensitive_targets_with_root_final,
        "sensitive_targets_remaining_final": summary.sensitive_targets_remaining_final,
        "finish_reward": summary.finish_reward,
        "native_return": summary.nasimemu_return - summary.finish_reward,
        "target_completion_fraction": _target_completion_fraction(summary),
        "realization_seed": summary.realization_seed,
        "regeneration_attempt": summary.regeneration_attempt,
        "seed_collection_index": summary.seed_collection_index,
        "seed_collection_split": summary.seed_collection_split,
        "scenario_fingerprint": summary.scenario_fingerprint,
        "plan_maker_cache_hits": summary.plan_maker_cache_hits,
        **(summary.budget or {
            "budget_allowance_gpu_seconds": None, "budget_consumed_gpu_seconds": None,
            "budget_remaining_gpu_seconds": None, "budget_exhausted": None, "budget_exhausted_at_step": None,
            "budget_refused_consultations": None, "budget_overshoot_gpu_seconds": None,
            "budget_ceiling_semantics": None, "budget_logical_consultations": None, "budget_cache_replays": None,
            "budget_physical_inference_gpu_seconds": None, "budget_equivalent_inference_gpu_seconds": None, "budget_largest_single_charge_gpu_seconds": None, "budget_unused_gpu_seconds": None,
        }),
    }


def _target_completion_fraction(summary: EpisodeSummary) -> float | None:
    """Fraction of sensitive targets at ROOT when the episode ended (None if unknown or no targets)."""
    if not summary.sensitive_targets_total or summary.sensitive_targets_with_root_final is None:
        return None
    return summary.sensitive_targets_with_root_final / summary.sensitive_targets_total


def build_episode_rows(config: Config, summaries: list[EpisodeSummary]) -> list[dict[str, Any]]:
    return [_episode_row(config, summary) for summary in summaries]


def build_rollout_row(
    run_id: str,
    rollout: int,
    environment_steps_total: int,
    records: list[StepRecord],
    episodes_finished: int,
    advantages: list[float],
    returns: list[float],
    collection_seconds: float,
    optimization_seconds: float,
    evaluation_seconds: float | None,
    decision_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The one rollouts.csv row for a completed rollout (spec section 6).

    Every rollout-level aggregate (mean reward, query rate, mean beta, ...)
    lives here exactly once, computed straight from that rollout's
    ``records``/``advantages``/``returns`` -- never repeated per PPO
    minibatch in updates.csv (see :func:`build_update_rows`).

    ``decision_rows`` (spec section 19): this rollout's already-built
    decisions.csv rows (:func:`build_decision_rows`), the source for the
    compatible-action probability-mass and selected-status-rate aggregates
    below. Reusing them (rather than recomputing compatibility from
    ``records`` a second time) guarantees these aggregates can never drift
    from the per-decision fields they summarize. ``None`` only for callers
    that never build decision rows at all (e.g. ``config.metrics
    .record_decisions=False``); the new fields are then left ``None``.
    """

    def _mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    def _std(values: list[float]) -> float | None:
        if not values:
            return None
        m = sum(values) / len(values)
        return (sum((v - m) ** 2 for v in values) / len(values)) ** 0.5

    def _mean_abs(values: list[float]) -> float | None:
        return _mean([abs(v) for v in values])

    nasimemu_rewards = [r.nasimemu_reward for r in records]
    training_rewards = [r.training_reward for r in records]
    critic_values = [r.critic_value for r in records]
    betas = [r.beta for r in records if r.beta is not None]
    query_probabilities = [r.old_query_probability for r in records if r.old_query_probability is not None]

    def _rate(count: int, denominator: int) -> float | None:
        return count / denominator if denominator else None

    if decision_rows:
        base_masses = [row["base_compatible_action_probability_mass"] for row in decision_rows]
        final_masses = [row["final_compatible_action_probability_mass"] for row in decision_rows]
        status_counts = Counter(row["selected_action_visible_preconditions_status"] for row in decision_rows)
        n_decisions = len(decision_rows)
        mean_base_compatible_mass = _mean(base_masses)
        mean_final_compatible_mass = _mean(final_masses)
        selected_confirmed_compatible_rate = status_counts[CompatibilityStatus.CONFIRMED_COMPATIBLE.value] / n_decisions
        selected_contradicted_rate = status_counts[CompatibilityStatus.CONTRADICTED.value] / n_decisions
        selected_unknown_rate = status_counts[CompatibilityStatus.UNKNOWN.value] / n_decisions
        selected_not_applicable_rate = status_counts[CompatibilityStatus.NOT_APPLICABLE.value] / n_decisions

        # Applicable-actions-only denominator: excludes NOT_APPLICABLE
        # selections (scans/FINISH) from the denominator entirely, rather
        # than folding them into a rate against every decision -- makes
        # "how often does the policy pick a confirmed-compatible action,
        # among decisions where that's even a meaningful question" directly
        # readable without mentally subtracting out the scan/FINISH share.
        n_applicable = n_decisions - status_counts[CompatibilityStatus.NOT_APPLICABLE.value]
        selected_confirmed_compatible_rate_applicable = _rate(
            status_counts[CompatibilityStatus.CONFIRMED_COMPATIBLE.value], n_applicable
        )
        selected_contradicted_rate_applicable = _rate(status_counts[CompatibilityStatus.CONTRADICTED.value], n_applicable)
        selected_unknown_rate_applicable = _rate(status_counts[CompatibilityStatus.UNKNOWN.value], n_applicable)

        # FINISH diagnostics, partitioned by objective_satisfied_before_action
        # (decision-time truth -- see StepRecord.objective_satisfied_before_action's
        # own docstring for why this, not the post-action objective_satisfied,
        # is the correct split for "was FINISH the right call at this decision?").
        reached_rows = [row for row in decision_rows if row["objective_satisfied_before_action"]]
        not_reached_rows = [row for row in decision_rows if not row["objective_satisfied_before_action"]]

        def _finish_mean(rows: list[dict[str, Any]], field_name: str) -> float | None:
            values = [row[field_name] for row in rows if row[field_name] is not None]
            return _mean(values)

        def _finish_rate(rows: list[dict[str, Any]], field_name: str) -> float | None:
            values = [row[field_name] for row in rows if row[field_name] is not None]
            return _mean([1.0 if v else 0.0 for v in values])

        mean_base_finish_probability_not_reached = _finish_mean(not_reached_rows, "base_finish_probability")
        mean_base_finish_probability_reached = _finish_mean(reached_rows, "base_finish_probability")
        mean_final_finish_probability_not_reached = _finish_mean(not_reached_rows, "final_finish_probability")
        mean_final_finish_probability_reached = _finish_mean(reached_rows, "final_finish_probability")
        base_finish_argmax_rate_not_reached = _finish_rate(not_reached_rows, "base_finish_is_argmax")
        base_finish_argmax_rate_reached = _finish_rate(reached_rows, "base_finish_is_argmax")
        final_finish_argmax_rate_not_reached = _finish_rate(not_reached_rows, "final_finish_is_argmax")
        final_finish_argmax_rate_reached = _finish_rate(reached_rows, "final_finish_is_argmax")
        finish_selected_rate_not_reached = _finish_rate(not_reached_rows, "finish_selected")
        finish_selected_rate_reached = _finish_rate(reached_rows, "finish_selected")

        # Observable subnet-exploration aggregates (spec section 22).
        mean_fraction_known_subnets_scanned = _mean(
            [row["fraction_known_subnets_scanned_before_action"] for row in decision_rows]
        )
        mean_known_subnets_unscanned = _mean(
            [float(row["known_subnets_unscanned_before_action"]) for row in decision_rows]
        )
        known_frontier_remaining_rate = _mean(
            [1.0 if row["known_exploration_frontier_remaining_before_action"] else 0.0 for row in decision_rows]
        )
        frontier_rows = [row for row in decision_rows if row["known_exploration_frontier_remaining_before_action"]]
        no_frontier_rows = [
            row for row in decision_rows if not row["known_exploration_frontier_remaining_before_action"]
        ]
        mean_finish_probability_frontier_remaining = _finish_mean(frontier_rows, "base_finish_probability")
        mean_finish_probability_no_frontier = _finish_mean(no_frontier_rows, "base_finish_probability")

        # The main new diagnostic (spec section 23): P(FINISH | visible
        # targets complete, frontier=...) -- VISIBLE target-completion
        # evidence, restricted to decisions where a sensitive target is
        # actually visible (has_visible_sensitive_target_before_action),
        # so "no visible target yet" never counts as "complete".
        visible_complete_rows = [
            row for row in decision_rows
            if row["has_visible_sensitive_target_before_action"]
            and row["all_visible_sensitive_targets_rooted_before_action"]
        ]
        visible_complete_frontier_rows = [
            row for row in visible_complete_rows if row["known_exploration_frontier_remaining_before_action"]
        ]
        visible_complete_no_frontier_rows = [
            row for row in visible_complete_rows if not row["known_exploration_frontier_remaining_before_action"]
        ]
        mean_finish_probability_visible_complete_frontier_remaining = _finish_mean(
            visible_complete_frontier_rows, "base_finish_probability"
        )
        mean_finish_probability_visible_complete_no_frontier = _finish_mean(
            visible_complete_no_frontier_rows, "base_finish_probability"
        )
    else:
        mean_base_compatible_mass = None
        mean_final_compatible_mass = None
        selected_confirmed_compatible_rate = None
        selected_contradicted_rate = None
        selected_unknown_rate = None
        selected_not_applicable_rate = None
        selected_confirmed_compatible_rate_applicable = None
        selected_contradicted_rate_applicable = None
        selected_unknown_rate_applicable = None
        mean_base_finish_probability_not_reached = None
        mean_base_finish_probability_reached = None
        mean_final_finish_probability_not_reached = None
        mean_final_finish_probability_reached = None
        base_finish_argmax_rate_not_reached = None
        base_finish_argmax_rate_reached = None
        final_finish_argmax_rate_not_reached = None
        final_finish_argmax_rate_reached = None
        finish_selected_rate_not_reached = None
        finish_selected_rate_reached = None
        mean_fraction_known_subnets_scanned = None
        mean_known_subnets_unscanned = None
        known_frontier_remaining_rate = None
        mean_finish_probability_frontier_remaining = None
        mean_finish_probability_no_frontier = None
        mean_finish_probability_visible_complete_frontier_remaining = None
        mean_finish_probability_visible_complete_no_frontier = None

    return {
        "run_id": run_id,
        "rollout": rollout,
        "environment_steps_total": environment_steps_total,
        "steps_collected": len(records),
        "episodes_finished": episodes_finished,
        "mean_nasimemu_reward": _mean(nasimemu_rewards),
        "std_nasimemu_reward": _std(nasimemu_rewards),
        "mean_training_reward": _mean(training_rewards),
        "std_training_reward": _std(training_rewards),
        "mean_critic_value": _mean(critic_values),
        "mean_return_target": _mean(list(returns)),
        "mean_advantage": _mean(list(advantages)),
        "std_advantage": _std(list(advantages)),
        "mean_abs_advantage": _mean_abs(list(advantages)),
        "mean_query_probability": _mean(query_probabilities),
        "actual_query_rate": sum(r.sampled_query for r in records) / len(records) if records else None,
        "mean_beta": _mean(betas),
        "collection_seconds": collection_seconds,
        "optimization_seconds": optimization_seconds,
        "evaluation_seconds": evaluation_seconds,
        "mean_base_compatible_action_probability_mass": mean_base_compatible_mass,
        "mean_final_compatible_action_probability_mass": mean_final_compatible_mass,
        "selected_confirmed_compatible_rate": selected_confirmed_compatible_rate,
        "selected_contradicted_rate": selected_contradicted_rate,
        "selected_unknown_rate": selected_unknown_rate,
        "selected_not_applicable_rate": selected_not_applicable_rate,
        "selected_confirmed_compatible_rate_applicable_actions": selected_confirmed_compatible_rate_applicable,
        "selected_contradicted_rate_applicable_actions": selected_contradicted_rate_applicable,
        "selected_unknown_rate_applicable_actions": selected_unknown_rate_applicable,
        "mean_base_finish_probability_objective_not_reached": mean_base_finish_probability_not_reached,
        "mean_base_finish_probability_objective_reached": mean_base_finish_probability_reached,
        "mean_final_finish_probability_objective_not_reached": mean_final_finish_probability_not_reached,
        "mean_final_finish_probability_objective_reached": mean_final_finish_probability_reached,
        "base_finish_argmax_rate_objective_not_reached": base_finish_argmax_rate_not_reached,
        "base_finish_argmax_rate_objective_reached": base_finish_argmax_rate_reached,
        "final_finish_argmax_rate_objective_not_reached": final_finish_argmax_rate_not_reached,
        "final_finish_argmax_rate_objective_reached": final_finish_argmax_rate_reached,
        "finish_selected_rate_objective_not_reached": finish_selected_rate_not_reached,
        "finish_selected_rate_objective_reached": finish_selected_rate_reached,
        "mean_fraction_known_subnets_scanned": mean_fraction_known_subnets_scanned,
        "mean_known_subnets_unscanned": mean_known_subnets_unscanned,
        "known_frontier_remaining_rate": known_frontier_remaining_rate,
        "mean_finish_probability_frontier_remaining": mean_finish_probability_frontier_remaining,
        "mean_finish_probability_no_frontier": mean_finish_probability_no_frontier,
        "mean_finish_probability_visible_complete_frontier_remaining": (
            mean_finish_probability_visible_complete_frontier_remaining
        ),
        "mean_finish_probability_visible_complete_no_frontier": mean_finish_probability_visible_complete_no_frontier,
        **(
            reconnaissance_aggregates(decision_rows)
            if decision_rows
            else dict.fromkeys(reconnaissance_aggregates([]), None)
        ),
        **_completion_and_stop_aggregates(records),
    }


def _completion_and_stop_aggregates(records: list[StepRecord]) -> dict[str, Any]:
    """Collection-time completion-predictor and stop-head diagnostics over a
    rollout's decisions (same definitions as the per-minibatch updates.csv
    fields, see marla.learning.ppo)."""
    labels = torch.tensor([float(r.objective_satisfied_before_action) for r in records])
    stop = torch.tensor([r.old_stop_probability for r in records])
    predicted = [r.completion_probability for r in records if r.completion_probability is not None]
    if len(predicted) == len(records):
        completion = completion_prediction_metrics(torch.tensor(predicted), labels)
    else:
        completion = completion_prediction_metrics(labels.new_zeros(0), labels.new_zeros(0))
    positives = int(labels.sum().item())
    return {
        **completion,
        "completion_label_positive_count": positives,
        "completion_label_negative_count": len(records) - positives,
        **stop_probability_metrics(stop, labels),
    }


def write_episodes_csv(
    run_dir: Path,
    config: Config,
    episode_summaries: list[EpisodeSummary],
    eval_episode_summaries: list[EpisodeSummary] = (),
) -> None:
    rows = build_episode_rows(config, [*episode_summaries, *eval_episode_summaries])
    _write_csv(run_dir / "episodes.csv", _EPISODES_FIELDS, rows)


def write_decisions_csv(run_dir: Path, records: list[StepRecord], advantages: list[float], returns: list[float]) -> None:
    rows = build_decision_rows(records, advantages, returns)
    _write_csv(run_dir / "decisions.csv", _DECISIONS_FIELDS, rows)


def write_rollouts_csv(run_dir: Path, rollout_rows: list[dict[str, Any]]) -> None:
    _write_csv(run_dir / "rollouts.csv", _ROLLOUTS_FIELDS, rollout_rows)


def build_update_rows(run_id: str, update_metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prepends ``run_id`` to each of ``ppo.optimize()``'s already-built
    per-update metrics dicts (each already carries ``update``/``rollout``/
    ``epoch``/``minibatch``/``environment_steps``/``learning_rate``, set by
    ``learning.trainer.run_training_loop``). No rollout-level aggregate is
    repeated here; those live once per rollout in rollouts.csv (spec
    section 7).
    """
    return [{"run_id": run_id, **metrics} for metrics in update_metrics]


def write_updates_csv(run_dir: Path, config: Config, update_metrics: list[dict[str, Any]]) -> None:
    run_id = config.experiment.run_id or config.experiment.name
    _write_csv(run_dir / "updates.csv", _UPDATES_FIELDS, build_update_rows(run_id, update_metrics))


def _percentile(values: list[float], p: float) -> float | None:
    """Linear-interpolation percentile (0 <= p <= 1); ``None`` if empty."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = p * (len(ordered) - 1)
    low, high = int(rank), min(int(rank) + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _median(values: list[float]) -> float | None:
    return _percentile(values, 0.5)


def _wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float] | tuple[None, None]:
    """95%-by-default Wilson score interval for a binomial proportion.

    More reliable than a normal approximation for small ``n`` or a
    proportion near 0 or 1 (goal_success_rate is exactly one or the other
    for a short run), which is exactly the regime a MARLA run's episode
    count often falls into.
    """
    if n == 0:
        return None, None
    p_hat = successes / n
    denom = 1 + z**2 / n
    center = (p_hat + z**2 / (2 * n)) / denom
    margin = (z / denom) * ((p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)) ** 0.5)
    return max(0.0, center - margin), min(1.0, center + margin)


def write_summary_json(
    run_dir: Path,
    episode_summaries: list[EpisodeSummary],
    consultation_stats: ConsultationStats,
    action_type_counts: Counter,
    environment_steps: int,
    total_training_seconds: float,
    timing_totals: dict[str, float],
    eval_episode_summaries: list[EpisodeSummary] = (),
) -> None:
    """Compact run-level summary, built entirely from already-aggregated
    inputs -- no ``all_records``/full-run ``StepRecord`` list involved
    (spec sections 1/9).
    """
    successful_episodes = [s for s in episode_summaries if s.goal_success]
    is_premature_finish = lambda s: s.finish_reason == "finish" and not s.goal_success  # noqa: E731
    is_timeout = lambda s: s.finish_reason == "truncated"  # noqa: E731
    goal_success_ci_low, goal_success_ci_high = _wilson_interval(len(successful_episodes), len(episode_summaries))

    finish_delays = [s.finish_delay_steps for s in successful_episodes if s.finish_delay_steps is not None]
    successful_steps_to_goal = [s.steps_to_goal for s in successful_episodes if s.steps_to_goal is not None]

    action_type_total = sum(action_type_counts.values())
    action_type_frequencies = (
        {action_type: count / action_type_total for action_type, count in action_type_counts.items()}
        if action_type_total
        else {}
    )

    timing_total = sum(v for v in timing_totals.values() if v)
    timing_proportions = (
        {f"{key}_fraction": value / timing_total for key, value in timing_totals.items()} if timing_total else {}
    )

    objective_reached_ci_low, objective_reached_ci_high = _wilson_interval(
        len([s for s in episode_summaries if s.objective_reached]), len(episode_summaries)
    )

    summary_dict = {
        "episode_count": len(episode_summaries),
        # DEPRECATED: identical to successful_finish_rate below -- kept for
        # backward compatibility with existing analysis code. NEVER a
        # synonym for objective_reached_rate (spec: "do not use it as a
        # synonym for objective_reached").
        "goal_success_rate": _mean([1.0 if s.goal_success else 0.0 for s in episode_summaries]),
        "goal_success_rate_ci_low": goal_success_ci_low,
        "goal_success_rate_ci_high": goal_success_ci_high,
        # objective_reached: true the instant the simulator state satisfies
        # the objective, independent of FINISH (spec section 25: report
        # this SEPARATELY from the FINISH-gated rate below, never collapsed
        # into one number).
        "objective_reached_rate": _mean([1.0 if s.objective_reached else 0.0 for s in episode_summaries]),
        "objective_reached_rate_ci_low": objective_reached_ci_low,
        "objective_reached_rate_ci_high": objective_reached_ci_high,
        # successful_finish: objective reached AND an explicit FINISH was
        # then selected -- identical value to goal_success_rate above,
        # under its clear, non-deprecated name.
        "successful_finish_rate": _mean([1.0 if s.successful_finish else 0.0 for s in episode_summaries]),
        "successful_finish_rate_ci_low": goal_success_ci_low,
        "successful_finish_rate_ci_high": goal_success_ci_high,
        "premature_finish_rate": _mean([1.0 if is_premature_finish(s) else 0.0 for s in episode_summaries]),
        "timeout_rate": _mean([1.0 if is_timeout(s) else 0.0 for s in episode_summaries]),
        "mean_benchmark_return": _mean([s.nasimemu_return for s in episode_summaries]),
        # Reward decomposition (benchmark = native + finish; training = benchmark - consultation cost).
        "mean_native_return": _mean([s.nasimemu_return - s.finish_reward for s in episode_summaries]),
        "mean_finish_reward": _mean([s.finish_reward for s in episode_summaries]),
        "mean_training_return": _mean([s.training_return for s in episode_summaries]),
        "mean_target_completion_fraction": _mean(
            [f for f in (_target_completion_fraction(s) for s in episode_summaries) if f is not None]
        ),
        "median_benchmark_return": _median([s.nasimemu_return for s in episode_summaries]),
        "mean_environment_steps": _mean([float(s.environment_steps) for s in episode_summaries]),
        "mean_steps_to_goal": _mean([float(s.steps_to_goal) for s in episode_summaries if s.steps_to_goal is not None]),
        "mean_steps_to_goal_successful_episodes": _mean([float(v) for v in successful_steps_to_goal]),
        "mean_finish_delay_steps": _mean([float(v) for v in finish_delays]),
        "median_finish_delay_steps": _median([float(v) for v in finish_delays]),
        "mean_episode_duration_seconds": _mean([s.episode_seconds for s in episode_summaries]),
        "action_type_counts": dict(action_type_counts),
        "action_type_frequencies": action_type_frequencies,
        "total_consultations": consultation_stats.consultations_total,
        "mean_consultations_per_episode": _mean([float(s.consultation_count) for s in episode_summaries]),
        "queries_per_successful_episode": (
            consultation_stats.consultations_total / len(successful_episodes)
            if successful_episodes and consultation_stats.consultations_total > 0
            else None
        ),
        "mean_consultation_cost": _mean([s.consultation_cost for s in episode_summaries if s.consultation_count > 0]),
        "mean_plan_maker_latency_ms": _mean(consultation_stats.latencies_ms),
        "median_plan_maker_latency_ms": _median(consultation_stats.latencies_ms),
        "p95_plan_maker_latency_ms": _percentile(consultation_stats.latencies_ms, 0.95),
        "max_plan_maker_latency_ms": max(consultation_stats.latencies_ms) if consultation_stats.latencies_ms else None,
        "mean_beta": consultation_stats.mean_beta,
        "advice_changed_top_action_rate": consultation_stats.advice_changed_top_action_rate,
        "schema_rejection_rate": consultation_stats.schema_rejection_rate,
        "advice_acceptance_rate": consultation_stats.advice_acceptance_rate,
        "total_training_environment_steps": environment_steps,
        "total_training_seconds": total_training_seconds,
        "total_collection_seconds": timing_totals.get("collection_seconds"),
        "total_optimization_seconds": timing_totals.get("optimization_seconds"),
        "total_evaluation_seconds": timing_totals.get("evaluation_seconds"),
        **timing_proportions,
        # Deterministic (greedy) periodic evaluation episodes -- see
        # config.metrics.eval_episodes / learning/rollout.py's
        # run_evaluation_episodes. Empty/None when eval_episodes == 0.
        "eval_episode_count": len(eval_episode_summaries),
        # DEPRECATED: identical to eval_successful_finish_rate.
        "eval_goal_success_rate": _mean([1.0 if s.goal_success else 0.0 for s in eval_episode_summaries]),
        "eval_objective_reached_rate": _mean([1.0 if s.objective_reached else 0.0 for s in eval_episode_summaries]),
        "eval_successful_finish_rate": _mean([1.0 if s.successful_finish else 0.0 for s in eval_episode_summaries]),
        "mean_eval_return": _mean([s.nasimemu_return for s in eval_episode_summaries]),
        "median_eval_return": _median([s.nasimemu_return for s in eval_episode_summaries]),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary_dict, indent=2), encoding="utf-8")


def _metadata_dict(
    config: Config,
    resolved_device: ResolvedDevice,
    start_time: datetime,
    status: str,
    scenario_validation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    plan_maker_cfg = config.agents[0] if config.agents else None
    return {
        "run_id": config.experiment.run_id,
        "experiment_name": config.experiment.name,
        "variant": _variant(config),
        "phase": config.experiment.phase,
        "seed": config.experiment.seed,
        "marla_version": _marla_version(),
        "python_version": python_version(),
        "dependency_versions": collect_dependency_versions(),
        "os": _os_info(),
        "execution_mode": config.execution.mode,
        "device_requested": resolved_device.requested,
        "device_resolved": resolved_device.resolved,
        "scenario": config.environment.scenario,
        "objective": {"type": config.objective.type, "description": config.objective.description},
        "rl_orchestrator": {"alias": config.rl_orchestrator.alias, "jid": config.rl_orchestrator.jid},
        "gatekeeper": (
            {"alias": config.gatekeeper.alias, "jid": config.gatekeeper.jid} if config.gatekeeper else None
        ),
        "plan_maker": (
            {
                "alias": plan_maker_cfg.alias,
                "jid": plan_maker_cfg.jid,
                "model_name": plan_maker_cfg.model.name,
                # Canonical name plus where the weights came from and how they were run.
                "model_inference": plan_maker_cfg.model.inference_identity(),
                "prompt_version": plan_maker_cfg.prompt_version,
                "knowledge_version": plan_maker_cfg.knowledge.version,
            }
            if plan_maker_cfg is not None
            else None
        ),
        "config_hash": config_hash(config),
        # Commit of the checkout the imported marla package comes from (the
        # executed code), plus its path, dirty status and the launch
        # directory's HEAD -- see marla.utils.versions.code_provenance.
        "git_commit": git_commit(),
        "code_provenance": code_provenance(),
        "start_time": start_time.isoformat(),
        "end_time": None,
        "status": status,
        # Compact only (spec section 31): proof that this run's scenario
        # passed the preflight solvability check, without repeating any of
        # its (potentially large) diagnostic detail here. None for a run
        # started before this field existed, or if the caller never ran
        # the check (e.g. tests constructing metadata directly).
        "scenario_validation": scenario_validation,
    }


def write_metadata_json(
    run_dir: Path,
    config: Config,
    resolved_device: ResolvedDevice,
    start_time: datetime,
    end_time: datetime | None,
    status: str,
    scenario_validation: dict[str, Any] | None = None,
) -> None:
    metadata = _metadata_dict(config, resolved_device, start_time, status, scenario_validation)
    metadata["end_time"] = end_time.isoformat() if end_time is not None else None
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _marla_version() -> str:
    from marla import __version__

    return __version__


def _os_info() -> str:
    import platform

    return f"{platform.system()} {platform.release()}"


def initialize_run_directory(
    run_dir: Path,
    config: Config,
    resolved_device: ResolvedDevice,
    start_time: datetime,
    scenario_validation: dict[str, Any] | None = None,
) -> None:
    """Everything that can be written before a single environment step runs
    (spec section 2): the resolved config, a provisional ``status:
    "running"`` metadata.json, and every metrics CSV's header row -- so a
    run that never completes a rollout still leaves well-formed (if empty)
    artifacts behind, and every later append only ever adds rows.

    ``scenario_validation``: a compact record (status/validator_version/
    scenario_hash) that this run's scenario passed the ``marla run``
    preflight solvability check (spec section 31) -- proof, later, that a
    paper experiment used a validated scenario. ``None`` for any caller
    that didn't run the check (e.g. most direct-construction tests).
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(redacted_config_dict(config)), encoding="utf-8")
    write_metadata_json(run_dir, config, resolved_device, start_time, None, "running", scenario_validation)
    _ensure_csv_header(run_dir / "episodes.csv", _EPISODES_FIELDS)
    if config.metrics.record_decisions:
        _ensure_csv_header(run_dir / "decisions.csv", _DECISIONS_FIELDS)
    _ensure_csv_header(run_dir / "rollouts.csv", _ROLLOUTS_FIELDS)
    _ensure_csv_header(run_dir / "updates.csv", _UPDATES_FIELDS)


def append_rollout_metrics(
    run_dir: Path,
    config: Config,
    episode_summaries: list[EpisodeSummary],
    decision_rows: list[dict[str, Any]],
    rollout_row: dict[str, Any],
    update_metrics: list[dict[str, Any]],
) -> None:
    """Flushes one completed rollout's results to disk (spec section 2).

    Called once per rollout from ``learning.trainer.run_training_loop``,
    right after that rollout's GAE + PPO update -- by the time this
    returns, the rollout's heavyweight ``StepRecord``s (and the
    ``decision_rows``/``episode_summaries`` derived from them) can be
    safely dropped by the caller; nothing here needs them again.
    """
    run_id = config.experiment.run_id or config.experiment.name
    _append_csv(run_dir / "episodes.csv", _EPISODES_FIELDS, build_episode_rows(config, episode_summaries))
    if config.metrics.record_decisions:
        _append_csv(run_dir / "decisions.csv", _DECISIONS_FIELDS, decision_rows)
    _append_csv(run_dir / "rollouts.csv", _ROLLOUTS_FIELDS, [rollout_row])
    _append_csv(run_dir / "updates.csv", _UPDATES_FIELDS, build_update_rows(run_id, update_metrics))


_RESOURCES_FIELDS = [f.name for f in dataclasses.fields(ResourceSample)]


def write_resource_artifacts(run_dir: Path, resource_monitor: "ResourceMonitor") -> None:
    """``resources.csv`` (one row per background-thread sample -- see
    ``monitoring.resources.ResourceMonitor``) and ``resource_summary.json``
    (phase-level mean/p95/max for the fields a compute-budget estimate
    needs). A FULL overwrite each call (unlike the other, truly
    incremental, ``_append_csv``-based artifacts) since
    ``resource_monitor.samples`` already holds every sample collected
    since the run started -- cheap for a ~1 sample/second cadence, and
    gives the same "safe on disk after a hard kill" property as
    ``checkpoint_last.pt`` without needing its own separate append-cursor
    state. A no-op (writes nothing) when monitoring was disabled or the
    run ended before a single sampling interval elapsed.
    """
    if not resource_monitor.samples:
        return
    _write_csv(run_dir / "resources.csv", _RESOURCES_FIELDS, resource_monitor.to_rows())
    (run_dir / "resource_summary.json").write_text(json.dumps(resource_monitor.summarize(), indent=2), encoding="utf-8")


_MESSAGES_FIELDS = [f.name for f in dataclasses.fields(MessageEvent)]


def write_message_artifacts(run_dir: Path, message_log: "MessageEventLog | None") -> None:
    """``messages.csv`` (one row per "sent" or "handled" message event --
    see ``marla.messaging.telemetry``'s module docstring for why a message
    may have one or the other, or both, but never more than one of each)
    and ``message_summary.json`` (sent/handled/addressed counts per agent
    and per message type, consultation/retry counts, and
    ``sent_not_handled_count``). Same full-overwrite-per-call contract as
    ``write_resource_artifacts`` above. A no-op when no messages were sent
    (e.g. the baseline/PPO_ONLY variant, which never constructs a
    Gatekeeper/Plan Maker at all) or the message log was never started for
    this run.
    """
    if message_log is None or not message_log.events:
        return
    _write_csv(run_dir / "messages.csv", _MESSAGES_FIELDS, message_log.to_rows())
    (run_dir / "message_summary.json").write_text(json.dumps(message_log.summarize(), indent=2), encoding="utf-8")


def finalize_run_directory(
    run_dir: Path,
    config: Config,
    result: TrainingResult | None,
    resolved_device: ResolvedDevice,
    start_time: datetime,
    end_time: datetime,
    status: str,
    scenario_validation: dict[str, Any] | None = None,
) -> None:
    """The shutdown step (spec section 2): final metadata.json, summary.json,
    and checkpoint(s). Does **not** rewrite episodes/decisions/rollouts/
    updates CSVs -- those were already flushed incrementally by
    :func:`append_rollout_metrics` during training (or are already
    header-only from :func:`initialize_run_directory`, if the run never
    completed a rollout).

    ``scenario_validation`` is passed by the caller (the same dict given to
    :func:`initialize_run_directory`) because this function replaces
    metadata.json wholesale rather than merging into it -- omitting it here
    would silently drop the field the provisional metadata.json had set.
    """
    write_metadata_json(run_dir, config, resolved_device, start_time, end_time, status, scenario_validation)
    if result is None:
        write_summary_json(run_dir, [], ConsultationStats(), Counter(), 0, 0.0, {})
        return

    write_summary_json(
        run_dir,
        result.episode_summaries,
        result.consultation_stats,
        result.action_type_counts,
        result.environment_steps,
        result.total_training_seconds,
        {
            "collection_seconds": result.total_collection_seconds,
            "optimization_seconds": result.total_optimization_seconds,
            "evaluation_seconds": result.total_evaluation_seconds,
        },
        result.eval_episode_summaries,
    )
    _save_final_checkpoints(run_dir, config, result)


def _save_final_checkpoints(run_dir: Path, config: Config, result: TrainingResult) -> None:
    """``checkpoint_last.pt`` always; ``checkpoint.pt`` kept as an identical
    copy for backward compatibility with tooling that looks for the old,
    single-checkpoint name (spec section 10). ``checkpoint_best.pt`` is
    left as whatever the training loop's periodic-eval callback last wrote
    (see ``learning.trainer.run_training_loop``) -- there is nothing left
    to decide about it here.
    """
    update_count = result.update_count_offset + len(result.update_metrics)
    for name in ("checkpoint_last.pt", "checkpoint.pt"):
        save_checkpoint(
            run_dir / name,
            result.policy,
            result.optimizer,
            update_count=update_count,
            environment_steps=result.environment_steps,
            config_hash=config_hash(config),
            next_episode_seed=result.next_episode_seed,
            rng_state=result.final_rng_state,
            critic_refinement_epochs=config.policy.ppo.critic_refinement_epochs,
            num_envs=config.policy.ppo.num_envs,
            steps_per_env=config.policy.ppo.steps_per_env,
            scheduler=result.scheduler,
            scheduler_config=config.policy.ppo.optimizer.scheduler.model_dump(),
            finish_reward_semantics=config.objective.effective_finish_reward(),
            seed_collection_state=result.seed_collection_state,
        )


def write_run_artifacts(
    run_dir: Path,
    config: Config,
    result: TrainingResult | None,
    resolved_device: ResolvedDevice,
    start_time: datetime,
    end_time: datetime,
    status: str,
) -> None:
    """Single-shot path: writes every spec section 21 artifact at once from
    a fully in-memory ``TrainingResult`` -- used by tests, and by any
    caller (e.g. distributed mode, or ``run_training_loop`` invoked without
    a ``run_dir``) that didn't wire up :func:`initialize_run_directory` /
    :func:`append_rollout_metrics` incrementally during the run.

    Safe to call even when ``result`` is ``None`` (construction failed
    before any training happened) -- episodes/decisions/rollouts/updates
    are then written empty, and metadata.json still records the failure.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(redacted_config_dict(config)), encoding="utf-8")
    write_metadata_json(run_dir, config, resolved_device, start_time, end_time, status)

    episode_summaries = result.episode_summaries if result is not None else []
    eval_episode_summaries = result.eval_episode_summaries if result is not None else []
    update_metrics = result.update_metrics if result is not None else []
    rollout_rows = result.rollout_rows if result is not None else []
    environment_steps = result.environment_steps if result is not None else 0

    write_episodes_csv(run_dir, config, episode_summaries, eval_episode_summaries)
    write_rollouts_csv(run_dir, rollout_rows)
    write_updates_csv(run_dir, config, update_metrics)
    if config.metrics.record_decisions:
        decision_rows = result.decision_rows if result is not None else []
        _write_csv(run_dir / "decisions.csv", _DECISIONS_FIELDS, decision_rows)
    if result is not None and result.resource_monitor is not None:
        write_resource_artifacts(run_dir, result.resource_monitor)
    if result is not None and result.carbon_summary is not None:
        write_carbon_summary(run_dir, result.carbon_summary, agent_id=config.experiment.run_id or config.experiment.name)

    write_summary_json(
        run_dir,
        episode_summaries,
        result.consultation_stats if result is not None else ConsultationStats(),
        result.action_type_counts if result is not None else Counter(),
        environment_steps,
        result.total_training_seconds if result is not None else 0.0,
        {
            "collection_seconds": result.total_collection_seconds if result is not None else 0.0,
            "optimization_seconds": result.total_optimization_seconds if result is not None else 0.0,
            "evaluation_seconds": result.total_evaluation_seconds if result is not None else 0.0,
        },
        eval_episode_summaries,
    )

    if result is not None:
        # Spec section 10's normal-shutdown checkpointing: checkpoint_last.pt
        # (plus a checkpoint.pt copy for backward compatibility) always;
        # checkpoint_best.pt is whatever the training loop's periodic-eval
        # callback last wrote directly to run_dir, nothing to redo here.
        _save_final_checkpoints(run_dir, config, result)
