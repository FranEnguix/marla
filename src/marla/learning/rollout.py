"""Recurrent rollout collection (spec sections 16-17).

Runs the compound-decision loop against a live :class:`NasimEmuAdapter` and
records everything PPO needs to replay each transition without ever calling
the environment or the Plan Maker again. Baseline instances are constructed
with ``consultation_enabled=False`` and never touch the query-gate/advice
machinery at all; assisted instances receive a ``consult_fn`` callback that
performs the actual Gatekeeper round-trip (kept out of this module so it
stays decoupled from SPADE -- see ``marla.agents.advisory_client``).
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import torch
from torch_geometric.data import Data

from marla.environment.action_compatibility import compute_compatibility_matrix
from marla.environment.action_context import (
    EpisodeActionMemory,
    ObservedActionOutcome,
    SelectedActionContext,
    observed_action_outcome,
)
from marla.environment.actions import ActionDescriptor
from marla.environment.consultation_scope import (
    build_scoped_observation,
    select_consulted_actions,
    select_consulted_subnet,
)
from marla.environment.nasimemu_adapter import EnvironmentState, NasimEmuAdapter
from marla.environment.observation_summary import build_observation_summary
from marla.environment.state_delta import AccessGain, StateDelta, compute_state_delta
from marla.environment.visible_facts import (
    all_visible_sensitive_targets_rooted,
    assemble_visible_progress,
    compute_stop_exploration_features,
    extract_visible_host_facts,
    extract_visible_network_exploration,
    subnet_exploration_counts,
)
from marla.evaluation.overrides import EvaluationOverrides
from marla.evaluation.sampling import EvaluationSampler
from marla.scenarios.seed_collection import SeedSchedule
from marla.messaging import telemetry
from marla.learning.decision import (
    FinalDecision,
    compute_final_decision,
    compute_joint_log_probability,
    compute_query_probability,
)
from marla.learning.recurrent_policy import RecurrentPolicy, RecurrentState

logger = logging.getLogger(__name__)

# Purely a progress-visibility cadence (spec has no elapsed timeout to
# respect here) -- frequent enough that a slow run doesn't look hung
# between the sparser per-rollout/per-consultation log lines, rare enough
# not to spam a fast one.
STEP_LOG_INTERVAL = 10


@dataclass(frozen=True)
class ConsultationResult:
    """What a ``consult_fn`` callback returns; decoupled from SPADE/Gatekeeper types."""

    status: str  # "accepted" | "schema_rejected"
    scores: dict[str, float] | None
    request_id: str
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None
    # Accepted responses to a request that asked for it (schema 1.6).
    subnet_discouragement: float | None = None
    # True when the response was replayed from an advisory cache (no inference).
    cache_hit: bool = False
    # KV-cache diagnostics of the (last) generation attempt (schema 1.8).
    kv_cache_path: str | None = None
    kv_cache_capacity_tokens: int | None = None
    context_required_tokens: int | None = None


@dataclass(frozen=True)
class ConsultationOptions:
    """Optional context an assisted collector adds to each advisory request
    (keyword arguments of ``consult_fn``, passed only when enabled, so a
    ``consult_fn`` without them keeps working while they are off).

    ``history_max_actions``: send the last N executed actions
    (``consultation.action_history``); None sends none.
    ``subnet_discouragement``: ask for a ``subnet_discouragement`` value
    (``consultation.subnet_discouragement``); its strength lives on the
    policy (``RecurrentPolicy.subnet_discouragement_strength``).
    ``subnet_scan_status``: add ``subnet_scan_completed`` to the scoped
    observation (``consultation.subnet_scan_status``; see
    ``build_scoped_observation``).
    """

    history_max_actions: int | None = None
    history_other_subnets: str = "summary"
    subnet_discouragement: bool = False
    subnet_scan_status: bool = False

    @classmethod
    def from_config(cls, consultation) -> "ConsultationOptions":
        history = consultation.action_history
        return cls(
            history_max_actions=history.max_actions if history.enabled else None,
            history_other_subnets=history.other_subnets,
            subnet_discouragement=consultation.subnet_discouragement.enabled,
            subnet_scan_status=consultation.subnet_scan_status.enabled,
        )


# Subnet-scoped consultation (spec sections 2-9): ``legal_actions`` here is
# already the SCOPED subset (that subnet's ordinary actions, never FINISH), and
# ``observation`` is already the scoped {global_progress, local_hosts} dict
# -- both constructed by RolloutCollector._decide via
# marla.environment.consultation_scope BEFORE this is called, so every
# consult_fn implementation (the real SPADE path in agents/orchestrator.py,
# and evaluation/direct_consult.py's DirectConsultant) is scope-agnostic by
# construction and can never drift from one another. ``consulted_subnet``/
# ``global_candidate_action_count`` are passed through only for the
# implementation to put into the advisory request payload/prompt for
# accounting -- never to reconstruct or second-guess the scope itself.
ConsultFn = Callable[
    [list[ActionDescriptor], int, int, str, dict, int | None, int],
    Awaitable[ConsultationResult],
]


@dataclass
class StepRecord:
    """One compound decision, with everything needed to replay it under PPO."""

    run_id: str
    episode_id: int
    environment_step: int
    observation_id: str

    graph_data: Data
    node_key_to_index: dict[str, int]
    legal_action_descriptors: list[ActionDescriptor]
    # (N, COMPATIBILITY_FEATURE_DIM) -- the exact tensor passed to
    # ActionEncoder at collection time (spec section 5/11). Training-buffer
    # state only, like graph_data/legal_action_descriptors above: discarded
    # with the rest of this rollout's StepRecords after the PPO update,
    # never persisted to decisions.csv. PPO replay (learning/ppo.py) reuses
    # this exact tensor rather than recomputing it from (by then stale,
    # and inaccessible without calling the simulator again) live state.
    compatibility_features: torch.Tensor
    # (VISIBLE_PROGRESS_DIM,) -- the exact visible-only global-progress
    # vector passed to RecurrentCore at collection time (FINISH-
    # learnability investigation). Same training-buffer-only/replay-reuse
    # contract as compatibility_features above.
    visible_progress: torch.Tensor

    initial_gru_hidden_state: torch.Tensor  # z_{t-1}, detached
    previous_action_embedding: torch.Tensor  # E(a_{t-1}), detached
    # r_{t-1} exactly as fed to the GRU (the previous-reward observation):
    # the training reward, or the environment reward under
    # policy.recurrent.previous_reward_input: environment (historical name).
    previous_training_reward: float
    previous_query: bool

    # Ordinary (non-FINISH) actions only, (K,) with K = N - 1 (FINISH is the
    # last legal action and has no logit: it is decided by the stop head).
    base_logits: torch.Tensor  # detached, (K,)
    final_logits: torch.Tensor  # detached, (K,) -- == base_logits unless accepted advice was applied
    # Index into legal_action_descriptors; N - 1 (FINISH) iff stop_selected.
    selected_action_index: int
    # log pi_action(a_t) of the conditional ordinary-action choice; None for FINISH.
    old_action_log_probability: float | None
    # log-probability of the COMPLETE hierarchical decision (stop decision,
    # query decision, ordinary action) -- the PPO ratio's denominator.
    old_joint_log_probability: float
    critic_value: float
    # Hierarchical stop decision at collection time.
    stop_logit: float
    old_stop_probability: float  # sigma(stop_logit); 1.0 when FINISH was forced
    stop_selected: bool  # True == FINISH
    old_stop_log_probability: float  # log pi(stop decision actually taken)
    # Collection-time completion prediction sigma(completion_logit) --
    # diagnostic only (its supervision label is objective_satisfied_before_action
    # below). None when the completion predictor is disabled.
    completion_probability: float | None

    nasimemu_reward: float
    consultation_cost: float
    training_reward: float
    terminated: bool
    truncated: bool

    # Only meaningful when terminated is False and (truncated or this is the
    # last record of a rollout collection window): the value estimate of the
    # state immediately following this step, needed to bootstrap GAE across
    # a rollout-window cutoff. See learning/gae.py.
    bootstrap_value: float | None = None

    # Cheap, scalar-only additions for decisions.csv (spec section 3) --
    # none of these retain any tensor or full observation, only what's
    # needed to reconstruct a compact metrics row after PPO replay.
    selected_action_type: str = ""
    objective_satisfied: bool = False
    objective_became_satisfied: bool = False
    # Compact scalars only (spec: no hidden simulator state/large
    # observations persisted merely to compute these) -- see
    # NasimEmuAdapter.sensitive_target_status. sensitive_targets_with_root
    # is derived (total - remaining), not separately queried.
    sensitive_targets_total: int | None = None
    sensitive_targets_with_root: int | None = None
    sensitive_targets_remaining: int | None = None
    # Decision-time truth: the objective/
    # target status that existed WHEN THE POLICY CHOSE THIS STEP'S ACTION --
    # i.e. queried from the live simulator before this step's action was
    # applied, never inferred retrospectively from the post-action
    # transition above. This answers "was FINISH already the correct
    # action at this decision?", a different question from
    # objective_satisfied/objective_became_satisfied (which describe the
    # state AFTER this step's action). objective_satisfied_before_action is
    # also the completion predictor's supervision label (privileged
    # training-only information): it is used only as a BCE target during PPO
    # updates and is never fed to the policy as an input; see
    # marla.environment.action_compatibility/visible_facts for what the
    # policy is actually allowed to see.
    objective_satisfied_before_action: bool = False
    sensitive_targets_remaining_before_action: int | None = None
    sensitive_targets_with_root_before_action: int | None = None
    # Observable subnet-exploration progress (spec sections 3-24), decision-
    # time, visible-only (built from marla.environment.visible_facts
    # .VisibleNetworkExploration -- known subnets = have >=1 visible host;
    # scanned = successful SubnetScan at least once). known_subnets_total
    # is the size of the KNOWN set, never the true scenario subnet count.
    known_subnets_total_before_action: int = 0
    known_subnets_scanned_before_action: int = 0
    known_exploration_frontier_remaining_before_action: bool = False
    # Visible-only "are all currently-confirmed-sensitive targets already
    # rooted" (None when no sensitive target is visible yet -- see
    # all_visible_sensitive_targets_rooted's own docstring for why that
    # must never collapse into True). Used for the frontier-conditional
    # FINISH diagnostic (P(FINISH | visible targets complete, frontier=...)),
    # which is deliberately a DIFFERENT question from the true-objective
    # one above (objective_satisfied_before_action).
    all_visible_sensitive_targets_rooted_before_action: bool | None = None
    has_visible_sensitive_target_before_action: bool = False
    # Every currently visible host is compromised (decision time, visible-only);
    # restricts completion-aware stopping supervision when configured.
    all_visible_hosts_compromised_before_action: bool = False
    state_delta: StateDelta = field(default_factory=lambda: StateDelta(0, 0, 0, 0, AccessGain.NONE))
    # Set after collection, once the rollout's total step count is known
    # (mirrors EpisodeSummary.rollout below) -- None only for a StepRecord
    # never passed through run_training_loop (e.g. constructed directly in
    # a unit test).
    global_environment_step: int | None = None
    rollout: int | None = None
    # Multi-environment PPO collection (spec: the 2048-transition, 4-
    # independent-environment-stream ablation) -- which of N independent
    # environment streams this record came from, purely for diagnostic/
    # reporting purposes (spec section 41's per-environment metrics).
    # None for every single-environment run (the default, unchanged
    # behavior) -- never read by GAE, chunking, or PPO update logic,
    # which all key exclusively on `episode_id` (see
    # RolloutCollector.__init__'s `episode_id_offset` for how episode_id
    # stays globally unique across streams without this field's help).
    env_index: int | None = None

    # Evidence/history action context (marla.environment.action_context),
    # computed from the pre-action state for EVERY run -- the policy only
    # receives the blocks its configuration enables (select_action_context),
    # but decisions.csv metrics use both. (N, EVIDENCE_FEATURE_DIM) /
    # (N, HISTORY_FEATURE_DIM), legal_action_descriptors order; same
    # training-buffer-only/replay-reuse contract as compatibility_features.
    evidence_features: torch.Tensor | None = None
    history_features: torch.Tensor | None = None
    # (N, INFORMATION_GAP_FEATURE_DIM) when policy.information_gain is on
    # (same contract), else None; and the predictor's collection-time
    # estimate for the selected action (metric only; None for FINISH).
    information_gap_features: torch.Tensor | None = None
    predicted_information_gain: float | None = None
    # Query Gate context c_t (policy.query_gate.context_features; None
    # otherwise and for FINISH-only states) -- replayed verbatim -- and the
    # decisions since the last visible progress (every run; metric).
    query_context: torch.Tensor | None = None
    steps_since_progress: int | None = None
    # Exploration-aware stop head input u_t (policy.stop_head.exploration_features;
    # None otherwise) -- replayed verbatim -- and the raw decision-time count of
    # known unscanned subnets a visible host could scan now (every run; metric).
    stop_exploration_features: torch.Tensor | None = None
    known_subnets_unscanned_accessible_before_action: int = 0
    # Metric-only summaries: the selected action's pre-action evidence/history
    # and its observable outcome (None for FINISH, which runs no action).
    selected_action_context: SelectedActionContext | None = None
    observed_outcome: ObservedActionOutcome | None = None

    # Assisted-variant fields; left at defaults in the baseline.
    sampled_query: bool = False
    old_query_probability: float | None = None
    old_query_log_probability: float | None = None
    # Subnet-scoped consultation (spec sections 2-13): scores/subnet/indices
    # are stored in CONSULTED order/scope, never global -- consulted_action_indices[j]
    # is the GLOBAL legal_action_descriptors position that
    # plan_maker_scores_in_action_order[j] scored. Both None when not
    # queried; both populated (possibly consulted_subnet=None, a
    # single-element indices list for FINISH-only) whenever sampled_query
    # is True, accepted or not -- PPO replay (learning/ppo.py) reuses this
    # EXACT stored routing context rather than recomputing or re-querying
    # it (spec section 13/14: frozen, stop-gradient routing context).
    consulted_subnet: int | None = None
    consulted_action_indices: list[int] | None = None
    global_candidate_action_count: int | None = None
    plan_maker_scores_in_action_order: list[float] | None = None
    plan_maker_validation_status: str | None = None
    plan_maker_response_status: str | None = None
    plan_maker_request_id: str | None = None
    plan_maker_latency_ms: float | None = None
    plan_maker_artifact_path: str | None = None
    plan_maker_input_tokens: int | None = None
    plan_maker_output_tokens: int | None = None
    plan_maker_total_tokens: int | None = None
    plan_maker_reasoning_tokens: int | None = None
    # Number of recent-action entries sent with this consultation; None when
    # no history was sent (not queried, or consultation.action_history off).
    plan_maker_history_length: int | None = None
    # Subnet discouragement (consultation.subnet_discouragement): the Plan
    # Maker's d_t of an accepted response -- external advisory context PPO
    # replay reuses verbatim, like the scores --, whether it moved
    # probability (False when the consulted subnet holds every ordinary
    # action), and the consulted subnet's conditional probability mass with
    # and without it (diagnostics; None when not queried).
    plan_maker_subnet_discouragement: float | None = None
    subnet_discouragement_applied: bool | None = None
    consulted_subnet_probability: float | None = None
    consulted_subnet_probability_before_discouragement: float | None = None
    normalized_advice: list[float] | None = None
    beta: float | None = None
    alpha: float | None = None
    # IJCAI experimental controls (None outside assisted evaluation controls):
    # who decided to query (learned_gate | forced_never | forced_always |
    # predefined), the predefined strategy's probability, whether a budget
    # refused the consultation, the episode's remaining allowance before this
    # decision, and whether the advisory response came from a cache.
    query_source: str | None = None
    strategy_query_probability: float | None = None
    budget_refused: bool | None = None
    budget_remaining_gpu_seconds: float | None = None
    plan_maker_cache_hit: bool | None = None
    # Plan Maker KV-cache path of this consultation ("static" fast path,
    # "dynamic_fallback" slow path, "dynamic" when no static cache is
    # configured), configured static capacity and the request's required
    # context (input + reserved output tokens); None when not queried, for
    # cache replays and for backends that do not report them.
    plan_maker_kv_cache_path: str | None = None
    plan_maker_kv_cache_capacity_tokens: int | None = None
    plan_maker_context_required_tokens: int | None = None


@dataclass
class EpisodeSummary:
    """Success semantics (do not conflate these -- see each field's own
    docstring): ``objective_reached`` is true the instant the simulator
    state satisfies the objective, independent of FINISH; ``successful_finish``
    (and its synonym ``episode_success``) additionally requires the policy
    to have explicitly selected FINISH while that held. A timeout after the
    objective was reached is ``objective_reached=True`` but
    ``successful_finish=False`` -- a real, important diagnostic case, not a
    plain failure indistinguishable from never having reached the objective
    at all.
    """

    run_id: str
    episode_id: int
    seed: int
    # DEPRECATED: kept only for backward compatibility with existing
    # analysis code that reads this column. Identical to
    # ``successful_finish`` -- NEVER to ``objective_reached`` -- and new
    # code should read ``successful_finish``/``episode_success`` instead,
    # which say what they mean without relying on institutional memory of
    # what "goal_success" was defined to mean.
    goal_success: bool
    nasimemu_return: float
    training_return: float
    environment_steps: int
    # First step at which the objective became satisfied, regardless of
    # whether/when FINISH was later selected -- decoupled from finish_step
    # below (spec section 5). None if the objective was never satisfied.
    steps_to_goal: int | None
    # The step at which FINISH was selected, whether or not that made the
    # episode a success (a premature FINISH still has a finish_step, just
    # no steps_to_goal). None for a truncated (timeout) episode.
    finish_step: int | None
    episode_seconds: float
    finish_reason: str
    consultation_count: int = 0
    consultation_cost: float = 0.0
    schema_rejection_count: int = 0
    # Which training rollout this episode belongs to (training episode) or
    # immediately followed (eval episode) -- lets metrics/plots bucket
    # returns by training progress instead of raw episode index. None for
    # episodes summarized outside run_training_loop (e.g. direct
    # RolloutCollector use in tests).
    rollout: int | None = None
    # finish_step - steps_to_goal, only for a genuinely successful episode
    # (successful_finish) where both exist -- see spec section 5. Not
    # meaningful (left None) for a premature finish or a timeout.
    finish_delay_steps: int | None = None
    # True for an evaluation episode -- deterministic (greedy, e.g. from
    # run_evaluation_episodes) or STOCHASTIC_POLICY evaluation with an
    # explicit EvaluationSampler -- contributing nothing to the PPO buffer.
    # False for an ordinary stochastic training episode.
    is_eval: bool = False
    # True the moment adapter.objective_satisfied() ever becomes True
    # during this episode (all sensitive targets rooted), regardless of
    # whether/when FINISH was selected afterward. Equivalent to
    # ``steps_to_goal is not None`` -- kept as its own explicit boolean so
    # analysis code doesn't have to re-derive it from a timing field.
    objective_reached: bool = False
    # True only if the policy explicitly selected FINISH while the
    # objective held (identical value to the deprecated ``goal_success``).
    successful_finish: bool = False
    # MARLA's protocol defines "successful episode" as an explicit FINISH
    # after the objective is satisfied -- so this is always identical to
    # ``successful_finish``, never to ``objective_reached``. Kept as a
    # separate, explicitly-documented field rather than expecting every
    # reader to know that definition (spec section 20).
    episode_success: bool = False
    # The synthetic FINISH reward included in nasimemu_return (the FINISH
    # transition performs no NASimEmu action, so its whole reward comes from
    # marla.environment.finish); 0.0 for a timeout. nasimemu_return -
    # finish_reward is the native NASimEmu return.
    finish_reward: float = 0.0
    # Final simulator state at episode end (whether ended by FINISH or by
    # truncation) -- a direct query, not a running/cached value, so it is
    # correct even when FINISH (which itself performs no simulator action)
    # ends the episode.
    sensitive_targets_total: int | None = None
    sensitive_targets_with_root_final: int | None = None
    sensitive_targets_remaining_final: int | None = None
    # Scenario provenance: the effective realization seed and regeneration
    # attempt NASimEmuAdapter reported for this episode, and -- when the
    # episode seed came from an explicit seed collection -- the collection
    # row index, split and recorded exact realization fingerprint.
    realization_seed: int | None = None
    regeneration_attempt: int | None = None
    seed_collection_index: int | None = None
    seed_collection_split: str | None = None
    scenario_fingerprint: str | None = None
    # Consultation budget bookkeeping (evaluation controls; None otherwise).
    budget: dict | None = None
    plan_maker_cache_hits: int = 0


class RolloutCollector:
    """Collects fixed-length rollout windows, resuming across calls.

    One :class:`NasimEmuAdapter`/:class:`RecurrentPolicy` pair per instance,
    matching MARLA's non-vectorized, single-environment design.
    """

    def __init__(
        self,
        adapter: NasimEmuAdapter,
        policy: RecurrentPolicy,
        run_id: str,
        base_seed: int,
        consultation_enabled: bool = False,
        consultation_cost: float = 0.0,
        consult_fn: ConsultFn | None = None,
        stop_event: asyncio.Event | None = None,
        deterministic: bool = False,
        overrides: EvaluationOverrides | None = None,
        episode_id_offset: int = 0,
        env_index: int | None = None,
        evaluation_sampler: EvaluationSampler | None = None,
        consultation_options: ConsultationOptions | None = None,
        deterministic_stop_threshold: float | None = None,
        seed_schedule: SeedSchedule | None = None,
        consultation_sampling_seed: int | None = None,
        max_episodes: int | None = None,
    ) -> None:
        """``episode_id_offset``/``env_index``: multi-environment PPO
        collection support (spec: the 2048-transition, 4-independent-
        environment-stream ablation). Both default to values that make
        this collector byte-identical to before they existed:
        ``episode_id_offset=0`` means episode IDs start at 1 exactly as
        always; ``env_index=None`` leaves ``StepRecord.env_index`` unset
        on every record this collector produces. When multiple
        ``RolloutCollector`` instances are combined into one PPO batch
        (see ``learning.rollout.env_seed_and_episode_offset`` and
        ``learning.trainer.run_training_loop``'s multi-env branch), each
        instance is given a DISTINCT, non-overlapping
        ``episode_id_offset`` so ``episode_id`` remains a globally unique
        episode identifier across every stream in the combined batch --
        this is what lets every existing "group by episode_id" code path
        (GAE-adjacent chunking, decision-row building, the value-
        calibration/probe state-selection tooling) keep working completely
        UNCHANGED on a multi-env batch, with zero risk of two different
        environments' episode 1 being confused for one another.
        ``env_index`` is purely a diagnostic/reporting field (per-
        environment metrics, spec section 41) -- no GAE, chunking, or PPO
        logic ever reads it.

        ``evaluation_sampler``: STOCHASTIC_POLICY evaluation only (see
        :mod:`marla.evaluation.sampling`). When given, every query/action
        draw this collector makes comes from the sampler's explicit
        per-episode streams instead of torch's global RNG; the
        distributions sampled from are unchanged. ``None`` (training, and
        GREEDY evaluation) leaves behavior exactly as before. Mutually
        exclusive with ``deterministic=True``.
        """
        if consultation_enabled and consult_fn is None:
            raise ValueError("consult_fn is required when consultation_enabled=True")
        if deterministic and evaluation_sampler is not None:
            raise ValueError("evaluation_sampler (stochastic evaluation) cannot be combined with deterministic=True")
        # Greedy evaluation only: FINISH iff p_stop >= this threshold (0.5 =
        # the Bernoulli mode, MARLA's rule). Calibration without touching the
        # weights; never used for training collection.
        if deterministic_stop_threshold is not None and not deterministic:
            raise ValueError("deterministic_stop_threshold requires deterministic (greedy) evaluation")
        if deterministic_stop_threshold is not None and not 0.0 < deterministic_stop_threshold < 1.0:
            raise ValueError("deterministic_stop_threshold must be in (0, 1)")
        self._stop_threshold = 0.5 if deterministic_stop_threshold is None else float(deterministic_stop_threshold)

        self._adapter = adapter
        self._policy = policy
        self._run_id = run_id
        self._seed_counter = base_seed
        self._consultation_enabled = consultation_enabled
        self._consultation_cost = consultation_cost
        self._consult_fn = consult_fn
        self._stop_event = stop_event
        # Greedy (argmax) action/query selection instead of sampling, for a
        # deterministic evaluation pass (see run_evaluation_episodes) -- not
        # used by ordinary training rollout collection.
        self._deterministic = deterministic
        # Evaluation-only ablation hooks (research/aamas2027). None on every
        # real `marla run` training/eval path (trainer.py never passes this)
        # -- see marla.evaluation.overrides for what each field does.
        self._overrides = overrides
        self._fallback_rng = random.Random(overrides.fallback_rng_seed) if overrides is not None else None
        self._episode_id_offset = episode_id_offset
        self._env_index = env_index
        self._evaluation_sampler = evaluation_sampler
        self._consultation_options = consultation_options or ConsultationOptions()
        # Explicit seed collection (marla.scenarios.seed_collection): every
        # episode seed comes from it; no sequential fallback.
        self._seed_schedule = seed_schedule
        self._episode_seed_entry = None
        # Predefined consultation strategy and per-episode budget.
        self._strategy = None
        self._budget = None
        if overrides is not None and overrides.query_strategy is not None:
            from marla.evaluation.consultation_strategy import ConsultationStrategy

            if consultation_sampling_seed is None:
                raise ValueError("a predefined consultation strategy needs consultation_sampling_seed")
            self._strategy = ConsultationStrategy(overrides.query_strategy, int(consultation_sampling_seed))
        if overrides is not None and consultation_enabled:
            from marla.evaluation.consultation_strategy import ConsultationBudget

            self._budget = ConsultationBudget(overrides.consultation_allowance_gpu_seconds)
        self._episode_cache_hits = 0
        # Evaluation episode cap: once this many episodes have ended, collect()
        # returns instead of starting another (no extra episode, no extra seed,
        # no discarded consultations). None = the step budget alone decides.
        if max_episodes is not None and max_episodes < 1:
            raise ValueError("max_episodes must be >= 1")
        self._max_episodes = max_episodes
        self._completed_episodes = 0

        self._episode_id = episode_id_offset
        # Episode-local evidence/host-action memory of this one stream.
        self._action_memory = EpisodeActionMemory()
        self._state: EnvironmentState | None = None
        self._rstate: RecurrentState | None = None
        self._episode_seed = 0
        self._episode_start_time = 0.0
        self._episode_nasimemu_return = 0.0
        self._episode_training_return = 0.0
        self._episode_finish_reward = 0.0
        self._episode_steps = 0
        self._steps_to_goal: int | None = None
        self._finish_step: int | None = None
        self._objective_satisfied_so_far = False
        self._episode_consultation_count = 0
        self._episode_consultation_cost_total = 0.0
        self._episode_schema_rejection_count = 0

    @property
    def next_episode_seed(self) -> int:
        """The seed the *next* episode this collector starts will use.

        A resumed training run passes this (from the prior invocation's
        final value, via ``CheckpointMetadata.next_episode_seed``) as the
        new collector's ``base_seed``, so episode seeds keep progressing
        forward instead of repeating the same sequence a fresh run with
        ``base_seed=experiment.seed`` would collect.
        """
        return self._seed_counter

    @property
    def seed_schedule(self):
        return self._seed_schedule

    def _start_new_episode(self) -> None:
        if self._seed_schedule is not None:
            entry = self._seed_schedule.next_entry()
            seed = entry.requested_seed
        else:
            entry = None
            seed = self._seed_counter
        self._seed_counter += 1
        self._state = self._adapter.reset(seed=seed)
        self._episode_seed_entry = entry
        realization = getattr(self._adapter, "realization_seed", None)
        if entry is not None and realization is not None \
                and int(realization) != entry.realization_seed:
            raise RuntimeError(
                f"seed collection {self._seed_schedule.collection.path} index {entry.index}: requested seed "
                f"{seed} produced realization seed {realization}, the collection records "
                f"{entry.realization_seed} -- the realization is not reproduced"
            )
        if self._strategy is not None:
            self._strategy.start_episode(seed)
        if self._budget is not None:
            self._budget.reset()
        self._episode_cache_hits = 0
        self._rstate = self._policy.initial_recurrent_state()
        self._action_memory.reset()
        self._episode_id += 1
        self._episode_seed = seed
        if self._evaluation_sampler is not None:
            self._evaluation_sampler.start_episode(seed)
        self._episode_start_time = time.monotonic()
        self._episode_nasimemu_return = 0.0
        self._episode_training_return = 0.0
        self._episode_finish_reward = 0.0
        self._episode_steps = 0
        self._steps_to_goal = None
        self._finish_step = None
        self._objective_satisfied_so_far = False
        self._episode_consultation_count = 0
        self._episode_consultation_cost_total = 0.0
        self._episode_schema_rejection_count = 0

    async def collect(self, num_steps: int) -> tuple[list[StepRecord], list[EpisodeSummary]]:
        if self._state is None:
            self._start_new_episode()

        records: list[StepRecord] = []
        summaries: list[EpisodeSummary] = []

        for i in range(num_steps):
            if self._stop_event is not None and self._stop_event.is_set():
                logger.info("  stop requested; ending this rollout early at step %d/%d", i, num_steps)
                break

            if i % STEP_LOG_INTERVAL == 0:
                logger.info("  step %d/%d (episode %d)", i + 1, num_steps, self._episode_id)

            # Tags any advisory/correction message this decision sends
            # (messages.csv, see marla.messaging.telemetry) with the
            # decision it belongs to -- a no-op when no message telemetry
            # is active for this run (e.g. baseline/unit tests).
            telemetry.set_context(episode_id=self._episode_id, environment_step=self._episode_steps)

            state = self._state
            rstate = self._rstate
            assert state is not None and rstate is not None

            legal_actions = self._adapter.legal_actions(state)
            graph_obs = self._adapter.to_pyg_data(
                state, include_subnet_scan_feature=self._policy.visible_subnet_exploration_enabled
            )
            # Computed once, here, from the live pre-action state -- passed
            # explicitly into policy.step() and stored verbatim on this
            # step's StepRecord, so PPO replay reuses the identical tensor
            # rather than recomputing it later (spec section 11; the
            # simulator must never be called again during replay).
            facts_by_target = extract_visible_host_facts(state)
            compatibility_matrix = compute_compatibility_matrix(legal_actions, facts_by_target)
            # Visible-only global progress summary (FINISH-learnability
            # investigation, spec section 18; extended with observable
            # subnet-exploration progress) -- computed from the exact same
            # state as compatibility_matrix above, passed explicitly into
            # policy.step() and stored verbatim on this step's StepRecord,
            # for the same replay-consistency reason. assemble_visible_progress
            # only includes each component the policy was actually
            # constructed with (spec: disabling a component removes it
            # from the input, never just zeroes it).
            exploration = extract_visible_network_exploration(state)
            visible_progress = assemble_visible_progress(
                facts_by_target, exploration,
                self._policy.visible_target_progress_enabled, self._policy.visible_subnet_exploration_enabled,
            )
            # FINISH diagnostic: the objective/target status AT THE MOMENT
            # the policy is about to decide, queried from the live
            # simulator before this step's action is applied below -- never
            # inferred after the fact from the resulting transition. This
            # is diagnostic simulator truth (for decisions.csv only), not a
            # policy input: nothing here is passed into policy.step().
            objective_satisfied_before_action = self._adapter.objective_satisfied()
            sensitive_targets_total_before, sensitive_targets_remaining_before = self._adapter.sensitive_target_status()
            # Exploration diagnostics (spec sections 21-24) -- built from
            # the SAME VisibleNetworkExploration used for the policy input
            # above (never a second interpretation), plus the visible-only
            # "are all currently-visible sensitive targets rooted" flag
            # used for the frontier-conditional FINISH diagnostic.
            known_subnets_total_before_action = len(exploration.known_subnets)
            known_subnets_scanned_before_action = len(exploration.successfully_scanned_subnets)
            known_exploration_frontier_remaining_before_action = exploration.known_exploration_frontier_remaining
            all_visible_sensitive_targets_rooted_before_action = all_visible_sensitive_targets_rooted(facts_by_target)
            has_visible_sensitive_target_before_action = any(f.is_sensitive_target for f in facts_by_target.values())
            all_visible_hosts_compromised_before_action = bool(facts_by_target) and all(
                f.compromised for f in facts_by_target.values()
            )
            # Evidence/history context from the same pre-action state and the
            # episode's past outcomes only; stored verbatim on the record.
            evidence_matrix = self._action_memory.evidence_matrix(legal_actions, facts_by_target, state)
            history_matrix = self._action_memory.history_matrix(legal_actions, facts_by_target, self._episode_steps)
            information_gap_matrix = (
                self._action_memory.information_gap_matrix(legal_actions, facts_by_target)
                if self._policy.information_gain_enabled else None
            )
            # Observable subnet-scan coverage (same exploration object as above);
            # the stop head receives it only when configured.
            exploration_counts = subnet_exploration_counts(facts_by_target, exploration)
            stop_exploration_features = (
                compute_stop_exploration_features(exploration_counts)
                if self._policy.stop_exploration_enabled else None
            )
            step_out = self._policy.step(
                graph_obs, legal_actions, rstate, compatibility_matrix, visible_progress,
                action_context=self._policy.select_action_context(
                    evidence_matrix, history_matrix, information_gap_matrix
                ),
                stop_features=stop_exploration_features,
            )

            # Observable progress/uncertainty context of the query decision
            # (past outcomes only), stored for replay; steps_since_progress is
            # recorded for every run (decisions.csv).
            steps_since_progress = self._action_memory.steps_since_progress(self._episode_steps)
            query_context = (
                self._action_memory.query_context(self._episode_steps, facts_by_target)
                if self._consultation_enabled and self._policy.query_gate_context_enabled else None
            )
            decision = await self._decide(legal_actions, step_out, state, query_context)
            action_index = decision["action_index"]
            selected = legal_actions[action_index]
            assert selected.is_finish == decision["stop_selected"]

            transition = self._adapter.step(selected)
            consultation_cost = decision["consultation_cost"]
            training_reward = transition.nasimemu_reward - consultation_cost

            # Called explicitly, not read from transition.info: the info
            # dict only ever carries "objective_satisfied" on the FINISH
            # branch (see NasimEmuAdapter.step), but steps_to_goal now needs
            # this on *every* step to detect the exact transition step,
            # independent of whether/when FINISH is later selected (spec
            # section 5). Cheap: a direct query of the underlying env's own
            # current state, not derived from any stored snapshot.
            objective_satisfied_now = self._adapter.objective_satisfied()
            objective_became_satisfied = objective_satisfied_now and not self._objective_satisfied_so_far
            sensitive_targets_total, sensitive_targets_remaining = self._adapter.sensitive_target_status()
            state_delta = compute_state_delta(state, transition.state)

            selected_action_context = self._action_memory.selected_action_context(
                selected, facts_by_target, evidence_matrix[action_index]
            )
            observed_outcome = None
            if transition.state is not None:
                facts_after = extract_visible_host_facts(transition.state)
                observed_outcome = observed_action_outcome(state, transition, facts_by_target, facts_after)
                self._action_memory.record(selected, self._episode_steps, facts_after, observed_outcome)
                self._action_memory.log_executed(
                    selected, self._episode_steps, facts_by_target, facts_after, state, transition.state,
                    observed_outcome, consulted=decision["sampled_query"],
                    advice_accepted=decision["plan_maker_validation_status"] == "accepted",
                )

            # A stop request arriving during this step's (possibly slow,
            # blocking) consultation makes this record the last one of the
            # window too, exactly like reaching the end of num_steps -- GAE
            # requires a bootstrap value for whichever record ends up last
            # in a non-terminated window (see learning/gae.py), and the stop
            # is checked again at the top of the loop before the next step.
            stop_requested = self._stop_event is not None and self._stop_event.is_set()
            is_last_in_window = i == num_steps - 1 or stop_requested

            # Computed once, right here, from the ACTUAL sampled_query --
            # never a second time with a different assumption. Invariant:
            # this is exactly the RecurrentState normal live continuation
            # would install for step t+1, regardless of whether t+1 is only
            # ever consumed by a bootstrap value probe (rollout-cutoff or
            # time-limit truncation), by normal continuation, or both would
            # have used it had the episode not ended -- there is no separate
            # "boundary" recurrent-state path that can drift from this one.
            # None only when the episode truly ends here (terminated), since
            # there is no s_{t+1} to build a state for.
            next_rstate = None
            if not transition.terminated:
                next_rstate = self._policy.advance_recurrent_state(
                    step_out, action_index,
                    self._policy.recurrent_reward_input(transition.nasimemu_reward, training_reward),
                    query=decision["sampled_query"],
                )

            bootstrap_value: float | None = None
            if not transition.terminated and (transition.truncated or is_last_in_window):
                bootstrap_value = self._bootstrap_value(transition.state, next_rstate)

            record = StepRecord(
                run_id=self._run_id,
                episode_id=self._episode_id,
                environment_step=self._episode_steps,
                observation_id=f"observation-{self._episode_id}-{self._episode_steps}",
                compatibility_features=compatibility_matrix,
                visible_progress=visible_progress,
                evidence_features=evidence_matrix,
                history_features=history_matrix,
                information_gap_features=information_gap_matrix,
                query_context=query_context,
                steps_since_progress=steps_since_progress,
                stop_exploration_features=stop_exploration_features,
                known_subnets_unscanned_accessible_before_action=exploration_counts.unscanned_accessible,
                predicted_information_gain=(
                    float(torch.sigmoid(step_out.information_gain_logits[action_index].detach()))
                    if step_out.information_gain_logits is not None and not selected.is_finish else None
                ),
                selected_action_context=selected_action_context,
                observed_outcome=observed_outcome,
                graph_data=graph_obs.data,
                node_key_to_index=graph_obs.node_key_to_index,
                legal_action_descriptors=legal_actions,
                initial_gru_hidden_state=rstate.z.detach().clone(),
                previous_action_embedding=rstate.previous_action_embedding.detach().clone(),
                previous_training_reward=rstate.previous_reward,
                previous_query=bool(rstate.previous_query),
                base_logits=step_out.base_logits.detach().clone(),
                final_logits=decision["final_logits"],
                selected_action_index=action_index,
                old_action_log_probability=decision["action_log_prob"],
                old_joint_log_probability=decision["joint_log_prob"],
                critic_value=float(step_out.value.detach()),
                stop_logit=float(step_out.stop_logit.detach()),
                old_stop_probability=decision["stop_probability"],
                stop_selected=decision["stop_selected"],
                old_stop_log_probability=decision["stop_log_prob"],
                completion_probability=(
                    float(torch.sigmoid(step_out.completion_logit.detach()))
                    if step_out.completion_logit is not None else None
                ),
                nasimemu_reward=transition.nasimemu_reward,
                consultation_cost=consultation_cost,
                training_reward=training_reward,
                terminated=transition.terminated,
                truncated=transition.truncated,
                bootstrap_value=bootstrap_value,
                sampled_query=decision["sampled_query"],
                old_query_probability=decision["query_probability"],
                old_query_log_probability=decision["query_log_prob"],
                consulted_subnet=decision["consulted_subnet"],
                consulted_action_indices=decision["consulted_action_indices"],
                global_candidate_action_count=decision["global_candidate_action_count"],
                plan_maker_scores_in_action_order=decision["plan_maker_scores"],
                plan_maker_validation_status=decision["plan_maker_validation_status"],
                plan_maker_response_status=decision["plan_maker_response_status"],
                plan_maker_request_id=decision["plan_maker_request_id"],
                plan_maker_latency_ms=decision["plan_maker_latency_ms"],
                plan_maker_input_tokens=decision["plan_maker_input_tokens"],
                plan_maker_output_tokens=decision["plan_maker_output_tokens"],
                plan_maker_total_tokens=decision["plan_maker_total_tokens"],
                plan_maker_reasoning_tokens=decision["plan_maker_reasoning_tokens"],
                plan_maker_history_length=decision["plan_maker_history_length"],
                plan_maker_subnet_discouragement=decision["plan_maker_subnet_discouragement"],
                subnet_discouragement_applied=decision["subnet_discouragement_applied"],
                consulted_subnet_probability=decision["consulted_subnet_probability"],
                consulted_subnet_probability_before_discouragement=decision[
                    "consulted_subnet_probability_before_discouragement"
                ],
                normalized_advice=decision["normalized_advice"],
                beta=decision["beta"],
                alpha=decision["alpha"],
                query_source=decision["query_source"],
                strategy_query_probability=decision["strategy_query_probability"],
                budget_refused=decision["budget_refused"],
                budget_remaining_gpu_seconds=decision["budget_remaining_gpu_seconds"],
                plan_maker_cache_hit=decision["plan_maker_cache_hit"],
                plan_maker_kv_cache_path=decision["plan_maker_kv_cache_path"],
                plan_maker_kv_cache_capacity_tokens=decision["plan_maker_kv_cache_capacity_tokens"],
                plan_maker_context_required_tokens=decision["plan_maker_context_required_tokens"],
                selected_action_type=selected.action_type,
                objective_satisfied=objective_satisfied_now,
                objective_became_satisfied=objective_became_satisfied,
                sensitive_targets_total=sensitive_targets_total,
                sensitive_targets_with_root=sensitive_targets_total - sensitive_targets_remaining,
                sensitive_targets_remaining=sensitive_targets_remaining,
                objective_satisfied_before_action=objective_satisfied_before_action,
                sensitive_targets_remaining_before_action=sensitive_targets_remaining_before,
                sensitive_targets_with_root_before_action=(
                    sensitive_targets_total_before - sensitive_targets_remaining_before
                ),
                known_subnets_total_before_action=known_subnets_total_before_action,
                known_subnets_scanned_before_action=known_subnets_scanned_before_action,
                known_exploration_frontier_remaining_before_action=known_exploration_frontier_remaining_before_action,
                all_visible_sensitive_targets_rooted_before_action=all_visible_sensitive_targets_rooted_before_action,
                has_visible_sensitive_target_before_action=has_visible_sensitive_target_before_action,
                all_visible_hosts_compromised_before_action=all_visible_hosts_compromised_before_action,
                state_delta=state_delta,
                env_index=self._env_index,
            )
            records.append(record)

            self._episode_nasimemu_return += transition.nasimemu_reward
            self._episode_training_return += training_reward
            if selected.is_finish:
                self._episode_finish_reward = transition.nasimemu_reward
            self._episode_steps += 1
            if decision["sampled_query"]:
                self._episode_consultation_count += 1
                self._episode_consultation_cost_total += consultation_cost
                if decision["plan_maker_response_status"] == "schema_rejected":
                    self._episode_schema_rejection_count += 1
            if objective_became_satisfied:
                self._steps_to_goal = self._episode_steps
            self._objective_satisfied_so_far = self._objective_satisfied_so_far or objective_satisfied_now
            if selected.is_finish:
                self._finish_step = self._episode_steps

            if transition.terminated or transition.truncated:
                # Unchanged fundamental rule: success requires an explicit
                # FINISH selection while the objective holds, not merely
                # having satisfied it at some point (see steps_to_goal
                # above, which tracks that separately for credit-assignment
                # analysis, not for this pass/fail determination).
                # successful_finish (and its deprecated name, goal_success)
                # requires an EXPLICIT FINISH while the objective holds --
                # unchanged rule. objective_reached is independent of
                # FINISH entirely: it is true the instant the simulator
                # state satisfies the objective (self._objective_satisfied_so_far,
                # already updated above to include this step), whether or
                # not FINISH ever gets selected afterward -- this is what
                # distinguishes "timeout after reaching the objective"
                # (objective_reached=True, successful_finish=False) from
                # "never reached it at all" (both False), a distinction
                # `goal_success` alone could not express.
                successful_finish = selected.is_finish and objective_satisfied_now
                objective_reached = self._objective_satisfied_so_far
                finish_delay_steps = (
                    self._finish_step - self._steps_to_goal
                    if successful_finish and self._steps_to_goal is not None and self._finish_step is not None
                    else None
                )
                sensitive_targets_total, sensitive_targets_remaining = self._adapter.sensitive_target_status()
                summaries.append(
                    EpisodeSummary(
                        run_id=self._run_id,
                        episode_id=self._episode_id,
                        seed=self._episode_seed,
                        goal_success=successful_finish,
                        nasimemu_return=self._episode_nasimemu_return,
                        training_return=self._episode_training_return,
                        finish_reward=self._episode_finish_reward,
                        environment_steps=self._episode_steps,
                        steps_to_goal=self._steps_to_goal,
                        finish_step=self._finish_step,
                        finish_delay_steps=finish_delay_steps,
                        episode_seconds=time.monotonic() - self._episode_start_time,
                        finish_reason="finish" if selected.is_finish else "truncated",
                        consultation_count=self._episode_consultation_count,
                        consultation_cost=self._episode_consultation_cost_total,
                        schema_rejection_count=self._episode_schema_rejection_count,
                        is_eval=self._deterministic or self._evaluation_sampler is not None,
                        objective_reached=objective_reached,
                        successful_finish=successful_finish,
                        episode_success=successful_finish,
                        sensitive_targets_total=sensitive_targets_total,
                        sensitive_targets_with_root_final=sensitive_targets_total - sensitive_targets_remaining,
                        sensitive_targets_remaining_final=sensitive_targets_remaining,
                        realization_seed=getattr(self._adapter, "realization_seed", None),
                        regeneration_attempt=getattr(self._adapter, "regeneration_attempt", None),
                        seed_collection_index=(
                            self._episode_seed_entry.index if self._episode_seed_entry is not None else None
                        ),
                        seed_collection_split=(
                            self._episode_seed_entry.split if self._episode_seed_entry is not None else None
                        ),
                        scenario_fingerprint=(
                            self._episode_seed_entry.exact_fingerprint if self._episode_seed_entry is not None else None
                        ),
                        budget=self._budget.summary() if self._budget is not None else None,
                        plan_maker_cache_hits=self._episode_cache_hits,
                    )
                )
                self._state = None
                self._rstate = None
                self._completed_episodes += 1
                if self._max_episodes is not None and self._completed_episodes >= self._max_episodes:
                    break
                if i < num_steps - 1:
                    self._start_new_episode()
            else:
                self._state = transition.state
                self._rstate = next_rstate

            await asyncio.sleep(0)  # cooperative yield: let other local-mode agents run

        return records, summaries

    def _sample_stop(self, step_out) -> tuple[bool, float]:
        """FINISH-vs-CONTINUE, sampled before anything else (no query, no
        consultation yet). Returns ``(stop_selected, p_stop)``; FINISH is
        forced (``p_stop`` reported as 1.0) when no ordinary action exists."""
        if step_out.num_ordinary_actions == 0:
            return True, 1.0
        stop_probability = torch.sigmoid(step_out.stop_logit.detach())
        if self._deterministic:
            stop = bool(stop_probability.item() >= self._stop_threshold)  # Bernoulli mode at 0.5
        elif self._evaluation_sampler is not None:
            stop = self._evaluation_sampler.sample_stop(stop_probability)
        else:
            stop = bool(torch.distributions.Bernoulli(probs=stop_probability).sample().item())
        return stop, float(stop_probability)

    def _sample_ordinary_action(self, probs: torch.Tensor) -> int:
        if self._deterministic:
            return int(probs.argmax().item())
        if self._evaluation_sampler is not None:
            return self._evaluation_sampler.sample_action(probs)
        return int(torch.distributions.Categorical(probs=probs).sample().item())

    async def _decide(
        self, legal_actions: list[ActionDescriptor], step_out, state: EnvironmentState,
        query_context: torch.Tensor | None = None,
    ) -> dict:
        """The hierarchical decision: stop head first; on CONTINUE, steps 5-7
        of the core invariant (query gate, consultation, advice, ordinary-action
        selection). FINISH never queries the gate or consults the Plan Maker."""
        stop_selected, stop_probability = self._sample_stop(step_out)
        decision: dict = {
            "stop_selected": stop_selected,
            "stop_probability": stop_probability,
            "final_logits": step_out.base_logits.detach().clone(),
            "consultation_cost": 0.0,
            "sampled_query": False,
            "query_probability": None,
            "query_log_prob": None,
            "consulted_subnet": None,
            "consulted_action_indices": None,
            "global_candidate_action_count": None,
            "plan_maker_scores": None,
            "plan_maker_validation_status": None,
            "plan_maker_response_status": None,
            "plan_maker_request_id": None,
            "plan_maker_latency_ms": None,
            "plan_maker_input_tokens": None,
            "plan_maker_output_tokens": None,
            "plan_maker_total_tokens": None,
            "plan_maker_reasoning_tokens": None,
            "plan_maker_history_length": None,
            "plan_maker_subnet_discouragement": None,
            "subnet_discouragement_applied": None,
            "consulted_subnet_probability": None,
            "consulted_subnet_probability_before_discouragement": None,
            "normalized_advice": None,
            "beta": None,
            "alpha": None,
            "query_source": None,
            "strategy_query_probability": None,
            "budget_refused": None,
            "budget_remaining_gpu_seconds": None,
            "plan_maker_cache_hit": None,
            "plan_maker_kv_cache_path": None,
            "plan_maker_kv_cache_capacity_tokens": None,
            "plan_maker_context_required_tokens": None,
        }
        num_ordinary = step_out.num_ordinary_actions

        if stop_selected:
            joint = compute_joint_log_probability(step_out.stop_logit.detach(), num_ordinary, stop_selected=True)
            decision.update(
                action_index=len(legal_actions) - 1,
                action_log_prob=None,
                joint_log_prob=float(joint.joint_log_prob),
                stop_log_prob=float(joint.stop_log_prob),
            )
            return decision

        if not self._consultation_enabled:
            action_index = self._sample_ordinary_action(step_out.base_probs.detach())
            joint = compute_joint_log_probability(
                step_out.stop_logit.detach(), num_ordinary, stop_selected=False,
                final_logits=step_out.base_logits.detach(), selected_action_index=action_index,
            )
            decision.update(
                action_index=action_index,
                action_log_prob=float(joint.action_log_prob),
                joint_log_prob=float(joint.joint_log_prob),
                stop_log_prob=float(joint.stop_log_prob),
            )
            return decision

        # query_probability is computed and recorded (for comparison)
        # regardless of query_mode -- only which of NO_QUERY/ALWAYS_QUERY/the
        # predefined strategy/the gate's own decision actually gets *sampled*
        # is overridden. gate_available=False (inference-only assistance of a
        # checkpoint without a trained gate) never evaluates the gate.
        gate_available = self._overrides is None or self._overrides.gate_available
        query_probability = (
            compute_query_probability(self._policy, step_out, self._consultation_cost, query_context)
            if gate_available else None
        )
        strategy_probability = None
        if self._overrides is not None and self._overrides.query_mode == "never":
            sampled_query, query_source = False, "forced_never"
        elif self._overrides is not None and self._overrides.query_mode == "always":
            sampled_query, query_source = True, "forced_always"
        elif self._overrides is not None and self._overrides.query_mode == "predefined":
            assert self._strategy is not None
            base_entropy = float(torch.distributions.Categorical(probs=step_out.base_probs.detach()).entropy())
            sampled_query, strategy_probability = self._strategy.decide(base_entropy, num_ordinary)
            query_source = "predefined"
        elif self._deterministic:
            sampled_query = bool(query_probability.detach().item() >= 0.5)
        elif self._evaluation_sampler is not None:
            query_dist = torch.distributions.Bernoulli(probs=query_probability.detach())
            sampled_query = self._evaluation_sampler.sample_query(query_dist.probs)
        else:
            query_dist = torch.distributions.Bernoulli(probs=query_probability.detach())
            sampled_query = bool(query_dist.sample().item())
        if self._overrides is None or self._overrides.query_mode == "learned":
            query_source = "learned_gate"
        budget_refused = None
        budget_remaining = None
        if self._budget is not None:
            budget_remaining = self._budget.remaining
            budget_refused = False
            if sampled_query and not self._budget.admits(self._episode_steps):
                sampled_query, budget_refused = False, True

        consultation_cost = 0.0
        plan_maker_cache_hit = None
        plan_maker_confidence = None
        plan_maker_scores: list[float] | None = None
        plan_maker_request_id: str | None = None
        plan_maker_response_status: str | None = None
        plan_maker_validation_status: str | None = None
        plan_maker_latency_ms: float | None = None
        plan_maker_input_tokens: int | None = None
        plan_maker_output_tokens: int | None = None
        plan_maker_total_tokens: int | None = None
        plan_maker_reasoning_tokens: int | None = None
        plan_maker_kv_cache_path: str | None = None
        plan_maker_kv_cache_capacity_tokens: int | None = None
        plan_maker_context_required_tokens: int | None = None
        plan_maker_history_length: int | None = None
        plan_maker_subnet_discouragement: float | None = None
        discouragement_tensor: torch.Tensor | None = None
        consulted_subnet: int | None = None
        consulted_action_indices: list[int] | None = None
        global_candidate_action_count: int | None = None
        consulted_indices_tensor: torch.Tensor | None = None

        if sampled_query:
            assert self._consult_fn is not None
            consultation_cost = self._consultation_cost

            # Deterministic subnet routing (spec sections 3-7): s_t is a
            # function of the ordinary-action base logits, never
            # sampled/learned. Scoped BEFORE consult_fn is called, so every
            # consult_fn implementation (real SPADE path, DirectConsultant)
            # receives the already-scoped subset and neither can drift from
            # this single authoritative construction. FINISH is never in the
            # scope: the stop decision has already been made (CONTINUE).
            consulted_subnet = select_consulted_subnet(legal_actions, step_out.base_logits)
            scope = select_consulted_actions(legal_actions, consulted_subnet)
            assert scope.consulted_actions, "CONTINUE implies at least one ordinary action to consult on"
            consulted_action_indices = scope.consulted_indices
            global_candidate_action_count = scope.global_candidate_action_count
            observation = build_observation_summary(state)
            scoped_observation = build_scoped_observation(
                observation, consulted_subnet, include_scan_status=self._consultation_options.subnet_scan_status
            )
            logger.info(
                "  step %d (episode %d): querying Plan Maker, subnet=%s, %d/%d candidate action(s)...",
                self._episode_steps, self._episode_id, consulted_subnet,
                len(scope.consulted_actions), global_candidate_action_count,
            )
            # Optional request context, built here from this stream's own
            # episode memory (past actions only) and scoped to the consulted
            # subnet like the observation.
            request_context: dict = {}
            options = self._consultation_options
            if options.history_max_actions is not None:
                request_context["recent_actions"] = self._action_memory.recent_actions(
                    consulted_subnet, options.history_max_actions, options.history_other_subnets
                )
                plan_maker_history_length = len(request_context["recent_actions"])
            if options.subnet_discouragement:
                request_context["request_subnet_discouragement"] = True
            consult_start = time.monotonic()
            result = await self._consult_fn(
                scope.consulted_actions, self._episode_id, self._episode_steps,
                f"observation-{self._episode_id}-{self._episode_steps}",
                scoped_observation, consulted_subnet, global_candidate_action_count,
                **request_context,
            )
            logger.info(
                "  step %d (episode %d): Plan Maker responded in %.1fs: %s",
                self._episode_steps, self._episode_id, time.monotonic() - consult_start, result.status,
            )
            plan_maker_request_id = result.request_id
            plan_maker_response_status = result.status
            self._action_memory.record_consultation(self._episode_steps, accepted=result.status == "accepted")
            plan_maker_latency_ms = result.latency_ms
            plan_maker_cache_hit = bool(getattr(result, "cache_hit", False))
            if plan_maker_cache_hit:
                self._episode_cache_hits += 1
            if self._budget is not None:
                # Charged with the request's recorded latency (equivalent
                # GPU-seconds, also for cache replays -- see
                # marla.metrics.resource_accounting).
                self._budget.charge((result.latency_ms or 0.0) / 1000.0, self._episode_steps,
                                    cache_hit=plan_maker_cache_hit)
            plan_maker_input_tokens = result.input_tokens
            plan_maker_output_tokens = result.output_tokens
            plan_maker_total_tokens = result.total_tokens
            plan_maker_reasoning_tokens = result.reasoning_tokens
            plan_maker_kv_cache_path = getattr(result, "kv_cache_path", None)
            plan_maker_kv_cache_capacity_tokens = getattr(result, "kv_cache_capacity_tokens", None)
            plan_maker_context_required_tokens = getattr(result, "context_required_tokens", None)
            if result.status == "accepted":
                assert result.scores is not None
                plan_maker_validation_status = "accepted"
                plan_maker_confidence = torch.tensor(
                    [result.scores[a.action_id] for a in scope.consulted_actions],
                    dtype=torch.float32,
                    device=step_out.z.device,
                )
                plan_maker_scores = plan_maker_confidence.tolist()
                consulted_indices_tensor = torch.tensor(
                    scope.consulted_indices, dtype=torch.long, device=step_out.z.device
                )
                if result.subnet_discouragement is not None:
                    plan_maker_subnet_discouragement = float(result.subnet_discouragement)
                    discouragement_tensor = torch.tensor(
                        plan_maker_subnet_discouragement, dtype=torch.float32, device=step_out.z.device
                    )
            else:
                plan_maker_validation_status = "rejected"

        fixed_trust = self._overrides.fixed_trust if self._overrides is not None else None
        final_decision = compute_final_decision(
            self._policy, step_out, sampled_query, plan_maker_confidence, consulted_indices_tensor,
            subnet_discouragement=discouragement_tensor,
            **({"fixed_trust": fixed_trust} if fixed_trust is not None else {}),
        )
        if (
            self._overrides is not None and self._overrides.advice_application == "ignore"
            and final_decision.normalized_advice is not None
        ):
            # Advice obtained and recorded, but the action distribution stays
            # the base policy's (consultation side-effect diagnostic).
            final_decision = FinalDecision(
                final_logits=step_out.base_logits, beta=final_decision.beta, alpha=final_decision.alpha,
                normalized_advice=final_decision.normalized_advice, discouragement_shift=None,
            )

        # BETA_ZERO/BETA_ONE: only meaningful when advice was actually
        # obtained -- compute_final_decision already leaves normalized_advice
        # None for "not queried" and "queried but rejected", so this is a
        # deliberate no-op in both of those cases, not a gap. Never touches
        # decision.py/advice.py: it only recombines fields FinalDecision
        # already exposes.
        if (
            self._overrides is not None
            and self._overrides.beta_override is not None
            and final_decision.normalized_advice is not None
        ):
            beta_value = step_out.base_logits.new_tensor(self._overrides.beta_override)
            residual = final_decision.alpha * final_decision.normalized_advice
            if final_decision.discouragement_shift is not None:
                residual = residual - final_decision.discouragement_shift
            final_decision = FinalDecision(
                final_logits=step_out.base_logits + beta_value * residual,
                beta=beta_value,
                alpha=final_decision.alpha,
                normalized_advice=final_decision.normalized_advice,
                discouragement_shift=final_decision.discouragement_shift,
            )

        if self._overrides is not None and self._overrides.action_selection == "plan_maker_argmax":
            # PLAN_MAKER_ONLY: ignore the policy's ordinary-action
            # distribution (the stop decision above is still the policy's --
            # the Plan Maker never scores FINISH). Fixed, seeded fallback on
            # schema_rejected -- a documented fallback rule, never a re-use
            # of any learned policy output. plan_maker_confidence is LOCAL
            # (consulted-subset) length -- argmax over it is a LOCAL index,
            # mapped back to the legal_actions position via
            # consulted_action_indices (never a raw positional reuse across
            # the two spaces).
            if plan_maker_confidence is not None:
                assert consulted_action_indices is not None
                local_argmax = int(torch.argmax(plan_maker_confidence).item())
                action_index = consulted_action_indices[local_argmax]
            else:
                assert self._fallback_rng is not None
                action_index = self._fallback_rng.randrange(num_ordinary)
        else:
            action_index = self._sample_ordinary_action(torch.softmax(final_decision.final_logits.detach(), dim=-1))

        joint = compute_joint_log_probability(
            step_out.stop_logit.detach(), num_ordinary, stop_selected=False,
            final_logits=final_decision.final_logits.detach(), selected_action_index=action_index,
            query_probability=query_probability.detach() if query_probability is not None else None,
            sampled_query=sampled_query,
        )
        subnet_mass = subnet_mass_before = None
        if consulted_action_indices is not None:
            final_probs = torch.softmax(final_decision.final_logits.detach(), dim=-1)
            subnet_mass = float(final_probs[consulted_action_indices].sum())
            subnet_mass_before = subnet_mass
            if final_decision.discouragement_shift is not None:
                undiscouraged = final_decision.final_logits + final_decision.beta * final_decision.discouragement_shift
                subnet_mass_before = float(torch.softmax(undiscouraged.detach(), dim=-1)[consulted_action_indices].sum())

        decision.update({
            "action_index": action_index,
            "final_logits": final_decision.final_logits.detach().clone(),
            "action_log_prob": float(joint.action_log_prob),
            "joint_log_prob": float(joint.joint_log_prob),
            "stop_log_prob": float(joint.stop_log_prob),
            "consultation_cost": consultation_cost,
            "sampled_query": sampled_query,
            "query_probability": float(query_probability.detach()) if query_probability is not None else None,
            "query_log_prob": float(joint.query_log_prob) if joint.query_log_prob is not None else None,
            "query_source": query_source,
            "strategy_query_probability": strategy_probability,
            "budget_refused": budget_refused,
            "budget_remaining_gpu_seconds": budget_remaining,
            "plan_maker_cache_hit": plan_maker_cache_hit,
            "plan_maker_kv_cache_path": plan_maker_kv_cache_path,
            "plan_maker_kv_cache_capacity_tokens": plan_maker_kv_cache_capacity_tokens,
            "plan_maker_context_required_tokens": plan_maker_context_required_tokens,
            "consulted_subnet": consulted_subnet,
            "consulted_action_indices": consulted_action_indices,
            "global_candidate_action_count": global_candidate_action_count,
            "plan_maker_scores": plan_maker_scores,
            "plan_maker_validation_status": plan_maker_validation_status,
            "plan_maker_response_status": plan_maker_response_status,
            "plan_maker_request_id": plan_maker_request_id,
            "plan_maker_latency_ms": plan_maker_latency_ms,
            "plan_maker_input_tokens": plan_maker_input_tokens,
            "plan_maker_output_tokens": plan_maker_output_tokens,
            "plan_maker_total_tokens": plan_maker_total_tokens,
            "plan_maker_reasoning_tokens": plan_maker_reasoning_tokens,
            "plan_maker_history_length": plan_maker_history_length,
            "plan_maker_subnet_discouragement": plan_maker_subnet_discouragement,
            "subnet_discouragement_applied": (
                final_decision.discouragement_shift is not None if plan_maker_subnet_discouragement is not None else None
            ),
            "consulted_subnet_probability": subnet_mass,
            "consulted_subnet_probability_before_discouragement": subnet_mass_before,
            "normalized_advice": final_decision.normalized_advice.detach().tolist()
            if final_decision.normalized_advice is not None
            else None,
            "beta": float(final_decision.beta.detach()) if final_decision.beta is not None else None,
            "alpha": float(final_decision.alpha.detach()) if final_decision.alpha is not None else None,
        })
        return decision

    def _bootstrap_value(self, next_state, next_rstate) -> float:
        """V(s_{t+1}) for a rollout-cutoff or time-limit truncation boundary.

        ``next_rstate`` must be the exact same :class:`RecurrentState` normal
        live continuation would install for t+1 (built by the caller from
        the actual ``sampled_query`` at t, not reconstructed here with a
        different assumption) -- there is no separate boundary recurrent-
        state path, by construction. Called before this step's
        ``_episode_steps`` increment, so t+1's step index is
        ``_episode_steps + 1``; the action memory already holds step t's
        outcome.
        """
        assert next_state is not None
        assert next_rstate is not None
        next_legal = self._adapter.legal_actions(next_state)
        next_graph_obs = self._adapter.to_pyg_data(
            next_state, include_subnet_scan_feature=self._policy.visible_subnet_exploration_enabled
        )
        next_facts = extract_visible_host_facts(next_state)
        next_compatibility = compute_compatibility_matrix(next_legal, next_facts)
        next_exploration = extract_visible_network_exploration(next_state)
        next_visible_progress = assemble_visible_progress(
            next_facts, next_exploration,
            self._policy.visible_target_progress_enabled, self._policy.visible_subnet_exploration_enabled,
        )
        next_action_context = self._policy.select_action_context(
            self._action_memory.evidence_matrix(next_legal, next_facts, next_state),
            self._action_memory.history_matrix(next_legal, next_facts, self._episode_steps + 1),
            self._action_memory.information_gap_matrix(next_legal, next_facts)
            if self._policy.information_gain_enabled else None,
        )
        next_stop_features = (
            compute_stop_exploration_features(subnet_exploration_counts(next_facts, next_exploration))
            if self._policy.stop_exploration_enabled else None
        )
        with torch.no_grad():
            probe = self._policy.step(
                next_graph_obs, next_legal, next_rstate, next_compatibility, next_visible_progress,
                action_context=next_action_context, stop_features=next_stop_features,
            )
        return float(probe.value)


# Kept far above any realistic training seed range (base_seed is normally a
# small int from experiment.seed) so a deterministic evaluation pass never
# regenerates a scenario instance a training episode already used.
EVAL_SEED_OFFSET = 1_000_000_000

# Multi-environment PPO collection (spec: the 2048-transition, 4-
# independent-environment-stream ablation). Each of `num_envs` independent
# RolloutCollector instances needs (a) a distinct, non-overlapping
# base_seed range so no two streams' episodes ever reuse the same
# NASimEmu scenario-generation seed, and (b) a distinct, non-overlapping
# episode_id range so `episode_id` remains a globally unique episode
# identifier once all streams' records are combined into one PPO batch
# (see RolloutCollector.__init__'s own docstring). Both strides are kept
# far above any realistic per-stream episode count in a single collection
# window (mirrors EVAL_SEED_OFFSET's own reasoning above) -- deterministic,
# documented, reproducible.
ENV_SEED_STRIDE = 10_000_000
EPISODE_ID_STRIDE = 10_000_000


def env_base_seed(training_seed: int, env_index: int) -> int:
    """The ``base_seed`` one of ``num_envs`` independent RolloutCollector
    streams should use (spec section 14). Env 0 always gets exactly
    ``training_seed`` -- so a single-environment run (``num_envs=1``)
    uses the SAME base_seed the pre-multi-env ``RolloutCollector`` always
    used, byte-identical (spec section 6). Every other stream gets a
    distinct, non-overlapping range.
    """
    return training_seed + env_index * ENV_SEED_STRIDE


def env_episode_id_offset(env_index: int) -> int:
    """The ``episode_id_offset`` one of ``num_envs`` independent
    RolloutCollector streams should use. Env 0 always gets 0 (episode IDs
    start at 1, exactly the pre-multi-env convention -- spec section 6),
    every other stream gets a distinct, non-overlapping range.
    """
    return env_index * EPISODE_ID_STRIDE


async def run_evaluation_episodes(
    policy: RecurrentPolicy,
    adapter: NasimEmuAdapter,
    run_id: str,
    num_episodes: int,
    seed_start: int,
    consultation_enabled: bool = False,
    consultation_cost: float = 0.0,
    consult_fn: ConsultFn | None = None,
    consultation_options: ConsultationOptions | None = None,
) -> list[EpisodeSummary]:
    """Runs ``num_episodes`` deterministic (greedy) episodes with the
    current policy weights and reports their returns, contributing nothing
    to the PPO buffer -- an ``EvalCallback``-style periodic evaluation pass
    (see e.g. stable-baselines3), not a genuine held-out generalization
    test: MARLA's config has a single ``environment.scenario``, not a
    train/test scenario split, so this measures the current policy's
    performance without exploration noise on the same scenario training
    uses, not generalization to unseen scenarios.

    ``adapter`` must be a *different instance* than any adapter a training
    collector might resume mid-episode on -- ``NasimEmuAdapter`` wraps a
    genuinely mutable, stateful ``NASimEmuEnv`` (the live scenario
    instance, step index, ...), and this function's own ``reset()``/
    ``step()`` calls would otherwise silently overwrite that live state out
    from under a training collector's paused, resumed-next-rollout episode
    -- observed in practice for scenarios whose host count varies across
    resets (a "ranges of hosts" scenario file, which most bundled ones are)
    as a shape mismatch several steps later, not an error at the point of
    interference itself. ``run_training_loop`` builds a dedicated eval
    adapter for exactly this reason; only a caller with no concurrent
    training collector on the same adapter (e.g. a standalone evaluation
    script) may safely pass an adapter it also uses elsewhere, and only
    between full episodes.
    """
    policy.eval()
    try:
        collector = RolloutCollector(
            adapter=adapter,
            policy=policy,
            run_id=run_id,
            base_seed=seed_start,
            consultation_enabled=consultation_enabled,
            consultation_cost=consultation_cost,
            consult_fn=consult_fn,
            deterministic=True,
            consultation_options=consultation_options,
        )
        with torch.no_grad():
            _, summaries = await collector.collect(num_episodes * adapter.max_episode_steps)
    finally:
        policy.train()
    return summaries[:num_episodes]
