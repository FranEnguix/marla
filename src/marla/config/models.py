"""Pydantic models for the MARLA experiment configuration schema.

These models are the authoritative, validated representation of an
experiment YAML file (see spec section 19). Every field name mirrors the
YAML key exactly. Unknown keys are rejected (``extra="forbid"``) so typos
fail fast instead of being silently ignored.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

SUPPORTED_CONFIG_SCHEMA_VERSIONS = ("1.0",)

# A bare DNS name or IPv4 address -- the only xmpp.server forms compared
# against agent JID domains (see Config._check_external_xmpp_jid_domains).
_PLAIN_XMPP_DOMAIN = re.compile(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*")


def _jid_domain(jid: str) -> str:
    """Domain part of ``node@domain/resource`` (lowercased)."""
    return jid.split("/", 1)[0].rpartition("@")[2].strip().lower()


class MarlaBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ExperimentConfig(MarlaBaseModel):
    name: str
    run_id: str | None = None
    phase: Literal["training", "evaluation"] = "training"
    seed: int
    # Free-form provenance labels (e.g. the research protocol and job a run
    # belongs to: protocol, protocol_version, difficulty, replicate, job).
    # Recorded with the run; never read by training or evaluation. Empty
    # (the default) is omitted from config_hash.
    labels: dict[str, str] = Field(default_factory=dict)


class ExecutionConfig(MarlaBaseModel):
    mode: Literal["local", "distributed"]
    # Local mode only: whether ``marla run`` starts SPADE's embedded
    # ``pyjabber`` server (True, the default -- zero-setup, identical to
    # every release before this field existed) or connects every agent to
    # an already-running external XMPP server instead (False -- e.g.
    # Prosody, recommended for long assisted runs, see the README's
    # embedded-server limitation). Either way every configured agent still
    # runs in this one process; only who owns the XMPP server changes.
    # Ignored in distributed mode, which never starts an embedded server.
    # config_hash omits the default True (so pre-existing configs keep
    # their exact hash) but includes False (see
    # marla.config.loader.config_hash).
    embedded_xmpp_server: bool = True


class XmppConfig(MarlaBaseModel):
    server: str


class AgentIdentityConfig(MarlaBaseModel):
    """Identity of a SPADE agent: alias, JID, and where to find its password."""

    alias: str
    jid: str
    # Name of an environment variable holding the XMPP password. Never the
    # password itself: secrets are referenced, not embedded, so saved
    # configs can be stored/shared without redaction gymnastics.
    password_env: str | None = None


class SeedCollectionConfig(MarlaBaseModel):
    """An explicit, frozen scenario seed collection (see
    :mod:`marla.scenarios.seed_collection`) that supplies every episode seed
    of a training run instead of MARLA's sequential per-environment seeds.

    ``path``: a seed-list CSV -- ``marla-benchmark://<family>_<split>.csv``
    for the packaged IJCAI benchmark lists, or a filesystem path (relative
    to the config file). ``sha256``: when set, the file must match it
    exactly. ``streams``: the benchmark training streams (the ``stream``
    column) this run may use; ``None`` uses every row. ``assignment``:
    how the run's environment streams split the seeds (``interleaved``:
    env ``i`` of ``n`` takes positions ``i, i+n, ...``). ``on_exhaustion``:
    ``error`` (default) stops with an error when a stream runs out;
    ``cycle`` must be chosen explicitly to restart a stream's own seeds.
    ``start_after_warm_start``: for a continuation warm-started from a
    parent trained on the same collection, start at the first index after
    every position the parent consumed (read from the parent checkpoint's
    ``seed_collection_state``; requires ``warm_start.checkpoint`` and
    ``start_index: 0``), so both continuations of a replicate share one
    unused seed region and never replay the parent's episodes.
    Never a silent fallback to generated seeds."""

    path: str
    sha256: str | None = None
    split: Literal["train", "validation", "test"] = "train"
    streams: list[int] | None = None
    start_index: int = Field(default=0, ge=0)
    assignment: Literal["interleaved"] = "interleaved"
    on_exhaustion: Literal["error", "cycle"] = "error"
    start_after_warm_start: bool = False


class EnvironmentConfig(MarlaBaseModel):
    mode: Literal["simulation"] = "simulation"
    scenario: str
    max_episode_steps: int = Field(gt=0)
    # Explicit scenario seed collection for training episodes; None (the
    # default) keeps MARLA's sequential seeds and is omitted from config_hash.
    seed_collection: SeedCollectionConfig | None = None


# FINISH reward (see marla.environment.finish), with N sensitive targets in the
# scenario and M of them still lacking ROOT access when FINISH is selected:
#   successful FINISH (M == 0): DEFAULT_SUCCESSFUL_FINISH_REWARD                      (+5)
#   premature FINISH  (M > 0):  DEFAULT_PREMATURE_FINISH_BASE_REWARD
#                               + DEFAULT_PREMATURE_FINISH_MISSING_FRACTION_COEFFICIENT * M / N  (-2 - 3 M/N)
DEFAULT_SUCCESSFUL_FINISH_REWARD = 5.0
DEFAULT_PREMATURE_FINISH_BASE_REWARD = -2.0
DEFAULT_PREMATURE_FINISH_MISSING_FRACTION_COEFFICIENT = -3.0

# Version of the FINISH-reward *formula* recorded in checkpoints (see
# ObjectiveConfig.effective_finish_reward): 2 = per-target (+c*N / c*M),
# 3 = normalized target progress (constant success reward, penalty linear in M/N).
FINISH_REWARD_SEMANTICS_VERSION = 3

# Earlier FINISH-reward schemes' keys. extra="forbid" would reject them anyway;
# naming them gives a message that says what replaced them instead of a bare
# "extra inputs are not permitted".
_OBSOLETE_FINISH_REWARD_FIELDS = (
    "successful_finish_reward_per_target",
    "premature_finish_reward_per_remaining_target",
    "completion_reward",
    "completion_reward_per_target",
    "premature_finish_penalty",
    "premature_finish_penalty_per_remaining_target",
)


class ObjectiveConfig(MarlaBaseModel):
    type: Literal["capture_target"]
    description: str
    # The only three FINISH-reward parameters. "Missing" means a sensitive
    # target not yet at ROOT access (USER access does not count, see
    # NasimEmuAdapter.sensitive_target_status); non-sensitive hosts never
    # enter the calculation. The premature penalty depends on the missing
    # FRACTION M/N, never on M alone, so scenarios of every size share the
    # same reward range.
    successful_finish_reward: float = Field(default=DEFAULT_SUCCESSFUL_FINISH_REWARD, ge=0)
    premature_finish_base_reward: float = Field(default=DEFAULT_PREMATURE_FINISH_BASE_REWARD, le=0)
    premature_finish_missing_fraction_coefficient: float = Field(
        default=DEFAULT_PREMATURE_FINISH_MISSING_FRACTION_COEFFICIENT, le=0
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_obsolete_finish_reward_fields(cls, data):
        if isinstance(data, dict):
            obsolete = [key for key in _OBSOLETE_FINISH_REWARD_FIELDS if key in data]
            if obsolete:
                raise ValueError(
                    f"obsolete FINISH-reward parameter(s) {obsolete}: the per-target FINISH reward was replaced "
                    "by the normalized target-progress reward. Use successful_finish_reward, "
                    "premature_finish_base_reward and premature_finish_missing_fraction_coefficient "
                    "(see docs/configuration.rst, 'objective')."
                )
        return data

    def effective_finish_reward(self) -> dict:
        """Canonical FINISH-reward semantics, persisted in checkpoints and
        compared on resume (see ``marla.learning.checkpoint``)."""
        return {
            "version": FINISH_REWARD_SEMANTICS_VERSION,
            "successful_finish_reward": float(self.successful_finish_reward),
            "premature_finish_base_reward": float(self.premature_finish_base_reward),
            "premature_finish_missing_fraction_coefficient": float(
                self.premature_finish_missing_fraction_coefficient
            ),
        }


class GraphEncoderConfig(MarlaBaseModel):
    type: Literal["graphsage"] = "graphsage"
    hidden_size: int = Field(gt=0)
    layers: int = Field(gt=0)


class ActionEncoderConfig(MarlaBaseModel):
    hidden_size: int = Field(gt=0)
    action_type_embedding_size: int = Field(gt=0)


class RecurrentConfig(MarlaBaseModel):
    hidden_size: int = Field(gt=0)
    sequence_length: int = Field(gt=0)
    # Architecture ablation switches (spec: v2 / v3-target / v3-full), never
    # divergent codebases -- see marla.environment.visible_facts and
    # RecurrentPolicy's own docstring. Defaults preserve the FINISH-
    # diagnostics phase's existing v3-target behavior (target progress on,
    # exploration progress off) for every config that doesn't mention
    # these explicitly.
    visible_target_progress: bool = True
    visible_subnet_exploration: bool = False
    # Whether x_t includes the previous decision's query indicator q_{t-1}
    # (spec section 13). True (the default) is the historical input. False
    # keeps the GRU input width -- so weights stay compatible with every
    # checkpoint -- but feeds a constant 0 in that slot, at collection and in
    # PPO replay alike: a policy then cannot condition its recurrent state on
    # whether it consulted, and an independently trained policy evaluated
    # with consultation sees exactly the recurrent inputs it was trained on.
    # (The previous training reward still includes any consultation cost --
    # see docs/ijcai_protocol.rst.) Recorded in checkpoints and checked on
    # load and warm start. config_hash omits the default True.
    previous_query_input: bool = True
    # Which reward the GRU sees as r_{t-1} (the previous-reward observation):
    # "training" (the default, historical) = NASimEmu reward (FINISH reward
    # included) minus the consultation cost of that decision -- a policy can
    # then infer from r_{t-1} whether it consulted; "environment" = the
    # NASimEmu reward alone (FINISH reward included), identical for every
    # experimental condition given the same observations and actions. The
    # PPO objective always uses the training reward (cost subtracted); only
    # the recurrent observation changes. Applied at collection and in every
    # PPO replay, recorded in checkpoints and checked on load and warm start.
    # config_hash omits the default "training".
    previous_reward_input: Literal["training", "environment"] = "training"


class ConstantSchedulerConfig(MarlaBaseModel):
    """No learning-rate scheduler: the optimizer's ``learning_rate`` is used
    unchanged for the entire run. Implemented as a real (no-op)
    ``torch.optim.lr_scheduler.LambdaLR`` under the hood -- see
    ``learning/lr_scheduler.py`` -- so every run has a uniform
    schedule/checkpoint code path, "constant" is simply the schedule whose
    multiplier is always 1.0, not a special ``None`` case threaded through
    training and checkpointing.
    """

    type: Literal["constant"] = "constant"


class LinearSchedulerConfig(MarlaBaseModel):
    """Linear decay from the optimizer's ``learning_rate`` down to
    ``end_factor * learning_rate``, reaching exactly ``end_factor`` at the
    final PPO update of the run (``torch.optim.lr_scheduler.LinearLR``,
    ``start_factor=1.0``; horizon derived from the actual number of PPO
    updates the run will perform -- see ``learning/lr_scheduler.py``, spec
    section 8). No default: the old implicit "decays to exactly 0" behavior
    is no longer assumed -- every config using this schedule must say what
    fraction of the initial rate it decays to.
    """

    type: Literal["linear"] = "linear"
    end_factor: float = Field(ge=0, le=1)


class CosineSchedulerConfig(MarlaBaseModel):
    """Cosine annealing from the optimizer's ``learning_rate`` down to
    ``eta_min``, reaching ``eta_min`` exactly at the final PPO update
    (``torch.optim.lr_scheduler.CosineAnnealingLR``; horizon derived the
    same way as ``linear``, above).
    """

    type: Literal["cosine"] = "cosine"
    eta_min: float = Field(ge=0, default=0.0)


class StepSchedulerConfig(MarlaBaseModel):
    """Multiplicative decay by ``gamma`` every ``step_size`` PPO updates
    (``torch.optim.lr_scheduler.StepLR``). ``step_size`` is in PPO updates,
    not environment steps or optimizer minibatch steps -- see
    "Scheduler stepping semantics" in ``learning/lr_scheduler.py``.
    """

    type: Literal["step"] = "step"
    step_size: int = Field(gt=0)
    gamma: float = Field(gt=0, le=1)


class ExponentialSchedulerConfig(MarlaBaseModel):
    """Multiplicative decay by ``gamma`` every PPO update
    (``torch.optim.lr_scheduler.ExponentialLR``).
    """

    type: Literal["exponential"] = "exponential"
    gamma: float = Field(gt=0, le=1)


SchedulerConfig = Annotated[
    Union[
        ConstantSchedulerConfig,
        LinearSchedulerConfig,
        CosineSchedulerConfig,
        StepSchedulerConfig,
        ExponentialSchedulerConfig,
    ],
    Field(discriminator="type"),
]


class OptimizerConfig(MarlaBaseModel):
    """Only Adam is supported in this release -- an unrecognized ``type``
    is rejected outright (Pydantic's ``Literal`` does this for free) rather
    than silently falling back to some other optimizer.

    ``learning_rate`` and ``scheduler`` live here (not on ``PPOConfig``)
    because they are optimizer-level concerns, not PPO-algorithm concerns
    -- and because a scheduler wraps a specific optimizer instance, keeping
    them adjacent in both the YAML and this model avoids splitting one
    conceptual decision across two unrelated config sections. Both are
    REQUIRED, with no default for ``scheduler``: spec section 6 requires
    every experiment config to state its schedule explicitly rather than
    silently inheriting a hidden default (``marla init`` templates set an
    explicit value; there is no config-wide fallback).
    """

    type: Literal["adam"] = "adam"
    learning_rate: float = Field(gt=0)
    # Matches the Adam paper's numerical-stability term added inside the
    # denominator, not a learning-rate-like quantity -- torch's default
    # (1e-8) is tuned for supervised learning with typically well-scaled
    # gradients; PPO's advantage-scaled policy gradient is noisier, and a
    # slightly larger eps (1e-5, the same value used by OpenAI Baselines /
    # CleanRL's PPO implementations) improves numerical stability there.
    eps: float = Field(default=1.0e-5, gt=0)
    scheduler: SchedulerConfig


class PPOConfig(MarlaBaseModel):
    # Not shown in the spec's example YAML but required to know when a
    # training run should stop; kept explicit rather than defaulted since
    # it materially affects reproducibility/comparability between runs.
    total_environment_steps: int = Field(gt=0)
    # Environment transitions collected per PPO update, PER independent
    # environment stream (see `num_envs` below). For `num_envs=1`, "per
    # stream" and "total per update" are the same number -- the canonical
    # research baseline uses num_envs=4, so most current configs collect
    # `num_envs * steps_per_env` transitions per update; see
    # `effective_batch_size` below.
    steps_per_env: int = Field(gt=0)
    epochs: int = Field(gt=0)
    # Minibatch size in REAL transitions is minibatch_sequences *
    # policy.recurrent.sequence_length (v0.11.0; see
    # marla.learning.ppo.partition_minibatches) -- not a fixed chunk count.
    minibatch_sequences: int = Field(gt=0)
    gamma: float = Field(gt=0, le=1)
    gae_lambda: float = Field(ge=0, le=1)
    clip_epsilon: float = Field(gt=0)
    value_coefficient: float = Field(ge=0)
    # Entropy bonuses. action_entropy_coefficient weights the entropy of the
    # hierarchical stop/action decision, H(stop) + (1 - p_stop) * H(pi_action);
    # query_entropy_coefficient weights (1 - p_stop) * H(query) -- both
    # continuation-weighted, since the ordinary-action and query decisions
    # are only reached on CONTINUE (see marla.learning.decision).
    query_entropy_coefficient: float = Field(ge=0)
    action_entropy_coefficient: float = Field(ge=0)
    # Optional separate weight of the stop decision's entropy H(stop) (the
    # default None keeps action_entropy_coefficient for it, i.e. exactly the
    # objective above). Set, the bonus is
    #   stop_entropy_coefficient * H(stop) + action_entropy_coefficient * (1 - p_stop) * H(pi_action),
    # so the stop head's pull towards p_stop = 0.5 can be weakened (or
    # removed with 0) without changing the ordinary-action exploration bonus.
    stop_entropy_coefficient: float | None = Field(default=None, ge=0)
    max_grad_norm: float = Field(gt=0)
    optimizer: OptimizerConfig
    # Experimental (spec: the State-N critic-calibration collapse
    # investigation) -- number of EXTRA value-head-only optimizer passes
    # run immediately after the normal ``epochs``-pass actor+critic PPO
    # update completes, using the exact same rollout/GAE return targets
    # (never Monte Carlo/oracle data). Every non-critic parameter is
    # frozen during these passes (see learning.ppo.critic_refinement_update
    # for the exact isolation mechanism) -- the actor and shared backbone
    # never change during this phase. Default 0 is an exact behavioral
    # no-op: every existing config/checkpoint is unaffected. Never
    # overloads `epochs`, which remains the actor+critic joint-update
    # count unchanged.
    critic_refinement_epochs: int = Field(ge=0, default=0)
    # Number of INDEPENDENT environment streams collected, under the SAME
    # frozen policy parameters, before one PPO update runs. Effective
    # transitions per PPO update = `num_envs * steps_per_env` (see
    # `effective_batch_size` below). The provisional canonical research
    # baseline is num_envs=4 (see research/EXPERIMENT_PLAN.md); num_envs=1
    # collapses to a single-stream collector with no other behavioral
    # change. Each stream gets its own NasimEmuAdapter, its own
    # recurrent-hidden-state chain, and its own deterministically-derived
    # environment-reset seed range (see
    # `marla.learning.rollout.env_base_seed`) -- never a slice of one
    # continuous simulator trajectory. GAE is computed independently per
    # stream (never across a stream boundary) before the resulting
    # advantages/returns are combined for one shared PPO update -- see
    # `marla.learning.trainer.run_training_loop`'s multi-env branch.
    num_envs: int = Field(ge=1, default=1)


def effective_batch_size(ppo_config: "PPOConfig") -> int:
    """Total environment transitions collected (across every independent
    environment stream) before one PPO update runs -- ``num_envs *
    steps_per_env``. For ``num_envs=1`` this is exactly ``steps_per_env``.
    """
    return ppo_config.num_envs * ppo_config.steps_per_env


def compute_num_rollouts(ppo_config: "PPOConfig") -> int:
    """``ceil(total_environment_steps / effective_batch_size)`` -- the
    single source of truth for how many collect/PPO-update cycles a
    training run needs, used by ``cli.py``, ``learning/trainer.py``'s
    scheduler-horizon derivation, and every research driver script.
    ``total_environment_steps`` is a GLOBAL budget across every
    environment stream, never per-stream -- for ``num_envs=4`` this must
    NOT be computed as if only one stream's steps counted, which would
    silently run 4x the intended total.
    """
    import math

    return math.ceil(ppo_config.total_environment_steps / effective_batch_size(ppo_config))


class CompletionPredictorConfig(MarlaBaseModel):
    """Auxiliary mission-completion predictor (see
    ``marla.learning.recurrent_policy.RecurrentPolicy``): a head on the
    recurrent state ``z_t`` estimating P(every sensitive target has ROOT |
    history), supervised with the simulator's decision-time
    ``objective_satisfied()`` label during PPO updates only (never a policy
    input). Its probability is one of the stop head's two inputs.

    ``enabled=False`` keeps the stop head but feeds it a constant 0 instead of
    the predicted probability and adds no auxiliary loss (an ablation).
    """

    enabled: bool = True
    # lambda in L_total = L_PPO + lambda * L_completion.
    loss_coefficient: float = Field(default=0.1, ge=0)
    # BCE positive-class weight. "balanced" = n_negative / n_positive of the
    # current minibatch, clamped to [1, max_positive_class_weight] (1 when the
    # minibatch has no positive label); a number is used as a fixed weight.
    # The weighted loss is normalized by the total sample weight, so
    # reweighting changes the class balance, not the loss scale.
    positive_class_weight: float | Literal["balanced"] = "balanced"
    max_positive_class_weight: float = Field(default=10.0, ge=1)

    @model_validator(mode="after")
    def _check_fixed_weight(self) -> "CompletionPredictorConfig":
        if not isinstance(self.positive_class_weight, str) and self.positive_class_weight <= 0:
            raise ValueError("policy.completion_predictor.positive_class_weight must be > 0 or 'balanced'")
        return self


class StopSupervisionConfig(MarlaBaseModel):
    """Optional completion-aware stopping supervision: an auxiliary loss
    ``loss_coefficient * mean(-log sigma(s_t))`` over the decision states of
    a minibatch whose decision-time simulator label says the objective is
    complete (``objective_satisfied_before_action``) and where CONTINUE was
    possible. The label is a training target only, never a policy input;
    incomplete states get no "never FINISH" target, so PPO alone decides
    whether ending an incomplete mission can be worth it; FINISH is never
    forced."""

    enabled: bool = False
    loss_coefficient: float = Field(default=0.1, ge=0)
    # Supervise only completed states whose observation already rules out
    # remaining work: every visible host is compromised, so no host's
    # sensitivity or access is still unknown. Without it, a completed state
    # can look exactly like an incomplete one (e.g. one target rooted, the
    # other host's sensitivity not yet visible), and the label then pushes
    # p_stop towards P(complete | observation) there instead of the
    # value-optimal choice -- observed as premature FINISH in the
    # two-visible-hosts scenario (research/comparisons/marla_architecture_improvements).
    require_all_visible_hosts_compromised: bool = False


class StopExplorationFeaturesConfig(MarlaBaseModel):
    """Exploration-aware stop head: the stop head additionally receives
    ``[log1p(u_total), log1p(u_accessible)]`` -- known subnets never
    successfully scanned, and how many of them hold a visible host that can
    launch a subnet scan now (USER access suffices). Observable-only counts
    (marla.environment.visible_facts.subnet_exploration_counts) through a
    zero-initialized weight block, so an enabled policy starts with exactly
    the original stop probabilities; PPO alone decides how to use them. No
    rule, mask or extra loss is attached to them."""

    enabled: bool = False


class StopHeadConfig(MarlaBaseModel):
    """The PPO-trained FINISH/CONTINUE head. ``initial_stop_probability`` sets
    its output bias at initialization (logit of this value), so an untrained
    policy explores instead of stopping on half of its decisions."""

    initial_stop_probability: float = Field(default=0.05, gt=0, lt=1)
    supervision: StopSupervisionConfig = Field(default_factory=StopSupervisionConfig)
    exploration_features: StopExplorationFeaturesConfig = Field(default_factory=StopExplorationFeaturesConfig)


class ActionEvidenceConfig(MarlaBaseModel):
    """Evidence-aware ordinary-action scoring (see
    ``marla.environment.action_context``): per-action features relating a
    candidate's prerequisites to what has been observed about its target
    (information available, required fact not found by a completed scan,
    confirmed/unknown prerequisite fractions, scan information value), fed
    to the ordinary-action scorer only -- never to the GRU, critic,
    completion predictor or stop head."""

    enabled: bool = False


class ActionHistoryConfig(MarlaBaseModel):
    """Episode-local host-action outcome memory (see
    ``marla.environment.action_context``): per (host, action) attempt counts,
    observable outcome and failure category of the latest attempt, recency,
    and whether the target changed since. Fed to the ordinary-action scorer
    only; no mask, retry limit or penalty is applied."""

    enabled: bool = False


class QueryGateConfig(MarlaBaseModel):
    """The learned query gate (assisted variant). ``context_features`` adds
    an observable progress/uncertainty context of the agent's own recent
    trajectory to its inputs (see
    ``EpisodeActionMemory.query_context`` and :mod:`marla.learning.query_gate`):
    steps since visible progress, recent unproductive actions, consecutive
    failures, repeated attempts, unknown service information, recent
    rejected consultations, whether the last accepted advice led to progress,
    steps since the last consultation, whether the current subnet looks
    unproductive. It enters through a zero-initialized block, so the gate
    starts exactly as without it; PPO alone learns its use. Requires
    ``consultation.mode: learned``."""

    context_features: bool = False


class InformationGainConfig(MarlaBaseModel):
    """Reconnaissance support (see :mod:`marla.learning.information_gain`):
    information-gap features ``u_t(a)`` (host-level counts of still-unknown
    and untried exploit prerequisites) and an auxiliary per-action predictor
    of whether executing the action changes the visible observation,
    supervised on the executed action's observed outcome (BCE weighted by
    ``loss_coefficient``) and fed, detached, to the ordinary-action scorer.
    Requires ``action_evidence`` (the prerequisite states it builds on).
    Never forces, rewards or masks a scan; stop head, critic, completion
    predictor and reward are unchanged."""

    enabled: bool = False
    loss_coefficient: float = Field(default=0.1, ge=0)


LN2 = 0.6931471805599453  # softplus(0): the learned advice scale's initial value


class AdviceScaleConfig(MarlaBaseModel):
    """The global advice scale alpha in ``L' = L + beta * alpha * u``
    (:class:`marla.learning.advice.AdviceScale`; consultation policies only).

    ``learned`` (default, historical): ``alpha = softplus(alpha_bar)``,
    trained by PPO from alpha = ln 2. ``fixed``: alpha is the constant
    ``value`` (required, > 0) for the whole run and every evaluation -- a
    non-trainable buffer, excluded from optimization, independent of the
    initialization seed. A fixed scale removes the trust/scale
    non-identifiability (only beta * alpha enters the logits), so learned
    trust is interpretable relative to a known scale. config_hash omits the
    default learned block."""

    mode: Literal["learned", "fixed"] = "learned"
    value: float | None = None

    @model_validator(mode="after")
    def _check_value(self) -> "AdviceScaleConfig":
        if self.mode == "fixed" and (self.value is None or not self.value > 0):
            raise ValueError("policy.advice_scale.mode: fixed requires value > 0 (e.g. 0.6931471805599453 = ln 2)")
        if self.mode == "learned" and self.value is not None:
            raise ValueError("policy.advice_scale.value applies to mode: fixed only")
        return self

    def fixed_value(self) -> float | None:
        return float(self.value) if self.mode == "fixed" else None


class PolicyConfig(MarlaBaseModel):
    algorithm: Literal["recurrent_ppo"] = "recurrent_ppo"
    graph_encoder: GraphEncoderConfig
    action_encoder: ActionEncoderConfig
    recurrent: RecurrentConfig
    ppo: PPOConfig
    completion_predictor: CompletionPredictorConfig = Field(default_factory=CompletionPredictorConfig)
    stop_head: StopHeadConfig = Field(default_factory=StopHeadConfig)
    # Disabled (the default) leaves the policy exactly the pre-existing
    # hierarchical architecture; config_hash omits a disabled block.
    action_evidence: ActionEvidenceConfig = Field(default_factory=ActionEvidenceConfig)
    action_history: ActionHistoryConfig = Field(default_factory=ActionHistoryConfig)
    information_gain: InformationGainConfig = Field(default_factory=InformationGainConfig)
    query_gate: QueryGateConfig = Field(default_factory=QueryGateConfig)
    advice_scale: AdviceScaleConfig = Field(default_factory=AdviceScaleConfig)

    @model_validator(mode="after")
    def _information_gain_requires_evidence(self) -> "PolicyConfig":
        if self.information_gain.enabled and not self.action_evidence.enabled:
            raise ValueError("policy.information_gain.enabled requires policy.action_evidence.enabled")
        return self


class ConsultationActionHistoryConfig(MarlaBaseModel):
    """The Plan Maker's view of the agent's recent executed actions (see
    :meth:`marla.environment.action_context.EpisodeActionMemory.recent_actions`):
    the last ``max_actions`` executed actions of the episode, oldest first,
    with their observable outcomes -- never hidden simulator state. Scoped
    like the rest of the request: actions in the consulted subnet in full,
    others as a ``summary`` (action type, subnet, success, progress) or
    ``omit``-ted. Independent of ``policy.action_history`` (the policy's own
    history features), although both read the same observable record."""

    enabled: bool = False
    max_actions: int = Field(default=12, gt=0, le=64)
    other_subnets: Literal["summary", "omit"] = "summary"


class SubnetDiscouragementConfig(MarlaBaseModel):
    """Soft advisory discouragement of the consulted subnet: the Plan Maker
    also returns ``subnet_discouragement`` d in [0, 1] (a strength, not a
    calibrated probability), applied as
    ``L'_a = L_a + beta*alpha*u_a - 1[a in S] * beta * strength * d`` to the
    consulted subnet S's ordinary-action logits only (see
    ``RecurrentPolicy.apply_advice``). No mask, no change to FINISH, the
    stop head, the reward or the consultation cost."""

    enabled: bool = False
    strength: float = Field(default=2.0, ge=0)


class SubnetScanStatusConfig(MarlaBaseModel):
    """Explicit reconnaissance status of the consulted subnet in the Plan
    Maker's scoped observation: ``subnet_scan_completed`` is true when a
    subnet scan launched from that subnet has succeeded earlier in the
    episode (a successful scan that revealed nothing new counts; a failed
    scan does not). Read from the same per-episode tracker as the stop
    head's exploration features (``EnvironmentState.successfully_scanned_subnets``),
    observable facts only. Context for the Plan Maker, never a rule: no
    action is forced, masked or rewarded."""

    enabled: bool = False


class ConsultationConfig(MarlaBaseModel):
    mode: Literal["disabled", "learned"]
    cost: float = 0.0
    max_schema_revisions: int | None = None
    # Disabled (the default) sends requests exactly as before; config_hash
    # omits a disabled block.
    action_history: ConsultationActionHistoryConfig = Field(default_factory=ConsultationActionHistoryConfig)
    subnet_discouragement: SubnetDiscouragementConfig = Field(default_factory=SubnetDiscouragementConfig)
    subnet_scan_status: SubnetScanStatusConfig = Field(default_factory=SubnetScanStatusConfig)

    @model_validator(mode="after")
    def _history_requires_consultation(self) -> "ConsultationConfig":
        if self.mode == "disabled" and self.action_history.enabled:
            raise ValueError("consultation.action_history.enabled requires consultation.mode: learned")
        if self.mode == "disabled" and self.subnet_discouragement.enabled:
            raise ValueError("consultation.subnet_discouragement.enabled requires consultation.mode: learned")
        if self.mode == "disabled" and self.subnet_scan_status.enabled:
            raise ValueError("consultation.subnet_scan_status.enabled requires consultation.mode: learned")
        return self

    def effective_subnet_discouragement_strength(self) -> float:
        """lambda as the policy applies it: 0 when the feature is off."""
        return self.subnet_discouragement.strength if self.subnet_discouragement.enabled else 0.0

    @model_validator(mode="after")
    def _learned_requires_fields(self) -> "ConsultationConfig":
        if self.mode == "learned":
            if self.max_schema_revisions is None:
                raise ValueError(
                    "consultation.max_schema_revisions is required when "
                    "consultation.mode == 'learned'"
                )
            if self.max_schema_revisions < 0:
                raise ValueError("consultation.max_schema_revisions must be >= 0")
            if self.cost < 0:
                raise ValueError("consultation.cost must be >= 0")
        return self


# The Plan Maker model MARLA uses when ``agents[].model.name`` is omitted.
# Canonical identity: what configs, advisory responses, cache keys and run
# metadata record, even when the weights are loaded from elsewhere (see
# PlanMakerModelConfig.weights).
DEFAULT_PLAN_MAKER_MODEL = "Qwen/Qwen3.8-27B"


class PlanMakerGenerationConfig(MarlaBaseModel):
    """Decoding settings of the local backend. The default is greedy decoding
    (``do_sample: false``), which makes a response a deterministic function of
    its prompt -- the property PPO replay of stored advice and the advisory
    cache rely on. The sampling parameters are only valid with
    ``do_sample: true`` and are otherwise rejected rather than ignored."""

    do_sample: bool = False
    temperature: float | None = Field(default=None, gt=0)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _sampling_parameters_require_sampling(self) -> "PlanMakerGenerationConfig":
        if not self.do_sample:
            given = [n for n in ("temperature", "top_p", "top_k") if getattr(self, n) is not None]
            if given:
                raise ValueError(f"generation.{', '.join(given)} require(s) generation.do_sample: true")
        return self


class StaticKVCacheConfig(MarlaBaseModel):
    """Local backend only: decode with a pre-allocated (static) key/value cache of
    a FIXED length instead of transformers' default dynamic cache. With a static
    cache transformers compiles the per-token decoding step, which removes the
    per-token Python/kernel-launch overhead that otherwise dominates generation
    latency (measured 4x-12x faster decoding on an H100). The length is fixed so
    the step is compiled once -- at load, by a short warm-up generation -- rather
    than once per distinct request length. A request whose prompt plus generation
    budget exceeds ``max_cache_len`` is served with the dynamic cache instead
    (counted in the backend's ``static_cache_fallbacks``).

    Trade-off: compiled decoding is NOT bitwise repeatable. Greedy responses to
    the same prompt can differ slightly between calls (typically a few score
    values), whereas the default dynamic cache is repeatable. MARLA stays
    consistent either way -- PPO replays the stored advice verbatim and the
    advisory cache returns the first stored response -- but a re-run will not
    reproduce the exact same advice. Off by default."""

    enabled: bool = False
    # prompt tokens + max new tokens (+ thinking tokens) of the longest request served statically
    max_cache_len: int = Field(default=8192, gt=0)


class PlanMakerModelConfig(MarlaBaseModel):
    backend: Literal["local", "remote"]
    name: str = DEFAULT_PLAN_MAKER_MODEL
    # Where the local backend actually loads the weights from, when that is
    # not ``name`` itself: a local directory, or another registered model ID
    # of the SAME model (e.g. the provider's official quantized build, such
    # as Qwen/Qwen3.8-27B-FP8 for Qwen/Qwen3.8-27B). ``name`` stays the
    # canonical identity everywhere; ``weights`` is recorded alongside it in
    # run metadata and in the advisory-cache key. Never a fallback: when the
    # configured weights cannot be loaded the run fails.
    weights: str | None = None
    # Hub revision (branch, tag or commit) of ``weights`` (or ``name``); None = the default branch.
    revision: str | None = None
    # instruct: non-thinking structured-response generation (the default for
    # the advisory task). thinking: the model reasons before answering; its
    # reasoning is stripped before the response is parsed. Both are switched
    # through the model's own chat template (``enable_thinking``); a model
    # whose template has no such switch cannot run in thinking mode.
    mode: Literal["instruct", "thinking"] = "instruct"
    # Used in thinking mode only (never sent in instruct mode), and only for
    # a chat template that accepts it; null sends none.
    reasoning_effort: Literal["low", "medium", "xhigh"] | None = "medium"
    # Thinking mode only: extra generation tokens on top of the answer
    # budget below, for the reasoning that precedes the answer. A reply cut
    # off inside its reasoning has no answer and goes through the normal
    # correction/rejection path.
    thinking_max_new_tokens: int = Field(default=4096, gt=0)
    dtype: Literal["auto", "bfloat16", "float16", "float32"] = "auto"
    # device: load every weight directly onto MARLA's resolved device (the
    # top-level ``device`` setting). auto: let accelerate place the model
    # (several GPUs, CPU offload).
    device_map: Literal["device", "auto"] = "device"
    # none: load the checkpoint as published (an already-quantized build,
    # e.g. FP8, then runs with its own quantization config and kernels).
    # fp8_dequantize: load a pre-quantized FP8 checkpoint and dequantize it
    # to bf16 at load time -- no FP8 kernels needed, bf16 memory footprint.
    # bitsandbytes_8bit/4bit: on-the-fly quantization (bitsandbytes must be
    # installed).
    quantization: Literal["none", "fp8_dequantize", "bitsandbytes_8bit", "bitsandbytes_4bit"] = "none"
    generation: PlanMakerGenerationConfig = Field(default_factory=PlanMakerGenerationConfig)
    # Not in the spec's example configs; added because the local backend's
    # generation length is otherwise a fixed, uncontrollable 512 tokens per
    # call -- fine for a large production model, but a real cost driver for
    # a small model doing a compact JSON advisory response (up to 4x the
    # correction-loop retries on top). A *floor*, not a fixed value: the
    # local backend also estimates a per-request minimum from the actual
    # number and length of legal action IDs (a response is one JSON entry
    # per action, so a scenario with more actions -- or the same episode
    # later on, once more hosts are discovered -- needs more tokens than
    # this alone might provide) and uses whichever is larger. Default of
    # 512 preserves prior behavior for existing configs.
    max_new_tokens: int = 512
    static_kv_cache: StaticKVCacheConfig = Field(default_factory=StaticKVCacheConfig)

    def inference_identity(self) -> dict:
        """Everything about this model configuration that can change a
        response to a given prompt -- recorded in run metadata and part of
        the advisory-cache key, so responses of differently configured
        models are never shared."""
        identity = {
            "name": self.name,
            "weights": self.weights,
            "revision": self.revision,
            "backend": self.backend,
            "mode": self.mode,
            "reasoning_effort": self.reasoning_effort if self.mode == "thinking" else None,
            "dtype": self.dtype,
            "quantization": self.quantization,
            "generation": self.generation.model_dump(mode="json"),
            "max_new_tokens": self.max_new_tokens,
        }
        if self.mode == "thinking":
            identity["thinking_max_new_tokens"] = self.thinking_max_new_tokens
        if self.static_kv_cache.enabled:
            # Recorded (and part of the advisory-cache key) only when enabled, so the
            # identity of every existing configuration is unchanged. Compiled static-cache
            # decoding is a different (and not bitwise repeatable) numerical path, so its
            # responses are never shared with those of the default dynamic cache.
            identity["static_kv_cache"] = self.static_kv_cache.model_dump(mode="json")
        return identity


class PlanMakerKnowledgeConfig(MarlaBaseModel):
    path: str
    version: str


class PlanMakerAgentConfig(MarlaBaseModel):
    alias: str
    jid: str
    password_env: str | None = None
    role: Literal["plan_maker"]
    model: PlanMakerModelConfig
    prompt_version: str
    knowledge: PlanMakerKnowledgeConfig


class ResourceMonitoringConfig(MarlaBaseModel):
    """CPU/RAM/GPU telemetry (:mod:`marla.monitoring.resources`), sampled
    on a background thread throughout training/evaluation. Enabled by
    default -- the sampling overhead is small (measured; see
    ``research/RESEARCH_READINESS.md``) and computational cost is now a
    first-class research metric, not an opt-in extra.
    """

    enabled: bool = True
    sampling_interval_seconds: float = Field(default=1.0, gt=0)


class MetricsConfig(MarlaBaseModel):
    output_directory: str = "runs"
    record_decisions: bool = True
    resource_monitoring: ResourceMonitoringConfig = Field(default_factory=ResourceMonitoringConfig)
    # Periodic deterministic (greedy) evaluation episodes, run with the
    # current policy weights between rollouts (an EvalCallback-style pass,
    # not a genuine held-out generalization test -- MARLA's config has a
    # single environment.scenario, not a train/test scenario split; see
    # learning/rollout.py's run_evaluation_episodes). 0 disables it, which
    # is the default: this adds real wall-clock cost (extra episodes, and
    # in assisted mode extra Plan Maker consultations), so existing configs
    # opt in rather than getting it for free.
    eval_episodes: int = Field(default=0, ge=0)
    eval_every_rollouts: int = Field(default=1, gt=0)


class ReproducibilityConfig(MarlaBaseModel):
    deterministic_torch: bool = True


class WarmStartConfig(MarlaBaseModel):
    """Initialize a new training run from another run's trained policy
    (marla.learning.warm_start): every parameter shared with the source
    checkpoint is copied (shapes and architecture must match; nothing is
    silently skipped), consultation-specific parameters (Query Gate, trust
    head, advice scale) absent from the source keep their fresh
    initialization. Not a resume: optimizer, LR scheduler, RNG and
    step/update counters start fresh, and the run's step budget counts only
    its own steps. ``checkpoint``: path to the source ``checkpoint.pt``
    (relative paths resolve against the config file's directory); ``None``
    (the default) trains from random initialization."""

    checkpoint: str | None = None


class CarbonConfig(MarlaBaseModel):
    """Per-agent energy/CO2-equivalent emissions tracking
    (:mod:`marla.monitoring.carbon`, CodeCarbon-backed). ``enabled``
    defaults to ``False`` (unlike ``metrics.resource_monitoring``, which
    defaults on): CodeCarbon is an OPTIONAL dependency (the ``carbon``
    extra), not a hard one like ``psutil`` -- defaulting this on would
    make every existing config/test suddenly require it installed. The
    research HPO study configs (spec: Optuna PPO tuning) turn this on
    explicitly.
    """

    enabled: bool = False
    # "process" isolates CPU/RAM estimates to this process (matching "one
    # agent = one MARLA run"); GPU power is still measured at device
    # level regardless of tracking_mode (CodeCarbon/NVML limitation, not
    # a MARLA one) -- see monitoring/carbon.py's module docstring. This is
    # exactly why HPO agents must run strictly sequentially on one device,
    # never concurrently: see learning/optuna_study.py's n_jobs=1.
    tracking_mode: Literal["process", "machine"] = "process"
    measure_power_secs: float = Field(default=1.0, gt=0)
    # Explicit carbon-location overrides (spec section 8): when ANY of
    # these is set, an OfflineEmissionsTracker is built with them instead
    # of CodeCarbon's own online geo-IP-based auto-resolution. None of
    # these being set does NOT mean "no location" -- it means "let
    # CodeCarbon auto-resolve it", which is the default, normal path.
    country_iso_code: str | None = None
    region: str | None = None
    cloud_provider: str | None = None
    cloud_region: str | None = None


class Config(MarlaBaseModel):
    schema_version: str
    experiment: ExperimentConfig
    execution: ExecutionConfig
    device: Literal["cpu", "gpu", "auto"] = "auto"
    xmpp: XmppConfig
    environment: EnvironmentConfig
    objective: ObjectiveConfig
    policy: PolicyConfig
    consultation: ConsultationConfig
    rl_orchestrator: AgentIdentityConfig
    gatekeeper: AgentIdentityConfig | None = None
    agents: list[PlanMakerAgentConfig] = Field(default_factory=list)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    reproducibility: ReproducibilityConfig = Field(default_factory=ReproducibilityConfig)
    carbon: CarbonConfig = Field(default_factory=CarbonConfig)
    warm_start: WarmStartConfig = Field(default_factory=WarmStartConfig)

    @model_validator(mode="after")
    def _check_schema_version(self) -> "Config":
        if self.schema_version not in SUPPORTED_CONFIG_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported schema_version '{self.schema_version}'. "
                f"Supported: {SUPPORTED_CONFIG_SCHEMA_VERSIONS}"
            )
        return self

    @model_validator(mode="after")
    def _check_distributed_run_id(self) -> "Config":
        if self.execution.mode == "distributed" and not self.experiment.run_id:
            raise ValueError(
                "experiment.run_id is mandatory when execution.mode == 'distributed'"
            )
        return self

    @model_validator(mode="after")
    def _check_multi_env_requires_local_execution(self) -> "Config":
        # runtime/distributed.py's process-per-agent design constructs a
        # single NasimEmuAdapter and has no notion of multiple independent
        # environment streams (spec: the 2048-transition, 4-independent-
        # environment-stream ablation is a LOCAL-mode-only experiment).
        # Rejected explicitly here rather than silently under-collecting
        # (num_rollouts would already assume num_envs streams per update,
        # but only one adapter would ever be built) if this combination is
        # ever attempted.
        if self.policy.ppo.num_envs > 1 and self.execution.mode != "local":
            raise ValueError(
                f"policy.ppo.num_envs={self.policy.ppo.num_envs} > 1 requires execution.mode == 'local' -- "
                "the multi-environment collector is not implemented for distributed mode."
            )
        return self

    @model_validator(mode="after")
    def _check_external_xmpp_jid_domains(self) -> "Config":
        # SPADE connects every agent to its OWN JID's domain (port 5222);
        # xmpp.server is never used to route a connection. With an external
        # server in local mode, a JID domain that differs from xmpp.server
        # would therefore silently connect that agent somewhere other than
        # the server the config names -- rejected here instead. Only a
        # plain hostname/IPv4 xmpp.server is compared; any other form
        # (host:port, IPv6, ...) is left unvalidated rather than guessed at.
        if self.execution.mode != "local" or self.execution.embedded_xmpp_server:
            return self
        server = self.xmpp.server.strip().lower()
        if not _PLAIN_XMPP_DOMAIN.fullmatch(server):
            return self
        identities = [self.rl_orchestrator, *([self.gatekeeper] if self.gatekeeper else []), *self.agents]
        mismatched = [
            f"{identity.alias} ({identity.jid})"
            for identity in identities
            if _jid_domain(identity.jid) != server
        ]
        if mismatched:
            raise ValueError(
                f"execution.embedded_xmpp_server=false: every agent JID's domain must equal xmpp.server "
                f"({self.xmpp.server!r}) -- SPADE connects each agent to its own JID's domain, not to "
                f"xmpp.server. Mismatched: {', '.join(mismatched)}"
            )
        return self

    @model_validator(mode="after")
    def _check_query_gate_context_requires_consultation(self) -> "Config":
        if self.policy.query_gate.context_features and self.consultation.mode != "learned":
            raise ValueError("policy.query_gate.context_features requires consultation.mode: learned")
        return self

    @model_validator(mode="after")
    def _check_baseline_excludes_support_agents(self) -> "Config":
        if self.consultation.mode == "disabled":
            if self.gatekeeper is not None:
                raise ValueError(
                    "gatekeeper must not be configured when consultation.mode == "
                    "'disabled' (baseline must not start the Gatekeeper)"
                )
            if self.agents:
                raise ValueError(
                    "agents must not be configured when consultation.mode == "
                    "'disabled' (baseline must not start the Plan Maker)"
                )
        else:  # learned
            if self.gatekeeper is None:
                raise ValueError(
                    "gatekeeper is required when consultation.mode == 'learned'"
                )
            plan_makers = [a for a in self.agents if a.role == "plan_maker"]
            if not plan_makers:
                raise ValueError(
                    "at least one agents[] entry with role 'plan_maker' is "
                    "required when consultation.mode == 'learned'"
                )
        return self

    @model_validator(mode="after")
    def _check_unique_aliases_and_jids(self) -> "Config":
        aliases = [self.rl_orchestrator.alias]
        jids = [self.rl_orchestrator.jid]
        if self.gatekeeper is not None:
            aliases.append(self.gatekeeper.alias)
            jids.append(self.gatekeeper.jid)
        for agent in self.agents:
            aliases.append(agent.alias)
            jids.append(agent.jid)

        if len(aliases) != len(set(aliases)):
            raise ValueError(f"agent aliases must be unique, got: {aliases}")
        if len(jids) != len(set(jids)):
            raise ValueError(f"agent JIDs must be unique, got: {jids}")
        return self
