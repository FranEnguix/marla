"""Checkpoint save/load for the recurrent PPO policy + optimizer + LR
scheduler.

Also carries what's needed to genuinely *resume* training rather than
restart it (research/aamas2027's staged-training design): the next
episode seed a resumed ``RolloutCollector`` should continue from (instead
of repeating the same episode-seed sequence a fresh run would), torch's
global RNG state at save time (so resumed stochastic action/query sampling
continues the same stream rather than starting a new one from
process-launch entropy), and the LR scheduler's own ``state_dict()`` (so a
resumed run's learning-rate trajectory continues exactly, not from a fresh
schedule -- see ``learning/lr_scheduler.py``). All three are
optional/additive: a checkpoint saved without them (e.g. a
non-resumable/evaluation-only save) still loads, just without resume
support for the missing piece.

Research-alpha policy: this is NOT trying to stay compatible with
checkpoints saved by older MARLA alpha versions. A checkpoint missing a
field this module now expects for RESUME (e.g. no ``scheduler_state_dict``)
fails loudly and specifically when a resume is actually requested, rather
than silently guessing a schedule state -- see ``load_checkpoint``'s
``restore_rng_state`` branch. Plain (non-resuming) evaluation loads of an
older checkpoint still work: the policy weights themselves are the only
thing evaluation needs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from marla.environment.consultation_scope import CONSULTATION_SCOPE_VERSION
from marla.learning.action_encoder import POLICY_REPRESENTATION_VERSION
from marla.learning.ppo import TRAINING_SEMANTICS_VERSION
from marla.learning.recurrent_policy import RecurrentPolicy

logger = logging.getLogger(__name__)


class PolicyRepresentationMismatchError(Exception):
    """Raised when loading a checkpoint saved under a different
    ``policy_representation_version`` -- e.g. one saved before the
    action/target compatibility features
    (:mod:`marla.environment.action_compatibility`) existed. Deliberately
    raised *before* ``load_state_dict`` so the failure is a clear,
    MARLA-specific message naming both versions, not a bare PyTorch tensor
    shape-mismatch stack trace. Never silently partially loads.
    """


class ConsultationScopeMismatchError(Exception):
    """Raised when resuming/loading a MARLA_FULL (``consultation_enabled=True``)
    checkpoint saved under a different ``consultation_scope_version`` --
    e.g. one trained before subnet-scoped consultation existed. Unlike
    ``PolicyRepresentationMismatchError``, this is NOT a tensor-shape
    mismatch: TrustHead's weight shapes are identical before and after
    subnet-scoped consultation, so ``load_state_dict`` alone would succeed
    and produce a policy that silently resumes under incompatible decision
    semantics (a TrustHead trained on dense/global advice-summary
    statistics, now fed sparse/local ones instead). Checked only when the
    policy being loaded into has ``consultation_enabled=True`` -- PPO_ONLY
    checkpoints never build or use TrustHead/advice at all and are
    completely unaffected by this check (spec invariant 11/12).
    """


class AdviceScaleMismatchError(PolicyRepresentationMismatchError):
    """The checkpoint's advice scale (learned ``alpha_bar`` or fixed value) differs
    from the one the policy being loaded into is configured with."""


class RecurrentInputMismatchError(PolicyRepresentationMismatchError):
    """The checkpoint was trained with a different GRU input semantics
    (``policy.recurrent.previous_query_input`` or
    ``policy.recurrent.previous_reward_input``) than the policy being loaded into."""


# Version of the architecture-identity metadata recorded below (advice-scale
# and recurrent-input semantics). Checkpoints without it predate both fields.
ARCHITECTURE_METADATA_VERSION = 1

CONSULTATION_MODULE_PREFIXES = ("query_gate.", "trust_head.", "advice_scale.")


def checkpoint_has_consultation_parameters(state_dict: dict) -> bool:
    """True when the state dict holds Query Gate / trust head / advice-scale entries (an assisted policy)."""
    return any(name.startswith(CONSULTATION_MODULE_PREFIXES) for name in state_dict)


def saved_advice_scale_semantics(data: dict) -> dict | None:
    """The advice-scale semantics a checkpoint was saved with: the recorded
    value when present, otherwise inferred from the state dict -- a historical
    checkpoint holding ``advice_scale.alpha_bar`` used a LEARNED scale (and its
    learned value is reported). ``None`` for a checkpoint without consultation modules."""
    recorded = data.get("advice_scale_semantics")
    state = data["policy_state_dict"]
    if "advice_scale.alpha_bar" in state:
        inferred = {"mode": "learned",
                    "learned_value": float(torch.nn.functional.softplus(state["advice_scale.alpha_bar"].float()))}
    elif "advice_scale.fixed_alpha" in state:
        inferred = {"mode": "fixed", "value": float(state["advice_scale.fixed_alpha"])}
    else:
        inferred = None
    if recorded is not None and inferred is not None and recorded.get("mode") != inferred["mode"]:
        raise AdviceScaleMismatchError(f"checkpoint records advice scale {recorded!r} but holds {inferred!r}")
    return inferred


def saved_recurrent_input_semantics(data: dict) -> dict:
    """``{"previous_query_input": bool, "previous_reward_input": "training" | "environment"}``.

    Checkpoints saved before a field existed used its historical value
    (``previous_query_input: True``, ``previous_reward_input: "training"``);
    a missing field is filled in, never guessed otherwise."""
    saved = dict(data.get("recurrent_input_semantics") or {})
    saved.setdefault("previous_query_input", True)
    saved.setdefault("previous_reward_input", "training")
    return saved


def recurrent_reward_inputs_compatible(saved: dict, saved_has_consultation: bool, target_previous_reward_input: str) -> bool:
    """Whether a checkpoint's r_{t-1} semantics match a target policy's.

    Equal settings always match. A checkpoint WITHOUT consultation modules
    never paid a consultation cost, so its training reward equalled the
    environment reward at every step -- both settings produced identical
    GRU inputs and it matches either target."""
    if str(saved.get("previous_reward_input", "training")) == str(target_previous_reward_input):
        return True
    return not saved_has_consultation


def recurrent_inputs_compatible(saved: dict, saved_has_consultation: bool, target_previous_query_input: bool) -> bool:
    """Whether a checkpoint's GRU input semantics match a target policy's.

    Equal settings always match. A checkpoint WITHOUT consultation modules
    (an independently trained policy) never consulted, so its q_{t-1} slot
    was 0 at every training step whatever the setting -- it is equivalent to
    ``previous_query_input: false`` and matches either target setting."""
    if bool(saved.get("previous_query_input", True)) == bool(target_previous_query_input):
        return True
    return not saved_has_consultation


def check_architecture_semantics(data: dict, policy: RecurrentPolicy, path: str | Path) -> None:
    """Advice-scale and recurrent-input checks shared by load and warm start (raise on mismatch)."""
    state = data["policy_state_dict"]
    has_consultation = checkpoint_has_consultation_parameters(state)
    if not recurrent_inputs_compatible(saved_recurrent_input_semantics(data), has_consultation,
                                       policy.previous_query_input_enabled):
        raise RecurrentInputMismatchError(
            f"Checkpoint {path} was trained with previous_query_input="
            f"{saved_recurrent_input_semantics(data).get('previous_query_input')!r} and consulted the Plan Maker, "
            f"but the policy is configured with policy.recurrent.previous_query_input="
            f"{policy.previous_query_input_enabled!r}. The GRU would receive an input distribution it was not "
            "trained on; configure the policy with the checkpoint's setting."
        )
    if not recurrent_reward_inputs_compatible(saved_recurrent_input_semantics(data), has_consultation,
                                              policy.previous_reward_input):
        raise RecurrentInputMismatchError(
            f"Checkpoint {path} was trained with previous_reward_input="
            f"{saved_recurrent_input_semantics(data).get('previous_reward_input')!r} and consulted the Plan Maker, "
            f"but the policy is configured with policy.recurrent.previous_reward_input="
            f"{policy.previous_reward_input!r}. The GRU would receive an input distribution it was not "
            "trained on; configure the policy with the checkpoint's setting."
        )
    if policy.consultation_enabled and has_consultation:
        saved = saved_advice_scale_semantics(data)
        target = policy.advice_scale_semantics()
        assert saved is not None and target is not None
        same_mode = saved["mode"] == target["mode"]
        same_value = saved["mode"] != "fixed" or abs(saved["value"] - target["value"]) <= 1e-9
        if not (same_mode and same_value):
            raise AdviceScaleMismatchError(
                f"Checkpoint {path} has advice scale {saved!r}, the policy is configured with {target!r} "
                "(policy.advice_scale). A learned-scale checkpoint cannot be loaded as a fixed-scale one or "
                "vice versa; configure the policy with the checkpoint's advice scale."
            )


class CheckpointResumeError(Exception):
    """Raised when a caller asks to *resume* training
    (``restore_rng_state=True``) from a checkpoint that lacks a field the
    current alpha requires for an exact resume (e.g. no
    ``scheduler_state_dict``, because it predates the LR-scheduler
    framework). Historical-checkpoint compatibility is explicitly not a
    goal (research-alpha policy) -- such a checkpoint can still be loaded
    for plain evaluation (``restore_rng_state=False``), just not resumed.
    """


class TrainingSemanticsMismatchError(CheckpointResumeError):
    """Raised when RESUMING training (``restore_rng_state=True``) from a
    checkpoint saved under a different PPO ``training_semantics_version``
    (see :data:`marla.learning.ppo.TRAINING_SEMANTICS_VERSION`) -- e.g. a
    v0.10.x checkpoint (no recorded version: fixed-chunk-count minibatches)
    resumed under v0.11.0's real-transition minibatching. Weight shapes are
    identical, so ``load_state_dict`` alone would succeed and silently
    continue one run under two different optimization procedures. Never
    raised for a plain evaluation load: evaluation does not optimize, so the
    same checkpoint still evaluates normally.
    """


def check_training_semantics_resumable(saved_version: int | None, path: str | Path) -> None:
    """Raise :class:`TrainingSemanticsMismatchError` unless ``saved_version``
    (a checkpoint's recorded ``training_semantics_version``; ``None`` for a
    checkpoint saved before the field existed) equals this build's
    :data:`TRAINING_SEMANTICS_VERSION`. Shared by :func:`load_checkpoint`'s
    resume branch and ``marla run --resume``'s early pre-flight check.
    """
    if saved_version != TRAINING_SEMANTICS_VERSION:
        raise TrainingSemanticsMismatchError(
            f"Checkpoint {path} was saved under training_semantics_version={saved_version!r} "
            "(None means a checkpoint saved before this field existed, i.e. MARLA v0.10.x or "
            "earlier, whose PPO minibatches were a fixed number of sequence CHUNKS), but this "
            f"build of MARLA trains with training_semantics_version={TRAINING_SEMANTICS_VERSION} "
            "(minibatches of approximately minibatch_sequences * sequence_length REAL "
            "transitions, v0.11.0). Resuming would continue one run under two different PPO "
            "optimization procedures, so it is refused. The checkpoint can still be loaded for "
            "evaluation; to train under the current semantics, start a new run."
        )


class FinishRewardMismatchError(CheckpointResumeError):
    """Raised when RESUMING training from a checkpoint whose recorded FINISH-reward
    semantics (``ObjectiveConfig.effective_finish_reward()``) differ from the resuming config's:
    continuing would silently optimize a different reward objective. Never raised for evaluation.
    """


def check_finish_reward_resumable(saved: dict | None, expected: dict, path: str | Path) -> None:
    """Resume-time guard: ``saved`` is the checkpoint's recorded ``finish_reward_semantics``,
    ``expected`` the resuming config's ``objective.effective_finish_reward()``. Shared by
    :func:`load_checkpoint` and the CLI pre-flight. (A checkpoint without recorded semantics predates
    the current policy architecture and is already rejected by the representation-version check.)
    """
    if saved != expected:
        same_formula = isinstance(saved, dict) and saved.get("version") == expected.get("version")
        remedy = (
            "Set the objective's FINISH-reward fields to the checkpoint's values to resume, or start a new run."
            if same_formula
            else "The checkpoint uses an earlier FINISH-reward formula that this MARLA no longer implements; "
            "start a new run."
        )
        raise FinishRewardMismatchError(
            f"Checkpoint {path} was trained with FINISH-reward semantics {saved}, but the resuming config "
            f"specifies {expected}. Resuming would continue one run under a different reward objective, so it "
            f"is refused. {remedy} (Evaluation loads are unaffected.)"
        )


@dataclass(frozen=True)
class CheckpointMetadata:
    update_count: int
    environment_steps: int
    config_hash: str
    # None for a checkpoint saved before resume support existed, or for a
    # baseline/non-resumable save path that never set them.
    next_episode_seed: int | None = None
    rng_state_restored: bool = False
    # None for a checkpoint saved before this field existed (implicitly
    # version 1: parameter-presence-only action features, no target/action
    # compatibility layer) -- see POLICY_REPRESENTATION_VERSION.
    policy_representation_version: int | None = None
    # Decision-semantics version for MARLA_FULL consultation (subnet-scoped
    # routing/advice) -- see CONSULTATION_SCOPE_VERSION and
    # ConsultationScopeMismatchError above. None for a checkpoint saved
    # before subnet-scoped consultation existed, OR for any PPO_ONLY
    # checkpoint (consultation was never enabled, so this was never
    # meaningful to record). Only enforced on load when
    # consultation_enabled=True.
    consultation_scope_version: int | None = None
    # Architecture-ablation identity (v2/v3-target/v3-full) -- the version
    # integer alone is not enough once two policies can share a version but
    # differ in which optional visible-progress components are enabled
    # (different RecurrentCore input width). None for a checkpoint saved
    # before these flags existed.
    visible_target_progress_enabled: bool | None = None
    visible_subnet_exploration_enabled: bool | None = None
    # Training-run hyperparameters, not policy-architecture properties --
    # the saved policy's *shape* is identical regardless of these values,
    # so none of them feed into POLICY_REPRESENTATION_VERSION or the
    # ablation-flag mismatch check below (a checkpoint saved with one value
    # is weight-compatible with a policy/run using a different one).
    # Recorded purely so a checkpoint can be identified later without
    # separately tracking down its run's config.yaml. None for a
    # checkpoint saved before the corresponding feature existed.
    critic_refinement_epochs: int | None = None
    num_envs: int | None = None
    steps_per_env: int | None = None
    # LR scheduler resume state (research-readiness alpha: replaces the old
    # ad-hoc linear-only schedule -- see learning/lr_scheduler.py).
    # `scheduler_type` / `scheduler_config` are informational (what kind of
    # schedule this run used, and its exact parameters, e.g. for an audit
    # or for rebuilding a matching scheduler from a fresh config);
    # `scheduler_state_dict` is the actual PyTorch state needed to resume
    # its trajectory exactly (last_epoch, base_lrs, ...); `learning_rate`
    # is the optimizer's LR at save time, for quick inspection without
    # reconstructing a scheduler.
    scheduler_type: str | None = None
    scheduler_config: dict[str, Any] | None = None
    scheduler_state_dict: dict[str, Any] | None = None
    learning_rate: float | None = None
    # PPO optimization-semantics version (marla.learning.ppo
    # .TRAINING_SEMANTICS_VERSION); None for a checkpoint saved before the
    # field existed (v0.10.x and earlier). Enforced only on resume.
    training_semantics_version: int | None = None
    # Effective FINISH-reward semantics the run trained under
    # (ObjectiveConfig.effective_finish_reward()). Enforced only on resume
    # (check_finish_reward_resumable).
    finish_reward_semantics: dict[str, Any] | None = None
    # Architecture flag (policy.completion_predictor.enabled): whether the
    # completion head exists and feeds the stop head. Checked on every load.
    completion_predictor_enabled: bool | None = None
    # Architecture flags (policy.action_evidence/action_history.enabled):
    # whether the scorer has the evidence/history context input. Checked on
    # every load; a checkpoint saved before they existed has neither input
    # and is treated as both disabled.
    action_evidence_enabled: bool | None = None
    action_history_enabled: bool | None = None
    # Optional architecture components that change parameter shapes
    # (RecurrentPolicy.architecture_features(), e.g. information_gain);
    # checked on every load, a missing entry counts as disabled.
    architecture_features: dict | None = None
    # Advice-scale semantics ({"mode": "learned", "learned_value": ...} or
    # {"mode": "fixed", "value": ...}; inferred from the state dict for
    # historical checkpoints; None without consultation modules) and GRU
    # input semantics ({"previous_query_input": bool, "previous_reward_input": str}).
    advice_scale_semantics: dict | None = None
    recurrent_input_semantics: dict | None = None
    architecture_metadata_version: int | None = None
    seed_collection_state: dict[str, Any] | None = None


def save_checkpoint(
    path: str | Path,
    policy: RecurrentPolicy,
    optimizer: torch.optim.Optimizer,
    update_count: int,
    environment_steps: int,
    config_hash: str,
    next_episode_seed: int | None = None,
    rng_state: torch.Tensor | None = None,
    critic_refinement_epochs: int | None = None,
    num_envs: int | None = None,
    steps_per_env: int | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scheduler_config: dict[str, Any] | None = None,
    finish_reward_semantics: dict[str, Any] | None = None,
    seed_collection_state: dict[str, Any] | None = None,
) -> None:
    """``seed_collection_state``: the explicit seed collection's identity and
    each environment stream's position (see
    :mod:`marla.scenarios.seed_collection`), so a resumed run continues the
    same seed sequence; None for sequential-seed runs.

    ``scheduler``/``scheduler_config`` are optional only for callers
    that genuinely have no scheduler (rare -- direct unit tests of the
    checkpoint format itself). Every production call site
    (``learning/trainer.py``, ``metrics/writer.py``) always passes the
    run's real scheduler and its resolved config, so a checkpoint written
    by a normal training run always carries full scheduler-resume state.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "policy_state_dict": policy.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "update_count": update_count,
            "environment_steps": environment_steps,
            "config_hash": config_hash,
            "next_episode_seed": next_episode_seed,
            "rng_state": rng_state,
            "policy_representation_version": POLICY_REPRESENTATION_VERSION,
            # Only meaningful for MARLA_FULL -- recorded unconditionally
            # (even for PPO_ONLY, where it is simply never checked on load)
            # so a later `consultation.mode` change on the same config
            # still has an honest value to compare against rather than a
            # silently-missing field.
            "consultation_scope_version": CONSULTATION_SCOPE_VERSION,
            "visible_target_progress_enabled": policy.visible_target_progress_enabled,
            "visible_subnet_exploration_enabled": policy.visible_subnet_exploration_enabled,
            "critic_refinement_epochs": critic_refinement_epochs,
            "num_envs": num_envs,
            "steps_per_env": steps_per_env,
            "scheduler_type": scheduler_config.get("type") if scheduler_config else None,
            "scheduler_config": scheduler_config,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "training_semantics_version": TRAINING_SEMANTICS_VERSION,
            "finish_reward_semantics": finish_reward_semantics,
            "completion_predictor_enabled": policy.completion_predictor_enabled,
            "action_evidence_enabled": policy.action_evidence_enabled,
            "action_history_enabled": policy.action_history_enabled,
            "architecture_features": policy.architecture_features(),
            "architecture_metadata_version": ARCHITECTURE_METADATA_VERSION,
            "advice_scale_semantics": policy.advice_scale_semantics(),
            "recurrent_input_semantics": policy.recurrent_input_semantics(),
            "seed_collection_state": seed_collection_state,
        },
        path,
    )


def peek_checkpoint_metadata(path: str | Path) -> CheckpointMetadata:
    """Read a checkpoint's metadata without needing a policy to load into --
    used to compute how many rollouts remain to a resumed run's target
    step count, before the policy has been constructed yet."""
    data = torch.load(Path(path), map_location="cpu", weights_only=False)
    return CheckpointMetadata(
        update_count=data["update_count"],
        environment_steps=data["environment_steps"],
        config_hash=data["config_hash"],
        next_episode_seed=data.get("next_episode_seed"),
        policy_representation_version=data.get("policy_representation_version"),
        consultation_scope_version=data.get("consultation_scope_version"),
        visible_target_progress_enabled=data.get("visible_target_progress_enabled"),
        visible_subnet_exploration_enabled=data.get("visible_subnet_exploration_enabled"),
        critic_refinement_epochs=data.get("critic_refinement_epochs"),
        num_envs=data.get("num_envs"),
        steps_per_env=data.get("steps_per_env"),
        scheduler_type=data.get("scheduler_type"),
        scheduler_config=data.get("scheduler_config"),
        scheduler_state_dict=data.get("scheduler_state_dict"),
        learning_rate=data.get("learning_rate"),
        training_semantics_version=data.get("training_semantics_version"),
        finish_reward_semantics=data.get("finish_reward_semantics"),
        completion_predictor_enabled=data.get("completion_predictor_enabled"),
        action_evidence_enabled=data.get("action_evidence_enabled"),
        action_history_enabled=data.get("action_history_enabled"),
        architecture_features=data.get("architecture_features"),
        advice_scale_semantics=saved_advice_scale_semantics(data),
        recurrent_input_semantics=saved_recurrent_input_semantics(data),
        architecture_metadata_version=data.get("architecture_metadata_version"),
        seed_collection_state=data.get("seed_collection_state"),
    )


def load_checkpoint(
    path: str | Path,
    policy: RecurrentPolicy,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng_state: bool = False,
    expected_finish_reward: dict[str, Any] | None = None,
) -> CheckpointMetadata:
    """``restore_rng_state=True`` sets torch's *global* RNG stream to the
    saved state (``torch.set_rng_state``) -- only meaningful when actually
    resuming a training run; evaluation call sites must never pass this
    (deterministic eval doesn't sample at all, and mutating the global RNG
    as a side effect of "just loading a checkpoint" would be surprising).
    It is also the signal this function uses to decide whether scheduler
    resume state is REQUIRED: a resume without it raises
    :class:`CheckpointResumeError` rather than silently starting the LR
    schedule over (research-alpha policy: no old-checkpoint compatibility
    shims for resume; a plain, non-resuming evaluation load of the same
    checkpoint still works). A resume additionally requires the
    checkpoint's ``training_semantics_version`` to match this build's
    (:class:`TrainingSemanticsMismatchError` otherwise -- e.g. any v0.10.x
    checkpoint); evaluation loads never check it.
    """
    data = torch.load(Path(path), map_location=map_location, weights_only=False)

    saved_version = data.get("policy_representation_version")
    if saved_version != POLICY_REPRESENTATION_VERSION:
        raise PolicyRepresentationMismatchError(
            f"Checkpoint {path} was saved under policy_representation_version="
            f"{saved_version!r} (None means a pre-versioning checkpoint, saved before the "
            f"action/target compatibility features existed), but this build of MARLA uses "
            f"version {POLICY_REPRESENTATION_VERSION}. The two are not weight-compatible "
            "(ActionEncoder's input width differs) and must never be silently partially "
            "loaded. This checkpoint is historical/pilot-only for the current architecture; "
            "resume/evaluate it with a matching MARLA version instead."
        )

    # A version match alone is not sufficient once two policies can share a
    # version but differ in the v2/v3-target/v3-full ablation flags -- those
    # change RecurrentCore's/GraphEncoder's input width just as much as a
    # version bump would. Checked before any load_state_dict call, same as
    # the version check above.
    saved_target_progress = data.get("visible_target_progress_enabled")
    saved_subnet_exploration = data.get("visible_subnet_exploration_enabled")
    if (
        saved_target_progress != policy.visible_target_progress_enabled
        or saved_subnet_exploration != policy.visible_subnet_exploration_enabled
    ):
        raise PolicyRepresentationMismatchError(
            f"Checkpoint {path} was saved with visible_target_progress_enabled="
            f"{saved_target_progress!r}, visible_subnet_exploration_enabled="
            f"{saved_subnet_exploration!r} (None means a checkpoint saved before these flags "
            f"existed), but the policy being loaded into has visible_target_progress_enabled="
            f"{policy.visible_target_progress_enabled!r}, visible_subnet_exploration_enabled="
            f"{policy.visible_subnet_exploration_enabled!r}. These are architecture-ablation "
            "flags (v2/v3-target/v3-full) that change RecurrentCore's/GraphEncoder's "
            "input width -- the two are not weight-compatible and must never be silently "
            "partially loaded. Load with a policy configured for the same ablation instead."
        )

    saved_completion_predictor = data.get("completion_predictor_enabled")
    if saved_completion_predictor != policy.completion_predictor_enabled:
        raise PolicyRepresentationMismatchError(
            f"Checkpoint {path} was saved with completion_predictor_enabled={saved_completion_predictor!r}, but "
            f"the policy being loaded into has completion_predictor_enabled={policy.completion_predictor_enabled!r} "
            "(policy.completion_predictor.enabled). The completion head exists and feeds the stop head only when "
            "enabled, so the two are not interchangeable. Load with a matching policy configuration instead."
        )

    saved_evidence = bool(data.get("action_evidence_enabled", False))
    saved_history = bool(data.get("action_history_enabled", False))
    if saved_evidence != policy.action_evidence_enabled or saved_history != policy.action_history_enabled:
        raise PolicyRepresentationMismatchError(
            f"Checkpoint {path} was saved with action_evidence_enabled={saved_evidence!r}, "
            f"action_history_enabled={saved_history!r} (a checkpoint saved before these flags existed has "
            f"neither), but the policy being loaded into has action_evidence_enabled="
            f"{policy.action_evidence_enabled!r}, action_history_enabled={policy.action_history_enabled!r} "
            "(policy.action_evidence/action_history.enabled). They change the ordinary-action scorer's input "
            "width, so the two are not weight-compatible. Load with a matching policy configuration instead."
        )
    saved_features = data.get("architecture_features") or {}
    current_features = policy.architecture_features()
    mismatched = sorted(
        name for name in set(saved_features) | set(current_features)
        if bool(saved_features.get(name, False)) != bool(current_features.get(name, False))
    )
    if mismatched:
        raise PolicyRepresentationMismatchError(
            f"Checkpoint {path} and the policy being loaded into differ in optional architecture component(s) "
            + ", ".join(f"{name} (checkpoint {bool(saved_features.get(name, False))}, policy "
                        f"{bool(current_features.get(name, False))})" for name in mismatched)
            + ". They change parameter shapes, so the two are not weight-compatible; load with a matching "
            "policy configuration (a checkpoint saved before these components existed has none of them)."
        )

    # MARLA_FULL-only (spec invariant 11/12): a PPO_ONLY policy
    # (consultation_enabled=False) never builds or uses TrustHead/advice
    # at all, so a mismatched/missing consultation_scope_version is
    # meaningless for it and never checked -- this preserves PPO_ONLY
    # checkpoint loading byte-identical to before subnet-scoped
    # consultation existed.
    saved_consultation_scope_version = data.get("consultation_scope_version")
    if policy.consultation_enabled and saved_consultation_scope_version != CONSULTATION_SCOPE_VERSION:
        raise ConsultationScopeMismatchError(
            f"Checkpoint {path} was saved under consultation_scope_version="
            f"{saved_consultation_scope_version!r} (None means a pre-subnet-scoping MARLA_FULL "
            f"checkpoint, or one saved before this field existed), but this build of MARLA uses "
            f"consultation_scope_version={CONSULTATION_SCOPE_VERSION!r} (subnet-scoped "
            "consultation). TrustHead's weight SHAPES are identical either way, so this would "
            "otherwise load successfully and silently resume under different decision semantics "
            "(a TrustHead trained on dense/global advice statistics, now fed sparse/local ones). "
            "This checkpoint is from before subnet-scoped consultation and must not be resumed "
            "or evaluated as MARLA_FULL under the new architecture -- retrain from scratch."
        )

    # Resume-only: evaluation never optimizes, so an older checkpoint's
    # optimization semantics are irrelevant to it and it still loads.
    if restore_rng_state:
        check_training_semantics_resumable(data.get("training_semantics_version"), path)
        # FINISH-reward guard (resume only): callers that resume training pass the resuming
        # config's objective.effective_finish_reward(); evaluation loads never do.
        if expected_finish_reward is not None:
            check_finish_reward_resumable(data.get("finish_reward_semantics"), expected_finish_reward, path)

    scheduler_state_dict = data.get("scheduler_state_dict")
    if restore_rng_state and scheduler_state_dict is None:
        raise CheckpointResumeError(
            f"Checkpoint {path} has no scheduler_state_dict -- it predates the LR-scheduler "
            "framework (research-alpha policy: resuming from a pre-scheduler checkpoint is not "
            "supported, to avoid silently restarting the LR schedule's trajectory). Load it for "
            "plain evaluation instead (restore_rng_state=False), or resume from a checkpoint "
            "saved by the current MARLA version."
        )

    check_architecture_semantics(data, policy, path)

    policy.load_state_dict(data["policy_state_dict"])
    if optimizer is not None and data.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(data["optimizer_state_dict"])

    rng_state = data.get("rng_state")
    rng_state_restored = False
    if restore_rng_state and rng_state is not None:
        torch.set_rng_state(rng_state.cpu().to(torch.uint8))
        rng_state_restored = True

    return CheckpointMetadata(
        update_count=data["update_count"],
        environment_steps=data["environment_steps"],
        config_hash=data["config_hash"],
        next_episode_seed=data.get("next_episode_seed"),
        rng_state_restored=rng_state_restored,
        policy_representation_version=saved_version,
        visible_target_progress_enabled=saved_target_progress,
        visible_subnet_exploration_enabled=saved_subnet_exploration,
        critic_refinement_epochs=data.get("critic_refinement_epochs"),
        num_envs=data.get("num_envs"),
        steps_per_env=data.get("steps_per_env"),
        scheduler_type=data.get("scheduler_type"),
        scheduler_config=data.get("scheduler_config"),
        scheduler_state_dict=scheduler_state_dict,
        learning_rate=data.get("learning_rate"),
        training_semantics_version=data.get("training_semantics_version"),
        finish_reward_semantics=data.get("finish_reward_semantics"),
        completion_predictor_enabled=data.get("completion_predictor_enabled"),
        action_evidence_enabled=saved_evidence,
        action_history_enabled=saved_history,
        architecture_features=saved_features,
        advice_scale_semantics=saved_advice_scale_semantics(data),
        recurrent_input_semantics=saved_recurrent_input_semantics(data),
        architecture_metadata_version=data.get("architecture_metadata_version"),
        seed_collection_state=data.get("seed_collection_state"),
    )
