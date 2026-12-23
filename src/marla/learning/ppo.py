"""Recurrent PPO optimization (spec sections 16-17).

Sequences are chunked per-episode (never spanning an episode boundary) and
replayed by re-running :meth:`RecurrentPolicy.step` forward through the
chunk with gradients enabled, seeded by each chunk's *stored* initial hidden
state and previous-action embedding (a "stored state" truncated-BPTT
scheme: the chunk boundary is a fixed input, not backpropagated through).
Because ``NASimEmu`` observations are already fixed in the buffer, this
recomputes only the *encoding* of each transition under the current
parameters -- it never touches the environment or the Plan Maker again. For
the assisted variant, the exact stored Plan Maker confidence vector is
reused verbatim; the Plan Maker itself is never re-invoked during replay.

Sequences are batched and shuffled as whole units (never individual
transitions) into minibatches sized by REAL transition count
(:func:`partition_minibatches`, v0.11.0), and each chunk stays within one
episode by construction, so
there is no cross-episode hidden-state leakage to mask out. Because MARLA
does not vectorize environments, chunks are replayed one at a time rather
than as a single padded tensor -- correctness first, matching the project's
"NASimEmu simulation correctness is the priority" scoping for v0.1.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from marla.config.models import CompletionPredictorConfig, PPOConfig
from marla.environment.consultation_scope import compute_routing_margin, select_consulted_subnet
from marla.environment.graph import GraphObservation
from marla.learning.information_gain import information_gain_loss, information_gain_metrics
from marla.learning.decision import (
    compute_final_decision,
    compute_hierarchical_entropy,
    compute_joint_log_probability,
    compute_query_probability,
    hierarchical_action_probabilities,
)
from marla.learning.recurrent_policy import RecurrentPolicy, RecurrentState
from marla.learning.rollout import StepRecord


class TrainingDivergedError(Exception):
    """Raised when a critical training quantity (advantage/return/log-prob/
    ratio/loss/grad-norm/network parameter) becomes non-finite (NaN or Inf)
    during a PPO update -- fails loudly and immediately (research-readiness
    audit: a run should never silently produce further steps of corrupted
    data after diverging). Checked once per PPO minibatch update, over
    already-computed tensors (a cheap ``torch.isfinite(...).all()``, not a
    per-element or per-timestep scan), so this does not materially slow
    training.
    """


def _assert_finite(name: str, value: Tensor | float) -> None:
    tensor = value if isinstance(value, Tensor) else torch.tensor(float(value))
    if not torch.isfinite(tensor).all():
        raise TrainingDivergedError(
            f"Non-finite value(s) detected in {name!r} during a PPO update -- training has diverged."
        )


@dataclass
class SequenceChunk:
    records: list[StepRecord]
    advantages: list[float]
    returns: list[float]


def build_sequence_chunks(
    records: list[StepRecord],
    advantages: list[float],
    returns: list[float],
    sequence_length: int,
) -> list[SequenceChunk]:
    """Group consecutive same-episode records into chunks of at most ``sequence_length``.

    A chunk never spans two episodes: whenever ``episode_id`` changes, a new
    chunk starts, which is exactly what prevents hidden-state leakage across
    episode boundaries during replay.
    """
    if sequence_length < 1:
        raise ValueError("sequence_length must be >= 1")

    chunks: list[SequenceChunk] = []
    start = 0
    n = len(records)
    while start < n:
        episode_id = records[start].episode_id
        end = start + 1
        while end < n and records[end].episode_id == episode_id and (end - start) < sequence_length:
            end += 1
        chunks.append(
            SequenceChunk(
                records=records[start:end],
                advantages=advantages[start:end],
                returns=returns[start:end],
            )
        )
        start = end
    return chunks


# Version of PPO's OPTIMIZATION semantics (how a collected rollout is turned
# into optimizer steps), recorded in every checkpoint and required to match
# when training is RESUMED (marla.learning.checkpoint.load_checkpoint with
# restore_rng_state=True). It never affects weight shapes or evaluation:
#   1 -- implicit, never written (the checkpoint has no such field): v0.10.x
#        and earlier, a minibatch was a fixed `minibatch_sequences` CHUNKS.
#   2 -- v0.11.0: minibatches of ~minibatch_sequences * sequence_length REAL
#        transitions (partition_minibatches below).
TRAINING_SEMANTICS_VERSION = 2


def partition_minibatches(
    chunks: list[SequenceChunk], order: list[int], minibatch_sequences: int, sequence_length: int
) -> list[list[int]]:
    """Split the (already shuffled) chunk ``order`` into minibatches of
    approximately equal REAL-transition count (v0.11.0).

    The minibatch capacity is ``minibatch_sequences * sequence_length`` real
    transitions -- the most a v0.10.x minibatch of ``minibatch_sequences``
    full-length chunks could hold. The number of minibatches per epoch is
    ``ceil(total_real_transitions / capacity)``, which depends only on how
    many real transitions the rollout has, never on how fragmented its
    episodes are. v0.10.x instead took a fixed ``minibatch_sequences``
    CHUNKS per minibatch, so a rollout of 1-step episodes (one chunk per
    transition) ran up to ``sequence_length``x more optimizer steps than
    the same number of transitions in long episodes.

    ``order`` is cut into contiguous, non-empty groups: each chunk goes, whole,
    to the group whose real-transition interval contains the chunk's
    midpoint. Chunks are never split, merged or reordered, so episode
    boundaries, stored initial hidden states, per-chunk replay order, old
    log-probabilities and GAE targets are all exactly as before; every chunk
    (hence every real transition) appears in exactly one group. When all
    chunks are full-length and their count is a multiple of
    ``minibatch_sequences``, the groups coincide exactly with v0.10.x's
    fixed-count slices.
    """
    if minibatch_sequences < 1 or sequence_length < 1:
        raise ValueError("minibatch_sequences and sequence_length must be >= 1")
    total = sum(len(chunks[i].records) for i in order)
    if total == 0:
        return []
    num_minibatches = -(-total // (minibatch_sequences * sequence_length))
    groups: list[list[int]] = [[] for _ in range(num_minibatches)]
    cumulative = 0
    for i in order:
        n = len(chunks[i].records)
        # floor(midpoint * K / total), in exact integer arithmetic.
        group = min(num_minibatches - 1, ((2 * cumulative + n) * num_minibatches) // (2 * total))
        groups[group].append(i)
        cumulative += n
    return [g for g in groups if g]


@dataclass
class ReplayOutputs:
    new_joint_log_probs: Tensor
    new_values: Tensor
    # Hierarchical entropy terms (decision.compute_hierarchical_entropy), one
    # per record: action_entropies = H_stop + (1 - p_stop) * H(pi_action).
    action_entropies: Tensor
    stop_entropies: Tensor
    conditional_action_entropies: Tensor
    query_entropies: Tensor | None  # (1 - p_stop) * H(q); None for consultation_enabled=False
    stop_probabilities: Tensor  # detached, current parameters
    # Stop logits WITH gradient (completion-aware stopping supervision) and
    # whether FINISH was forced (no ordinary action: no stop decision).
    stop_logits: Tensor
    stop_forced: Tensor
    # Raw completion logits WITH gradient (for the auxiliary loss); None when
    # the completion predictor is disabled. Labels are the records' stored
    # objective_satisfied_before_action.
    completion_logits: Tensor | None
    # Route-switch diagnostics (subnet-scoped consultation, spec sections
    # 4-5 of the routing-semantics audit) -- DIAGNOSTIC ONLY, never used to
    # alter training. One entry per QUERIED record in this chunk (accepted
    # or rejected -- routing happens before that determination), in
    # replay order. route_switches[i] is True when the CURRENT (this
    # replay's, under whatever parameters are live right now)
    # counterfactual route disagrees with the route actually experienced
    # at collection time. routing_margins holds only the DEFINED margins
    # (see compute_routing_margin) -- shorter than route_switches whenever
    # a record's margin was None (single visible subnet or no non-FINISH
    # candidate). Empty for a policy built with consultation_enabled=False.
    route_switches: list[bool]
    routing_margins: list[float]
    # policy.information_gain: the predictor's logit (with gradient) for the
    # action executed at every non-FINISH record, and its observed label
    # (the action changed the visible observation); None when disabled.
    information_gain_logits: Tensor | None = None
    information_gain_labels: Tensor | None = None


def stored_action_context(policy: RecurrentPolicy, record: StepRecord, device: torch.device) -> Tensor | None:
    """The scorer's evidence/history context for a stored transition: the
    record's collection-time matrices, never recomputed (the episode memory
    and simulator state they came from are gone by replay time)."""
    context = policy.select_action_context(
        record.evidence_features, record.history_features, record.information_gap_features
    )
    return context.to(device) if context is not None else None


def _replay_chunk(
    policy: RecurrentPolicy, chunk: SequenceChunk, device: torch.device, consultation_cost: float
) -> ReplayOutputs:
    """Re-encodes a chunk under current parameters; gradients flow through it.

    Each record's complete hierarchical decision is re-scored exactly as at
    collection (``decision.compute_joint_log_probability``): the stored stop
    decision, then -- for CONTINUE only -- the stored query decision, the
    stored consultation context, and the stored ordinary action. A FINISH
    record involves no query gate or advice term in its log-probability.
    """
    first = chunk.records[0]
    z = first.initial_gru_hidden_state.to(device)
    previous_action_embedding = first.previous_action_embedding.to(device)
    previous_reward = first.previous_training_reward
    previous_query = float(first.previous_query)

    new_joint_log_probs: list[Tensor] = []
    new_values: list[Tensor] = []
    action_entropies: list[Tensor] = []
    stop_entropies: list[Tensor] = []
    conditional_entropies: list[Tensor] = []
    query_entropies: list[Tensor] | None = [] if policy.consultation_enabled else None
    stop_probabilities: list[Tensor] = []
    stop_logits: list[Tensor] = []
    stop_forced: list[bool] = []
    completion_logits: list[Tensor] | None = [] if policy.completion_predictor_enabled else None
    route_switches: list[bool] = []
    routing_margins: list[float] = []
    information_gain_logits: list[Tensor] | None = [] if policy.information_gain_enabled else None
    information_gain_labels: list[float] = []

    for record in chunk.records:
        graph_obs = GraphObservation(data=record.graph_data.to(device), node_key_to_index=record.node_key_to_index)
        rstate = RecurrentState(
            z=z,
            previous_action_embedding=previous_action_embedding,
            previous_reward=previous_reward,
            previous_query=previous_query,
        )
        # Exactly the tensor stored at collection time (spec section 11) --
        # never recomputed from current simulator state, which by replay
        # time is both stale and inaccessible without calling the
        # environment again (forbidden during PPO epochs).
        out = policy.step(
            graph_obs, record.legal_action_descriptors, rstate, record.compatibility_features.to(device),
            record.visible_progress.to(device), action_context=stored_action_context(policy, record, device),
            stop_features=record.stop_exploration_features,
        )
        num_ordinary = out.num_ordinary_actions
        new_values.append(out.value)
        if information_gain_logits is not None and not record.stop_selected:
            # Pre-action inputs, post-action label: the executed action's
            # observed outcome (never hidden state).
            assert record.observed_outcome is not None
            information_gain_logits.append(out.information_gain_logits[record.selected_action_index])
            information_gain_labels.append(float(record.observed_outcome.productive))
        if completion_logits is not None:
            completion_logits.append(out.completion_logit)
        stop_probabilities.append(
            torch.sigmoid(out.stop_logit.detach()) if num_ordinary > 0 else out.stop_logit.new_ones(())
        )
        stop_logits.append(out.stop_logit)
        stop_forced.append(num_ordinary == 0)

        query_probability = None
        final_logits = out.base_logits
        if policy.consultation_enabled and num_ordinary > 0:
            query_probability = compute_query_probability(
                policy, out, consultation_cost,
                record.query_context.to(device) if record.query_context is not None else None,
            )

        if policy.consultation_enabled and not record.stop_selected:
            # Subnet-scoped consultation replay (spec section 13/14): the
            # consultation ACTUALLY EXPERIENCED at collection time --
            # consulted_subnet, consulted_action_indices, and the Plan
            # Maker scores obtained for exactly those indices -- is a
            # frozen, stored routing context, reused verbatim here. The
            # Plan Maker is NEVER called again, no new request is ever
            # built, and the route is NEVER recomputed from this replay's
            # (possibly different) new base logits. This is a PIECEWISE
            # semi-gradient design, not an unconditionally exact PPO ratio
            # -- see decision.py's module docstring for the full routing-
            # semantics audit (why "deterministic" does not by itself mean
            # "equivalent to exogenous context" the way legal_action_descriptors
            # is, and what happens when the current parameters' own routing
            # would now disagree with the stored route). The route-switch
            # diagnostic just below measures exactly that disagreement,
            # read-only, never altering what gets trained on.
            if record.sampled_query:
                current_route = select_consulted_subnet(record.legal_action_descriptors, out.base_logits.detach())
                route_switches.append(current_route != record.consulted_subnet)
                margin = compute_routing_margin(record.legal_action_descriptors, out.base_logits.detach())
                if margin is not None:
                    routing_margins.append(margin)

            plan_maker_confidence = None
            consulted_indices_tensor = None
            discouragement = None
            if record.sampled_query and record.plan_maker_validation_status == "accepted":
                assert record.plan_maker_scores_in_action_order is not None
                assert record.consulted_action_indices is not None
                assert len(record.consulted_action_indices) == len(record.plan_maker_scores_in_action_order), (
                    "stored consulted_action_indices and plan_maker_scores_in_action_order must be the same length"
                )
                assert all(
                    0 <= i < num_ordinary for i in record.consulted_action_indices
                ), "every consulted index must be a valid ordinary action of the replayed candidate set"
                plan_maker_confidence = torch.tensor(
                    record.plan_maker_scores_in_action_order, dtype=torch.float32, device=device
                )
                consulted_indices_tensor = torch.tensor(
                    record.consulted_action_indices, dtype=torch.long, device=device
                )
                # The stored subnet discouragement of that response (external
                # advisory context, exactly like the scores); lambda comes
                # from the policy itself, so it cannot differ from collection.
                if record.plan_maker_subnet_discouragement is not None:
                    discouragement = torch.tensor(
                        record.plan_maker_subnet_discouragement, dtype=torch.float32, device=device
                    )

            final_logits = compute_final_decision(
                policy, out, record.sampled_query, plan_maker_confidence, consulted_indices_tensor,
                subnet_discouragement=discouragement,
            ).final_logits

        if record.stop_selected:
            joint = compute_joint_log_probability(out.stop_logit, num_ordinary, stop_selected=True)
        else:
            joint = compute_joint_log_probability(
                out.stop_logit, num_ordinary, stop_selected=False, final_logits=final_logits,
                selected_action_index=record.selected_action_index,
                query_probability=query_probability, sampled_query=record.sampled_query,
            )
        new_joint_log_probs.append(joint.joint_log_prob)

        entropy = compute_hierarchical_entropy(out.stop_logit, final_logits, query_probability)
        action_entropies.append(entropy.action_entropy)
        stop_entropies.append(entropy.stop_entropy)
        conditional_entropies.append(entropy.conditional_action_entropy)
        if query_entropies is not None:
            query_entropies.append(
                entropy.query_entropy if entropy.query_entropy is not None else out.stop_logit.new_zeros(())
            )

        z = out.z
        previous_action_embedding = out.action_embeddings[record.selected_action_index]
        previous_reward = policy.recurrent_reward_input(record.nasimemu_reward, record.training_reward)
        previous_query = float(record.sampled_query)

    return ReplayOutputs(
        new_joint_log_probs=torch.stack(new_joint_log_probs),
        new_values=torch.stack(new_values),
        action_entropies=torch.stack(action_entropies),
        stop_entropies=torch.stack(stop_entropies),
        conditional_action_entropies=torch.stack(conditional_entropies),
        query_entropies=torch.stack(query_entropies) if query_entropies else None,
        stop_probabilities=torch.stack(stop_probabilities),
        stop_logits=torch.stack(stop_logits),
        stop_forced=torch.tensor(stop_forced, dtype=torch.bool, device=device),
        completion_logits=torch.stack(completion_logits) if completion_logits else None,
        route_switches=route_switches,
        routing_margins=routing_margins,
        information_gain_logits=(
            (torch.stack(information_gain_logits) if information_gain_logits else torch.zeros(0, device=device))
            if information_gain_logits is not None else None
        ),
        information_gain_labels=(
            torch.tensor(information_gain_labels, dtype=torch.float32, device=device)
            if information_gain_logits is not None else None
        ),
    )


def stop_supervision_loss(
    stop_logits: Tensor, completed: Tensor, forced: Tensor, eligible: Tensor | None = None
) -> tuple[Tensor, int]:
    """``(mean(-log sigma(s)) over completed, non-forced decision states, count)``.

    Only states whose decision-time label says the objective is complete
    contribute (target FINISH); incomplete states contribute nothing -- no
    "never FINISH" target -- and a forced FINISH (no ordinary action) has no
    stop decision to supervise. 0 (with count 0) for a minibatch without such
    a state. ``eligible`` (optional) further restricts the supervised states
    (``require_all_visible_hosts_compromised``)."""
    mask = completed.bool() & ~forced.bool()
    if eligible is not None:
        mask = mask & eligible.bool()
    count = int(mask.sum())
    if count == 0:
        return stop_logits.new_zeros(()), 0
    return -F.logsigmoid(stop_logits[mask]).mean(), count


def completion_positive_class_weight(labels: Tensor, mask: Tensor, config: CompletionPredictorConfig) -> float:
    """The BCE positive-class weight for one minibatch (see
    ``CompletionPredictorConfig.positive_class_weight``)."""
    if not isinstance(config.positive_class_weight, str):
        return float(config.positive_class_weight)
    valid = mask.bool()
    positives = float(labels[valid].sum())
    negatives = float(valid.sum()) - positives
    if positives == 0:
        return 1.0
    return min(max(negatives / positives, 1.0), config.max_positive_class_weight)


def completion_prediction_loss(logits: Tensor, labels: Tensor, mask: Tensor, positive_class_weight: float) -> Tensor:
    """Weighted-mean BCE-with-logits over VALID decision states only.

    ``mask`` (``True`` = real decision, ``False`` = padding) zeroes padded
    entries' weight entirely. Normalizing by the total sample weight (not the
    sample count) keeps the loss on the scale of an ordinary mean BCE however
    strongly positives are up-weighted, so class reweighting shifts the
    balance between classes without inflating the auxiliary term against PPO.
    """
    labels = labels.to(logits.dtype)
    weights = mask.to(logits.dtype) * torch.where(labels > 0.5, positive_class_weight, 1.0)
    per_sample = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return (weights * per_sample).sum() / weights.sum().clamp_min(1e-8)


def completion_prediction_metrics(probabilities: Tensor, labels: Tensor) -> dict[str, float | int | None]:
    """Classification (threshold 0.5) and calibration (Brier) diagnostics of
    completion predictions against decision-time labels. Precision/recall are
    for the completed class; None when undefined (no predicted / no actual
    positives)."""
    if probabilities.numel() == 0:
        return {
            "completion_prediction_accuracy": None, "completion_prediction_precision": None,
            "completion_prediction_recall": None, "completion_prediction_brier": None,
            "completion_probability": None,
        }
    predicted = probabilities >= 0.5
    actual = labels > 0.5
    true_positives = int((predicted & actual).sum())
    predicted_positives = int(predicted.sum())
    actual_positives = int(actual.sum())
    return {
        "completion_prediction_accuracy": float((predicted == actual).float().mean()),
        "completion_prediction_precision": true_positives / predicted_positives if predicted_positives else None,
        "completion_prediction_recall": true_positives / actual_positives if actual_positives else None,
        "completion_prediction_brier": float((probabilities - actual.float()).pow(2).mean()),
        "completion_probability": float(probabilities.mean()),
    }


def stop_probability_metrics(stop_probabilities: Tensor, labels: Tensor) -> dict[str, float | None]:
    """Mean stop probability overall and split by the decision-time completion label."""
    actual = labels > 0.5

    def _masked_mean(mask: Tensor) -> float | None:
        return float(stop_probabilities[mask].mean()) if bool(mask.any()) else None

    return {
        "stop_probability": float(stop_probabilities.mean()) if stop_probabilities.numel() else None,
        "stop_probability_when_complete": _masked_mean(actual),
        "stop_probability_when_incomplete": _masked_mean(~actual),
    }


def _replay_chunk_z_only(policy: RecurrentPolicy, chunk: SequenceChunk, device: torch.device) -> Tensor:
    """Recomputes just the recurrent hidden state ``z`` for every record in
    a chunk, under the CURRENT shared backbone (``graph_encoder``/
    ``action_encoder``/``recurrent_core``) -- critic-only refinement's
    only need. Never calls ``base_scorer`` (the actor head) at all, since
    its output isn't needed here -- a deliberate, cheap side benefit of
    isolating the critic-only path, not merely an optimization.

    Callers MUST wrap this in ``torch.no_grad()`` (see
    :func:`critic_refinement_update`) -- that, combined with freezing
    every non-critic parameter's ``requires_grad``, is what guarantees
    the shared backbone never receives a gradient during refinement
    (spec sections 5-6): the returned ``z`` then has no ``grad_fn`` at
    all, so even a caller that forgot to freeze parameters could not
    accidentally backpropagate into this function's own computation.
    """
    first = chunk.records[0]
    z = first.initial_gru_hidden_state.to(device)
    previous_action_embedding = first.previous_action_embedding.to(device)
    previous_reward = first.previous_training_reward
    previous_query = float(first.previous_query)

    zs: list[Tensor] = []
    for record in chunk.records:
        data = record.graph_data.to(device)
        node_embeddings, graph_embedding = policy.graph_encoder(data)
        action_embeddings = policy.action_encoder.encode_descriptors(
            record.legal_action_descriptors, node_embeddings, record.node_key_to_index, device,
            record.compatibility_features.to(device),
        )
        previous_reward_t = torch.tensor([[previous_reward]], dtype=torch.float32, device=device)
        previous_query_t = torch.tensor(
            [[policy.recurrent_query_input(previous_query)]], dtype=torch.float32, device=device
        )
        z = policy.recurrent_core(
            graph_embedding, record.visible_progress.unsqueeze(0).to(device),
            previous_action_embedding.unsqueeze(0).to(device), previous_reward_t, previous_query_t,
            z.unsqueeze(0).to(device),
        ).squeeze(0)
        zs.append(z)

        previous_action_embedding = action_embeddings[record.selected_action_index]
        previous_reward = policy.recurrent_reward_input(record.nasimemu_reward, record.training_reward)
        previous_query = float(record.sampled_query)

    return torch.stack(zs)


def critic_refinement_update(
    policy: RecurrentPolicy, optimizer: torch.optim.Optimizer, chunks: list[SequenceChunk],
    max_grad_norm: float, device: torch.device,
) -> dict[str, float]:
    """One value-only gradient step over one minibatch of chunks (spec:
    critic-only refinement -- "does better fitting of the value head
    alone prevent the miscalibration?"). Freezes every parameter except
    ``policy.critic``'s own two tensors (``value_head.weight``/``bias``),
    recomputes ``z`` via a no-grad forward pass through the frozen shared
    backbone (:func:`_replay_chunk_z_only`), then takes a gradient step
    on the critic head alone using the SAME GAE return targets the
    normal actor+critic PPO update already computed for this rollout
    (never Monte Carlo/oracle/future data -- this function is never
    passed anything but ``chunk.returns``, sourced from the same
    ``compute_gae`` call ``optimize()`` uses; spec sections 9/40).

    Uses the RAW (unweighted) value loss: ``value_coefficient`` exists
    only to balance the joint actor+critic PPO objective and has no
    defined meaning for a critic-only update (spec section 10) -- using
    it here would just rescale the effective learning rate for no
    principled reason. This is also deliberately simpler than the joint
    PPO update's own value loss (see ``optimize()``'s ``value_loss_clipped``/
    ``value_pred_clipped``): PPO's value-clipping term exists to keep the
    critic from moving too far in a single joint update relative to the
    *actor's* trust region, a concept with no defined analogue for a
    critic-only pass with no actor update alongside it -- so refinement
    uses the plain ``0.5 * (new_values - returns).pow(2).mean()`` MSE
    loss, never the clipped-max variant.

    Isolation is enforced twice, independently (spec section 5's "strict/
    numerically justified tolerances"): (1) every non-critic parameter's
    ``requires_grad`` is set ``False`` for the duration of this call
    (restored in a ``finally`` block, even on an exception), and (2) the
    backbone forward pass itself runs under ``torch.no_grad()``, so its
    output tensor carries no ``grad_fn`` regardless of (1). Either
    mechanism alone would already prevent the shared backbone from
    changing; both together make it structurally, not just practically,
    impossible for this function to update anything but the critic head.
    """
    critic_params = list(policy.critic.parameters())
    non_critic_params = [p for name, p in policy.named_parameters() if not name.startswith("critic.")]
    original_requires_grad = [p.requires_grad for p in non_critic_params]
    for p in non_critic_params:
        p.requires_grad_(False)

    try:
        with torch.no_grad():
            z_parts = [_replay_chunk_z_only(policy, chunk, device) for chunk in chunks]
        returns_parts = [torch.tensor(chunk.returns, dtype=torch.float32, device=device) for chunk in chunks]
        z_all = torch.cat(z_parts)
        returns = torch.cat(returns_parts)

        with torch.no_grad():
            value_loss_before = 0.5 * (policy.critic(z_all) - returns).pow(2).mean().item()

        new_values = policy.critic(z_all)
        value_loss = 0.5 * (new_values - returns).pow(2).mean()
        _assert_finite("critic_refinement returns", returns)
        _assert_finite("critic_refinement value_loss", value_loss)

        optimizer.zero_grad()
        value_loss.backward()
        grad_norm_before_clip = torch.nn.utils.clip_grad_norm_(critic_params, max_grad_norm)
        _assert_finite("critic_refinement grad_norm_before_clip", grad_norm_before_clip)
        grad_norm_after_clip = min(float(grad_norm_before_clip), max_grad_norm)
        optimizer.step()

        with torch.no_grad():
            value_loss_after = 0.5 * (policy.critic(z_all) - returns).pow(2).mean().item()
    finally:
        for p, orig in zip(non_critic_params, original_requires_grad):
            p.requires_grad_(orig)

    return {
        "critic_loss_before_refinement": value_loss_before,
        "critic_loss_after_refinement": value_loss_after,
        "critic_refinement_grad_norm_before_clip": float(grad_norm_before_clip),
        "critic_refinement_grad_norm_after_clip": grad_norm_after_clip,
    }


def critic_refinement(
    policy: RecurrentPolicy,
    optimizer: torch.optim.Optimizer,
    records: list[StepRecord],
    advantages: list[float],
    returns: list[float],
    sequence_length: int,
    minibatch_sequences: int,
    critic_refinement_epochs: int,
    max_grad_norm: float,
    device: torch.device,
    rng: random.Random,
) -> list[dict[str, float]]:
    """Runs ``critic_refinement_epochs`` extra value-only passes over this
    rollout's data, AFTER the normal actor+critic PPO update
    (``optimize()``) has already completed (spec section 4's exact
    ordering). ``critic_refinement_epochs=0`` (the default) makes this a
    no-op returning an empty list -- byte-identical to not calling it at
    all, which is what makes ``critic_refinement_epochs=0`` an exact
    behavioral no-op for every existing/default config (spec section 72).

    Rebuilds chunks from the SAME ``records``/``advantages``/``returns``/
    ``sequence_length`` the actor update already used (cheap regrouping,
    not a second GAE computation) -- reuses the exact existing return
    targets, never recomputes them. Shuffles minibatches from the SAME
    ``rng`` instance ``optimize()`` used (continuing its stream, not a
    separate one), matching the actor loop's own minibatching pattern
    (spec section 20: this is what makes "critic-only optimizer steps
    per rollout" a well-defined, comparable quantity).
    """
    if critic_refinement_epochs <= 0:
        return []

    chunks = build_sequence_chunks(records, advantages, returns, sequence_length)
    metrics: list[dict[str, float]] = []

    for epoch in range(1, critic_refinement_epochs + 1):
        order = list(range(len(chunks)))
        rng.shuffle(order)
        batches = partition_minibatches(chunks, order, minibatch_sequences, sequence_length)
        for minibatch_index, batch_indices in enumerate(batches, start=1):
            minibatch = [chunks[i] for i in batch_indices]
            update_metrics = critic_refinement_update(policy, optimizer, minibatch, max_grad_norm, device)
            update_metrics["critic_refinement_epoch"] = epoch
            update_metrics["critic_refinement_minibatch"] = minibatch_index
            metrics.append(update_metrics)

    return metrics


def _tensor_stats(prefix: str, x: Tensor, suffix: str = "") -> dict[str, float]:
    """Compact mean/std/min/max summary of a 1-D tensor, empty-safe (never
    called on a genuinely empty tensor by this module, but defensive
    anyway) -- used for the collapse-autopsy diagnostics (spec sections
    18/22/25), never a per-sample dump. Key shape is ``<prefix>_<stat><suffix>``
    (``suffix`` lets advantage stats match spec section 18's exact naming,
    e.g. ``advantage_mean_raw``).
    """
    if x.numel() == 0:
        return {f"{prefix}_mean{suffix}": None, f"{prefix}_std{suffix}": None, f"{prefix}_min{suffix}": None, f"{prefix}_max{suffix}": None}
    return {
        f"{prefix}_mean{suffix}": x.mean().item(),
        f"{prefix}_std{suffix}": x.std(unbiased=False).item() if x.numel() > 1 else 0.0,
        f"{prefix}_min{suffix}": x.min().item(),
        f"{prefix}_max{suffix}": x.max().item(),
    }


def _finish_advantage_diagnostics(
    all_records: list[StepRecord], raw_advantages: Tensor
) -> dict[str, float | int | None]:
    """FINISH-specific raw-advantage diagnostics (spec sections 20-21) for
    one PPO minibatch -- computed on the RAW (pre-normalization) advantage,
    since that is the quantity whose scale is actually comparable to a
    reward/return; the z-score below then expresses a FINISH outlier in
    units of this same minibatch's own raw-advantage spread. Diagnostic
    only -- never fed back into the loss, never changes FINISH reward.
    """
    finish_mask = [r.selected_action_type == "finish" for r in all_records]
    finish_count = sum(finish_mask)
    successful_mask = [r.selected_action_type == "finish" and r.objective_satisfied_before_action for r in all_records]
    premature_mask = [r.selected_action_type == "finish" and not r.objective_satisfied_before_action for r in all_records]

    values = raw_advantages.tolist()
    finish_values = [v for v, m in zip(values, finish_mask) if m]
    non_finish_values = [v for v, m in zip(values, finish_mask) if not m]
    successful_values = [v for v, m in zip(values, successful_mask) if m]
    premature_values = [v for v, m in zip(values, premature_mask) if m]

    overall_mean = raw_advantages.mean().item() if raw_advantages.numel() else 0.0
    overall_std = raw_advantages.std(unbiased=False).item() if raw_advantages.numel() > 1 else 0.0
    finish_advantage_z_max = (
        (max(finish_values) - overall_mean) / (overall_std + 1e-8) if finish_values else None
    )

    return {
        "finish_selected_count": finish_count,
        "successful_finish_count": sum(successful_mask),
        "premature_finish_count": sum(premature_mask),
        "mean_raw_advantage_finish": (sum(finish_values) / len(finish_values)) if finish_values else None,
        "max_raw_advantage_finish": max(finish_values) if finish_values else None,
        "min_raw_advantage_finish": min(finish_values) if finish_values else None,
        "mean_raw_advantage_non_finish": (sum(non_finish_values) / len(non_finish_values)) if non_finish_values else None,
        "max_raw_advantage_non_finish": max(non_finish_values) if non_finish_values else None,
        "mean_raw_advantage_successful_finish": (sum(successful_values) / len(successful_values)) if successful_values else None,
        "mean_raw_advantage_premature_finish": (sum(premature_values) / len(premature_values)) if premature_values else None,
        "finish_advantage_z_max": finish_advantage_z_max,
    }


def _state_n_advantage_diagnostics(
    all_records: list[StepRecord], raw_advantages: Tensor, normalized_advantages: Tensor
) -> dict[str, float | int | None]:
    """State-N-conditioned advantage diagnostics for one PPO minibatch
    (no-visible-target-FINISH collapse investigation, spec sections 26-28)
    -- ``State N`` (no sensitive target currently visible,
    :func:`visible_target_state`) is a decision-time, policy-observable
    category, independent of whether FINISH was selected. Both RAW and
    NORMALIZED advantage are reported for State-N FINISH selections
    specifically, to test whether per-minibatch normalization *amplifies*
    an otherwise-modest raw signal (spec section 27) -- normalization
    itself is not changed anywhere in this module.

    Statistics over *selected* actions only (spec section 15/28): MARLA's
    PPO never has a counterfactual "what would the advantage of FINISH
    have been had a different action been chosen" value, so no such
    quantity is computed or implied here.
    """
    is_state_n = [visible_target_state(r) == "N" for r in all_records]
    is_finish = [r.selected_action_type == "finish" for r in all_records]
    state_n_finish_mask = [n and f for n, f in zip(is_state_n, is_finish)]

    raw_values = raw_advantages.tolist()
    normalized_values = normalized_advantages.tolist()
    state_n_finish_raw = [v for v, m in zip(raw_values, state_n_finish_mask) if m]
    state_n_finish_normalized = [v for v, m in zip(normalized_values, state_n_finish_mask) if m]

    return {
        "real_sample_count": len(all_records),
        "state_N_count": sum(is_state_n),
        "state_N_finish_count": len(state_n_finish_raw),
        "mean_raw_advantage_state_N_finish": _mean(state_n_finish_raw),
        "max_raw_advantage_state_N_finish": max(state_n_finish_raw) if state_n_finish_raw else None,
        "mean_normalized_advantage_state_N_finish": _mean(state_n_finish_normalized),
        "max_normalized_advantage_state_N_finish": max(state_n_finish_normalized) if state_n_finish_normalized else None,
    }


def ppo_update(
    policy: RecurrentPolicy,
    optimizer: torch.optim.Optimizer,
    chunks: list[SequenceChunk],
    ppo_config: PPOConfig,
    device: torch.device,
    consultation_cost: float = 0.0,
) -> dict[str, float]:
    """One gradient step over a minibatch of sequence chunks.

    Returns the original PPO health metrics plus a compact set of
    collapse-autopsy diagnostics (spec sections 15-25): PPO ratio stats,
    raw-vs-normalized advantage stats, FINISH-specific raw-advantage
    stats, return stats, and both the pre-clip and post-clip gradient
    norm. None of these change the optimization itself -- every new field
    is a read-only summary of tensors this function already computes.
    """
    old_log_probs_parts, advantages_parts, returns_parts, old_values_parts = [], [], [], []
    new_log_probs_parts, new_values_parts, action_entropy_parts = [], [], []
    stop_entropy_parts, conditional_entropy_parts, stop_probability_parts = [], [], []
    stop_logit_parts, stop_forced_parts = [], []
    query_entropy_parts: list[Tensor] = []
    completion_logit_parts: list[Tensor] = []
    information_gain_logit_parts: list[Tensor] = []
    information_gain_label_parts: list[Tensor] = []
    all_records: list[StepRecord] = []
    all_route_switches: list[bool] = []
    all_routing_margins: list[float] = []

    for chunk in chunks:
        replay = _replay_chunk(policy, chunk, device, consultation_cost)
        old_log_probs_parts.append(
            torch.tensor([r.old_joint_log_probability for r in chunk.records], device=device)
        )
        advantages_parts.append(torch.tensor(chunk.advantages, dtype=torch.float32, device=device))
        returns_parts.append(torch.tensor(chunk.returns, dtype=torch.float32, device=device))
        old_values_parts.append(
            torch.tensor([r.critic_value for r in chunk.records], dtype=torch.float32, device=device)
        )
        new_log_probs_parts.append(replay.new_joint_log_probs)
        new_values_parts.append(replay.new_values)
        action_entropy_parts.append(replay.action_entropies)
        stop_entropy_parts.append(replay.stop_entropies)
        conditional_entropy_parts.append(replay.conditional_action_entropies)
        stop_probability_parts.append(replay.stop_probabilities)
        stop_logit_parts.append(replay.stop_logits)
        stop_forced_parts.append(replay.stop_forced)
        if replay.query_entropies is not None:
            query_entropy_parts.append(replay.query_entropies)
        if replay.completion_logits is not None:
            completion_logit_parts.append(replay.completion_logits)
        if replay.information_gain_logits is not None:
            information_gain_logit_parts.append(replay.information_gain_logits)
            information_gain_label_parts.append(replay.information_gain_labels)
        all_records.extend(chunk.records)
        all_route_switches.extend(replay.route_switches)
        all_routing_margins.extend(replay.routing_margins)

    old_log_probs = torch.cat(old_log_probs_parts)
    raw_advantages = torch.cat(advantages_parts)
    returns = torch.cat(returns_parts)
    old_values = torch.cat(old_values_parts)
    new_log_probs = torch.cat(new_log_probs_parts)
    new_values = torch.cat(new_values_parts)
    action_entropies = torch.cat(action_entropy_parts)

    # Advantage normalization audit (spec section 19): this happens HERE,
    # per PPO minibatch (i.e. over exactly the chunks partition_minibatches
    # grouped together -- about minibatch_sequences * sequence_length real
    # timesteps, not the whole rollout), on the
    # concatenation of every timestep from every chunk in this minibatch.
    # There is no padding/masking step anywhere in this module: chunks are
    # ragged (0 < len <= sequence_length) and replayed one real timestep at
    # a time via a Python loop (_replay_chunk), never packed into a fixed-
    # width padded tensor -- so a padded position influencing this mean/std
    # is structurally impossible, not merely avoided by a mask (see
    # tests/test_collapse_autopsy.py for a regression test of this).
    # Fail fast (spec: NaN/Inf safety) before any further computation
    # builds on top of already-corrupted values -- a rollout with a
    # non-finite return/advantage/log-prob means GAE, the environment
    # reward, or a prior update already diverged; continuing would just
    # spread the corruption through this update's loss and gradients too.
    _assert_finite("raw_advantages", raw_advantages)
    _assert_finite("returns", returns)
    _assert_finite("old_log_probs", old_log_probs)
    _assert_finite("new_log_probs", new_log_probs)
    _assert_finite("new_values", new_values)

    if raw_advantages.numel() > 1:
        normalized_advantages = (raw_advantages - raw_advantages.mean()) / (raw_advantages.std(unbiased=False) + 1e-8)
    else:
        normalized_advantages = raw_advantages
    advantages = normalized_advantages

    ratio = torch.exp(new_log_probs - old_log_probs)
    surrogate_1 = ratio * advantages
    surrogate_2 = torch.clamp(ratio, 1 - ppo_config.clip_epsilon, 1 + ppo_config.clip_epsilon) * advantages
    actor_loss = -torch.min(surrogate_1, surrogate_2).mean()

    value_pred_clipped = old_values + torch.clamp(
        new_values - old_values, -ppo_config.clip_epsilon, ppo_config.clip_epsilon
    )
    value_loss_unclipped = (new_values - returns).pow(2)
    value_loss_clipped = (value_pred_clipped - returns).pow(2)
    value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()

    action_entropy = action_entropies.mean()
    # Entropy bonus. Without stop_entropy_coefficient this is exactly
    # action_entropy_coefficient * mean(H_stop + (1 - p_stop) H(pi_action));
    # with it, the two parts of that same decomposition get their own weights.
    stop_entropies = torch.cat(stop_entropy_parts)
    stop_entropy_coefficient = (
        ppo_config.action_entropy_coefficient if ppo_config.stop_entropy_coefficient is None
        else ppo_config.stop_entropy_coefficient
    )
    if ppo_config.stop_entropy_coefficient is None:
        entropy_bonus = ppo_config.action_entropy_coefficient * action_entropy
    else:
        entropy_bonus = (
            ppo_config.action_entropy_coefficient * (action_entropies - stop_entropies).mean()
            + stop_entropy_coefficient * stop_entropies.mean()
        )
    query_entropy = torch.cat(query_entropy_parts).mean() if query_entropy_parts else torch.zeros((), device=device)

    # Auxiliary completion supervision: decision-time simulator labels (the
    # state BEFORE each record's action), used only as a BCE target here.
    # Every replayed record is a real decision (chunks are ragged lists,
    # never padded), so the validity mask is all-true; it is still passed
    # explicitly so the loss is defined on valid decisions only.
    completion_labels = torch.tensor(
        [float(r.objective_satisfied_before_action) for r in all_records], dtype=torch.float32, device=device
    )
    completion_mask = torch.ones_like(completion_labels, dtype=torch.bool)
    completion_config = policy.completion_predictor_config
    completion_loss = torch.zeros((), device=device)
    positive_class_weight = None
    if completion_logit_parts:
        completion_logits = torch.cat(completion_logit_parts)
        _assert_finite("completion_logits", completion_logits)
        positive_class_weight = completion_positive_class_weight(completion_labels, completion_mask, completion_config)
        completion_loss = completion_prediction_loss(
            completion_logits, completion_labels, completion_mask, positive_class_weight
        )

    # Auxiliary information-gain supervision (policy.information_gain):
    # BCE of the executed actions' predicted information gain against their
    # observed outcomes. Trains the predictor (and, like the completion
    # loss, the shared representation); the scorer only sees its detached
    # output, so PPO's own objective is unchanged.
    information_gain_term = torch.zeros((), device=device)
    information_gain_logits = information_gain_labels = None
    if policy.information_gain_enabled:
        information_gain_logits = torch.cat(information_gain_logit_parts)
        information_gain_labels = torch.cat(information_gain_label_parts)
        _assert_finite("information_gain_logits", information_gain_logits)
        information_gain_term = information_gain_loss(information_gain_logits, information_gain_labels)

    # Completion-aware stopping supervision (policy.stop_head.supervision):
    # decision-time labels as targets only, completed states only.
    stop_supervision = policy.stop_supervision_config
    stop_supervision_term = torch.zeros((), device=device)
    stop_supervision_states = None
    if stop_supervision.enabled:
        eligible = None
        if stop_supervision.require_all_visible_hosts_compromised:
            eligible = torch.tensor([r.all_visible_hosts_compromised_before_action for r in all_records],
                                    dtype=torch.bool, device=device)
        stop_supervision_term, stop_supervision_states = stop_supervision_loss(
            torch.cat(stop_logit_parts), completion_labels > 0.5, torch.cat(stop_forced_parts), eligible
        )
        _assert_finite("stop_supervision_loss", stop_supervision_term)

    loss = (
        actor_loss
        + ppo_config.value_coefficient * value_loss
        - entropy_bonus
        - ppo_config.query_entropy_coefficient * query_entropy
        + (stop_supervision.loss_coefficient * stop_supervision_term if stop_supervision.enabled else 0.0)
        + completion_config.loss_coefficient * completion_loss
        + (policy.information_gain_config.loss_coefficient * information_gain_term
           if policy.information_gain_enabled else 0.0)
    )
    _assert_finite("loss", loss)

    optimizer.zero_grad()
    loss.backward()
    # torch.nn.utils.clip_grad_norm_ returns the TOTAL gradient norm BEFORE
    # any scaling is applied (computed first, then grads are scaled
    # in-place by max_norm/total_norm only if total_norm > max_norm) --
    # spec section 17's "grad_norm_before_clip". The post-clip norm is not
    # separately measured (that would need a second full pass over every
    # parameter's .grad) -- it follows exactly from clip_grad_norm_'s own
    # definition: post-clip norm == min(pre-clip norm, max_grad_norm),
    # since a total_norm at or below max_norm is left untouched, and one
    # above it is rescaled to land exactly at max_norm.
    grad_norm_before_clip = torch.nn.utils.clip_grad_norm_(policy.parameters(), ppo_config.max_grad_norm)
    _assert_finite("grad_norm_before_clip", grad_norm_before_clip)
    grad_norm_after_clip = min(float(grad_norm_before_clip), ppo_config.max_grad_norm)
    optimizer.step()

    # One cheap isfinite() per parameter tensor (not per-element inspection
    # beyond what isfinite already does internally) -- catches a diverged
    # optimizer step (e.g. an extreme LR combined with an extreme gradient)
    # immediately, rather than after N further updates of silently
    # NaN-poisoned weights.
    for name, param in policy.named_parameters():
        _assert_finite(f"policy parameter {name!r}", param.detach())

    with torch.no_grad():
        approximate_kl = (old_log_probs - new_log_probs).mean().item()
        clip_fraction = (torch.abs(ratio - 1.0) > ppo_config.clip_epsilon).float().mean().item()
        return_var = returns.var(unbiased=False)
        explained_variance = (
            1.0 - (returns - new_values).var(unbiased=False) / (return_var + 1e-8)
        ).item()
        fraction_ratio_below_clip = (ratio < (1 - ppo_config.clip_epsilon)).float().mean().item()
        fraction_ratio_above_clip = (ratio > (1 + ppo_config.clip_epsilon)).float().mean().item()

    metrics: dict[str, float | int | None] = {
        "policy_loss": actor_loss.item(),
        "value_loss": value_loss.item(),
        "query_entropy": query_entropy.item(),
        "action_entropy": action_entropy.item(),
        "approximate_kl": approximate_kl,
        "clip_fraction": clip_fraction,
        "explained_variance": explained_variance,
        "gradient_norm": float(grad_norm_before_clip),
        "grad_norm_before_clip": float(grad_norm_before_clip),
        "grad_norm_after_clip": grad_norm_after_clip,
        "fraction_ratio_below_clip": fraction_ratio_below_clip,
        "fraction_ratio_above_clip": fraction_ratio_above_clip,
    }
    stop_probabilities = torch.cat(stop_probability_parts)
    metrics["stop_entropy"] = stop_entropies.mean().item()
    metrics["stop_entropy_coefficient"] = stop_entropy_coefficient
    metrics["stop_supervision_loss"] = stop_supervision_term.item() if stop_supervision.enabled else None
    metrics["stop_supervision_states"] = stop_supervision_states
    metrics["conditional_action_entropy"] = torch.cat(conditional_entropy_parts).mean().item()
    metrics.update(stop_probability_metrics(stop_probabilities, completion_labels))
    positives = int(completion_labels.sum().item())
    metrics["completion_label_positive_count"] = positives
    metrics["completion_label_negative_count"] = int(completion_labels.numel()) - positives
    metrics["completion_label_positive_fraction"] = positives / completion_labels.numel()
    if completion_logit_parts:
        metrics["completion_prediction_loss"] = completion_loss.item()
        metrics["completion_positive_class_weight"] = positive_class_weight
        metrics.update(completion_prediction_metrics(torch.sigmoid(completion_logits.detach()), completion_labels))
    else:
        metrics["completion_prediction_loss"] = None
        metrics["completion_positive_class_weight"] = None
        metrics.update(completion_prediction_metrics(completion_labels.new_zeros(0), completion_labels.new_zeros(0)))
    if information_gain_logits is not None:
        metrics["information_gain_loss"] = information_gain_term.item()
        metrics["information_gain_samples"] = int(information_gain_logits.numel())
        metrics.update(information_gain_metrics(torch.sigmoid(information_gain_logits.detach()), information_gain_labels))
    else:
        metrics["information_gain_loss"] = None
        metrics["information_gain_samples"] = None
        metrics.update(information_gain_metrics(torch.zeros(0), torch.zeros(0)))
    metrics.update(_tensor_stats("ratio", ratio.detach()))
    metrics.update(_tensor_stats("advantage", raw_advantages, suffix="_raw"))
    metrics.update(_tensor_stats("advantage", normalized_advantages, suffix="_normalized"))
    metrics["advantage_abs_max_raw"] = raw_advantages.abs().max().item() if raw_advantages.numel() else None
    metrics.update(_tensor_stats("return", returns))
    metrics.update(_finish_advantage_diagnostics(all_records, raw_advantages))
    metrics.update(_state_n_advantage_diagnostics(all_records, raw_advantages, normalized_advantages))

    # Route-switch diagnostics (subnet-scoped consultation routing-semantics
    # audit, PIECEWISE_EXACT_SEMIGRADIENT classification -- see
    # decision.py's module docstring): how often THIS update's current
    # parameters would now route a previously-queried transition to a
    # DIFFERENT subnet than the one actually consulted at collection time.
    # Diagnostic only -- never used to alter training (no Plan Maker call,
    # no recomputed advice, no changed loss). queried_replay_transitions=0
    # (route_switch_fraction/mean_routing_margin=None) whenever this update
    # replayed no queried transitions at all, or the policy is PPO_ONLY
    # (which never populates route_switches/routing_margins in the first
    # place).
    metrics["queried_replay_transitions"] = len(all_route_switches)
    metrics["route_switch_count"] = sum(all_route_switches)
    metrics["route_switch_fraction"] = (
        sum(all_route_switches) / len(all_route_switches) if all_route_switches else None
    )
    metrics["mean_routing_margin"] = _mean(all_routing_margins) if all_routing_margins else None
    return metrics


def optimize(
    policy: RecurrentPolicy,
    optimizer: torch.optim.Optimizer,
    records: list[StepRecord],
    advantages: list[float],
    returns: list[float],
    ppo_config: PPOConfig,
    sequence_length: int,
    minibatch_sequences: int,
    device: torch.device,
    rng: random.Random,
    consultation_cost: float = 0.0,
) -> list[dict[str, float]]:
    """Runs ``ppo_config.epochs`` passes of shuffled-minibatch updates over the rollout.

    Each epoch shuffles whole chunks, then groups them into minibatches of
    approximately ``minibatch_sequences * sequence_length`` REAL transitions
    (:func:`partition_minibatches`), so optimizer steps per update do not
    scale with episode fragmentation. Every real transition is used exactly
    once per epoch.
    """
    chunks = build_sequence_chunks(records, advantages, returns, sequence_length)
    metrics: list[dict[str, float]] = []

    for epoch in range(1, ppo_config.epochs + 1):
        order = list(range(len(chunks)))
        rng.shuffle(order)
        batches = partition_minibatches(chunks, order, minibatch_sequences, sequence_length)
        for minibatch_index, batch_indices in enumerate(batches, start=1):
            minibatch = [chunks[i] for i in batch_indices]
            update_metrics = ppo_update(policy, optimizer, minibatch, ppo_config, device, consultation_cost)
            update_metrics["epoch"] = epoch
            update_metrics["minibatch"] = minibatch_index
            metrics.append(update_metrics)

    return metrics


def _group_records_by_episode(records: list[StepRecord]) -> list[list[StepRecord]]:
    """Groups consecutive same-episode records -- like :func:`build_sequence_chunks`
    but WITHOUT a ``sequence_length`` truncation. :func:`compute_policy_probe`
    below never backpropagates (no TBPTT memory constraint), so it can
    replay each episode in one unbroken pass for maximum fidelity to what
    the current policy actually predicts along the real, stored trajectory.
    """
    groups: list[list[StepRecord]] = []
    start = 0
    n = len(records)
    while start < n:
        episode_id = records[start].episode_id
        end = start + 1
        while end < n and records[end].episode_id == episode_id:
            end += 1
        groups.append(records[start:end])
        start = end
    return groups


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _std(values: list[float]) -> float | None:
    if not values:
        return None
    m = sum(values) / len(values)
    return (sum((v - m) ** 2 for v in values) / len(values)) ** 0.5


def visible_target_state(record: StepRecord) -> str:
    """Decision-time visible-state category (the no-visible-target-FINISH
    collapse investigation, spec sections 9-10) -- uses ONLY
    ``has_visible_sensitive_target_before_action``/
    ``all_visible_sensitive_targets_rooted_before_action``, both
    decision-time, visible-only facts (never ``objective_satisfied_before_action``,
    which is hidden evaluator truth and may legitimately disagree with
    these -- see that field's own docstring on ``StepRecord``):

    - ``"N"``: no sensitive target currently visible.
    - ``"I"``: >=1 visible sensitive target, not all yet ROOT.
    - ``"C"``: >=1 visible sensitive target, all currently visible ones ROOT.
    """
    if not record.has_visible_sensitive_target_before_action:
        return "N"
    return "C" if record.all_visible_sensitive_targets_rooted_before_action else "I"


def compute_policy_probe(
    policy: RecurrentPolicy, records: list[StepRecord], device: torch.device
) -> dict[str, float | None]:
    """A read-only, no-grad forward pass of the CURRENT policy over exactly
    this rollout's already-collected, stored observations (spec sections
    11-14 of the seq32-vs-64 PPO collapse investigation) -- never calls the
    environment, never reconstructs anything from live simulator state.
    Called once immediately before ``optimize()`` and once immediately
    after (same ``records``, byte-identical), so the two calls' outputs
    are directly comparable: any difference is attributable entirely to
    the PPO update that ran in between, not to a different trajectory.

    Groups records by true episode boundaries, not ``sequence_length``-
    limited chunks (see :func:`_group_records_by_episode`) -- no gradient
    is taken here, so there is no memory reason to truncate.

    Also splits FINISH probability/max-action-probability/entropy/value by
    :func:`visible_target_state` (spec sections 9/23 of the no-visible-
    target-FINISH investigation) -- ``State N/I/C`` are policy-observable
    (decision-time visible facts), a different axis from the
    ``objective_reached``/``not_reached`` split above (hidden evaluator
    truth).
    """
    finish_probs: list[float] = []
    finish_probs_reached: list[float] = []
    finish_probs_not_reached: list[float] = []
    max_probs: list[float] = []
    max_abs_logits: list[float] = []
    values: list[float] = []
    entropies: list[float] = []
    by_state: dict[str, dict[str, list[float]]] = {
        s: {"finish_prob": [], "max_prob": [], "entropy": [], "value": [], "abs_logit": []} for s in ("N", "I", "C")
    }

    with torch.no_grad():
        for group in _group_records_by_episode(records):
            first = group[0]
            z = first.initial_gru_hidden_state.to(device)
            previous_action_embedding = first.previous_action_embedding.to(device)
            previous_reward = first.previous_training_reward
            previous_query = float(first.previous_query)

            for record in group:
                graph_obs = GraphObservation(
                    data=record.graph_data.to(device), node_key_to_index=record.node_key_to_index
                )
                rstate = RecurrentState(
                    z=z, previous_action_embedding=previous_action_embedding,
                    previous_reward=previous_reward, previous_query=previous_query,
                )
                out = policy.step(
                    graph_obs, record.legal_action_descriptors, rstate,
                    record.compatibility_features.to(device), record.visible_progress.to(device),
                    action_context=stored_action_context(policy, record, device),
                    stop_features=record.stop_exploration_features,
                )

                # Complete hierarchical (base, unadvised) distribution over
                # legal_actions: FINISH's probability is p_stop.
                probs = hierarchical_action_probabilities(out.stop_logit, out.base_logits)
                finish_p = probs[-1].item()
                finish_probs.append(finish_p)
                if record.objective_satisfied_before_action:
                    finish_probs_reached.append(finish_p)
                else:
                    finish_probs_not_reached.append(finish_p)

                max_prob = probs.max().item()
                abs_logit = out.base_logits.abs().max().item() if out.num_ordinary_actions else 0.0
                value = out.value.item()
                entropy = compute_hierarchical_entropy(out.stop_logit, out.base_logits).action_entropy.item()

                max_probs.append(max_prob)
                max_abs_logits.append(abs_logit)
                values.append(value)
                entropies.append(entropy)

                state = visible_target_state(record)
                bucket = by_state[state]
                bucket["max_prob"].append(max_prob)
                bucket["entropy"].append(entropy)
                bucket["value"].append(value)
                bucket["abs_logit"].append(abs_logit)
                bucket["finish_prob"].append(finish_p)

                z = out.z
                previous_action_embedding = out.action_embeddings[record.selected_action_index]
                previous_reward = policy.recurrent_reward_input(record.nasimemu_reward, record.training_reward)
                previous_query = float(record.sampled_query)

    result: dict[str, float | None] = {
        "action_entropy": _mean(entropies),
        "mean_finish_probability": _mean(finish_probs),
        "max_finish_probability": max(finish_probs) if finish_probs else None,
        "mean_finish_probability_objective_reached": _mean(finish_probs_reached),
        "mean_finish_probability_objective_not_reached": _mean(finish_probs_not_reached),
        "mean_max_action_probability": _mean(max_probs),
        "max_max_action_probability": max(max_probs) if max_probs else None,
        "mean_abs_logit": _mean(max_abs_logits),
        "max_abs_logit": max(max_abs_logits) if max_abs_logits else None,
        "value_prediction_mean": _mean(values),
        "value_prediction_std": _std(values),
        "value_prediction_min": min(values) if values else None,
        "value_prediction_max": max(values) if values else None,
    }
    for state, bucket in by_state.items():
        result[f"mean_finish_probability_state_{state}"] = _mean(bucket["finish_prob"])
        result[f"finish_probability_count_state_{state}"] = len(bucket["finish_prob"])
        result[f"mean_max_action_probability_state_{state}"] = _mean(bucket["max_prob"])
        result[f"mean_entropy_state_{state}"] = _mean(bucket["entropy"])
        result[f"mean_value_state_{state}"] = _mean(bucket["value"])
        result[f"mean_abs_logit_state_{state}"] = _mean(bucket["abs_logit"])
        result[f"decision_count_state_{state}"] = len(bucket["max_prob"])
    return result
