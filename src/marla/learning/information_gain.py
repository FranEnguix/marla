r"""Auxiliary information-gain predictor (``policy.information_gain``).

A per-action head estimating, for every ordinary candidate ``a``,

.. math::

    \hat y_t(a) = \sigma\big(f_{info}(z_t, e(a), x_t(a))\big)
    \approx P\big(\text{executing } a \text{ changes the visible observation} \mid h_t\big)

with ``x_t(a)`` the action context the scorer receives (evidence, history and
information-gap features). Its training target is the observable outcome of
the action actually executed, :attr:`ObservedActionOutcome.productive`
(``g(o_t, o_{t+1}, a_t)`` = "a host row, the set of visible hosts or the
scanned-subnet record changed"): a scan that reveals services, a successful
exploit or privilege escalation, a discovering subnet scan. It is supervised
on observed transitions only, from pre-action inputs and the post-action
label, and never sees hidden simulator state.

It is **information gain, not task progress**: a scan that reveals that a
host runs nothing exploitable is informative but brings no reward, and the
predictor is trained on exactly that. Its detached probability is one more
input of the ordinary-action scorer (a zero-initialized ``W_x`` column, so it
changes nothing until PPO learns to use it), the same pattern as the
completion predictor feeding the stop head: PPO's gradient never trains this
head, its BCE loss (``loss_coefficient``) does, and the PPO reward is
unchanged. The motivation (research/comparisons/marla_architecture_improvements,
reconnaissance pilot): without it, the policy unlearns scanning even where a
scan halves the cost of a foothold, because a scan only pays off once the
following exploit choice uses what it revealed, and PPO's return signal for
that two-step dependency is too weak; the supervised estimate makes the
consequence of a scan (an exploit whose prerequisite is now confirmed is
very likely to succeed) available to the scorer directly.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Fixed seed for this head's initialization, drawn in a forked RNG so that
# enabling it neither changes the initialization of any other parameter nor
# advances the global stream that rollout sampling uses: with W_x's new
# column at zero, a policy with the predictor starts with exactly the same
# action distribution and the same sampled trajectory as one without it.
INITIALIZATION_SEED = 20261123


class InformationGainHead(nn.Module):
    """``f_info``: per-action logits, one per ordinary action row."""

    def __init__(self, recurrent_hidden_size: int, action_hidden_size: int, context_size: int, hidden_size: int = 64):
        super().__init__()
        self.context_size = context_size
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(INITIALIZATION_SEED)
            self.mlp = nn.Sequential(
                nn.Linear(recurrent_hidden_size + action_hidden_size + context_size, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, 1),
            )

    def forward(self, z: Tensor, action_embeddings: Tensor, action_context: Tensor | None) -> Tensor:
        """``z``: ``(hidden,)``; ``action_embeddings``: ``(K, action_hidden)``;
        ``action_context``: ``(K, context_size)`` or None when it is 0."""
        parts = [z.unsqueeze(0).expand(action_embeddings.shape[0], -1), action_embeddings]
        if self.context_size > 0:
            assert action_context is not None and action_context.shape[1] == self.context_size
            parts.append(action_context.to(z.dtype))
        return self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)


def information_gain_loss(logits: Tensor, labels: Tensor) -> Tensor:
    """Mean BCE-with-logits over the executed actions of a minibatch (0 when empty)."""
    if logits.numel() == 0:
        return logits.new_zeros(())
    return F.binary_cross_entropy_with_logits(logits, labels.to(logits.dtype))


def information_gain_metrics(probabilities: Tensor, labels: Tensor) -> dict[str, float | None]:
    if probabilities.numel() == 0:
        return {"information_gain_accuracy": None, "information_gain_brier": None,
                "information_gain_label_rate": None, "information_gain_mean_prediction": None}
    actual = labels > 0.5
    return {
        "information_gain_accuracy": float(((probabilities >= 0.5) == actual).float().mean()),
        "information_gain_brier": float((probabilities - actual.float()).pow(2).mean()),
        "information_gain_label_rate": float(actual.float().mean()),
        "information_gain_mean_prediction": float(probabilities.mean()),
    }
