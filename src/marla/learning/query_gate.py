"""Learned binary query gate (spec section 14).

The query decision happens *before* the Plan Maker is consulted: it is a
function of the base policy alone (recurrent state, base entropy, top-two
margin, candidate-set size, and the configured consultation cost) and,
optionally (``policy.query_gate.context_features``), of an observable
progress/uncertainty context ``c_t`` of the agent's own recent trajectory
(see :func:`marla.environment.action_context.EpisodeActionMemory.query_context`):

    p_t^q = sigma(f_q([z_t, H_t^0, Delta_t^0, N_t, kappa]) + W_c c_t)

``W_c`` is a separate, zero-initialized block of the first layer, created
without drawing from the RNG: a gate with context starts with exactly the
weights and query probabilities of the gate without it, and only learning
(PPO, through the query decision's log-probability) can make the context
matter. ``c_t`` is computed before the query decision from past outcomes
only -- never from the advice this query would return -- and stored on the
rollout record, so PPO replay feeds the gate the identical tensor.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def compute_base_entropy(base_probs: Tensor) -> Tensor:
    """H_t^0 = -sum_i pi^0(a_i) log pi^0(a_i)."""
    log_probs = torch.log(base_probs.clamp_min(1e-12))
    return -(base_probs * log_probs).sum()


def compute_top_two_margin(base_logits: Tensor) -> Tensor:
    """Delta_t^0 = b_(1) - b_(2); zero when only one legal action exists."""
    if base_logits.numel() < 2:
        return torch.zeros((), device=base_logits.device, dtype=base_logits.dtype)
    top2 = torch.topk(base_logits, k=2).values
    return top2[0] - top2[1]


class QueryGate(nn.Module):
    """p_t^q = sigma(f_q[z_t, H_t^0, Delta_t^0, N_t, kappa] (+ W_c c_t))."""

    def __init__(self, recurrent_hidden_size: int, mlp_hidden_size: int = 32, context_size: int = 0):
        super().__init__()
        input_dim = recurrent_hidden_size + 4  # + entropy, margin, num_actions, kappa
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, mlp_hidden_size), nn.Tanh(), nn.Linear(mlp_hidden_size, 1)
        )
        self.context_size = context_size
        if context_size > 0:
            self.context_weight = nn.Parameter(torch.zeros(mlp_hidden_size, context_size))

    def forward(
        self, z: Tensor, entropy: Tensor, margin: Tensor, num_actions: Tensor, kappa: Tensor,
        context: Tensor | None = None,
    ) -> Tensor:
        """All of ``entropy``/``margin``/``num_actions``/``kappa`` are 0-dim
        tensors; ``context`` is ``(context_size,)``, required iff
        ``context_size > 0``."""
        features = torch.stack([entropy, margin, num_actions, kappa]).to(dtype=z.dtype, device=z.device)
        x = torch.cat([z, features], dim=-1)
        first, activation, last = self.mlp
        pre_activation = first(x)
        if self.context_size > 0:
            if context is None or context.shape != (self.context_size,):
                raise ValueError(
                    f"query gate context must have shape ({self.context_size},), "
                    f"got {None if context is None else tuple(context.shape)}"
                )
            pre_activation = pre_activation + F.linear(context.to(dtype=z.dtype, device=z.device), self.context_weight)
        elif context is not None:
            raise ValueError("query gate context given to a gate built without context features")
        logit = last(activation(pre_activation)).squeeze(-1)
        return torch.sigmoid(logit)
