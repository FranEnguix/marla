"""``FINISH`` reward semantics.

``FINISH`` is a MARLA wrapper action, not a NASimEmu action. Selecting it
never calls into the underlying simulator: NASimEmu's own ``TerminalAction``
path unconditionally returns ``reward=0`` and triggers an internal
auto-reset (see ``NASimEmuEnv.step``), which is not what MARLA needs (a
target-dependent reward, and precise control over when the *next* episode's
scenario is generated). Since a compound decision advances NASimEmu *at
most* once and FINISH performs zero NASimEmu actions, this trivially
satisfies that invariant while avoiding a redundant double-reset.

With ``N`` sensitive targets in the scenario and ``M`` of them still lacking
ROOT access when FINISH is selected (defaults shown)::

    R_FINISH = +5                  if M == 0   (successful FINISH)
             = -2 - 3 * (M / N)    otherwise   (premature FINISH)

The premature penalty depends on the *fraction* of targets still missing,
so every scenario size shares the same range: ``+5`` for success, between
``-2`` (almost done) and ``-5`` (no target rooted) otherwise.

This reward exists only on the FINISH transition: rooting the last target
with any other action earns only NASimEmu's own reward for that action, and
every non-FINISH action keeps NASimEmu's original reward unchanged.
"""

from __future__ import annotations

# Defaults live with ObjectiveConfig (a pydantic-only module, importable without NASimEmu); re-exported here.
from marla.config.models import (  # noqa: F401
    DEFAULT_PREMATURE_FINISH_BASE_REWARD,
    DEFAULT_PREMATURE_FINISH_MISSING_FRACTION_COEFFICIENT,
    DEFAULT_SUCCESSFUL_FINISH_REWARD,
)


def compute_finish_reward(
    total_sensitive_targets: int,
    remaining_sensitive_targets: int,
    successful_finish_reward: float = DEFAULT_SUCCESSFUL_FINISH_REWARD,
    premature_finish_base_reward: float = DEFAULT_PREMATURE_FINISH_BASE_REWARD,
    premature_finish_missing_fraction_coefficient: float = DEFAULT_PREMATURE_FINISH_MISSING_FRACTION_COEFFICIENT,
) -> float:
    """Reward for a FINISH action.

    ``remaining_sensitive_targets`` counts sensitive targets without ROOT
    access (USER access does not count; non-sensitive hosts never count).
    A scenario without sensitive targets has no well-defined objective -- a
    vacuous "all zero targets rooted" must never become a successful FINISH,
    and ``M / N`` would be undefined -- so ``total_sensitive_targets < 1`` is
    rejected, as is a remaining count outside ``[0, total]``.
    """
    if total_sensitive_targets < 1:
        raise ValueError(
            f"FINISH reward is undefined for a scenario with {total_sensitive_targets} sensitive targets"
        )
    if not 0 <= remaining_sensitive_targets <= total_sensitive_targets:
        raise ValueError(
            f"remaining_sensitive_targets={remaining_sensitive_targets} outside [0, {total_sensitive_targets}]"
        )
    if remaining_sensitive_targets == 0:
        return float(successful_finish_reward)
    missing_fraction = remaining_sensitive_targets / total_sensitive_targets
    return float(premature_finish_base_reward + premature_finish_missing_fraction_coefficient * missing_fraction)
