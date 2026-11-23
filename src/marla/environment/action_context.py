r"""Evidence-aware action features and episode-local host-action memory.

Two optional, independently switchable per-action inputs to the ordinary-
action scorer (``policy.action_evidence`` / ``policy.action_history``, see
:class:`marla.learning.base_scorer.BaseActionScorer`):

``c_t(h, a)`` -- **evidence features** (:data:`EVIDENCE_FEATURE_DIM`).
:mod:`marla.environment.action_compatibility` already tells the policy
whether a candidate's required service/process/OS has been *positively*
observed on its target. What it cannot express is whether the absence of a
required fact means "not looked at yet" or "looked at, and not there", nor
how much a scan would still reveal. These features add exactly that:

- whether the target's service / OS / process information is *available*
  (a successful scan of that kind -- or a successful exploit, which NASimEmu
  answers with the host's services and OS -- has been observed, or the
  observation already lists such facts);
- whether a required service/process was **not found by a completed scan**.
  NASimEmu's ``ServiceScan``/``ProcessScan`` return the host's complete
  service/process vector, so once that information is available a required
  name missing from it is a genuine negative observation -- never inferred
  from silence (no scan) and never read from the simulator's hidden host
  configuration;
- the fraction of an exploit/privesc's prerequisites that are confirmed,
  still unknown, and whether any is contradicted;
- for scans: whether the information this scan returns is already
  available, and the fraction of the target's exploits/privescs whose
  prerequisite of that kind is still unknown (a visible proxy for the scan's
  information value).

``m_t(h, a)`` -- **history features** (:data:`HISTORY_FEATURE_DIM`): an
episode-local record of this exact action against this exact host (keyed by
the stable ``action_id``, which names both), and the observable outcome of
its previous attempts. Failing ``e_drupal`` on host A never changes host B's
``e_drupal`` row; there is no global per-exploit counter (the per-name
failure set kept here feeds a metric only, never the policy).

Nothing here masks, penalizes or forbids anything: both blocks are plain
inputs whose weights PPO learns. A matching service with a previous
stochastic failure stays a normal candidate.

**Observability.** Inputs are restricted to (a) the visible host rows
(:class:`marla.environment.visible_facts.VisibleHostFacts`), (b) MARLA's own
visible ``successfully_scanned_subnets`` record, and (c) the observable
result of the agent's own previous actions: NASimEmu's observation carries
an auxiliary row ``[success, connection_error, permission_error,
undefined_error]`` for the action just taken (``nasim.envs.observation``),
which :func:`observed_action_outcome` reads verbatim. ``undefined_error`` is
NASimEmu's random-failure signal (the action's success draw failed); a
failure with no flag set means the host did not meet the action's
preconditions -- both are what the observation itself reports, not hidden
causes. No simulator-only state (true services, success probabilities,
sensitivity of unexploited hosts) is read.

**Replay.** Both matrices are computed once per decision from the
pre-action state and stored on the ``StepRecord``; PPO replay reuses those
exact tensors (see :mod:`marla.learning.ppo`). The memory is owned by one
``RolloutCollector`` (one environment stream), reset at every episode start,
and only updated after an action's transition, so it never contains future
information.

**Executed-action log** (Plan Maker history, ``consultation.action_history``).
The same memory also keeps the episode's executed actions in order, each
with its observable outcome (success flag and failure category from the
auxiliary row, and the visible changes between the observations before and
after it). :meth:`EpisodeActionMemory.recent_actions` renders the last N of
them for one consultation, scoped to the consulted subnet: actions there are
listed in full, actions elsewhere only as a summary (or omitted), and a
change on a host outside the consulted subnet is only counted, never named.
It is a separate output of the same observable source as the history
features, configured independently of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch
from torch import Tensor

from marla.environment.actions import ActionDescriptor, parse_host_target_key
from marla.environment.nasimemu_adapter import EnvironmentState, TransitionResult
from marla.environment.visible_facts import VisibleHostFacts

# Index : meaning (exploit/privesc = "requirement actions"; every row of a
# targetless action, i.e. FINISH, is all zeros).
#
#  0  service_information_available  -- target's services have been revealed
#  1  os_information_available       -- target's OS has been revealed
#  2  process_information_available  -- target's processes have been revealed
#  3  required_service_not_found     -- exploit only: services revealed, required one absent
#  4  required_process_not_found     -- privesc only: processes revealed, required one absent
#  5  prerequisite_confirmed_fraction  -- requirement actions: confirmed / applicable prerequisites
#  6  prerequisite_unknown_fraction    -- requirement actions: unknown / applicable prerequisites
#  7  prerequisite_contradicted        -- requirement actions: any prerequisite observed absent/different
#  8  scan_information_available     -- scans only: what this scan returns is already available
#  9  scan_unresolved_fraction       -- scans only: share of the target's requirement actions whose
#                                       prerequisite of this scan's kind is still unknown
EVIDENCE_FEATURE_DIM = 10

#  0  attempted_before
#  1  attempt_count                  -- min(n, 4) / 4
#  2  unproductive_attempt_count     -- attempts that changed nothing visible, min(k, 4) / 4
#  3  last_attempt_succeeded         -- auxiliary-row success flag of the latest attempt
#  4  last_attempt_productive        -- the latest attempt changed the visible observation
#  5  recency                        -- 1 / (steps since the latest attempt)
#  6  target_changed_since_last_attempt      -- target's visible facts differ from right after it
#  7  new_target_information_since_last_attempt -- target's known services/OS/processes grew since
#  8  last_failure_connection_error  -- the latest attempt failed with this observable category ...
#  9  last_failure_permission_error
# 10  last_failure_stochastic        -- ... NASimEmu's undefined_error (random failure)
# 11  last_failure_unspecified       -- ... failed with no error flag
HISTORY_FEATURE_DIM = 12
_COUNT_CAP = 4

# Information-gap features u_t(a) (policy.information_gain), one row per
# action, host-level: how much a scan of the action's target could still
# resolve, and whether doing so is moot. Zeros for targetless actions.
#
#  0  host_unknown_requirement_count   -- the target's exploit/privesc candidates with a still-unknown
#                                         prerequisite, min(n, 8) / 8
#  1  host_untried_unknown_exploits    -- of those, exploits never attempted this episode, min(n, 8) / 8
#  2  host_confirmed_option_available  -- some exploit/privesc on the target has every prerequisite
#                                         confirmed and has not failed unproductively since
INFORMATION_GAP_FEATURE_DIM = 3
_GAP_COUNT_CAP = 8

# Query Gate context c_t (policy.query_gate.context_features), from the
# agent's own executed actions and consultations before the decision:
#
#  0  steps_since_progress          -- decisions since the last action that changed the visible
#                                      observation (or since the episode start), min(n, 10) / 10
#  1  recent_unproductive_fraction  -- of the last 5 executed actions
#  2  consecutive_failures          -- trailing run of failed actions, min(n, 5) / 5
#  3  repeated_attempt_fraction     -- last 5 actions that repeated an action already attempted this episode
#  4  unknown_service_fraction      -- visible hosts without access whose services are not yet revealed
#  5  recent_rejected_consultations -- of the last (up to) 3 consultations, the share rejected
#  6  last_advice_productive        -- the action taken after the latest accepted advice changed the observation
#  7  has_previous_advice           -- an accepted advice was acted on this episode
#  8  steps_since_consultation      -- min(n, 10) / 10, 1 before the first consultation
#  9  current_subnet_unproductive   -- of the last 5 actions in the subnet of the latest action, the share
#                                      that changed nothing
QUERY_CONTEXT_DIM = 10
_RECENT_WINDOW = 5

_REQUIREMENT_ACTION_TYPES = frozenset({"exploit", "privilege_escalation"})
_SCAN_INFORMATION = {"service_scan": "services", "os_scan": "os", "process_scan": "processes"}


class PrerequisiteState(str, Enum):
    CONFIRMED = "confirmed"
    UNKNOWN = "unknown"
    CONTRADICTED = "contradicted"


class FailureCategory(str, Enum):
    """Observable result category of one action (auxiliary observation row)."""

    NONE = "none"  # the action succeeded
    CONNECTION_ERROR = "connection_error"
    PERMISSION_ERROR = "permission_error"
    STOCHASTIC = "stochastic"  # undefined_error: the action's random success draw failed
    UNSPECIFIED = "unspecified"  # failed with no error flag set


_FAILURE_FEATURE_INDEX = {
    FailureCategory.CONNECTION_ERROR: 8,
    FailureCategory.PERMISSION_ERROR: 9,
    FailureCategory.STOCHASTIC: 10,
    FailureCategory.UNSPECIFIED: 11,
}


@dataclass(frozen=True)
class ObservedActionOutcome:
    """What the agent observed about the action it just took."""

    succeeded: bool
    # The visible observation changed: a host row (by address), the set of
    # visible hosts, or the successfully-scanned-subnet record.
    productive: bool
    failure_category: FailureCategory


@dataclass(frozen=True)
class ExecutedAction:
    """One executed (non-FINISH) action and what the agent observed about it.

    ``changes`` are ``(host_key, description)`` pairs, ``host_key`` None for
    a network-level change (a completed subnet scan); everything is derived
    from the visible observations before and after the action."""

    step: int
    action_id: str
    action_type: str
    target_key: str | None
    target_subnet: int | None
    succeeded: bool
    failure_category: FailureCategory
    productive: bool
    changes: tuple[tuple[str | None, str], ...]
    # Subnet of each network-level change (a completed subnet scan), parallel
    # to the network-level entries of ``changes``.
    network_change_subnets: tuple[int, ...] = ()
    # The decision consulted the Plan Maker / its advice was accepted (Query Gate context).
    consulted: bool = False
    advice_accepted: bool = False


_ACCESS_LABEL = {0: "none", 1: "user", 2: "root"}


def _access_label(access) -> str:
    return _ACCESS_LABEL.get(int(access), str(int(access)))


def observable_changes(
    facts_before: dict[str, VisibleHostFacts],
    facts_after: dict[str, VisibleHostFacts],
    scanned_before: frozenset[int] | set[int],
    scanned_after: frozenset[int] | set[int],
) -> tuple[tuple[tuple[str | None, str], ...], tuple[int, ...]]:
    """Visible differences between two observations, as ``(host_key or
    None, description)`` pairs in a deterministic order, plus the subnets of
    newly completed subnet scans. Only confirmed facts appear (NASimEmu
    never clears one), so every description is an observed gain."""
    changes: list[tuple[str | None, str]] = []
    for key in sorted(facts_after):
        after = facts_after[key]
        before = facts_before.get(key)
        if before is None:
            changes.append((key, "host discovered"))
            continue
        if after.access != before.access:
            changes.append((key, f"access {_access_label(before.access)} -> {_access_label(after.access)}"))
        if after.reachable and not before.reachable:
            changes.append((key, "became reachable"))
        for label, now, then in (
            ("services", after.known_services, before.known_services),
            ("os", after.known_os, before.known_os),
            ("processes", after.known_processes, before.known_processes),
        ):
            # A scenario may declare a placeholder name (``processes: [~]``).
            new = sorted(str(name) for name in now - then if name is not None)
            if new:
                changes.append((key, f"{label} confirmed: {', '.join(new)}"))
        if after.is_sensitive_target and not before.is_sensitive_target:
            changes.append((key, "identified as sensitive target"))
    new_scans = tuple(sorted(set(scanned_after) - set(scanned_before)))
    changes.extend((None, f"subnet {subnet} scan completed") for subnet in new_scans)
    return tuple(changes), new_scans


@dataclass(frozen=True)
class SelectedActionContext:
    """Raw (unnormalized) evidence/history summary of the selected action,
    recorded per decision for decisions.csv metrics -- never a policy input."""

    evidence_status: str  # PrerequisiteState value, or "not_applicable"
    required_service_status: str | None  # confirmed/unknown/contradicted; None without a service requirement
    service_information_available: bool | None  # None for a targetless action
    scan_information_available: bool | None  # scans only
    prior_attempts: int
    prior_unproductive_attempts: int
    last_attempt_productive: bool | None  # None if never attempted
    target_changed_since_last_attempt: bool | None  # None if never attempted
    # Exploit/privesc only: the same-named action failed unproductively on a
    # different host earlier this episode (different_host_retry_rate).
    failed_on_other_host: bool | None

    @property
    def unproductive_repeat(self) -> bool:
        """Repeat of an attempt that changed nothing, with nothing changed on its target since."""
        return (
            self.prior_attempts > 0
            and self.last_attempt_productive is False
            and self.target_changed_since_last_attempt is False
        )


def observed_action_outcome(
    before: EnvironmentState,
    transition: TransitionResult,
    facts_before: dict[str, VisibleHostFacts],
    facts_after: dict[str, VisibleHostFacts],
) -> ObservedActionOutcome:
    """Reads the action result from the auxiliary observation row of the
    post-action observation. An action the adapter absorbed as invalid
    (``info["invalid_action"]``) leaves the previous observation -- and its
    stale auxiliary row -- in place, so it is reported as an unspecified
    failure instead. A state without a raw observation (a synthetic adapter)
    falls back to the same flags in NASimEmu's ``ActionResult.info()``,
    which carries no random-failure flag."""
    after = transition.state
    assert after is not None, "FINISH has no observable action outcome"
    productive = (
        facts_after != facts_before
        or after.successfully_scanned_subnets != before.successfully_scanned_subnets
    )
    if transition.info.get("invalid_action"):
        return ObservedActionOutcome(False, productive, FailureCategory.UNSPECIFIED)
    if after.raw_observation is not None:
        aux = after.raw_observation[-1]
    else:
        info = transition.info
        aux = (
            info.get("success", False), info.get("connection_error", False),
            info.get("permission_error", False), False,
        )
    if bool(aux[0]):
        return ObservedActionOutcome(True, productive, FailureCategory.NONE)
    if bool(aux[1]):
        category = FailureCategory.CONNECTION_ERROR
    elif bool(aux[2]):
        category = FailureCategory.PERMISSION_ERROR
    elif bool(aux[3]):
        category = FailureCategory.STOCHASTIC
    else:
        category = FailureCategory.UNSPECIFIED
    return ObservedActionOutcome(False, productive, category)


def _action_name(descriptor: ActionDescriptor) -> str:
    parts = descriptor.action_id.split(":")
    return parts[2] if len(parts) >= 3 else descriptor.action_type


def _known_information(facts: VisibleHostFacts) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    return facts.known_services, facts.known_os, facts.known_processes


@dataclass
class _HostInformation:
    services: bool = False
    os: bool = False
    processes: bool = False


@dataclass
class _ActionHistory:
    attempts: int = 0
    unproductive_attempts: int = 0
    last_step: int = 0
    last_succeeded: bool = False
    last_productive: bool = False
    last_failure: FailureCategory = FailureCategory.NONE
    target_facts_after_last_attempt: VisibleHostFacts | None = None


class EpisodeActionMemory:
    """Episode-local evidence and host-action history for one environment stream."""

    def __init__(self) -> None:
        self.reset()

    QUERY_CONTEXT_FEATURES = (
        "steps_since_progress", "recent_unproductive_fraction", "consecutive_failures",
        "repeated_attempt_fraction", "unknown_service_fraction", "recent_rejected_consultations",
        "last_advice_productive", "has_previous_advice", "steps_since_consultation", "current_subnet_unproductive",
    )

    def reset(self) -> None:
        # Chronological executed-action log (Plan Maker history, Query Gate context).
        self._executed: list[ExecutedAction] = []
        # (decision step, accepted) of every consultation this episode.
        self._consultations: list[tuple[int, bool]] = []
        self._information: dict[str, _HostInformation] = {}
        self._history: dict[str, _ActionHistory] = {}
        # (action_type, name) -> target keys where it failed without changing anything (metric only).
        self._unproductive_failures: dict[tuple[str, str], set[str]] = {}

    # --- evidence ----------------------------------------------------------------------------------------

    def information_available(self, target_key: str, facts: VisibleHostFacts) -> tuple[bool, bool, bool]:
        """``(services, os, processes)`` revealed for this host. NASimEmu never
        clears a confirmed fact, so a non-empty known set also counts (e.g.
        the services and OS a successful exploit returns)."""
        info = self._information.get(target_key, _HostInformation())
        return (
            info.services or bool(facts.known_services),
            info.os or bool(facts.known_os),
            info.processes or bool(facts.known_processes),
        )

    def prerequisite_states(
        self, descriptor: ActionDescriptor, facts: VisibleHostFacts
    ) -> dict[str, PrerequisiteState]:
        """State of each prerequisite (``service``/``process``/``os``) an
        exploit/privesc names; empty for every other action type."""
        if descriptor.action_type not in _REQUIREMENT_ACTION_TYPES:
            return {}
        services_info, os_info, processes_info = self.information_available(facts.target_key, facts)
        states: dict[str, PrerequisiteState] = {}
        for kind, known, available in (
            ("service", facts.known_services, services_info),
            ("process", facts.known_processes, processes_info),
            ("os", facts.known_os, os_info),
        ):
            required = descriptor.parameters.get(kind)
            if not required:
                continue
            if required in known:
                states[kind] = PrerequisiteState.CONFIRMED
            elif available:
                states[kind] = PrerequisiteState.CONTRADICTED
            else:
                states[kind] = PrerequisiteState.UNKNOWN
        return states

    def evidence_matrix(
        self,
        descriptors: list[ActionDescriptor],
        facts_by_target: dict[str, VisibleHostFacts],
        state: EnvironmentState,
    ) -> Tensor:
        """``(len(descriptors), EVIDENCE_FEATURE_DIM)``, in descriptor order."""
        prerequisites = [
            self.prerequisite_states(d, facts_by_target[d.target_key]) if d.target_key in facts_by_target else {}
            for d in descriptors
        ]
        # Per target and prerequisite kind: (#unknown, #requiring) over its requirement actions.
        unresolved: dict[tuple[str, str], list[int]] = {}
        for d, states in zip(descriptors, prerequisites):
            for kind, prerequisite in states.items():
                counts = unresolved.setdefault((d.target_key, kind), [0, 0])
                counts[0] += prerequisite == PrerequisiteState.UNKNOWN
                counts[1] += 1

        rows = []
        for d, states in zip(descriptors, prerequisites):
            row = [0.0] * EVIDENCE_FEATURE_DIM
            facts = facts_by_target.get(d.target_key) if d.target_key else None
            if facts is not None:
                services_info, os_info, processes_info = self.information_available(d.target_key, facts)
                row[0], row[1], row[2] = float(services_info), float(os_info), float(processes_info)
                if states:
                    row[3] = float(states.get("service") == PrerequisiteState.CONTRADICTED)
                    row[4] = float(states.get("process") == PrerequisiteState.CONTRADICTED)
                    values = list(states.values())
                    row[5] = values.count(PrerequisiteState.CONFIRMED) / len(values)
                    row[6] = values.count(PrerequisiteState.UNKNOWN) / len(values)
                    row[7] = float(PrerequisiteState.CONTRADICTED in values)
                elif d.action_type == "subnet_scan":
                    subnet, _ = parse_host_target_key(d.target_key)
                    row[8] = float(subnet in state.successfully_scanned_subnets)
                elif d.action_type in _SCAN_INFORMATION:
                    row[8] = float({"service_scan": services_info, "os_scan": os_info,
                                    "process_scan": processes_info}[d.action_type])
                    kind = {"service_scan": "service", "os_scan": "os", "process_scan": "process"}[d.action_type]
                    unknown, requiring = unresolved.get((d.target_key, kind), (0, 0))
                    row[9] = unknown / requiring if requiring else 0.0
            rows.append(row)
        if not rows:
            return torch.zeros((0, EVIDENCE_FEATURE_DIM), dtype=torch.float32)
        return torch.tensor(rows, dtype=torch.float32)

    # --- information gap (policy.information_gain) -------------------------------------------------------

    def information_gap_matrix(
        self, descriptors: list[ActionDescriptor], facts_by_target: dict[str, VisibleHostFacts]
    ) -> Tensor:
        """``(len(descriptors), INFORMATION_GAP_FEATURE_DIM)``: the same host-level
        row for every action against a host (see the feature table above);
        computed from the visible prerequisites and this episode's own attempts."""
        per_host: dict[str, list[float]] = {}
        for d in descriptors:
            if d.target_key is None or d.target_key not in facts_by_target:
                continue
            states = self.prerequisite_states(d, facts_by_target[d.target_key])
            if not states:
                continue
            counts = per_host.setdefault(d.target_key, [0.0, 0.0, 0.0])
            history = self._history.get(d.action_id)
            if PrerequisiteState.UNKNOWN in states.values():
                counts[0] += 1
                if d.action_type == "exploit" and (history is None or history.attempts == 0):
                    counts[1] += 1
            elif all(state == PrerequisiteState.CONFIRMED for state in states.values()):
                failed_unproductively = history is not None and not history.last_productive and history.attempts > 0
                if not failed_unproductively:
                    counts[2] = 1.0
        rows = []
        for d in descriptors:
            counts = per_host.get(d.target_key) if d.target_key is not None else None
            if counts is None:
                rows.append([0.0] * INFORMATION_GAP_FEATURE_DIM)
            else:
                rows.append([min(counts[0], _GAP_COUNT_CAP) / _GAP_COUNT_CAP,
                             min(counts[1], _GAP_COUNT_CAP) / _GAP_COUNT_CAP, counts[2]])
        if not rows:
            return torch.zeros((0, INFORMATION_GAP_FEATURE_DIM), dtype=torch.float32)
        return torch.tensor(rows, dtype=torch.float32)

    # --- history -----------------------------------------------------------------------------------------

    def history_matrix(
        self, descriptors: list[ActionDescriptor], facts_by_target: dict[str, VisibleHostFacts], step: int
    ) -> Tensor:
        """``(len(descriptors), HISTORY_FEATURE_DIM)``; ``step`` is the
        current decision's episode step index."""
        rows = []
        for d in descriptors:
            row = [0.0] * HISTORY_FEATURE_DIM
            history = self._history.get(d.action_id)
            if history is not None and history.attempts > 0:
                changed, new_information = self._changes_since_last_attempt(history, facts_by_target.get(d.target_key))
                row[0] = 1.0
                row[1] = min(history.attempts, _COUNT_CAP) / _COUNT_CAP
                row[2] = min(history.unproductive_attempts, _COUNT_CAP) / _COUNT_CAP
                row[3] = float(history.last_succeeded)
                row[4] = float(history.last_productive)
                row[5] = 1.0 / max(step - history.last_step, 1)
                row[6] = float(changed)
                row[7] = float(new_information)
                if history.last_failure in _FAILURE_FEATURE_INDEX:
                    row[_FAILURE_FEATURE_INDEX[history.last_failure]] = 1.0
            rows.append(row)
        if not rows:
            return torch.zeros((0, HISTORY_FEATURE_DIM), dtype=torch.float32)
        return torch.tensor(rows, dtype=torch.float32)

    @staticmethod
    def _changes_since_last_attempt(
        history: _ActionHistory, facts_now: VisibleHostFacts | None
    ) -> tuple[bool, bool]:
        before = history.target_facts_after_last_attempt
        if before is None or facts_now is None:
            return facts_now != before, False
        changed = facts_now != before
        new_information = any(
            now > then for now, then in zip(_known_information(facts_now), _known_information(before))
        )
        return changed, new_information

    def selected_action_context(
        self,
        descriptor: ActionDescriptor,
        facts_by_target: dict[str, VisibleHostFacts],
        evidence_row: Tensor,
    ) -> SelectedActionContext:
        """Metric summary of the selected action, from the same pre-action
        memory and evidence row the policy was given."""
        facts = facts_by_target.get(descriptor.target_key) if descriptor.target_key else None
        states = self.prerequisite_states(descriptor, facts) if facts is not None else {}
        if not states:
            evidence_status = "not_applicable"
        elif PrerequisiteState.CONTRADICTED in states.values():
            evidence_status = PrerequisiteState.CONTRADICTED.value
        elif all(s == PrerequisiteState.CONFIRMED for s in states.values()):
            evidence_status = PrerequisiteState.CONFIRMED.value
        else:
            evidence_status = PrerequisiteState.UNKNOWN.value

        history = self._history.get(descriptor.action_id)
        attempted = history is not None and history.attempts > 0
        changed = self._changes_since_last_attempt(history, facts)[0] if attempted else None
        failed_elsewhere = None
        if descriptor.action_type in _REQUIREMENT_ACTION_TYPES:
            targets = self._unproductive_failures.get((descriptor.action_type, _action_name(descriptor)), set())
            failed_elsewhere = bool(targets - {descriptor.target_key})
        is_scan = descriptor.action_type in _SCAN_INFORMATION or descriptor.action_type == "subnet_scan"
        return SelectedActionContext(
            evidence_status=evidence_status,
            required_service_status=states["service"].value if "service" in states else None,
            service_information_available=bool(evidence_row[0]) if facts is not None else None,
            scan_information_available=bool(evidence_row[8]) if is_scan and facts is not None else None,
            prior_attempts=history.attempts if history is not None else 0,
            prior_unproductive_attempts=history.unproductive_attempts if history is not None else 0,
            last_attempt_productive=history.last_productive if attempted else None,
            target_changed_since_last_attempt=changed,
            failed_on_other_host=failed_elsewhere,
        )

    # --- update ------------------------------------------------------------------------------------------

    def record(
        self,
        descriptor: ActionDescriptor,
        step: int,
        facts_after: dict[str, VisibleHostFacts],
        outcome: ObservedActionOutcome,
    ) -> None:
        """Fold one completed non-FINISH action into the memory (after its
        transition -- the memory only ever holds past outcomes)."""
        if descriptor.is_finish or descriptor.target_key is None:
            return
        target = descriptor.target_key
        if outcome.succeeded and descriptor.action_type in _SCAN_INFORMATION:
            info = self._information.setdefault(target, _HostInformation())
            setattr(info, _SCAN_INFORMATION[descriptor.action_type], True)

        history = self._history.setdefault(descriptor.action_id, _ActionHistory())
        history.attempts += 1
        history.unproductive_attempts += not outcome.productive
        history.last_step = step
        history.last_succeeded = outcome.succeeded
        history.last_productive = outcome.productive
        history.last_failure = outcome.failure_category
        history.target_facts_after_last_attempt = facts_after.get(target)

        if descriptor.action_type in _REQUIREMENT_ACTION_TYPES and not outcome.succeeded and not outcome.productive:
            key = (descriptor.action_type, _action_name(descriptor))
            self._unproductive_failures.setdefault(key, set()).add(target)

    # --- executed-action log (Plan Maker history) --------------------------------------------------------

    def log_executed(
        self,
        descriptor: ActionDescriptor,
        step: int,
        facts_before: dict[str, VisibleHostFacts],
        facts_after: dict[str, VisibleHostFacts],
        state_before: EnvironmentState,
        state_after: EnvironmentState,
        outcome: ObservedActionOutcome,
        consulted: bool = False,
        advice_accepted: bool = False,
    ) -> None:
        """Append one completed non-FINISH action (after its transition)."""
        if descriptor.is_finish:
            return
        changes, scanned = observable_changes(
            facts_before, facts_after, state_before.successfully_scanned_subnets,
            state_after.successfully_scanned_subnets,
        )
        subnet = parse_host_target_key(descriptor.target_key)[0] if descriptor.target_key else None
        self._executed.append(ExecutedAction(
            step=step, action_id=descriptor.action_id, action_type=descriptor.action_type,
            target_key=descriptor.target_key, target_subnet=subnet, succeeded=outcome.succeeded,
            failure_category=outcome.failure_category, productive=outcome.productive, changes=changes,
            network_change_subnets=scanned, consulted=consulted, advice_accepted=advice_accepted,
        ))

    def record_consultation(self, step: int, accepted: bool) -> None:
        """A consultation at decision ``step`` (recorded after its response)."""
        self._consultations.append((step, accepted))

    def steps_since_progress(self, step: int) -> int:
        """Decisions since the latest action that changed the visible
        observation, or since the episode start (``step``) without one."""
        for action in reversed(self._executed):
            if action.productive:
                return step - action.step
        return step

    def query_context(self, step: int, facts_by_target: dict[str, VisibleHostFacts]) -> Tensor:
        """``c_t`` of the decision at ``step`` (see QUERY_CONTEXT_DIM): only
        actions and consultations before it, never the advice a query at
        ``step`` would return."""
        executed = self._executed
        recent = executed[-_RECENT_WINDOW:]
        trailing_failures = 0
        for action in reversed(executed):
            if action.succeeded:
                break
            trailing_failures += 1
        seen: set[str] = set()
        repeats = []
        for action in executed:
            repeats.append(action.action_id in seen)
            seen.add(action.action_id)
        uncompromised = [f for f in facts_by_target.values() if int(f.access) == 0]
        unknown_services = [
            f for f in uncompromised if not self.information_available(f.target_key, f)[0]
        ]
        consultations = self._consultations[-3:]
        advised = [a for a in executed if a.advice_accepted]
        same_subnet = (
            [a for a in executed if a.target_subnet == executed[-1].target_subnet][-_RECENT_WINDOW:] if executed else []
        )
        values = [
            min(self.steps_since_progress(step), 10) / 10,
            sum(not a.productive for a in recent) / len(recent) if recent else 0.0,
            min(trailing_failures, _RECENT_WINDOW) / _RECENT_WINDOW,
            sum(repeats[-_RECENT_WINDOW:]) / len(recent) if recent else 0.0,
            len(unknown_services) / len(uncompromised) if uncompromised else 0.0,
            sum(not accepted for _, accepted in consultations) / len(consultations) if consultations else 0.0,
            float(advised[-1].productive) if advised else 0.0,
            float(bool(advised)),
            min(step - self._consultations[-1][0], 10) / 10 if self._consultations else 1.0,
            sum(not a.productive for a in same_subnet) / len(same_subnet) if same_subnet else 0.0,
        ]
        return torch.tensor(values, dtype=torch.float32)

    @property
    def executed_actions(self) -> tuple[ExecutedAction, ...]:
        return tuple(self._executed)

    def recent_actions(
        self, consulted_subnet: int | None, max_actions: int, other_subnets: str = "summary"
    ) -> list[dict]:
        """The last ``max_actions`` executed actions, oldest first, as
        advisory-request entries scoped to ``consulted_subnet`` (see the
        module docstring). ``other_subnets``: ``summary`` lists actions
        outside the consulted subnet without their action, host or changes;
        ``omit`` drops them (the list may then be shorter)."""
        entries: list[dict] = []
        for action in self._executed[-max_actions:] if max_actions > 0 else []:
            in_scope = consulted_subnet is not None and action.target_subnet == consulted_subnet
            if not in_scope:
                if other_subnets == "omit":
                    continue
                entries.append({
                    "step": action.step, "scope": "other_subnet", "action_type": action.action_type,
                    "target_subnet": action.target_subnet, "success": action.succeeded,
                    "progress_detected": action.productive,
                })
                continue
            visible, hidden = [], 0
            network = iter(action.network_change_subnets)
            for host, description in action.changes:
                if host is None:
                    subnet = next(network)
                    in_subnet = subnet == consulted_subnet
                else:
                    in_subnet = parse_host_target_key(host)[0] == consulted_subnet
                if in_subnet:
                    visible.append(description if host is None else f"{host}: {description}")
                else:
                    hidden += 1
            entry = {
                "step": action.step, "scope": "consulted_subnet", "action_id": action.action_id,
                "action_type": action.action_type, "target_host": action.target_key,
                "target_subnet": action.target_subnet, "success": action.succeeded,
                "failure_category": action.failure_category.value, "visible_changes": visible,
                "progress_detected": action.productive,
            }
            if hidden:
                entry["other_subnet_changes"] = hidden
            entries.append(entry)
        return entries
