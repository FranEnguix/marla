"""Plan Maker prompt construction (spec section 9).

The model is only asked to produce the ``{action_id: score}`` mapping --
the surrounding advisory-response envelope (schema/run/request IDs, model
and knowledge versions, latency) is assembled deterministically by the
Plan Maker agent itself, never hallucinated by the LM.
"""

from __future__ import annotations

import json

from marla.knowledge.retriever import KnowledgeRule
from marla.messaging.schemas import (
    SUBNET_SCAN_COMPLETED_FIELD as SCAN_STATUS_FIELD,
    AdvisoryActionDescriptor,
    AdvisoryObjective,
    FinishRewardSpec,
)

# v2 ("-subnet-scoped"): subnet-scoped consultation changed prompt semantics
# (a subset of candidates, not the complete legal action space) -- see the
# template's CONSULTED SUBNET/GLOBAL PROGRESS/LOCAL VISIBLE OBSERVATION/
# CONSULTED CANDIDATE ACTIONS sections below.
# v3 ("-finish-reward"): the template stated the target-dependent FINISH reward.
# v4 ("-hierarchical-stop"): FINISH is no longer a consulted candidate -- the
# RL policy decides FINISH-vs-CONTINUE with its own stop head and consults only
# after CONTINUE, so the Plan Maker scores ordinary actions only; the FINISH
# reward is described for context. Part of the advisory-cache key, so
# responses cached under an earlier version are never reused.
PROMPT_VERSION = "nasimemu-plan-maker-v4-hierarchical-stop"
# Optional prompt sections append a suffix to the version of the prompt that
# contains them (prompt_version_for); a request without them gets exactly the
# PROMPT_VERSION prompt, byte for byte.
HISTORY_PROMPT_SUFFIX = "+history-v1"
DISCOURAGEMENT_PROMPT_SUFFIX = "+subnet-discouragement-v1"
SCAN_STATUS_PROMPT_SUFFIX = "+scan-status-v1"


def has_scan_status(observation: dict) -> bool:
    """Whether a scoped observation carries the consulted subnet's scan status."""
    return SCAN_STATUS_FIELD in observation


def prompt_version_for(
    recent_actions: list | None, request_subnet_discouragement: bool = False, subnet_scan_status: bool = False
) -> str:
    """The version tag of the prompt actually built for a request."""
    return (
        PROMPT_VERSION
        + (SCAN_STATUS_PROMPT_SUFFIX if subnet_scan_status else "")
        + (HISTORY_PROMPT_SUFFIX if recent_actions is not None else "")
        + (DISCOURAGEMENT_PROMPT_SUFFIX if request_subnet_discouragement else "")
    )


_SCAN_STATUS_SECTION = """

SUBNET RECONNAISSANCE STATUS (consulted subnet {subnet})
{status}
"subnet_scan_completed" is true when a subnet scan launched from this subnet
has already succeeded in this episode (even if it revealed nothing new), and
false when none has succeeded yet (never tried, or only failed attempts).
- A successful subnet scan is a completed reconnaissance operation: repeating
  it is usually unnecessary unless something relevant has changed since.
- An unscanned subnet is a possible information-gathering opportunity, but it
  does not necessarily lead to more sensitive targets.
- A scanned subnet is not necessarily exhausted: its hosts may still need
  service/OS/process scans, exploits or privilege escalation.
This is evidence, not a rule: choose by the observation and the candidate
actions below."""


def render_scan_status_section(observation: dict, consulted_subnet: int | None) -> str:
    if not has_scan_status(observation):
        return ""
    status = json.dumps({SCAN_STATUS_FIELD: observation[SCAN_STATUS_FIELD]})
    return _SCAN_STATUS_SECTION.format(subnet=consulted_subnet, status=status)


_DISCOURAGEMENT_SECTION = """

SUBNET DISCOURAGEMENT
Also say how strongly you DISCOURAGE continuing to act in the consulted
subnet {subnet} at all, as "subnet_discouragement" in [0,1]: 0 = keep working
here, 1 = this subnet looks unproductive right now, the agent should act
elsewhere in the network. It is a strength, not a calibrated probability, and
it only matters when actions in other subnets exist. So instead of a bare
mapping, return strict JSON of exactly this form, and no explanatory text:
{{"scores": {{<action ID>: <confidence>, ...}}, "subnet_discouragement": <value>}}"""


def render_discouragement_section(request_subnet_discouragement: bool, consulted_subnet: int | None) -> str:
    if not request_subnet_discouragement:
        return ""
    return _DISCOURAGEMENT_SECTION.format(subnet=consulted_subnet)


_HISTORY_SECTION = """

RECENT ACTIONS (the agent's own last {count} executed action(s), oldest first)
Observable outcomes only: "success", the observable "failure_category"
(none, connection_error, permission_error, stochastic = the action's random
success draw failed, unspecified = failed with no error flag), the
"visible_changes" it caused in the consulted subnet, and "progress_detected"
(the visible observation changed). "other_subnet" entries are actions
elsewhere in the network, summarized without details; "other_subnet_changes"
counts changes outside the consulted subnet.
{entries}
Use this history as evidence, not as a rule:
- An action that failed without changing anything, on a target where
  nothing new has been observed since, is unlikely to succeed if repeated
  unchanged -- but a stochastic failure with confirmed prerequisites, or
  new information about the target, can justify retrying it.
- A failure on one host says nothing about the same exploit on another
  host: judge every host by its own confirmed services/OS/processes.
- Do not recommend re-scanning information that is already visible or was
  just revealed.
- If the recent actions in this subnet show no observable progress, prefer
  alternatives that have not been tried yet."""


def render_history_section(recent_actions: list | None) -> str:
    if recent_actions is None:
        return ""
    entries = [
        entry.model_dump(mode="json", exclude_none=True) if hasattr(entry, "model_dump") else entry
        for entry in recent_actions
    ]
    lines = "\n".join(json.dumps(entry, sort_keys=False) for entry in entries) or "(no action executed yet)"
    return _HISTORY_SECTION.format(count=len(entries), entries=lines)

_TEMPLATE = """You are the MARLA Plan Maker. You provide advisory confidence scores for
a SUBSET of the currently legal NASimEmu actions. You do not execute actions.

The RL policy that ultimately chooses an action has a LARGER GLOBAL ACTION
SPACE than what is shown to you here -- {global_candidate_action_count} total
candidate action(s) exist right now across the whole visible network. This
consultation covers exactly ONE subnet, CONSULTED SUBNET {consulted_subnet}:
every action below targets a host in that one subnet. Actions targeting
other subnets exist for the policy but are deliberately NOT shown to you --
never invent or refer to an action ID that is not listed in CONSULTED
CANDIDATE ACTIONS below.

GOAL (always true for this task): gain root access on every host in the
network with "is_sensitive_target": true. GLOBAL PROGRESS below is visible
across the WHOLE network (not just the consulted subnet) and tells you
directly how much of that is already done.

Ending the episode ("finish") is NOT one of your candidates: the RL policy
has already decided to CONTINUE before consulting you, so recommend the best
next action toward the goal. For context, the policy's own finish decision
is rewarded as follows. {finish_reward_description}

NASIMEMU KNOWLEDGE
{retrieved_rules}

EXPERIMENT OBJECTIVE
{objective}

GLOBAL PROGRESS (whole visible network)
{global_progress}

LOCAL VISIBLE OBSERVATION (consulted subnet {consulted_subnet} only)
Per-host state below lists only *confirmed* facts: a service, process, or
OS name that is absent from a host's list has simply not been confirmed
yet, never confirmed absent. Hosts outside the consulted subnet are not
shown here.
{local_hosts}{scan_status_section}{history_section}

CONSULTED CANDIDATE ACTIONS
This is NOT the complete global action space -- only the consulted
subnet's actions. Each exploit/privilege-escalation action's
"parameters" give the specific service/os/process it requires on its
target -- cross-reference these against the target host's own
known_services/known_os/known_processes above before scoring it.
{candidate_actions}

Score every action by how much it helps reach the goal from the current
observation: prefer scanning a reachable host whose services, processes,
or OS are not yet confirmed; prefer an exploit or privilege-escalation
action whose required service/os/process is already confirmed present on
its target over one that isn't. Assign an independent confidence in the inclusive range [0,1] to
every supplied action ID, exactly once. Scores are not required to sum to
one. Do not add or omit action IDs, and do not invent or reference any
action ID not listed in CONSULTED CANDIDATE ACTIONS. Return strict JSON
mapping each action ID to its confidence score, and no explanatory text.{discouragement_section}"""


def describe_finish_reward(spec: FinishRewardSpec | None) -> str:
    """FINISH reward description rendered from the run's configuration; ``None``
    (callers that do not pass a spec) describes the defaults, labelled as such."""
    label = "With the configured reward"
    if spec is None:
        spec, label = FinishRewardSpec(), "With the default reward configuration"
    coefficient = spec.premature_finish_missing_fraction_coefficient
    all_missing = spec.premature_finish_base_reward + coefficient
    return (
        f"{label}, finishing pays {spec.successful_finish_reward:+g} if every sensitive target in the network "
        f"already has root access, and otherwise {spec.premature_finish_base_reward:+g} "
        f"{'-' if coefficient < 0 else '+'} {abs(coefficient):g} x (fraction of sensitive targets still lacking "
        f"root access), i.e. {all_missing:+g} if no sensitive target has root yet (user access does not count as "
        "root). Gaining root itself earns no finish reward."
    )


def build_prompt(
    retrieved_rules: list[KnowledgeRule],
    objective: AdvisoryObjective,
    observation: dict,
    candidate_actions: list[AdvisoryActionDescriptor],
    consulted_subnet: int | None,
    global_candidate_action_count: int,
    recent_actions: list | None = None,
    request_subnet_discouragement: bool = False,
) -> str:
    """``recent_actions``: the request's scoped action history (None: no
    history section at all). A ``subnet_scan_completed`` key in
    ``observation`` (``consultation.subnet_scan_status``) adds the
    SUBNET RECONNAISSANCE STATUS section; without it the prompt is the
    status-free one, byte for byte. ``request_subnet_discouragement``: also ask for
    a ``subnet_discouragement`` value, in the structured response form. ``observation`` is already the SCOPED ``{global_progress, local_hosts}``
    dict (see ``marla.environment.consultation_scope.build_scoped_observation``)
    -- this function only renders it, it never filters/scopes anything
    itself, so the SPADE path and DirectConsultant can never disagree
    about what the Plan Maker actually sees.
    """
    rules_text = "\n".join(f"- {rule.text}" for rule in retrieved_rules) or "(no specific rules retrieved)"
    objective_text = json.dumps({"type": objective.type, "description": objective.description})
    global_progress_text = json.dumps(observation["global_progress"])
    local_hosts_text = json.dumps(observation["local_hosts"])
    candidate_actions_text = json.dumps([action.model_dump() for action in candidate_actions])

    return _TEMPLATE.format(
        retrieved_rules=rules_text,
        objective=objective_text,
        global_progress=global_progress_text,
        local_hosts=local_hosts_text,
        candidate_actions=candidate_actions_text,
        consulted_subnet=consulted_subnet,
        global_candidate_action_count=global_candidate_action_count,
        finish_reward_description=describe_finish_reward(objective.finish_reward),
        scan_status_section=render_scan_status_section(observation, consulted_subnet),
        history_section=render_history_section(recent_actions),
        discouragement_section=render_discouragement_section(request_subnet_discouragement, consulted_subnet),
    )


def build_correction_prompt(
    original_prompt: str, reason: str, detail: str, legal_action_ids: list[str],
    request_subnet_discouragement: bool = False,
) -> str:
    # Ending on a bare JSON array of IDs invites a small model to echo that
    # array back verbatim instead of transforming it into a scored mapping
    # (observed in practice with Qwen2.5-0.5B-Instruct) -- an explicit
    # negative instruction plus a worked example, with the actual directive
    # last (not the array), corrects this far more reliably.
    example_id = legal_action_ids[0] if legal_action_ids else "example_action_id"
    example_mapping = json.dumps({example_id: 0.5})
    if request_subnet_discouragement:
        example = json.dumps({"scores": {example_id: 0.5}, "subnet_discouragement": 0.0})
        return (
            f"{original_prompt}\n\n"
            f"Your previous response was rejected: {reason} ({detail}).\n"
            f"These are the action IDs you must score, exactly, no more and no fewer: "
            f"{json.dumps(legal_action_ids)}.\n"
            "Respond with ONLY a JSON object with two keys: \"scores\", mapping each of those action IDs "
            "to a confidence score in [0,1], and \"subnet_discouragement\", a number in [0,1], for "
            f"example: {example}\n"
            "Do not return a JSON array of action IDs -- return the scored mapping."
        )
    return (
        f"{original_prompt}\n\n"
        f"Your previous response was rejected: {reason} ({detail}).\n"
        f"These are the action IDs you must score, exactly, no more and no fewer: "
        f"{json.dumps(legal_action_ids)}.\n"
        f"Respond with ONLY a JSON object mapping each of those action IDs to a confidence "
        f"score in [0,1], for example: {example_mapping}\n"
        "Do not return a JSON array of action IDs -- return the scored mapping."
    )
