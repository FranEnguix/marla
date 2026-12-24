"""Message envelope schema shared by every SPADE message MARLA sends.

Per spec section 10, every message carries this metadata regardless of
payload: ``performative``, ``message_type``, ``schema_version``, ``run_id``,
``conversation_id``, ``request_id``, ``sender_alias``, ``receiver_alias``.
Advisory request/response payload schemas (section 9) are added in
Milestone 6/7; this module covers the envelope plus the five lifecycle
message types that may travel directly between the RL Orchestrator and any
participant (section 4/5): ``READY_CHECK``, ``READY``, ``START_EXPERIMENT``,
``STOP_EXPERIMENT``, ``EXPERIMENT_FAILED``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from marla.config.models import (
    DEFAULT_PREMATURE_FINISH_BASE_REWARD,
    DEFAULT_PREMATURE_FINISH_MISSING_FRACTION_COEFFICIENT,
    DEFAULT_SUCCESSFUL_FINISH_REWARD,
    ObjectiveConfig,
)

# 1.1: AdvisoryRequestPayload legal_actions -> candidate_actions, + consulted_subnet/global_candidate_action_count
# (subnet-scoped consultation). 1.2: AdvisoryObjective.finish_reward (resolved FINISH-reward settings for the prompt).
# 1.3: FinishRewardSpec reduced to the two per-target coefficients; candidate_actions never include FINISH.
# 1.4: AdvisoryResponsePayload.reasoning_tokens (thinking-mode Plan Makers).
# 1.5: AdvisoryRequestPayload.recent_actions (the agent's recent executed actions; None = not sent).
# 1.6: AdvisoryRequestPayload.request_subnet_discouragement / AdvisoryResponsePayload.subnet_discouragement.
# 1.7: optional observation.subnet_scan_completed (strict bool; consultation.subnet_scan_status).
# 1.8: optional AdvisoryResponsePayload.kv_cache_path / kv_cache_capacity_tokens / context_required_tokens.
MESSAGE_SCHEMA_VERSION = "1.8"

# Optional field of the scoped observation (see build_scoped_observation).
SUBNET_SCAN_COMPLETED_FIELD = "subnet_scan_completed"


def validate_scoped_observation(observation: dict[str, Any]) -> dict[str, Any]:
    """Strict check of the optional ``subnet_scan_completed`` field: a JSON
    boolean when present (never 0/1 or a string). The rest of the scoped
    observation is free-form, as before."""
    if SUBNET_SCAN_COMPLETED_FIELD in observation and not isinstance(observation[SUBNET_SCAN_COMPLETED_FIELD], bool):
        raise ValueError(
            f"observation.{SUBNET_SCAN_COMPLETED_FIELD} must be a boolean, "
            f"got {type(observation[SUBNET_SCAN_COMPLETED_FIELD]).__name__}"
        )
    return observation


class MessageType(str, Enum):
    READY_CHECK = "READY_CHECK"
    READY = "READY"
    START_EXPERIMENT = "START_EXPERIMENT"
    STOP_EXPERIMENT = "STOP_EXPERIMENT"
    EXPERIMENT_FAILED = "EXPERIMENT_FAILED"
    ADVISORY_REQUEST = "ADVISORY_REQUEST"
    ADVISORY_RESPONSE = "ADVISORY_RESPONSE"
    CORRECTION_REQUEST = "CORRECTION_REQUEST"


# Lifecycle messages travel directly RL Orchestrator <-> participant;
# advisory messages must always be routed through the Gatekeeper (Milestone 6).
LIFECYCLE_MESSAGE_TYPES = frozenset(
    {
        MessageType.READY_CHECK,
        MessageType.READY,
        MessageType.START_EXPERIMENT,
        MessageType.STOP_EXPERIMENT,
        MessageType.EXPERIMENT_FAILED,
    }
)


@dataclass(frozen=True)
class MessageMetadata:
    """The envelope fields required on every MARLA SPADE message.

    ``message_id`` is deliberately NOT something callers set when
    constructing this object to pass into ``build_message()`` -- it always
    defaults to ``""`` there, since ``build_message()`` mints a fresh one
    itself for every call (see ``marla.messaging.builders`` and
    ``marla.messaging.telemetry``'s module docstring for why: it is the
    correlation key between a message's "sent" and "handled" telemetry
    events, including across retries that reuse the same ``request_id``).
    It is only ever meaningful on the ``MessageMetadata`` returned by
    ``parse_metadata()`` for an actually-received message, where it carries
    the real value the sender generated.
    """

    performative: str
    message_type: MessageType
    schema_version: str
    run_id: str
    conversation_id: str
    request_id: str
    sender_alias: str
    receiver_alias: str
    message_id: str = ""


class MessageValidationError(Exception):
    """Raised when a received message's envelope is missing or malformed."""


# --- Advisory request/response payloads (spec section 9) -------------------


class FinishRewardSpec(BaseModel):
    """The run's resolved FINISH-reward settings (``ObjectiveConfig`` fields), sent to the Plan
    Maker so its prompt describes the reward actually in force -- never a hardcoded default."""

    model_config = ConfigDict(extra="forbid")

    successful_finish_reward: float = DEFAULT_SUCCESSFUL_FINISH_REWARD
    premature_finish_base_reward: float = DEFAULT_PREMATURE_FINISH_BASE_REWARD
    premature_finish_missing_fraction_coefficient: float = DEFAULT_PREMATURE_FINISH_MISSING_FRACTION_COEFFICIENT


class AdvisoryObjective(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    description: str
    # None only for callers predating this field; the prompt then states the defaults as such.
    finish_reward: FinishRewardSpec | None = None

    @classmethod
    def from_config(cls, objective: ObjectiveConfig) -> "AdvisoryObjective":
        return cls(
            type=objective.type,
            description=objective.description,
            finish_reward=FinishRewardSpec(
                successful_finish_reward=objective.successful_finish_reward,
                premature_finish_base_reward=objective.premature_finish_base_reward,
                premature_finish_missing_fraction_coefficient=objective.premature_finish_missing_fraction_coefficient,
            ),
        )


class AdvisoryActionDescriptor(BaseModel):
    """The Plan Maker's view of a legal action: public fields only."""

    model_config = ConfigDict(extra="forbid")

    action_id: str
    type: str
    target: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)


class AdvisoryActionHistoryEntry(BaseModel):
    """One executed action in an advisory request's ``recent_actions``
    (see ``EpisodeActionMemory.recent_actions``). ``consulted_subnet``
    entries carry the action, its target and observable outcome;
    ``other_subnet`` entries are summaries only."""

    model_config = ConfigDict(extra="forbid")

    step: int
    scope: Literal["consulted_subnet", "other_subnet"]
    action_type: str
    target_subnet: int | None = None
    success: bool
    progress_detected: bool
    action_id: str | None = None
    target_host: str | None = None
    failure_category: str | None = None
    visible_changes: list[str] | None = None
    other_subnet_changes: int | None = None


class AdvisoryRequestPayload(BaseModel):
    """Subnet-scoped consultation (schema 1.1+): ``candidate_actions`` is the
    CONSULTED subset only (one subnet's ordinary actions; never FINISH, which the policy
    decides with its own stop head before consulting), never the
    full global candidate set -- renamed from ``legal_actions`` because that
    name implied completeness this payload no longer has. ``consulted_subnet``/
    ``global_candidate_action_count`` are accounting-only fields for the
    Plan Maker's prompt and MARLA's own metrics; they are never used to
    reconstruct or validate the global action set, which this payload does
    not carry at all (sending it would defeat the whole point of scoping).
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    run_id: str
    request_id: str
    episode_id: int
    step: int
    source_observation_id: str
    objective: AdvisoryObjective
    observation: dict[str, Any]
    candidate_actions: list[AdvisoryActionDescriptor]
    consulted_subnet: int | None = None
    global_candidate_action_count: int
    # The agent's recent executed actions (schema 1.5); None when
    # consultation.action_history is disabled -- the prompt is then exactly
    # the history-free one.
    recent_actions: list[AdvisoryActionHistoryEntry] | None = None
    # Ask the Plan Maker for a subnet_discouragement value (schema 1.6); the
    # Gatekeeper then requires one, and rejects one that was not asked for.
    request_subnet_discouragement: bool = False

    @field_validator("observation")
    @classmethod
    def _scan_status_is_strict_bool(cls, value: dict[str, Any]) -> dict[str, Any]:
        # schema 1.7: the Gatekeeper and the Plan Maker both validate requests with this model
        return validate_scoped_observation(value)


class AdvisoryResponsePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str
    run_id: str
    request_id: str
    scores: dict[str, float]
    model_version: str
    prompt_version: str
    knowledge_version: str
    inference_latency_ms: float
    retrieved_rule_ids: list[str] = Field(default_factory=list)
    # Token accounting (research/aamas2027) -- None for a backend that
    # can't report them (e.g. the not-yet-implemented remote backend).
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    # Thinking mode only: generated tokens spent on reasoning (included in output_tokens).
    reasoning_tokens: int | None = None
    # KV-cache diagnostics of the generating backend (schema 1.8; None for a
    # backend without them): "static" | "dynamic_fallback" | "dynamic", the
    # configured static capacity, and input + reserved output tokens.
    kv_cache_path: Literal["static", "dynamic_fallback", "dynamic"] | None = None
    kv_cache_capacity_tokens: int | None = None
    context_required_tokens: int | None = None
    # Strength in [0, 1] with which the Plan Maker discourages continuing in
    # the consulted subnet (not a calibrated probability); present exactly
    # when the request asked for it.
    subnet_discouragement: float | None = None

    @field_validator("subnet_discouragement", mode="before")
    @classmethod
    def _discouragement_in_unit_interval(cls, value):
        if value is None:
            return value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"subnet_discouragement must be numeric, got {type(value).__name__}")
        if not (0.0 <= float(value) <= 1.0):
            raise ValueError(f"subnet_discouragement out of [0,1]: {value}")
        return float(value)

    @field_validator("scores")
    @classmethod
    def _scores_in_unit_interval(cls, value: dict[str, float]) -> dict[str, float]:
        for action_id, score in value.items():
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError(f"score for {action_id!r} must be numeric, got {type(score).__name__}")
            if not (0.0 <= float(score) <= 1.0):
                raise ValueError(f"score for {action_id!r} out of [0,1]: {score}")
        return value
