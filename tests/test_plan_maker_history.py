"""Plan Maker action history (consultation.action_history): the executed-action
log of EpisodeActionMemory, its subnet-scoped rendering, the advisory request
schema, prompt, cache key, and the collector that sends it."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import torch
from nasimemu.nasim.envs.utils import AccessLevel
from pydantic import ValidationError

from marla.config.loader import config_hash, load_config, parse_config
from marla.config.models import ConsultationConfig
from marla.environment.action_context import (
    EpisodeActionMemory,
    FailureCategory,
    ObservedActionOutcome,
    observable_changes,
)
from marla.environment.actions import ActionDescriptor
from marla.environment.nasimemu_adapter import EnvironmentState, NasimEmuAdapter
from marla.environment.visible_facts import VisibleHostFacts
from marla.evaluation.advisory_cache import compute_cache_key
from marla.evaluation.direct_consult import DirectConsultant
from marla.evaluation.overrides import ALWAYS_QUERY
from marla.knowledge.retriever import KnowledgeBase
from marla.learning.recurrent_policy import RecurrentPolicy
from marla.learning.rollout import ConsultationOptions, ConsultationResult, RolloutCollector
from marla.messaging.schemas import (
    MESSAGE_SCHEMA_VERSION,
    AdvisoryActionDescriptor,
    AdvisoryObjective,
    AdvisoryRequestPayload,
)
from marla.models.plan_maker_backend import BackendResponse
from marla.models.prompt import PROMPT_VERSION, build_prompt, prompt_version_for

REPO = Path(__file__).resolve().parents[1]
ONE_TARGET = str(REPO / "tests/data/scenarios/sm_entry_dmz_one_target.v2.yaml")
MULTI_SUBNET = str(REPO / "src/marla/scenarios/diagnostic/evidence_c_multi_target.v2.yaml")
OBJECTIVE = AdvisoryObjective(type="capture_target", description="test objective")
SCOPED_OBSERVATION = {
    "global_progress": {"visible_sensitive_targets_total": 0, "selected_subnet": 1},
    "local_hosts": [],
}


def facts(key: str, access=AccessLevel.NONE, services=(), os_=(), value=0.0, reachable=True) -> VisibleHostFacts:
    return VisibleHostFacts(
        target_key=key, reachable=reachable, compromised=access != AccessLevel.NONE, access=access,
        known_os=frozenset(os_), known_services=frozenset(services), known_processes=frozenset(), value=value,
    )


def state(scanned=()) -> EnvironmentState:
    return EnvironmentState(
        raw_observation=None, host_rows=None, host_addresses=[], successfully_scanned_subnets=frozenset(scanned)
    )


def exploit(host: str, name: str) -> ActionDescriptor:
    return ActionDescriptor(
        action_id=f"exploit:{host}:{name}", action_type="exploit", target_key=host, parameters={"service": name}
    )


FAILED = ObservedActionOutcome(False, False, FailureCategory.UNSPECIFIED)
STOCHASTIC = ObservedActionOutcome(False, False, FailureCategory.STOCHASTIC)
SUCCESS = ObservedActionOutcome(True, True, FailureCategory.NONE)


def log(memory, action, step, before, after, outcome, scanned_before=(), scanned_after=()):
    memory.log_executed(action, step, before, after, state(scanned_before), state(scanned_after), outcome)


# --- executed-action log -----------------------------------------------------------------------------


def test_history_is_chronological_bounded_and_reset_per_episode():
    memory = EpisodeActionMemory()
    host = {"host-1-0": facts("host-1-0")}
    for step in range(6):
        log(memory, exploit("host-1-0", f"e_{step}"), step, host, host, FAILED)
    entries = memory.recent_actions(1, max_actions=4)
    assert [e["step"] for e in entries] == [2, 3, 4, 5]
    assert [e["action_id"] for e in entries] == [f"exploit:host-1-0:e_{s}" for s in (2, 3, 4, 5)]
    assert len(memory.recent_actions(1, max_actions=12)) == 6
    memory.reset()
    assert memory.recent_actions(1, max_actions=12) == []


def test_finish_is_never_logged():
    memory = EpisodeActionMemory()
    finish = ActionDescriptor(action_id="finish", action_type="finish", target_key=None, is_finish=True)
    log(memory, finish, 0, {}, {}, FAILED)
    assert memory.executed_actions == ()


def test_failed_exploits_on_different_hosts_stay_distinct():
    memory = EpisodeActionMemory()
    hosts = {"host-1-0": facts("host-1-0"), "host-1-1": facts("host-1-1")}
    log(memory, exploit("host-1-0", "e_drupal"), 0, hosts, hosts, FAILED)
    log(memory, exploit("host-1-1", "e_drupal"), 1, hosts, hosts, STOCHASTIC)
    first, second = memory.recent_actions(1, 12)
    assert (first["target_host"], first["failure_category"]) == ("host-1-0", "unspecified")
    assert (second["target_host"], second["failure_category"]) == ("host-1-1", "stochastic")
    assert first["action_id"] != second["action_id"]


def test_visible_changes_are_derived_from_observations_only():
    before = {"host-1-0": facts("host-1-0")}
    after = {
        "host-1-0": facts("host-1-0", AccessLevel.ROOT, services=("ssh", "http"), os_=("linux",), value=10.0),
        "host-1-1": facts("host-1-1"),
        "host-2-0": facts("host-2-0"),
    }
    changes, scans = observable_changes(before, after, frozenset(), frozenset({1, 2}))
    descriptions = [d for _, d in changes]
    assert "access none -> root" in descriptions
    assert "services confirmed: http, ssh" in descriptions
    assert "os confirmed: linux" in descriptions
    assert "identified as sensitive target" in descriptions
    assert ("host-1-1", "host discovered") in changes
    assert scans == (1, 2)


def test_changes_and_actions_outside_the_consulted_subnet_are_not_named():
    memory = EpisodeActionMemory()
    before = {"host-1-0": facts("host-1-0", AccessLevel.USER)}
    after = {**before, "host-1-1": facts("host-1-1"), "host-2-0": facts("host-2-0"), "host-2-1": facts("host-2-1")}
    scan = ActionDescriptor(action_id="subnet_scan:host-1-0", action_type="subnet_scan", target_key="host-1-0")
    log(memory, scan, 0, before, after, SUCCESS, scanned_after=(1,))
    log(memory, exploit("host-2-0", "e_ftp"), 1, after, after, FAILED)
    in_subnet, elsewhere = memory.recent_actions(1, 12)
    assert in_subnet["scope"] == "consulted_subnet"
    assert in_subnet["visible_changes"] == ["host-1-1: host discovered", "subnet 1 scan completed"]
    assert in_subnet["other_subnet_changes"] == 2  # host-2-0, host-2-1 counted, never named
    assert "host-2" not in json.dumps(in_subnet)
    assert elsewhere == {
        "step": 1, "scope": "other_subnet", "action_type": "exploit", "target_subnet": 2, "success": False,
        "progress_detected": False,
    }
    assert memory.recent_actions(1, 12, other_subnets="omit") == [in_subnet]
    # seen from subnet 2, the exploit is in scope and the subnet scan is not
    _, own = memory.recent_actions(2, 12)
    assert own["action_id"] == "exploit:host-2-0:e_ftp"


def test_history_entries_validate_against_the_request_schema():
    memory = EpisodeActionMemory()
    host = {"host-1-0": facts("host-1-0")}
    log(memory, exploit("host-1-0", "e_x"), 0, host, host, FAILED)
    log(memory, exploit("host-2-0", "e_x"), 1, host, host, FAILED)
    payload = AdvisoryRequestPayload(
        schema_version=MESSAGE_SCHEMA_VERSION, run_id="r", request_id="q", episode_id=1, step=2,
        source_observation_id="o", objective=OBJECTIVE, observation=SCOPED_OBSERVATION, candidate_actions=[],
        global_candidate_action_count=0, recent_actions=memory.recent_actions(1, 12),
    )
    assert [e.scope for e in payload.recent_actions] == ["consulted_subnet", "other_subnet"]
    with pytest.raises(ValidationError):
        AdvisoryRequestPayload.model_validate({**payload.model_dump(), "recent_actions": [{"step": 0, "hidden": 1}]})


# --- prompt and cache key ----------------------------------------------------------------------------

ACTIONS = [AdvisoryActionDescriptor(action_id="exploit:host-1-0:e_x", type="exploit", target="host-1-0")]


def _prompt(recent_actions=None) -> str:
    return build_prompt([], OBJECTIVE, SCOPED_OBSERVATION, ACTIONS, 1, 3, recent_actions=recent_actions)


def test_history_free_prompt_is_unchanged():
    assert prompt_version_for(None) == PROMPT_VERSION
    plain = _prompt()
    assert "RECENT ACTIONS" not in plain
    assert plain == build_prompt([], OBJECTIVE, SCOPED_OBSERVATION, ACTIONS, 1, 3)


def test_history_prompt_lists_entries_and_explains_how_to_use_them():
    entry = {"step": 0, "scope": "consulted_subnet", "action_id": "exploit:host-1-0:e_x", "action_type": "exploit",
             "target_host": "host-1-0", "target_subnet": 1, "success": False, "failure_category": "unspecified",
             "visible_changes": [], "progress_detected": False}
    prompt = _prompt([entry])
    assert prompt_version_for([entry]) == PROMPT_VERSION + "+history-v1"
    assert "RECENT ACTIONS (the agent's own last 1 executed action(s), oldest first)" in prompt
    assert json.dumps(entry) in prompt
    assert "says nothing about the same exploit on another" in prompt
    assert "stochastic failure with confirmed prerequisites" in prompt
    # context first: the history sits between the observation and the candidate list, so the
    # candidates stay directly before the scoring instruction
    assert prompt.index("LOCAL VISIBLE OBSERVATION") < prompt.index("RECENT ACTIONS")
    assert prompt.index("RECENT ACTIONS") < prompt.index("CONSULTED CANDIDATE ACTIONS\nThis is NOT")
    assert "(no action executed yet)" in _prompt([])


def test_cache_key_distinguishes_histories_and_keeps_the_history_free_key():
    base = dict(observation=SCOPED_OBSERVATION, legal_action_ids=["a"], model_name="m", model_revision="m",
                prompt_version="p", knowledge_version="k")
    first = [{"step": 0, "scope": "other_subnet", "action_type": "exploit", "success": False,
              "progress_detected": False}]
    second = [{**first[0], "step": 1}]
    assert compute_cache_key(**base) == compute_cache_key(**base, recent_actions=None)
    assert compute_cache_key(**base, recent_actions=[]) != compute_cache_key(**base)
    assert compute_cache_key(**base, recent_actions=first) != compute_cache_key(**base, recent_actions=second)
    assert compute_cache_key(**base, recent_actions=first + second) != compute_cache_key(
        **base, recent_actions=second + first
    )  # order matters
    assert compute_cache_key(**base, recent_actions=first) == compute_cache_key(**base, recent_actions=list(first))


class _RecordingBackend:
    def __init__(self, text: str):
        self.text = text
        self.prompts: list[str] = []

    async def generate(self, prompt, legal_action_ids):
        self.prompts.append(prompt)
        return BackendResponse(raw_text=self.text, latency_ms=1.0)


def test_spade_payload_and_direct_consultation_build_the_same_prompt():
    memory = EpisodeActionMemory()
    host = {"host-1-0": facts("host-1-0")}
    log(memory, exploit("host-1-0", "e_x"), 0, host, host, FAILED)
    history = memory.recent_actions(1, 12)
    legal = [exploit("host-1-0", "e_x")]
    # SPADE path: the orchestrator's payload, serialized, parsed by the Plan Maker agent.
    payload = AdvisoryRequestPayload(
        schema_version=MESSAGE_SCHEMA_VERSION, run_id="r", request_id="q", episode_id=1, step=1,
        source_observation_id="o", objective=OBJECTIVE, observation=SCOPED_OBSERVATION,
        candidate_actions=[AdvisoryActionDescriptor(action_id=a.action_id, type=a.action_type, target=a.target_key,
                                                    parameters=a.parameters) for a in legal],
        consulted_subnet=1, global_candidate_action_count=1, recent_actions=history,
    )
    received = AdvisoryRequestPayload.model_validate(json.loads(json.dumps(payload.model_dump())))
    spade_prompt = build_prompt([], received.objective, received.observation, received.candidate_actions,
                                received.consulted_subnet, received.global_candidate_action_count,
                                recent_actions=received.recent_actions)
    # Evaluation path.
    backend = _RecordingBackend('{"exploit:host-1-0:e_x": 0.5}')
    consultant = DirectConsultant(backend, KnowledgeBase(version="k", rules=()), "m", OBJECTIVE, "r", 0)
    result = asyncio.run(consultant(legal, 1, 1, "o", SCOPED_OBSERVATION, 1, 1, recent_actions=history))
    assert result.status == "accepted"
    assert backend.prompts == [spade_prompt]


# --- configuration -----------------------------------------------------------------------------------


def test_history_config_defaults_and_validation():
    assert ConsultationConfig(mode="disabled").action_history.enabled is False
    learned = ConsultationConfig(mode="learned", max_schema_revisions=1, action_history={"enabled": True})
    assert learned.action_history.max_actions == 12 and learned.action_history.other_subnets == "summary"
    with pytest.raises(ValidationError):
        ConsultationConfig(mode="disabled", action_history={"enabled": True})
    with pytest.raises(ValidationError):
        ConsultationConfig(mode="learned", max_schema_revisions=1, action_history={"max_actions": 0})
    options = ConsultationOptions.from_config(learned)
    assert options.history_max_actions == 12
    assert ConsultationOptions.from_config(ConsultationConfig(mode="disabled")).history_max_actions is None


def test_disabled_history_block_keeps_the_config_hash():
    raw = load_config(REPO / "examples/assisted.yaml").model_dump(mode="json")
    without = {**raw, "consultation": {k: v for k, v in raw["consultation"].items() if k != "action_history"}}
    disabled = {**raw, "consultation": {**raw["consultation"], "action_history": {"enabled": False}}}
    enabled = {**raw, "consultation": {**raw["consultation"], "action_history": {"enabled": True}}}
    assert config_hash(parse_config(without)) == config_hash(parse_config(disabled))
    assert config_hash(parse_config(enabled)) != config_hash(parse_config(disabled))


# --- collection --------------------------------------------------------------------------------------


def _collector(scenario, seed, captured, options, max_steps=12, deterministic=False):
    config = load_config(REPO / "examples/assisted.yaml")
    torch.manual_seed(seed)
    policy = RecurrentPolicy(config.policy, consultation_enabled=True)

    async def consult_fn(legal_actions, episode_id, step, source_observation_id, observation, consulted_subnet,
                         global_candidate_action_count, **context):
        captured.append((episode_id, step, consulted_subnet, context))
        return ConsultationResult(status="schema_rejected", scores=None, request_id=f"q{len(captured)}")

    return RolloutCollector(
        NasimEmuAdapter(scenario, max_steps), policy, run_id="r", base_seed=seed, consultation_enabled=True,
        consultation_cost=0.1, consult_fn=consult_fn, overrides=ALWAYS_QUERY, consultation_options=options,
        deterministic=deterministic,
    )


def test_without_history_no_context_is_sent():
    captured = []
    asyncio.run(_collector(ONE_TARGET, 3, captured, None).collect(20))
    assert captured and all(context == {} for *_, context in captured)


@pytest.mark.parametrize("scenario", [ONE_TARGET, MULTI_SUBNET])
def test_collector_sends_only_past_actions_of_its_own_episode(scenario):
    captured = []
    collector = _collector(scenario, 5, captured, ConsultationOptions(history_max_actions=4))
    records, _ = asyncio.run(collector.collect(60))
    by_step = {(r.episode_id, r.environment_step): r for r in records}
    assert len(captured) == sum(r.sampled_query for r in records)
    for episode_id, step, subnet, context in captured:
        history = context["recent_actions"]
        record = by_step[(episode_id, step)]
        assert record.plan_maker_history_length == len(history) <= 4
        executed = [
            by_step[(episode_id, s)] for s in range(step) if not by_step[(episode_id, s)].stop_selected
        ][-4:]
        assert [e["step"] for e in history] == [r.environment_step for r in executed]  # past, in order
        for entry, past in zip(history, executed):
            descriptor = past.legal_action_descriptors[past.selected_action_index]
            assert entry["action_type"] == descriptor.action_type
            assert entry["success"] == past.observed_outcome.succeeded
            assert entry["progress_detected"] == past.observed_outcome.productive
            if entry["scope"] == "consulted_subnet":
                assert entry["action_id"] == descriptor.action_id and entry["target_subnet"] == subnet
            else:
                assert "action_id" not in entry and entry["target_subnet"] != subnet


def test_streams_keep_separate_histories():
    # Greedy collectors, so interleaving cannot change their actions through a shared RNG.
    first = []
    options = ConsultationOptions(history_max_actions=12)
    asyncio.run(_collector(ONE_TARGET, 7, first, options, deterministic=True).collect(15))
    first_again = []
    collector = _collector(ONE_TARGET, 7, first_again, options, deterministic=True)
    other = _collector(ONE_TARGET, 8, [], options, deterministic=True)
    for _ in range(3):  # interleave two streams; neither may see the other's actions
        asyncio.run(collector.collect(5))
        asyncio.run(other.collect(5))
    assert [c[3] for c in first_again] == [c[3] for c in first]
