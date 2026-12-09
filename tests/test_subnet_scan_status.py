"""consultation.subnet_scan_status: the consulted subnet's reconnaissance status in the Plan Maker's
scoped observation (``subnet_scan_completed``), read from the same per-episode tracker as the stop
head's exploration features."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from marla.config.loader import config_hash, load_config, parse_config
from marla.config.models import ConsultationConfig
from marla.environment.actions import parse_host_target_key
from marla.environment.consultation_scope import build_scoped_observation
from marla.environment.nasimemu_adapter import NasimEmuAdapter
from marla.environment.observation_summary import build_observation_summary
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
from marla.scenarios import diagnostic_scenario_path

REPO = Path(__file__).resolve().parents[1]
MICRO_D = str(diagnostic_scenario_path("micro_d_exploration_frontier.v2.yaml"))
MULTI = str(diagnostic_scenario_path("evidence_c_multi_target.v2.yaml"))
OBJECTIVE = AdvisoryObjective(type="capture_target", description="test objective")
ACTIONS = [AdvisoryActionDescriptor(action_id="exploit:host-1-0:e_x", type="exploit", target="host-1-0")]
SCOPED = {"global_progress": {"visible_sensitive_targets_total": 0, "selected_subnet": 1}, "local_hosts": []}


def _summary(known, scanned):
    return {
        "sensitive_hosts_total": 0, "sensitive_hosts_with_root_access": 0, "hosts": [],
        "network_exploration": {"known_subnets": sorted(known), "successfully_scanned_subnets": sorted(scanned),
                                "known_unscanned_subnets": sorted(set(known) - set(scanned))},
    }


# --- the field ---------------------------------------------------------------------------------------


def test_disabled_scoped_observation_is_unchanged():
    summary = _summary({1, 2}, {1})
    assert set(build_scoped_observation(summary, 1)) == {"global_progress", "local_hosts"}
    assert build_scoped_observation(summary, 1, include_scan_status=False) == build_scoped_observation(summary, 1)


@pytest.mark.parametrize("subnet, expected", [(1, True), (2, False), (None, False)])
def test_status_is_membership_of_the_consulted_subnet_in_the_tracker(subnet, expected):
    scoped = build_scoped_observation(_summary({1, 2}, {1}), subnet, include_scan_status=True)
    assert scoped["subnet_scan_completed"] is expected
    assert scoped["global_progress"] == build_scoped_observation(_summary({1, 2}, {1}), subnet)["global_progress"]


def _act(adapter, state, action_type, target_key, suffix=""):
    action = next(a for a in adapter.legal_actions(state)
                  if a.action_type == action_type and a.target_key == target_key and a.action_id.endswith(suffix))
    return adapter.step(action)


def _status(state, subnet):
    return build_scoped_observation(build_observation_summary(state), subnet, include_scan_status=True)[
        "subnet_scan_completed"
    ]


def test_status_on_real_transitions_failed_successful_repeated_new_subnet_and_reset():
    adapter = NasimEmuAdapter(scenario=MICRO_D, max_episode_steps=30)
    state = adapter.reset(seed=1)
    entry = f"host-{state.host_addresses[0][0]}-{state.host_addresses[0][1]}"
    subnet = parse_host_target_key(entry)[0]
    assert _status(state, subnet) is False  # no scan yet

    failed = _act(adapter, state, "subnet_scan", entry)
    assert failed.info.get("success") is False
    assert _status(failed.state, subnet) is False  # a failed scan is not a completed one

    user = _act(adapter, failed.state, "exploit", entry, ":e_linux_user").state
    scanned = _act(adapter, user, "subnet_scan", entry)
    assert scanned.info.get("success") is True
    assert _status(scanned.state, subnet) is True
    discovered = set(build_observation_summary(scanned.state)["network_exploration"]["known_subnets"]) - {subnet}
    assert discovered and all(_status(scanned.state, s) is False for s in discovered)  # new subnet: not scanned

    again = _act(adapter, scanned.state, "subnet_scan", entry)  # succeeds, reveals nothing new
    assert again.info.get("success") is True
    assert _status(again.state, subnet) is True
    assert _status(adapter.reset(seed=1), subnet) is False  # episode-local


def test_successful_scan_that_reveals_nothing_counts():
    # The tracker records NASimEmu's success flag, not whether something was discovered: the scoped
    # observation of a subnet in successfully_scanned_subnets is completed even if known_subnets is
    # unchanged (it is {1} here).
    assert build_scoped_observation(_summary({1}, {1}), 1, include_scan_status=True)["subnet_scan_completed"] is True


# --- prompt, cache and schema ------------------------------------------------------------------------


def _prompt(observation, **kwargs) -> str:
    return build_prompt([], OBJECTIVE, observation, ACTIONS, 1, 3, **kwargs)


def test_status_free_prompt_and_version_are_unchanged():
    assert prompt_version_for(None) == PROMPT_VERSION
    assert "RECONNAISSANCE STATUS" not in _prompt(SCOPED)


@pytest.mark.parametrize("completed", [False, True])
def test_status_prompt_renders_the_field_and_explains_it(completed):
    prompt = _prompt({**SCOPED, "subnet_scan_completed": completed})
    assert prompt_version_for(None, False, True) == PROMPT_VERSION + "+scan-status-v1"
    assert "SUBNET RECONNAISSANCE STATUS (consulted subnet 1)\n" + json.dumps({"subnet_scan_completed": completed}) \
        in prompt
    for phrase in ("completed reconnaissance operation", "does not necessarily lead to more sensitive targets",
                   "not necessarily exhausted", "This is evidence, not a rule"):
        assert phrase in prompt
    assert prompt.index("LOCAL VISIBLE OBSERVATION") < prompt.index("SUBNET RECONNAISSANCE STATUS")
    assert prompt.index("SUBNET RECONNAISSANCE STATUS") < prompt.index("CONSULTED CANDIDATE ACTIONS\nThis is NOT")
    assert "RECENT ACTIONS" not in prompt  # history stays off unless requested


def test_status_and_history_versions_compose():
    assert prompt_version_for([], True, True) == PROMPT_VERSION + "+scan-status-v1+history-v1+subnet-discouragement-v1"
    assert prompt_version_for([], False, False) == PROMPT_VERSION + "+history-v1"  # history-only tag unchanged


def test_cache_key_distinguishes_the_status_and_keeps_the_status_free_key():
    def key(observation, version):
        return compute_cache_key(observation=observation, legal_action_ids=["a"], model_name="m",
                                 model_revision="m", prompt_version=version, knowledge_version="k")

    plain = key(SCOPED, PROMPT_VERSION)
    tagged = PROMPT_VERSION + "+scan-status-v1"
    assert key(dict(SCOPED), PROMPT_VERSION) == plain
    assert key({**SCOPED, "subnet_scan_completed": False}, tagged) != plain
    assert key({**SCOPED, "subnet_scan_completed": False}, tagged) != key({**SCOPED, "subnet_scan_completed": True},
                                                                         tagged)


def _payload(observation):
    return dict(schema_version=MESSAGE_SCHEMA_VERSION, run_id="r", request_id="q", episode_id=1, step=1,
                source_observation_id="o", objective=OBJECTIVE, observation=observation,
                candidate_actions=ACTIONS, consulted_subnet=1, global_candidate_action_count=1)


@pytest.mark.parametrize("value", [0, 1, "false", None])
def test_request_schema_requires_a_strict_boolean(value):
    with pytest.raises(ValidationError):
        AdvisoryRequestPayload(**_payload({**SCOPED, "subnet_scan_completed": value}))
    assert AdvisoryRequestPayload(**_payload({**SCOPED, "subnet_scan_completed": True})).observation[
        "subnet_scan_completed"] is True
    assert "subnet_scan_completed" not in AdvisoryRequestPayload(**_payload(SCOPED)).observation


class _RecordingBackend:
    def __init__(self, text: str):
        self.text = text
        self.prompts: list[str] = []

    async def generate(self, prompt, legal_action_ids):
        self.prompts.append(prompt)
        return BackendResponse(raw_text=self.text, latency_ms=1.0)


def _consultant(backend):
    return DirectConsultant(backend, KnowledgeBase(version="k", rules=()), "m", OBJECTIVE, "r", 0)


def test_spade_payload_and_direct_consultation_build_the_same_prompt():
    from marla.environment.actions import ActionDescriptor

    legal = [ActionDescriptor(action_id="exploit:host-1-0:e_x", action_type="exploit", target_key="host-1-0",
                              parameters={})]
    observation = {**SCOPED, "subnet_scan_completed": True}
    payload = AdvisoryRequestPayload(**_payload(observation))
    received = AdvisoryRequestPayload.model_validate(json.loads(json.dumps(payload.model_dump())))
    spade_prompt = build_prompt([], received.objective, received.observation, received.candidate_actions,
                                received.consulted_subnet, received.global_candidate_action_count)
    backend = _RecordingBackend('{"exploit:host-1-0:e_x": 0.5}')
    result = asyncio.run(_consultant(backend)(legal, 1, 1, "o", observation, 1, 1))
    assert result.status == "accepted"
    assert backend.prompts == [spade_prompt]
    with pytest.raises(ValueError):  # validated exactly like the SPADE request
        asyncio.run(_consultant(backend)(legal, 1, 1, "o", {**SCOPED, "subnet_scan_completed": 1}, 1, 1))


# --- configuration -----------------------------------------------------------------------------------


def test_config_defaults_validation_and_options():
    assert ConsultationConfig(mode="disabled").subnet_scan_status.enabled is False
    with pytest.raises(ValidationError):
        ConsultationConfig(mode="disabled", subnet_scan_status={"enabled": True})
    learned = ConsultationConfig(mode="learned", max_schema_revisions=1, subnet_scan_status={"enabled": True})
    assert ConsultationOptions.from_config(learned).subnet_scan_status is True
    assert ConsultationOptions.from_config(learned).history_max_actions is None  # independent of history
    assert ConsultationOptions.from_config(ConsultationConfig(mode="disabled")).subnet_scan_status is False


def test_disabled_block_keeps_the_config_hash():
    raw = load_config(REPO / "examples/assisted.yaml").model_dump(mode="json")
    consultation = {k: v for k, v in raw["consultation"].items() if k != "subnet_scan_status"}
    without = {**raw, "consultation": consultation}
    disabled = {**raw, "consultation": {**consultation, "subnet_scan_status": {"enabled": False}}}
    enabled = {**raw, "consultation": {**consultation, "subnet_scan_status": {"enabled": True}}}
    assert config_hash(parse_config(without)) == config_hash(parse_config(disabled))
    assert config_hash(parse_config(enabled)) != config_hash(parse_config(disabled))


# --- collection --------------------------------------------------------------------------------------


def _collector(seed, captured, options, scenario=MULTI, deterministic=False):
    import torch

    config = load_config(REPO / "examples/assisted.yaml")
    torch.manual_seed(seed)
    policy = RecurrentPolicy(config.policy, consultation_enabled=True)

    async def consult_fn(legal_actions, episode_id, step, source_observation_id, observation, consulted_subnet,
                         global_candidate_action_count, **context):
        captured.append((episode_id, step, consulted_subnet, observation, context))
        return ConsultationResult(status="schema_rejected", scores=None, request_id=f"q{len(captured)}")

    return RolloutCollector(
        NasimEmuAdapter(scenario, 40), policy, run_id="r", base_seed=seed, consultation_enabled=True,
        consultation_cost=0.1, consult_fn=consult_fn, overrides=ALWAYS_QUERY, consultation_options=options,
        deterministic=deterministic,
    )


def test_collector_without_the_option_sends_the_unchanged_observation():
    captured = []
    asyncio.run(_collector(3, captured, None).collect(20))
    assert captured and all("subnet_scan_completed" not in obs and ctx == {} for *_, obs, ctx in captured)


@pytest.mark.parametrize("seed", [3, 11])
def test_collector_status_matches_earlier_successful_scans_of_the_same_episode(seed):
    captured = []
    records, _ = asyncio.run(_collector(seed, captured, ConsultationOptions(subnet_scan_status=True)).collect(300))
    by_step = {(r.episode_id, r.environment_step): r for r in records}
    seen = set()
    for episode_id, step, subnet, observation, context in captured:
        assert context == {}  # no history section requested
        scanned_before = set()
        for s in range(step):  # past actions of this episode only (the decision's own action is not executed yet)
            past = by_step[(episode_id, s)]
            if past.stop_selected:
                continue
            action = past.legal_action_descriptors[past.selected_action_index]
            if action.action_type == "subnet_scan" and past.observed_outcome.succeeded:
                scanned_before.add(parse_host_target_key(action.target_key)[0])
        assert observation["subnet_scan_completed"] is (subnet in scanned_before)
        seen.add(observation["subnet_scan_completed"])
    assert seen == {False, True}  # both values occur, so the check is not vacuous


def test_streams_and_rollout_boundaries_keep_their_own_status():
    options = ConsultationOptions(subnet_scan_status=True)
    whole = []
    asyncio.run(_collector(7, whole, options, deterministic=True).collect(40))
    chunked, other = [], []
    collector = _collector(7, chunked, options, deterministic=True)
    stranger = _collector(8, other, options, deterministic=True)
    for _ in range(8):  # interleaved streams, collected in rollout-sized chunks
        asyncio.run(collector.collect(5))
        asyncio.run(stranger.collect(5))
    assert [(c[0], c[1], c[3]["subnet_scan_completed"]) for c in chunked] == [
        (c[0], c[1], c[3]["subnet_scan_completed"]) for c in whole
    ]
