"""Soft subnet-level discouragement (consultation.subnet_discouragement):
response schema and validation, parsing, the policy's logit adjustment
L'_a = L_a + beta*alpha*u_a - 1[a in S]*beta*lambda*d, rollout records, PPO
replay, prompt and caching."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from marla.config.loader import config_hash, load_config, parse_config
from marla.config.models import ConsultationConfig
from marla.environment.actions import ActionDescriptor
from marla.environment.nasimemu_adapter import NasimEmuAdapter
from marla.evaluation.advisory_cache import AdvisoryCache
from marla.evaluation.direct_consult import DirectConsultant
from marla.evaluation.overrides import ALWAYS_QUERY
from marla.knowledge.retriever import KnowledgeBase
from marla.learning.advice import subnet_discouragement_shift
from marla.learning.decision import compute_final_decision, hierarchical_action_probabilities
from marla.learning.ppo import SequenceChunk, _replay_chunk
from marla.learning.recurrent_policy import RecurrentPolicy
from marla.learning.rollout import ConsultationOptions, ConsultationResult, RolloutCollector
from marla.messaging.advisory_validation import AdvisoryValidationError, validate_advisory_response_body
from marla.messaging.schemas import MESSAGE_SCHEMA_VERSION, AdvisoryActionDescriptor, AdvisoryObjective
from marla.models.plan_maker_backend import BackendResponse
from marla.models.prompt import PROMPT_VERSION, build_correction_prompt, build_prompt, prompt_version_for
from marla.models.response_parser import split_advice_object

REPO = Path(__file__).resolve().parents[1]
MULTI_SUBNET = str(REPO / "src/marla/scenarios/diagnostic/evidence_c_multi_target.v2.yaml")
ONE_TARGET = str(REPO / "tests/data/scenarios/sm_entry_dmz_one_target.v2.yaml")
OBJECTIVE = AdvisoryObjective(type="capture_target", description="test objective")
OBSERVATION = {"global_progress": {"selected_subnet": 1}, "local_hosts": []}


def body(scores, discouragement=None, **extra):
    payload = {
        "schema_version": MESSAGE_SCHEMA_VERSION, "run_id": "r", "request_id": "q", "scores": scores,
        "model_version": "m", "prompt_version": "p", "knowledge_version": "k", "inference_latency_ms": 1.0,
        **extra,
    }
    if discouragement is not None:
        payload["subnet_discouragement"] = discouragement
    return payload


# --- schema, validation, parsing ---------------------------------------------------------------------


@pytest.mark.parametrize("value", [0.0, 0.35, 1.0, 1])
def test_discouragement_in_range_is_accepted(value):
    response = validate_advisory_response_body(body({"a": 0.5}, value), "r", "q", {"a"},
                                               expect_subnet_discouragement=True)
    assert response.subnet_discouragement == pytest.approx(float(value))


@pytest.mark.parametrize("value", [-0.01, 1.01, True, "high", [0.5]])
def test_invalid_discouragement_is_rejected_as_invalid_schema(value):
    with pytest.raises(AdvisoryValidationError) as error:
        validate_advisory_response_body(body({"a": 0.5}, value), "r", "q", {"a"}, expect_subnet_discouragement=True)
    assert error.value.reason == "invalid_schema"


def test_missing_or_unrequested_discouragement_is_rejected():
    with pytest.raises(AdvisoryValidationError) as error:
        validate_advisory_response_body(body({"a": 0.5}), "r", "q", {"a"}, expect_subnet_discouragement=True)
    assert error.value.reason == "missing_subnet_discouragement"
    with pytest.raises(AdvisoryValidationError) as error:
        validate_advisory_response_body(body({"a": 0.5}, 0.2), "r", "q", {"a"})
    assert error.value.reason == "unexpected_subnet_discouragement"
    assert validate_advisory_response_body(body({"a": 0.5}), "r", "q", {"a"}).subnet_discouragement is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"scores": {"a": 0.4}, "subnet_discouragement": 0.7}, ({"a": 0.4}, 0.7, True)),
        ({"a": 0.4, "subnet_discouragement": "0.2"}, ({"a": 0.4}, 0.2, True)),  # flat, lenient
        ({"scores": {"a": 0.4}}, ({"a": 0.4}, None, False)),
        ({"a": 0.4}, ({"a": 0.4}, None, False)),
        ({"scores": {"a": 0.4}, "subnet_discouragement": "much"}, ({"a": 0.4}, None, True)),
        ({"scores": {"a": 0.4}, "subnet_discouragement": True}, ({"a": 0.4}, None, True)),
    ],
)
def test_split_advice_object(raw, expected):
    assert split_advice_object(raw) == expected


# --- policy adjustment -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def policy():
    config = load_config(REPO / "examples/assisted.yaml")
    torch.manual_seed(0)
    return RecurrentPolicy(config.policy, consultation_enabled=True, subnet_discouragement_strength=2.0)


def _step(policy, scenario=MULTI_SUBNET, seed=3, actions=8):
    """A real decision state with ordinary actions in more than one subnet."""
    from marla.environment.action_compatibility import compute_compatibility_matrix
    from marla.environment.visible_facts import (
        assemble_visible_progress,
        extract_visible_host_facts,
        extract_visible_network_exploration,
    )

    adapter = NasimEmuAdapter(scenario, 50)
    state = adapter.reset(seed=seed)
    legal = adapter.legal_actions(state)
    facts = extract_visible_host_facts(state)
    progress = assemble_visible_progress(facts, extract_visible_network_exploration(state), True, False)
    out = policy.step(adapter.to_pyg_data(state, include_subnet_scan_feature=False), legal, policy.initial_recurrent_state(),
                      compute_compatibility_matrix(legal, facts), progress)
    return out, legal


def _consulted(legal, k):
    return torch.arange(k)  # the first k ordinary actions play the consulted subnet S


def _final(policy, out, confidence, indices, d):
    disc = torch.tensor(d) if d is not None else None
    return compute_final_decision(policy, out, True, confidence, indices, disc).final_logits


def test_zero_discouragement_changes_nothing(policy):
    out, legal = _step(policy)
    k = out.num_ordinary_actions
    indices = _consulted(legal, k // 2)
    confidence = torch.linspace(0.1, 0.9, indices.numel())
    plain = _final(policy, out, confidence, indices, None)
    assert torch.equal(_final(policy, out, confidence, indices, 0.0), plain)


def test_discouragement_moves_mass_off_the_consulted_subnet_without_masking(policy):
    out, legal = _step(policy)
    k = out.num_ordinary_actions
    indices = _consulted(legal, k // 2)
    confidence = torch.linspace(0.1, 0.9, indices.numel())
    masses = []
    for d in (0.0, 0.3, 0.6, 1.0):
        probs = torch.softmax(_final(policy, out, confidence, indices, d), dim=-1)
        assert torch.all(probs > 0)  # soft: every legal action keeps probability
        masses.append(float(probs[indices].sum()))
    assert masses == sorted(masses, reverse=True) and masses[-1] < masses[0]
    # actions outside the consulted subnet keep their logits exactly
    plain = _final(policy, out, confidence, indices, None)
    advised = _final(policy, out, confidence, indices, 1.0)
    outside = torch.ones(k, dtype=torch.bool)
    outside[indices] = False
    assert torch.equal(advised[outside], plain[outside])
    beta = compute_final_decision(policy, out, True, confidence, indices).beta
    assert torch.allclose(plain[indices] - advised[indices], beta * 2.0 * torch.ones(indices.numel()))


def test_no_alternative_subnet_means_no_adjustment(policy):
    out, legal = _step(policy)
    k = out.num_ordinary_actions
    every = torch.arange(k)
    confidence = torch.linspace(0.1, 0.9, k)
    assert subnet_discouragement_shift(k, every, torch.tensor(1.0), 2.0) is None
    assert torch.equal(_final(policy, out, confidence, every, 1.0), _final(policy, out, confidence, every, None))


def test_finish_probability_is_unchanged(policy):
    out, legal = _step(policy)
    k = out.num_ordinary_actions
    indices = _consulted(legal, k // 2)
    confidence = torch.linspace(0.1, 0.9, indices.numel())
    p_without = hierarchical_action_probabilities(out.stop_logit, _final(policy, out, confidence, indices, None))
    p_with = hierarchical_action_probabilities(out.stop_logit, _final(policy, out, confidence, indices, 1.0))
    assert p_with[-1] == p_without[-1]
    assert torch.isclose(p_with.sum(), torch.tensor(1.0))


def test_trust_gradient_includes_the_discouragement_term(policy):
    out, legal = _step(policy)
    k = out.num_ordinary_actions
    indices = _consulted(legal, k // 2)
    confidence = torch.linspace(0.1, 0.9, indices.numel())
    d = 0.8
    advised = policy.apply_advice(out.z, out.base_logits, confidence, indices, torch.tensor(d))
    beta = advised.beta
    grad = torch.autograd.grad(advised.final_logits.sum(), beta, retain_graph=True)[0]
    expected = (advised.alpha * advised.normalized_advice).sum() - 2.0 * d * indices.numel()
    assert torch.isclose(grad, expected.detach(), atol=1e-5)


def test_strength_comes_from_the_policy(policy):
    config = load_config(REPO / "examples/assisted.yaml")
    torch.manual_seed(0)
    off = RecurrentPolicy(config.policy, consultation_enabled=True)
    assert off.subnet_discouragement_strength == 0.0
    out, legal = _step(off)
    k = out.num_ordinary_actions
    indices = _consulted(legal, k // 2)
    confidence = torch.linspace(0.1, 0.9, indices.numel())
    assert torch.equal(_final(off, out, confidence, indices, 1.0), _final(off, out, confidence, indices, None))


# --- collection and replay ---------------------------------------------------------------------------


def _collector(captured, discouragement=0.9, scenario=MULTI_SUBNET, strength=2.0, cost=0.1, seed=4):
    config = load_config(REPO / "examples/assisted.yaml")
    torch.manual_seed(seed)
    policy = RecurrentPolicy(config.policy, consultation_enabled=True, subnet_discouragement_strength=strength)

    async def consult_fn(legal_actions, episode_id, step, source_observation_id, observation, consulted_subnet,
                         global_candidate_action_count, **context):
        captured.append(context)
        scores = {a.action_id: (i + 1) / (len(legal_actions) + 1) for i, a in enumerate(legal_actions)}
        return ConsultationResult(status="accepted", scores=scores, request_id=f"q{len(captured)}",
                                  subnet_discouragement=discouragement if context else None)

    collector = RolloutCollector(
        NasimEmuAdapter(scenario, 30), policy, run_id="r", base_seed=seed, consultation_enabled=True,
        consultation_cost=cost, consult_fn=consult_fn, overrides=ALWAYS_QUERY,
        consultation_options=ConsultationOptions(subnet_discouragement=True),
    )
    return collector, policy


def test_records_store_the_advice_and_charge_the_cost_once():
    captured = []
    collector, _ = _collector(captured)
    records, _ = asyncio.run(collector.collect(60))
    assert captured and all(c == {"request_subnet_discouragement": True} for c in captured)
    for record in records:
        if record.stop_selected:
            assert not record.sampled_query and record.consultation_cost == 0.0
            assert record.plan_maker_subnet_discouragement is None
            continue
        assert record.sampled_query and record.consultation_cost == pytest.approx(0.1)
        assert record.training_reward == pytest.approx(record.nasimemu_reward - 0.1)
        assert record.plan_maker_subnet_discouragement == pytest.approx(0.9)
        alternatives = len(record.consulted_action_indices) < len(record.legal_action_descriptors) - 1
        assert record.subnet_discouragement_applied == alternatives
        if alternatives:
            assert record.consulted_subnet_probability < record.consulted_subnet_probability_before_discouragement
        else:
            assert record.consulted_subnet_probability == pytest.approx(1.0)
    assert any(r.subnet_discouragement_applied for r in records)


def test_ppo_replay_reproduces_collection_and_uses_the_stored_value():
    captured = []
    collector, policy = _collector(captured)
    records, _ = asyncio.run(collector.collect(40))
    episode = [r for r in records if r.episode_id == records[0].episode_id]
    chunk = SequenceChunk(records=episode, advantages=[0.0] * len(episode), returns=[0.0] * len(episode))
    with torch.no_grad():
        replay = _replay_chunk(policy, chunk, policy.device, 0.1)
    old = torch.tensor([r.old_joint_log_probability for r in episode])
    assert torch.allclose(replay.new_joint_log_probs, old, atol=1e-5)
    applied = [i for i, r in enumerate(episode) if r.subnet_discouragement_applied and not r.stop_selected]
    assert applied
    for i in applied:
        episode[i].plan_maker_subnet_discouragement = 0.0  # replay must read the stored value
    with torch.no_grad():
        changed = _replay_chunk(policy, chunk, policy.device, 0.1)
    assert not torch.allclose(changed.new_joint_log_probs[applied], old[applied], atol=1e-5)


def test_disabled_discouragement_sends_no_request_context():
    captured = []
    collector, _ = _collector(captured)
    collector._consultation_options = ConsultationOptions()
    records, _ = asyncio.run(collector.collect(10))
    assert captured and all(c == {} for c in captured)
    assert all(r.plan_maker_subnet_discouragement is None for r in records)


# --- prompt, direct consultation, cache, config ------------------------------------------------------

ACTIONS = [AdvisoryActionDescriptor(action_id="a", type="exploit", target="host-1-0")]


def test_prompt_asks_for_the_discouragement_only_when_requested():
    plain = build_prompt([], OBJECTIVE, OBSERVATION, ACTIONS, 1, 3)
    asked = build_prompt([], OBJECTIVE, OBSERVATION, ACTIONS, 1, 3, request_subnet_discouragement=True)
    assert "subnet_discouragement" not in plain
    assert '"subnet_discouragement"' in asked and '"scores"' in asked
    assert "not a calibrated probability" in asked
    assert prompt_version_for(None, True) == PROMPT_VERSION + "+subnet-discouragement-v1"
    assert prompt_version_for([], True) == PROMPT_VERSION + "+history-v1+subnet-discouragement-v1"
    correction = build_correction_prompt(asked, "missing_subnet_discouragement", "", ["a"],
                                         request_subnet_discouragement=True)
    assert '{"scores": {"a": 0.5}, "subnet_discouragement": 0.0}' in correction


class _Scripted:
    def __init__(self, texts):
        self.texts = list(texts)

    async def generate(self, prompt, legal_action_ids):
        return BackendResponse(raw_text=self.texts.pop(0), latency_ms=1.0)


LEGAL = [ActionDescriptor(action_id="a", action_type="exploit", target_key="host-1-0")]


def test_direct_consultation_returns_validates_and_caches_the_discouragement(tmp_path):
    cache = AdvisoryCache(tmp_path / "cache.jsonl")
    consultant = DirectConsultant(_Scripted(['{"a": 0.5}', '{"scores": {"a": 0.5}, "subnet_discouragement": 0.4}']),
                                  KnowledgeBase(version="k", rules=()), "m", OBJECTIVE, "r", 2, cache=cache)
    result = asyncio.run(consultant(LEGAL, 1, 0, "o", OBSERVATION, 1, 2, request_subnet_discouragement=True))
    assert result.status == "accepted" and result.subnet_discouragement == pytest.approx(0.4)
    cached = asyncio.run(DirectConsultant(_Scripted([]), KnowledgeBase(version="k", rules=()), "m", OBJECTIVE, "r",
                                          2, cache=AdvisoryCache(tmp_path / "cache.jsonl"))(
        LEGAL, 1, 0, "o", OBSERVATION, 1, 2, request_subnet_discouragement=True))
    assert cached.subnet_discouragement == pytest.approx(0.4)
    # the same state without the request is a different prompt and a different cache entry
    plain = DirectConsultant(_Scripted(['{"a": 0.5}']), KnowledgeBase(version="k", rules=()), "m", OBJECTIVE, "r", 0,
                             cache=AdvisoryCache(tmp_path / "cache.jsonl"))
    assert asyncio.run(plain(LEGAL, 1, 0, "o", OBSERVATION, 1, 2)).subnet_discouragement is None


def test_missing_discouragement_exhausts_the_correction_loop():
    consultant = DirectConsultant(_Scripted(['{"a": 0.5}', '{"a": 0.5}']), KnowledgeBase(version="k", rules=()), "m",
                                  OBJECTIVE, "r", 1)
    result = asyncio.run(consultant(LEGAL, 1, 0, "o", OBSERVATION, 1, 2, request_subnet_discouragement=True))
    assert result.status == "schema_rejected" and result.subnet_discouragement is None


def test_config_defaults_validation_and_hash():
    assert ConsultationConfig(mode="disabled").subnet_discouragement.enabled is False
    learned = ConsultationConfig(mode="learned", max_schema_revisions=1, subnet_discouragement={"enabled": True})
    assert learned.subnet_discouragement.strength == 2.0
    options = ConsultationOptions.from_config(learned)
    assert options.subnet_discouragement is True
    with pytest.raises(ValidationError):
        ConsultationConfig(mode="disabled", subnet_discouragement={"enabled": True})
    with pytest.raises(ValidationError):
        ConsultationConfig(mode="learned", max_schema_revisions=1, subnet_discouragement={"strength": -1})
    raw = load_config(REPO / "examples/assisted.yaml").model_dump(mode="json")
    without = {**raw, "consultation": {k: v for k, v in raw["consultation"].items() if k != "subnet_discouragement"}}
    disabled = {**raw, "consultation": {**raw["consultation"],
                                        "subnet_discouragement": {"enabled": False, "strength": 2.0}}}
    assert config_hash(parse_config(without)) == config_hash(parse_config(disabled))
