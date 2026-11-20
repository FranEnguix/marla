from marla.knowledge.retriever import KnowledgeRule
from marla.messaging.schemas import AdvisoryActionDescriptor, AdvisoryObjective
from marla.models.prompt import build_correction_prompt, build_prompt


def _scoped_observation(local_hosts=None, selected_subnet=1):
    return {
        "global_progress": {
            "visible_sensitive_targets_total": 0, "visible_sensitive_targets_with_root": 0,
            "visible_sensitive_targets_remaining": 0, "known_subnets_count": 1,
            "successfully_scanned_subnets_count": 0, "known_unscanned_subnets_count": 1,
            "selected_subnet": selected_subnet,
        },
        "local_hosts": local_hosts or [],
    }


def test_build_prompt_includes_all_sections():
    rules = [KnowledgeRule(id="r1", observation_flags=(), legal_action_types=(), text="Do the thing.")]
    objective = AdvisoryObjective(type="capture_target", description="Get root somewhere.")
    observation = _scoped_observation(local_hosts=[{"target": "host-1-0", "access": "none"}], selected_subnet=1)
    legal_actions = [
        AdvisoryActionDescriptor(action_id="service-scan:host-1-0", type="service_scan", target="host-1-0", parameters={}),
    ]

    prompt = build_prompt(rules, objective, observation, legal_actions, consulted_subnet=1, global_candidate_action_count=1)

    assert "Do the thing." in prompt
    assert "capture_target" in prompt
    assert "Get root somewhere." in prompt
    assert "host-1-0" in prompt
    assert '"service-scan:host-1-0"' in prompt
    assert "Return strict JSON" in prompt
    assert "CONSULTED SUBNET 1" in prompt


def test_build_prompt_handles_no_retrieved_rules():
    objective = AdvisoryObjective(type="capture_target", description="d")
    prompt = build_prompt(
        [], objective, _scoped_observation(), [], consulted_subnet=None, global_candidate_action_count=0
    )
    assert "no specific rules retrieved" in prompt


def test_build_correction_prompt_includes_reason_and_action_ids():
    corrected = build_correction_prompt(
        "original prompt text", reason="action_id_coverage_mismatch", detail="missing=['finish']",
        legal_action_ids=["service-scan:host-1-0", "finish"],
    )
    assert "original prompt text" in corrected
    assert "action_id_coverage_mismatch" in corrected
    assert "missing=['finish']" in corrected
    assert "service-scan:host-1-0" in corrected
    assert "finish" in corrected


def test_build_correction_prompt_warns_against_returning_a_bare_array_and_shows_an_example():
    # Regression test: observed in practice that a small model (Qwen2.5-0.5B-
    # Instruct), when the correction prompt ended on a bare JSON array of
    # action IDs, echoed that array straight back instead of producing the
    # required scored mapping -- every correction attempt failed identically.
    corrected = build_correction_prompt(
        "original prompt text", reason="action_id_coverage_mismatch", detail="missing=['finish']",
        legal_action_ids=["service-scan:host-1-0", "finish"],
    )
    assert "Do not return a JSON array of action IDs" in corrected
    assert '{"service-scan:host-1-0": 0.5}' in corrected
    # The actual directive (the scored-mapping instruction) comes after the
    # bare ID list, not before it -- the last thing the model reads should
    # be the instruction, not the array it might otherwise just copy.
    assert corrected.index("Respond with ONLY a JSON object") > corrected.index(
        '["service-scan:host-1-0", "finish"]'
    )


def test_build_correction_prompt_handles_empty_action_list():
    corrected = build_correction_prompt(
        "original prompt text", reason="some_reason", detail="", legal_action_ids=[]
    )
    assert "example_action_id" in corrected


def _finish_prompt(**objective_fields):
    from marla.config.models import ObjectiveConfig

    objective = AdvisoryObjective.from_config(ObjectiveConfig(type="capture_target", description="d", **objective_fields))
    return build_prompt([], objective, _scoped_observation(), [], consulted_subnet=None, global_candidate_action_count=0)


def test_prompt_never_offers_finish_and_states_configured_finish_reward():
    """FINISH is decided by the policy's stop head before consulting; the prompt describes its
    reward (default config) for context only and never asks for a "finish" score."""
    from marla.models.prompt import PROMPT_VERSION

    prompt = _finish_prompt()
    assert PROMPT_VERSION == "nasimemu-plan-maker-v4-hierarchical-stop"
    assert "NOT one of your candidates" in prompt and "already decided to CONTINUE" in prompt
    assert "finishing pays +5 if every sensitive target in the network already has root access" in prompt
    assert "otherwise -2 - 3 x (fraction of sensitive targets still lacking root access)" in prompt
    assert "i.e. -5 if no sensitive target has root yet (user access does not count as root)" in prompt
    assert "per sensitive target" not in prompt
    assert 'score "finish"' not in prompt and 'plus "finish"' not in prompt


def test_prompt_reflects_configured_parameters():
    custom = _finish_prompt(successful_finish_reward=10.0, premature_finish_base_reward=-1.0,
                            premature_finish_missing_fraction_coefficient=-0.5)
    assert "finishing pays +10 if every sensitive target" in custom
    assert "otherwise -1 - 0.5 x (fraction of sensitive targets" in custom and "i.e. -1.5 if no" in custom
    assert "+5" not in custom


def test_prompt_without_reward_spec_labels_defaults_as_defaults():
    objective = AdvisoryObjective(type="capture_target", description="d")
    prompt = build_prompt([], objective, _scoped_observation(), [], consulted_subnet=None, global_candidate_action_count=0)
    assert "With the default reward configuration, finishing pays +5 if every sensitive target" in prompt
