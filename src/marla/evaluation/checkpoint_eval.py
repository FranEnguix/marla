"""Load a completed run's checkpoint and evaluate it -- optionally on a
different scenario, optionally under an :class:`EvaluationOverrides`
ablation -- with no gradient step ever taken.

Composes existing, already-tested building blocks rather than
reimplementing anything: ``config.loader.load_config`` (the run's own saved
``config.yaml``, so policy shape is always read off what actually trained,
never guessed), ``learning.checkpoint.load_checkpoint``,
``learning.recurrent_policy.RecurrentPolicy``,
``environment.nasimemu_adapter.NasimEmuAdapter``, and
``learning.rollout.RolloutCollector`` (with the ``overrides`` hook added
alongside this module). See ``research/aamas2027/AUDIT.md`` sections 1-4
and the plan's "Architecture" section for why this lives here instead of
in the training-facing CLI.

No ``torch.optim`` import anywhere in this module, and no ``.backward()``/
``.step()`` call -- structurally impossible to take a gradient step here
(research/aamas2027/VALIDATION.md check 9).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from marla.config.loader import load_config
from marla.config.models import Config
from marla.environment.nasimemu_adapter import NasimEmuAdapter
from marla.evaluation.advisory_cache import AdvisoryCache
from marla.evaluation.direct_consult import DirectConsultant
from marla.evaluation.overrides import EvaluationOverrides
from marla.evaluation.sampling import EVALUATION_RNG_SCHEME, EvaluationPolicyMode, EvaluationSampler
from marla.learning.checkpoint import (
    CONSULTATION_MODULE_PREFIXES,
    checkpoint_has_consultation_parameters,
    load_checkpoint,
)
from marla.learning.recurrent_policy import RecurrentPolicy
from marla.learning.rollout import ConsultationOptions, ConsultFn, EpisodeSummary, RolloutCollector, StepRecord
from marla.messaging.schemas import AdvisoryObjective
from marla.runtime.device import DeviceRequest, resolve_device
from marla.scenarios.seed_collection import SeedCollection, build_schedules
from marla.scenarios.uri import resolve_scenario_reference


class InferenceAssistanceError(ValueError):
    """An inference-only assistance evaluation (condition B) was requested in a
    way that would let untrained consultation parameters, a learned advice
    scale or an unseen recurrent input influence the result."""


@dataclass
class EvaluationRunResult:
    records: list[StepRecord]
    summaries: list[EpisodeSummary]
    consultation_enabled: bool
    scenario: str
    seed_start: int
    num_episodes: int
    cache_hits: int = 0
    cache_misses: int = 0
    evaluation_policy_mode: EvaluationPolicyMode = EvaluationPolicyMode.GREEDY
    # STOCHASTIC_POLICY only (None under GREEDY, which draws nothing): the
    # sampling scheme, the agent seed its streams were derived from, and
    # how many stop/query/action draws the whole collection window made
    # (including any episode past num_episodes that collect()'s step
    # budget started and that was then discarded below).
    rng_scheme: str | None = None
    rng_agent_seed: int | None = None
    # GREEDY only: the deterministic FINISH threshold used (0.5 = MARLA's rule).
    stop_threshold: float | None = None
    rng_draws: dict[str, int] | None = None
    # IJCAI evaluation controls (None/False when unused).
    condition: str | None = None
    seed_collection: dict | None = None
    episode_cap: bool = False
    incomplete: bool = False
    incomplete_reason: str | None = None
    safety_ceiling_seconds: float | None = None
    sampling_seed: int | None = None
    consultation_rng_scheme: str | None = None
    consultation_rng_draws: int | None = None
    controls: dict | None = None
    inference_assistance: dict | None = None

    def evaluation_metadata(self) -> dict:
        """Self-describing evaluation metadata for artifacts (eval_meta.json etc.)."""
        seeds = [s.seed for s in self.summaries]
        return {
            "evaluation_policy_mode": self.evaluation_policy_mode.value,
            "evaluation_seed_start": self.seed_start,
            "evaluation_num_episodes": self.num_episodes,
            "evaluation_seeds": [min(seeds), max(seeds)] if seeds else None,
            "rng_scheme": self.rng_scheme,
            "rng_agent_seed": self.rng_agent_seed,
            "rng_draws": dict(self.rng_draws) if self.rng_draws is not None else None,
            "consultation_enabled": self.consultation_enabled,
            "scenario": self.scenario,
            "stop_threshold": self.stop_threshold,
            "condition": self.condition,
            "seed_collection": self.seed_collection,
            "episode_cap": self.episode_cap,
            "completed_episodes": len(self.summaries),
            "incomplete": self.incomplete,
            "incomplete_reason": self.incomplete_reason,
            "safety_ceiling_seconds": self.safety_ceiling_seconds,
            "sampling_seed": self.sampling_seed,
            "consultation_rng_scheme": self.consultation_rng_scheme,
            "consultation_rng_draws": self.consultation_rng_draws,
            "controls": self.controls,
            "inference_assistance": self.inference_assistance,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
        }


def load_run_config(run_dir: Path) -> Config:
    """The exact config a run trained with -- policy shape is read off this,
    never assumed, so a mismatched ``consultation_enabled`` can't silently
    build the wrong-shaped policy before ``load_checkpoint``'s strict
    ``state_dict`` load would catch it anyway."""
    return load_config(run_dir / "config.yaml")


def _build_consult_fn(config: Config, run_id: str, device: DeviceRequest, cache: AdvisoryCache | None) -> ConsultFn:
    from marla.knowledge.retriever import load_knowledge_base
    from marla.models.backend_factory import build_backend

    assert config.agents, "consultation_enabled requires exactly one plan_maker agent in config.agents"
    plan_maker_cfg = config.agents[0]
    knowledge_base = load_knowledge_base(plan_maker_cfg.knowledge.path)
    if knowledge_base.version != plan_maker_cfg.knowledge.version:
        raise ValueError(
            f"Configured knowledge.version {plan_maker_cfg.knowledge.version!r} does not match "
            f"the loaded knowledge file's version {knowledge_base.version!r}"
        )
    backend = build_backend(plan_maker_cfg.model, device)
    return DirectConsultant(
        backend=backend,
        knowledge_base=knowledge_base,
        model_version=plan_maker_cfg.model.name,
        objective=AdvisoryObjective.from_config(config.objective),
        run_id=run_id,
        max_schema_revisions=config.consultation.max_schema_revisions or 0,
        cache=cache,
        model_identity=plan_maker_cfg.model.inference_identity(),
    )


def build_policy(
    config: Config, consultation_enabled: bool, device: torch.device, checkpoint_path: Path | None, seed: int | None = None
) -> RecurrentPolicy:
    """A policy matching ``config.policy`` -- loaded from ``checkpoint_path``
    if given, otherwise freshly initialized (seeded if ``seed`` is given) and
    never trained. The untrained path exists for PLAN_MAKER_ONLY, which uses
    a policy purely as a logging scaffold (see overrides.PLAN_MAKER_ONLY):
    action selection never consults it, so using an untrained network
    removes any ambiguity about whether RL learning influenced that
    condition.

    When loading a checkpoint, the throwaway random initialization (about
    to be overwritten by the saved weights) is drawn inside
    ``torch.random.fork_rng``, so loading a policy for evaluation never
    advances the caller's global torch RNG (v0.11.0; earlier versions did,
    with no effect on the evaluated weights or trajectories)."""
    if seed is not None:
        torch.manual_seed(seed)
    if checkpoint_path is not None:
        with torch.random.fork_rng(devices=[]):
            policy = RecurrentPolicy(
                config.policy, consultation_enabled=consultation_enabled,
                subnet_discouragement_strength=config.consultation.effective_subnet_discouragement_strength(),
            )
        policy = policy.to(device)
        load_checkpoint(checkpoint_path, policy, optimizer=None, map_location=device)
    else:
        policy = RecurrentPolicy(
            config.policy, consultation_enabled=consultation_enabled,
            subnet_discouragement_strength=config.consultation.effective_subnet_discouragement_strength(),
        ).to(device)
    policy.eval()
    return policy


def build_inference_assistance_policy(
    config: Config, advisor_config: Config, device: torch.device, checkpoint_path: Path
) -> tuple[RecurrentPolicy, dict]:
    """An independently trained (never-consulting) checkpoint inside a
    consultation-capable policy, for inference-only assistance (condition B).

    Every parameter of the checkpoint is loaded unchanged (strictly, through
    :func:`load_checkpoint` into a policy of the run's own shape, then copied
    and verified bit-for-bit). The consultation modules the checkpoint lacks
    (Query Gate, trust head) are freshly constructed inside
    ``torch.random.fork_rng`` (the caller's RNG is not advanced) and must
    never be evaluated: the caller has to evaluate with ``gate_available=False``
    and ``fixed_trust`` (enforced by :func:`evaluate_checkpoint`). The advice
    scale comes from ``advisor_config.policy.advice_scale`` and must be fixed.
    The run must have been trained with ``policy.recurrent.previous_query_input:
    false`` so its GRU never receives a consultation indicator it was not
    trained with, and with ``policy.recurrent.previous_reward_input:
    environment`` so its r_{t-1} never carries a consultation cost.
    Nothing is borrowed from an assisted checkpoint."""
    if config.consultation.mode == "learned":
        raise InferenceAssistanceError("inference-only assistance needs an independently trained (consultation disabled) run")
    data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint_has_consultation_parameters(data["policy_state_dict"]):
        raise InferenceAssistanceError(f"{checkpoint_path} already holds consultation parameters")
    if config.policy.recurrent.previous_query_input:
        raise InferenceAssistanceError(
            "inference-only assistance needs a run trained with policy.recurrent.previous_query_input: false "
            "(otherwise the frozen GRU would receive consultation indicators it never saw in training)"
        )
    if config.policy.recurrent.previous_reward_input != "environment":
        raise InferenceAssistanceError(
            "inference-only assistance needs a run trained with policy.recurrent.previous_reward_input: environment "
            "(otherwise the frozen GRU would see r_{t-1} lowered by consultation costs it never paid in training)"
        )
    advice = advisor_config.policy.advice_scale
    if advice.mode != "fixed":
        raise InferenceAssistanceError("inference-only assistance needs a fixed advice scale (policy.advice_scale.mode: fixed)")
    base = build_policy(config, False, device, checkpoint_path=checkpoint_path)
    assisted_policy_config = config.policy.model_copy(update={"advice_scale": advice})
    with torch.random.fork_rng(devices=[]):
        policy = RecurrentPolicy(
            assisted_policy_config, consultation_enabled=True,
            subnet_discouragement_strength=advisor_config.consultation.effective_subnet_discouragement_strength(),
        )
    policy = policy.to(device)
    base_state = base.state_dict()
    result = policy.load_state_dict(base_state, strict=False)
    if result.unexpected_keys:
        raise InferenceAssistanceError(f"unexpected checkpoint keys: {result.unexpected_keys}")
    bad = [k for k in result.missing_keys if not k.startswith(CONSULTATION_MODULE_PREFIXES)]
    if bad:
        raise InferenceAssistanceError(f"non-consultation parameters missing from the checkpoint: {bad}")
    loaded = policy.state_dict()
    for key, value in base_state.items():
        if not torch.equal(loaded[key], value):
            raise InferenceAssistanceError(f"parameter {key} changed while loading")
    policy.eval()
    return policy, {
        "source_checkpoint": str(checkpoint_path),
        "loaded_parameters": len(base_state),
        "unevaluated_consultation_parameters": sorted(result.missing_keys),
        "advice_scale": policy.advice_scale_semantics(),
    }


async def evaluate_checkpoint(
    run_dir: Path,
    seed_start: int,
    num_episodes: int,
    overrides: EvaluationOverrides | None = None,
    scenario_path: str | None = None,
    device: DeviceRequest = "auto",
    policy_override: RecurrentPolicy | None = None,
    advisory_cache_path: Path | None = None,
    run_id: str | None = None,
    policy_mode: EvaluationPolicyMode | str = EvaluationPolicyMode.GREEDY,
    stop_threshold: float | None = None,
    seed_collection: SeedCollection | None = None,
    episode_cap: bool = False,
    sampling_seed: int | None = None,
    advisor_config: Config | None = None,
    safety_ceiling_seconds: float | None = None,
    condition: str | None = None,
) -> EvaluationRunResult:
    """Evaluate ``run_dir``'s checkpoint (or ``policy_override``, for a
    scaffold that was never trained) on ``num_episodes`` episodes starting
    at seed ``seed_start`` (a contiguous range --
    ``RolloutCollector`` increments its own seed counter by 1 per episode,
    exactly matching how every other MARLA eval seed set in this program is
    specified). No optimizer is constructed; nothing here calls
    ``.backward()``/``.step()``.

    ``policy_mode`` (evaluation invocation metadata, never part of the
    run's config/config_hash): ``GREEDY`` (default; identical to every
    earlier release) or ``STOCHASTIC_POLICY`` (sample the learned policy
    with explicit, reproducible streams derived from the run's
    ``experiment.seed`` and each episode's seed -- see
    :mod:`marla.evaluation.sampling`). ``overrides`` keep precedence in
    both modes: NO_QUERY/ALWAYS_QUERY force the query decision,
    BETA_ZERO/BETA_ONE change the final logits that are then argmaxed or
    sampled, and PLAN_MAKER_ONLY always selects by Plan Maker argmax.

    ``stop_threshold`` (GREEDY only; None = MARLA's 0.5): the deterministic
    FINISH rule ``p_stop >= stop_threshold``, for threshold calibration on
    validation realizations without changing any weight. It never looks at
    the simulator's completion state.

    IJCAI experimental controls (all off by default, leaving the behavior
    above unchanged):

    ``seed_collection``: the evaluation episodes use this explicit frozen
    collection's requested seeds, in order (``seed_start`` is then ignored and
    ``num_episodes`` must not exceed the collection); every episode's
    realization seed is checked against the collection's record.
    ``episode_cap``: stop collecting as soon as ``num_episodes`` episodes have
    ended (no extra episodes, consultations or seeds). ``sampling_seed``:
    seed of the stochastic-evaluation streams and of a predefined
    consultation strategy's stream instead of the run's ``experiment.seed``,
    so paired conditions evaluated from different checkpoints share common
    random numbers. ``advisor_config``: a config whose ``consultation``,
    ``agents`` and ``policy.advice_scale`` supply the Plan Maker for an
    independently trained run (inference-only assistance, condition B; see
    :func:`build_inference_assistance_policy`) -- requires overrides with
    ``gate_available=False`` and ``fixed_trust``. ``safety_ceiling_seconds``:
    a global wall-clock ceiling; reaching it stops collection after the
    current decision (an in-flight Plan Maker request completes and is
    recorded) and labels the result incomplete -- never silently a complete
    evaluation. ``condition``: a label recorded in the metadata.
    """
    mode = EvaluationPolicyMode(policy_mode)
    if stop_threshold is not None and mode is not EvaluationPolicyMode.GREEDY:
        raise ValueError("stop_threshold applies to GREEDY evaluation only")
    config = load_run_config(run_dir)
    resolved_device = resolve_device(device)
    consultation_enabled = config.consultation.mode == "learned"
    resolved_run_id = run_id or (config.experiment.run_id or config.experiment.name)
    inference_assistance = None
    consultation_config = config
    if seed_collection is not None and num_episodes > len(seed_collection.entries):
        raise ValueError(
            f"num_episodes={num_episodes} exceeds the {len(seed_collection.entries)} seeds of {seed_collection.path}"
        )

    if advisor_config is not None:
        if consultation_enabled:
            raise InferenceAssistanceError("advisor_config is only for independently trained runs")
        if policy_override is not None:
            raise InferenceAssistanceError("advisor_config cannot be combined with policy_override")
        if overrides is None or overrides.gate_available or overrides.fixed_trust is None:
            raise InferenceAssistanceError(
                "inference-only assistance needs overrides with gate_available=False and fixed_trust set, so "
                "the untrained Query Gate and trust head are never evaluated"
            )
        if advisor_config.consultation.mode != "learned" or not advisor_config.agents:
            raise InferenceAssistanceError("advisor_config must configure consultation and a Plan Maker agent")
        policy, inference_assistance = build_inference_assistance_policy(
            config, advisor_config, resolved_device.torch_device, run_dir / "checkpoint.pt"
        )
        consultation_enabled = True
        consultation_config = advisor_config
    elif policy_override is not None:
        policy = policy_override
        policy.eval()
    else:
        policy = build_policy(
            config, consultation_enabled, resolved_device.torch_device, checkpoint_path=run_dir / "checkpoint.pt"
        )

    # config.yaml's own scenario is resolved relative to run_dir (where it
    # was saved); an explicit scenario_path override (e.g. an OOD scenario)
    # is resolved relative to the current working directory, matching how
    # a bare filesystem path on the CLI is normally interpreted.
    target_scenario = resolve_scenario_reference(
        scenario_path or config.environment.scenario, config_dir=run_dir if scenario_path is None else Path.cwd()
    )
    adapter = NasimEmuAdapter(
        scenario=target_scenario,
        max_episode_steps=config.environment.max_episode_steps,
        successful_finish_reward=config.objective.successful_finish_reward,
        premature_finish_base_reward=config.objective.premature_finish_base_reward,
        premature_finish_missing_fraction_coefficient=config.objective.premature_finish_missing_fraction_coefficient,
    )

    consult_fn: ConsultFn | None = None
    consultant: DirectConsultant | None = None
    if consultation_enabled and not (overrides is not None and overrides.query_mode == "never"):
        cache = AdvisoryCache(advisory_cache_path) if advisory_cache_path is not None else None
        consultant = _build_consult_fn(consultation_config, resolved_run_id, device, cache)
        consult_fn = consultant
    elif consultation_enabled:
        # NO_QUERY: nothing is ever consulted, so no Plan Maker is loaded.
        async def consult_fn(*_args, **_kwargs):  # pragma: no cover - never called under query_mode never
            raise RuntimeError("NO_QUERY evaluation attempted a consultation")

    effective_sampling_seed = config.experiment.seed if sampling_seed is None else int(sampling_seed)
    sampler = (
        EvaluationSampler(agent_seed=effective_sampling_seed)
        if mode is EvaluationPolicyMode.STOCHASTIC_POLICY
        else None
    )
    schedule = build_schedules(seed_collection, 1)[0] if seed_collection is not None else None
    stop_event = None
    ceiling_handle = None
    if safety_ceiling_seconds is not None:
        import asyncio

        stop_event = asyncio.Event()
        ceiling_handle = asyncio.get_running_loop().call_later(float(safety_ceiling_seconds), stop_event.set)

    collector = RolloutCollector(
        adapter=adapter,
        policy=policy,
        run_id=resolved_run_id,
        base_seed=seed_start,
        consultation_enabled=consultation_enabled,
        consultation_cost=consultation_config.consultation.cost,
        consult_fn=consult_fn,
        stop_event=stop_event,
        deterministic=mode is EvaluationPolicyMode.GREEDY,
        overrides=overrides,
        evaluation_sampler=sampler,
        consultation_options=ConsultationOptions.from_config(consultation_config.consultation),
        deterministic_stop_threshold=stop_threshold,
        seed_schedule=schedule,
        consultation_sampling_seed=(
            (overrides.consultation_sampling_seed if overrides.consultation_sampling_seed is not None
             else effective_sampling_seed)
            if overrides is not None and overrides.query_strategy is not None else None
        ),
        max_episodes=num_episodes if episode_cap else None,
    )
    try:
        with torch.no_grad():
            records, summaries = await collector.collect(num_episodes * adapter.max_episode_steps)
    finally:
        if ceiling_handle is not None:
            ceiling_handle.cancel()
    incomplete = len(summaries) < num_episodes
    incomplete_reason = None
    if incomplete:
        incomplete_reason = (
            "safety_ceiling" if stop_event is not None and stop_event.is_set() else "step_budget"
        )

    # collect() runs a fixed *step* budget, not a fixed *episode* count --
    # short episodes can complete more than num_episodes within that budget.
    # Keep records and summaries consistent with each other (decisions.csv
    # must only ever contain decisions from episodes episodes.csv also
    # reports) by truncating both to the same set of episode_ids, not just
    # slicing summaries.
    kept_summaries = summaries[:num_episodes]
    kept_episode_ids = {s.episode_id for s in kept_summaries}
    kept_records = [r for r in records if r.episode_id in kept_episode_ids]

    return EvaluationRunResult(
        records=kept_records,
        summaries=kept_summaries,
        consultation_enabled=consultation_enabled,
        scenario=target_scenario,
        seed_start=seed_start,
        num_episodes=num_episodes,
        cache_hits=consultant.cache_hits if consultant is not None else 0,
        cache_misses=consultant.cache_misses if consultant is not None else 0,
        evaluation_policy_mode=mode,
        rng_scheme=EVALUATION_RNG_SCHEME if sampler is not None else None,
        rng_agent_seed=sampler.agent_seed if sampler is not None else None,
        rng_draws=dict(sampler.draws) if sampler is not None else None,
        stop_threshold=(0.5 if stop_threshold is None else stop_threshold) if mode is EvaluationPolicyMode.GREEDY else None,
        condition=condition,
        seed_collection=seed_collection.provenance() if seed_collection is not None else None,
        episode_cap=episode_cap,
        incomplete=incomplete,
        incomplete_reason=incomplete_reason,
        safety_ceiling_seconds=safety_ceiling_seconds,
        sampling_seed=effective_sampling_seed,
        consultation_rng_scheme=_consultation_rng_scheme(overrides),
        consultation_rng_draws=collector._strategy.draws if collector._strategy is not None else None,
        controls=_controls_metadata(overrides),
        inference_assistance=inference_assistance,
    )


def _consultation_rng_scheme(overrides: EvaluationOverrides | None) -> str | None:
    if overrides is None or overrides.query_strategy is None:
        return None
    from marla.evaluation.consultation_strategy import CONSULTATION_RNG_SCHEME

    return CONSULTATION_RNG_SCHEME


def _controls_metadata(overrides: EvaluationOverrides | None) -> dict | None:
    if overrides is None:
        return None
    return {
        "query_mode": overrides.query_mode,
        "query_strategy": overrides.query_strategy.describe() if overrides.query_strategy is not None else None,
        "gate_available": overrides.gate_available,
        "fixed_trust": overrides.fixed_trust,
        "beta_override": overrides.beta_override,
        "advice_application": overrides.advice_application,
        "action_selection": overrides.action_selection,
        "consultation_allowance_gpu_seconds": overrides.consultation_allowance_gpu_seconds,
    }
