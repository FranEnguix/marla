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
from marla.learning.checkpoint import load_checkpoint
from marla.learning.recurrent_policy import RecurrentPolicy
from marla.learning.rollout import ConsultationOptions, ConsultFn, EpisodeSummary, RolloutCollector, StepRecord
from marla.messaging.schemas import AdvisoryObjective
from marla.runtime.device import DeviceRequest, resolve_device
from marla.scenarios.uri import resolve_scenario_reference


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
    """
    mode = EvaluationPolicyMode(policy_mode)
    if stop_threshold is not None and mode is not EvaluationPolicyMode.GREEDY:
        raise ValueError("stop_threshold applies to GREEDY evaluation only")
    config = load_run_config(run_dir)
    resolved_device = resolve_device(device)
    consultation_enabled = config.consultation.mode == "learned"
    resolved_run_id = run_id or (config.experiment.run_id or config.experiment.name)

    if policy_override is not None:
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
    if consultation_enabled:
        cache = AdvisoryCache(advisory_cache_path) if advisory_cache_path is not None else None
        consultant = _build_consult_fn(config, resolved_run_id, device, cache)
        consult_fn = consultant

    sampler = (
        EvaluationSampler(agent_seed=config.experiment.seed)
        if mode is EvaluationPolicyMode.STOCHASTIC_POLICY
        else None
    )

    collector = RolloutCollector(
        adapter=adapter,
        policy=policy,
        run_id=resolved_run_id,
        base_seed=seed_start,
        consultation_enabled=consultation_enabled,
        consultation_cost=config.consultation.cost,
        consult_fn=consult_fn,
        deterministic=mode is EvaluationPolicyMode.GREEDY,
        overrides=overrides,
        evaluation_sampler=sampler,
        consultation_options=ConsultationOptions.from_config(config.consultation),
        deterministic_stop_threshold=stop_threshold,
    )
    with torch.no_grad():
        records, summaries = await collector.collect(num_episodes * adapter.max_episode_steps)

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
    )
