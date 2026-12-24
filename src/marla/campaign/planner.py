"""Reproducible IJCAI campaign planner (dry run only).

:func:`build_plan` turns a :class:`CampaignSpec` into a job graph:

* per difficulty and replicate ``r``: one independent pretraining parent
  (``pretrain``), one independent continuation (``independent``) and one
  assisted continuation (``assisted``), both warm-started from that parent;
* per continuation pair: the principal evaluations of the four conditions in
  every evaluation mode (A, B on the independent checkpoint; C, D on the
  assisted checkpoint), the stochastic validation runs of A and C (the
  baseline's feed condition B's calibration), and the secondary
  experiments the spec enables.

Every job records its dependencies, its inputs (parent checkpoint, seed
collection, seeds), its expected outputs and its research questions. Each job
has ``status: planned``; this module never launches anything, and
:func:`assert_planning_only` is the guard used by the campaign scripts (it
refuses when an execution flag or environment variable asks for a launch).

Seed allocation (all from the frozen benchmark lists, never generated):

* training: replicate ``r`` uses benchmark training stream ``r`` of its
  family; pretraining starts at index 0; both continuations start at the
  first index after the parent's consumed positions
  (``environment.seed_collection.start_after_warm_start``: resolved by
  :func:`marla.scenarios.seed_collection.start_index_after_parent` from the
  parent checkpoint at launch -- identical for the two continuations);
  multi-environment streams interleave inside the stream (env ``i`` of ``n``
  takes positions ``i, i+n, ...``), so they never overlap;
* evaluation: the first ``test_episodes`` rows of ``<family>_test.csv`` and
  the first ``validation_episodes`` rows of ``<family>_validation.csv``,
  identical for every condition of every replicate (paired);
* condition B calibration: one ``calibrate_condition_b_<d>`` job per
  difficulty, after every replicate's *baseline* validation run of that
  difficulty and before any condition B job: an offline (no LLM) job that
  computes ``C_hat_d`` from those independent baseline validation
  trajectories and the frozen request-size latency model and writes the
  record of :mod:`marla.campaign.calibration` (``p_B,d = min(1, B / C_hat_d)``,
  ``B`` = 90 GPU-s); it never reads condition D, test data or outcomes;
* policy initialisation seed ``pretrain_seed(d, r)``; both continuations of
  a replicate share ``continuation_seed(d, r)``; evaluation sampling seed
  ``sampling_seed(d, r)`` is shared by all conditions of the replicate
  (common random numbers).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from marla.campaign.protocol import (
    CONDITIONS,
    DIFFICULTIES,
    IJCAI_RESEARCH_CONFIG_VERSION,
    RESOURCE_ALLOWANCE_GPU_SECONDS_PER_EPISODE as ALLOWANCE_GPU_SECONDS,
)

# Frozen request-size latency model of the condition B calibration (relative to the launch directory).
LATENCY_MODEL_PATH = "calibration/latency_model.json"

PLANNER_VERSION = "ijcai-campaign-planner-v4"
EXECUTION_ENV_VAR = "MARLA_CAMPAIGN_EXECUTE"


class ExecutionRefusedError(RuntimeError):
    pass


def assert_planning_only(argv: list[str] | None = None) -> None:
    """Refuse any attempt to turn a planning script into a launcher."""
    argv = argv or []
    if os.environ.get(EXECUTION_ENV_VAR) or any(a in ("--execute", "--launch", "--run") for a in argv):
        raise ExecutionRefusedError(
            "the IJCAI campaign tools only plan; launching jobs needs explicit authorization and a separate launcher"
        )


@dataclass(frozen=True)
class CampaignSpec:
    name: str
    replicates: int
    test_episodes: int
    validation_episodes: int
    pretraining_steps: int
    continuation_steps: int
    difficulties: tuple[str, ...] = DIFFICULTIES
    evaluation_modes: tuple[str, ...] = ("stochastic",)
    greedy_conditions: tuple[str, ...] = ()
    greedy_difficulties: tuple[str, ...] = ()
    secondary: tuple[str, ...] = ()
    secondary_difficulties: tuple[str, ...] = ("medium", "hard")
    calibration_thresholds: int = 9
    # Allowance levels of the resource-sensitivity experiment IN ADDITION to
    # the principal allowance (which the principal B and D jobs already cover).
    resource_levels: int = 2
    package: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def pretrain_seed(difficulty: str, replicate: int) -> int:
    return 7_000_000 + 100_000 * DIFFICULTIES.index(difficulty) + 1_000 * replicate + 1


def continuation_seed(difficulty: str, replicate: int) -> int:
    return 7_000_000 + 100_000 * DIFFICULTIES.index(difficulty) + 1_000 * replicate + 2


def sampling_seed(difficulty: str, replicate: int) -> int:
    return 8_000_000 + 100_000 * DIFFICULTIES.index(difficulty) + 1_000 * replicate + 3


@dataclass
class Job:
    job_id: str
    kind: str
    difficulty: str
    replicate: int
    depends_on: list[str] = field(default_factory=list)
    condition: str | None = None
    mode: str | None = None
    split: str | None = None
    episodes: int | None = None
    steps: int | None = None
    experiment: str = "principal"
    controls: dict = field(default_factory=dict)
    seeds: dict = field(default_factory=dict)
    inputs: dict = field(default_factory=dict)
    outputs: list[str] = field(default_factory=list)
    research_questions: list[str] = field(default_factory=list)
    llm: bool = False
    pending_parameters: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    status: str = "planned"

    def as_dict(self) -> dict:
        return asdict(self)


# Experimental packages (secondary experiments on spec.secondary_difficulties,
# Medium and Hard). Controls already represented by a principal condition are
# never generated as jobs: no_consultation = C, learned_consultation = D,
# fixed trust 0.5 on the independent checkpoint (B-Mid) = B.
PACKAGES = {
    "P1": (),
    "P1+": ("random_reference", "early_reference", "fixed_trust_0.5"),
    "P2": ("random_reference", "early_reference", "fixed_trust_0.5", "resource_sensitivity"),
    "P3": ("random_reference", "early_reference", "fixed_trust_0.5", "resource_sensitivity", "entropy_reference",
           "advice_ignored", "B-Low", "B-High", "unrestricted_reference"),
}
PACKAGE_RESEARCH_SCOPE = {
    "P1": "RQ1 fully; RQ2 descriptive (D's learned query rate and trust); RQ3 at the selected allowance",
    "P1+": "P1 + essential RQ2 controls on Medium and Hard (random and early consultation on the assisted "
           "checkpoint, fixed trust 0.5 in D); RQ3 at the selected allowance only (no resource-sensitivity curve)",
    "P2": "P1+ + two additional allowance levels for B and D on Medium and Hard (RQ3 cost sensitivity)",
    "P3": "P2 + entropy reference, advice-ignored diagnostic, B trust sensitivity and unrestricted B/D",
}


def package_spec(package: str, **kwargs) -> "CampaignSpec":
    """A :class:`CampaignSpec` for a named package (P1, P1+, P2, P3)."""
    if package not in PACKAGES:
        raise ValueError(f"unknown package {package!r}")
    return CampaignSpec(secondary=PACKAGES[package], package=package, **kwargs)


SECONDARY_EXPERIMENTS = {
    # name: (experiment id, source checkpoint, condition-like evaluation, controls, pending params, RQs)
    # Budget-matched random timing on the assisted checkpoint (learned trust):
    # the same calibrated p_B,d and allowance as condition B.
    "random_reference": ("EXP2-adaptive", "assisted",
                         {"query_mode": "predefined", "strategy": "random", "probability": "condition_b_calibration"},
                         ["condition_b_calibration_records"], ["RQ2"]),
    # Temporal-allocation reference on the assisted checkpoint (learned trust):
    # consult on every eligible decision until the allowance is exhausted.
    "early_reference": ("EXP2-adaptive", "assisted",
                        {"query_mode": "predefined", "strategy": "early", "until": "budget_exhausted"},
                        [], ["RQ2"]),
    "entropy_reference": ("EXP2-adaptive", "assisted", {"query_mode": "predefined", "strategy": "entropy"},
                          ["entropy_reference_rule"], ["RQ2"]),
    "fixed_trust_0.5": ("EXP2-trust", "assisted", {"query_mode": "learned", "fixed_trust": 0.5}, [], ["RQ2"]),
    "advice_ignored": ("diagnostic", "assisted", {"query_mode": "learned", "advice_application": "ignore"}, [],
                       ["RQ2", "RQ3"]),
    "B-Low": ("EXP4-trust-sensitivity", "independent",
              {"query_mode": "predefined", "strategy": "random", "probability": "condition_b_calibration",
               "fixed_trust": 0.25, "gate_available": False},
              ["condition_b_calibration_records"], ["RQ2"]),
    "B-High": ("EXP4-trust-sensitivity", "independent",
               {"query_mode": "predefined", "strategy": "random", "probability": "condition_b_calibration",
                "fixed_trust": 0.75, "gate_available": False},
               ["condition_b_calibration_records"], ["RQ2"]),
    "unrestricted_reference": ("EXP3-resources", "both", {"allowance": "unrestricted"},
                               ["condition_b_calibration_records"], ["RQ3"]),
    "resource_sensitivity": ("EXP3-resources", "both", {"allowance": "level"},
                             ["resource_sensitivity_levels_gpu_seconds"], ["RQ3"]),
}


def build_plan(spec: CampaignSpec, available_train_streams: int = 5) -> list[Job]:
    jobs: list[Job] = []
    for d in spec.difficulties:
        for r in range(spec.replicates):
            tag = f"{d}_r{r}"
            blockers = [] if r < available_train_streams else [
                f"training stream {r} does not exist yet (extend: marla scenario benchmark-seeds {d} "
                f"--extend-train {r} --count N; needs a certification run)"
            ]
            train_collection = {"path": f"marla-benchmark://{d}_train.csv", "split": "train", "streams": [r]}
            pre = Job(f"pretrain_{tag}", "pretrain", d, r, steps=spec.pretraining_steps, experiment="training",
                      seeds={"experiment_seed": pretrain_seed(d, r), "train_stream": r, "start_index": 0},
                      inputs={"template": "examples/ijcai/independent.yaml", "seed_collection": train_collection},
                      outputs=[f"runs/ijcai_{spec.name}/pretrain_{tag}/checkpoint.pt"], research_questions=["RQ1", "RQ3"],
                      blockers=list(blockers))
            jobs.append(pre)
            cont = {}
            for kind, template, llm in (("independent", "examples/ijcai/independent.yaml", False),
                                        ("assisted", "examples/ijcai/assisted.yaml", True)):
                j = Job(f"{kind}_{tag}", kind, d, r, depends_on=[pre.job_id], steps=spec.continuation_steps,
                        llm=llm, experiment="training",
                        seeds={"experiment_seed": continuation_seed(d, r), "train_stream": r,
                               "start_index": "after_warm_start"},
                        inputs={"template": template, "warm_start": pre.outputs[0], "seed_collection": train_collection},
                        outputs=[f"runs/ijcai_{spec.name}/{kind}_{tag}/checkpoint.pt"],
                        research_questions=["RQ1", "RQ2", "RQ3"] if llm else ["RQ1", "RQ3"],
                        blockers=list(blockers))
                jobs.append(j)
                cont[kind] = j
            jobs.extend(_evaluation_jobs(spec, d, r, cont, blockers))
        jobs.append(_condition_b_calibration_job(spec, d, jobs))
    _wire_condition_b_calibration(jobs)
    return _topological(jobs)


def calibration_job_id(difficulty: str) -> str:
    return f"calibrate_condition_b_{difficulty}"


def _condition_b_calibration_job(spec: CampaignSpec, d: str, jobs: list[Job]) -> Job:
    """Offline (CPU, no LLM): C_hat_d from the baseline validation decisions.csv
    files (``routing_candidate_action_count`` of every eligible decision) and the
    frozen request-size latency model (``calibration/latency_model.json``)."""
    sources = [j for j in jobs if j.kind == "evaluation" and j.difficulty == d and j.condition == "baseline"
               and j.split == "validation" and j.mode == "stochastic" and j.experiment == "validation"]
    return Job(calibration_job_id(d), "calibration", d, -1, depends_on=[j.job_id for j in sources],
               experiment="condition-b-calibration", split="validation", llm=False,
               inputs={"trajectories": [j.outputs[1] for j in sources],
                       "checkpoints": [j.inputs["checkpoint"] for j in sources],
                       "seed_collection": f"marla-benchmark://{d}_validation.csv",
                       "formula": "p_B,d = min(1, B / C_hat_d), C_hat_d = (1/E_d) sum_e sum_t L_hat(K_e,t)",
                       "method": "request_size_latency_model",
                       "latency_model": LATENCY_MODEL_PATH,
                       "allowance_gpu_seconds": ALLOWANCE_GPU_SECONDS},
               outputs=[f"calibration/{d}/condition_b_calibration.json"], research_questions=["RQ1", "RQ2", "RQ3"],
               pending_parameters=[])


def _wire_condition_b_calibration(jobs: list[Job]) -> None:
    """Every job that consults with B's calibrated probability depends on its difficulty's calibration job."""
    for j in jobs:
        uses = j.condition == "inference_assistance" or j.controls.get("probability") == "condition_b_calibration"
        if j.kind == "evaluation" and uses:
            cal = calibration_job_id(j.difficulty)
            if cal not in j.depends_on:
                j.depends_on.append(cal)


def _topological(jobs: list[Job]) -> list[Job]:
    """Stable topological order (Kahn; ties keep the construction order)."""
    order = {j.job_id: i for i, j in enumerate(jobs)}
    by_id = {j.job_id: j for j in jobs}
    remaining = {j.job_id: {d for d in j.depends_on if d in by_id} for j in jobs}
    out: list[Job] = []
    done: set[str] = set()
    while remaining:
        ready = sorted((k for k, deps in remaining.items() if deps <= done), key=order.__getitem__)
        if not ready:
            raise ValueError(f"dependency cycle among {sorted(remaining)[:5]}")
        for k in ready:
            out.append(by_id[k])
            done.add(k)
            del remaining[k]
    return out


def _source(cont: dict, condition: str):
    return cont["independent"] if CONDITIONS[condition].training == "independent" else cont["assisted"]


def _eval_job(spec, d, r, src, job_id, condition, mode, split, episodes, llm, experiment, controls, pending, rqs,
              blockers):
    return Job(job_id, "evaluation", d, r, depends_on=[src.job_id], condition=condition, mode=mode, split=split,
               episodes=episodes, llm=llm, experiment=experiment, controls=controls,
               seeds={"collection": f"marla-benchmark://{d}_{split}.csv", "first_rows": episodes,
                      "sampling_seed": sampling_seed(d, r)},
               inputs={"checkpoint": src.outputs[0],
                       **({"advisor_config": "examples/ijcai/assisted.yaml"} if condition == "inference_assistance"
                          or controls.get("gate_available") is False else {})},
               outputs=[f"evaluations/{d}/r{r}/{job_id}/episodes.csv", f"evaluations/{d}/r{r}/{job_id}/decisions.csv",
                        f"evaluations/{d}/r{r}/{job_id}/eval_meta.json"],
               research_questions=rqs, pending_parameters=pending, blockers=list(blockers))


# Conditions with a stochastic validation run (LLM-free; see _evaluation_jobs).
STOCHASTIC_VALIDATION_CONDITIONS = ("baseline", "assisted_autonomous")


def _evaluation_jobs(spec: CampaignSpec, d: str, r: int, cont: dict, blockers: list[str]) -> list[Job]:
    out = []
    tag = f"{d}_r{r}"
    for condition, c in CONDITIONS.items():
        src = _source(cont, condition)
        pending = ["condition_b_calibration_records"] if condition == "inference_assistance" else []
        # Principal: stochastic on the test split.
        out.append(_eval_job(spec, d, r, src, f"eval_{condition}_stochastic_test_{tag}", condition, "stochastic",
                             "test", spec.test_episodes, c.llm_at_evaluation, "principal", {}, pending,
                             list(c.research_questions), blockers))
        # Validation: a stochastic validation run of the two LLM-free conditions
        # only. The baseline's validation trajectories are the ONLY input of
        # condition B's calibration; C's run is its paired counterpart. Stochastic
        # evaluation calibrates no threshold, so B and D need no stochastic
        # validation run (they are not charged by the cost model either); their
        # greedy threshold sweeps, when greedy evaluation is planned, are below.
        if condition in STOCHASTIC_VALIDATION_CONDITIONS:
            out.append(_eval_job(spec, d, r, src, f"eval_{condition}_stochastic_validation_{tag}", condition,
                                 "stochastic", "validation", spec.validation_episodes, c.llm_at_evaluation,
                                 "validation", {}, pending, list(c.research_questions), blockers))
        greedy = "greedy" in spec.evaluation_modes or (
            condition in spec.greedy_conditions and d in spec.greedy_difficulties)
        if greedy:
            # Calibration sweep on validation, then greedy@0.5 and greedy@calibrated on test.
            out.append(_eval_job(spec, d, r, src, f"calibrate_{condition}_greedy_validation_{tag}", condition,
                                 "greedy_threshold_sweep", "validation", spec.validation_episodes,
                                 c.llm_at_evaluation, "calibration",
                                 {"thresholds": spec.calibration_thresholds}, pending + ["greedy_threshold_grid"],
                                 list(c.research_questions), blockers))
            for m in ("greedy@0.5", "greedy@calibrated"):
                out.append(_eval_job(spec, d, r, src, f"eval_{condition}_{m.replace('@', '_')}_test_{tag}",
                                     condition, m, "test", spec.test_episodes, c.llm_at_evaluation, "secondary-greedy",
                                     {}, pending, list(c.research_questions), blockers))
    if d in spec.secondary_difficulties or spec.secondary_difficulties == ("all",):
        for name in spec.secondary:
            exp, src_kind, controls, pending, rqs = SECONDARY_EXPERIMENTS[name]
            if name == "resource_sensitivity":
                # Additional levels only: the principal allowance is the principal B and D jobs.
                for level in range(1, spec.resource_levels + 1):
                    for condition in ("inference_assistance", "assisted_full"):
                        out.append(_eval_job(spec, d, r, _source(cont, condition),
                                             f"exp3_{condition}_level{level}_{tag}", condition, "stochastic", "test",
                                             spec.test_episodes, True, exp, {"allowance_level": level},
                                             pending + (["condition_b_calibration_records"]
                                                        if condition == "inference_assistance" else []),
                                             rqs, blockers))
                continue
            if name == "unrestricted_reference":
                for condition in ("inference_assistance", "assisted_full"):
                    out.append(_eval_job(spec, d, r, _source(cont, condition),
                                         f"exp3_{condition}_unrestricted_{tag}", condition, "stochastic", "test",
                                         spec.test_episodes, True, exp, {"allowance": "unrestricted"},
                                         pending if condition == "inference_assistance" else [], rqs, blockers))
                continue
            src = cont[src_kind]
            condition = "assisted_full" if src_kind == "assisted" else "inference_assistance"
            out.append(_eval_job(spec, d, r, src, f"{exp.lower()}_{name}_{tag}", condition, "stochastic", "test",
                                 spec.test_episodes, True, exp, controls, pending, rqs, blockers))
    return out


def plan_summary(jobs: list[Job]) -> dict:
    from collections import Counter

    kinds = Counter(j.kind for j in jobs)
    principal = Counter((j.mode) for j in jobs if j.experiment == "principal")
    return {
        "jobs": len(jobs),
        "by_kind": dict(kinds),
        "by_experiment": dict(Counter(j.experiment for j in jobs)),
        "evaluation_episodes": sum(j.episodes or 0 for j in jobs if j.kind == "evaluation"),
        "llm_evaluation_episodes": sum(j.episodes or 0 for j in jobs if j.kind == "evaluation" and j.llm),
        "principal_evaluations_by_mode": dict(principal),
        "llm_jobs": sum(j.llm for j in jobs),
        "blocked_jobs": sum(bool(j.blockers) for j in jobs),
        "pending_parameters": sorted({p for j in jobs for p in j.pending_parameters}),
    }


def plan_hash(jobs: list[Job]) -> str:
    payload = json.dumps([j.as_dict() for j in jobs], sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_plan(jobs: list[Job]) -> list[str]:
    """Structural checks of a plan (no execution): unique IDs, dependencies
    exist and precede, A/B share the independent checkpoint and C/D the
    assisted one, both continuations share the parent, every condition of a
    replicate/split/mode uses the same evaluation seeds and sampling seed,
    replicates have distinct parents, and every job is merely planned."""
    problems = []
    ids = {}
    for i, j in enumerate(jobs):
        if j.job_id in ids:
            problems.append(f"duplicate job id {j.job_id}")
        ids[j.job_id] = i
        if j.status != "planned":
            problems.append(f"{j.job_id} is not merely planned")
        for dep in j.depends_on:
            if dep not in ids:
                problems.append(f"{j.job_id} depends on {dep}, which is missing or comes later")
    by_id = {j.job_id: j for j in jobs}
    for j in jobs:
        if j.kind in ("independent", "assisted"):
            if by_id[j.depends_on[0]].kind != "pretrain":
                problems.append(f"{j.job_id} is not warm-started from a pretraining parent")
    for j in jobs:
        if j.kind != "evaluation" or j.experiment not in ("principal", "validation"):
            continue
        src = by_id[j.depends_on[0]]
        expected = "independent" if CONDITIONS[j.condition].training == "independent" else "assisted"
        if src.kind != expected:
            problems.append(f"{j.job_id}: condition {j.condition} evaluated on a {src.kind} checkpoint")
    groups: dict = {}
    for j in jobs:
        if j.kind == "evaluation" and j.experiment in ("principal", "validation"):
            groups.setdefault((j.difficulty, j.replicate, j.mode, j.split), []).append(j)
    for key, members in groups.items():
        seeds = {json.dumps(m.seeds, sort_keys=True) for m in members}
        if len(seeds) != 1:
            problems.append(f"{key}: conditions do not share evaluation seeds")
        expected_conditions = (set(CONDITIONS) if key[3] == "test" or key[2] != "stochastic"
                               else set(STOCHASTIC_VALIDATION_CONDITIONS))
        if {m.condition for m in members} != expected_conditions:
            problems.append(f"{key}: not every expected condition is present")
    seen: dict = {}
    for j in jobs:
        if j.kind != "evaluation":
            continue
        key = (j.depends_on[0], j.condition, j.mode, j.split, j.episodes, json.dumps(j.controls, sort_keys=True))
        if key in seen:
            problems.append(f"{j.job_id} duplicates {seen[key]} (same checkpoint, condition, mode, split and controls)")
        seen[key] = j.job_id
    for j in jobs:
        if j.kind == "evaluation" and (j.condition == "inference_assistance"
                                       or j.controls.get("probability") == "condition_b_calibration"):
            cal = by_id.get(calibration_job_id(j.difficulty))
            if cal is None or cal.job_id not in j.depends_on:
                problems.append(f"{j.job_id} does not depend on its condition B calibration job")
    for j in jobs:
        if j.kind == "calibration":
            for dep in j.depends_on:
                src = by_id[dep]
                if not (src.condition == "baseline" and src.split == "validation"):
                    problems.append(f"{j.job_id} reads {dep}, which is not a baseline validation run")
    parents = {}
    for j in jobs:
        if j.kind == "pretrain":
            parents.setdefault(j.difficulty, set()).add(j.seeds["experiment_seed"])
    for d, seeds in parents.items():
        n = sum(1 for j in jobs if j.kind == "pretrain" and j.difficulty == d)
        if len(seeds) != n:
            problems.append(f"{d}: replicates share a pretraining seed")
    return problems


# ---------------------------------------------------------------------------
# Frozen IJCAI campaigns
#
# ijcai-v4 (2026-12-24 protocol amendment, active): Reduced-3 primary,
# Reduced-4 / Reduced-5 fallbacks -- Medium, Hard, Very Hard.
# ijcai-v3 (historical, kept reproducible): P1+-03 primary, P1+-02 / P1+-01
# fallbacks -- all four families.
# ---------------------------------------------------------------------------

FROZEN_PRETRAINING_STEPS = 65536      # existing pretraining budget, unchanged
FROZEN_VALIDATION_EPISODES = 50       # existing validation protocol, unchanged
# test episodes per condition and replicate
V3_CAMPAIGNS = {"P1+-03": 50, "P1+-02": 40, "P1+-01": 20}
V4_CAMPAIGNS = {"Reduced-3": 40, "Reduced-4": 30, "Reduced-5": 20}
FROZEN_CAMPAIGNS = {**V3_CAMPAIGNS, **V4_CAMPAIGNS}
CAMPAIGN_PROTOCOL_VERSION = {**{n: "ijcai-v3" for n in V3_CAMPAIGNS}, **{n: "ijcai-v4" for n in V4_CAMPAIGNS}}
ACTIVE_CAMPAIGNS = tuple(V4_CAMPAIGNS)          # primary first, then the fallbacks in order
HISTORICAL_CAMPAIGNS = tuple(V3_CAMPAIGNS)
PRIMARY_CAMPAIGN = "Reduced-3"
V3_PRIMARY_CAMPAIGN = "P1+-03"
# test evaluation cells per replicate: difficulties x 4 conditions + 3 controls x 2 difficulties
CELLS_PER_REPLICATE = {"ijcai-v3": 22, "ijcai-v4": 18}
EVALUATION_CELLS_PER_REPLICATE = CELLS_PER_REPLICATE["ijcai-v3"]   # historical name (v3 campaigns)


def campaign_protocol_version(name: str | None) -> str:
    """The research-protocol version a frozen campaign belongs to (the current version otherwise)."""
    return CAMPAIGN_PROTOCOL_VERSION.get(name or "", IJCAI_RESEARCH_CONFIG_VERSION)


def evaluation_cells_per_replicate(name: str) -> int:
    return CELLS_PER_REPLICATE[campaign_protocol_version(name)]


def frozen_campaign_spec(name: str) -> CampaignSpec:
    """The frozen spec of a v4 (Reduced-3/-4/-5) or v3 (P1+-03/-02/-01) campaign:
    3 replicates, 4,096 continuation steps, P1+ controls on Medium and Hard; the
    families are those of the campaign's protocol version."""
    from marla.campaign.protocol import CONTINUATION_PPO_SCHEDULE, PROTOCOL_DIFFICULTIES

    if name not in FROZEN_CAMPAIGNS:
        raise ValueError(f"unknown frozen campaign {name!r} (known: {sorted(FROZEN_CAMPAIGNS)})")
    return package_spec("P1+", name=name, replicates=3, test_episodes=FROZEN_CAMPAIGNS[name],
                        validation_episodes=FROZEN_VALIDATION_EPISODES, pretraining_steps=FROZEN_PRETRAINING_STEPS,
                        continuation_steps=CONTINUATION_PPO_SCHEDULE["total_environment_steps"],
                        difficulties=PROTOCOL_DIFFICULTIES[campaign_protocol_version(name)])


def validate_frozen_plan(jobs: list[Job], name: str) -> list[str]:
    """:func:`validate_plan` plus the frozen-campaign checks: budgets, cells, LLM-free
    validation and calibration, matched continuations, no blockers or pending values
    other than the calibration records (measured during the campaign)."""
    from marla.campaign.protocol import CONTINUATION_PPO_SCHEDULE

    spec = frozen_campaign_spec(name)
    problems = validate_plan(jobs)
    by_id = {j.job_id: j for j in jobs}
    for j in jobs:
        if j.kind == "pretrain" and j.steps != spec.pretraining_steps:
            problems.append(f"{j.job_id}: pretraining steps {j.steps} != {spec.pretraining_steps}")
        if j.kind in ("independent", "assisted") and j.steps != CONTINUATION_PPO_SCHEDULE["total_environment_steps"]:
            problems.append(f"{j.job_id}: continuation steps {j.steps} != 4096")
        if j.blockers:
            problems.append(f"{j.job_id}: blocked: {j.blockers}")
        extra = set(j.pending_parameters) - {"condition_b_calibration_records"}
        if extra:
            problems.append(f"{j.job_id}: pending parameters {sorted(extra)}")
        if j.kind == "calibration" and j.llm:
            problems.append(f"{j.job_id}: the condition B calibration must not need the LLM")
        if j.kind == "evaluation" and j.split == "validation" and j.llm:
            problems.append(f"{j.job_id}: redundant LLM validation job")
    for d in spec.difficulties:
        for r in range(spec.replicates):
            pair = [by_id[f"{k}_{d}_r{r}"] for k in ("independent", "assisted")]
            if pair[0].depends_on != pair[1].depends_on or pair[0].steps != pair[1].steps or (
                    pair[0].seeds != pair[1].seeds):
                problems.append(f"{d}_r{r}: continuations differ in parent, budget or seeds")
    test_cells: dict = {}
    for j in jobs:
        if j.kind == "evaluation" and j.split == "test":
            test_cells.setdefault(j.replicate, []).append(j)
            if j.episodes != spec.test_episodes:
                problems.append(f"{j.job_id}: {j.episodes} test episodes != {spec.test_episodes}")
        if j.kind == "evaluation" and j.split == "validation" and j.episodes != spec.validation_episodes:
            problems.append(f"{j.job_id}: {j.episodes} validation episodes != {spec.validation_episodes}")
    expected_cells = evaluation_cells_per_replicate(name)
    for r in range(spec.replicates):
        n = len(test_cells.get(r, []))
        if n != expected_cells:
            problems.append(f"replicate {r}: {n} test evaluation cells != {expected_cells}")
    stray = sorted({j.difficulty for j in jobs} - set(spec.difficulties))
    if stray:
        problems.append(f"jobs on difficulties outside the {campaign_protocol_version(name)} campaign: {stray}")
    for d in spec.difficulties:
        test_rows = {(j.seeds.get("collection"), j.seeds.get("first_rows")) for j in jobs
                     if j.kind == "evaluation" and j.split == "test" and j.difficulty == d}
        if len(test_rows) != 1:
            problems.append(f"{d}: test cells do not share one paired test subset: {sorted(map(str, test_rows))}")
    return problems


def validate_seed_capacity(name: str, seeds_dir=None, assumption: str = "conservative") -> list[str]:
    """Every replicate's training stream must hold the seeds its pretraining and both
    continuations consume under the ``assumption`` episode length (default: the
    conservative one -- short episodes, the most seeds). Exhaustion is an error at run
    time (``on_exhaustion: error``); this check makes it a planning error instead."""
    import yaml

    from marla.campaign import seed_capacity
    from marla.scenarios import benchmark_dir

    spec = frozen_campaign_spec(name)
    root = benchmark_dir()
    seeds = Path(seeds_dir) if seeds_dir is not None else root / "seeds"
    registry = yaml.safe_load((root / "benchmark.yaml").read_text(encoding="utf-8"))
    problems = []
    for family in spec.difficulties:
        inv = seed_capacity.inventory(seeds, family, int(registry["families"][family]["horizon"]))
        req = seed_capacity.requirement(inv, spec.replicates, spec.pretraining_steps, spec.continuation_steps,
                                        assumption)
        for r in range(spec.replicates):
            have = inv.streams.get(r, 0)
            if have < req.per_stream_required:
                problems.append(f"{family} stream {r}: {have} certified seeds < {req.per_stream_required} required "
                                f"({assumption} episode length {req.episode_length:.2f})")
        if inv.requested_seed_overlap or inv.fingerprint_duplicates:
            problems.append(f"{family}: duplicate requested seeds or fingerprints in the training list")
        for pair, counts in seed_capacity.cross_split_overlap(seeds, family).items():
            if any(counts.values()):
                problems.append(f"{family}: {pair} overlap {counts}")
    return problems


def _run_dir_token(jobs: list[Job]) -> str | None:
    for j in jobs:
        if j.kind == "pretrain" and j.outputs:
            parts = j.outputs[0].split("/")
            if len(parts) > 2 and parts[0] == "runs" and parts[1].startswith("ijcai_"):
                return f"runs/{parts[1]}/"
    return None


def validate_fallback_nesting(primary: list[Job], fallback: list[Job]) -> list[str]:
    """A fallback plan must be the primary plan with fewer test episodes per cell
    (a deterministic prefix of the same frozen test list): the same jobs, the same
    dependencies, checkpoints, seeds and controls; only test-episode counts shrink."""
    problems = []
    a, b = {j.job_id: j for j in primary}, {j.job_id: j for j in fallback}
    # run directories are named after the campaign (runs/ijcai_<campaign>/...): that is the
    # one expected path difference, so it is factored out before comparing
    tokens = [_run_dir_token(primary), _run_dir_token(fallback)]

    def _norm(job_dict: dict) -> dict:
        text = json.dumps(job_dict, sort_keys=True)
        for t in tokens:
            if t:
                text = text.replace(t, "runs/ijcai_<campaign>/")
        return json.loads(text)

    if set(a) != set(b):
        problems.append(f"job sets differ: only primary {sorted(set(a) - set(b))[:5]}, "
                        f"only fallback {sorted(set(b) - set(a))[:5]}")
    for jid in sorted(set(a) & set(b)):
        x, y = _norm(a[jid].as_dict()), _norm(b[jid].as_dict())
        if a[jid].kind == "evaluation" and a[jid].split == "test":
            if not (y["episodes"] or 0) <= (x["episodes"] or 0):
                problems.append(f"{jid}: fallback evaluates more test episodes than the primary")
            if y["seeds"].get("first_rows") != y["episodes"] or y["seeds"].get("collection") != x["seeds"].get(
                    "collection"):
                problems.append(f"{jid}: fallback test rows are not a prefix of the primary's frozen test list")
            x = dict(x, episodes=None, seeds=dict(x["seeds"], first_rows=None))
            y = dict(y, episodes=None, seeds=dict(y["seeds"], first_rows=None))
        if x != y:
            problems.append(f"{jid}: differs beyond the test-episode count")
    return problems


def protocol_identity(campaign: str | None = None) -> dict:
    """Planner and research-protocol version; for a frozen campaign, the version it belongs to."""
    return {"planner_version": PLANNER_VERSION, "research_config_version": campaign_protocol_version(campaign)}
