IJCAI research protocol
=======================

This page describes the configuration support, evaluation controls, metrics and
planning tools added for the MARLA IJCAI study. They run only in the synthetic
NASimEmu simulation benchmark. Nothing here launches an experiment by itself.

Research questions and conditions
---------------------------------

The frozen research questions, the four conditions and the five comparisons are
defined in :mod:`marla.campaign.protocol` (``RESEARCH_QUESTIONS``,
``CONDITIONS``, ``COMPARISONS``):

.. list-table::
   :header-rows: 1

   * - Label
     - Identifier
     - Additional training
     - Evaluation
     - Trust
     - Advice scale
   * - A
     - ``baseline``
     - independent
     - no consultation
     - --
     - --
   * - B
     - ``inference_assistance``
     - independent
     - predefined consultation
     - 0.5
     - ln 2
   * - C
     - ``assisted_autonomous``
     - assisted
     - no consultation (NO_QUERY)
     - --
     - --
   * - D
     - ``assisted_full``
     - assisted
     - learned consultation
     - learned
     - ln 2

A and B evaluate the same independently trained checkpoint, and C and D the
same assisted checkpoint. Both continuations of a replicate are warm-started
from the same pretrained parent. Evaluation never updates parameters.

Protocol version and campaigns (``ijcai-v4``)
---------------------------------------------

``IJCAI_RESEARCH_CONFIG_VERSION`` is ``ijcai-v4``. This version is the
2026-12-24 protocol amendment, Reduced 3. The scientific campaign covers
**Medium, Hard and Very Hard** (``ACTIVE_DIFFICULTIES``) with 40 test episodes
per evaluation cell. Easy was removed for computational and deadline reasons
only, before any campaign outcome existed. Easy remains a certified benchmark
family for diagnostic and historical use (``DIFFICULTIES`` keeps all four
families, and its order still derives the per-difficulty experiment seeds, so
the retained families keep their v3 seeds). Everything else is ``ijcai-v3``
unchanged: conditions, comparisons, P1+ controls on Medium and Hard,
architecture, Plan Maker, cache, PPO schedule, allowance and condition B
calibration.

The frozen campaigns live in :mod:`marla.campaign.planner`. Each one records the
protocol version it belongs to (``campaign_protocol_version``,
``protocol_identity(campaign)``, and the ``research_config_version`` field of
the run provenance):

.. list-table::
   :header-rows: 1

   * - Campaign
     - Protocol
     - Role
     - Difficulties
     - Test episodes per cell
     - Training jobs
     - Test cells
   * - ``Reduced-3``
     - ``ijcai-v4``
     - primary
     - Medium, Hard, Very Hard
     - 40
     - 27
     - 54
   * - ``Reduced-4``
     - ``ijcai-v4``
     - first fallback
     - Medium, Hard, Very Hard
     - 30
     - 27
     - 54
   * - ``Reduced-5``
     - ``ijcai-v4``
     - emergency fallback
     - Medium, Hard, Very Hard
     - 20
     - 27
     - 54
   * - ``P1+-03`` / ``P1+-02`` / ``P1+-01``
     - ``ijcai-v3``
     - historical (not active)
     - all four
     - 50 / 40 / 20
     - 36
     - 66

The fallbacks are the primary plan with fewer test episodes per cell. Each
fallback's test rows are a deterministic prefix of the same frozen test list,
as checked by :func:`~marla.campaign.planner.validate_fallback_nesting`.
:func:`~marla.campaign.planner.validate_frozen_plan` additionally rejects jobs
on a difficulty outside the campaign's protocol, and any test cell that does
not share its difficulty's paired test subset.

Benchmark certification
-----------------------

Every row of a frozen benchmark seed list is a realization that
:class:`marla.scenario.benchmark.Certifier` accepted when the list was built
(``build_pool``/``scan_pool`` admit a seed only if ``certify(seed).accepted``
and its canonical fingerprint is new). Acceptance requires all of:

1. the family rules: target count in range, and every target-bearing subnet
   holds a target;
2. static solvability of the realized network
   (:func:`marla.scenario.solvability.check_solvability`: ``PROVEN_SOLVABLE``,
   i.e. a firewall-permitted path to ROOT on every sensitive host);
3. a ground-truth completion witness replayed action by action through a
   fresh ``NasimEmuAdapter`` reset with the same seed: every action is legal
   and succeeds, ``objective_satisfied()`` holds (ROOT on *all* sensitive
   hosts, NASimEmu ``Network.all_sensitive_hosts_compromised``; USER access
   does not count), and FINISH then terminates successfully;
4. the witness plus FINISH fits in the family horizon
   (``witness_informed_length + 1 <= H``).

The guarantee is joint objective feasibility within the episode limit for the
exact realization MARLA plays for that seed. Exploits and privilege
escalations have probability 1.0 in all four families, so the replay is
deterministic. The witness uses hidden ground truth (it knows which hosts to
attack), so it is a feasible length, not a proven shortest one, and says
nothing about whether a learning agent succeeds. Firewall directions are
taken from the per-direction service sets (an empty set closes that
direction). The scenario plotter's "bidirectional" link label refers to
topology adjacency only.

Full per-candidate certificate records of the original 1,300-entry pools
(2026-12-14) are kept in the research study directory. The 2026-12-24
training-stream extensions were admitted by the same unchanged ``certify``;
their per-row certificate records were not retained, but their rows record
the admitting witness length. ``marla scenario benchmark-seeds REGISTRY
FAMILY --verify`` reproduces every listed realization, and ``--recertify``
re-runs every full certificate.

Research configuration (``ijcai-v4``, unchanged since ``ijcai-v3``)
-------------------------------------------------------------------

``examples/ijcai/independent.yaml`` and ``examples/ijcai/assisted.yaml`` are
the templates (``protocol_version: '2'``).
:func:`marla.campaign.protocol.check_research_config` verifies a config against
the frozen design decisions. The following configuration fields matter here:

``policy.advice_scale``
    ``mode: fixed`` with ``value: 0.6931471805599453`` (ln 2) makes the advice
    scale a buffer (``advice_scale.fixed_alpha``) rather than a parameter. It is
    deterministic, independent of the initialization seed, excluded from the
    optimizer, and saved in checkpoint metadata. ``mode: learned`` (the default)
    keeps the historical learned ``alpha_bar``. A checkpoint is refused when
    loaded into a policy with different advice-scale semantics
    (``AdviceScaleMismatchError``).

``policy.recurrent.previous_query_input``
    ``false`` removes the previous-consultation indicator from the GRU input in
    every condition (``true`` is the historical default). Mismatched checkpoints
    are refused (``RecurrentInputMismatchError``).

``policy.recurrent.previous_reward_input``
    Which reward the GRU receives as its previous-reward input.
    ``training`` (the historical default) is the training reward: the NASimEmu
    reward, including the FINISH reward, minus the consultation cost (0.1 after
    a consultation). Under ``training`` the GRU therefore still sees, indirectly,
    when a consultation happened. ``environment`` (the IJCAI setting, required
    by ``check_research_config``) is the NASimEmu reward alone, FINISH reward
    included. Consultation expenditure then appears only in the PPO objective,
    which is unchanged: returns, advantages and the consultation cost of 0.1 are
    the same under both settings. With ``environment``, two episodes with the
    same observations, actions and environment rewards give the GRU identical
    inputs whether or not anyone consulted. The checkpoint metadata
    (``recurrent_input_semantics``) records the setting. Checkpoints saved before
    the field existed are read as ``training``, never silently reinterpreted. A
    consultation-capable checkpoint is refused by a policy with a different
    setting. An independent checkpoint has no consultation parameters and is
    accepted by either. Condition B requires ``environment``.

``agents[plan_maker].model``
    The IJCAI configurations pin ``Qwen/Qwen3.5-9B`` at revision
    ``c202236235762e1c871ad0ccb60c8ee5ba337b9a`` (BF16, greedy decoding, static
    KV cache of 12,288 tokens -- IJCAI configurations only, verified
    2026-12-24; requests that do not fit fall back to the dynamic cache, are
    never truncated, and are recorded in ``plan_maker_kv_cache_path``). The
    repository-wide default model and cache length (8,192) are unchanged. This choice departs from the historical model benchmark's
    pre-registered eligibility rule, which selected Qwen3.8-27B on offline
    recommendation quality (top-1 productivity 0.88 against 0.72, AUC 0.80
    against 0.69). The 9B was adopted for the campaign's computational budget,
    and the historical result is kept unchanged. The 9B's offline quality is
    lower, and its downstream effect on the RL agent is unmeasured.

Consultation budget
-------------------

The allowance is frozen at **90 GPU-seconds per episode**
(``RESOURCE_ALLOWANCE_GPU_SECONDS_PER_EPISODE``, decided 2026-12-24). It applies
to every consultation-enabled evaluation (B, D and every P1+ control) at every
difficulty. D is never paced: its learned gate decides, and the allowance only
refuses requests once it is exhausted. The allowance never applies to assisted
training.

``consultation_allowance_gpu_seconds`` is a **soft ceiling**. A request is
admitted while the remaining budget is positive. An admitted request always
completes, including its correction rounds, and is charged in full, so the
spend in an episode can exceed the allowance by less than one request. That
overrun is recorded (``budget_largest_single_charge_gpu_seconds``) and is
never presented as a strict maximum. The budget is charged in *equivalent
uncached* seconds: a cache hit is charged its recorded original latency, so a
condition gains no budget from an earlier condition having filled the cache.
``episodes.csv`` keeps the logical consultation count, the cache replays, the
physical inference seconds, the equivalent seconds and the unused allowance in
separate columns.

Condition B calibration
-----------------------

B's consultation probability is :math:`p_{B,d}=\min(1, B/\hat C_d)`.
:math:`B` is the per-episode allowance. :math:`\hat C_d` is the mean cost of
always consulting along *independent baseline validation* trajectories of
difficulty :math:`d`. :mod:`marla.campaign.calibration` defines the record
format (``ijcai-condition-b-calibration-v1``) and its validation. The source must
be the baseline condition, an independent checkpoint and the validation split.
Sources naming assisted training, condition D, test splits or Stage 7 are
rejected, as are success, return, trust or query-rate fields. The planner adds
one ``calibrate_condition_b_<difficulty>`` job after the baseline validation
jobs. Every B job, and every control that reuses B's budget, depends on it.
Job configs carry a ``PENDING`` placeholder until a validated record exists.
:func:`~marla.campaign.calibration.require_calibration` raises
``PendingDecisionError`` when the record is missing, so condition B cannot run
uncalibrated. The unrestricted regime keeps the calibrated probability and
removes only the expenditure ceiling.

The campaign's method is ``request_size_latency_model`` (decided 2026-12-24).
It is an offline job with no LLM call:

.. math::

   \hat C_d = \frac{1}{E_d}\sum_e \sum_t \hat L(K_{e,t}), \qquad
   \hat L(K) = m\,(aK + b)

* :math:`K_{e,t}` is the number of candidates the deterministic subnet
  routing would send at eligible decision :math:`t` of validation episode
  :math:`e` (``routing_candidate_action_count`` in ``decisions.csv``, recorded
  on every CONTINUE decision whether or not it was queried).
* :math:`a` and :math:`b` are a least-squares fit to measured 12,288-token
  fast-path latencies of the pinned Plan Maker.
* :math:`m` is the measured end-to-end multiplier (messaging, validation and
  accounting on top of inference).

The :class:`~marla.campaign.calibration.LatencyModel` records the provenance of
both measurements (artifact path, SHA-256, time, number of requests), the
measured candidate range and its extrapolation policy. Interpolation inside the
range is linear. Outside it, ``error`` refuses the decision and ``linear``
extends the same line and counts every extrapolated decision in the record.
The calibration is deterministic. B's Bernoulli draws at evaluation come from
their own consultation stream.

P1+ controls
------------

The three P1+ controls run on Medium and Hard. They use D's assisted checkpoint
and the same allowance, candidates, evaluation seeds and consultation stream as
D. None of them trains anything. Each changes one factor:

* ``random_reference``: consults with B's calibrated :math:`p_{B,d}`; trust is
  learned.
* ``early_reference``: consults on every eligible decision until the allowance
  is exhausted (``StrategySpec(kind="early", until_budget_exhausted=True)``).
  It has no probability, threshold or cutoff of its own; trust is learned.
* ``fixed_trust_0.5``: the gate is learned; trust is fixed at 0.5.

:func:`marla.campaign.job_configs.overrides_from_spec` turns an executable spec
into :class:`~marla.evaluation.overrides.EvaluationOverrides`. It refuses
pending fields and unknown keys.

Execution provenance
--------------------

Every IJCAI training job writes ``ijcai_provenance.json`` in its run directory
(:func:`marla.campaign.provenance.training_provenance`). Every evaluation run
written by :mod:`marla.campaign.executor` carries the same block in
``eval_meta.json``. The block records:

* the executing code: the commit of the checkout the imported ``marla`` comes
  from (also when launched from another directory), its branch, whether it is a
  linked worktree, and its dirty flag;
* the research protocol version and the job (campaign, id, kind, difficulty,
  replicate);
* the config hash and the benchmark identity (SHA-256 of ``benchmark.yaml``,
  the scenario files and every seed list, plus a combined digest);
* the configured seed collection;
* the Plan Maker model, its tokenizer revision and the static KV-cache
  capacity;
* for training: the effective PPO schedule and the parent checkpoint (path and
  SHA-256);
* for evaluation: the source checkpoint's SHA-256, the overrides, the
  allowance and the condition B calibration artifact (path, SHA-256, Ĉ and
  probability).

Physical and logical consultation costs, the cache path and the fallback rate
are summarised from ``decisions.csv`` (``consultation_resources``). The
executor refuses to run unless ``MARLA_CAMPAIGN_EXECUTION_AUTHORIZED`` names
the spec's campaign. It is reached only through ``marla campaign evaluate``,
and the condition B calibration only through ``marla campaign calibrate``
(:doc:`cli`). Both commands run one job when invoked and schedule nothing.

Frozen seed collections
-----------------------

``environment.seed_collection`` makes a training run take every episode seed
from a frozen list (:mod:`marla.scenarios.seed_collection`). The list is named
by ``marla-benchmark://<family>_<split>.csv`` or by a path, and can be pinned by
SHA-256 and restricted to benchmark training streams. Environment streams
interleave without overlap. A run never falls back silently to generated seeds:
exhausting a stream is an error unless ``on_exhaustion: cycle`` is set
explicitly. The campaign uses ``on_exhaustion: error``
(``TRAINING_SEED_EXHAUSTION_POLICY``). Training streams 0-2 of every family
were extended on 2026-12-24 to the conservative P1+ requirement (easy 19,000,
medium 9,000, hard 7,000, very hard 6,000 seeds per stream), and
:func:`marla.campaign.planner.validate_seed_capacity` checks each frozen
campaign against the lists before launch. Each episode checks that the environment reproduced the recorded
realization seed. The schedule state is checkpointed so that a resumed run
continues exactly where it stopped.

``start_after_warm_start: true`` makes a warm-started continuation start at the
first index after every position its parent consumed, read from the parent
checkpoint. Both continuations of a replicate therefore share one unused seed
region.

Evaluation controls
-------------------

:class:`marla.evaluation.overrides.EvaluationOverrides` supports:

* ``query_mode="never"``: no consultation and no Plan Maker, as in condition C;
* ``query_mode="predefined"`` with a :class:`~marla.evaluation.consultation_strategy.StrategySpec`:
  random, early or entropy-based consultation. The strategy's parameters must be
  given explicitly; there are no defaults;
* ``gate_available=False``: the Query Gate is never evaluated, as in condition B;
* ``fixed_trust``: β is fixed and the trust head is never evaluated;
* ``advice_application="ignore"``: the Plan Maker is consulted but its advice
  is discarded (a diagnostic);
* ``consultation_allowance_gpu_seconds``: a per-episode budget of measured
  inference time (a soft ceiling, see below). Consultation stops once the
  budget is spent; there is no pacing and no obligation to spend it.

Condition B uses
:func:`marla.evaluation.checkpoint_eval.build_inference_assistance_policy`. It
loads an independent checkpoint strictly and copies every parameter into a
consultation-capable policy, verifying that each copy is equal. The run is
refused if the checkpoint already has consultation parameters, if the
configuration enables the previous-query input or uses the training reward as
the previous-reward input, or if the advisor's advice scale is not fixed. The untrained gate and trust head exist but are never evaluated.

Consultation decisions use their own random stream
(``consultation_stream_seed``), separate from action and FINISH sampling.
Conditions evaluated with the same sampling seed therefore share common random
numbers until their trajectories diverge.

Metrics
-------

``decisions.csv`` adds the following columns:

* conditional ordinary-action entropy before and after advice, raw and
  normalized;
* the number of ordinary actions;
* total-variation distance and KL divergence between the distributions before
  and after advice;
* whether the top action changed;
* the number of distinct recommendation scores and the size of the tie at the
  top score;
* probability mass on the top-scored recommendation set, before and after
  advice;
* tie-aware adoption (``adopted_top_set``), plus the historical first-index
  variant;
* the effective advice weight β·α;
* the source of each query decision;
* budget refusals and remaining budget;
* Plan Maker cache hits.

``episodes.csv`` records the requested seed and realization seed, the
collection index and split, the scenario fingerprint, and per-episode budget
use. :mod:`marla.metrics.resource_accounting` keeps measured wall-clock time,
CPU time, GPU allocation time, sampled GPU utilization and equivalent inference
cost separate, and documents how cache hits, failures and retries are counted.

Planning and analysis
---------------------

:mod:`marla.campaign.planner` builds the dry-run job graph and validates it,
rejecting duplicate jobs and B jobs without a calibration dependency.
Experimental packages (``package_spec``):

* ``P1``: the four conditions, the campaign's difficulties and the five comparisons;
* ``P1+``: P1, plus random and early consultation on the assisted checkpoint
  (see "P1+ controls") and fixed trust 0.5 in D. These controls run on
  Medium and Hard only, reuse the trained checkpoints and need no extra
  training. RQ3 is evaluated at the selected allowance only;
* ``P2``: P1+, plus two additional allowance levels for B and D;
* ``P3``: P2, plus the entropy reference, the advice-ignored diagnostic, B's
  trust sensitivity and unrestricted B and D.

One PPO update consumes 1,024 transitions (4 environments × 256 steps).
Pretraining keeps the template schedule: 4 epochs of 64-step sequences in
minibatches of 8 (8 optimizer steps per update) with the learning rate decaying
linearly to 0.

Both continuations of a replicate (independent and assisted) use the same frozen
schedule, B1/F1 (``CONTINUATION_PPO_SCHEDULE``, decided 2026-12-24):

* 4,096 transitions in 4 updates;
* 4 epochs over minibatches of 4 sequences × 64 steps, which gives 4 minibatches
  per epoch, 16 optimizer steps per update and 64 in total;
* a constant learning rate of 3e-4, so the last update still learns at full
  rate;
* sample reuse 4.

The schedule has no per-component learning rates and no extra losses, and
gradient clipping is unchanged. :func:`marla.campaign.job_configs.training_config`
applies it to continuation jobs only. It verifies the result against the frozen
schedule and records it in ``experiment.labels`` (``ppo_schedule``,
``ppo_optimizer_steps``, ``ppo_minibatch_sequences``, ``ppo_scheduler``).

:mod:`marla.campaign.job_configs` turns planned jobs into configs and evaluation
specs. :mod:`marla.campaign.seed_capacity` checks the frozen training seed lists
against a workload: pretraining plus both continuations sharing one region,
existing consumption, missing streams, and cross-split overlap.
:mod:`marla.campaign.statistics` provides paired replicate-level statistics: a
two-level paired bootstrap, sign-flip tests and Holm correction, with equal
difficulty weighting. Sign-flip tests are exact up to 16 units and use Monte
Carlo resampling beyond that, so pooled tests over more than 16 replicate ×
difficulty units are supported. :mod:`marla.campaign.analysis` computes the
RQ1–RQ3 metrics, keeping training and evaluation episodes separate.
:mod:`marla.campaign.costs` produces the computational-cost estimates. The
planning scripts refuse to run when ``MARLA_CAMPAIGN_EXECUTE`` is set or when
given ``--execute``, ``--launch`` or ``--run``.
