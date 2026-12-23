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

Research configuration (``ijcai-v1``)
-------------------------------------

``examples/ijcai/independent.yaml`` and ``examples/ijcai/assisted.yaml`` are
the templates. :func:`marla.campaign.protocol.check_research_config` verifies a
config against the frozen design decisions. Two new configuration fields matter
here:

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
    are refused (``RecurrentInputMismatchError``). The previous *reward* is still
    a GRU input and includes the consultation cost (``-0.1`` after a
    consultation). Under conditions B and D, and during assisted training, the
    GRU therefore still sees when a consultation happened, indirectly.

Frozen seed collections
-----------------------

``environment.seed_collection`` makes a training run take every episode seed
from a frozen list (:mod:`marla.scenarios.seed_collection`). The list is named
by ``marla-benchmark://<family>_<split>.csv`` or by a path, and can be pinned by
SHA-256 and restricted to benchmark training streams. Environment streams
interleave without overlap. A run never falls back silently to generated seeds:
exhausting a stream is an error unless ``on_exhaustion: cycle`` is set
explicitly. Each episode checks that the environment reproduced the recorded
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
  inference time. Consultation stops once the budget is spent; there is no
  pacing and no obligation to spend it.

Condition B uses
:func:`marla.evaluation.checkpoint_eval.build_inference_assistance_policy`. It
loads an independent checkpoint strictly and copies every parameter into a
consultation-capable policy, verifying that each copy is equal. The run is
refused if the checkpoint already has consultation parameters, if the
configuration enables the previous-query input, or if the advisor's advice scale
is not fixed. The untrained gate and trust head exist but are never evaluated.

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

:mod:`marla.campaign.planner` builds the dry-run job graph and validates it.
:mod:`marla.campaign.job_configs` turns planned jobs into configs and evaluation
specs. :mod:`marla.campaign.statistics` provides paired replicate-level
statistics: a two-level paired bootstrap, sign-flip tests, Holm correction and
equal difficulty weighting. :mod:`marla.campaign.analysis` computes the RQ1–RQ3
metrics with training and evaluation episodes kept separate.
:mod:`marla.campaign.costs` produces the computational-cost estimates. The
planning scripts refuse to run when ``MARLA_CAMPAIGN_EXECUTE`` is set or when
given ``--execute``, ``--launch`` or ``--run``.
