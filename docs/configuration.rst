Configuration reference
=========================

Every MARLA experiment is described by one YAML file, validated against the
schema in :mod:`marla.config.models` (Pydantic, ``extra="forbid"`` --
unknown keys fail fast rather than being silently ignored). This page
documents every field and its accepted values; ``examples/baseline.yaml``
and ``examples/assisted.yaml`` are the same schema with inline comments,
production-realistic settings, and worked examples of both variants. The
recommended research configuration is described at the end of this page
(`Recommended research configuration`_).

Top level
---------

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Field
     - Type / values
     - Notes
   * - ``schema_version``
     - ``"1.0"``
     - Only supported value today.
   * - ``experiment``
     - see `experiment`_
     -
   * - ``execution``
     - see `execution`_
     -
   * - ``device``
     - ``cpu`` \| ``gpu`` \| ``auto`` (default)
     - See `Device resolution`_.
   * - ``xmpp``
     - see `xmpp`_
     -
   * - ``environment``
     - see `environment`_
     -
   * - ``objective``
     - see `objective`_
     -
   * - ``policy``
     - see `policy`_
     -
   * - ``consultation``
     - see `consultation`_
     -
   * - ``rl_orchestrator``
     - see `Agent identities`_
     -
   * - ``gatekeeper``
     - see `Agent identities`_
     - Optional.
   * - ``agents``
     - list, see `Plan Maker agents`_
     - Default ``[]``.
   * - ``metrics``
     - see `metrics`_
     - Has defaults.
   * - ``reproducibility``
     - see `reproducibility`_
     - Has defaults.
   * - ``carbon``
     - see `carbon`_
     - Has defaults; ``enabled: false`` unless turned on explicitly.
   * - ``warm_start``
     - see `warm_start`_
     - Default: no warm start (random initialization).

experiment
~~~~~~~~~~

- ``name`` (str, required): experiment name; also the default run
  directory grouping under ``metrics.output_directory``.
- ``run_id`` (str, optional): unique ID for this specific run.
  **Mandatory** when ``execution.mode: distributed`` (every process in the
  same distributed run must share it); optional for local runs (falls back
  to ``name``).
- ``phase``: ``training`` (default) or ``evaluation``. Reserved for a
  future evaluation-only run mode; not yet consumed by the runtime.
- ``seed`` (int, required): base random seed. Episode seeds increment from
  this value as training progresses (see :class:`marla.learning.rollout.RolloutCollector`):
  environment stream ``i`` plays scenario seeds ``seed + i * 10_000_000 + k``
  for its ``k``-th episode. Runs with *nearby* seeds therefore train on
  almost the same sequence of scenario realizations, shifted by
  ``|seed_a - seed_b|`` episodes: in
  ``research/comparisons/marla_exploration_and_efficiency`` the runs seeded
  11, 12 and 13 shared 90-99.9 % of their training episode seeds, so they
  differed in initialization and action sampling but hardly in training
  data. For independent replicates, space seeds by more than the number of
  episodes a stream plays (e.g. 100003, 200003, 300003; keep them below
  ``10_000_000`` so they cannot reach another stream's range). Evaluation
  seeds (``1_000_000_000 + i`` for periodic evaluation) never overlap
  training seeds.

execution
~~~~~~~~~

- ``mode``: ``local`` or ``distributed``.

  - ``local``: every configured agent runs in one process, one shared
    ``asyncio`` event loop. Which XMPP server they talk through is set by
    ``embedded_xmpp_server`` below.
  - ``distributed``: one ``marla run ... --agent <alias-or-jid>`` process
    per agent (or group of agents), connecting to a real, externally
    reachable XMPP server. Requires ``experiment.run_id``. See
    :doc:`architecture`'s distributed-mode section.

- ``embedded_xmpp_server`` (bool, default ``true``; local mode only,
  ignored in distributed mode): local mode's transport choice.

  - ``true`` -- ``marla run`` starts SPADE's embedded ``pyjabber`` server
    on ``localhost:5222``. Zero external setup; the behavior of every
    config that omits this field. Fully reliable for the baseline variant;
    see the README's known-limitations section for the assisted variant.
  - ``false`` -- no embedded server is started. Every agent connects to an
    external XMPP server (Prosody, ejabberd, ...) that must already be
    running, serve the agents' JID domain on port 5222, and have their
    accounts created with the passwords held in each ``password_env``
    variable. Recommended for long assisted runs. Config validation then
    requires every agent JID's domain to equal ``xmpp.server`` (see
    `xmpp`_ below).

  Either way this is still *local* execution: all agents run in this one
  process, ``policy.ppo.num_envs > 1`` and ``marla run --resume`` work
  exactly as before, and training decision/learning semantics are
  identical -- only the owner of the XMPP server changes. It is not
  distributed execution.

  ``config_hash`` (``metadata.json``, checkpoints): the default ``true``
  -- whether written explicitly or omitted -- is left out of the hash, so
  every config written before this field existed keeps its exact hash.
  ``false`` is hashed, so an external-XMPP run never shares a hash with
  the otherwise-identical embedded-server run: transport ownership is part
  of a run's provenance (wall-clock, failure behavior).

  An embedded server cannot start while something else (e.g. Prosody)
  already listens on ``localhost:5222`` -- stop that server, or set
  ``false``.

xmpp
~~~~

- ``server`` (str, required): the XMPP domain the agents' JIDs belong to
  -- ``localhost`` for the embedded server, or the domain your external
  server hosts.

  This field does **not** redirect connections. SPADE connects each agent
  to the host named by *its own JID's domain* (port 5222); ``xmpp.server``
  is never used to choose where an agent connects. It is a declaration of
  the domain the JIDs are expected to use:

  - With ``execution.mode: local`` and ``embedded_xmpp_server: false``,
    validation rejects any agent (``rl_orchestrator``, ``gatekeeper``,
    every ``agents[]`` entry) whose JID domain differs from
    ``xmpp.server`` (case-insensitive; a JID resource is ignored). This
    check applies only when ``xmpp.server`` is a plain DNS name or IPv4
    address; any other form (``host:port``, an IPv6 literal, a URL) is
    not interpreted and is left unchecked.
  - In embedded mode and in distributed mode the JIDs are not checked
    against this field (unchanged behavior) -- keep them consistent
    yourself.

  To reach a server on another host, put that host's domain in the JIDs
  (and here); DNS for that domain must resolve to the server.

environment
~~~~~~~~~~~

- ``mode``: ``simulation`` (only supported value).
- ``scenario`` (str, required): a NASimEmu scenario, in one of three forms
  (see :mod:`marla.scenarios.uri`):

  - ``marla://<filename>``, e.g.
    ``marla://sm_entry_user_three_subnets.solvable.v2.yaml`` -- a
    MARLA-owned, pre-validated scenario packaged with MARLA itself.
    Resolves identically regardless of the current working directory, the
    config file's location, or how MARLA is installed (source checkout,
    editable install, or a built wheel) -- never relative to a filesystem
    path. This is what ``marla init`` and every ``examples/``/
    ``research/aamas2027/configs/`` config use, and what a saved run
    directory's ``config.yaml`` keeps (never rewritten to a materialized
    path).
  - A value ending in ``.yaml`` -- a path to a static scenario file,
    resolved relative to the config file's directory if not absolute.
  - Any other string -- the name of a procedurally generated benchmark
    NASimEmu resolves at runtime.
- ``max_episode_steps`` (int > 0, required): episode truncation limit.
  NASimEmu itself never internally terminates a non-FINISH action (see
  :mod:`marla.environment.nasimemu_adapter`), so this is the only thing
  bounding an episode that never reaches FINISH.

objective
~~~~~~~~~

- ``type``: ``capture_target`` (only supported value) -- NASimEmu's native
  goal (all sensitive/value hosts compromised).
- ``description`` (str, required): free-text objective description, sent
  to the Plan Maker verbatim as context.

FINISH reward (applied only on the transition where the agent explicitly
selects FINISH; rooting the last target with any other action earns only
NASimEmu's own reward for that action, and every non-FINISH action keeps
NASimEmu's original reward). With :math:`N \ge 1` sensitive targets in the
episode's scenario instance and :math:`M` of them still lacking ROOT access
when FINISH is selected:

.. math::

   R_{\text{FINISH}} =
   \begin{cases}
   r_{\text{success}}, & M = 0 \text{ (successful FINISH)}\\
   b + c \cdot \dfrac{M}{N}, & M > 0 \text{ (premature FINISH)}
   \end{cases}
   \qquad\text{defaults: } r_{\text{success}} = +5,\; b = -2,\; c = -3

- ``successful_finish_reward`` (float >= 0, default ``5.0``):
  :math:`r_{\text{success}}`.
- ``premature_finish_base_reward`` (float <= 0, default ``-2.0``): :math:`b`,
  the penalty for finishing with any target missing.
- ``premature_finish_missing_fraction_coefficient`` (float <= 0, default
  ``-3.0``): :math:`c`, scaled by the *fraction* :math:`M/N` of targets still
  missing.

With the defaults:

=====  ========  ==========================
``N``  ``M``     :math:`R_{\text{FINISH}}`
=====  ========  ==========================
any    0         +5
1      1         -5
2      1         -3.5
3      2 / 1     -4 / -3
4      2 / 1     -3.5 / -2.75
any    ``N``     -5 (no target rooted)
=====  ========  ==========================

**What counts as captured.** A target counts only once it has ROOT access;
USER access does not count, and non-sensitive hosts never enter the
calculation (both counts come from
:meth:`NasimEmuAdapter.sensitive_target_status <marla.environment.nasimemu_adapter.NasimEmuAdapter.sensitive_target_status>`).

**Normalization by target count.** The premature penalty depends on the
fraction of targets still missing, not on their absolute number, and the
successful reward is a constant. Scenarios of every size therefore share the
same FINISH-reward range: exactly ``+5`` for a successful FINISH, and between
``-2`` (almost done) and ``-5`` (nothing rooted) for a premature one. A
4-target scenario's successful FINISH earns the same ``+5`` as a 1-target
scenario's; NASimEmu's own rewards for rooting each sensitive host still
scale with the number of targets.

**Obsolete parameters.** The earlier per-target parameters
(``successful_finish_reward_per_target``,
``premature_finish_reward_per_remaining_target``) and the even older fixed
ones (``completion_reward``, ``completion_reward_per_target``,
``premature_finish_penalty``, ``premature_finish_penalty_per_remaining_target``)
are rejected with an error naming the replacement fields; they are never
silently applied or translated.

FINISH terminates the episode (no NASimEmu action is executed). The FINISH
reward enters ``nasimemu_reward``/``benchmark_return`` once; for assisted
agents the consultation cost is subtracted only in the training reward, and
FINISH itself never consults the Plan Maker or costs a consultation. Baseline
and assisted agents use the same reward calculation. No target-state
information is added to the agent's observations.

**Zero-target instances.** The objective needs at least one sensitive target
-- with none, "all targets rooted" is vacuously true and :math:`M/N` is
undefined. ``marla run``'s preflight rejects a scenario that has no sensitive
target on any realization. NASimEmu draws each host's sensitivity
independently, so a randomized scenario can occasionally generate an instance
without targets;
:meth:`NasimEmuAdapter.reset <marla.environment.nasimemu_adapter.NasimEmuAdapter.reset>`
discards such an instance and regenerates it from a seed derived
deterministically from the episode seed (episodes are conditioned on having
at least one target), and raises after 101 attempts.

**FINISH must be selected explicitly.** The reward is paid only on the FINISH
transition; an episode that roots every target but never selects FINISH ends
by time-limit truncation with no FINISH reward (``finish_reason:
truncated``; counted in ``timeout_rate``). FINISH is decided by the policy's
dedicated stop head, not by the ordinary-action softmax (see ``policy``
below and :doc:`architecture`).

**Plan Maker prompt and response caching.** FINISH is never a consulted
candidate: the Plan Maker is consulted only after the stop head chose
CONTINUE and scores ordinary actions only. The prompt still describes the
FINISH reward (from the run's ``objective`` values, carried in the advisory
request as ``objective.finish_reward``) for context. The prompt version is
``nasimemu-plan-maker-v4-hierarchical-stop``; it and the advisory objective
are part of the evaluation advisory-cache key, so responses cached under an
earlier prompt version or a different reward are never reused.

**Resuming checkpoints.** Checkpoints record the run's FINISH-reward
semantics (``finish_reward_semantics``: the formula version, ``3`` for this
reward, and its three parameters). ``marla run --resume`` refuses a
checkpoint whose recorded semantics differ from the resuming config's, so a
run can never silently continue under a different reward objective.
Checkpoints trained under the earlier per-target reward (version ``2``)
cannot be resumed at all; they can still be loaded for evaluation, which
never checks reward semantics.

**Comparing with earlier results.** This reward changes the training
objective, not only the reported numbers. Results trained under the earlier
per-target FINISH reward (``+N`` on success, ``-M`` otherwise) must not be
compared directly with results trained under this one without controlling
for the reward difference: ``finish_reward``, ``benchmark_return`` and
``training_return`` are on different scales, and the policies optimized
different objectives. ``native_return`` (NASimEmu's own rewards only) and the
behavioural rates (``successful_finish_rate``, ``premature_finish_rate``,
``timeout_rate``) are computed the same way under both, but still describe
policies trained for different objectives.

**Reward scale and PPO.** The default FINISH reward (``+5`` / ``-2`` to
``-5``) is on the scale of NASimEmu's own rewards (a rooted sensitive host is
worth about ``+10`` after NASimEmu's ``/10`` scaling, an action costs about
``-0.1``), so FINISH does not dominate value targets. FINISH is a true
terminal transition (GAE uses next value 0) and time-limit truncation is
bootstrapped from the critic. A timeout still earns no FINISH reward, while
a premature FINISH now costs at least ``2`` (about 20 actions' worth), so
monitor ``timeout_rate`` alongside ``successful_finish_rate``.

**Early-FINISH collapse is not ruled out.** In a scenario whose targets the
untrained policy rarely reaches, the stop head can learn to FINISH at the
first decision before the ordinary-action policy learns to reach a target, if
the untrained policy's mean return is below that of an immediate FINISH.
This reward makes an immediate FINISH more expensive (``-5`` instead of
``-N``), but the untrained policy's own premature FINISHes cost more too, so
it does not guarantee that such a collapse disappears. Comparing the
untrained policy's mean return with ``-5`` before training is a cheap check;
no reward shaping or action-cost change is applied to prevent the collapse.

policy
~~~~~~

- ``algorithm``: ``recurrent_ppo`` (only supported value).
- ``graph_encoder``:

  - ``type``: ``graphsage`` (only supported value).
  - ``hidden_size`` (int > 0): GraphSAGE layer width.
  - ``layers`` (int > 0): number of ``SAGEConv`` layers.
- ``action_encoder``:

  - ``hidden_size`` (int > 0): per-action embedding width.
  - ``action_type_embedding_size`` (int > 0): width of the learned
    embedding for the action-type categorical (service scan, exploit, ...).
- ``recurrent``:

  - ``hidden_size`` (int > 0): GRU hidden state width.
  - ``sequence_length`` (int > 0): max steps per truncated-BPTT chunk
    during PPO replay (see :mod:`marla.learning.ppo`); a chunk never spans
    an episode boundary regardless of this value.
  - ``visible_target_progress`` (bool, default ``True``): feed the
    3-dimensional visible-only sensitive-target-progress summary
    (:func:`marla.environment.visible_facts.compute_target_progress`) into
    the recurrent core alongside the graph embedding. See :doc:`metrics`'s
    ``decisions.csv`` section for the exact definition and anti-leak
    argument.
  - ``visible_subnet_exploration`` (bool, default ``False``): feed the
    2-dimensional visible-only known-subnet-exploration summary
    (``[fraction_known_subnets_scanned, any_known_subnet_unscanned]``,
    :func:`marla.environment.visible_facts.compute_exploration_progress`)
    into the recurrent core, appended after target progress, **and**
    include the per-subnet-node ``subnet_scan_completed`` GraphSAGE
    feature -- the same flag gates both, so disabling it never leaves the
    exploration signal reachable through the graph embedding either. Off
    by default to keep existing configs/checkpoints at version-3-equivalent
    behavior; see :doc:`metrics` for the full definitions and
    ``research/diagnostics/ppo_learnability/run_representation_ablation.py``
    for the v2/v3-target/v3-full ablation this flag, together with
    ``visible_target_progress``, exists to make possible. Changing either
    flag changes the recurrent core's/GraphSAGE's input width, so a saved
    checkpoint's flags must match the loading policy's exactly
    (:func:`marla.learning.checkpoint.load_checkpoint` rejects a mismatch
    before touching any state).
- ``ppo``:

  - ``total_environment_steps`` (int > 0): overall training budget, a
    GLOBAL count across every environment stream (see ``num_envs``
    below) -- the number of PPO updates run is
    ``ceil(total_environment_steps / (num_envs * steps_per_env))``.
  - ``num_envs`` (int >= 1, default ``1``): number of INDEPENDENT
    environment streams collected, under the same frozen policy, before
    one PPO update runs. Each stream gets its own environment instance,
    its own recurrent-hidden-state chain, and its own deterministically-
    derived RNG seed range; GAE is computed independently per stream
    before combining. ``num_envs=1`` is a single-stream collector with no
    other behavioral change. See
    ``research/diagnostics/multi_env_ablation/README.md`` for why
    ``num_envs=4`` is the current provisional research baseline, and
    :mod:`marla.learning.rollout` for the exact seed-derivation scheme.
  - ``steps_per_env`` (int > 0): environment transitions collected per
    PPO update, PER environment stream -- the effective batch size across
    all streams is ``num_envs * steps_per_env``.
  - ``epochs`` (int > 0): PPO passes over each collected batch.
  - ``minibatch_sequences`` (int > 0): sets the minibatch size in REAL
    transitions, ``minibatch_sequences * policy.recurrent.sequence_length``
    (the capacity of that many full-length sequence chunks). Each epoch
    shuffles whole chunks (a chunk never spans an episode and keeps its
    stored initial hidden state) and groups them into
    ``ceil(real_transitions / capacity)`` minibatches of approximately equal
    real-transition count, so the number of gradient steps per update does
    not depend on how fragmented the rollout's episodes are. Every real
    transition is used exactly once per epoch. Before v0.11.0 a minibatch
    was a fixed ``minibatch_sequences`` CHUNKS, so rollouts of very short
    episodes (one chunk per episode) ran up to ``sequence_length`` times
    more gradient steps on proportionally smaller minibatches.
  - ``gamma`` (0 < float <= 1): discount factor.
  - ``gae_lambda`` (0 <= float <= 1): GAE lambda.
  - ``clip_epsilon`` (float > 0): PPO clipping range.
  - ``value_coefficient`` (float >= 0): value-loss weight in the total loss.
  - ``query_entropy_coefficient`` (float >= 0): entropy bonus weight for
    the query gate, ``(1 - p_stop) * H(query)`` (assisted variant only;
    harmless if set for baseline).
  - ``action_entropy_coefficient`` (float >= 0): entropy bonus weight for
    the hierarchical stop/action decision, ``H(stop) + (1 - p_stop) *
    H(pi_action)`` (see :doc:`architecture`).
  - ``stop_entropy_coefficient`` (float >= 0 or null, default ``null``):
    null keeps ``action_entropy_coefficient`` for both parts of that
    entropy (exactly the objective above). Set, the bonus becomes
    ``stop_entropy_coefficient * H(stop) + action_entropy_coefficient *
    (1 - p_stop) * H(pi_action)``: the stop decision's pull towards
    ``p_stop = 0.5`` can be weakened or removed (``0.0``) without touching
    the ordinary-action exploration bonus. ``updates.csv`` reports the
    weight in force (``stop_entropy_coefficient``).
  - ``max_grad_norm`` (float > 0): gradient clipping norm.
  - ``optimizer``: only ``adam`` is supported -- an unrecognized ``type``
    is rejected rather than silently falling back to something else.
    ``learning_rate`` and ``scheduler`` live here (not directly under
    ``ppo``) since they are optimizer-level, not PPO-algorithm-level,
    concerns.

    - ``type``: ``adam`` (only supported value; never AdamW).
    - ``learning_rate`` (float > 0, required): Adam's initial learning
      rate.
    - ``eps`` (float > 0, default ``1.0e-5``): Adam's numerical-stability
      denominator term. Larger than torch's default (``1e-8``): PPO's
      advantage-scaled policy gradient is noisier than typical
      supervised-learning gradients, and this value (also used by OpenAI
      Baselines / CleanRL's PPO) improves numerical stability.
    - ``scheduler`` (required, no default -- every config must state its
      schedule explicitly): a PyTorch-native LR scheduler
      (:mod:`marla.learning.lr_scheduler`), stepped exactly once per
      COMPLETED PPO update (never per minibatch/epoch). Horizon-dependent
      types (``linear``/``cosine``) derive their horizon from
      ``ceil(total_environment_steps / (num_envs * steps_per_env)) - 1``
      -- the actual number of ``.step()`` calls the run will make, so the
      schedule reaches its endpoint exactly at the final PPO update
      regardless of batch size. Supported ``type`` values:

      - ``constant``: no scheduler -- the optimizer's ``learning_rate`` is
        used unchanged for the whole run.
      - ``linear``: decays from ``learning_rate`` to
        ``end_factor * learning_rate`` (required field, ``0 <= end_factor
        <= 1``), reaching ``end_factor`` exactly at the final update.
      - ``cosine``: cosine annealing from ``learning_rate`` down to
        ``eta_min`` (default ``0.0``), reaching it exactly at the final
        update.
      - ``step``: multiplies by ``gamma`` (required, ``0 < gamma <= 1``)
        every ``step_size`` (required, int > 0) PPO updates.
      - ``exponential``: multiplies by ``gamma`` (required,
        ``0 < gamma <= 1``) every PPO update.

      The actual current rate, scheduler type, and scheduler step count
      are recorded per update in ``updates.csv`` (``learning_rate``/
      ``scheduler_type``/``scheduler_step`` columns) and the rate is
      plotted in ``marla summarize``'s ``learning_rate.png``
      (:doc:`metrics`). Scheduler state (not just the optimizer's) is
      saved in every checkpoint and restored exactly on
      ``marla run --resume``.
  - ``critic_refinement_epochs`` (int >= 0, default ``0``): experimental.
    Extra value-head-only PPO passes run immediately AFTER the normal
    ``epochs``-pass actor+critic update, using the SAME rollout/GAE return
    targets (never Monte Carlo, oracle, or future-trajectory data) -- see
    :func:`marla.learning.ppo.critic_refinement`. Every parameter except
    the critic head's own two tensors is frozen for the duration of these
    extra passes, so the actor and shared backbone (``GraphEncoder``/
    ``ActionEncoder``/``RecurrentCore``) never change during refinement --
    only ``Critic.value_head`` does. Does not overload ``epochs``, which
    remains the actor+critic joint-update count, unchanged. Default ``0``
    is an exact behavioral no-op: every existing config/checkpoint is
    unaffected, and this remains ``0`` in every production/paper config
    unless a future experiment justifies changing it.
- ``completion_predictor`` (all fields optional): the auxiliary
  mission-completion predictor, a head on the recurrent state ``z_t``
  predicting whether every sensitive target currently has ROOT. Supervised
  during PPO updates with the simulator's decision-time
  ``objective_satisfied()`` label (training only -- never an observation or
  policy input); its probability is one input of the stop head.

  - ``enabled`` (bool, default ``true``): ``false`` removes the head and its
    loss and feeds the stop head a constant ``0`` instead (an ablation;
    recorded in checkpoints, a mismatch is rejected on load).
  - ``loss_coefficient`` (float >= 0, default ``0.1``): :math:`\lambda` in
    :math:`L = L_{\text{PPO}} + \lambda L_{\text{completion}}`.
  - ``positive_class_weight`` (``balanced`` or float > 0, default
    ``balanced``): BCE weight of completed (positive) states. ``balanced``
    uses ``n_negative / n_positive`` of the current minibatch, clamped to
    ``[1, max_positive_class_weight]`` (``1`` when the minibatch has no
    positive label). The weighted loss is normalized by the total sample
    weight, so reweighting changes the class balance, not the loss scale.
  - ``max_positive_class_weight`` (float >= 1, default ``10.0``): cap for
    ``balanced``.
- ``stop_head``:

  - ``initial_stop_probability`` (0 < float < 1, default ``0.05``): the stop
    head's output bias at initialization is ``logit(initial_stop_probability)``,
    so an untrained policy explores instead of stopping on half of its
    decisions. PPO trains the stop probability from there.
  - ``supervision`` -- optional completion-aware stopping supervision:
    ``enabled`` (bool, default ``false``) and ``loss_coefficient`` (float
    >= 0, default ``0.1``). Adds ``loss_coefficient * mean(-log sigma(s_t))``
    over the minibatch's decision states whose decision-time simulator label
    (``objective_satisfied_before_action``, the completion predictor's
    target) says the objective is complete and where CONTINUE was possible.
    The label is a training target only, never an input; incomplete states
    receive no "never FINISH" target, so PPO alone decides whether ending an
    incomplete mission can pay off; FINISH is never forced and the FINISH
    reward is unchanged. Keep the coefficient small relative to the PPO
    terms. ``updates.csv``: ``stop_supervision_loss`` (before the
    coefficient) and ``stop_supervision_states`` (null when disabled).
    ``require_all_visible_hosts_compromised`` (bool, default ``false``):
    supervise only completed states in which every visible host is already
    compromised. This removes completed states that still show
    uncompromised visible hosts. It does *not* remove the aliasing that
    matters most. An incomplete state in which every visible host is
    compromised and a target is still undiscovered looks exactly like a
    supervised completed state.

    Experimental status (``research/comparisons/marla_architecture_improvements``,
    3 seeds per condition, 200 held-out realizations):

    - With or without the restriction, supervision raised ``p_stop`` on
      completed states, but also caused premature FINISH in every
      multi-target scenario tested:

      - two visible hosts: 0.70 successful FINISH vs. 1.0 without
        supervision;
      - multi-target: 0.29-0.55 vs. 0.98;
      - scan-beneficial: 0.46-0.58 vs. 0.99.

    - Single-target and pivot (one target) were unaffected.

    Treat supervision as experimental and leave it disabled for missions
    with more than one target.
  - ``exploration_features`` -- optional exploration-aware stop head:
    ``enabled`` (bool, default ``false``). Adds two observable counts to the
    stop head's input, ``p_stop = sigma(f(z_t, c_hat_t, u_t))``:
    ``subnets_unscanned_total`` (known subnets -- subnets with at least one
    visible host -- from which no subnet scan has succeeded this episode)
    and ``subnets_unscanned_accessible`` (those of them holding a visible,
    reachable, compromised host with at least USER access, i.e. a host
    from which NASimEmu would accept a subnet scan now). A successful scan
    that discovers nothing still marks its subnet scanned; a failed scan
    does not. NASimEmu's scan result depends only on the scanning host's
    subnet, so subnet-level coverage loses nothing. The stop head receives
    ``u_t = [log1p(total), log1p(accessible)]`` (``log1p``: 0 stays 0 and
    large networks stay on a bounded scale) through a separate weight
    ``W_u`` added to its first layer's pre-activation. ``W_u`` is created
    as zeros without drawing random numbers, so enabling the feature
    leaves every other weight, the RNG stream and the initial ``p_stop``
    unchanged; PPO alone trains it. No auxiliary loss, label or stopping
    rule is added, undiscovered subnets are never counted, and the action
    scorer, critic, Query Gate and Plan Maker do not see ``u_t``. Recorded
    in checkpoints as ``stop_exploration_features``; a disabled block
    leaves ``config_hash`` unchanged.

  Deterministic calibration (evaluation only): greedy evaluation FINISHes
  when ``p_stop >= 0.5``.
  :func:`marla.evaluation.checkpoint_eval.evaluate_checkpoint` accepts
  ``stop_threshold`` (GREEDY only) to evaluate another threshold without
  changing the weights -- select it on validation realizations, never on
  the held-out test set, and report the 0.5 result alongside. The rule
  never reads the simulator's completion state.

  In the study above, a policy trained without supervision on the
  multi-target scenario was under-confident at 0.5. It completed the
  mission but rarely chose FINISH, with greedy successful FINISH at 0.05.
  Thresholds selected on validation (0.2-0.3) raised it to 0.97-1.0 in all
  3 seeds.
- ``action_evidence`` / ``action_history`` (each ``enabled``, bool, default
  ``false``): optional per-action context for the ordinary-action scorer,
  :math:`b_{t,i} = w^\top \tanh(W_z z_t + W_e e_{t,i} + W_x x_{t,i})`
  (:mod:`marla.environment.action_context`). ``action_evidence`` adds
  features relating each exploit/privesc's prerequisites to what has been
  observed about its target -- whether the target's services/OS/processes
  have been revealed, whether a required service/process was *not found by
  a completed scan* (never inferred from the absence of a scan), and the
  confirmed/unknown/contradicted prerequisite shares -- plus, for scans,
  whether their information is already available and how many of the
  target's prerequisites they would still resolve. ``action_history`` adds
  an episode-local record of each (host, action) pair: attempt counts,
  attempts that changed nothing visible, the latest attempt's observable
  result and failure category (the observation's auxiliary
  success/connection/permission/undefined-error row), recency, and whether
  the target's visible facts changed since. Neither feature masks,
  penalizes or forbids any action, and both reach only the conditional
  ordinary-action distribution after CONTINUE: the GRU, critic, completion
  predictor and stop head are unchanged. ``W_x`` is zero-initialized
  without drawing from the RNG, so all four combinations start from the
  same weights and the same initial policy. With both disabled the policy
  is exactly the hierarchical architecture without them (and a disabled
  block is omitted from ``config_hash``). Both flags are recorded in
  checkpoints; a mismatch is rejected on load (a checkpoint saved before
  they existed loads as both disabled). The evidence/history metrics in
  ``decisions.csv``/``rollouts.csv`` are recorded whichever is enabled.
- ``query_gate`` (assisted variant only; ``context_features`` requires
  ``consultation.mode: learned``):

  - ``context_features`` (bool, default ``false``): add the observable
    progress/uncertainty context ``c_t``
    (:meth:`marla.environment.action_context.EpisodeActionMemory.query_context`,
    10 features of the agent's own episode before the decision; see
    :doc:`architecture`, step 1) to the learned query gate's inputs. It enters
    through a zero-initialized block created without drawing from the RNG,
    so the gate starts with exactly the original weights and query
    probabilities; only PPO (through the query decision's log-probability,
    with the existing consultation cost) can make it matter -- it is not a
    rule such as "consult after three failures". FINISH still never queries.
    ``c_t`` is stored on the rollout record and replayed verbatim; changes in
    the action distribution's entropy are deliberately not included, because
    they depend on the policy parameters and could not be replayed exactly.
    Recorded in checkpoints (``architecture_features``); a mismatch is
    rejected on load. ``decisions.csv`` records ``steps_since_progress`` for
    every run.
- ``information_gain`` (reconnaissance support, requires
  ``action_evidence``; :mod:`marla.learning.information_gain`):

  - ``enabled`` (bool, default ``false``).
  - ``loss_coefficient`` (float >= 0, default ``0.1``): weight of the
    auxiliary BCE in the PPO loss.

  Adds two inputs to the ordinary-action scorer. (1) Information-gap
  features ``u_t(a)``, host-level and observation-only: how many of the
  target's exploit/privesc candidates still have an unknown prerequisite,
  how many of those exploits were never tried this episode, and whether
  some candidate is already fully confirmed (a scan is then moot). (2) An
  auxiliary predictor ``f_info(z_t, e(a), x_t(a))`` of whether executing
  ``a`` changes the visible observation, trained on the observed outcome of
  the executed action (pre-action inputs, post-action label; a scan that
  reveals nothing useful still counts as information, so this is not task
  progress) and fed to the scorer detached, through a zero-initialized
  ``W_x`` column. The predictor's own initialization runs in a forked RNG,
  so enabling it changes neither any other weight nor the sampled initial
  trajectory. Nothing forces, rewards or masks a scan; the reward, critic,
  completion predictor and stop head are unchanged. Motivation and
  evaluation: ``research/comparisons/marla_architecture_improvements``.
  Recorded in checkpoints (``architecture_features``); a mismatch is
  rejected on load. ``decisions.csv`` gains ``predicted_information_gain``
  (the selected action's estimate) and ``updates.csv`` the predictor's
  loss, accuracy, Brier score and label rate.

consultation
~~~~~~~~~~~~

- ``mode``: ``disabled`` (baseline: no Gatekeeper, no Plan Maker, no
  ``agents``/``gatekeeper`` may be configured) or ``learned`` (assisted:
  ``gatekeeper`` and exactly one ``agents[]`` entry with
  ``role: plan_maker`` are required).
- ``cost`` (float >= 0, required when ``mode: learned``): per-consultation
  reward penalty, subtracted from the training reward (not the reported
  benchmark/NASimEmu reward) every time the query gate decides to consult.
  The query gate runs only after a CONTINUE decision, so FINISH never
  consults and never pays this cost.
- ``max_schema_revisions`` (int >= 0, required when ``mode: learned``):
  how many correction attempts the Gatekeeper gives the Plan Maker before
  giving up and reporting ``schema_rejected`` back to the RL Orchestrator.
- ``action_history`` (requires ``mode: learned``): the agent's recent
  executed actions, sent with every advisory request.

  - ``enabled`` (bool, default ``false``): ``false`` sends requests exactly
    as before (no ``recent_actions`` field, prompt version unchanged).
  - ``max_actions`` (int in [1, 64], default ``12``): the last N executed
    actions of the current episode, oldest first.
  - ``other_subnets`` (``summary`` | ``omit``, default ``summary``): how
    actions outside the consulted subnet appear.

  Each entry is built from what the agent observed, after the action's
  transition (:meth:`marla.environment.action_context.EpisodeActionMemory.recent_actions`):
  step, action ID and type, target host and subnet, success, the observable
  failure category (``none``, ``connection_error``, ``permission_error``,
  ``stochastic`` = NASimEmu's random failure, ``unspecified`` = failed with
  no error flag), the visible changes it caused (host discovered, access
  gained, services/OS/processes confirmed, sensitive target identified,
  subnet scan completed) and whether anything visible changed
  (``progress_detected``). It never contains hidden simulator state or
  anything after the current decision, and it is reset at every episode
  start and kept per environment stream. Scoping follows the consultation:
  actions in the consulted subnet are listed in full, actions elsewhere
  only as ``{step, scope: other_subnet, action_type, target_subnet,
  success, progress_detected}``, and changes on hosts outside the consulted
  subnet are only counted (``other_subnet_changes``). FINISH is never
  listed (it ends the episode). The prompt gains a ``RECENT ACTIONS``
  section that tells the model to treat the history as evidence, e.g. that
  a failure on one host says nothing about the same exploit on another, and
  that a stochastic failure or new information can justify a retry. Prompt
  version: ``nasimemu-plan-maker-v4-hierarchical-stop+history-v1``; message
  schema 1.5 (``AdvisoryRequestPayload.recent_actions``). The advisory-cache
  key includes the exact history sent, so requests with different histories
  never share a response. This is independent of
  ``policy.action_history`` (the policy's own history features); both read
  the same per-stream episode memory.

  **Measured effect and recommendation.** In a controlled offline benchmark
  on identical consultation states, scored with
  :mod:`marla.metrics.advisory_quality` (45 validation states, intervals
  resample episodes), history raised Qwen3.8-27B's share of productive
  top-ranked actions from 0.80 to 0.88 (paired +0.08, 95% interval [0.01,
  0.17]). Qwen3.5-4B showed no measurable change (+0.03 [-0.10, 0.15]).
  Qwen2.5-1.5B ranked worse with it (score AUC -0.07 [-0.11, -0.01]) and
  needed more correction rounds. History lengthens the prompt by about 49%.
  The recommended research configuration leaves it *off* in favor of
  ``subnet_scan_status`` (see `Recommended research configuration`_). The
  code default stays ``false``.
- ``subnet_discouragement`` (requires ``mode: learned``): a soft,
  advisory "stop working in this subnet" signal.

  - ``enabled`` (bool, default ``false``): ``false`` leaves requests,
    responses and the policy exactly as before.
  - ``strength`` (float >= 0, default ``2.0``): lambda below.

  The request carries ``request_subnet_discouragement: true`` (message
  schema 1.6) and the prompt asks for the structured response
  ``{"scores": {...}, "subnet_discouragement": d}`` with d in [0, 1] -- a
  strength of discouragement, not a calibrated probability (prompt version
  suffix ``+subnet-discouragement-v1``). The Gatekeeper rejects a response
  without the value (``missing_subnet_discouragement``), with one that was
  not requested (``unexpected_subnet_discouragement``) or with one outside
  [0, 1] (``invalid_schema``), and the correction prompt shows the expected
  form. An accepted value enters the policy as
  ``L'_a = L_a + beta*alpha*u_a - 1[a in S]*beta*lambda*d`` on the consulted
  subnet S only (see :doc:`architecture`, step 7); it is skipped when S holds
  every ordinary action. It never changes FINISH, the stop head, the reward
  or the consultation cost, and it is stored with the rollout so PPO replays
  the exact distribution of collection without re-querying the Plan Maker.
  decisions.csv records ``plan_maker_subnet_discouragement``,
  ``subnet_discouragement_applied`` and the consulted subnet's conditional
  probability with and without it (``consulted_subnet_probability``,
  ``consulted_subnet_probability_before_discouragement``). The strength is
  an experimental setting; its effect on learning is studied in
  ``research/comparisons/marla_architecture_improvements``.
- ``subnet_scan_status`` (requires ``mode: learned``): the consulted
  subnet's reconnaissance status, stated explicitly in the request.

  - ``enabled`` (bool, default ``false``): ``false`` leaves requests,
    prompts and advisory-cache keys exactly as before.

  The scoped observation gains ``"subnet_scan_completed": true|false``:
  ``true`` when a ``subnet_scan`` launched from a host in the consulted
  subnet has *succeeded* earlier in the episode (NASimEmu's success flag;
  a successful scan that revealed nothing new counts), ``false`` when none
  has (never tried, or only failed attempts; a newly discovered subnet
  starts ``false``). The value is read from the same per-episode,
  per-stream tracker as ``policy.stop_head.exploration_features``
  (``EnvironmentState.successfully_scanned_subnets``), as of the decision
  being made, so it contains observable facts only. NASimEmu's subnet-scan
  result depends only on the source subnet, not on which host in it
  launches the scan, so one success per subnet completes its
  reconnaissance. The prompt gains a ``SUBNET RECONNAISSANCE STATUS``
  section that explains the field as evidence, not a rule: a completed
  scan usually need not be repeated, an unscanned subnet is an
  information-gathering opportunity that need not lead to more targets, and
  a scanned subnet is not necessarily exhausted. Nothing is forced, masked
  or rewarded. Prompt version suffix ``+scan-status-v1``; message schema
  1.7, where the Gatekeeper and the Plan Maker reject a non-boolean value
  (as does :class:`~marla.evaluation.direct_consult.DirectConsultant`).
  Because the field is part of the observation and the prompt version, the
  advisory cache never reuses a response that was generated without it, or
  with the other value. It is a single historical fact, intended as a
  compact alternative to ``action_history``; both can be combined.

Agent identities
~~~~~~~~~~~~~~~~

``rl_orchestrator`` and ``gatekeeper`` share the same shape:

- ``alias`` (str, required): short human-readable name, unique across all
  configured agents.
- ``jid`` (str, required): full XMPP JID, unique across all configured
  agents.
- ``password_env`` (str, optional but required in practice to actually
  connect): name of an environment variable holding the XMPP password --
  never the password itself. ``marla run`` reads this at startup and fails
  fast if the named variable isn't set.

Plan Maker agents
~~~~~~~~~~~~~~~~~~

``agents`` is a list; the first release supports exactly one entry with
``role: plan_maker`` when ``consultation.mode: learned``:

- ``alias`` / ``jid`` / ``password_env``: as above.
- ``role``: ``plan_maker`` (only supported value).
- ``model``:

  - ``backend``: ``local`` (a real Hugging Face ``transformers`` model,
    loaded and run on this machine -- needs the ``local-lm`` extra, see
    :doc:`installation`) or ``remote`` (not implemented in this release;
    fails loudly and immediately with an explanatory error, see
    :mod:`marla.models.remote_backend`).
  - ``name`` (str, default ``Qwen/Qwen3.8-27B``): the model's canonical
    identity -- a Hugging Face model ID (``local`` backend) or an
    implementation-defined identifier (``remote`` backend). It is what
    advisory responses (``model_version``), advisory-cache keys and
    ``metadata.json`` record. Any other model remains selectable; the small
    ``Qwen/Qwen2.5-1.5B-Instruct`` is a practical development/test model.
  - ``weights`` (str or null, default ``null``): load the weights from
    somewhere other than ``name`` -- a local directory, or another
    registered ID of the *same* model (for example the provider's official
    ``Qwen/Qwen3.8-27B-FP8`` build). ``name`` stays the recorded identity;
    ``weights`` is recorded next to it (``metadata.json``
    ``plan_maker.model_inference``) and is part of the cache key. A model
    that cannot be loaded raises
    :class:`marla.models.local_backend.PlanMakerModelLoadError`; MARLA never
    substitutes another model.
  - ``revision`` (str or null): Hub revision (branch, tag or commit) to pin.
  - ``mode`` (``instruct`` | ``thinking``, default ``instruct``):
    ``instruct`` is non-thinking structured-response generation, the
    default for the advisory task. ``thinking`` lets the model reason before
    answering. Both are selected through the model's chat template
    (``enable_thinking=False`` / ``enable_thinking=True``); a template
    without that switch cannot run in thinking mode and the run fails at
    start-up. The reasoning is cut off the generated tokens at the last
    ``</think>`` before the answer is parsed, so it can never confuse the
    strict JSON validation; a reply that runs out of tokens inside its
    reasoning has no answer and goes through the normal correction path.
  - ``reasoning_effort`` (``low`` | ``medium`` | ``xhigh`` | null, default
    ``medium``): thinking mode only, never sent in instruct mode. Sent as the
    chat template's ``reasoning_effort``; a template without that parameter
    requires ``null`` (which sends nothing, so the template's own default
    applies -- ``xhigh`` for Qwen3.8).
  - ``thinking_max_new_tokens`` (int > 0, default ``4096``): thinking mode
    only, added to the answer budget below for the reasoning.
  - ``dtype`` (``auto`` | ``bfloat16`` | ``float16`` | ``float32``,
    default ``auto`` = the checkpoint's own dtype).
  - ``device_map`` (``device`` | ``auto``, default ``device``): ``device``
    loads every weight straight onto MARLA's resolved device (no CPU copy
    of a large model); ``auto`` lets ``accelerate`` place the model across
    GPUs/CPU.
  - ``quantization`` (``none`` | ``fp8_dequantize`` | ``bitsandbytes_8bit``
    | ``bitsandbytes_4bit``, default ``none``): ``none`` loads the
    checkpoint as published (an FP8 build then needs transformers' FP8
    kernels, i.e. the ``kernels`` package); ``fp8_dequantize`` loads an FP8
    build and dequantizes it to bf16 at load time, which needs no FP8
    kernels; the ``bitsandbytes`` options quantize on the fly.
  - ``generation``: ``do_sample`` (default ``false``, greedy) and, only
    with ``do_sample: true``, ``temperature`` / ``top_p`` / ``top_k``.
    Greedy decoding makes a response a deterministic function of its
    prompt, which the stored-advice PPO replay and the advisory cache
    assume.
  - ``max_new_tokens`` (int, default ``512``): a *floor* on generation
    length, not a fixed value -- the local backend also estimates a
    per-request minimum from the actual number and length of legal action
    IDs and uses whichever is larger (see
    :class:`marla.models.local_backend.LocalTransformersBackend`).
  - ``static_kv_cache`` (local backend): ``enabled`` (bool, default
    ``false``) and ``max_cache_len`` (int > 0, default ``8192``; the
    longest prompt plus generation budget served this way). Enabled, the
    backend generates with transformers' static key/value cache of that
    fixed length, for which transformers compiles the per-token decoding
    step (CUDA graphs). Generation latency is otherwise dominated by
    per-token Python and kernel-launch overhead, so the effect is large:
    on one H100, decoding went from about 9 to 36 tokens/s for
    Qwen3.8-27B (FP8 build, ``fp8_dequantize``) and from about 14 to 170
    tokens/s for Qwen2.5-1.5B. The step is compiled once by a short
    warm-up generation when the model loads (tens of seconds for a small
    model, a few minutes for a 27B one), not inside the first
    consultation. One cache of that length is allocated once and zeroed
    before every request, so the compiled graph is reused (a cache per
    request records a new CUDA graph each time and host memory grows
    without bound: about 2.5 GB per hour of Qwen3.8-27B assisted
    training in the first implementation of this option). A request longer
    than ``max_cache_len`` uses the dynamic cache (counted in the
    backend's ``static_cache_fallbacks``).
    **Trade-off:** compiled decoding is not bitwise repeatable -- greedy
    responses to the same prompt can differ slightly between calls
    (typically a few score values), whereas the default dynamic cache is
    repeatable. PPO replay (stored advice) and the advisory cache (first
    stored response) stay consistent, but a re-run does not reproduce the
    exact same advice. The setting is part of the model's inference
    identity (and advisory-cache key) only when enabled.

  Resources: Qwen3.8-27B has 27.8 B parameters (about 56 GB in bf16). On
  one 94 GB H100 its FP8 build loaded with ``quantization: fp8_dequantize``
  occupies about 50 GiB of GPU memory. Without the optional
  ``flash-linear-attention`` and ``causal-conv1d`` packages, transformers
  runs its linear-attention layers through reference PyTorch code, and
  generation was measured at roughly 9 tokens/s:

  - one short advisory answer: about 8 s;
  - a typical advisory response for a multi-host consultation (about 440
    output tokens, instruct mode): 63-67 s;
  - thinking mode (``reasoning_effort: low``): about 140 s per consultation.

  Assisted training with this model is therefore far slower than with a
  small development model. With ``static_kv_cache`` enabled the mean
  end-to-end consultation fell from about 60 s to about 13 s on the same
  requests (after a one-off warm-up of about 2 minutes at load).

  Model choice (measured): an offline benchmark scored four local models on
  the same 105 recorded consultation states (instruct mode, greedy, the
  ``action_history`` interface, one H100). Share of top-ranked actions that
  were productive (random ranking: about 0.22), with 95% intervals that
  resample episodes, and mean consultation latency with the static cache:

  =======================  =================  ========  ===========  =========
  model                    top-1 productive   accepted  latency (s)  GPU (GiB)
  =======================  =================  ========  ===========  =========
  Qwen2.5-1.5B-Instruct    0.29 [0.23, 0.37]  0.87      4.0          3.3
  Qwen3.5-4B               0.34 [0.29, 0.39]  1.00      4.7          8.8
  Qwen3.5-9B               0.72 [0.62, 0.81]  1.00      5.7          17.7
  Qwen3.8-27B (FP8 build,  0.88 [0.81, 0.93]  1.00      13.3         52.0
  ``fp8_dequantize``)
  =======================  =================  ========  ===========  =========

  ("accepted" is the share of consultations that produced a valid
  structured response, including after correction requests.) Paired on the
  same states, every smaller model ranked productive actions first less
  often than Qwen3.8-27B (Qwen3.5-9B: -0.15 [-0.23, -0.09]). The roles this
  suggests are: Qwen3.8-27B with ``static_kv_cache`` for assisted training
  and as the high-capacity reference (it stays the default ``name``); a
  small model such as Qwen3.5-4B, whose answers were always accepted, for
  development and tests, where the quality of its advice does not matter.
  These numbers describe one scenario family and one GPU; a different
  scenario or prompt can change them.
- ``prompt_version`` (str, required): free-text version tag, echoed back in
  every advisory response for reproducibility bookkeeping.
- ``knowledge``:

  - ``path`` (str, required): ``package://marla/<path-inside-the-marla-package>``
    or a plain filesystem path (see :mod:`marla.knowledge.retriever`).
  - ``version`` (str, required): must match the loaded knowledge file's own
    ``version`` field, or the run refuses to start.

metrics
~~~~~~~

- ``output_directory`` (str, default ``"runs"``): where run directories are
  written; see :doc:`metrics`.
- ``record_decisions`` (bool, default ``true``): whether to write
  ``decisions.csv`` (one row per environment step). Disable for a very
  long run where per-step granularity isn't needed and the file size
  matters.
- ``eval_episodes`` (int >= 0, default ``0``): number of deterministic
  (greedy) evaluation episodes to run between training rollouts -- an
  ``EvalCallback``-style measurement of the current policy without
  exploration noise, on a fixed set of held-out seeds. ``0`` disables it
  entirely (no extra cost). See :doc:`metrics` and
  :func:`marla.learning.rollout.run_evaluation_episodes`.
- ``eval_every_rollouts`` (int > 0, default ``1``): run the evaluation pass
  every this-many rollouts (only meaningful when ``eval_episodes > 0``).
- ``resource_monitoring``: CPU/RAM/GPU telemetry
  (:mod:`marla.monitoring.resources`), enabled by default -- computational
  cost is a first-class research metric, not an opt-in extra.

  - ``enabled`` (bool, default ``true``).
  - ``sampling_interval_seconds`` (float > 0, default ``1.0``): how often
    the background sampling thread records CPU/RAM/GPU usage, tagged with
    the training loop's current phase (``rollout_collection`` /
    ``ppo_update`` / ``evaluation``). Measured overhead at the default
    interval is small (~2% wall-clock on a short CPU smoke workload; see
    ``research/RESEARCH_READINESS.md``). Writes ``resources.csv`` (one row
    per sample) and ``resource_summary.json`` (phase-level mean/p95/max)
    into the run directory.

reproducibility
~~~~~~~~~~~~~~~~

- ``deterministic_torch`` (bool, default ``true``): reserved for wiring up
  ``torch.use_deterministic_algorithms`` and related settings.

warm_start
~~~~~~~~~~

Baseline-to-assisted warm start (:mod:`marla.learning.warm_start`, local
mode only). A new run is initialized from the policy weights of another
run's ``checkpoint.pt`` -- typically a PPO-only baseline -- and then trains
under its own configuration, typically with ``consultation.mode: learned``.

.. code-block:: yaml

   warm_start:
     checkpoint: ../baseline_run/checkpoint.pt   # relative to this config file

- ``checkpoint`` (str or ``null``, default ``null``): the source checkpoint.
  ``null`` trains from random initialization; the block is then left out
  of ``config_hash``, so existing configs keep their hash. A set path is
  hashed.

Semantics:

- Every parameter the new policy shares with the source (graph encoder,
  recurrent core, action encoder and scorer, critic, completion head, stop
  head and exploration-aware stop weights, information-gain head, ...) is
  copied. A shared parameter that is missing from the source or has a
  different shape, a source parameter with no place in the new policy, a
  differing optional component (``architecture_features``, action
  evidence/history, completion predictor, representation flags) or
  different FINISH-reward semantics stops the run with
  :class:`marla.learning.warm_start.WarmStartError` before training --
  nothing is silently skipped.
- Consultation-specific parameters (Query Gate including its context
  block, trust head, advice scale) keep the new run's own initialization
  (seeded by ``experiment.seed``) when the source has none. An assisted
  source transfers them like every other shared parameter.
- It is **not** a resume: the optimizer (Adam moments), LR scheduler, RNG
  state and the step/update counters start fresh, and
  ``policy.ppo.total_environment_steps`` counts only the new run's own
  steps. Episode seeds follow ``experiment.seed`` as for any new run.
- The run directory gets ``warm_start.json``: source path and SHA-256, its
  environment steps, update count, config hash and architecture, the
  target architecture, the transferred and newly initialized parameter
  names and counts, and the optimizer policy. The Plan Maker model and
  inference configuration are in ``metadata.json`` as for every run.
- ``marla run --resume`` of a warm-started run loads its own checkpoint and
  never re-applies the warm start.

A matched comparison warm-starts both arms from the same checkpoint: the
PPO-only continuation (same mechanism, nothing newly initialized, fresh
optimizer) and the assisted run.

carbon
~~~~~~

Per-agent energy/CO2-equivalent emissions tracking
(:mod:`marla.monitoring.carbon`), backed by `CodeCarbon
<https://github.com/mlco2/codecarbon>`_ -- an OPTIONAL dependency (the
``carbon`` extra, ``pip install -e ".[carbon]"``); ``marla run`` fails
loudly and specifically at startup if ``carbon.enabled: true`` but
CodeCarbon isn't installed, rather than silently skipping tracking.

- ``enabled`` (bool, default ``false``): unlike
  ``metrics.resource_monitoring``, this defaults OFF, since CodeCarbon is
  an optional dependency and every existing config should keep working
  without it installed.
- ``tracking_mode``: ``"process"`` (default) or ``"machine"`` -- isolates
  CPU/RAM energy estimates to the MARLA process vs. the whole machine.
  **GPU power is always measured at the device level regardless of this
  setting** (an NVML limitation, not a MARLA one) -- run agents strictly
  sequentially, never concurrently, on a shared GPU if you need correct
  per-agent carbon attribution.
- ``measure_power_secs`` (float > 0, default ``1.0``): CodeCarbon's own
  background hardware-power sampling interval.
- ``country_iso_code`` / ``region`` / ``cloud_provider`` / ``cloud_region``
  (str, optional): when ANY of these is set, tracking uses an offline
  tracker with exactly this location, no network call. Leaving all four
  unset does *not* mean "no location" -- it means "let CodeCarbon
  auto-resolve it via a one-time geo-IP lookup", which is the normal,
  default path. This lookup is unrelated to emissions-data upload: MARLA
  never uploads any emissions data anywhere, regardless of this setting
  (CSV-only local output; see :doc:`metrics`).

Every number CodeCarbon (and MARLA's own carbon summary) reports is a
**best-effort estimate of CO2-equivalent emissions**, not an exact
physical measurement -- see :doc:`metrics` for units, per-agent output
files, and how it's surfaced in ``marla summarize``.

Device resolution
------------------

Every locally-executed model (the RL Orchestrator's policy, and a
``model.backend: local`` Plan Maker) resolves ``device`` independently,
following the same rule (see :mod:`marla.runtime.device`):

- ``cpu``: always CPU.
- ``gpu``: must successfully initialize CUDA (availability *and* a real
  tensor allocation) or the process fails fast, before the agent ever
  reports ready -- never a silent fallback to CPU.
- ``auto``: CUDA if it initializes successfully, else CPU.

In distributed mode, each process resolves its own device -- the Plan
Maker can run on different hardware than the RL Orchestrator.

Secrets
-------

MARLA never stores an actual password in configuration, only the *name* of
an environment variable holding it (``password_env``). ``marla run``
writes a redacted copy of the resolved configuration to every run
directory's ``config.yaml``; the redaction (see
:func:`marla.config.loader.redacted_config_dict`) only touches
secret-*shaped* keys that aren't already an ``_env`` reference, since
there's nothing else to redact by design.

Recommended research configuration
----------------------------------

``examples/recommended_assisted.yaml`` and ``examples/recommended_baseline.yaml``
are the provisional candidate configuration for the next experimental
campaign. The two files differ only in ``consultation``. Three kinds of
settings should not be confused:

- **Code defaults** (this page): what an omitted field means. Every optional
  module defaults to *off*, so configurations written before a module existed
  keep their behavior and ``config_hash``.
- **Walk-through examples** (``examples/baseline.yaml``,
  ``examples/assisted.yaml``): every field explained inline. They are kept
  unchanged so that earlier runs stay reproducible, and they are not a
  recommendation.
- **Recommended research configuration** (the two ``recommended_*`` files):
  the settings below. Scenario, step budget and seed are placeholders that
  each experiment sets.

RL Orchestrator:

- Hierarchical recurrent PPO, ``P(FINISH) = p_stop`` and
  ``P(a) = (1 - p_stop) pi(a)``, with consultation only after CONTINUE.
  Separating FINISH from ordinary actions improved termination: successful
  FINISH 0.99 against 0.64 for flat PPO in the flat-vs-hierarchical study.
- ``policy.completion_predictor.enabled: true``.
- ``policy.action_history.enabled: true``. In earlier studies, host-specific
  outcome history removed the deterministic repetition loops of greedy
  evaluation.
- ``policy.stop_head.exploration_features.enabled: true``. It costs 256
  parameters, about 0.01 ms per decision and 80 bytes per stored transition,
  and it reuses the existing scanned-subnet tracker. A short learning study
  showed no measurable benefit yet, so it is included as an observable input
  for the stop head to learn from, not as a demonstrated improvement.
- ``policy.stop_head.supervision.enabled: false``. Privileged completion
  labels caused premature FINISH in multi-target scenarios.
- ``policy.ppo.stop_entropy_coefficient: null``: the original entropy
  configuration.
- ``action_evidence``, ``information_gain`` and
  ``query_gate.context_features`` are *off*. They have not shown a benefit
  at the scales tested.
- The FINISH reward is +5, or ``-2 - 3 M/N`` with M of N sensitive targets
  lacking root. NASimEmu's own action rewards are unchanged.
- Greedy evaluation's stop threshold is **not** part of the configuration.
  It is selected per checkpoint on validation realizations with
  ``evaluate_checkpoint(stop_threshold=...)`` and reported next to the 0.5
  result. Thresholds selected earlier depend on their checkpoint and must not
  be copied into new runs.

Plan Maker advisory interface (provisional):

- On: the scoped observation of the consulted subnet, its legal candidate
  actions with their prerequisites (action parameters), and
  ``consultation.subnet_scan_status``. Learned trust is always part of
  ``mode: learned``.
- Off: ``consultation.action_history`` (the full chronological history) and
  ``consultation.subnet_discouragement``. Both remain available for
  comparisons and for reproducing earlier studies.
- Model: the default ``Qwen/Qwen3.8-27B``, loaded from its official FP8 build
  (``fp8_dequantize``) with the reusable static KV cache. These are loading
  and inference options: on the benchmark states they left advice quality
  unchanged and reduced memory and latency.

This interface is a **design decision, not an experimentally demonstrated
improvement**. The evidence is mixed:

- The architecture-improvements study found the benefit of history
  inconclusive for Qwen3.8-27B and negative for Qwen2.5-1.5B.
- A later controlled benchmark on identical states raised Qwen3.8-27B's share
  of productive top-ranked actions with history, from 0.80 to 0.88 (paired
  +0.08, 95% episode-resampled interval [0.006, 0.167], 45 validation
  states).
- History lengthens the prompt by 1,002 tokens on average (+49%; 105 recorded
  states, Qwen3.8 tokenizer).
- The scan-status section adds 174 tokens (+8.4%). It states one historical
  fact directly instead of leaving the model to reconstruct it from the
  action sequence.

Choosing the shorter interface gives up a measured but uncertain gain in
advice quality in exchange for a 49% shorter prompt and a simpler interface.
Whether the scan status recovers part of that gain has not been measured; it
is the first comparison of the campaign below.

Planned model comparison (not yet run): the same finalized interface for all
four models.

- Very lightweight: ``Qwen/Qwen2.5-1.5B-Instruct``.
- Lightweight: ``Qwen/Qwen3.5-4B``.
- Medium: ``Qwen/Qwen3.5-9B``.
- Heavy: ``Qwen/Qwen3.8-27B`` (FP8 build). This remains MARLA's default Plan
  Maker.

The dedicated quantization study is postponed. A 4-bit build of the 27B model
is not part of it.

Still open, and not settled by this configuration:

- The new advisory interface compared empirically against the alternatives.
- The four-model advisory-quality and inference benchmark.
- Selection of the most cost-effective model for training.
- Learning-scale assisted PPO training with this interface. Warm starts from
  a baseline checkpoint are supported (``warm_start``) but have not been run
  at learning scale with this configuration.
- The full training and evaluation campaign.
