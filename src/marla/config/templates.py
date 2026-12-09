"""Starter configuration templates for ``marla init`` (see ``marla.cli``).

These are deliberately scaled down from ``examples/`` (which mirror the
spec's production-realistic settings): the goal here is a fast first run
that proves the platform works end-to-end, not a real research result.
"""

from __future__ import annotations

from pathlib import Path

_SCENARIO_RELATIVE_PATH = Path("NASimEmu") / "scenarios" / "sm_entry_user_three_subnets.v2.yaml"

BASELINE_TEMPLATE = """\
schema_version: "1.0"

experiment:
  name: baseline_quickstart
  run_id: baseline-quickstart-1
  phase: training
  seed: 42

execution:
  mode: local

device: auto

xmpp:
  server: localhost

environment:
  mode: simulation
  scenario: {scenario}
  max_episode_steps: 50

objective:
  type: capture_target
  description: Obtain the configured target access
  # FINISH reward: +5 if every sensitive target has ROOT, otherwise
  # -2 - 3 * (fraction of sensitive targets still lacking ROOT).
  successful_finish_reward: 5.0
  premature_finish_base_reward: -2.0
  premature_finish_missing_fraction_coefficient: -3.0

policy:
  algorithm: recurrent_ppo
  graph_encoder:
    type: graphsage
    hidden_size: 128
    layers: 2
  action_encoder:
    hidden_size: 128
    action_type_embedding_size: 32
  recurrent:
    hidden_size: 128
    sequence_length: 64
  ppo:
    # Small on purpose: enough rollouts to see the training loop actually
    # learn something, fast enough to finish in well under a minute on CPU.
    # Scale these up (see examples/baseline.yaml) for a real research run.
    total_environment_steps: 1280
    steps_per_env: 128
    epochs: 2
    minibatch_sequences: 4
    gamma: 0.99
    gae_lambda: 0.95
    clip_epsilon: 0.2
    value_coefficient: 0.5
    query_entropy_coefficient: 0.01
    action_entropy_coefficient: 0.01
    max_grad_norm: 0.5
    optimizer:
      type: adam
      learning_rate: 0.0003
      eps: 1.0e-5
      # Explicit by design (never a silent default): see
      # research/EXPERIMENT_PLAN.md's Stage 1 for why "linear" is not yet
      # a scientifically frozen choice, just this quickstart's own pick.
      scheduler:
        type: linear
        end_factor: 0.0

consultation:
  mode: disabled

rl_orchestrator:
  alias: rl_orchestrator
  jid: rl-orchestrator@localhost
  password_env: MARLA_RL_ORCHESTRATOR_PASSWORD

metrics:
  output_directory: runs
  record_decisions: true
  # Periodic deterministic (greedy) evaluation episodes, so `marla summarize`
  # has a real train-vs-eval reward/episode-length curve out of the box.
  # Cheap here since there's no Plan Maker to consult -- the assisted
  # template below leaves this at 0 (disabled) since each eval episode
  # would also consult the Plan Maker, and see MetricsConfig's docstring.
  eval_episodes: 2
  eval_every_rollouts: 2

reproducibility:
  deterministic_torch: true
"""

ASSISTED_TEMPLATE = """\
schema_version: "1.0"

experiment:
  name: assisted_quickstart
  run_id: assisted-quickstart-1
  phase: training
  seed: 42

execution:
  mode: local

# auto: the default Plan Maker (Qwen/Qwen3.8-27B, below) needs a GPU --
# about 56 GB of bf16 weights, or 29 GB with its official FP8 build. To try
# the pipeline on a CPU-only machine instead, set device: cpu and switch the
# model to the small development model shown below.
device: auto

xmpp:
  server: localhost

environment:
  mode: simulation
  scenario: {scenario}
  max_episode_steps: 50

objective:
  type: capture_target
  description: Obtain the configured target access
  # FINISH reward: +5 if every sensitive target has ROOT, otherwise
  # -2 - 3 * (fraction of sensitive targets still lacking ROOT).
  successful_finish_reward: 5.0
  premature_finish_base_reward: -2.0
  premature_finish_missing_fraction_coefficient: -3.0

policy:
  algorithm: recurrent_ppo
  graph_encoder:
    type: graphsage
    hidden_size: 128
    layers: 2
  action_encoder:
    hidden_size: 128
    action_type_embedding_size: 32
  recurrent:
    hidden_size: 128
    sequence_length: 64
  ppo:
    # Smaller than baseline.yaml's, on top of being small for the same
    # reason: a real consultation is a real, slow-on-CPU model call, so the
    # total step count directly bounds how many of those a quickstart run
    # can rack up.
    total_environment_steps: 384
    steps_per_env: 128
    epochs: 2
    minibatch_sequences: 4
    gamma: 0.99
    gae_lambda: 0.95
    clip_epsilon: 0.2
    value_coefficient: 0.5
    query_entropy_coefficient: 0.01
    action_entropy_coefficient: 0.01
    max_grad_norm: 0.5
    optimizer:
      type: adam
      learning_rate: 0.0003
      eps: 1.0e-5
      scheduler:
        type: linear
        end_factor: 0.0

consultation:
  mode: learned
  cost: 0.10
  max_schema_revisions: 3
  # Recent executed actions sent to the Plan Maker (off by default).
  action_history:
    enabled: false
    max_actions: 12
  # Soft "stop working in this subnet" advice (off by default).
  subnet_discouragement:
    enabled: false
    strength: 2.0
  # Whether a subnet scan from the consulted subnet already succeeded this episode.
  subnet_scan_status:
    enabled: false

rl_orchestrator:
  alias: rl_orchestrator
  jid: rl-orchestrator@localhost
  password_env: MARLA_RL_ORCHESTRATOR_PASSWORD

gatekeeper:
  alias: gatekeeper
  jid: gatekeeper@localhost
  password_env: MARLA_GATEKEEPER_PASSWORD

agents:
  - alias: plan_maker_1
    jid: plan-maker@localhost
    password_env: MARLA_PLAN_MAKER_1_PASSWORD
    role: plan_maker
    model:
      backend: local
      # MARLA's default Plan Maker (the same as examples/assisted.yaml).
      # instruct: non-thinking structured answers; mode: thinking enables
      # the model's reasoning, at reasoning_effort low | medium | xhigh.
      name: Qwen/Qwen3.8-27B
      mode: instruct
      reasoning_effort: medium
      # Load the same model from its official FP8 build (half the memory):
      # weights: Qwen/Qwen3.8-27B-FP8
      # Small development model (CPU-friendly, ~3 GB): replace the lines
      # above with `name: Qwen/Qwen2.5-1.5B-Instruct`.
      # A floor on the answer's generation budget; the backend also sizes it
      # from the number and length of the action IDs to be scored.
      max_new_tokens: 256
    prompt_version: nasimemu-plan-maker-v1
    knowledge:
      path: package://marla/knowledge/nasimemu_rules.yaml
      version: nasimemu-rules-v1

metrics:
  output_directory: runs
  record_decisions: true
  # eval_episodes defaults to 0 (disabled): a periodic deterministic
  # evaluation pass would consult the Plan Maker again for each eval
  # episode's queries, doubling real model-inference cost for this
  # quickstart. See baseline_quickstart.yaml's metrics section, and
  # MetricsConfig's docstring, for what enabling it gets you.

reproducibility:
  deterministic_torch: true
"""

TEMPLATES: dict[str, str] = {
    "baseline.yaml": BASELINE_TEMPLATE,
    "assisted.yaml": ASSISTED_TEMPLATE,
}


def find_nasimemu_scenario(start: Path, max_levels: int = 5) -> Path | None:
    """Search ``start`` and its ancestors for the bundled NASimEmu scenario used
    by the templates.

    NASimEmu is a separate checked-out project alongside this repo, not part
    of the installed ``marla`` package, so there is no fixed path to it --
    this mirrors how a developer would locate it by eye, starting from the
    current working directory.
    """
    current = start.resolve()
    for _ in range(max_levels + 1):
        candidate = current / _SCENARIO_RELATIVE_PATH
        if candidate.is_file():
            return candidate
        if current.parent == current:
            break
        current = current.parent
    return None


def render_templates(scenario_path: str) -> dict[str, str]:
    """Render every template with ``scenario_path`` substituted in."""
    return {name: template.format(scenario=scenario_path) for name, template in TEMPLATES.items()}
