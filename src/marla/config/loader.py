"""Load, parse, and hash MARLA experiment configuration files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from marla.config.models import Config
from marla.config.validation import validate_config_semantics

# Each marker as its underscore-separated segment sequence, e.g.
# "api_key" -> ("api", "key").
_REDACTED_KEY_MARKERS = tuple(
    tuple(marker.split("_")) for marker in ("password", "secret", "token", "api_key", "apikey")
)
_REDACTED_PLACEHOLDER = "***REDACTED***"


class ConfigError(Exception):
    """Raised when an experiment configuration file is invalid.

    Carries the full list of problems (Pydantic validation errors and/or
    semantic validation problems) so callers such as ``marla validate`` can
    print them all at once instead of failing on the first one.
    """

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("\n".join(problems))


def _format_pydantic_error(exc: ValidationError) -> list[str]:
    messages = []
    for error in exc.errors():
        loc = ".".join(str(part) for part in error["loc"])
        messages.append(f"{loc}: {error['msg']}")
    return messages


def parse_config(raw: dict[str, Any]) -> Config:
    """Parse an already-loaded YAML dict into a validated :class:`Config`."""
    try:
        return Config.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(_format_pydantic_error(exc)) from exc


def load_config(path: str | Path) -> Config:
    """Load and validate an experiment configuration file.

    Performs both Pydantic schema validation and the semantic checks in
    :mod:`marla.config.validation` (e.g. scenario file existence).
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError([f"Configuration file not found: {config_path}"])

    with config_path.open("r", encoding="utf-8") as fh:
        try:
            raw = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise ConfigError([f"Failed to parse YAML: {exc}"]) from exc

    if not isinstance(raw, dict):
        raise ConfigError(["Configuration file must contain a YAML mapping at the top level"])

    config = parse_config(raw)

    problems = validate_config_semantics(config, config_path.parent)
    if problems:
        raise ConfigError(problems)

    return config


def _is_secret_key(key: str) -> bool:
    lowered = key.lower()
    if lowered.endswith("_env"):
        # By convention these store an environment variable *name*
        # (e.g. password_env: "MARLA_GATEKEEPER_PASSWORD"), never the
        # secret value itself, so there is nothing to redact.
        return False

    # Matched as a contiguous run of whole underscore-separated segments,
    # never as a raw substring -- a plain `marker in lowered` check redacts
    # any key that merely *contains* the marker inside a longer word, e.g.
    # "max_new_tokens" (a generation-length setting, not a secret) via
    # "token" inside "tokens". That corrupts it into a string where an int
    # is expected the moment such a config.yaml is reloaded (see
    # research/aamas2027's checkpoint-evaluation harness, which does
    # exactly that). Segment matching still catches "auth_token"
    # (segment ("token",)) and "openai_api_key" (adjacent segment pair
    # ("api", "key")) correctly.
    segments = lowered.split("_")
    for marker_segments in _REDACTED_KEY_MARKERS:
        n = len(marker_segments)
        if any(tuple(segments[i : i + n]) == marker_segments for i in range(len(segments) - n + 1)):
            return True
    return False


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        redacted = {}
        for key, val in value.items():
            if isinstance(key, str) and _is_secret_key(key):
                redacted[key] = _REDACTED_PLACEHOLDER
            else:
                redacted[key] = _redact(val)
        return redacted
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


def redacted_config_dict(config: Config) -> dict[str, Any]:
    """Return a plain-dict dump of the config with any secret-shaped keys redacted.

    MARLA never stores actual secrets in configuration (only environment
    variable *names* via ``password_env``), so this is a defensive measure
    against future fields rather than something expected to trigger today.
    """
    return _redact(config.model_dump(mode="json"))


def config_hash(config: Config) -> str:
    """Stable SHA-256 hash of the resolved configuration, for metadata.json.

    ``execution.embedded_xmpp_server`` is dropped from the hashed form only
    when it is ``True`` -- the backward-compatible default -- so a config
    that omits the field, or sets it to ``true``, hashes exactly as it did
    before the field existed. ``False`` (an external XMPP server) is
    hashed, so a run over external XMPP never shares a hash with the
    otherwise-identical embedded-server run: transport ownership is part of
    a run's provenance (wall-clock, failure behavior) even though it does
    not change decision or learning semantics.

    ``policy.action_evidence``/``policy.action_history`` and
    ``consultation.action_history``/``consultation.subnet_discouragement``/
    ``consultation.subnet_scan_status`` and ``policy.information_gain`` and ``policy.query_gate`` (and
    ``policy.stop_head.supervision`` and ``policy.stop_head.exploration_features``
    and an unset ``policy.ppo.stop_entropy_coefficient``, and ``warm_start`` without a
    checkpoint, and a Plan Maker model's ``static_kv_cache``, and a learned ``policy.advice_scale``, a true
    ``policy.recurrent.previous_query_input``, empty ``experiment.labels`` and an unset
    ``environment.seed_collection``) are likewise dropped while disabled
    (their default), so configs written before these blocks existed keep
    their hash.
    """
    dumped = config.model_dump(mode="json")
    if dumped["execution"].get("embedded_xmpp_server") is True:
        del dumped["execution"]["embedded_xmpp_server"]
    for block in ("action_evidence", "action_history"):
        if dumped["policy"].get(block) == {"enabled": False}:
            del dumped["policy"][block]
    if dumped["policy"].get("information_gain", {}).get("enabled") is False:
        del dumped["policy"]["information_gain"]
    if dumped["policy"]["ppo"].get("stop_entropy_coefficient", 0) is None:
        del dumped["policy"]["ppo"]["stop_entropy_coefficient"]
    if dumped["policy"]["stop_head"].get("supervision", {}).get("enabled") is False:
        del dumped["policy"]["stop_head"]["supervision"]
    if dumped["policy"]["stop_head"].get("exploration_features") == {"enabled": False}:
        del dumped["policy"]["stop_head"]["exploration_features"]
    if dumped["policy"].get("query_gate") == {"context_features": False}:
        del dumped["policy"]["query_gate"]
    if dumped["policy"].get("advice_scale") == {"mode": "learned", "value": None}:
        del dumped["policy"]["advice_scale"]
    if dumped["policy"]["recurrent"].get("previous_query_input") is True:
        del dumped["policy"]["recurrent"]["previous_query_input"]
    if dumped["policy"]["recurrent"].get("previous_reward_input") == "training":
        del dumped["policy"]["recurrent"]["previous_reward_input"]
    if dumped["experiment"].get("labels") == {}:
        del dumped["experiment"]["labels"]
    if dumped["environment"].get("seed_collection", 0) is None:
        del dumped["environment"]["seed_collection"]
    for block in ("action_history", "subnet_discouragement", "subnet_scan_status"):
        if dumped["consultation"].get(block, {}).get("enabled") is False:
            del dumped["consultation"][block]
    if dumped.get("warm_start") == {"checkpoint": None}:
        del dumped["warm_start"]
    for agent in dumped.get("agents") or []:
        model = agent.get("model") or {}
        if (model.get("static_kv_cache") or {}).get("enabled") is False:
            del model["static_kv_cache"]
    canonical = json.dumps(dumped, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
