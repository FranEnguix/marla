"""In-process ``consult_fn`` for evaluation: the same Plan Maker logic
production uses, called directly instead of over SPADE/XMPP.

No Gatekeeper or Plan Maker *agent* process is started for evaluation --
this module composes the same pure functions those agents call
(``retrieve_rules``, ``build_prompt``/``build_correction_prompt``, the
configured ``PlanMakerBackend.generate``, ``response_parser``,
``validate_advisory_response_body``) directly, in the same order, with the
same correction-retry loop as ``agents/gatekeeper.py``. This is safe to
reuse verbatim because all of those functions are already SPADE-free and
side-effect-free (see ``research/aamas2027/AUDIT.md`` section 5) -- nothing
here reimplements Plan Maker logic, it only removes the message-passing
layer around it.
"""

from __future__ import annotations

import json
import time
from typing import Any

from marla.environment.actions import ActionDescriptor
from marla.evaluation.advisory_cache import AdvisoryCache, CachedAdvisoryResponse, compute_cache_key
from marla.knowledge.retriever import KnowledgeBase, retrieve_rules
from marla.learning.rollout import ConsultationResult
from marla.messaging.advisory_validation import AdvisoryValidationError, validate_advisory_response_body
from marla.messaging.builders import new_id
from marla.messaging.schemas import (
    MESSAGE_SCHEMA_VERSION,
    AdvisoryActionDescriptor,
    AdvisoryActionHistoryEntry,
    AdvisoryObjective,
    validate_scoped_observation,
)
from marla.models.plan_maker_backend import BackendResponse, PlanMakerBackend
from marla.models.prompt import build_correction_prompt, build_prompt, has_scan_status, prompt_version_for
from marla.models.response_parser import parse_advice


class DirectConsultant:
    """Callable matching ``learning.rollout.ConsultFn``'s signature."""

    def __init__(
        self,
        backend: PlanMakerBackend,
        knowledge_base: KnowledgeBase,
        model_version: str,
        objective: AdvisoryObjective,
        run_id: str,
        max_schema_revisions: int,
        cache: AdvisoryCache | None = None,
        model_identity: dict[str, Any] | None = None,
    ):
        """``model_identity``: ``PlanMakerModelConfig.inference_identity()``
        -- weights, revision, mode, decoding settings -- folded into the
        cache key's model revision so differently configured models never
        share cached responses. ``None`` keys on ``model_version`` alone."""
        self._backend = backend
        self._knowledge_base = knowledge_base
        self._model_version = model_version
        self._objective = objective
        self._run_id = run_id
        self._max_schema_revisions = max_schema_revisions
        self._cache = cache
        self._model_revision = (
            json.dumps(model_identity, sort_keys=True, separators=(",", ":")) if model_identity is not None
            else model_version
        )
        # Counters exposed for VALIDATION.md / manifest bookkeeping: how much
        # the cache actually saved, not just that it exists.
        self.cache_hits = 0
        self.cache_misses = 0

    async def __call__(
        self,
        legal_actions: list[ActionDescriptor],
        episode_id: int,
        step: int,
        source_observation_id: str,
        observation: dict[str, Any],
        consulted_subnet: int | None,
        global_candidate_action_count: int,
        recent_actions: list[dict[str, Any]] | None = None,
        request_subnet_discouragement: bool = False,
    ) -> ConsultationResult:
        """Matches ``learning.rollout.ConsultFn``'s signature. ``legal_actions``
        here is already the CONSULTED (scoped) subset and ``observation`` is
        already the scoped ``{global_progress, local_hosts}`` dict -- both
        built by ``RolloutCollector._decide`` via
        ``marla.environment.consultation_scope`` before this is ever
        called. This method never filters/scopes anything itself, which is
        exactly what keeps it in lockstep with the real SPADE path (both
        consume whatever RolloutCollector already scoped).
        """
        legal_action_ids = [a.action_id for a in legal_actions]
        # Validated exactly as the SPADE path validates its request payload.
        history = (
            [AdvisoryActionHistoryEntry.model_validate(entry) for entry in recent_actions]
            if recent_actions is not None else None
        )
        validate_scoped_observation(observation)
        prompt_version = prompt_version_for(history, request_subnet_discouragement, has_scan_status(observation))
        cache_key = compute_cache_key(
            observation=observation,
            legal_action_ids=legal_action_ids,
            model_name=self._model_version,
            model_revision=self._model_revision,
            prompt_version=prompt_version,
            knowledge_version=self._knowledge_base.version,
            objective=self._objective.model_dump(mode="json"),
            recent_actions=[entry.model_dump(mode="json") for entry in history] if history is not None else None,
        )
        if self._cache is not None:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self.cache_hits += 1
                return ConsultationResult(
                    status=cached.status,
                    scores=cached.scores,
                    request_id=new_id("cached-request"),
                    latency_ms=cached.latency_ms,
                    input_tokens=cached.input_tokens,
                    output_tokens=cached.output_tokens,
                    total_tokens=cached.total_tokens,
                    subnet_discouragement=cached.subnet_discouragement,
                    cache_hit=True,
                )
        self.cache_misses += 1

        advisory_actions = [
            AdvisoryActionDescriptor(action_id=a.action_id, type=a.action_type, target=a.target_key, parameters=a.parameters)
            for a in legal_actions
        ]
        legal_action_type_set = {a.action_type for a in legal_actions}
        retrieved = retrieve_rules(self._knowledge_base, observation, legal_action_type_set)
        prompt = build_prompt(
            retrieved, self._objective, observation, advisory_actions, consulted_subnet, global_candidate_action_count,
            recent_actions=history, request_subnet_discouragement=request_subnet_discouragement,
        )
        expected_action_ids = set(legal_action_ids)

        request_id = new_id("request")
        result = await self._run_correction_loop(
            prompt, legal_action_ids, expected_action_ids, request_id, prompt_version, request_subnet_discouragement
        )

        if self._cache is not None:
            self._cache.put(
                cache_key,
                CachedAdvisoryResponse(
                    status=result.status,
                    scores=result.scores,
                    latency_ms=result.latency_ms or 0.0,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    total_tokens=result.total_tokens,
                    subnet_discouragement=result.subnet_discouragement,
                ),
            )
        return result

    async def _run_correction_loop(
        self, prompt: str, legal_action_ids: list[str], expected_action_ids: set[str], request_id: str,
        prompt_version: str, request_subnet_discouragement: bool = False,
    ) -> ConsultationResult:
        """Mirrors agents/gatekeeper.py: 1 initial attempt + up to
        max_schema_revisions corrections before reporting schema_rejected."""
        current_prompt = prompt
        total_latency_ms = 0.0
        response = BackendResponse(raw_text="", latency_ms=0.0)

        for _attempt in range(self._max_schema_revisions + 1):
            start = time.monotonic()
            try:
                response: BackendResponse = await self._backend.generate(current_prompt, legal_action_ids)
            except Exception:
                response = BackendResponse(raw_text="", latency_ms=0.0)
            total_latency_ms += response.latency_ms or (time.monotonic() - start) * 1000

            scores, discouragement = parse_advice(response.raw_text, request_subnet_discouragement)
            body = {
                "schema_version": MESSAGE_SCHEMA_VERSION,
                "run_id": self._run_id,
                "request_id": request_id,
                "scores": scores,
                "model_version": self._model_version,
                "prompt_version": prompt_version,
                "knowledge_version": self._knowledge_base.version,
                "inference_latency_ms": response.latency_ms,
                "retrieved_rule_ids": [],
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "total_tokens": response.total_tokens,
                "reasoning_tokens": response.reasoning_tokens,
                "kv_cache_path": response.kv_cache_path,
                "kv_cache_capacity_tokens": response.kv_cache_capacity_tokens,
                "context_required_tokens": response.context_required_tokens,
            }
            if discouragement is not None:
                body["subnet_discouragement"] = discouragement
            try:
                validated = validate_advisory_response_body(
                    body, self._run_id, request_id, expected_action_ids,
                    expect_subnet_discouragement=request_subnet_discouragement,
                )
                return ConsultationResult(
                    status="accepted",
                    scores=validated.scores,
                    request_id=request_id,
                    latency_ms=total_latency_ms,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    total_tokens=response.total_tokens,
                    reasoning_tokens=response.reasoning_tokens,
                    subnet_discouragement=validated.subnet_discouragement,
                    kv_cache_path=response.kv_cache_path,
                    kv_cache_capacity_tokens=response.kv_cache_capacity_tokens,
                    context_required_tokens=response.context_required_tokens,
                )
            except AdvisoryValidationError as exc:
                current_prompt = build_correction_prompt(
                    prompt, exc.reason, exc.detail, legal_action_ids,
                    request_subnet_discouragement=request_subnet_discouragement,
                )

        return ConsultationResult(
            status="schema_rejected", scores=None, request_id=request_id, latency_ms=total_latency_ms,
            kv_cache_path=response.kv_cache_path,
            kv_cache_capacity_tokens=response.kv_cache_capacity_tokens,
            context_required_tokens=response.context_required_tokens,
        )

