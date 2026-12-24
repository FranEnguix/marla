"""Dependency-injection interface for Plan Maker inference backends.

The Plan Maker agent depends on this interface, not on any concrete model
library -- ``local_backend.py`` (HF transformers) and ``remote_backend.py``
(API-based, not implemented in v0.1) both satisfy it, and tests can inject
a trivial fake without touching either.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class BackendResponse:
    raw_text: str
    latency_ms: float
    # Token counts for cost/efficiency accounting (research/aamas2027).
    # None for a backend that can't report them (e.g. remote_backend.py,
    # not implemented in this release) rather than a fabricated 0.
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    # Thinking mode only: generated tokens spent on reasoning (part of
    # output_tokens; stripped from raw_text), and whether the reply ran out
    # of tokens before its reasoning ended (raw_text is then empty).
    reasoning_tokens: int | None = None
    reasoning_truncated: bool = False
    # KV-cache diagnostics (local backend only; None elsewhere):
    # ``kv_cache_path`` is "static" (fixed-length compiled cache),
    # "dynamic_fallback" (static cache configured but this request's
    # context did not fit, so the slow dynamic cache was used) or
    # "dynamic" (no static cache configured); ``kv_cache_capacity_tokens``
    # is the configured static capacity and ``context_required_tokens`` the
    # request's input tokens plus its reserved generation budget.
    kv_cache_path: str | None = None
    kv_cache_capacity_tokens: int | None = None
    context_required_tokens: int | None = None


class PlanMakerBackend(Protocol):
    async def generate(self, prompt: str, legal_action_ids: list[str]) -> BackendResponse:
        """Generate a response scoring every one of ``legal_action_ids``.

        Backends that size their own generation budget (see
        ``local_backend.py``) need the actual action count -- and the
        actual ID strings, not just how many there are, since a small
        model's response is one JSON entry per action ID and longer IDs
        (e.g. ``exploit:host-2-0:e_elasticsearch`` vs ``finish``) cost more
        tokens -- to avoid truncating the response as an episode's legal
        action space grows mid-run.
        """
        ...
