"""12,288-token static KV cache of the IJCAI Plan Maker: configuration, per-request
cache-path diagnostics (fast path vs dynamic fallback, never truncation) and their
propagation into the decision records and resource accounting."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

from marla.campaign.protocol import (
    PLAN_MAKER_STATIC_KV_CACHE_LEN,
    DecisionRegistry,
    check_research_config,
)
from marla.config.loader import load_config
from marla.config.models import StaticKVCacheConfig
from marla.messaging.schemas import AdvisoryResponsePayload
from marla.metrics.resource_accounting import ledger_from_decision_rows
from tests.test_plan_maker_model import _fake_backend, fake_static_cache  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parents[1]


def test_ijcai_template_uses_the_verified_12288_token_cache_and_general_default_is_unchanged():
    assert PLAN_MAKER_STATIC_KV_CACHE_LEN == 12288
    assert DecisionRegistry().resolve("static_kv_cache_max_len") == 12288
    config = load_config(ROOT / "examples/ijcai/assisted.yaml")
    (model,) = [a.model for a in config.agents if a.role == "plan_maker"]
    assert model.static_kv_cache.enabled and model.static_kv_cache.max_cache_len == 12288
    assert not [p for p in check_research_config(config) if "KV cache" in p]
    # the repository-wide default is not changed by the IJCAI decision
    assert StaticKVCacheConfig().max_cache_len == 8192 and StaticKVCacheConfig().enabled is False


def test_research_config_check_rejects_a_different_cache_capacity(tmp_path):
    text = (ROOT / "examples/ijcai/assisted.yaml").read_text()
    assert text.count("max_cache_len: 12288") == 1
    path = tmp_path / "assisted_8192.yaml"
    path.write_text(text.replace("max_cache_len: 12288", "max_cache_len: 8192"))
    assert any("max_cache_len 12288" in p for p in check_research_config(load_config(path)))


def test_fast_path_response_reports_static_path_capacity_and_required_context(fake_static_cache):  # noqa: F811
    backend = _fake_backend("instruct", [10, 13, 11])
    backend._model.config = "text-config"
    backend._static_cache_len = 12288
    response = asyncio.run(backend.generate("prompt", ["a"]))
    max_new = backend._model.generate_kwargs["max_new_tokens"]
    assert response.kv_cache_path == "static"
    assert response.kv_cache_capacity_tokens == 12288
    assert response.context_required_tokens == response.input_tokens + max_new
    assert backend.static_cache_fallbacks == 0


def test_over_capacity_request_falls_back_without_truncation_and_is_logged(fake_static_cache, caplog):  # noqa: F811
    backend = _fake_backend("instruct", [10, 13, 11])
    backend._static_cache_len = 3 + 10  # 3 prompt tokens + less than the 64-token output budget
    with caplog.at_level(logging.WARNING, logger="marla.models.local_backend"):
        response = asyncio.run(backend.generate("prompt", ["a"]))
    kwargs = backend._model.generate_kwargs
    assert response.kv_cache_path == "dynamic_fallback" and backend.static_cache_fallbacks == 1
    # no truncation: the full input is passed and the full output budget is kept
    assert response.input_tokens == 3 and kwargs["max_new_tokens"] >= 64
    assert response.context_required_tokens - response.kv_cache_capacity_tokens == 3 + kwargs["max_new_tokens"] - 13
    (record,) = [r for r in caplog.records if "static KV cache capacity" in r.getMessage()]
    assert "no truncation" in record.getMessage() and "13" in record.getMessage()


def test_backend_without_static_cache_reports_dynamic_path():
    response = asyncio.run(_fake_backend("instruct", [10, 13, 11]).generate("prompt", ["a"]))
    assert response.kv_cache_path == "dynamic" and response.kv_cache_capacity_tokens is None


def test_advisory_response_schema_accepts_only_known_cache_paths():
    body = dict(schema_version="1.8", run_id="r", request_id="q", scores={"a": 0.5}, model_version="m",
                prompt_version="p", knowledge_version="k", inference_latency_ms=1.0)
    ok = AdvisoryResponsePayload(**body, kv_cache_path="static", kv_cache_capacity_tokens=12288,
                                 context_required_tokens=11812)
    assert ok.kv_cache_path == "static"
    assert AdvisoryResponsePayload(**body).kv_cache_path is None  # optional for backends without it
    with pytest.raises(ValueError):
        AdvisoryResponsePayload(**body, kv_cache_path="truncated")


def test_ledger_summarises_fast_path_fallback_and_headroom_from_decision_rows():
    rows = [
        {"queried": "True", "response_latency_ms": "5000", "response_status": "accepted",
         "plan_maker_kv_cache_path": "static", "plan_maker_kv_cache_capacity_tokens": "12288",
         "plan_maker_context_required_tokens": "11812"},
        {"queried": "True", "response_latency_ms": "90000", "response_status": "accepted",
         "plan_maker_kv_cache_path": "dynamic_fallback", "plan_maker_kv_cache_capacity_tokens": "12288",
         "plan_maker_context_required_tokens": "13000"},
        # a cache replay carries no path and is excluded from the cache-path statistics
        {"queried": "True", "response_latency_ms": "4000", "response_status": "accepted",
         "plan_maker_cache_hit": "True", "plan_maker_kv_cache_path": ""},
        {"queried": "False"},
    ]
    kv = ledger_from_decision_rows(rows).summary()["kv_cache"]
    assert kv["configured_capacity_tokens"] == [12288]
    assert (kv["static_path_requests"], kv["dynamic_fallback_requests"]) == (1, 1)
    assert kv["fallback_rate"] == 0.5
    assert kv["max_context_required_tokens"] == 13000 and kv["min_headroom_tokens"] == -712
