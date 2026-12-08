"""Plan Maker model configuration: the Qwen3.8-27B default, instruct/thinking
modes, reasoning handling, alternative models and load failures.

Nothing here loads a large model: the chat-template logic is tested against
the real Qwen3.8-27B template (tests/data, Apache-2.0) rendered through a
tiny tokenizer, and generation against a fake model.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from pydantic import ValidationError

from marla.config.loader import load_config
from marla.config.models import DEFAULT_PLAN_MAKER_MODEL, PlanMakerModelConfig
from marla.config.templates import render_templates
from marla.models import backend_factory
from marla.models.local_backend import (
    LocalTransformersBackend,
    PlanMakerModelLoadError,
    chat_template_kwargs,
    split_reasoning,
)

REPO = Path(__file__).resolve().parents[1]
QWEN38_TEMPLATE = (REPO / "tests/data/qwen3_8_27b_chat_template.jinja").read_text()
PLAIN_TEMPLATE = "{% for m in messages %}{{ m['content'] }}{% endfor %}"


# --- configuration -----------------------------------------------------------------------------------


def test_default_model_is_qwen3_8_27b_in_instruct_mode():
    model = PlanMakerModelConfig(backend="local")
    assert DEFAULT_PLAN_MAKER_MODEL == "Qwen/Qwen3.8-27B"
    assert model.name == "Qwen/Qwen3.8-27B"
    assert model.mode == "instruct"
    assert model.reasoning_effort == "medium"
    assert model.weights is None and model.revision is None
    assert model.generation.do_sample is False
    assert model.device_map == "device" and model.quantization == "none"


def test_existing_models_remain_selectable():
    model = PlanMakerModelConfig(backend="local", name="Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens=256)
    assert model.name == "Qwen/Qwen2.5-1.5B-Instruct" and model.max_new_tokens == 256


@pytest.mark.parametrize(
    "fields",
    [
        {"mode": "reasoning"},
        {"reasoning_effort": "high"},
        {"generation": {"temperature": 0.7}},  # sampling parameter without do_sample
        {"generation": {"do_sample": True, "top_p": 1.5}},
        {"thinking_max_new_tokens": 0},
        {"quantization": "gptq"},
        {"unknown_field": 1},
    ],
)
def test_invalid_model_settings_are_rejected(fields):
    with pytest.raises(ValidationError):
        PlanMakerModelConfig(backend="local", **fields)


def test_inference_identity_records_mapping_and_only_relevant_reasoning_settings():
    instruct = PlanMakerModelConfig(backend="local", weights="Qwen/Qwen3.8-27B-FP8", revision="abc")
    identity = instruct.inference_identity()
    assert identity["name"] == "Qwen/Qwen3.8-27B"  # canonical identity preserved
    assert identity["weights"] == "Qwen/Qwen3.8-27B-FP8" and identity["revision"] == "abc"
    assert identity["mode"] == "instruct" and identity["reasoning_effort"] is None
    assert "thinking_max_new_tokens" not in identity

    thinking = PlanMakerModelConfig(backend="local", mode="thinking", reasoning_effort="low")
    identity = thinking.inference_identity()
    assert identity["mode"] == "thinking" and identity["reasoning_effort"] == "low"
    assert identity["thinking_max_new_tokens"] == 4096
    assert instruct.inference_identity() != PlanMakerModelConfig(backend="local").inference_identity()


def test_examples_and_init_template_default_to_qwen3_8_27b():
    example = load_config(REPO / "examples/assisted.yaml")
    model = example.agents[0].model
    assert (model.name, model.mode, model.reasoning_effort) == ("Qwen/Qwen3.8-27B", "instruct", "medium")
    template = yaml.safe_load(render_templates("scenario.yaml")["assisted.yaml"])
    model = template["agents"][0]["model"]
    assert (model["name"], model["mode"], model["reasoning_effort"]) == ("Qwen/Qwen3.8-27B", "instruct", "medium")


# --- chat-template switches --------------------------------------------------------------------------


def test_instruct_mode_sends_only_the_non_thinking_switch():
    assert chat_template_kwargs(QWEN38_TEMPLATE, "instruct", "medium", "m") == {"enable_thinking": False}


def test_thinking_mode_sends_the_switch_and_the_effort():
    assert chat_template_kwargs(QWEN38_TEMPLATE, "thinking", "medium", "m") == {
        "enable_thinking": True, "reasoning_effort": "medium",
    }
    assert chat_template_kwargs(QWEN38_TEMPLATE, "thinking", None, "m") == {"enable_thinking": True}


def test_plain_instruct_template_gets_no_extra_arguments():
    assert chat_template_kwargs(PLAIN_TEMPLATE, "instruct", "medium", "m") == {}
    assert chat_template_kwargs(None, "instruct", "medium", "m") == {}


def test_thinking_mode_fails_clearly_without_template_support():
    with pytest.raises(ValueError, match="no enable_thinking switch"):
        chat_template_kwargs(PLAIN_TEMPLATE, "thinking", "medium", "plain-model")
    with pytest.raises(ValueError, match="reasoning_effort: null"):
        chat_template_kwargs("{{ enable_thinking }}", "thinking", "low", "qwen3-like")


@pytest.fixture(scope="module")
def qwen38_tokenizer():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-LlamaForCausalLM")
    tokenizer.chat_template = QWEN38_TEMPLATE
    return tokenizer


def _render(tokenizer, **kwargs) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": "score"}], add_generation_prompt=True, tokenize=False, **kwargs
    )


def test_real_template_renders_a_closed_reasoning_block_in_instruct_mode(qwen38_tokenizer):
    rendered = _render(qwen38_tokenizer, **chat_template_kwargs(QWEN38_TEMPLATE, "instruct", "medium", "m"))
    assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "Reasoning effort" not in rendered


def test_real_template_opens_reasoning_with_the_requested_effort_in_thinking_mode(qwen38_tokenizer):
    for effort in ("low", "xhigh"):
        rendered = _render(qwen38_tokenizer, **chat_template_kwargs(QWEN38_TEMPLATE, "thinking", effort, "m"))
        assert rendered.endswith("<|im_start|>assistant\n<think>\n")
        assert f"Reasoning effort is set to {effort}" in rendered
    medium = _render(qwen38_tokenizer, **chat_template_kwargs(QWEN38_TEMPLATE, "thinking", "medium", "m"))
    assert medium.endswith("<think>\n") and "Reasoning effort is set to xhigh" not in medium


# --- reasoning stripping -----------------------------------------------------------------------------

END = 99


@pytest.mark.parametrize(
    ("ids", "mode", "expected"),
    [
        ([1, 2, END, 3, 4], "thinking", ([3, 4], 3, False)),
        ([1, END, 2, END, 5], "thinking", ([5], 4, False)),  # last close wins
        ([1, 2, 3], "thinking", ([], 3, True)),  # ran out of tokens while reasoning
        ([1, 2, 3], "instruct", ([1, 2, 3], 0, False)),
        ([END, 7], "instruct", ([7], 1, False)),
        ([1, 2], "thinking", ([], 2, True)),
    ],
)
def test_split_reasoning(ids, mode, expected):
    assert split_reasoning(ids, END, mode) == expected


def test_split_reasoning_without_a_think_token():
    assert split_reasoning([1, 2], None, "instruct") == ([1, 2], 0, False)


# --- generation with a fake model --------------------------------------------------------------------


class _FakeTokenizer:
    chat_template = QWEN38_TEMPLATE
    eos_token_id = 0
    unk_token_id = None
    vocabulary = {"</think>": 50, "{": 10, "}": 11, "draft": 12, "x": 13}

    def __init__(self):
        self.template_kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.template_kwargs = {k: v for k, v in kwargs.items() if k in ("enable_thinking", "reasoning_effort")}
        return SimpleNamespace(
            to=lambda device: {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3)}
        )

    def convert_tokens_to_ids(self, token):
        return self.vocabulary.get(token)

    def encode(self, text, add_special_tokens=False):
        return [13] * max(len(text) // 4, 1)

    def decode(self, ids, skip_special_tokens=True):
        names = {v: k for k, v in self.vocabulary.items()}
        return "".join(names.get(i, "?") for i in ids)


class _FakeModel:
    device = "cpu"

    def __init__(self, generated: list[int]):
        self.generated = generated
        self.generate_kwargs = None

    def generate(self, input_ids, attention_mask, **kwargs):
        self.generate_kwargs = kwargs
        return torch.tensor([input_ids[0].tolist() + self.generated])


def _fake_backend(mode: str, generated: list[int], effort: str | None = "medium", generation=None):
    backend = object.__new__(LocalTransformersBackend)
    backend.mode = mode
    backend.model_name = "Qwen/Qwen3.8-27B"
    backend._torch = torch
    backend._tokenizer = _FakeTokenizer()
    backend._model = _FakeModel(generated)
    backend._has_chat_template = True
    backend._template_kwargs = chat_template_kwargs(QWEN38_TEMPLATE, mode, effort, backend.model_name)
    backend._think_end_id = 50
    backend._max_new_tokens = 64
    backend._thinking_max_new_tokens = 1000
    backend._generation_kwargs = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
    if generation is not None:
        backend._generation_kwargs = generation
    backend._static_cache_len = None
    backend._static_cache = None
    backend.static_cache_fallbacks = 0
    return backend


class _FakeStaticCache:
    """Stands in for transformers.StaticCache: records allocations and resets."""

    created = []

    def __init__(self, config, max_cache_len):
        self.config, self.max_cache_len, self.resets = config, max_cache_len, 0
        _FakeStaticCache.created.append(self)

    def reset(self):
        self.resets += 1


@pytest.fixture
def fake_static_cache(monkeypatch):
    import transformers

    _FakeStaticCache.created = []
    monkeypatch.setattr(transformers, "StaticCache", _FakeStaticCache)
    return _FakeStaticCache


def test_thinking_reply_is_answered_after_its_reasoning():
    # reasoning "draft{x}" contains braces that must never reach the JSON parser
    backend = _fake_backend("thinking", [12, 10, 13, 11, 50, 10, 13, 11])
    response = asyncio.run(backend.generate("prompt", ["a"]))
    assert response.raw_text == "{x}"
    assert response.reasoning_tokens == 5 and response.reasoning_truncated is False
    assert response.output_tokens == 8 and response.total_tokens == 3 + 8
    assert backend._tokenizer.template_kwargs == {"enable_thinking": True, "reasoning_effort": "medium"}
    # the reasoning budget is added on top of the answer budget
    assert backend._model.generate_kwargs["max_new_tokens"] >= 64 + 1000


def test_truncated_reasoning_yields_an_empty_answer():
    backend = _fake_backend("thinking", [12, 10, 13, 11])
    response = asyncio.run(backend.generate("prompt", ["a"]))
    assert response.raw_text == "" and response.reasoning_truncated is True and response.reasoning_tokens == 4


def test_instruct_reply_is_the_whole_generation_and_sends_no_effort():
    backend = _fake_backend("instruct", [10, 13, 11])
    response = asyncio.run(backend.generate("prompt", ["a"]))
    assert response.raw_text == "{x}" and response.reasoning_tokens is None
    assert backend._tokenizer.template_kwargs == {"enable_thinking": False}
    assert backend._model.generate_kwargs["max_new_tokens"] < 1000
    assert backend._model.generate_kwargs["do_sample"] is False


def test_sampling_settings_reach_generate():
    generation = {"do_sample": True, "temperature": 0.6, "top_p": 0.95}
    backend = _fake_backend("instruct", [10, 11], generation=generation)
    asyncio.run(backend.generate("prompt", ["a"]))
    assert {k: backend._model.generate_kwargs[k] for k in generation} == generation


# --- construction ------------------------------------------------------------------------------------


def test_factory_passes_every_model_setting(monkeypatch):
    captured = {}

    def fake_init(self, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(LocalTransformersBackend, "__init__", fake_init)
    model = PlanMakerModelConfig(
        backend="local", weights="/models/qwen", revision="r1", mode="thinking", reasoning_effort="xhigh",
        dtype="bfloat16", device_map="auto", generation={"do_sample": True, "temperature": 0.6},
    )
    backend = backend_factory.build_backend(model, "gpu")
    assert isinstance(backend, LocalTransformersBackend)
    assert captured["model_name"] == "Qwen/Qwen3.8-27B" and captured["weights"] == "/models/qwen"
    assert captured["revision"] == "r1" and captured["mode"] == "thinking"
    assert captured["reasoning_effort"] == "xhigh" and captured["dtype"] == "bfloat16"
    assert captured["device_map"] == "auto" and captured["device"] == "gpu"
    assert captured["generation"] == {"do_sample": True, "temperature": 0.6, "top_p": None, "top_k": None}
    assert captured["static_kv_cache"] == {"enabled": False, "max_cache_len": 8192}


def test_unloadable_model_fails_instead_of_substituting(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(PlanMakerModelLoadError, match="Qwen/Qwen3.8-27B.*no-such-local-dir"):
        LocalTransformersBackend(model_name="Qwen/Qwen3.8-27B", device="cpu", weights="/no-such-local-dir/qwen")


@pytest.mark.integration
def test_thinking_mode_is_refused_for_a_model_without_the_switch():
    with pytest.raises(ValueError, match="enable_thinking"):
        LocalTransformersBackend(
            model_name="hf-internal-testing/tiny-random-LlamaForCausalLM", device="cpu", mode="thinking"
        )


@pytest.mark.integration
def test_small_instruct_model_still_loads_and_generates():
    backend = LocalTransformersBackend(
        model_name="hf-internal-testing/tiny-random-LlamaForCausalLM", device="cpu", max_new_tokens=4
    )
    response = asyncio.run(backend.generate("hello", []))
    assert isinstance(response.raw_text, str) and response.reasoning_tokens is None


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({}, {"device_map": "cpu", "dtype": "auto"}),
        ({"device_map": "auto", "dtype": "bfloat16", "revision": "r2"}, {"device_map": "auto", "revision": "r2"}),
    ],
)
def test_load_arguments(monkeypatch, settings, expected):
    import transformers

    loaded = {}

    class FakeTokenizerFactory:
        @staticmethod
        def from_pretrained(source, revision=None):
            loaded["tokenizer"] = (source, revision)
            return _FakeTokenizer()

    class FakeModelFactory:
        @staticmethod
        def from_pretrained(source, **kwargs):
            loaded["model"] = (source, kwargs)
            return SimpleNamespace(eval=lambda: None, device="cpu")

    monkeypatch.setattr(transformers, "AutoTokenizer", FakeTokenizerFactory)
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", FakeModelFactory)
    LocalTransformersBackend(model_name="Qwen/Qwen3.8-27B", device="cpu", weights="Qwen/Qwen3.8-27B-FP8", **settings)
    source, kwargs = loaded["model"]
    assert source == "Qwen/Qwen3.8-27B-FP8" and loaded["tokenizer"][0] == "Qwen/Qwen3.8-27B-FP8"
    for key, value in expected.items():
        assert kwargs[key] == value
    if "dtype" in settings:
        assert kwargs["dtype"] is torch.bfloat16
    assert "quantization_config" not in kwargs


def test_fp8_dequantize_requests_dequantized_loading(monkeypatch):
    import transformers

    captured = {}

    class FakeModelFactory:
        @staticmethod
        def from_pretrained(source, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(eval=lambda: None, device="cpu")

    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: _FakeTokenizer()))
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", FakeModelFactory)
    LocalTransformersBackend(
        model_name="Qwen/Qwen3.8-27B", device="cpu", weights="Qwen/Qwen3.8-27B-FP8", quantization="fp8_dequantize"
    )
    config = captured["quantization_config"]
    assert type(config).__name__ == "FineGrainedFP8Config" and config.dequantize is True


# --- static key/value cache ----------------------------------------------------------------------------


def test_static_kv_cache_is_off_by_default_and_absent_from_the_identity():
    model = PlanMakerModelConfig(backend="local")
    assert model.static_kv_cache.enabled is False
    assert "static_kv_cache" not in model.inference_identity()
    enabled = PlanMakerModelConfig(backend="local", static_kv_cache={"enabled": True, "max_cache_len": 4096})
    assert enabled.inference_identity()["static_kv_cache"] == {"enabled": True, "max_cache_len": 4096}
    with pytest.raises(ValueError):
        PlanMakerModelConfig(backend="local", static_kv_cache={"enabled": True, "max_cache_len": 0})


def test_static_kv_cache_reaches_generate_with_its_fixed_length(fake_static_cache):
    backend = _fake_backend("instruct", [10, 13, 11])
    backend._model.config = "text-config"
    backend._static_cache_len = 2048
    asyncio.run(backend.generate("prompt", ["a"]))
    (cache,) = fake_static_cache.created
    assert backend._model.generate_kwargs["past_key_values"] is cache
    assert cache.max_cache_len == 2048 and cache.config == "text-config"
    assert not {"cache_implementation", "max_cache_len"} & set(backend._model.generate_kwargs)
    assert backend.static_cache_fallbacks == 0


def test_one_static_cache_is_reused_and_reset_for_every_request(fake_static_cache):
    # A fresh cache per request makes the compiled decoding record (and keep) a new
    # CUDA graph per request -- the host-memory leak that OOM-killed a 16 h run.
    backend = _fake_backend("instruct", [10, 13, 11])
    backend._model.config = "text-config"
    backend._static_cache_len = 2048
    for _ in range(3):
        asyncio.run(backend.generate("prompt", ["a"]))
        assert backend._model.generate_kwargs["past_key_values"] is fake_static_cache.created[0]
    assert len(fake_static_cache.created) == 1
    assert fake_static_cache.created[0].resets == 2  # every request after the first starts from a zeroed cache


def test_a_request_too_long_for_the_static_cache_uses_the_dynamic_cache(fake_static_cache):
    backend = _fake_backend("instruct", [10, 13, 11])
    backend._static_cache_len = 3 + 10  # the 3 prompt tokens plus fewer than the 64-token budget
    asyncio.run(backend.generate("prompt", ["a"]))
    assert not {"past_key_values", "cache_implementation"} & set(backend._model.generate_kwargs)
    assert backend.static_cache_fallbacks == 1 and fake_static_cache.created == []


def test_disabled_static_kv_cache_sends_no_cache_arguments():
    backend = _fake_backend("instruct", [10, 13, 11])
    asyncio.run(backend.generate("prompt", ["a"]))
    assert not {"past_key_values", "cache_implementation", "max_cache_len"} & set(backend._model.generate_kwargs)


def test_static_kv_cache_is_compiled_by_a_warm_up_at_load(monkeypatch, fake_static_cache):
    import transformers

    calls = []

    class Tokenizer(_FakeTokenizer):
        def __call__(self, text, return_tensors=None):
            return SimpleNamespace(to=lambda device: {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2)})

    class Model(_FakeModel):
        config = "text-config"

        def eval(self):
            return self

        def generate(self, input_ids, attention_mask, **kwargs):
            calls.append(kwargs)
            return torch.tensor([input_ids[0].tolist() + [13] * kwargs["max_new_tokens"]])

    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: Tokenizer()))
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", SimpleNamespace(from_pretrained=lambda *a, **k: Model([])))
    backend = LocalTransformersBackend(model_name="Qwen/Qwen3.8-27B", device="cpu",
                                       static_kv_cache={"enabled": True, "max_cache_len": 1024})
    (cache,) = fake_static_cache.created
    assert len(calls) == 2 and all(c["past_key_values"] is cache for c in calls) and cache.max_cache_len == 1024
    assert backend.static_cache_warmup_seconds is not None and backend.static_cache_fallbacks == 0
    calls.clear()
    LocalTransformersBackend(model_name="Qwen/Qwen3.8-27B", device="cpu")
    assert calls == []


def test_config_hash_ignores_a_disabled_static_kv_cache_and_includes_an_enabled_one():
    from marla.config.loader import config_hash, parse_config

    data = yaml.safe_load((REPO / "examples/assisted.yaml").read_text())
    base = config_hash(parse_config(data))
    data["agents"][0]["model"]["static_kv_cache"] = {"enabled": False, "max_cache_len": 8192}
    assert config_hash(parse_config(data)) == base
    data["agents"][0]["model"]["static_kv_cache"] = {"enabled": True}
    assert config_hash(parse_config(data)) != base
