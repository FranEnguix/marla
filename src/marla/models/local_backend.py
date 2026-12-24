"""Local HuggingFace transformers backend for the Plan Maker (Milestone 9).

Deliberate deviation from spec section 4.1 ("blocking Plan Maker inference
must not block the shared asyncio loop... should run via
asyncio.to_thread"): in this SPADE deployment, ``asyncio.to_thread`` (and an
explicit ``ThreadPoolExecutor`` -- it isn't the default-executor path
specifically) reproducibly hangs *indefinitely* when used to run a real
``transformers`` ``generate()`` call from inside SPADE's multi-agent async
context, which unconditionally runs on ``uvloop`` with no supported way to
disable it. A trivial non-torch call through the same executor (e.g.
``asyncio.to_thread(time.sleep, ...)``) does not hang, so this is specific
to torch/transformers generation off the main thread here, not threading or
pyjabber/presence in general (both were isolated and ruled out).

Given the spec's own "no elapsed timeout" design, a hang here is silent and
permanent for a real training run -- far worse than the brief blocking
delay of running generation directly on the event loop thread, which is
otherwise idle during inference anyway (nothing else can usefully proceed
without the Plan Maker's response). This backend therefore calls
``generate()`` synchronously. Device resolution follows the same
``cpu | gpu | auto`` semantics as every other locally executed model (spec
section 18): a ``gpu`` request that can't actually initialize CUDA raises
before the agent ever loads weights, let alone reports ready.

Instruct vs. thinking mode (``model.mode``): both are selected through the
model's own chat template -- ``enable_thinking=False`` (instruct) or
``enable_thinking=True`` plus ``reasoning_effort`` (thinking), never both
switches at once (:func:`chat_template_kwargs`). Reasoning is cut off the
generated token sequence at the last ``</think>`` before decoding
(:func:`split_reasoning`), so only the answer reaches the strict JSON
parser. ``weights`` loads the canonical ``name`` from another location or
registered ID; a load failure raises :class:`PlanMakerModelLoadError` and
never falls back to a different model.

Static key/value cache (``model.static_kv_cache``): with ``enabled`` the
backend generates with ``cache_implementation="static"`` and one fixed
``max_cache_len``, for which transformers compiles the per-token decoding
step; the default dynamic cache runs it eagerly, and its per-token
Python/kernel-launch overhead then dominates consultation latency. The
compilation happens once, in a short warm-up generation at load time
(``static_cache_warmup_seconds``), not inside the first consultation. A
request that does not fit the fixed length is served with the dynamic cache
(never truncated), counted (``static_cache_fallbacks``), logged as a warning,
and reported per response (``BackendResponse.kv_cache_path``). Compiled decoding is faster but not
bitwise repeatable (see :class:`marla.config.models.StaticKVCacheConfig`).

The backend allocates ONE static cache and zeroes it (``reset()``) before each
request instead of letting ``generate()`` build a fresh one per call. The
compiled decoding step runs as a CUDA graph that captures the cache tensors'
addresses, so a fresh cache per call records a new graph on every request and
the old graphs are never released: host memory grew without bound (measured
~5.6 MB per request for Qwen2.5-1.5B and ~2.5 GB/h in an assisted Qwen3.8-27B
training run, which the kernel OOM-killed after 16 h).
"""

from __future__ import annotations

import logging
import time
from typing import Any

from marla.models.plan_maker_backend import BackendResponse
from marla.runtime.device import DeviceRequest, resolve_device

logger = logging.getLogger(__name__)

# Token that closes a reasoning block in thinking-capable chat models (Qwen3
# family and successors). Matched by token id on the generated sequence, so
# it is found whether or not the tokenizer treats it as a special token.
THINK_END_TOKEN = "</think>"
THINK_START_TOKEN = "<think>"


class PlanMakerModelLoadError(RuntimeError):
    """The configured Plan Maker model could not be loaded. Never answered by
    loading some other model instead."""


def chat_template_kwargs(
    chat_template: str | None, mode: str, reasoning_effort: str | None, model_name: str
) -> dict[str, Any]:
    """The extra ``apply_chat_template`` arguments for ``mode``.

    The template itself says what it supports: ``enable_thinking`` (the
    instruct/thinking switch) and ``reasoning_effort``. Instruct mode sends
    ``enable_thinking=False`` when the template has the switch and nothing
    otherwise (a plain instruct model); it never sends a reasoning effort.
    Thinking mode needs the switch and sends ``enable_thinking=True`` plus the
    effort, when one is configured. Unsupported combinations raise instead of
    being silently dropped.
    """
    template = chat_template or ""
    has_switch = "enable_thinking" in template
    has_effort = "reasoning_effort" in template
    if mode == "instruct":
        return {"enable_thinking": False} if has_switch else {}
    if mode != "thinking":
        raise ValueError(f"unknown Plan Maker mode {mode!r}")
    if not has_switch:
        raise ValueError(
            f"model.mode: thinking requested, but the chat template of {model_name!r} has no "
            "enable_thinking switch; use mode: instruct"
        )
    kwargs: dict[str, Any] = {"enable_thinking": True}
    if reasoning_effort is not None:
        if not has_effort:
            raise ValueError(
                f"model.reasoning_effort: {reasoning_effort} requested, but the chat template of "
                f"{model_name!r} has no reasoning_effort parameter; set reasoning_effort: null"
            )
        kwargs["reasoning_effort"] = reasoning_effort
    return kwargs


def split_reasoning(generated_ids: list[int], think_end_id: int | None, mode: str) -> tuple[list[int], int, bool]:
    """``(answer_ids, reasoning_token_count, reasoning_truncated)``.

    Everything up to and including the LAST ``</think>`` is reasoning and
    never reaches the response parser (it may contain braces or draft JSON).
    In thinking mode a reply without ``</think>`` ran out of tokens inside its
    reasoning: it has no answer (empty, so the Gatekeeper's correction path
    handles it). In instruct mode the template already closes the reasoning
    block in the prompt, so the whole reply is the answer.
    """
    if think_end_id is not None and think_end_id in generated_ids:
        end = len(generated_ids) - 1 - generated_ids[::-1].index(think_end_id)
        return generated_ids[end + 1 :], end + 1, False
    if mode == "thinking":
        return [], len(generated_ids), True
    return generated_ids, 0, False


class LocalTransformersBackend:
    """Loads a chat-instruct causal LM and generates via a plain user-turn prompt."""

    # A response is one JSON entry per action ID -- roughly
    # `"<action_id>": 0.85,\n` -- plus the ```json fence/braces wrapping the
    # whole object. Fixed per-call overhead for quotes/colon/score digits/
    # comma/newline/indentation around each entry (the ID itself is counted
    # separately, in real tokens, since IDs vary a lot in length: "finish"
    # vs "exploit:host-2-0:e_elasticsearch").
    _JSON_WRAPPER_TOKENS = 20
    _PER_ACTION_OVERHEAD_TOKENS = 10
    # This is an estimate, not an exact count (JSON escaping, whitespace
    # variance, and small-model formatting quirks all move the real number
    # around) -- padding by 50% costs a bit of generation time on a
    # response that would have fit anyway, but a truncated response is
    # rejected outright and the whole consultation (all max_schema_revisions
    # retries) has to be repeated, which costs far more.
    _SAFETY_MARGIN = 1.5

    def __init__(
        self,
        model_name: str,
        device: DeviceRequest,
        max_new_tokens: int = 512,
        *,
        weights: str | None = None,
        revision: str | None = None,
        mode: str = "instruct",
        reasoning_effort: str | None = "medium",
        thinking_max_new_tokens: int = 4096,
        dtype: str = "auto",
        device_map: str = "device",
        quantization: str = "none",
        generation: dict[str, Any] | None = None,
        static_kv_cache: dict[str, Any] | None = None,
    ):
        # Imported lazily: transformers/torch model loading is heavy and only
        # needed when the local backend is actually selected (extra `local-lm`).
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "The local Plan Maker backend needs the optional 'local-lm' extra "
                "(transformers, accelerate). Install it with: "
                'pip install -e ".[local-lm]"'
            ) from exc

        resolved = resolve_device(device)
        self.resolved_device = resolved.resolved
        self.requested_device = resolved.requested
        self.model_name = model_name
        self.weights_source = weights or model_name
        self.mode = mode
        self._max_new_tokens = max_new_tokens
        self._thinking_max_new_tokens = thinking_max_new_tokens
        self._torch = torch

        load_kwargs: dict[str, Any] = {
            "dtype": dtype if dtype == "auto" else getattr(torch, dtype),
            "device_map": "auto" if device_map == "auto" else self.resolved_device,
        }
        if revision is not None:
            load_kwargs["revision"] = revision
        if quantization == "fp8_dequantize":
            from transformers import FineGrainedFP8Config

            # Only the loading attribute is taken from here; block size and
            # unconverted modules come from the checkpoint's own config.
            load_kwargs["quantization_config"] = FineGrainedFP8Config(dequantize=True)
        elif quantization != "none":
            load_kwargs["quantization_config"] = _bitsandbytes_config(quantization)
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.weights_source, revision=revision)
            self._model = AutoModelForCausalLM.from_pretrained(self.weights_source, **load_kwargs)
        except Exception as exc:
            raise PlanMakerModelLoadError(
                f"could not load the Plan Maker model {model_name!r} from {self.weights_source!r}"
                f"{f' (revision {revision})' if revision else ''}: {exc}"
            ) from exc
        self._model.eval()

        template = self._tokenizer.chat_template
        if isinstance(template, dict):  # named templates
            template = "\n".join(str(t) for t in template.values())
        self._has_chat_template = bool(template)
        # Raises for unsupported mode/effort combinations before any request is served.
        self._template_kwargs = chat_template_kwargs(template, mode, reasoning_effort, model_name)
        think_end = self._tokenizer.convert_tokens_to_ids(THINK_END_TOKEN) if self._has_chat_template else None
        unknown = getattr(self._tokenizer, "unk_token_id", None)
        self._think_end_id = think_end if isinstance(think_end, int) and think_end != unknown else None
        if mode == "thinking" and self._think_end_id is None:
            raise ValueError(f"model.mode: thinking requested, but {model_name!r} has no {THINK_END_TOKEN} token")

        generation = generation or {}
        if generation.get("do_sample"):
            self._generation_kwargs = {"do_sample": True} | {
                k: generation[k] for k in ("temperature", "top_p", "top_k") if generation.get(k) is not None
            }
        else:
            # Greedy: explicitly clear the sampling defaults a model ships in
            # its generation_config.json instead of letting them leak in.
            self._generation_kwargs = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}

        static_kv_cache = static_kv_cache or {}
        self._static_cache_len: int | None = (
            int(static_kv_cache.get("max_cache_len", 8192)) if static_kv_cache.get("enabled") else None
        )
        self._static_cache = None  # allocated on first static request, then reset() per request
        self.static_cache_fallbacks = 0
        self.static_cache_warmup_seconds: float | None = None
        if self._static_cache_len is not None:
            self._warm_up_static_cache()

    @classmethod
    def from_config(cls, model_config, device: DeviceRequest) -> "LocalTransformersBackend":
        return cls(
            model_name=model_config.name,
            device=device,
            max_new_tokens=model_config.max_new_tokens,
            weights=model_config.weights,
            revision=model_config.revision,
            mode=model_config.mode,
            reasoning_effort=model_config.reasoning_effort,
            thinking_max_new_tokens=model_config.thinking_max_new_tokens,
            dtype=model_config.dtype,
            device_map=model_config.device_map,
            quantization=model_config.quantization,
            generation=model_config.generation.model_dump(),
            static_kv_cache=model_config.static_kv_cache.model_dump(),
        )

    def _kv_cache_decision(self, input_length: int, max_new_tokens: int) -> tuple[str, dict[str, Any]]:
        """(cache path, generate() kwargs) for one request.

        A request whose context (input plus reserved generation budget) exceeds
        the configured static capacity is never truncated: it falls back to
        the dynamic cache -- correct but several times slower -- is counted in
        ``static_cache_fallbacks`` and logged with its size and the shortfall.
        """
        if self._static_cache_len is None:
            return "dynamic", {}
        required = input_length + max_new_tokens
        if required > self._static_cache_len:
            self.static_cache_fallbacks += 1
            logger.warning(
                "Plan Maker request needs %d context tokens (%d input + %d reserved output), %d more than the "
                "static KV cache capacity of %d: falling back to the dynamic cache (slow path, no truncation; "
                "fallback %d of this backend)",
                required, input_length, max_new_tokens, required - self._static_cache_len,
                self._static_cache_len, self.static_cache_fallbacks,
            )
            return "dynamic_fallback", {}
        return "static", {"past_key_values": self._reusable_static_cache()}

    def _reusable_static_cache(self):
        """The backend's single fixed-length static cache, zeroed for a new request
        (see the module docstring: a per-call cache leaks one CUDA graph per call)."""
        if self._static_cache is None:
            from transformers import StaticCache

            self._static_cache = StaticCache(config=self._model.config, max_cache_len=self._static_cache_len)
        else:
            self._static_cache.reset()
        return self._static_cache

    def _warm_up_static_cache(self) -> None:
        """Compile the static-cache decoding step now (a few tokens of a short
        prompt with the configured fixed length), not in the first consultation."""
        start = time.monotonic()
        inputs = self._tokenizer("warm-up", return_tensors="pt").to(self._model.device)
        with self._torch.no_grad():
            for _ in range(2):  # the second call confirms the compiled graph is reused
                self._model.generate(
                    **inputs, max_new_tokens=4, min_new_tokens=4, pad_token_id=self._tokenizer.eos_token_id,
                    **self._generation_kwargs, past_key_values=self._reusable_static_cache(),
                )
        self.static_cache_warmup_seconds = time.monotonic() - start

    async def generate(self, prompt: str, legal_action_ids: list[str]) -> BackendResponse:
        # See the module docstring: asyncio.to_thread hangs indefinitely for
        # this exact call in this environment, so this runs synchronously.
        max_new_tokens = max(self._max_new_tokens, self._estimate_max_new_tokens(legal_action_ids))
        if self.mode == "thinking":
            max_new_tokens += self._thinking_max_new_tokens
        return self._generate_sync(prompt, max_new_tokens)

    def _estimate_max_new_tokens(self, legal_action_ids: list[str]) -> int:
        if not legal_action_ids:
            return self._max_new_tokens
        id_tokens = sum(len(self._tokenizer.encode(action_id, add_special_tokens=False)) for action_id in legal_action_ids)
        estimate = self._JSON_WRAPPER_TOKENS + id_tokens + self._PER_ACTION_OVERHEAD_TOKENS * len(legal_action_ids)
        return int(estimate * self._SAFETY_MARGIN)

    def _generate_sync(self, prompt: str, max_new_tokens: int) -> BackendResponse:
        start = time.monotonic()
        device = self._model.device
        # apply_chat_template(..., return_tensors="pt") and a plain tokenizer
        # call both return a BatchEncoding (input_ids + attention_mask), not
        # a raw tensor -- unpacked as kwargs below so generate() gets the
        # attention_mask too, not just input_ids.
        if self._has_chat_template:
            messages = [{"role": "user", "content": prompt}]
            inputs = self._tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
                **self._template_kwargs,
            ).to(device)
        else:
            # Base (non-instruct-tuned) models have no chat template configured.
            inputs = self._tokenizer(prompt, return_tensors="pt").to(device)

        input_length = inputs["input_ids"].shape[-1]
        kv_cache_path, cache_kwargs = self._kv_cache_decision(int(input_length), max_new_tokens)
        with self._torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                pad_token_id=self._tokenizer.eos_token_id,
                **self._generation_kwargs,
                **cache_kwargs,
            )

        generated = output_ids[0][input_length:].tolist()
        answer_ids, reasoning_tokens, truncated = split_reasoning(generated, self._think_end_id, self.mode)
        text = self._tokenizer.decode(answer_ids, skip_special_tokens=True)
        latency_ms = (time.monotonic() - start) * 1000
        input_tokens = int(input_length)
        output_tokens = len(generated)
        return BackendResponse(
            raw_text=text,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            reasoning_tokens=reasoning_tokens if self.mode == "thinking" else None,
            reasoning_truncated=truncated,
            kv_cache_path=kv_cache_path,
            kv_cache_capacity_tokens=self._static_cache_len,
            context_required_tokens=input_tokens + max_new_tokens,
        )


def _bitsandbytes_config(quantization: str):
    try:
        import bitsandbytes  # noqa: F401
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        raise ImportError(f"model.quantization: {quantization} needs the bitsandbytes package") from exc
    if quantization == "bitsandbytes_8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(load_in_4bit=True)
