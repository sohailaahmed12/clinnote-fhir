"""Real engine on vLLM. Owner: Yomna.

What vLLM gives us (see docs/NOTES_YOMNA.md for the plain-English version):
  * continuous batching  - many requests share the GPU, new ones join every decode step
  * prefix caching       - the fixed instruction part of the prompt is computed once and reused
  * guided decoding      - the JSON schema is turned into a mask, so only valid tokens can be picked
  * abort                - a cancelled request is removed from the batch and its GPU memory is freed

STATUS: written against vLLM's documented API and unit-tested here ONLY against a fake vLLM core
(tests/test_serving.py). It has NOT been run on a real GPU yet - see docs/RUNBOOK_YOMNA.md.
"""
import asyncio
import logging
import os
import uuid
from contextlib import aclosing
from time import perf_counter

from app import config
from app.serving.base import GenResult, InferenceEngine

log = logging.getLogger(__name__)

_NO_QUANT = {"", "none", "fp16", "float16", "fp32", "bf16", "bfloat16"}


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


class VLLMEngine(InferenceEngine):
    def __init__(self, core=None, params_factory=None, tokenizer=None):
        """core / params_factory / tokenizer are only injected by the unit tests (fake vLLM)."""
        self.model = config.MODEL_NAME
        q = (config.QUANTIZATION or "").strip().lower()
        self.quantization = None if q in _NO_QUANT else q
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "1024"))
        self.use_chat_template = _env_bool("USE_CHAT_TEMPLATE", True)
        self._params_factory = params_factory or self._vllm_params
        self._tokenizer = tokenizer
        self._active: set[str] = set()       # request ids currently running on the GPU
        self._cancelled: set[str] = set()    # ids we aborted on purpose

        if core is not None:
            self.core = core
            return
        if not self.model:
            raise ValueError("MODEL_NAME is empty. Set it in .env (e.g. Qwen/Qwen2.5-7B-Instruct-AWQ).")

        from vllm import AsyncEngineArgs, AsyncLLMEngine   # imported late: needs a CUDA GPU

        args = AsyncEngineArgs(
            model=self.model,
            quantization=self.quantization,                       # "awq" or None (= FP16 baseline)
            dtype="float16",                                      # T4 has no bfloat16
            max_num_seqs=config.MAX_BATCH,                        # how many notes share the GPU at once
            enable_prefix_caching=_env_bool("ENABLE_PREFIX_CACHING", True),
            gpu_memory_utilization=float(os.getenv("GPU_MEMORY_UTILIZATION", "0.90")),
            max_model_len=int(os.getenv("MAX_MODEL_LEN", "4096")),  # notes are short; a small limit saves KV memory
        )
        self.core = AsyncLLMEngine.from_engine_args(args)
        log.info("vLLM loaded %s (quantization=%s)", self.model, self.quantization)

    # ---------- helpers ----------
    def _vllm_params(self, json_schema: dict, final_only: bool):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        kwargs = dict(
            temperature=0.0,                  # extraction should be deterministic
            max_tokens=self.max_tokens,       # also stops a runaway-whitespace loop
            output_kind=RequestOutputKind.FINAL_ONLY if final_only else RequestOutputKind.CUMULATIVE,
        )
        if json_schema is None:           # no schema = unconstrained (the schema experiment)
            return SamplingParams(**kwargs)
        try:   # current vLLM (the old guided_decoding field was removed in v0.12)
            from vllm.sampling_params import StructuredOutputsParams
            return SamplingParams(structured_outputs=StructuredOutputsParams(json=json_schema), **kwargs)
        except ImportError:   # older vLLM
            from vllm.sampling_params import GuidedDecodingParams
            return SamplingParams(guided_decoding=GuidedDecodingParams(json=json_schema), **kwargs)

    def _format(self, prompt: str) -> str:
        """Instruct models expect their chat template. The template adds a FIXED prefix, so
        prefix caching still works (shared instructions first, the note last)."""
        if not self.use_chat_template:
            return prompt
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.model)
        return self._tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)

    @property
    def num_active(self) -> int:
        return len(self._active)

    # ---------- contract ----------
    async def generate_stream(self, prompt, json_schema, request_id=None):
        rid = request_id or f"stream-{uuid.uuid4().hex}"
        params = self._params_factory(json_schema, False)
        sent = 0
        self._active.add(rid)
        try:
            # aclosing: if the consumer stops reading and closes us, the vLLM generator is closed
            # too, and vLLM aborts the request (belt and braces with the abort in `finally`).
            async with aclosing(self.core.generate(self._format(prompt), params, rid)) as outputs:
                async for out in outputs:
                    text = out.outputs[0].text           # cumulative text so far
                    if len(text) > sent:
                        yield text[sent:]                # we send only the NEW part (the delta)
                        sent = len(text)
        except asyncio.CancelledError:
            if rid in self._cancelled:                   # our own abort() ended the stream: finish cleanly
                return
            raise
        finally:
            self._active.discard(rid)
            if rid not in self._cancelled:
                await self._abort(rid)                   # no-op if it already finished
            self._cancelled.discard(rid)

    async def _run_one(self, prompt: str, json_schema: dict, rid: str) -> GenResult:
        params = self._params_factory(json_schema, False)
        t0 = perf_counter()
        ttft, last = None, None
        self._active.add(rid)
        try:
            async for out in self.core.generate(self._format(prompt), params, rid):
                last = out
                if ttft is None and out.outputs[0].text:
                    ttft = perf_counter() - t0
        finally:
            self._active.discard(rid)
        if last is None:
            raise RuntimeError(f"vLLM returned nothing for request {rid}")
        comp = last.outputs[0]
        if getattr(comp, "finish_reason", None) == "length":
            log.warning("request %s hit max_tokens=%s: its JSON is probably cut off", rid, self.max_tokens)
        return GenResult(text=comp.text, n_tokens=len(getattr(comp, "token_ids", []) or []) or None,
                         ttft_s=ttft, total_s=perf_counter() - t0)

    async def generate_batch_detailed(self, prompts, json_schema):
        """Submit ALL prompts at once; vLLM's scheduler batches them. gather() keeps input order."""
        batch_id = uuid.uuid4().hex[:8]

        async def safe(i: int, p: str) -> GenResult:
            try:
                return await self._run_one(p, json_schema, f"batch-{batch_id}-{i}")
            except Exception as e:     # one bad note must not kill the other 31
                log.error("batch item %d failed: %s: %s", i, type(e).__name__, e)
                return GenResult(text="")   # empty -> fails validation later, reported as not valid

        return list(await asyncio.gather(*(safe(i, p) for i, p in enumerate(prompts))))

    async def generate_batch(self, prompts, json_schema):
        return [r.text for r in await self.generate_batch_detailed(prompts, json_schema)]

    async def _abort(self, request_id: str) -> None:
        try:
            await self.core.abort(request_id)
        except Exception as e:
            log.warning("abort(%s) failed: %s", request_id, e)

    async def cancel(self, request_id: str) -> None:
        """Interrupt: remove the request from the batch so the GPU stops working on it."""
        if request_id in self._active:
            self._cancelled.add(request_id)
        await self._abort(request_id)
