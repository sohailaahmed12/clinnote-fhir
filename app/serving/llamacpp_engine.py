"""CPU / no-GPU fallback using llama.cpp (GGUF). Owner: Yomna.

Differences from vLLM, stated honestly:
  * llama.cpp (via llama-cpp-python) runs ONE generation at a time per model object. There is no
    continuous batching, so generate_batch is sequential and throughput does not grow with batch size.
  * It does support grammar-constrained output: the JSON schema is converted to a GBNF grammar and
    the sampler can only pick tokens the grammar allows (same idea as vLLM's guided decoding).

STATUS: unit-tested here only against a fake Llama object. NOT run with a real GGUF model yet.
"""
import asyncio
import json
import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter

from app import config
from app.serving.base import GenResult, InferenceEngine

log = logging.getLogger(__name__)
_DONE = object()


class LlamaCppEngine(InferenceEngine):
    def __init__(self, llm=None, grammar_factory=None):
        """llm / grammar_factory are only injected by the unit tests."""
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "1024"))
        self._grammar_factory = grammar_factory or self._grammar_from_schema
        self._grammars: dict[str, object] = {}
        self._stops: dict[str, Event] = {}
        self._pool = ThreadPoolExecutor(max_workers=1)   # one model object -> one generation at a time
        if llm is not None:
            self.llm = llm
            return
        from llama_cpp import Llama   # imported late so the other engines work without it

        model = config.MODEL_NAME
        if not model:
            raise ValueError("MODEL_NAME is empty. Use a GGUF path or a repo id, e.g. Qwen/Qwen2.5-3B-Instruct-GGUF")
        common = dict(n_ctx=int(os.getenv("MAX_MODEL_LEN", "4096")),
                      n_threads=int(os.getenv("LLAMACPP_THREADS", str(os.cpu_count() or 4))),
                      n_gpu_layers=int(os.getenv("LLAMACPP_GPU_LAYERS", "0")),   # 0 = CPU only
                      verbose=False)
        if os.path.isfile(model):
            self.llm = Llama(model_path=model, **common)
        else:   # treat it as a Hugging Face repo id and pick the Q4_K_M file
            self.llm = Llama.from_pretrained(repo_id=model, filename=os.getenv("GGUF_FILE", "*q4_k_m.gguf"), **common)

    @staticmethod
    def _grammar_from_schema(json_schema: dict):
        from llama_cpp import LlamaGrammar
        return LlamaGrammar.from_json_schema(json.dumps(json_schema))   # schema -> GBNF grammar

    def _grammar(self, json_schema: dict | None):
        if json_schema is None:                           # no schema = no grammar (the schema experiment)
            return None
        key = json.dumps(json_schema, sort_keys=True)
        if key not in self._grammars:                     # building the grammar is slow: do it once
            self._grammars[key] = self._grammar_factory(json_schema)
        return self._grammars[key]

    def _iter_chunks(self, prompt: str, json_schema: dict, stop: Event):
        """Runs in the worker thread. Yields text pieces; stops between tokens if `stop` is set."""
        stream = self.llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            grammar=self._grammar(json_schema), temperature=0.0, max_tokens=self.max_tokens, stream=True)
        try:
            for chunk in stream:
                if stop.is_set():
                    return
                piece = chunk["choices"][0].get("delta", {}).get("content")
                if piece:
                    yield piece
        finally:
            close = getattr(stream, "close", None)
            if close:
                close()

    async def generate_stream(self, prompt, json_schema, request_id=None):
        rid = request_id or f"stream-{uuid.uuid4().hex}"
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        stop = Event()
        self._stops[rid] = stop

        def work():
            try:
                for piece in self._iter_chunks(prompt, json_schema, stop):
                    loop.call_soon_threadsafe(q.put_nowait, piece)
            except Exception as e:
                loop.call_soon_threadsafe(q.put_nowait, e)
            finally:
                loop.call_soon_threadsafe(q.put_nowait, _DONE)

        self._pool.submit(work)
        try:
            while True:
                item = await q.get()
                if item is _DONE:
                    return
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop.set()                  # consumer left early (or finished): make sure the thread stops
            self._stops.pop(rid, None)

    async def generate_batch_detailed(self, prompts, json_schema):
        results = []
        for i, p in enumerate(prompts):      # sequential: llama.cpp has no continuous batching
            t0, ttft, parts = perf_counter(), None, []
            try:
                async for piece in self.generate_stream(p, json_schema, f"batch-{uuid.uuid4().hex[:8]}-{i}"):
                    if ttft is None:
                        ttft = perf_counter() - t0
                    parts.append(piece)
                results.append(GenResult(text="".join(parts), ttft_s=ttft, total_s=perf_counter() - t0))
            except Exception as e:
                log.error("batch item %d failed: %s: %s", i, type(e).__name__, e)
                results.append(GenResult(text=""))
        return results

    async def generate_batch(self, prompts, json_schema):
        return [r.text for r in await self.generate_batch_detailed(prompts, json_schema)]

    async def cancel(self, request_id: str) -> None:
        stop = self._stops.get(request_id)
        if stop is not None:
            stop.set()      # the worker thread notices before the next token and stops
