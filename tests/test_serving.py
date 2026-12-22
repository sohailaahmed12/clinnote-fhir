"""Serving tests. Owner: Yomna.

The same contract tests run against several engines:
  mock, fake-vllm, fake-llamacpp   always (no GPU needed). The two "fake-*" ones are the REAL
                                   VLLMEngine / LlamaCppEngine classes wired to a fake backend,
                                   so they test OUR code (ordering, deltas, abort), not the GPU.
  vllm, llamacpp                   only on request, on a machine that has the model:
                                   SERVING_TEST_ENGINES=vllm pytest tests/test_serving.py
"""
import asyncio
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.schema.fhir_models import ExtractionResult, extraction_json_schema
from app.schema.prompts import build_prompt
from app.serving.llamacpp_engine import LlamaCppEngine
from app.serving.mock_engine import MockEngine
from app.serving.vllm_engine import VLLMEngine

SCHEMA = extraction_json_schema()
NOTES = [p.read_text() for p in sorted(Path("data/sample_notes").glob("*.txt"))]


# ------------------------------------------------------------------ fake backends
def _doc(marker: str) -> str:
    """A valid ExtractionResult JSON string that carries `marker` so tests can tell outputs apart."""
    return json.dumps({
        "conditions": [{"code": {"system": "s", "code": "c", "display": marker},
                        "clinical_status": "active", "source_span": "x", "confidence": 0.5}],
        "medications": [], "allergies": []})


class FakeVLLMCore:
    """Imitates AsyncLLMEngine: generate() yields CUMULATIVE text, abort() ends a request early."""
    def __init__(self, chunk=8, delay=0.005):
        self.chunk, self.delay = chunk, delay
        self.aborted: list[str] = []
        self._abort_events: dict[str, asyncio.Event] = {}
        self.max_running = 0
        self._running = 0

    async def generate(self, prompt, params, request_id):
        ev = self._abort_events.setdefault(request_id, asyncio.Event())
        text = _doc(prompt)
        # later prompts finish FIRST, so a bug that returns results in finish order shows up
        n = int(prompt[1:]) if prompt[1:].isdigit() else 5      # long real prompts: no extra delay
        self._running += 1
        self.max_running = max(self.max_running, self._running)
        try:
            for end in range(self.chunk, len(text) + self.chunk, self.chunk):
                if ev.is_set():
                    return
                await asyncio.sleep(self.delay * (1 + max(0, 5 - n)))
                done = end >= len(text)
                yield SimpleNamespace(outputs=[SimpleNamespace(
                    text=text[:end], token_ids=list(range(min(end, len(text)))),
                    finish_reason="stop" if done else None)])
        finally:
            self._running -= 1

    async def abort(self, request_id):
        self.aborted.append(request_id)
        self._abort_events.setdefault(request_id, asyncio.Event()).set()


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return messages[0]["content"]       # no template: keeps the echo marker intact


class FakeLlama:
    """Imitates llama_cpp.Llama.create_chat_completion(stream=True)."""
    def __init__(self, delay=0.002):
        self.delay = delay

    def create_chat_completion(self, messages, grammar=None, temperature=0, max_tokens=0, stream=True):
        text = _doc(messages[0]["content"])

        def gen():
            yield {"choices": [{"delta": {"role": "assistant"}}]}
            for i in range(0, len(text), 6):
                time.sleep(self.delay)
                yield {"choices": [{"delta": {"content": text[i:i + 6]}}]}
        return gen()


def _make(name: str):
    if name == "mock":
        return MockEngine()
    if name == "fake-vllm":
        eng = VLLMEngine(core=FakeVLLMCore(), tokenizer=FakeTokenizer(),
                         params_factory=lambda schema, final_only: None)
        return eng
    if name == "fake-llamacpp":
        return LlamaCppEngine(llm=FakeLlama(), grammar_factory=lambda schema: object())
    if name in ("vllm", "llamacpp"):
        from app.serving import get_engine
        return get_engine(name)
    raise ValueError(name)


ENGINES = [n.strip() for n in os.getenv("SERVING_TEST_ENGINES", "mock,fake-vllm,fake-llamacpp").split(",") if n.strip()]
FAKES = [n for n in ENGINES if n.startswith("fake-")]


@pytest.fixture(params=ENGINES)
def engine(request):
    return _make(request.param)


async def _collect(agen) -> list[str]:
    return [c async for c in agen]


# ------------------------------------------------------------------ contract tests (all engines)
async def test_engine_contract(engine):
    """generate_batch returns the same length as the prompts, and every item is valid for the schema."""
    prompts = [build_prompt(n) for n in NOTES] + [build_prompt(NOTES[0])]
    out = await engine.generate_batch(prompts, SCHEMA)
    assert isinstance(out, list) and len(out) == len(prompts)
    for raw in out:
        ExtractionResult.model_validate_json(raw)


async def test_batch_of_one_and_empty(engine):
    assert len(await engine.generate_batch([build_prompt(NOTES[0])], SCHEMA)) == 1
    assert await engine.generate_batch([], SCHEMA) == []


async def test_stream_joins_into_valid_json(engine):
    chunks = await _collect(engine.generate_stream(build_prompt(NOTES[0]), SCHEMA, request_id="t-stream"))
    assert len(chunks) > 1, "a stream must arrive in several pieces, not one blob"
    assert all(isinstance(c, str) and c for c in chunks)
    ExtractionResult.model_validate_json("".join(chunks))


async def test_cancel_stops_generation(engine):
    rid = "t-cancel"
    got: list[str] = []

    async def consume():
        async for c in engine.generate_stream(build_prompt(NOTES[0]), SCHEMA, request_id=rid):
            got.append(c)

    task = asyncio.create_task(consume())
    for _ in range(300):                       # wait for the first chunk
        if got:
            break
        await asyncio.sleep(0.01)
    assert got, "no chunk arrived"
    n_before = len(got)
    await engine.cancel(rid)
    await asyncio.wait_for(task, timeout=2)    # the stream must END (not hang) after cancel
    full = await _collect(engine.generate_stream(build_prompt(NOTES[0]), SCHEMA, request_id="t-full"))
    assert len(got) < len(full), "cancelled stream should be shorter than a complete one"
    assert len(got) - n_before <= 3


async def test_cancel_unknown_id_is_harmless(engine):
    await engine.cancel("does-not-exist")


# ------------------------------------------------------------------ tests that need an echo backend
@pytest.fixture(params=FAKES or ["skip"])
def fake(request):
    if request.param == "skip":
        pytest.skip("no fake engines selected")
    return _make(request.param)


async def test_batch_order_is_preserved(fake):
    """Prompts finish in REVERSE order in the fake backend, but results must match input order."""
    prompts = [f"P{i}" for i in range(8)]
    out = await fake.generate_batch(prompts, SCHEMA)
    markers = [ExtractionResult.model_validate_json(r).conditions[0].code.display for r in out]
    assert markers == prompts


async def test_early_close_frees_the_request():
    """If the consumer stops reading (closed tab), vLLM is told to abort and nothing stays active."""
    core = FakeVLLMCore()
    eng = VLLMEngine(core=core, tokenizer=FakeTokenizer(), params_factory=lambda s, f: None)
    agen = eng.generate_stream("P0", SCHEMA, request_id="t-close")
    await agen.__anext__()
    assert eng.num_active == 1
    await agen.aclose()
    assert eng.num_active == 0
    assert "t-close" in core.aborted


async def test_vllm_cancel_calls_abort_and_cleans_up():
    core = FakeVLLMCore()
    eng = VLLMEngine(core=core, tokenizer=FakeTokenizer(), params_factory=lambda s, f: None)
    got = []

    async def consume():
        async for c in eng.generate_stream("P0", SCHEMA, request_id="t-abort"):
            got.append(c)

    task = asyncio.create_task(consume())
    while not got:
        await asyncio.sleep(0.005)
    await eng.cancel("t-abort")
    await asyncio.wait_for(task, 2)
    assert core.aborted.count("t-abort") >= 1
    assert eng.num_active == 0


async def test_vllm_stream_sends_deltas_not_cumulative_text():
    eng = VLLMEngine(core=FakeVLLMCore(), tokenizer=FakeTokenizer(), params_factory=lambda s, f: None)
    chunks = await _collect(eng.generate_stream("P7", SCHEMA, request_id="t-delta"))
    assert "".join(chunks) == _doc("P7")           # joined deltas == the document exactly once


async def test_vllm_batch_submits_everything_at_once():
    core = FakeVLLMCore()
    eng = VLLMEngine(core=core, tokenizer=FakeTokenizer(), params_factory=lambda s, f: None)
    await eng.generate_batch([f"P{i}" for i in range(6)], SCHEMA)
    assert core.max_running == 6       # all six were in flight together -> vLLM can batch them


async def test_vllm_batch_detailed_reports_timing_and_tokens():
    eng = VLLMEngine(core=FakeVLLMCore(), tokenizer=FakeTokenizer(), params_factory=lambda s, f: None)
    res = await eng.generate_batch_detailed(["P1", "P2"], SCHEMA)
    assert all(r.ttft_s is not None and r.total_s >= r.ttft_s and r.n_tokens for r in res)


async def test_vllm_one_failing_prompt_does_not_kill_the_batch():
    class Flaky(FakeVLLMCore):
        async def generate(self, prompt, params, request_id):
            if prompt == "P1":
                raise RuntimeError("boom")
            async for o in super().generate(prompt, params, request_id):
                yield o
    eng = VLLMEngine(core=Flaky(), tokenizer=FakeTokenizer(), params_factory=lambda s, f: None)
    out = await eng.generate_batch(["P0", "P1", "P2"], SCHEMA)
    assert out[1] == "" and out[0] and out[2]


async def test_llamacpp_builds_the_grammar_once_per_schema():
    calls = []
    eng = LlamaCppEngine(llm=FakeLlama(), grammar_factory=lambda s: calls.append(1) or object())
    await eng.generate_batch(["P0", "P1", "P2"], SCHEMA)
    assert len(calls) == 1


# ------------------------------------------------------------------ only with a real model
@pytest.mark.skipif(not {"vllm", "llamacpp"} & set(ENGINES), reason="needs SERVING_TEST_ENGINES=vllm|llamacpp")
async def test_real_engine_batch_matches_its_own_notes():
    """Different notes in -> each result's source_span must be text from ITS note (checks order for real)."""
    name = "vllm" if "vllm" in ENGINES else "llamacpp"
    eng = _make(name)
    out = await eng.generate_batch([build_prompt(n) for n in NOTES], SCHEMA)
    for note, raw in zip(NOTES, out):
        res = ExtractionResult.model_validate_json(raw)
        for item in res.conditions + res.medications + res.allergies:
            assert item.source_span.lower() in note.lower(), f"{item.source_span!r} not in its note"


# ------------------------------------------------------------------ benchmark plumbing (no GPU)
def _bench_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_benchmark", Path("benchmarks/run_benchmark.py").resolve())
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


async def test_benchmark_measures_tokens_ttft_and_validity():
    bench = _bench_module()
    eng = VLLMEngine(core=FakeVLLMCore(), tokenizer=FakeTokenizer(), params_factory=lambda s, f: None)
    row = await bench.run_once(eng, NOTES, 4, SCHEMA, build_prompt)
    assert row["notes"] == 4 and row["notes_per_min"] > 0
    assert row["tokens_per_s"] and row["ttft_mean_s"] != "" and row["valid_rate"] == 1.0


def test_benchmark_workload_prompts_are_unique_but_share_a_prefix():
    bench = _bench_module()
    prompts = [build_prompt(t) for t in bench.make_workload(NOTES, 6)]
    assert len(set(prompts)) == 6                       # no accidental whole-prompt cache hits
    common = os.path.commonprefix(prompts)
    assert len(common) >= len(build_prompt("")) - 10    # the fixed instructions are the shared prefix


def test_benchmark_report_builds_chart_and_table(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    bench = _bench_module()
    monkeypatch.setattr(bench, "RESULTS", tmp_path)
    for label, scale in (("fp16", 1.0), ("awq4", 1.4)):
        with open(tmp_path / f"bench_{label}.csv", "w", newline="") as f:
            import csv
            w = csv.DictWriter(f, fieldnames=bench.FIELDS)
            w.writeheader()
            for b in (1, 8, 32):
                w.writerow({"label": label, "engine": "vllm", "model": "m-" + label, "quantization": "x", "prefix_cache": 1,
                            "batch_size": b, "repeat": 1, "notes": b, "wall_s": 1, "notes_per_min": 10 * b * scale,
                            "out_tokens": 100, "tokens_per_s": 50 * b * scale, "ttft_mean_s": 0.1 * b,
                            "ttft_p50_s": 0.1, "valid_rate": 1.0, "peak_gpu_mb": 12000, "load_s": 30})
    bench.build_report()
    assert (tmp_path / "summary_chart.png").stat().st_size > 5000
    assert "awq4" in (tmp_path / "summary_table.md").read_text()



# ------------------------------------------------------------------ no schema (schema experiment)
def test_vllm_no_schema_means_no_constraint(monkeypatch):
    import sys
    from types import ModuleType
    vllm, sp = ModuleType("vllm"), ModuleType("vllm.sampling_params")
    vllm.SamplingParams = lambda **kw: kw
    sp.RequestOutputKind = SimpleNamespace(FINAL_ONLY=1, CUMULATIVE=2)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", sp)
    eng = VLLMEngine(core=FakeVLLMCore(), tokenizer=FakeTokenizer())
    params = eng._params_factory(None, False)
    assert "structured_outputs" not in params and "guided_decoding" not in params


async def test_llamacpp_no_schema_means_no_grammar():
    calls = []
    eng = LlamaCppEngine(llm=FakeLlama(), grammar_factory=lambda s: calls.append(s))
    out = await eng.generate_batch(["P0"], None)
    assert out[0] and calls == []
