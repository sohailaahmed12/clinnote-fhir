# Task split

Each file also has `TODO[Name]` comments at the exact spot to code. Run `bash scripts/list_todos.sh Name`.

## Sohaila - Structured Output & Schema Enforcement
Files: `app/schema/*`, `data/gold/`, `tests/test_schema.py`
1. [ ] Finalize the FHIR subset in `fhir_models.py` (keep it small and flat)
2. [ ] Write `build_prompt` (fixed instructions first, note last)
3. [ ] Constrained decoding: confirm the schema works with Yomna's engine (vLLM guided decoding)
4. [ ] `validator.py`: 3 layers (shape, codes exist, source_span in note)
5. [ ] `terminology.py`: small local SNOMED/RxNorm table
6. [ ] `to_fhir_bundle()` -> real FHIR resources
7. [ ] Gold labels for the sample notes + accuracy metrics in the benchmark
8. [ ] Experiment for the report: with vs without schema enforcement -> % valid outputs

## Yomna - Inference Optimization & Quantization
Files: `app/serving/*`, `benchmarks/*`, `tests/test_serving.py`
1. [ ] Load an FP16 model, get one note through it
2. [ ] Quantize / load 4-bit AWQ, compare size and memory
3. [ ] vLLM engine: streaming, batching, prefix caching, guided decoding with the JSON schema
4. [ ] `cancel()` so an interrupt frees the GPU
5. [ ] GGUF / llama.cpp fallback if there is no GPU
6. [ ] Benchmark: batch sizes 1/8/32, FP16 vs 4-bit -> notes/min, tokens/s, TTFT, GPU memory
7. [ ] One chart + one table for the slides

## Alyaa - Streaming & Human-in-the-Loop
Files: `app/stream_hitl/*`, `ui/index.html` (polish only), `tests/test_stream_hitl.py`
1. [ ] `incremental.py`: emit each item as soon as its JSON closes
2. [ ] `risk_rules.py`: which fields need review and why
3. [ ] `hitl.py`: pause, resume, timeout, cancel
4. [ ] SSE endpoint events as in `CONTRACTS.md`
5. [x] UI: DONE as the integrated page `ui/index.html` (live cards, review cards, Approve / Edit / Reject, Cancel, stats, batch test). Alyaa: polish and test it once your parser and review code work
6. [ ] Decide how an edit is applied (patch vs regenerate) and explain why
7. [ ] Measure: time to first field shown, and review time per note

## Shared (glue is DONE, see below)
Already written: `app/pipeline.py` (stream + batch), `/extract/batch`, `/review/{id}`, `tests/test_integration.py`.
1. [ ] When your part lands, run `pytest tests/test_integration.py`: all 5 tests should pass with `ENGINE=mock`
2. [ ] Switch to `ENGINE=vllm` and re-run the same tests with the real model (Yomna drives this)
3. [ ] Call `/extract/batch` for the throughput demo and `/extract/stream` for the live demo
4. [ ] Architecture diagram + report sections (each writes their own part)
5. [ ] Demo script for 24 Dec: live note -> pause on a dose -> clinician fixes -> bundle; then the benchmark table

## How the glue works (read this once)
- Stream path: engine chunks -> `parser.feed` -> `review_reason` -> pause until the clinician answers -> event to the UI.
- While paused the pipeline stops reading the stream, so nothing new reaches the UI until the clinician answers.
- Approve keeps the item, Edit patches it, Reject (or timeout) drops it.
- Stop early (Cancel or closed tab) -> `engine.cancel(session_id)` frees the GPU.
- At the end the full result is validated once and `to_fhir_bundle` builds the final output.
- Batch path: `generate_batch` -> validate each note -> list the items that would need review.
