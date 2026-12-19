# Yomna notes: High-Throughput Inference Optimization & Quantization

Plain-English notes for presenting. Numbers marked "~" are estimates from model configs: confirm them with
`python -m app.serving.quantize sizes` and the benchmark before putting them on a slide.

---------------------------------------------------------------------------------------------------

## 0. First, how an LLM produces text (everything else builds on this)

An LLM writes **one token at a time** (a token is roughly a word piece). Serving a request has two phases:

```
 prompt:  "You extract data ... NOTE: 58-year-old male ..."          answer: {"conditions": [ ...
           |------------------ PREFILL ------------------|           |---------- DECODE ----------|
           read the whole prompt in ONE parallel pass                 one token per step, each step
           (GPU is busy computing: "compute-bound")                   needs the previous token
           builds the KV cache for the prompt                         re-reads ALL model weights
                                                                      ("memory-bound")
```

* **KV cache** = the model's "notes to self" about every token seen so far (keys and values of the attention
  layers). Without it, every new token would re-read the whole text from scratch. It lives in GPU memory and
  grows with every token and every request.
* **Decode is memory-bound.** To make ONE token, the GPU must stream ALL the weights from its memory to its
  compute cores. A T4 moves ~320 GB/s. A 3B FP16 model is ~6 GB, so at best ~50 tokens/s for one user
  (320 / 6). That is a ceiling, real numbers are lower. The GPU's arithmetic units are mostly waiting for data.

That one fact explains all three techniques below:

| Problem | Technique | Idea in one line |
|---|---|---|
| Weights are big, so reading them is slow and they may not fit | **Quantization** | store weights in 4 bits instead of 16 |
| The GPU is idle while waiting for memory, one user does not use it | **Continuous batching** | serve many notes in the same weight read |
| Every note repeats the same instructions | **Prefix caching** | compute the shared start of the prompt once |

---------------------------------------------------------------------------------------------------

## 1. Quantization (FP16 -> 4-bit AWQ)

**What it is.** A model is billions of numbers (weights). FP16 stores each in 16 bits. Quantization stores
each in fewer bits, here 4 bits = only 16 possible values, and converts back to approximate numbers while computing.

```
 FP16 weight:  0.0731  -0.0127   0.0419  ...        16 bits each     7.6B weights  -> ~15.2 GB
                  |
        group of 128 weights shares one scale s and one zero-point z
                  v
 4-bit code q (0..15):   9    6    8   ...          4 bits each      7.6B weights  -> ~5.5 GB (see below)
 recovered weight  ~=  s * (q - z)                    (rounding error: this is the "loss")
```

* **Why ~5.5 GB and not 3.8 GB (7.6B x 0.5 byte)?** The scale/zero per group of 128 add a little, and the
  embedding and output layers stay in FP16 for quality. So 4-bit saves about 2.5-3x, not 4x.
* **AWQ (Activation-aware Weight Quantization).** Naive rounding treats all weights alike. AWQ notices that
  ~1% of weight channels matter much more, because they multiply large activations. It looks at a small
  calibration text sample, finds those channels and scales them up before rounding, so they lose less
  precision. It needs no retraining. Plain-English pitch: "AWQ protects the important weights."
* **W4A16.** Only the weights are 4-bit. The activations and the KV cache stay 16-bit. The GPU kernel
  unpacks the 4-bit weights on the fly while computing.

**Why it matters for us (three effects):**
1. **It fits.** A 7B model in FP16 is ~15 GB. A T4 has 16 GB (about 15 GB usable), and the KV cache also needs space,
   so it does not fit. In 4-bit (~5.5 GB) it fits with ~8 GB left over for the KV cache.
2. **More room for the KV cache = more notes at once.** Our model's KV cache costs roughly 56 KB per token
   (7B Qwen2.5, ~). A note plus its answer is ~1000 tokens, about 56 MB, so 8 GB is room for a hundred-plus notes in flight.
3. **Faster decode, in theory.** Fewer bytes to read per token. See "what is lost" for why it is not guaranteed.

**Our model plan (one recommendation).** Qwen2.5-Instruct family, because it comes as official FP16 and official
AWQ checkpoints (same family = fair comparison), and it has no "thinking mode" that would add stray tokens.
* *Headline model:* `Qwen/Qwen2.5-7B-Instruct-AWQ` (4-bit). This is what ClinNote-FHIR would run in the hospital.
* *Benchmark pair on a T4:* `Qwen2.5-3B-Instruct` FP16 vs `Qwen2.5-3B-Instruct-AWQ`, because the 7B FP16 baseline
  cannot be loaded on a T4. We say this openly on the slide: "7B FP16 does not fit, 7B 4-bit does" is itself a result.

---------------------------------------------------------------------------------------------------

## 2. Continuous batching

**The problem.** One request uses the GPU badly (it waits on memory). Serving many requests at once is
much more efficient, because ONE read of the weights can produce a token for EVERY request in the batch.
But requests finish at different times, because notes differ and so do answer lengths.

```
 STATIC batching (old way): the batch waits for the slowest request
 GPU slot 1:  [note A ======]..........idle..........
 GPU slot 2:  [note B ==============================]      <- everyone waits for B
 GPU slot 3:  [note C ==========]......idle...........
 next batch can only start here ------------------------^

 CONTINUOUS batching (vLLM): a finished request is replaced immediately, at every decode step
 GPU slot 1:  [note A ======][note D =========][note G ====]
 GPU slot 2:  [note B ==============================][note H ===]
 GPU slot 3:  [note C ==========][note E =======][note F ======]
              no idle gaps -> higher notes per minute, lower waiting time for new requests
```

* The scheduler decides **at every single token step** which requests are in the batch.
* `MAX_BATCH` in `.env` is vLLM's `max_num_seqs` (how many notes may be inside the batch at once). More is not
  always better: it raises throughput but also each user's waiting time, and it needs KV memory.
* **PagedAttention** (vLLM's memory trick): the KV cache is cut into small fixed pages, like virtual memory in an OS,
  so requests of different lengths do not waste memory on gaps. This is what makes big batches fit.
* In our code: `generate_batch` submits **all** prompts at once and `asyncio.gather` collects them in
  input order. vLLM does the batching, we do not. (Test: `test_vllm_batch_submits_everything_at_once`.)

---------------------------------------------------------------------------------------------------

## 3. Prefix caching

Every note starts with the same instructions ("You extract structured data from clinical notes...").
Computing the KV cache for those tokens is identical every time, so compute it once and reuse it.

```
 request 1:  [ chat template + SYSTEM instructions ][ NOTE 1 ... ]
                  \____ computed, stored in cache ____/
 request 2:  [ chat template + SYSTEM instructions ][ NOTE 2 ... ]
                  \____ cache HIT: skip prefill ____/   \_ only this part is computed _/
```

Rules that matter:
* The match is on the **exact start of the token sequence**. One different token early on breaks the match for
  everything after it. That is why the fixed instructions come **first** and the note comes **last**.
* Caching works in blocks (16 tokens), so only whole blocks are reused.
* It saves **prefill** work, so it lowers time-to-first-token and frees GPU for other requests. It does not speed up decoding.
* **Honest limit:** our current prompt (Sohaila's `prompts.py`) is only ~3 short sentences, so there is little to cache.
  The benefit becomes large if the shared prefix is long (for example 1-2 few-shot examples, or a description of the fields).
  The benchmark has an ablation (`--no-prefix-cache`) so we can show the real effect instead of claiming one.

---------------------------------------------------------------------------------------------------

## 4. What is lost going from 16-bit to 4-bit?

Plain answer: **precision**. Each weight is rounded to one of 16 levels, so the model is a slightly different,
slightly noisier model. Concretely:

1. **A small accuracy drop, usually not zero.** On general benchmarks AWQ models typically stay close to FP16, but
   "close" depends on the task and the model. We do not assume it: Sohaila's field-level accuracy vs `data/gold/`
   measured for FP16 and 4-bit gives OUR number.
2. **Risk concentrated on exact strings.** Doses, units and code digits (RxNorm, SNOMED) are exact tokens where a
   small error is a wrong answer, not a slightly worse sentence. Our safety net is layered, and quantization
   makes it more important: constrained decoding (valid shape), code validation (code exists), `source_span`
   check (text really in the note), and clinician approval on doses and allergies.
3. **Calibration mismatch.** AWQ was calibrated on general text, not clinical notes. Medical vocabulary may be
   slightly more affected than average. (This is a hypothesis to check, not a finding.)
4. **Speed is not guaranteed.** 4-bit saves memory traffic but adds the work of unpacking the weights. At small batch
   (memory-bound) it usually helps. At large batch (compute-bound) the benefit shrinks. I believe the fastest AWQ
   kernels (Marlin) need newer GPUs than the T4, so on a T4 the speed-up may be modest or even negative at batch 32.
   We report what we measure.
5. **What is NOT lost:** the KV cache and activations stay 16-bit, so long-context behaviour is not additionally
   quantized. Only the weights are.
6. **No easy retraining.** You can still fine-tune with adapters (QLoRA), but you cannot continue normal training
   of a 4-bit model. Not needed here.

---------------------------------------------------------------------------------------------------

## 5. Two things that connect serving to the other topics

**Guided decoding (Sohaila's schema, enforced inside my engine).** At each decode step vLLM builds a mask of
the tokens that keep the output valid for the JSON schema and forbids all others. So the model cannot write
malformed JSON. It is not free: building the mask costs time, and big nested schemas cost more. Also the mask only
fixes the *shape*: the model still has to know what to write, so the prompt must describe the fields (or show an
example). Safety valve: `max_tokens` stops a model that keeps emitting legal whitespace forever.

**Pause vs cancel (Alyaa's HITL).**
```
 clinician reviewing a dose
 pipeline stops READING chunks  ------>  vLLM keeps GENERATING into a buffer   (pause = stop reading)
 clinician closes the tab / Cancel ---->  pipeline calls engine.cancel(session_id)
                                          -> vLLM aborts the request, removes it from the batch, frees its KV cache
```
"Pause" does not stop the GPU, only the reader. Notes are short (a few seconds of generation), so the buffer fills
quickly and that is fine. `cancel()` is what really frees the GPU. In `vllm_engine.py` that is `core.abort(request_id)`,
and a stream that is closed early also triggers the abort.

---------------------------------------------------------------------------------------------------

## 6. The serving architecture (diagram to explain)

```
 clinician UI -- note --> FastAPI --> pipeline.py --> get_engine()  (ONE shared engine per process)
                                                          |
                         VLLMEngine  (app/serving/vllm_engine.py)
                           |  _format(): chat template   fixed prefix first, note last
                           |  SamplingParams: temperature 0, max_tokens, JSON schema as structured output
                           v
          vLLM AsyncLLMEngine ----------------------------------------------------------
           scheduler (continuous batching) -> PagedAttention KV cache + prefix cache
                           |
                 AWQ 4-bit weights on ONE GPU   (patient data never leaves the hospital)
                           |
              text deltas -> generate_stream() -> parser (Alyaa)
              full texts  -> generate_batch()  -> validator (Sohaila)
```
Why one engine object: loading a model takes tens of seconds and GBs; and `cancel(session_id)` must reach the very
engine that is running the request. That is why `get_engine()` is now cached.

---------------------------------------------------------------------------------------------------

## 7. Questions you may get (and short answers)

* *Why not use the biggest model in the cloud?* Patient data must stay inside the hospital, so the model runs on one local GPU. Quantization is what makes a capable model fit.
* *Why vLLM?* It gives continuous batching, paged KV cache, prefix caching, schema-guided decoding and request abort in one engine.
* *Is 4-bit as accurate?* We measured: see the table (accuracy from Sohaila). Do not claim "same" unless the numbers say so.
* *Why is peak GPU memory almost equal for FP16 and 4-bit in your chart?* vLLM reserves ~90% of the GPU for the KV cache regardless of model size. The real memory comparison is the weights size and how many tokens of KV cache fit (4-bit leaves more room).
* *What if there is no GPU?* llama.cpp with a GGUF Q4_K_M model and a grammar built from the schema works on CPU, but one request at a time: no continuous batching, so lower throughput.
* *What is not tested?* See "Status" below.

## Status (be honest in the presentation)

| Item | Status |
|---|---|
| Engine contract, ordering, delta streaming, abort logic | Unit-tested against fake vLLM / fake llama.cpp backends |
| Real vLLM on a GPU (load, AWQ, guided decoding, prefix caching, abort) | **Not run yet**: needs a GPU run (docs/RUNBOOK_YOMNA.md) |
| llama.cpp with a real GGUF | **Not run yet** |
| Benchmark numbers | **None yet**, only the tooling, tested with fake data |
| Self-quantizing a model (`quantize-awq`) | **Untested**, optional |
