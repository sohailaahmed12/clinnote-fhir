# ClinNote-FHIR

Turn free-text clinical notes into validated FHIR records, fast, live, and with a clinician checking only the risky fields.

One codebase, three topics:

| Module | Topic | Owner |
|---|---|---|
| `app/schema/` | Structured Output Generation & Schema Enforcement | Sohaila |
| `app/serving/` + `benchmarks/` | High-Throughput Inference Optimization & Quantization | Yomna |
| `app/stream_hitl/` + `ui/` | Streaming Responses & Human-in-the-Loop Interruption | Alyaa |

## Why not just have a human do it?
Clinicians and coders spend hours retyping notes into structured forms: slow and error-prone.
Full automation is unsafe (a wrong dose or missed allergy can hurt a patient).
So the model does the bulk work and a human reviews only the high-risk fields.

## Flow
note -> serving (quantized model) -> schema (constrained JSON) -> stream_hitl (live fields, pause on risky ones) -> clinician approves -> final FHIR bundle

## Quick start (works today with the mock engine)
```
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000 in a browser (the server serves the UI).

## Working in parallel
Each member codes against the contracts in `docs/CONTRACTS.md`.
`app/pipeline.py` already connects the three modules; `pytest tests/test_integration.py` goes green when each part is in.
`ENGINE=mock` lets Sohaila and Alyaa work before Yomna's real engine is ready.
Find your tasks: `bash scripts/list_todos.sh Sohaila` (or Yomna / Alyaa / ALL).
Full task list: `docs/TASKS.md`.

## Deadlines
22 Dec: submit application design and code. 24 Dec: present.
