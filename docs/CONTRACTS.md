# Contracts between modules

Agree on these first. Change them only after telling the others.

## 1. Engine (Yomna -> everyone)
```
generate_stream(prompt: str, json_schema: dict, request_id: str | None = None) -> AsyncIterator[str]   # text chunks of ONE JSON doc
generate_batch(prompts: list[str], json_schema: dict) -> list[str]      # same order as input
cancel(request_id: str) -> None   # request_id = the session id the pipeline passed to generate_stream
```

## 2. Schema (Sohaila -> everyone)
```
extraction_json_schema() -> dict
ExtractionResult  # Pydantic: conditions[], medications[], allergies[]
validate_result(raw_json: str, note: str) -> ExtractionResult   # raises ValueError on failure
to_fhir_bundle(result: ExtractionResult) -> dict
build_prompt(note: str) -> str
```
Each item has: code{system,code,display}, source_span, confidence (0-1).

## 3. Streaming and review (Alyaa -> pipeline)
```
IncrementalFieldParser().feed(chunk: str) -> list[{"kind": "conditions|medications|allergies", "item": dict}]
review_reason(kind: str, item: dict) -> str | None
create_session() -> ReviewSession          # has .id
wait_for_decision(session) -> dict         # must CLEAR itself: called once per risky item
set_decision(session_id, decision) -> None
close_session(session) -> None
```

## 4. Events (pipeline -> UI)
```
{"type": "started", "session_id": "..."}
{"type": "item_rejected", "kind": "medications"}
{"type": "field", "kind": "medications", "item": {...}, "reviewed": false}
{"type": "review_required", "session_id": "...", "kind": "medications", "item": {...}, "reason": "..."}
{"type": "done", "bundle": {...}, "stats": {"total_s", "time_to_first_field_s", "reviews", "review_wait_s"}}
{"type": "error", "message": "..."}
```
Clinician answer: POST /review/{session_id}  {"action": "approve|edit|reject", "edited_value": {...}}

## 5. Endpoints
```
POST /extract/stream   {note}            -> SSE events above
POST /review/{session_id} {action, edited_value}
POST /extract/batch    {notes: [...]}    -> {results: [...], stats: {notes, valid, seconds, notes_per_min}}
```
