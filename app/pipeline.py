"""Glue between serving, schema and stream_hitl. Contracts: docs/CONTRACTS.md

This file only CONNECTS the three modules. It contains no model code, schema rules,
parsing logic or UI logic: those live in each member's own module.

Streaming path (one note, live):
    engine.generate_stream -> parser.feed -> review_reason -> (pause for clinician) -> events
Batch path (many notes, throughput):
    engine.generate_batch -> validate_result -> flag items that would need review
"""
import json
import time
from typing import AsyncIterator

from app.serving import get_engine
from app.schema.prompts import build_prompt
from app.schema.fhir_models import extraction_json_schema, to_fhir_bundle
from app.schema.validator import validate_result
from app.stream_hitl.incremental import IncrementalFieldParser
from app.stream_hitl.risk_rules import review_reason
from app.stream_hitl.hitl import create_session, wait_for_decision, set_decision, close_session

KINDS = ("conditions", "medications", "allergies")


def _apply_decision(item: dict, decision: dict) -> dict | None:
    """Turn the clinician's answer into the item to keep, or None to drop it."""
    action = decision.get("action")
    if action == "approve":
        return item
    if action == "edit" and decision.get("edited_value"):
        return {**item, **decision["edited_value"]}  # patch the item, then keep streaming
    return None  # reject, timeout, or anything unknown -> drop (the safe default)


async def extract_stream(note: str) -> AsyncIterator[dict]:
    """Yield events: started | field | review_required | item_rejected | done | error."""
    engine = get_engine()
    schema = extraction_json_schema()
    prompt = build_prompt(note)
    parser = IncrementalFieldParser()
    session = create_session()

    accepted: dict[str, list] = {k: [] for k in KINDS}
    t0 = time.perf_counter()
    first_field_s = None
    review_wait_s = 0.0
    reviews = 0
    finished = False

    yield {"type": "started", "session_id": session.id}
    try:
        # While we wait for the clinician below we stop reading from this stream,
        # so nothing new reaches the UI until they answer.
        async for chunk in engine.generate_stream(prompt, schema, request_id=session.id):
            for found in parser.feed(chunk):
                kind, item = found["kind"], found["item"]
                if kind not in KINDS:
                    continue

                reason = review_reason(kind, item)
                reviewed = False
                if reason is not None:
                    reviews += 1
                    yield {"type": "review_required", "session_id": session.id,
                           "kind": kind, "item": item, "reason": reason}
                    t_wait = time.perf_counter()
                    decision = await wait_for_decision(session)
                    review_wait_s += time.perf_counter() - t_wait
                    item = _apply_decision(item, decision)
                    reviewed = True
                    if item is None:
                        yield {"type": "item_rejected", "kind": kind}
                        continue

                accepted[kind].append(item)
                if first_field_s is None:
                    first_field_s = time.perf_counter() - t0 - review_wait_s
                yield {"type": "field", "kind": kind, "item": item, "reviewed": reviewed}

        # The stream is over: check the whole result once, then build the final bundle.
        result = validate_result(json.dumps(accepted), note)
        finished = True
        yield {
            "type": "done",
            "bundle": to_fhir_bundle(result),
            "stats": {
                "total_s": round(time.perf_counter() - t0, 3),
                "time_to_first_field_s": None if first_field_s is None else round(first_field_s, 3),
                "reviews": reviews,
                "review_wait_s": round(review_wait_s, 3),
            },
        }
    except Exception as e:  # validation failure, engine failure, ...
        finished = True
        yield {"type": "error", "message": f"{type(e).__name__}: {e}"}
    finally:
        # Client closed the page or pressed Cancel: stop the model so GPU time is freed.
        if not finished:
            await engine.cancel(session.id)
        close_session(session)


async def submit_review(session_id: str, decision: dict) -> bool:
    """Submit a clinician decision to an active review session."""
    return set_decision(session_id, decision)


async def extract_batch(notes: list[str]) -> dict:
    """Throughput path: many notes at once, no live pausing.

    Items that would need a clinician are listed per note (`needs_review`) for later review.
    """
    engine = get_engine()
    schema = extraction_json_schema()
    prompts = [build_prompt(n) for n in notes]

    t0 = time.perf_counter()
    raws = await engine.generate_batch(prompts, schema)
    seconds = time.perf_counter() - t0

    results = []
    for note, raw in zip(notes, raws):
        try:
            result = validate_result(raw, note)
            needs_review = []
            data = result.model_dump()
            for kind in KINDS:
                for item in data[kind]:
                    reason = review_reason(kind, item)
                    if reason is not None:
                        needs_review.append({"kind": kind, "item": item, "reason": reason})
            results.append({"ok": True, "bundle": to_fhir_bundle(result), "needs_review": needs_review})
        except ValueError as e:  # pydantic's ValidationError is a ValueError
            results.append({"ok": False, "error": str(e)})

    return {
        "results": results,
        "stats": {
            "notes": len(notes),
            "valid": sum(r["ok"] for r in results),
            "seconds": round(seconds, 3),
            "notes_per_min": round(len(notes) / seconds * 60, 1) if seconds > 0 else None,
        },
    }
