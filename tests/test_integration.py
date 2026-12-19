"""End-to-end tests through app/pipeline.py using ENGINE=mock. (Shared: all members)

They go green once each member's part works:
  Sohaila: validate_result, to_fhir_bundle     Yomna: engine contract (mock is enough here)
  Alyaa: IncrementalFieldParser, review_reason, hitl.py
"""
from pathlib import Path

from app.pipeline import extract_stream, extract_batch, submit_review

NOTE = Path("data/sample_notes/note_01.txt").read_text()


async def _run(decision: dict):
    events = []
    async for ev in extract_stream(NOTE):
        events.append(ev)
        if ev["type"] == "review_required":
            await submit_review(ev["session_id"], decision)
    return events


async def test_stream_with_approval():
    events = await _run({"action": "approve"})
    types = [e["type"] for e in events]
    assert types[0] == "started" and types[-1] == "done"
    assert "review_required" in types          # the medication must be paused on
    assert types.count("field") == 3           # condition, medication, allergy


async def test_rejected_item_is_dropped():
    events = await _run({"action": "reject"})
    types = [e["type"] for e in events]
    assert "item_rejected" in types
    assert types[-1] == "done"


async def test_edit_changes_the_item():
    events = await _run({"action": "edit", "edited_value": {"dose": "1000 mg"}})
    edited = [e for e in events if e["type"] == "field" and e.get("reviewed")]
    assert any(e["item"].get("dose") == "1000 mg" for e in edited)


async def test_early_stop_does_not_crash():
    gen = extract_stream(NOTE)
    await gen.__anext__()      # "started"
    await gen.aclose()         # simulates Cancel / closed browser tab


async def test_batch():
    out = await extract_batch([NOTE, NOTE, NOTE])
    assert out["stats"]["notes"] == 3 and out["stats"]["valid"] == 3
    assert out["stats"]["notes_per_min"] is not None
