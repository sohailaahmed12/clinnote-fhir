# Owner: Alyaa
"""Tests for the streaming parser, the review rules, the pause/resume sessions and the live SSE flow."""
import asyncio
import json
import socket
import threading
import time
from pathlib import Path

import pytest

from app import config, pipeline
from app.serving.mock_engine import MockEngine
from app.stream_hitl import hitl
from app.stream_hitl.incremental import IncrementalFieldParser
from app.stream_hitl.risk_rules import review_reason

GOLD = json.loads(Path("data/gold/gold.json").read_text(encoding="utf-8"))
KINDS = ("conditions", "medications", "allergies")
NOTE1 = Path("data/sample_notes/note_01.txt").read_text()


def expected(doc: dict) -> list[dict]:
    return [{"kind": k, "item": it} for k in KINDS for it in doc[k]]


def run_parser(text: str, size: int) -> list[dict]:
    p, out = IncrementalFieldParser(), []
    for i in range(0, len(text), size):
        out += p.feed(text[i:i + size])
    return out


# ------------------------------------------------------------------ parser
def test_incremental_parser():
    """Canned JSON in 5-char chunks: all items found, each exactly once, in order."""
    doc = GOLD["note_01.txt"]
    assert run_parser(json.dumps(doc, indent=1), 5) == expected(doc)


@pytest.mark.parametrize("note", list(GOLD))
@pytest.mark.parametrize("size", [1, 2, 3, 7, 13, 1000])
@pytest.mark.parametrize("fmt", [{}, {"indent": 1}, {"indent": 4}])
def test_parser_any_chunk_size_and_layout(note, size, fmt):
    assert run_parser(json.dumps(GOLD[note], **fmt), size) == expected(GOLD[note])


def test_items_are_emitted_as_soon_as_they_close():
    p = IncrementalFieldParser()
    text = json.dumps(GOLD["note_03.txt"])
    seen_at = []
    for i, ch in enumerate(text):
        for f in p.feed(ch):
            seen_at.append((f["kind"], i))
    # the first medication is delivered at the character that closes it, long before the document ends
    assert [k for k, _ in seen_at][:3] == ["conditions", "conditions", "medications"]
    assert seen_at[2][1] < len(text) - 1


def test_braces_quotes_and_escapes_inside_strings_are_ignored():
    doc = {"conditions": [], "allergies": [], "medications": [
        {"source_span": 'dose "5 mg" } ] { [ \\ end', "note": "a\\\\", "confidence": 1.0}]}
    for size in (1, 2, 3, 5):
        assert run_parser(json.dumps(doc), size) == expected(doc)


def test_unicode_and_newline_escapes():
    doc = {"conditions": [{"source_span": "سكري النوع الثاني\nline2 \u2019", "confidence": 1}], "medications": [], "allergies": []}
    assert run_parser(json.dumps(doc), 3) == expected(doc)           # ensure_ascii=True: \uXXXX escapes
    assert run_parser(json.dumps(doc, ensure_ascii=False), 1) == expected(doc)


def test_text_around_the_json_is_ignored():
    doc = GOLD["note_01.txt"]
    text = 'Here you go:\n```json\n' + json.dumps(doc) + '\n```\nDone "ok".'
    assert run_parser(text, 4) == expected(doc)


def test_nothing_emitted_until_an_item_is_complete():
    p = IncrementalFieldParser()
    assert p.feed('{"conditions": [{"code": {"system": "s", "co') == []
    assert p.feed('de": "1"}, "confidence": 1') == []


def test_broken_item_fails_loudly_not_silently():
    p = IncrementalFieldParser()
    with pytest.raises(ValueError):
        p.feed('{"allergies": [{"code": nope}]}')


def test_empty_arrays_and_empty_document():
    assert run_parser('{"conditions": [], "medications": [], "allergies": []}', 3) == []
    assert run_parser("", 1) == []


# ------------------------------------------------------------------ risk rules
def item(conf=1.0, **kw):
    return {"code": {"system": "s", "code": "c", "display": "d"}, "source_span": "x", "confidence": conf, **kw}


def test_low_confidence_condition_needs_review():
    assert "confidence" in review_reason("conditions", item(0.5)).lower()


def test_confident_condition_is_auto_accepted():
    assert review_reason("conditions", item(0.99)) is None


def test_every_medication_is_reviewed_even_when_confident():
    assert "dose" in review_reason("medications", item(1.0, dose="5 mg", frequency="daily")).lower()


def test_every_allergy_is_reviewed_even_when_confident():
    assert "allerg" in review_reason("allergies", item(1.0)).lower()


def test_low_confidence_medication_reports_both_reasons():
    r = review_reason("medications", item(0.62))
    assert "dose" in r.lower() and "confidence" in r.lower()


def test_threshold_comes_from_config(monkeypatch):
    monkeypatch.setattr(config, "CONFIDENCE_THRESHOLD", 0.5)
    assert review_reason("conditions", item(0.6)) is None
    monkeypatch.setattr(config, "CONFIDENCE_THRESHOLD", 0.9)
    assert review_reason("conditions", item(0.6)) is not None


@pytest.mark.parametrize("bad", [None, "high", {}])
def test_missing_or_unreadable_confidence_is_reviewed(bad):
    it = item()
    it["confidence"] = bad
    if bad == {}:
        del it["confidence"]
    assert review_reason("conditions", it) is not None


# ------------------------------------------------------------------ hitl sessions
async def test_decision_before_wait_is_not_lost():
    s = hitl.create_session()
    assert hitl.set_decision(s.id, {"action": "approve"})
    assert await hitl.wait_for_decision(s, timeout=1) == {"action": "approve"}


async def test_wait_wakes_up_when_decision_arrives():
    s = hitl.create_session()
    task = asyncio.create_task(hitl.wait_for_decision(s, timeout=2))
    await asyncio.sleep(0.05)
    assert not task.done()                         # paused
    hitl.set_decision(s.id, {"action": "edit", "edited_value": {"dose": "10 mg"}})
    assert (await task)["edited_value"] == {"dose": "10 mg"}


async def test_timeout_rejects():
    s = hitl.create_session()
    assert (await hitl.wait_for_decision(s, timeout=0.05))["action"] == "reject"


async def test_one_session_many_reviews_decisions_do_not_leak():
    s = hitl.create_session()
    hitl.set_decision(s.id, {"action": "approve"})
    assert (await hitl.wait_for_decision(s, timeout=1))["action"] == "approve"
    # the old approval must NOT answer the second question
    assert (await hitl.wait_for_decision(s, timeout=0.05))["action"] == "reject"
    hitl.set_decision(s.id, {"action": "reject"})
    assert (await hitl.wait_for_decision(s, timeout=1))["action"] == "reject"


async def test_garbage_decision_becomes_reject():
    s = hitl.create_session()
    hitl.set_decision(s.id, {"action": "delete-everything"})
    assert (await hitl.wait_for_decision(s, timeout=1))["action"] == "reject"
    hitl.set_decision(s.id, None)
    assert (await hitl.wait_for_decision(s, timeout=1))["action"] == "reject"


def test_close_session_and_unknown_session():
    s = hitl.create_session()
    assert s.id in hitl._SESSIONS
    hitl.close_session(s)
    hitl.close_session(s)                          # twice is fine
    assert s.id not in hitl._SESSIONS
    assert hitl.set_decision(s.id, {"action": "approve"}) is False
    assert hitl.set_decision("nope", {"action": "approve"}) is False


async def test_close_wakes_a_waiting_task():
    s = hitl.create_session()
    task = asyncio.create_task(hitl.wait_for_decision(s, timeout=5))
    await asyncio.sleep(0.02)
    hitl.close_session(s)
    assert (await asyncio.wait_for(task, 1))["action"] == "reject"


# ------------------------------------------------------------------ pipeline behaviour (mock engine)
async def drive(decide, note=NOTE1):
    """Run the pipeline; `decide(event)` returns the clinician's answer for each review_required."""
    events = []
    async for ev in pipeline.extract_stream(note):
        events.append(ev)
        if ev["type"] == "review_required":
            await pipeline.submit_review(ev["session_id"], decide(ev))
    return events


async def test_medication_and_allergy_pause_but_condition_does_not():
    events = await drive(lambda e: {"action": "approve"})
    reviewed = [e["kind"] for e in events if e["type"] == "review_required"]
    assert reviewed == ["medications", "allergies"]
    first_field = next(e for e in events if e["type"] == "field")
    assert first_field["kind"] == "conditions" and first_field["reviewed"] is False
    assert events[-1]["type"] == "done"


async def test_nothing_after_a_review_is_shown_before_the_clinician_answers():
    seen = []
    gen = pipeline.extract_stream(NOTE1)
    async for ev in gen:
        seen.append(ev["type"])
        if ev["type"] == "review_required":
            break                                    # the clinician has not answered yet
    assert seen[-1] == "review_required"
    assert "done" not in seen
    await gen.aclose()


async def test_approve_reject_edit_in_the_final_bundle():
    ev = await drive(lambda e: {"action": "approve"})
    kinds = [r["resource"]["resourceType"] for r in ev[-1]["bundle"]["entry"]]
    assert sorted(kinds) == ["AllergyIntolerance", "Condition", "MedicationStatement"]

    ev = await drive(lambda e: {"action": "reject"})
    kinds = [r["resource"]["resourceType"] for r in ev[-1]["bundle"]["entry"]]
    assert kinds == ["Condition"]                    # rejected medication and allergy are gone

    def fix_dose(e):
        return {"action": "edit", "edited_value": {"dose": "1000 mg"}} if e["kind"] == "medications" else {"action": "approve"}
    ev = await drive(fix_dose)
    med = next(r["resource"] for r in ev[-1]["bundle"]["entry"] if r["resource"]["resourceType"] == "MedicationStatement")
    assert "1000 mg" in med["dosage"][0]["text"]


async def test_timeout_drops_the_unchecked_item(monkeypatch):
    async def quick(session, timeout=300):
        return await hitl.wait_for_decision(session, timeout=0.05)
    monkeypatch.setattr(pipeline, "wait_for_decision", quick)
    events = []
    async for ev in pipeline.extract_stream(NOTE1):
        events.append(ev)
    assert [e["type"] for e in events].count("item_rejected") == 2
    assert events[-1]["type"] == "done"


async def test_closing_the_stream_cancels_the_engine_and_closes_the_session(monkeypatch):
    class Spy(MockEngine):
        cancelled = []

        async def cancel(self, request_id):
            Spy.cancelled.append(request_id)
            await super().cancel(request_id)
    monkeypatch.setattr(pipeline, "get_engine", lambda: Spy())
    gen = pipeline.extract_stream(NOTE1)
    sid = None
    async for ev in gen:
        if ev["type"] == "started":
            sid = ev["session_id"]
        if ev["type"] == "review_required":
            break                                    # clinician closes the tab while the dose card is open
    await gen.aclose()
    assert Spy.cancelled == [sid]
    assert sid not in hitl._SESSIONS


async def test_stats_report_first_field_and_review_wait():
    events = await drive(lambda e: {"action": "approve"})
    stats = events[-1]["stats"]
    assert stats["reviews"] == 2 and stats["time_to_first_field_s"] is not None
    assert stats["review_wait_s"] >= 0


async def test_submit_review_returns_false_for_unknown_session():
    result = await pipeline.submit_review(
        "unknown-session",
        {"action": "approve"}
    )

    assert result is False    


# ------------------------------------------------------------------ real SSE over HTTP
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def live_server():
    uvicorn = pytest.importorskip("uvicorn")
    from app.main import app
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    t.join(timeout=5)


def test_sse_end_to_end_like_the_browser(live_server):
    """POST /extract/stream, read the SSE stream, answer the review over POST /review/{id}."""
    httpx = pytest.importorskip("httpx")
    events = []
    with httpx.Client(timeout=20) as client:
        with client.stream("POST", f"{live_server}/extract/stream", json={"note": NOTE1}) as r:
            assert r.status_code == 200
            buf = ""
            for text in r.iter_text():
                buf = (buf + text).replace("\r\n", "\n")
                while "\n\n" in buf:
                    block, buf = buf.split("\n\n", 1)
                    data = "\n".join(l[5:].lstrip() for l in block.split("\n") if l.startswith("data:"))
                    if not data:
                        continue
                    ev = json.loads(data)
                    events.append(ev)
                    if ev["type"] == "review_required":
                        resp = client.post(f"{live_server}/review/{ev['session_id']}", json={"action": "approve"})
                        assert resp.status_code == 200
    types = [e["type"] for e in events]
    assert types[0] == "started" and types[-1] == "done"
    assert types.count("review_required") == 2 and types.count("field") == 3
