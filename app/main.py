"""FastAPI entry point. Wires the three modules together. (Shared: all members)"""
import json
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse
from pydantic import BaseModel

from app.pipeline import extract_stream, extract_batch, submit_review

app = FastAPI(title="ClinNote-FHIR")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class ExtractRequest(BaseModel):
    note: str


class BatchRequest(BaseModel):
    notes: list[str]


class ReviewDecision(BaseModel):
    action: str  # "approve" | "edit" | "reject"
    edited_value: dict | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract/stream")
async def extract(req: ExtractRequest):
    async def gen():
        async for event in extract_stream(req.note):
            yield {"event": event["type"], "data": json.dumps(event)}
    return EventSourceResponse(gen())


@app.post("/review/{session_id}")
async def review(session_id: str, decision: ReviewDecision):
    await submit_review(session_id, decision.model_dump())
    return {"ok": True}


@app.post("/extract/batch")
async def batch(req: BatchRequest):
    return await extract_batch(req.notes)
