"""FastAPI entry point. Wires the three modules together. (Shared: all members)"""
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse
from pydantic import BaseModel

from app import config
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


UI_FILE = Path(__file__).resolve().parent.parent / "ui" / "index.html"


@app.get("/")
def home():
    return FileResponse(UI_FILE)


@app.get("/info")
def info():
    return {
        "engine": config.ENGINE,
        "model": config.MODEL_NAME or "mock",
        "quantization": config.QUANTIZATION,
        "max_batch": config.MAX_BATCH,
        "confidence_threshold": config.CONFIDENCE_THRESHOLD,
    }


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
    accepted = await submit_review(session_id, decision.model_dump())

    if not accepted:
        raise HTTPException(
            status_code=404,
            detail="Review session not found or expired"
        )

    return {"ok": True}


@app.post("/extract/batch")
async def batch(req: BatchRequest):
    return await extract_batch(req.notes)
