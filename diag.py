import asyncio, pathlib
from app import pipeline, config

note = pathlib.Path("data/sample_notes/note_01.txt").read_text(encoding="utf-8").strip()
print("ENGINE =", config.ENGINE)

async def main():
    async for ev in pipeline.extract_stream(note):
        if ev["type"] == "review_required":
            await pipeline.submit_review(ev["session_id"], {"action": "approve"})
        if ev["type"] in ("done", "error"):
            print(ev["type"].upper(), ev.get("message", ""))

asyncio.run(main())