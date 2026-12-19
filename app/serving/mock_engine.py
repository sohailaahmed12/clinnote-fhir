"""Fake engine so Sohaila and Alyaa can work before the real model is ready.

It answers with the gold labels of whichever sample note appears in the prompt, so every sample
note validates against the real validator. Medications get confidence 0.7 (others 0.95) so the
review path is triggered in demos. Unknown notes fall back to sample note 1.
"""
import asyncio
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _answer(prompt: str) -> str:
    gold = json.loads((ROOT / "data" / "gold" / "gold.json").read_text(encoding="utf-8"))
    names = list(gold)
    notes = {n: (ROOT / "data" / "sample_notes" / n).read_text(encoding="utf-8").strip() for n in names}
    name = next((n for n in names if notes[n] in prompt), names[0])
    data = gold[name]
    for kind, items in data.items():
        for item in items:
            item["confidence"] = 0.7 if kind == "medications" else 0.95
    return json.dumps(data, indent=1)


class MockEngine:
    async def generate_stream(self, prompt: str, json_schema: dict | None, request_id: str | None = None):
        text = _answer(prompt)
        for i in range(0, len(text), 12):
            await asyncio.sleep(0.03)
            yield text[i:i + 12]

    async def generate_batch(self, prompts, json_schema):
        return [_answer(p) for p in prompts]

    async def cancel(self, request_id: str) -> None:
        return None