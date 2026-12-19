"""Fake engine so Sohaila and Alyaa can work before the real model is ready."""
import asyncio
import json

CANNED = {
    "conditions": [
        {"code": {"system": "http://snomed.info/sct", "code": "44054006", "display": "Type 2 diabetes mellitus"},
         "clinical_status": "active", "source_span": "known type 2 diabetes", "confidence": 0.97}
    ],
    "medications": [
        {"code": {"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": "860975", "display": "Metformin 500 MG"},
         "dose": "500 mg", "frequency": "twice daily", "source_span": "metformin 500 mg BID", "confidence": 0.62}
    ],
    "allergies": [
        {"code": {"system": "http://snomed.info/sct", "code": "91936005", "display": "Penicillin allergy"},
         "reaction": "rash", "source_span": "allergic to penicillin (rash)", "confidence": 0.9}
    ],
}


class MockEngine:
    async def generate_stream(self, prompt: str, json_schema: dict, request_id: str | None = None):
        text = json.dumps(CANNED, indent=1)
        for i in range(0, len(text), 12):
            await asyncio.sleep(0.03)
            yield text[i:i + 12]

    async def generate_batch(self, prompts, json_schema):
        return [json.dumps(CANNED) for _ in prompts]

    async def cancel(self, request_id: str) -> None:
        return None
