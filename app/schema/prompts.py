"""Prompt template. Owner: Sohaila.

Layout matters for speed: everything before the note is IDENTICAL for every request, so the
serving engine can cache it (prefix caching). The note always comes last.
"""
import json

from app.schema import terminology

SYSTEM = """You extract structured data from clinical notes into JSON.
Rules:
1. Use only what the note states. Never guess or add information.
2. conditions: diagnosed conditions and chronic problems only. Not symptoms, test results or procedures.
3. medications: drugs the patient takes or is told to take. Code the drug itself. Copy dose and frequency exactly as written (for example "500 mg", "BID"). Use "" if not stated.
4. allergies: only allergies the patient HAS. If the note says there are none, return an empty list.
5. Every item needs source_span: copy the exact words from the note that support it. Do not paraphrase.
6. confidence: 1.0 only when the note states it explicitly. Use 0.5 to 0.8 when the wording is vague or uncertain.
7. Code each item using ONLY the allowed codes below. If no allowed code fits, leave the item out.
8. Output JSON only."""

EXAMPLE_NOTE = "64-year-old with atrial fibrillation for 2 years, taking amlodipine 10 mg once daily. Allergic to sulfa drugs (rash)."
EXAMPLE_ANSWER = {
    "conditions": [{"code": {"system": "http://snomed.info/sct", "code": "49436004", "display": "Atrial fibrillation"},
                    "clinical_status": "active", "source_span": "atrial fibrillation", "confidence": 1.0}],
    "medications": [{"code": {"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": "17767", "display": "Amlodipine"},
                     "dose": "10 mg", "frequency": "once daily", "source_span": "amlodipine 10 mg once daily", "confidence": 1.0}],
    "allergies": [{"code": {"system": "http://snomed.info/sct", "code": "91939003", "display": "Allergy to sulfonamide"},
                   "reaction": "rash", "source_span": "Allergic to sulfa drugs (rash)", "confidence": 0.9}],
}

FIXED_PREFIX = (
    f"{SYSTEM}\n\n{terminology.prompt_vocabulary()}\n\n"
    f"EXAMPLE\nNOTE:\n{EXAMPLE_NOTE}\nJSON:\n{json.dumps(EXAMPLE_ANSWER)}\n\n"
    "NOW THE REAL NOTE\nNOTE:\n"
)


def build_prompt(note: str) -> str:
    return f"{FIXED_PREFIX}{note.strip()}\nJSON:\n"