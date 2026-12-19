"""Simplified FHIR R4 subset as Pydantic models. Owner: Sohaila.

These models are the single source of truth: they define the JSON schema that
forces the LLM output AND validate the result.
"""
from typing import Literal
from pydantic import BaseModel, Field


class Coding(BaseModel):
    system: str
    code: str
    display: str


class _Item(BaseModel):
    source_span: str = Field(description="Exact text from the note that supports this item")
    confidence: float = Field(ge=0, le=1)


class ConditionItem(_Item):
    code: Coding
    clinical_status: Literal["active", "resolved", "inactive"]


class MedicationItem(_Item):
    code: Coding
    dose: str | None = None
    frequency: str | None = None


class AllergyItem(_Item):
    code: Coding
    reaction: str | None = None


class ExtractionResult(BaseModel):
    conditions: list[ConditionItem] = []
    medications: list[MedicationItem] = []
    allergies: list[AllergyItem] = []


def extraction_json_schema() -> dict:
    return ExtractionResult.model_json_schema()


def to_fhir_bundle(result: ExtractionResult) -> dict:
    """PLACEHOLDER so the pipeline runs end to end. Sohaila: replace with real FHIR R4 resources."""
    # TODO[Sohaila]: map each item to Condition / MedicationStatement / AllergyIntolerance entries
    return {"resourceType": "Bundle", "type": "collection", "placeholder": True, "data": result.model_dump()}


# TODO[Sohaila]: align field names with real FHIR R4 (Condition, MedicationStatement, AllergyIntolerance)
# TODO[Sohaila]: decide how "confidence" is produced (model self-report vs token logprobs) and note why
# TODO[Sohaila]: keep the schema SMALL and flat: big nested schemas slow constrained decoding (mention in report)
