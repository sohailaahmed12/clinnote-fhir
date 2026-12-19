"""FHIR subset as Pydantic models + the JSON schema that forces the LLM output. Owner: Sohaila.

One source of truth: these models (1) define the schema given to the decoder,
(2) validate the result, and (3) feed the FHIR bundle builder at the bottom.
"""
import copy
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schema import terminology

KINDS = ("conditions", "medications", "allergies")


class Coding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    system: str = Field(description="Code system URL")
    code: str = Field(min_length=1, description="One of the allowed codes")
    display: str = Field(min_length=1, description="Name of the concept, as in the allowed list")


class _Item(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_span: str = Field(min_length=1, description="Exact words copied from the note that support this item")
    confidence: float = Field(ge=0, le=1, description="1.0 only if the note states it explicitly; lower if vague")


class ConditionItem(_Item):
    code: Coding
    clinical_status: Literal["active", "resolved", "inactive"]


class MedicationItem(_Item):
    code: Coding
    dose: str = Field(default="", description='Dose exactly as written, e.g. "500 mg". Empty string if not stated')
    frequency: str = Field(default="", description='Frequency exactly as written, e.g. "BID". Empty string if not stated')

    @field_validator("dose", "frequency", mode="before")
    @classmethod
    def blank_to_empty(cls, v):  # a clinician clearing a field in the UI sends null
        return "" if v is None else v


class AllergyItem(_Item):
    code: Coding
    reaction: str = Field(default="", description="Reaction as written, e.g. rash. Empty string if not stated")

    @field_validator("reaction", mode="before")
    @classmethod
    def blank_to_empty(cls, v):
        return "" if v is None else v


class ExtractionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conditions: list[ConditionItem] = Field(default_factory=list)
    medications: list[MedicationItem] = Field(default_factory=list)
    allergies: list[AllergyItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# JSON schema for constrained decoding
# ---------------------------------------------------------------------------
def _inline(node, defs):
    """Replace every $ref with its definition and drop noise keys (flat schemas decode faster)."""
    if isinstance(node, dict):
        if "$ref" in node:
            return _inline(copy.deepcopy(defs[node["$ref"].split("/")[-1]]), defs)
        return {k: _inline(v, defs) for k, v in node.items() if k not in ("title", "default")}
    if isinstance(node, list):
        return [_inline(x, defs) for x in node]
    return node


def _require_all(node):
    """Make every property required, so the decoder cannot skip a field."""
    if isinstance(node, dict):
        if "properties" in node:
            node["required"] = list(node["properties"])
        for v in node.values():
            _require_all(v)
    elif isinstance(node, list):
        for v in node:
            _require_all(v)


def extraction_json_schema() -> dict:
    """Flat, closed schema: no $ref, no extra keys, every field required, codes limited to our table."""
    schema = ExtractionResult.model_json_schema()
    flat = _inline(schema, schema.pop("$defs", {}))
    _require_all(flat)
    for kind in KINDS:
        code_props = flat["properties"][kind]["items"]["properties"]["code"]["properties"]
        code_props["system"] = {"type": "string", "enum": [terminology.system(kind)]}
        code_props["code"] = {"type": "string", "enum": terminology.codes(kind)}
    return flat


# ---------------------------------------------------------------------------
# Real FHIR R4 bundle
# ---------------------------------------------------------------------------
CONFIDENCE_URL = "http://example.org/fhir/StructureDefinition/extraction-confidence"  # our own extension
_CLINICAL = "http://terminology.hl7.org/CodeSystem/condition-clinical"
_ALLERGY_CLINICAL = "http://terminology.hl7.org/CodeSystem/allergyintolerance-clinical"


def _concept(c: Coding) -> dict:
    return {"coding": [{"system": c.system, "code": c.code, "display": c.display}], "text": c.display}


def _common(item: _Item) -> dict:
    return {"note": [{"text": f'Source text: "{item.source_span}"'}],
            "extension": [{"url": CONFIDENCE_URL, "valueDecimal": item.confidence}]}


def to_fhir_bundle(result: ExtractionResult, patient_id: str = "example") -> dict:
    """Map our items to FHIR R4 Condition / MedicationStatement / AllergyIntolerance in a collection Bundle.

    The Patient resource is only referenced, not created: we have no demographics and never invent them.
    MedicationStatement.status is "unknown": a note does not prove the patient is actually taking the drug.
    """
    ref = {"reference": f"Patient/{patient_id}"}
    entries = []
    for i, c in enumerate(result.conditions, 1):
        entries.append({"resource": {
            "resourceType": "Condition", "id": f"condition-{i}",
            "clinicalStatus": {"coding": [{"system": _CLINICAL, "code": c.clinical_status}]},
            "code": _concept(c.code), "subject": ref, **_common(c)}})
    for i, m in enumerate(result.medications, 1):
        res = {"resourceType": "MedicationStatement", "id": f"medication-{i}", "status": "unknown",
               "medicationCodeableConcept": _concept(m.code), "subject": ref, **_common(m)}
        dosage = " ".join(x for x in (m.dose, m.frequency) if x)
        if dosage:
            res["dosage"] = [{"text": dosage}]
        entries.append({"resource": res})
    for i, a in enumerate(result.allergies, 1):
        res = {"resourceType": "AllergyIntolerance", "id": f"allergy-{i}",
               "clinicalStatus": {"coding": [{"system": _ALLERGY_CLINICAL, "code": "active"}]},
               "code": _concept(a.code), "patient": ref, **_common(a)}
        if a.reaction:
            res["reaction"] = [{"manifestation": [{"text": a.reaction}]}]
        entries.append({"resource": res})
    return {"resourceType": "Bundle", "type": "collection", "entry": entries}