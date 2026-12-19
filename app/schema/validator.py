"""Validation layers after generation. Owner: Sohaila."""
from app.schema.fhir_models import ExtractionResult


def validate_result(raw_json: str, note: str) -> ExtractionResult:
    # TODO[Sohaila]: layer 1 - Pydantic parse (shape and types)
    # TODO[Sohaila]: layer 2 - check codes exist (see terminology.py)
    # TODO[Sohaila]: layer 3 - source_span really appears in `note` (catches hallucinations)
    # TODO[Sohaila]: on failure return clear errors the pipeline can show to the clinician
    return ExtractionResult.model_validate_json(raw_json)
