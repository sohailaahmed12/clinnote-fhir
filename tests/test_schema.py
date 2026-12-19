# Owner: Sohaila
import json
from app.schema.fhir_models import ExtractionResult
from app.serving.mock_engine import CANNED


def test_mock_output_matches_schema():
    ExtractionResult.model_validate_json(json.dumps(CANNED))

# TODO[Sohaila]: reject output with a missing field / wrong type
# TODO[Sohaila]: reject a source_span that is not in the note
# TODO[Sohaila]: reject an unknown code
