"""Three validation layers after generation. Owner: Sohaila.

Layer 1 shape        : valid JSON that matches the models (types, required fields, no extras)
Layer 2 terminology  : every code is in our table for its kind (and display matches: warning only)
Layer 3 grounding    : every source_span really appears in the note (catches hallucinations)
"""
import json
import re
import unicodedata
from dataclasses import dataclass

from pydantic import ValidationError

from app.schema import terminology
from app.schema.fhir_models import KINDS, ExtractionResult


@dataclass
class Issue:
    layer: str             # shape | terminology | grounding
    severity: str          # error | warning
    kind: str | None
    index: int | None
    message: str


class ExtractionValidationError(ValueError):
    def __init__(self, issues: list[Issue]):
        self.issues = issues
        parts = [f"[{i.layer}] {i.kind or 'result'}{'' if i.index is None else f'[{i.index}]'}: {i.message}"
                 for i in issues if i.severity == "error"]
        super().__init__("; ".join(parts))


def _norm(text: str) -> str:
    """Ignore case, spacing and curly quotes so harmless differences do not count as hallucination."""
    text = unicodedata.normalize("NFKC", text).replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", text).strip().casefold()


def check_result(raw_json: str, note: str) -> tuple[ExtractionResult | None, list[Issue]]:
    """Run all layers and return (result or None, every issue found)."""
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as e:
        return None, [Issue("shape", "error", None, None, f"not valid JSON: {e.msg} at position {e.pos}")]
    try:
        result = ExtractionResult.model_validate(data)
    except ValidationError as e:
        issues = []
        for err in e.errors():
            loc = err["loc"]
            kind = loc[0] if loc and loc[0] in KINDS else None
            idx = loc[1] if len(loc) > 1 and isinstance(loc[1], int) else None
            issues.append(Issue("shape", "error", kind, idx, f"{'.'.join(map(str, loc))}: {err['msg']}"))
        return None, issues

    issues, note_norm = [], _norm(note)
    for kind in KINDS:
        for i, item in enumerate(getattr(result, kind)):
            c = item.code
            if not terminology.is_valid(kind, c.system, c.code):
                msg = f"code {c.code} ({c.system}) is not in the allowed list for {kind}"
                hint = terminology.suggest(kind, c.display or item.source_span, 1)
                if hint:
                    msg += f"; did you mean {hint[0]['code']} = {hint[0]['display']}?"
                issues.append(Issue("terminology", "error", kind, i, msg))
            elif _norm(terminology.lookup(kind, c.code)) != _norm(c.display):
                issues.append(Issue("terminology", "warning", kind, i,
                                    f'display "{c.display}" differs from official "{terminology.lookup(kind, c.code)}"'))
            if _norm(item.source_span) not in note_norm:
                issues.append(Issue("grounding", "error", kind, i, f'source_span not found in the note: "{item.source_span}"'))
    return result, issues


def validate_result(raw_json: str, note: str) -> ExtractionResult:
    """Contract used by the pipeline: returns the result or raises ExtractionValidationError (a ValueError)."""
    result, issues = check_result(raw_json, note)
    if any(i.severity == "error" for i in issues):
        raise ExtractionValidationError(issues)
    return result