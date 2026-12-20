"""Which items must a human check? Owner: Alyaa (thresholds agreed with Sohaila).

Why these rules (full explanation in docs/NOTES_ALYAA.md):
  1. LOW CONFIDENCE  - the model itself says it is unsure, so a person looks.
  2. MEDICATIONS     - a wrong dose or frequency can hurt a patient, and models are least reliable on exact
                       numbers. Every medication is reviewed, however confident the model is.
  3. ALLERGIES       - a missed or wrong allergy is the most dangerous mistake, so every allergy is reviewed.
Conditions with high confidence are auto-accepted: that is where the time is saved.
"""
from app import config


def _confidence(item: dict) -> float:
    try:
        return float(item.get("confidence"))
    except (TypeError, ValueError):
        return 0.0          # missing or unreadable confidence = treat as "not confident"


def review_reason(kind: str, item: dict) -> str | None:
    """Return a reason string if a clinician must review this item, else None."""
    reasons = []
    if kind == "allergies":
        reasons.append("Allergy: a wrong or missed allergy can harm the patient, so it is always checked")
    elif kind == "medications":
        reasons.append("Medication dose and frequency are high-risk, so they are always checked")
    conf = _confidence(item)
    threshold = config.CONFIDENCE_THRESHOLD      # read at call time so tests / .env changes apply
    if conf < threshold:
        reasons.append(f"Low model confidence ({conf:.2f} < {threshold:.2f})")
    return "; ".join(reasons) if reasons else None
