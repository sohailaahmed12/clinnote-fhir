"""Which items must a human check? Owner: Alyaa (agree thresholds with Sohaila)."""
from app import config


def review_reason(kind: str, item: dict) -> str | None:
    """Return a reason string if a clinician must review this item, else None."""
    # TODO[Alyaa]: rule 1 - confidence below config.CONFIDENCE_THRESHOLD
    # TODO[Alyaa]: rule 2 - every medication dose / frequency is high-risk, always review
    # TODO[Alyaa]: rule 3 - every allergy is reviewed (a miss is dangerous)
    # TODO[Alyaa]: write in docs/NOTES_ALYAA.md WHY these rules (patient-safety reasoning, plain English)
    return None
