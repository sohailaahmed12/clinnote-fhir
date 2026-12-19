"""Accuracy of an extraction against hand-labelled gold data. Owner: Sohaila.

An item counts as correct when its CODE matches a gold item of the same kind.
For matched medications we also check dose and frequency.
"""
import json
import re
from pathlib import Path

from app.schema.fhir_models import KINDS, ExtractionResult

GOLD_FILE = Path(__file__).resolve().parents[2] / "data" / "gold" / "gold.json"
_FREQ = {"bid": "twice daily", "twice a day": "twice daily", "tid": "three times daily", "qid": "four times daily",
         "qd": "once daily", "od": "once daily", "daily": "once daily", "once a day": "once daily"}


def load_gold(path: Path = GOLD_FILE) -> dict[str, ExtractionResult]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {name: ExtractionResult.model_validate(v) for name, v in raw.items()}


def _dose(s: str) -> str:
    return re.sub(r"\s+", "", s.lower())


def _freq(s: str) -> str:
    s = s.lower().replace(".", "").strip()
    return _FREQ.get(s, s)


def score(pred: ExtractionResult, gold: ExtractionResult) -> dict:
    out = {}
    for kind in KINDS:
        p = {i.code.code: i for i in getattr(pred, kind)}
        g = {i.code.code: i for i in getattr(gold, kind)}
        out[kind] = {"tp": len(p.keys() & g.keys()), "fp": len(p.keys() - g.keys()), "fn": len(g.keys() - p.keys())}
    matched = [(pred_m, gold_m) for code, gold_m in {i.code.code: i for i in gold.medications}.items()
               for pred_m in [{i.code.code: i for i in pred.medications}.get(code)] if pred_m]
    out["dose"] = {"correct": sum(_dose(p.dose) == _dose(g.dose) for p, g in matched),
                   "freq_correct": sum(_freq(p.frequency) == _freq(g.frequency) for p, g in matched),
                   "total": len(matched)}
    return out


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


def summarize(per_note: list[dict]) -> dict:
    """Combine many notes into precision / recall / F1 per kind and overall."""
    summary, all_t = {}, [0, 0, 0]
    for kind in KINDS:
        t = [sum(n[kind][k] for n in per_note) for k in ("tp", "fp", "fn")]
        summary[kind] = _prf(*t)
        all_t = [a + b for a, b in zip(all_t, t)]
    summary["overall"] = _prf(*all_t)
    total = sum(n["dose"]["total"] for n in per_note)
    summary["dose_accuracy"] = round(sum(n["dose"]["correct"] for n in per_note) / total, 3) if total else None
    summary["frequency_accuracy"] = round(sum(n["dose"]["freq_correct"] for n in per_note) / total, 3) if total else None
    return summary