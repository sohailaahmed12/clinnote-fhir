"""Experiment for the report: how often is the output valid WITH vs WITHOUT schema enforcement? Owner: Sohaila.

Run: python benchmarks/schema_experiment.py --repeats 5
Needs an engine that accepts json_schema=None (= no constrained decoding). With ENGINE=mock the
numbers are meaningless (the mock is always valid); use the real model.
"""
import argparse
import asyncio
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.schema.fhir_models import ExtractionResult, extraction_json_schema  # noqa: E402
from app.schema.metrics import load_gold, score, summarize  # noqa: E402
from app.schema.prompts import build_prompt  # noqa: E402
from app.schema.validator import check_result  # noqa: E402


def _strip_fences(text: str) -> str:
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        return False


def evaluate(raws: list[str], names: list[str], notes: dict, gold: dict) -> dict:
    n = len(raws)
    strict = sum(_is_json(r) for r in raws)
    after_fences = sum(_is_json(_strip_fences(r)) for r in raws)
    shape_ok = fully_ok = 0
    per_note = []
    for raw, name in zip(raws, names):
        result, issues = check_result(raw, notes[name])
        errors = [i for i in issues if i.severity == "error"]
        shape_ok += result is not None
        fully_ok += not errors
        # an output that cannot be parsed extracted nothing: it counts as all misses
        per_note.append(score(result or ExtractionResult(), gold[name]))
    s = summarize(per_note)
    pct = lambda x: round(100 * x / n, 1)
    return {"runs": n, "valid_json_%": pct(strict), "valid_json_after_fence_strip_%": pct(after_fences),
            "matches_schema_%": pct(shape_ok), "fully_valid_%": pct(fully_ok),
            "f1": s["overall"]["f1"], "recall": s["overall"]["recall"], "precision": s["overall"]["precision"]}


async def run(engine, notes: dict, gold: dict, repeats: int) -> dict:
    names = [n for n in notes for _ in range(repeats)]
    prompts = [build_prompt(notes[n]) for n in names]
    results = {}
    for arm, schema in (("with_enforcement", extraction_json_schema()), ("without_enforcement", None)):
        raws = await engine.generate_batch(prompts, schema)
        results[arm] = evaluate(raws, names, notes, gold)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5, help="runs per note and arm")
    args = ap.parse_args()

    from app.serving import get_engine
    gold = load_gold()
    notes = {n: (ROOT / "data" / "sample_notes" / n).read_text(encoding="utf-8").strip() for n in gold}
    results = asyncio.run(run(get_engine(), notes, gold, args.repeats))

    for arm, r in results.items():
        print(arm, json.dumps(r))
    out = ROOT / "benchmarks" / "results"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "schema_experiment.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["arm", *next(iter(results.values()))])
        w.writeheader()
        for arm, r in results.items():
            w.writerow({"arm": arm, **r})
    print("saved", out / "schema_experiment.csv")


if __name__ == "__main__":
    main()